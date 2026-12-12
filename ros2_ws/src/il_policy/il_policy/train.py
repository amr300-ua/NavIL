"""Entrenamiento de Behavioral Cloning y barrido de hiperparámetros.

Uso::

    ros2 run il_policy train --data data/nav2_runs --out models/mlp
    # Ciclo 3: cámara + LiDAR (datos v2 de il_data)
    ros2 run il_policy train --data data/nav2_runs_v2 --out models/cnn \
        --config install/il_policy/share/il_policy/config/policy_cnn.yaml
    ros2 run il_policy sweep --data data/nav2_runs --out models/sweep            # hiperparámetros
    ros2 run il_policy sweep --data data/nav2_runs --out models/ablacion --grid ablacion

``train`` genera en ``--out``: ``best.pt`` (checkpoint para ``ILPolicy.load``),
``metrics.json`` y ``history.csv``. Los datos se limpian y se separan con
``dataset.prepare_splits`` según la sección ``data:`` del YAML.

``sweep`` prueba todas las combinaciones de una rejilla de ``config/sweep.yaml``
y las ordena por error en VALIDACIÓN (``MAE_v/v_max + MAE_w/w_max``), siempre
sobre la validación y el test de la configuración base, para que las variantes
de limpieza se comparen con los mismos datos. Deja ``sweep_results.csv`` y una
copia del mejor modelo en ``<out>/best.pt``.
"""

import argparse
import copy
import csv
from datetime import datetime
import itertools
import json
import os
import random
import shutil

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from il_policy.contract import ContractConfig, contract_version_for
from il_policy.dataset import (DataConfig, ILDataset, augment_with_mirror, load_npz,
                               prepare_splits, random_mirror_batch, select)
from il_policy.evaluate import compute_metrics, measure_latency
from il_policy.model import arch_uses_image, build_model, count_parameters
from il_policy.policy import ILPolicy

DEFAULTS = {
    'contract': ContractConfig().to_dict(),
    # Sin limpieza por defecto: un checkpoint sin sección data se evalúa tal cual.
    # policy_mlp.yaml la activa.
    'data': {**DataConfig().to_dict(), 'filter_failed': False, 'drop_idle': False,
             'augment_mirror': False},
    'model': {'arch': 'mlp', 'hidden': [128, 128, 64], 'dropout': 0.0},
    'training': {'epochs': 60, 'batch_size': 256, 'lr': 1e-3, 'weight_decay': 1e-4,
                 'val_frac': 0.15, 'test_frac': 0.15, 'patience': 10,
                 'seed': 42, 'device': 'cpu', 'cv_folds': 0, 'cv_fold': 0,
                 'loss': 'mse', 'huber_delta': 0.1, 'w_loss_weight': 1.0},
}


# ------------------------------------------------------------- configuración
def default_config_path(name='policy_mlp.yaml'):
    """config/<name> instalado (ros2) o junto al código fuente."""
    try:
        from ament_index_python.packages import get_package_share_directory
        path = os.path.join(get_package_share_directory('il_policy'), 'config', name)
        if os.path.exists(path):
            return path
    except Exception:  # noqa: BLE001 — fuera de ROS no existe ament_index
        pass
    path = os.path.join(os.path.dirname(__file__), '..', 'config', name)
    return path if os.path.exists(path) else None


def merge_config(base: dict, user: dict) -> dict:
    cfg = copy.deepcopy(base)
    for section, values in (user or {}).items():
        cfg.setdefault(section, {}).update(values or {})
    return cfg


def load_config(path=None) -> dict:
    user = {}
    if path:
        import yaml
        with open(path) as f:
            user = yaml.safe_load(f) or {}
    return merge_config(DEFAULTS, user)


# --------------------------------------------------------------- entrenamiento
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class WeightedLoss(nn.Module):
    """MSE o Huber por componente, con peso relativo para w."""

    def __init__(self, kind='mse', huber_delta=0.1, w_weight=1.0):
        super().__init__()
        if kind not in ('mse', 'huber'):
            raise ValueError(f'loss desconocida: {kind} (mse | huber)')
        self.base = (nn.MSELoss(reduction='none') if kind == 'mse'
                     else nn.HuberLoss(reduction='none', delta=huber_delta))
        self.register_buffer('weights', torch.tensor([1.0, float(w_weight)]))

    def forward(self, pred, target):
        per = self.base(pred, target).mean(dim=0)
        return (per * self.weights).sum() / self.weights.sum()


def run_epoch(model, loader, loss_fn, device, optimizer=None, mirror_p=0.0,
              generator=None, goal_encoding='angle') -> float:
    """Una pasada. Los lotes son ``(x, y)`` o ``(x, imagen, y)``. ``mirror_p`` > 0
    aplica la simetría al vuelo (solo en train de modelos con cámara)."""
    train = optimizer is not None
    model.train(train)
    total, n = 0.0, 0
    with torch.set_grad_enabled(train):
        for batch in loader:
            if len(batch) == 3:
                x, img, y = batch
                if train and mirror_p > 0:
                    x, img, y = random_mirror_batch(x, img, y, mirror_p, generator,
                                                    goal_encoding)
                img = img.to(device)
            else:
                (x, y), img = batch, None
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x, img), y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(x)
            n += len(x)
    return total / max(n, 1)


def train(data_paths, out_dir, cfg_dict, verbose=True) -> dict:
    cfg_dict = merge_config(DEFAULTS, cfg_dict)
    tcfg, mcfg = cfg_dict['training'], cfg_dict['model']
    contract = ContractConfig.from_dict(cfg_dict['contract'])
    set_seed(tcfg['seed'])
    device = torch.device(tcfg['device'])
    os.makedirs(out_dir, exist_ok=True)

    use_image = arch_uses_image(mcfg)
    data, (tr, va, te), data_report = prepare_splits(
        load_npz(data_paths, contract, load_images=True if use_image else False),
        contract, cfg_dict)
    train_data = select(data, np.isin(np.arange(len(data['v'])), tr))
    mirror_p = 0.0
    if cfg_dict['data']['augment_mirror']:
        if use_image:
            mirror_p = 0.5      # al vuelo: no se duplican las imágenes en memoria
        else:
            train_data = augment_with_mirror(train_data)
    train_ds = ILDataset(train_data, np.arange(len(train_data['v'])), contract, use_image)
    gen = torch.Generator().manual_seed(tcfg['seed'])
    train_dl = DataLoader(train_ds, batch_size=tcfg['batch_size'], shuffle=True, generator=gen)
    val_dl = DataLoader(ILDataset(data, va, contract, use_image),
                        batch_size=256 if use_image else 4096)

    torch.manual_seed(tcfg['seed'])
    model = build_model({**mcfg, 'image_size': contract.image_size,
                         'input_size': contract.input_size,
                         'goal_size': contract.goal_feature_size}).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg['lr'], weight_decay=tcfg['weight_decay'])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    loss_fn = WeightedLoss(tcfg['loss'], tcfg['huber_delta'], tcfg['w_loss_weight']).to(device)

    if verbose:
        if 'episodios_descartados' in data_report:
            print(f'Limpieza: {data_report["episodios_descartados"]} episodios descartados '
                  f'{data_report["motivos"]}, '
                  f'{data_report.get("marcha_atras_eliminadas", 0)} marcha atrás, '
                  f'{data_report["paradas_eliminadas"]} muestras '
                  'paradas eliminadas')
        print(f'Modelo: {mcfg.get("arch", "mlp")}'
              + (f' (cámara {contract.image_size}x{contract.image_size}'
                 f'{", sin LiDAR" if not mcfg.get("use_lidar", True) else ""})'
                 if use_image else ''))
        print(f'Muestras train/val/test: {len(train_ds)}/{len(va)}/{len(te)} '
              f'(episodios: {len(np.unique(data["episode_id"][tr]))}/'
              f'{len(np.unique(data["episode_id"][va]))}/'
              f'{len(np.unique(data["episode_id"][te]))}) | '
              f'parámetros: {count_parameters(model)}')

    ckpt_path = os.path.join(out_dir, 'best.pt')
    best, bad, history = float('inf'), 0, []
    for epoch in range(1, tcfg['epochs'] + 1):
        tl = run_epoch(model, train_dl, loss_fn, device, opt, mirror_p, gen,
                       contract.goal_encoding)
        vl = run_epoch(model, val_dl, loss_fn, device)
        sched.step(vl)
        history.append({'epoch': epoch, 'train_loss': tl, 'val_loss': vl,
                        'lr': opt.param_groups[0]['lr']})
        improved = vl < best - 1e-6
        if improved:
            best, bad = vl, 0
            torch.save({
                'contract_version': contract_version_for(use_image),
                'contract': contract.to_dict(),
                'model_config': model.config,
                'model_state': model.state_dict(),
                'train_args': cfg_dict,
                'epoch': epoch,
                'created': datetime.now().isoformat(timespec='seconds'),
            }, ckpt_path)
        else:
            bad += 1
        if verbose:
            print(f'Época {epoch:3d} | train {tl:.5f} | val {vl:.5f}{"  *" if improved else ""}')
        if bad >= tcfg['patience']:
            if verbose:
                print(f'Early stopping en la época {epoch}')
            break

    # Métricas finales con el mejor modelo, en unidades físicas
    policy = ILPolicy.load(ckpt_path, device=str(device))
    metrics = {'best_val_loss': best,
               'best_epoch': int(min(history, key=lambda h: h['val_loss'])['epoch']),
               'n_parameters': count_parameters(model),
               'data': data_report,
               'val': compute_metrics(policy, data, va),
               'test': compute_metrics(policy, data, te) if len(te) else None}
    metrics.update(measure_latency(policy, n=200))

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    ckpt['metrics'] = metrics
    torch.save(ckpt, ckpt_path)
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(out_dir, 'history.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    if verbose and metrics['test']:
        t = metrics['test']
        print(f'\nTEST  MAE v = {t["mae_v"]:.4f} m/s (baseline {t["baseline_mae_v"]:.4f}) | '
              f'MAE w = {t["mae_w"]:.4f} rad/s (baseline {t["baseline_mae_w"]:.4f}) | '
              f'R² v = {t["r2_v"]:.3f}, R² w = {t["r2_w"]:.3f}')
        if t.get('near_obstacle'):
            o = t['near_obstacle']
            print(f'      cerca de obstáculos ({o["n_samples"]} muestras): '
                  f'MAE v = {o["mae_v"]:.4f}, MAE w = {o["mae_w"]:.4f}')
        print(f'Latencia predict(): {metrics["latency_ms_mean"]:.3f} ms')
        print(f'Modelo guardado en {ckpt_path}')
    return metrics


def main(argv=None):
    p = argparse.ArgumentParser(description='Entrena la política MLP de Behavioral Cloning')
    p.add_argument('--data', required=True, nargs='+', help='.npz o directorios con .npz')
    p.add_argument('--out', default='models/mlp')
    p.add_argument('--config', default=None, help='YAML (por defecto config/policy_mlp.yaml)')
    p.add_argument('--epochs', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--lr', type=float)
    p.add_argument('--arch', choices=['mlp', 'cnn'], help='mlp (LiDAR) o cnn (cámara + LiDAR)')
    p.add_argument('--no-lidar', action='store_true', help='cnn: solo cámara + objetivo')
    p.add_argument('--goal-encoding', choices=['angle', 'sincos'],
                   help='ángulo del objetivo como ángulo/π (ciclos 1-3) o sin y cos (ciclo 4)')
    p.add_argument('--drop-reverse', action='store_true', help='quitar muestras marcha atrás')
    p.add_argument('--goal-max-dist', type=float,
                   help='m para normalizar la distancia (≈2 con el subobjetivo de /plan)')
    p.add_argument('--image-size', type=int, help='cnn: lado de la imagen (64 por defecto)')
    p.add_argument('--hidden', type=int, nargs='+', help='p. ej. --hidden 128 128 64')
    p.add_argument('--dropout', type=float)
    p.add_argument('--patience', type=int)
    p.add_argument('--seed', type=int)
    p.add_argument('--device', help='cpu o cuda')
    p.add_argument('--loss', choices=['mse', 'huber'])
    p.add_argument('--w-loss-weight', type=float)
    p.add_argument('--no-filter', action='store_true', help='no descartar recorridos fallidos')
    p.add_argument('--no-drop-idle', action='store_true', help='conservar muestras paradas')
    p.add_argument('--no-mirror', action='store_true', help='sin aumento por simetría')
    args = p.parse_args(argv)

    cfg = load_config(args.config or default_config_path())
    for key in ('epochs', 'batch_size', 'lr', 'patience', 'seed', 'device', 'loss',
                'w_loss_weight'):
        if getattr(args, key) is not None:
            cfg['training'][key] = getattr(args, key)
    if args.arch:
        cfg['model']['arch'] = args.arch
    if args.no_lidar:
        cfg['model']['use_lidar'] = False
    if args.goal_encoding:
        cfg['contract']['goal_encoding'] = args.goal_encoding
    if args.drop_reverse:
        cfg['data']['drop_reverse'] = True
    if args.goal_max_dist:
        cfg['contract']['goal_max_dist'] = args.goal_max_dist
    if args.image_size:
        cfg['contract']['image_size'] = args.image_size
    if args.hidden:
        cfg['model']['hidden'] = args.hidden
    if args.dropout is not None:
        cfg['model']['dropout'] = args.dropout
    for flag, key in (('no_filter', 'filter_failed'), ('no_drop_idle', 'drop_idle'),
                      ('no_mirror', 'augment_mirror')):
        if getattr(args, flag):
            cfg['data'][key] = False
    train(args.data, args.out, cfg)


# --------------------------------------------------------------------- barrido
def sweep(data_paths, out_dir, base: dict, grid: dict, verbose=True) -> list:
    contract = ContractConfig.from_dict(base['contract'])
    archs = [base['model'].get('arch', 'mlp')] + list(grid.get('model.arch', []))
    need_img = any(arch_uses_image({'arch': a}) for a in archs)
    ref, (_, ref_va, ref_te), _ = prepare_splits(
        load_npz(data_paths, contract, load_images=True if need_img else False), contract, base)
    keys = list(grid)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for i, overrides in enumerate(combos):
        run = f'run_{i:02d}'
        cfg = copy.deepcopy(base)
        for key, value in overrides.items():
            section, name = key.split('.', 1)
            cfg[section][name] = value
        if verbose:
            print(f'=== {run} ({i + 1}/{len(combos)}): {overrides}')
        m = train(data_paths, os.path.join(out_dir, run), cfg, verbose=False)
        policy = ILPolicy.load(os.path.join(out_dir, run, 'best.pt'))
        val = compute_metrics(policy, ref, ref_va)
        test = compute_metrics(policy, ref, ref_te) if len(ref_te) else {}
        near = test.get('near_obstacle') or {}
        rows.append({'run': run, **{k: json.dumps(v) for k, v in overrides.items()},
                     'score_val': val['mae_v'] / contract.v_max + val['mae_w'] / contract.w_max,
                     'val_mae_v': val['mae_v'], 'val_mae_w': val['mae_w'],
                     'test_mae_v': test.get('mae_v'), 'test_mae_w': test.get('mae_w'),
                     'test_r2_w': test.get('r2_w'), 'test_near_mae_w': near.get('mae_w'),
                     'best_epoch': m['best_epoch'], 'n_parameters': m['n_parameters']})
        if verbose:
            print(f'    score val {rows[-1]["score_val"]:.4f}')
    rows.sort(key=lambda r: r['score_val'])
    with open(os.path.join(out_dir, 'sweep_results.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    best = os.path.join(out_dir, rows[0]['run'])
    for name in ('best.pt', 'metrics.json', 'history.csv'):
        shutil.copy(os.path.join(best, name), os.path.join(out_dir, name))
    if verbose:
        print(f'Mejor: {rows[0]["run"]} (score val {rows[0]["score_val"]:.4f}) -> '
              f'{os.path.join(out_dir, "best.pt")}')
    return rows


def sweep_main(argv=None):
    p = argparse.ArgumentParser(description='Barrido de hiperparámetros / ablación')
    p.add_argument('--data', required=True, nargs='+')
    p.add_argument('--out', default='models/sweep')
    p.add_argument('--config', default=None, help='YAML base (por defecto policy_mlp.yaml)')
    p.add_argument('--sweep-file', default=None, help='por defecto config/sweep.yaml')
    p.add_argument('--grid', default='hiperparametros', help='rejilla dentro del fichero')
    p.add_argument('--epochs', type=int, help='sobrescribe epochs en todas las pruebas')
    args = p.parse_args(argv)

    import yaml
    base = load_config(args.config or default_config_path())
    if args.epochs:
        base['training']['epochs'] = args.epochs
    with open(args.sweep_file or default_config_path('sweep.yaml')) as f:
        grids = yaml.safe_load(f) or {}
    if args.grid not in grids:
        raise SystemExit(f'Rejilla "{args.grid}" no encontrada; hay: {list(grids)}')
    sweep(args.data, args.out, base, grids[args.grid])


if __name__ == '__main__':
    main()
