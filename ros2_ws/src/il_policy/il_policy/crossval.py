"""Experimentos finales (ciclo 4): validación cruzada por episodios.

Con 29 recorridos, un único split deja 4 episodios de test y las cifras
cambian mucho según cuáles toquen. Aquí cada variante se entrena ``folds``
veces (5 por defecto): en cada una, un grupo distinto de episodios es el test,
así que al final **cada episodio se evalúa exactamente una vez**. Se dan:

* la media ± desviación de las métricas de test entre particiones, y
* las métricas "agrupadas" (todas las predicciones de test juntas), que son
  las más estables para la tabla de la memoria.

Uso::

    ros2 run il_policy crossval --data data/final_goal --out models/final/goal
    ros2 run il_policy crossval --data data/final_plan --out models/final/plan \\
        --set contract.goal_max_dist=2.0
    ros2 run il_policy crossval --merge models/final/goal models/final/plan \\
        --out models/final

Las variantes están en ``config/experimentos.yaml`` (``--only`` elige algunas).
"""

import argparse
import copy
import csv
import json
import os

import numpy as np

from il_policy.contract import ContractConfig
from il_policy.dataset import load_npz, prepare_splits
from il_policy.evaluate import _errors, _predict
from il_policy.model import arch_uses_image
from il_policy.policy import ILPolicy
from il_policy.train import DEFAULTS, default_config_path, load_config, merge_config, train

METRICS = ('mae_v', 'mae_w', 'r2_v', 'r2_w', 'w_sign_acc')


def _parse_value(text: str):
    import yaml
    return yaml.safe_load(text)


def apply_overrides(cfg: dict, overrides: dict) -> dict:
    """``{'contract.goal_encoding': 'sincos'}`` -> cfg['contract']['goal_encoding']."""
    cfg = copy.deepcopy(cfg)
    for key, value in overrides.items():
        section, name = key.split('.', 1)
        cfg.setdefault(section, {})[name] = value
    return cfg


def load_experiments(path: str = None) -> dict:
    """Lee ``experimentos.yaml`` -> {'folds': k, 'variantes': {nombre: cfg completo}}."""
    import yaml
    with open(path or default_config_path('experimentos.yaml')) as f:
        spec = yaml.safe_load(f) or {}
    variants = {}
    for name, v in (spec.get('variantes') or {}).items():
        v = dict(v or {})
        base = v.pop('base', 'policy_mlp.yaml')
        base_path = base if os.path.isabs(base) else default_config_path(base)
        variants[name] = apply_overrides(load_config(base_path), v)
    return {'folds': int(spec.get('folds', 5)), 'variantes': variants}


def crossval(data_paths, out_dir: str, variants: dict, folds: int = 5,
             verbose: bool = True) -> list:
    """Entrena cada variante en ``folds`` particiones y escribe en ``out_dir``:
    ``crossval_folds.csv`` (una fila por variante y partición),
    ``crossval_summary.csv/json`` (una fila por variante) y ``crossval.png``."""
    os.makedirs(out_dir, exist_ok=True)
    fold_rows, summary, cache = [], [], {}
    for name, cfg in variants.items():
        cfg = merge_config(DEFAULTS, cfg)
        contract = ContractConfig.from_dict(cfg['contract'])
        use_image = arch_uses_image(cfg['model'])
        key = (use_image, contract.image_size)
        if key not in cache:   # los datos se cargan una vez por tipo de modelo
            cache[key] = load_npz(data_paths, contract, load_images=use_image)
        pooled = {k: [] for k in ('v', 'w', 'vp', 'wp')}
        if verbose:
            print(f'=== {name} ({folds} particiones)')
        for k in range(folds):
            c = copy.deepcopy(cfg)
            c['training'].update(cv_folds=folds, cv_fold=k)
            run_dir = os.path.join(out_dir, name, f'fold_{k}')
            m = train(data_paths, run_dir, c, verbose=False)
            policy = ILPolicy.load(os.path.join(run_dir, 'best.pt'))
            data, (_, _, te), _ = prepare_splits(cache[key], policy.cfg, c)
            if len(te) == 0:
                print(f'  ! fold {k}: la limpieza deja el test vacío (todos sus episodios '
                      'eran fallidos); se omite')
                continue
            vp, wp = _predict(policy, data, te)
            for a, b in (('v', data['v'][te]), ('w', data['w'][te]), ('vp', vp), ('wp', wp)):
                pooled[a].append(b)
            t = _errors(data['v'][te], data['w'][te], vp, wp)
            fold_rows.append({'variante': name, 'fold': k, 'n_test': t['n_samples'],
                              'episodios_test': len(np.unique(data['episode_id'][te])),
                              'best_epoch': m['best_epoch'],
                              **{mk: t[mk] for mk in METRICS}})
            if verbose:
                print(f'  fold {k}: MAE v {t["mae_v"]:.4f}  MAE w {t["mae_w"]:.4f}  '
                      f'R² w {t["r2_w"]:+.3f}  signo w {t["w_sign_acc"]:.3f}  '
                      f'(época {m["best_epoch"]})')
        p = {a: np.concatenate(b) for a, b in pooled.items()}
        pm = _errors(p['v'], p['w'], p['vp'], p['wp'])
        rows = [r for r in fold_rows if r['variante'] == name]
        s = {'variante': name, 'arch': cfg['model'].get('arch', 'mlp'),
             'goal_encoding': contract.goal_encoding,
             'drop_reverse': bool(cfg['data'].get('drop_reverse', False)),
             'folds': folds, 'n_muestras_test': int(len(p['v'])),
             'parametros': m['n_parameters']}
        for mk in METRICS:
            vals = np.array([r[mk] for r in rows], float)
            s[f'{mk}_media'] = float(np.nanmean(vals))
            s[f'{mk}_std'] = float(np.nanstd(vals))
            s[f'{mk}_agrupado'] = pm[mk]
        s['baseline_mae_w_agrupado'] = pm['baseline_mae_w']
        s['baseline_mae_v_agrupado'] = pm['baseline_mae_v']
        summary.append(s)
        if verbose:
            print(f'  -> agrupado: MAE v {pm["mae_v"]:.4f}  MAE w {pm["mae_w"]:.4f} '
                  f'(media {pm["baseline_mae_w"]:.4f})  R² w {pm["r2_w"]:+.3f}  '
                  f'signo w {pm["w_sign_acc"]:.3f}')
    _write(out_dir, fold_rows, summary)
    return summary


def _write(out_dir, fold_rows, summary):
    os.makedirs(out_dir, exist_ok=True)
    if fold_rows:
        with open(os.path.join(out_dir, 'crossval_folds.csv'), 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=fold_rows[0].keys())
            wr.writeheader()
            wr.writerows(fold_rows)
    with open(os.path.join(out_dir, 'crossval_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, 'crossval_summary.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=summary[0].keys())
        wr.writeheader()
        wr.writerows(summary)
    print_table(summary)
    try:
        plot_summary(summary, os.path.join(out_dir, 'crossval.png'))
    except ImportError:
        print('(sin matplotlib: no se genera crossval.png)')


def print_table(summary):
    hdr = (f'{"variante":38s} {"MAE v":>15s} {"MAE w":>15s} {"R² w":>15s} '
           f'{"signo w":>15s} {"ref. MAE w":>10s}')
    print('\n' + hdr + '\n' + '-' * len(hdr))
    for s in summary:
        def cell(mk, f='.4f'):
            return f'{s[mk + "_agrupado"]:{f}} ±{s[mk + "_std"]:.3f}'
        print(f'{s["variante"][-38:]:38s} {cell("mae_v"):>15s} {cell("mae_w"):>15s} '
              f'{cell("r2_w", "+.3f"):>15s} {cell("w_sign_acc", ".3f"):>15s} '
              f'{s["baseline_mae_w_agrupado"]:10.4f}')
    print('(valor agrupado de todas las particiones ± desviación entre particiones; '
          'ref. = MAE de predecir siempre la media)')


def plot_summary(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = [s['variante'] for s in summary]
    y = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(11, 0.45 * len(names) + 1.4), sharey=True)
    specs = (('mae_w', 'MAE w (rad/s) ↓', 'baseline_mae_w_agrupado'),
             ('r2_w', 'R² w ↑', None), ('w_sign_acc', 'acierto signo de w ↑', None))
    for ax, (mk, title, base) in zip(axes, specs):
        vals = [s[f'{mk}_agrupado'] for s in summary]
        err = [s[f'{mk}_std'] for s in summary]
        ax.barh(y, vals, xerr=err, color='#2a78d6', height=0.6,
                error_kw={'ecolor': '#666666', 'capsize': 3, 'lw': 1})
        if base:
            ax.axvline(summary[0][base], color='#d03b3b', ls='--', lw=1)
            ax.annotate('predecir la media', (summary[0][base], len(names) - 0.4),
                        color='#d03b3b', fontsize=7, ha='right')
        if mk == 'r2_w':
            ax.axvline(0, color='#666666', lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis='x', color='#e6e6e6')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_yticks(y, names, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle('Validación cruzada por episodios (valor agrupado ± desviación entre '
                 'particiones)', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def merge(dirs, out_dir, labels=None):
    """Junta los ``crossval_summary.json`` de varias carpetas (p. ej. objetivo
    final frente a subobjetivo) en una sola tabla y gráfica."""
    summary = []
    for i, d in enumerate(dirs):
        label = labels[i] if labels else os.path.basename(os.path.normpath(d))
        with open(os.path.join(d, 'crossval_summary.json')) as f:
            for s in json.load(f):
                summary.append({**s, 'variante': f'{label}/{s["variante"]}', 'datos': label})
    _write(out_dir, [], summary)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description='Validación cruzada por episodios (ciclo 4)')
    p.add_argument('--data', nargs='+', help='.npz o carpetas')
    p.add_argument('--out', required=True)
    p.add_argument('--experiments', default=None, help='por defecto config/experimentos.yaml')
    p.add_argument('--only', nargs='+', help='solo estas variantes')
    p.add_argument('--folds', type=int, help='sobrescribe folds del YAML')
    p.add_argument('--epochs', type=int, help='sobrescribe epochs en todas las variantes')
    p.add_argument('--set', nargs='+', default=[], metavar='SECCION.CLAVE=VALOR',
                   help='cambio común a todas las variantes, p. ej. contract.goal_max_dist=2.0')
    p.add_argument('--merge', nargs='+', help='carpetas de crossval a juntar en --out')
    p.add_argument('--labels', nargs='+', help='nombres para --merge')
    args = p.parse_args(argv)

    if args.merge:
        merge(args.merge, args.out, args.labels)
        return
    if not args.data:
        p.error('--data es obligatorio (salvo con --merge)')
    spec = load_experiments(args.experiments)
    variants = spec['variantes']
    if args.only:
        missing = set(args.only) - set(variants)
        if missing:
            p.error(f'Variantes desconocidas {sorted(missing)}; hay {list(variants)}')
        variants = {k: variants[k] for k in args.only}
    common = {}
    for item in args.set:
        key, _, value = item.partition('=')
        common[key] = _parse_value(value)
    if args.epochs:
        common['training.epochs'] = args.epochs
    variants = {k: apply_overrides(v, common) for k, v in variants.items()}
    crossval(args.data, args.out, variants, args.folds or spec['folds'])


if __name__ == '__main__':
    main()
