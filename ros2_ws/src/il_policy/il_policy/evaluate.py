"""Evaluación offline: error frente al experto, latencia y gráficas.

Esto mide imitación en bucle abierto. La evaluación en bucle cerrado (rutas
completadas, colisiones...) la hace ``il_control`` en Gazebo.

Uso::

    ros2 run il_policy evaluate --model models/mlp/best.pt --data data/nav2_runs
    ros2 run il_policy evaluate --model models/mlp/best.pt --data data/nav2_runs \\
        --out models/mlp/eval_test.json --plots models/mlp/plots

La limpieza, la semilla y las fracciones del split se leen del checkpoint, así
que el conjunto de test es exactamente el del entrenamiento.
"""

import argparse
import csv
import json
import math
import os
import time

import numpy as np

from il_policy.contract import sanitize_scan, scan_angles
from il_policy.policy import ILPolicy

NEAR_OBSTACLE_DIST = 0.8  # m — obstáculo en ±30° por delante
EXPERT, MODEL = '#257de0', '#f47230'
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'


# ------------------------------------------------------------------ métricas
def _r2(y, yhat) -> float:
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan')


def _errors(v_true, w_true, v_pred, w_pred) -> dict:
    m = {'n_samples': int(len(v_true))}
    for name, y, yhat in (('v', v_true, v_pred), ('w', w_true, w_pred)):
        m[f'mae_{name}'] = float(np.mean(np.abs(y - yhat)))
        m[f'rmse_{name}'] = float(np.sqrt(np.mean((y - yhat) ** 2)))
        m[f'r2_{name}'] = _r2(y, yhat)
        # Referencia trivial: predecir siempre la media -> el modelo debe mejorarla
        m[f'baseline_mae_{name}'] = float(np.mean(np.abs(y - y.mean())))
    turning = np.abs(w_true) > 0.1   # acierto en el sentido de giro
    m['w_sign_acc'] = (float(np.mean(np.sign(w_pred[turning]) == np.sign(w_true[turning])))
                       if turning.any() else float('nan'))
    return m


def compute_metrics(policy: ILPolicy, data: dict, indices: np.ndarray) -> dict:
    """Métricas en unidades físicas sobre ``indices``; ``near_obstacle`` repite
    las métricas solo con obstáculo a < 0.8 m por delante (donde se choca)."""
    scan = data['scan'][indices]
    v_true, w_true = data['v'][indices], data['w'][indices]
    v_pred, w_pred = policy.predict_batch(scan, data['goal'][indices])
    m = _errors(v_true, w_true, v_pred, w_pred)
    ang = scan_angles(policy.cfg.scan_size)
    front = sanitize_scan(scan, policy.cfg)[:, np.abs(ang) < math.radians(30)].min(axis=1)
    near = front < NEAR_OBSTACLE_DIST
    m['near_obstacle'] = (_errors(v_true[near], w_true[near], v_pred[near], w_pred[near])
                          if near.sum() >= 2 else None)
    return m


def measure_latency(policy: ILPolicy, n: int = 500) -> dict:
    obs = {'scan': np.full(policy.cfg.scan_size, 3.0, np.float32), 'goal': [2.0, 0.3]}
    for _ in range(20):
        policy.predict(obs)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        policy.predict(obs)
        times.append((time.perf_counter() - t0) * 1e3)
    return {'latency_ms_mean': float(np.mean(times)),
            'latency_ms_p95': float(np.percentile(times, 95))}


# ------------------------------------------------------------------ gráficas
def make_plots(policy: ILPolicy, data: dict, idx: np.ndarray, out_dir: str,
               history_csv: str = None, dt: float = 0.05) -> list:
    """loss.png, scatter.png, episodes.png y action_hist.png (requiere matplotlib)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'figure.dpi': 120, 'savefig.dpi': 150, 'font.size': 9, 'axes.titlesize': 10,
        'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
        'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
        'legend.frameon': False, 'lines.linewidth': 2})
    os.makedirs(out_dir, exist_ok=True)
    cfg = policy.cfg
    v, w = data['v'][idx], data['w'][idx]
    vp, wp = policy.predict_batch(data['scan'][idx], data['goal'][idx])
    files = []

    def save(fig, name):
        fig.tight_layout()
        files.append(os.path.join(out_dir, name))
        fig.savefig(files[-1])
        plt.close(fig)

    if history_csv and os.path.exists(history_csv):
        with open(history_csv) as f:
            rows = list(csv.DictReader(f))
        ep = [int(r['epoch']) for r in rows]
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.plot(ep, [float(r['train_loss']) for r in rows], color=EXPERT, label='train')
        ax.plot(ep, [float(r['val_loss']) for r in rows], color=MODEL, label='val')
        best = min(rows, key=lambda r: float(r['val_loss']))
        ax.axvline(int(best['epoch']), color=INK2, lw=1, ls='--')
        ax.annotate(f'mejor época {best["epoch"]}', (int(best['epoch']), float(best['val_loss'])),
                    xytext=(6, 12), textcoords='offset points', color=INK2, fontsize=8)
        ax.set(yscale='log', xlabel='época', ylabel='pérdida (normalizada)',
               title='Curvas de entrenamiento')
        ax.legend()
        save(fig, 'loss.png')

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, y, yp, lim, name, unit in ((axes[0], v, vp, cfg.v_max, 'v', 'm/s'),
                                       (axes[1], w, wp, cfg.w_max, 'w', 'rad/s')):
        lo = -lim if (name == 'w' or min(y.min(), yp.min()) < -0.02) else -0.02
        ax.scatter(y, yp, s=6, alpha=0.25, color=EXPERT, edgecolors='none')
        ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=1, ls='--')
        ax.set(xlim=(lo - 0.05 * lim, lim * 1.05), ylim=(lo - 0.05 * lim, lim * 1.05),
               aspect='equal', xlabel=f'{name} experto ({unit})', ylabel=f'{name} modelo ({unit})',
               title=f'{name}: modelo vs experto (MAE {np.mean(np.abs(y - yp)):.3f} {unit})')
    save(fig, 'scatter.png')

    ep = data['episode_id'][idx]
    ids = sorted(np.unique(ep), key=lambda e: -np.sum(ep == e))[:3]  # los más largos
    fig, axes = plt.subplots(2, len(ids), figsize=(4 * len(ids), 4.6), sharey='row',
                             squeeze=False)
    for j, e in enumerate(ids):
        m = ep == e
        t = np.arange(m.sum()) * dt
        for i, (y, yp, name) in enumerate(((v[m], vp[m], 'v (m/s)'), (w[m], wp[m], 'w (rad/s)'))):
            ax = axes[i, j]
            ax.plot(t, y, color=EXPERT, label='experto (Nav2)')
            ax.plot(t, yp, color=MODEL, label='modelo')
            if j == 0:
                ax.set_ylabel(name)
            if i == 0:
                ax.set_title(f'episodio {e}')
            else:
                ax.set_xlabel('tiempo (s)')
    axes[0, 0].legend(loc='lower right')
    save(fig, 'episodes.png')

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, y, yp, lim, name in ((axes[0], v, vp, cfg.v_max, 'v (m/s)'),
                                 (axes[1], w, wp, cfg.w_max, 'w (rad/s)')):
        bins = np.linspace(-lim, lim, 41)
        ax.hist(y, bins=bins, color=EXPERT, alpha=0.55, label='experto')
        ax.hist(yp, bins=bins, histtype='step', color=MODEL, linewidth=2, label='modelo')
        ax.set(xlabel=name, ylabel='muestras')
    axes[0].legend()
    axes[0].set_title('Distribución de acciones')
    save(fig, 'action_hist.png')
    return files


# ----------------------------------------------------------------------- CLI
def main(argv=None):
    from il_policy.dataset import load_npz, prepare_splits
    from il_policy.train import DEFAULTS, merge_config

    p = argparse.ArgumentParser(description='Evaluación offline de una política')
    p.add_argument('--model', required=True)
    p.add_argument('--data', required=True, nargs='+')
    p.add_argument('--split', choices=['test', 'val', 'train', 'all'], default='test')
    p.add_argument('--out', default=None, help='guardar métricas en JSON')
    p.add_argument('--plots', default=None, help='directorio donde guardar las gráficas')
    p.add_argument('--dt', type=float, default=0.05,
                   help='s entre muestras (il_data: una por cmd_vel de Nav2, 20 Hz)')
    args = p.parse_args(argv)

    policy = ILPolicy.load(args.model)
    train_args = merge_config(DEFAULTS, policy.meta.get('train_args') or {})
    data, (tr, va, te), _ = prepare_splits(load_npz(args.data, policy.cfg), policy.cfg,
                                           train_args)
    idx = (np.arange(len(data['v'])) if args.split == 'all'
           else {'train': tr, 'val': va, 'test': te}[args.split])

    metrics = compute_metrics(policy, data, idx)
    metrics.update(measure_latency(policy))
    metrics['split'] = args.split
    print(json.dumps(metrics, indent=2))
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(metrics, f, indent=2)
    if args.plots:
        history = os.path.join(os.path.dirname(os.path.abspath(args.model)), 'history.csv')
        for f in make_plots(policy, data, idx, args.plots, history, args.dt):
            print(f'Gráfica: {f}')


if __name__ == '__main__':
    main()
