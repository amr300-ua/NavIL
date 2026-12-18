"""Tabla y gráficas de la evaluación comparativa en bucle cerrado (ciclo 3).

Lee todos los ``episodes.csv`` que haya bajo las carpetas indicadas (los
escribe ``episode_runner``), agrupa por escenario y controlador y genera:

* ``comparativa_bucle_cerrado.csv`` / ``.json``: una fila por escenario y
  controlador.
* ``comparativa_bucle_cerrado.md``: la misma tabla en Markdown, para la memoria.
* ``exito.png``, ``tiempo.png`` y ``seguridad.png``: gráficas (si hay matplotlib).

Solo cuentan los tramos evaluados (no los de aproximación). La tasa de éxito
se da con su intervalo de Wilson al 95 %: con 5-10 repeticiones por escenario
el intervalo es ancho y conviene mostrarlo para no sobreinterpretar
diferencias pequeñas.

    ros2 run il_control evaluation_report resultados/evaluacion --out resultados/evaluacion
"""

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

NAV2_LABELS = ('nav2', 'experto', 'expert')
# Paleta categórica validada (orden fijo; ver skill dataviz): azul, naranja, aguamarina
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Intervalo de Wilson al 95 % para una proporción k/n."""
    if n == 0:
        return math.nan, math.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


def read_episodes(roots: Sequence[str]) -> List[dict]:
    rows = []
    for root in roots:
        for f in sorted(Path(root).expanduser().rglob('episodes.csv')):
            with f.open(encoding='utf-8') as fh:
                for r in csv.DictReader(fh):
                    if str(r.get('evaluated', 'True')).lower() in ('false', '0'):
                        continue
                    r['_run'] = f.parent.name
                    rows.append(r)
    return rows


def controller_order(labels) -> List[str]:
    labels = sorted(set(labels))
    first = [lb for lb in labels if lb.lower() in NAV2_LABELS]
    return first + [lb for lb in labels if lb not in first]


def _mean_std(xs) -> Tuple[Optional[float], Optional[float]]:
    xs = [x for x in xs if math.isfinite(x)]
    if not xs:
        return None, None
    return float(np.mean(xs)), (float(np.std(xs, ddof=1)) if len(xs) > 1 else None)


def aggregate(rows: List[dict]) -> List[dict]:
    groups: Dict[Tuple[str, str], List[dict]] = {}
    for r in rows:
        groups.setdefault((r['scenario'], r.get('policy') or r['controller']), []).append(r)
    out = []
    for (sc, ctl), rs in groups.items():
        n = len(rs)
        ok = [r for r in rs if str(r['success']).lower() == 'true']
        lo, hi = wilson(len(ok), n)
        t_m, t_s = _mean_std([_f(r['time_s']) for r in ok])
        l_m, l_s = _mean_std([_f(r['path_length_m']) for r in ok])
        e_m, _ = _mean_std([_f(r['path_efficiency']) for r in ok])
        lat_m, _ = _mean_std([_f(r['inference_ms_mean']) for r in rs])
        p95 = [_f(r['inference_ms_p95']) for r in rs if math.isfinite(_f(r['inference_ms_p95']))]
        dmin = [_f(r['min_obstacle_dist_m']) for r in rs
                if math.isfinite(_f(r['min_obstacle_dist_m']))]
        sh = [(int(_f(r.get('shadow_samples', 0)) or 0), _f(r.get('shadow_mae_v')),
               _f(r.get('shadow_mae_w'))) for r in rs]
        sh = [s for s in sh if s[0] > 0 and math.isfinite(s[1])]
        ns = sum(s[0] for s in sh)
        outcomes = {}
        for r in rs:
            outcomes[r['outcome']] = outcomes.get(r['outcome'], 0) + 1
        out.append({
            'escenario': sc, 'controlador': ctl, 'tramos': n,
            'exitos': len(ok), 'tasa_exito': len(ok) / n if n else None,
            'ic95_bajo': lo, 'ic95_alto': hi,
            'colisiones': int(sum(_f(r['collisions']) for r in rs)),
            'tramos_con_colision': sum(_f(r['collisions']) > 0 for r in rs),
            'paradas_seguridad': int(sum(_f(r['estop_events']) for r in rs)),
            'tiempo_s_media': t_m, 'tiempo_s_std': t_s,
            'longitud_m_media': l_m, 'longitud_m_std': l_s,
            'eficiencia_media': e_m,
            'dist_min_obstaculo_m': min(dmin) if dmin else None,
            'inferencia_ms_media': lat_m,
            'inferencia_ms_p95_max': max(p95) if p95 else None,
            'sombra_muestras': ns,
            'sombra_mae_v': sum(s[0] * s[1] for s in sh) / ns if ns else None,
            'sombra_mae_w': sum(s[0] * s[2] for s in sh) / ns if ns else None,
            'resultados': outcomes,
        })
    order = controller_order(r['controlador'] for r in out)
    out.sort(key=lambda r: (r['escenario'], order.index(r['controlador'])))
    return out


def _fmt(x, nd=2, pct=False):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return '-'
    return f'{100 * x:.0f} %' if pct else f'{x:.{nd}f}'


def to_markdown(table: List[dict]) -> str:
    head = ['Escenario', 'Controlador', 'Tramos', 'Éxito (IC 95 %)', 'Colisiones',
            'Paradas seg.', 'Tiempo (s)', 'Longitud (m)', 'Eficiencia', 'Dist. mín. (m)',
            'Inferencia (ms)', 'MAE sombra v / w']
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for r in table:
        ic = (f"{_fmt(r['tasa_exito'], pct=True)} ({_fmt(r['ic95_bajo'], pct=True)}–"
              f"{_fmt(r['ic95_alto'], pct=True)})")
        tm = (_fmt(r['tiempo_s_media'], 1) + (f" ± {_fmt(r['tiempo_s_std'], 1)}"
                                              if r['tiempo_s_std'] is not None else ''))
        lm = (_fmt(r['longitud_m_media'], 2) + (f" ± {_fmt(r['longitud_m_std'], 2)}"
                                                if r['longitud_m_std'] is not None else ''))
        mae = (f"{_fmt(r['sombra_mae_v'], 3)} / {_fmt(r['sombra_mae_w'], 3)}"
               if r['sombra_muestras'] else '-')
        lines.append('| ' + ' | '.join([
            r['escenario'], r['controlador'], str(r['tramos']), ic,
            f"{r['colisiones']} ({r['tramos_con_colision']} tramos)",
            str(r['paradas_seguridad']), tm, lm, _fmt(r['eficiencia_media']),
            _fmt(r['dist_min_obstaculo_m']), _fmt(r['inferencia_ms_media']), mae]) + ' |')
    note = ('\nTiempo, longitud y eficiencia: media ± desviación sobre los tramos con éxito. '
            '"Paradas seg.": veces que la capa de seguridad detuvo el avance por un '
            'obstáculo (casi colisiones). "MAE sombra": error de la política frente a Nav2 '
            'mientras conduce Nav2 (misma etiqueta que el dataset).\n')
    return '\n'.join(lines) + '\n' + note


def plot(table: List[dict], out: Path) -> List[Path]:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    scen = sorted({r['escenario'] for r in table})
    ctls = controller_order(r['controlador'] for r in table)
    color = {c: COLORS[i % len(COLORS)] for i, c in enumerate(ctls)}
    get = {(r['escenario'], r['controlador']): r for r in table}
    x = np.arange(len(scen))
    width = 0.8 / max(1, len(ctls))
    files = []
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.edgecolor': '#9c9c9c',
                         'axes.labelcolor': '#333333', 'xtick.color': '#555555',
                         'ytick.color': '#555555'})

    def bars(metric, ylabel, fname, scale=1.0, err=None, fmt='{:.0f}', ylim=None, title=''):
        fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(scen) + 2), 3.8))
        for i, c in enumerate(ctls):
            vals, errs = [], [[], []]
            for s in scen:
                r = get.get((s, c))
                v = r.get(metric) if r else None
                vals.append(scale * v if v is not None else np.nan)
                if err and r and v is not None:
                    lo, hi = err(r)
                    errs[0].append(max(0, scale * v - scale * lo))
                    errs[1].append(max(0, scale * hi - scale * v))
                else:
                    errs[0].append(0)
                    errs[1].append(0)
            pos = x - 0.4 + width * (i + 0.5)
            b = ax.bar(pos, vals, width * 0.92, color=color[c], label=c, zorder=2,
                       yerr=errs if err else None, capsize=3,
                       error_kw={'elinewidth': 1, 'ecolor': '#555555'})
            for rect, v, up in zip(b, vals, errs[1]):  # valor visible: el color no basta
                if np.isfinite(v):
                    ax.annotate(fmt.format(v), (rect.get_x() + rect.get_width() / 2, v + up),
                                xytext=(0, 3), textcoords='offset points', ha='center',
                                fontsize=8, color='#333333')
        ax.set_xticks(x)
        ax.set_xticklabels(scen)
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        ax.grid(axis='y', color='#e6e6e6', zorder=0)
        ax.set_title(title, loc='left', fontsize=11, color='#222222', pad=26)
        ax.legend(frameon=False, ncol=len(ctls), loc='lower left', fontsize=9,
                  bbox_to_anchor=(0, 1.0), borderaxespad=0.2, handlelength=1.2)
        fig.tight_layout()
        p = out / fname
        fig.savefig(p, dpi=150)
        plt.close(fig)
        files.append(p)

    bars('tasa_exito', 'Tramos con éxito (%)', 'exito.png', 100,
         err=lambda r: (r['ic95_bajo'], r['ic95_alto']), ylim=(0, 110),
         title='Tasa de éxito por escenario (barras: IC 95 % de Wilson)')
    bars('tiempo_s_media', 'Tiempo hasta el objetivo (s)', 'tiempo.png', fmt='{:.1f}',
         err=lambda r: (r['tiempo_s_media'] - (r['tiempo_s_std'] or 0),
                        r['tiempo_s_media'] + (r['tiempo_s_std'] or 0)),
         title='Tiempo por tramo con éxito (media ± desviación)')
    for r in table:
        r['_seg_por_tramo'] = (r['colisiones'] + r['paradas_seguridad']) / max(1, r['tramos'])
    bars('_seg_por_tramo', 'Eventos por tramo', 'seguridad.png', fmt='{:.2f}',
         title='Colisiones + paradas de seguridad por tramo')
    for r in table:
        r.pop('_seg_por_tramo', None)
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description='Comparativa de la evaluación en bucle cerrado')
    ap.add_argument('roots', nargs='+', help='carpetas con resultados del runner')
    ap.add_argument('--out', default=None, help='carpeta de salida (por defecto, la primera)')
    a = ap.parse_args(argv)
    out = Path(a.out or a.roots[0]).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rows = read_episodes(a.roots)
    if not rows:
        print('No hay episodios evaluados (episodes.csv) en', a.roots)
        raise SystemExit(1)
    table = aggregate(rows)
    with (out / 'comparativa_bucle_cerrado.csv').open('w', newline='', encoding='utf-8') as f:
        keys = [k for k in table[0] if k != 'resultados']
        w = csv.DictWriter(f, fieldnames=keys + ['resultados'])
        w.writeheader()
        for r in table:
            w.writerow({**r, 'resultados': json.dumps(r['resultados'])})
    (out / 'comparativa_bucle_cerrado.json').write_text(
        json.dumps(table, indent=2, ensure_ascii=False), encoding='utf-8')
    md = to_markdown(table)
    (out / 'comparativa_bucle_cerrado.md').write_text(
        '# Evaluación comparativa en bucle cerrado\n\n' + md, encoding='utf-8')
    figs = plot(table, out)
    print(md)
    print(f"Tabla en {out / 'comparativa_bucle_cerrado.md'}"
          + (f" | gráficas: {', '.join(p.name for p in figs)}" if figs else ''))


if __name__ == '__main__':
    main()
