#!/usr/bin/env python3
"""Reúne las métricas de una ejecución de ejecutar.sh en un único RESUMEN.md.

Busca recursivamente en la carpeta de resultados (y, si se indica, en models/):
  * eval_test.json          -> evaluación offline de un modelo (il_policy evaluate)
  * comparativa.json        -> comparación de modelos sobre el mismo test (ciclo 3)
  * crossval_summary.csv    -> validación cruzada de los experimentos finales (ciclo 4)
  * summary.json            -> episodios en bucle cerrado (il_control episode_runner)
  * tests/*.log             -> resultado de los tests de cada paquete

Uso (desde ros2_ws/):
  python3 scripts/resumen_resultados.py resultados/rapido [--models models]
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path


def fmt(x, nd=3):
    if x is None or x == '':
        return '-'
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if math.isnan(x):
        return '-'
    return f'{x:.{nd}f}'


def rel(p: Path, base: Path) -> str:
    try:
        return str(p.relative_to(base))
    except ValueError:
        return str(p)


def tabla(cabecera, filas):
    out = ['| ' + ' | '.join(cabecera) + ' |', '|' + '---|' * len(cabecera)]
    out += ['| ' + ' | '.join(str(c) for c in f) + ' |' for f in filas]
    return '\n'.join(out)


def seccion_tests(raiz: Path):
    logs = sorted((raiz / 'tests').glob('*.log'))
    if not logs:
        return None
    filas = []
    for log in logs:
        texto = log.read_text(errors='replace')
        m = re.findall(r'^=*\s*(\d+ (?:passed|failed|error).*?) in [\d.]+s', texto, re.M)
        estado = m[-1] if m else 'sin resumen (ver log)'
        ok = bool(m) and 'failed' not in estado and 'error' not in estado
        filas.append([log.stem, ('✅ ' if ok else '❌ ') + estado])
    return '## Tests por paquete\n\n' + tabla(['Paquete', 'Resultado'], filas)


def seccion_eval(raiz: Path, extra: list):
    filas = []
    for base in [raiz] + extra:
        for f in sorted(base.rglob('eval_test.json')):
            d = json.loads(f.read_text())
            filas.append([rel(f.parent, base.parent), d.get('n_samples', '-'),
                          fmt(d.get('mae_v')), fmt(d.get('baseline_mae_v')),
                          fmt(d.get('mae_w')), fmt(d.get('baseline_mae_w')),
                          fmt(d.get('r2_w')), fmt(d.get('w_sign_acc')),
                          fmt(d.get('latency_ms_mean'), 2)])
    if not filas:
        return None
    return ('## Evaluación offline en test (un modelo)\n\n'
            'MAE en m/s (v) y rad/s (w); *ref.* = MAE de predecir siempre la media.\n\n'
            + tabla(['Modelo', 'Muestras', 'MAE v', 'ref. v', 'MAE w', 'ref. w', 'R² w',
                     'Acierto signo w', 'Latencia (ms)'], filas))


def seccion_comparativa(raiz: Path, extra: list):
    partes = []
    for base in [raiz] + extra:
        for f in sorted(base.rglob('comparativa.json')):
            d = json.loads(f.read_text())
            filas = [[Path(m['modelo']).parent.name, m.get('arch'),
                      'sí' if m.get('camara') else 'no', 'sí' if m.get('lidar') else 'no',
                      m.get('parametros', '-'), fmt(m.get('mae_v')), fmt(m.get('mae_w')),
                      fmt(m.get('r2_w')), fmt(m.get('w_sign_acc')),
                      fmt(m.get('latencia_ms'), 2)] for m in d.get('modelos', [])]
            partes.append(f'**{rel(f.parent.parent, base.parent)}**\n\n' + tabla(
                ['Modelo', 'Arq.', 'Cámara', 'LiDAR', 'Parámetros', 'MAE v', 'MAE w',
                 'R² w', 'Acierto signo w', 'Latencia (ms)'], filas))
    if not partes:
        return None
    return ('## Comparación MLP vs CNN con cámara (ciclo 3, mismo test)\n\n'
            + '\n\n'.join(partes))


def seccion_crossval(raiz: Path, extra: list):
    partes = []
    for base in [raiz] + extra:
        for f in sorted(base.rglob('crossval_summary.csv')):
            if (f.parent.parent / 'crossval_summary.csv').exists():
                continue  # ya incluido en la tabla conjunta de la carpeta superior
            with f.open() as fh:
                filas = [[r['variante'], r.get('folds', '-'),
                          f"{fmt(r.get('mae_v_agrupado'))} ± {fmt(r.get('mae_v_std'))}",
                          f"{fmt(r.get('mae_w_agrupado'))} ± {fmt(r.get('mae_w_std'))}",
                          fmt(r.get('r2_w_agrupado')), fmt(r.get('w_sign_acc_agrupado')),
                          fmt(r.get('baseline_mae_w_agrupado'))]
                         for r in csv.DictReader(fh)]
            graf = f.parent / 'crossval.png'
            txt = f'**{rel(f.parent, base.parent)}**\n\n' + tabla(
                ['Variante', 'Particiones', 'MAE v', 'MAE w', 'R² w', 'Acierto signo w',
                 'ref. MAE w'], filas)
            if graf.exists():
                txt += f'\n\nGráfica: `{rel(graf, base.parent)}`'
            partes.append(txt)
    if not partes:
        return None
    return ('## Experimentos finales: validación cruzada por episodios (ciclo 4)\n\n'
            + '\n\n'.join(partes))


def seccion_bucle_cerrado(raiz: Path):
    filas = []
    for f in sorted(raiz.rglob('summary.json')):
        d = json.loads(f.read_text())
        if 'summary' not in d:
            continue
        s, m = d['summary'], d.get('meta', {})
        filas.append([f.parent.name, m.get('controller', '-'),
                      m.get('policy_label') or m.get('policy', '-'),
                      s.get('episodes'), fmt(s.get('success_rate'), 2),
                      s.get('collisions_total'), s.get('estop_events_total'),
                      fmt(s.get('time_s_mean_success'), 1),
                      fmt(s.get('path_length_m_mean_success'), 2),
                      fmt(s.get('path_efficiency_mean_success'), 2),
                      fmt(s.get('inference_ms_mean'), 2)])
    if not filas:
        return None
    return ('## Navegación en bucle cerrado (il_control)\n\n'
            'Tiempo, longitud y eficiencia se promedian solo sobre episodios con éxito.\n\n'
            + tabla(['Ejecución', 'Controlador', 'Política', 'Episodios', 'Éxito',
                     'Colisiones', 'Paradas seguridad', 'Tiempo (s)', 'Longitud (m)',
                     'Eficiencia', 'Inferencia (ms)'], filas))


def seccion_comparativa_bucle_cerrado(raiz: Path):
    """Tabla de il_control evaluation_report (ciclo 3), si existe."""
    for f in sorted(raiz.rglob('comparativa_bucle_cerrado.md')):
        cuerpo = f.read_text(encoding='utf-8').split('\n', 2)[-1].strip()
        graficas = [p.name for p in sorted(f.parent.glob('*.png'))]
        extra = (f"\n\nGráficas en `{rel(f.parent, raiz)}`: {', '.join(graficas)}"
                 if graficas else '')
        return ('## Comparativa en bucle cerrado: Nav2 vs políticas aprendidas (ciclo 3)\n\n'
                + cuerpo + extra)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('resultados', type=Path)
    ap.add_argument('--models', type=Path, action='append', default=[],
                    help='Carpetas adicionales con modelos ya entrenados (p. ej. models)')
    ap.add_argument('--titulo', default='Resultados NavIL')
    a = ap.parse_args()
    raiz = a.resultados.resolve()
    extra = [p.resolve() for p in a.models if p.exists()]
    secciones = [seccion_tests(raiz), seccion_eval(raiz, extra),
                 seccion_comparativa(raiz, extra), seccion_crossval(raiz, extra),
                 seccion_comparativa_bucle_cerrado(raiz), seccion_bucle_cerrado(raiz)]
    cuerpo = '\n\n'.join(s for s in secciones if s) or '_No se encontraron métricas._'
    salida = raiz / 'RESUMEN.md'
    salida.write_text(f'# {a.titulo}\n\nCarpeta: `{raiz}`\n\n{cuerpo}\n', encoding='utf-8')
    print(f'Resumen escrito en {salida}')


if __name__ == '__main__':
    main()
