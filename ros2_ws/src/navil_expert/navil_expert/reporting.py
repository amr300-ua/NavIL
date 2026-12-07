"""Generacion de informes de ejecucion del experto."""

import json
from pathlib import Path

from navil_expert.quality import analizar_calidad


def construir_informe(
    escenario, repeticiones, total_objetivos, episodios,
    duracion_minima=2.0
):
    """Calcula las metricas de una ejecucion de navegacion."""
    ejecutados = len(episodios)
    exitosos = sum(
        episodio['outcome'] == 'success'
        for episodio in episodios
    )
    fallidos = sum(
        episodio['outcome'] == 'failed'
        for episodio in episodios
    )

    duracion_total = sum(
        episodio['duration_sec']
        for episodio in episodios
    )

    informe = {
        'scenario': escenario,
        'repetitions': repeticiones,
        'episodes_planned': total_objetivos * repeticiones,
        'episodes_executed': ejecutados,
        'successes': exitosos,
        'failures': fallidos,
        'success_rate': round(
            100.0 * exitosos / ejecutados, 2
        ) if ejecutados else 0.0,
        'total_duration_sec': round(duracion_total, 3),
        'mean_duration_sec': round(
            duracion_total / ejecutados, 3
        ) if ejecutados else 0.0,
        'episodes': episodios,
    }

    informe['quality'] = analizar_calidad(
        informe,
        duracion_minima=duracion_minima
    )

    return informe


def guardar_informe(informe, ruta_archivo):
    """Guarda el informe en un archivo JSON."""
    ruta = Path(ruta_archivo)

    if ruta.suffix.lower() != '.json':
        raise ValueError('El informe debe tener extension .json.')

    ruta.parent.mkdir(parents=True, exist_ok=True)

    ruta.write_text(
        json.dumps(informe, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )

    return ruta
