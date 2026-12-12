"""Comprobaciones de calidad de los informes del experto."""

import math


def analizar_calidad(informe, duracion_minima=2.0):
    """Analiza un informe y devuelve avisos de calidad."""
    if not isinstance(informe, dict):
        raise ValueError('El informe debe ser un diccionario.')

    if not math.isfinite(duracion_minima) or duracion_minima < 0:
        raise ValueError('La duracion minima debe ser finita y no negativa.')

    necesarios = (
        'episodes_planned',
        'episodes_executed',
        'successes',
        'failures',
        'episodes',
    )

    for campo in necesarios:
        if campo not in informe:
            raise ValueError(f'Falta el campo {campo}.')

    episodios = informe['episodes']
    planificados = informe['episodes_planned']
    ejecutados = informe['episodes_executed']
    exitos = informe['successes']
    fallos = informe['failures']

    if not isinstance(episodios, list):
        raise ValueError('episodes debe ser una lista.')

    if any(
        not isinstance(valor, int) or isinstance(valor, bool) or valor < 0
        for valor in (planificados, ejecutados, exitos, fallos)
    ):
        raise ValueError('Los contadores deben ser enteros no negativos.')

    if (
        ejecutados != len(episodios)
        or exitos + fallos != ejecutados
        or ejecutados > planificados
    ):
        raise ValueError('Los contadores del informe no son coherentes.')

    avisos = []

    if ejecutados == 0:
        avisos.append('No se ha ejecutado ningun episodio.')

    if ejecutados < planificados:
        avisos.append(
            f'Ejecucion incompleta: {ejecutados}/{planificados} episodios.'
        )

    if fallos:
        avisos.append(f'Se han producido {fallos} episodios fallidos.')

    for episodio in episodios:
        if not isinstance(episodio, dict):
            raise ValueError('Cada episodio debe ser un diccionario.')

        identificador = episodio.get('episode_id', 'desconocido')
        resultado = episodio.get('outcome')
        duracion = episodio.get('duration_sec')

        if resultado not in ('success', 'failed'):
            raise ValueError(f'Estado invalido en {identificador}.')

        if (
            isinstance(duracion, bool)
            or not isinstance(duracion, (int, float))
            or not math.isfinite(duracion)
            or duracion < 0
        ):
            raise ValueError(f'Duracion invalida en {identificador}.')

        if duracion < duracion_minima:
            avisos.append(
                f'Episodio {identificador}: '
                f'duracion corta ({duracion:.2f} s).'
            )

    return {
        'status': 'review' if avisos else 'ok',
        'warnings': avisos,
        'episodes_checked': ejecutados,
    }
