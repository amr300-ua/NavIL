"""Comparacion de informes JSON del experto."""

import argparse
import json
from pathlib import Path


def comparar_informes(rutas):
    """Carga informes y extrae sus metricas principales."""
    if len(rutas) < 2:
        raise ValueError('Se necesitan al menos dos informes.')

    campos = {
        'scenario',
        'episodes_planned',
        'episodes_executed',
        'successes',
        'failures',
        'success_rate',
        'total_duration_sec',
        'mean_duration_sec',
    }

    resultados = []

    for archivo in rutas:
        ruta = Path(archivo)

        with ruta.open('r', encoding='utf-8') as fichero:
            datos = json.load(fichero)

        if not isinstance(datos, dict):
            raise ValueError(f'Informe no valido: {ruta}')

        faltantes = campos - datos.keys()

        if faltantes:
            raise ValueError(
                f'{ruta}: faltan campos {sorted(faltantes)}'
            )

        resultados.append({
            'archivo': ruta.name,
            'escenario': datos['scenario'],
            'planificados': datos['episodes_planned'],
            'ejecutados': datos['episodes_executed'],
            'exitos': datos['successes'],
            'fallos': datos['failures'],
            'tasa_exito': datos['success_rate'],
            'duracion_total': datos['total_duration_sec'],
            'duracion_media': datos['mean_duration_sec'],
        })

    return resultados


def main(args=None):
    """Muestra una tabla comparativa en la terminal."""
    parser = argparse.ArgumentParser(
        description='Comparar informes JSON de NavIL.'
    )

    parser.add_argument(
        'informes',
        nargs='+',
        help='Rutas de los informes JSON.'
    )

    argumentos = parser.parse_args(args)

    try:
        resultados = comparar_informes(argumentos.informes)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(
        f'{"Archivo":<25} {"Escenario":<18} '
        f'{"Episodios":>10} {"Exito %":>10} {"Media (s)":>12}'
    )

    for fila in resultados:
        print(
            f"{fila['archivo']:<25} "
            f"{fila['escenario']:<18} "
            f"{fila['ejecutados']:>4}/{fila['planificados']:<5} "
            f"{fila['tasa_exito']:>10.2f} "
            f"{fila['duracion_media']:>12.2f}"
        )

    configuraciones = {
        (fila['escenario'], fila['planificados'])
        for fila in resultados
    }

    if len(configuraciones) > 1:
        print(
            '\nAviso: los informes corresponden a escenarios '
            'o cantidades de episodios diferentes.'
        )

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
