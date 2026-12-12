"""Pruebas de comparacion de informes."""

import json

from navil_expert.compare_reports import comparar_informes, main
from navil_expert.reporting import construir_informe
import pytest


def crear_informe_prueba(tmp_path, nombre, resultados):
    """Crea un informe JSON para las pruebas."""
    episodios = [
        {
            'episode_id': f'prueba_{indice:03d}',
            'outcome': resultado,
            'duration_sec': 10.0,
        }
        for indice, resultado in enumerate(resultados, 1)
    ]

    informe = construir_informe(
        'ruta_validada', 1, 2, episodios
    )

    ruta = tmp_path / nombre
    ruta.write_text(json.dumps(informe), encoding='utf-8')
    return ruta


def test_comparacion_de_dos_informes(tmp_path):
    """Compara dos ejecuciones con distintos resultados."""
    primero = crear_informe_prueba(
        tmp_path, 'primero.json', ['success', 'failed']
    )
    segundo = crear_informe_prueba(
        tmp_path, 'segundo.json', ['success', 'success']
    )

    resultados = comparar_informes([primero, segundo])

    assert len(resultados) == 2
    assert resultados[0]['tasa_exito'] == 50.0
    assert resultados[1]['tasa_exito'] == 100.0
    assert resultados[0]['duracion_media'] == 10.0


def test_requiere_dos_informes():
    """Rechaza comparaciones con menos de dos informes."""
    with pytest.raises(ValueError, match='al menos dos'):
        comparar_informes(['solo.json'])


def test_comparador_muestra_tabla(tmp_path, capsys):
    """Comprueba la salida de la herramienta."""
    primero = crear_informe_prueba(
        tmp_path, 'primero.json', ['success', 'failed']
    )
    segundo = crear_informe_prueba(
        tmp_path, 'segundo.json', ['success', 'success']
    )

    codigo = main([str(primero), str(segundo)])
    salida = capsys.readouterr().out

    assert codigo == 0
    assert 'primero.json' in salida
    assert 'segundo.json' in salida
    assert '50.00' in salida
    assert '100.00' in salida
