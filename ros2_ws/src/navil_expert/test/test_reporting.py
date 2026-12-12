"""Pruebas de los informes de ejecucion."""

import json

from navil_expert.reporting import construir_informe, guardar_informe


def test_informe_con_exitos_y_fallos():
    """Comprueba el calculo de las metricas."""
    episodios = [
        {
            'episode_id': 'abc_001',
            'outcome': 'success',
            'duration_sec': 10.0,
        },
        {
            'episode_id': 'abc_002',
            'outcome': 'failed',
            'duration_sec': 15.0,
        },
    ]

    informe = construir_informe(
        'prueba', 1, 2, episodios
    )

    assert informe['episodes_planned'] == 2
    assert informe['episodes_executed'] == 2
    assert informe['successes'] == 1
    assert informe['failures'] == 1
    assert informe['success_rate'] == 50.0
    assert informe['total_duration_sec'] == 25.0
    assert informe['mean_duration_sec'] == 12.5
    assert informe['episodes'] == episodios


def test_informe_sin_episodios():
    """Evita divisiones por cero."""
    informe = construir_informe(
        'prueba', 2, 3, []
    )

    assert informe['episodes_planned'] == 6
    assert informe['episodes_executed'] == 0
    assert informe['success_rate'] == 0.0
    assert informe['mean_duration_sec'] == 0.0


def test_guardar_informe_json(tmp_path):
    """Comprueba que el informe se guarda correctamente."""
    informe = construir_informe(
        'prueba', 1, 1, [
            {
                'episode_id': 'abc_001',
                'outcome': 'success',
                'duration_sec': 3.0,
            }
        ]
    )

    ruta = tmp_path / 'resultados' / 'informe.json'
    guardar_informe(informe, ruta)

    assert ruta.exists()

    datos = json.loads(ruta.read_text(encoding='utf-8'))

    assert datos['scenario'] == 'prueba'
    assert datos['successes'] == 1
    assert datos['total_duration_sec'] == 3.0


def test_informe_incluye_calidad_correcta():
    """Comprueba que una ejecucion valida tiene calidad ok."""
    informe = construir_informe(
        'prueba', 1, 1, [
            {
                'episode_id': 'abc_001',
                'outcome': 'success',
                'duration_sec': 12.0,
            }
        ]
    )

    assert informe['quality']['status'] == 'ok'
    assert informe['quality']['warnings'] == []
    assert informe['quality']['episodes_checked'] == 1


def test_informe_parcial_guarda_avisos(tmp_path):
    """Comprueba que el JSON conserva los avisos de calidad."""
    informe = construir_informe(
        'prueba', 1, 3, [
            {
                'episode_id': 'abc_001',
                'outcome': 'failed',
                'duration_sec': 0.5,
            }
        ]
    )

    ruta = tmp_path / 'informe.json'
    guardar_informe(informe, ruta)

    datos = json.loads(ruta.read_text(encoding='utf-8'))
    calidad = datos['quality']

    assert calidad['status'] == 'review'
    assert calidad['episodes_checked'] == 1
    assert len(calidad['warnings']) == 3

    assert any(
        'incompleta' in aviso
        for aviso in calidad['warnings']
    )

    assert any(
        'fallidos' in aviso
        for aviso in calidad['warnings']
    )

    assert any(
        'corta' in aviso
        for aviso in calidad['warnings']
    )
