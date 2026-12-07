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
