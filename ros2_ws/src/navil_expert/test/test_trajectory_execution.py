"""Pruebas del flujo completo del generador sin Gazebo."""

import json
from unittest.mock import Mock, patch

from navil_expert.trajectory_generator import main
import pytest


def ejecutar_generador(argumentos, resultados, terminado, tiempos_ns=None):
    """Simula Nav2 y recoge los eventos publicados."""
    with (
        patch(
            'navil_expert.trajectory_generator.GoalSender'
        ) as clase_nodo,
        patch('navil_expert.trajectory_generator.rclpy.init'),
        patch(
            'navil_expert.trajectory_generator.rclpy.ok',
            return_value=True,
        ),
        patch('navil_expert.trajectory_generator.rclpy.shutdown'),
    ):
        nodo = clase_nodo.return_value
        publicador = nodo.create_publisher.return_value

        publicador.get_subscription_count.return_value = 1

        nodo.get_clock.return_value.now.return_value.nanoseconds = (
            1_000_000_000
        )

        if tiempos_ns is not None:
            nodo.get_clock.return_value.now.side_effect = [
                Mock(nanoseconds=valor) for valor in tiempos_ns
            ]

        nodo.send_goal.side_effect = resultados
        nodo.last_goal_terminated = terminado

        codigo = main(argumentos)

        eventos = [
            json.loads(llamada.args[0].data)
            for llamada in publicador.publish.call_args_list
        ]

        return codigo, eventos, nodo


@pytest.mark.parametrize(
    'continuar, terminado, numero_objetivos',
    [
        (False, True, 1),
        (True, False, 1),
        (True, True, 2),
    ],
)
def test_recuperacion_tras_fallo(
    continuar, terminado, numero_objetivos
):
    """Verifica que solo se continua cuando es seguro hacerlo."""
    argumentos = [
        '--waypoint', '0', '0', '0',
        '--waypoint', '1', '1', '90',
        '--goal-timeout', '5',
    ]

    if continuar:
        argumentos.append('--continue-on-failure')

    codigo, eventos, nodo = ejecutar_generador(
        argumentos,
        resultados=[False, True],
        terminado=terminado,
    )

    assert codigo == 1
    assert nodo.send_goal.call_count == numero_objetivos

    nombres = [evento['event'] for evento in eventos]

    assert nombres[:2] == [
        'episode_start',
        'episode_failed',
    ]

    if numero_objetivos == 2:
        assert nombres == [
            'episode_start',
            'episode_failed',
            'episode_start',
            'episode_success',
        ]
    else:
        assert len(nombres) == 2


def test_repeticiones_generan_episodios_unicos():
    """Comprueba cuatro episodios en dos repeticiones."""
    argumentos = [
        '--waypoint', '0', '0', '0',
        '--waypoint', '2', '3', '90',
        '--repetitions', '2',
    ]

    codigo, eventos, nodo = ejecutar_generador(
        argumentos,
        resultados=[True] * 4,
        terminado=True,
    )

    assert codigo == 0
    assert nodo.send_goal.call_count == 4

    inicios = [
        evento for evento in eventos
        if evento['event'] == 'episode_start'
    ]

    exitos = [
        evento for evento in eventos
        if evento['event'] == 'episode_success'
    ]

    assert len(inicios) == 4
    assert len(exitos) == 4

    identificadores = [
        evento['episode_id'] for evento in inicios
    ]

    assert len(set(identificadores)) == 4

    assert [evento['repetition'] for evento in inicios] == [
        1, 1, 2, 2
    ]

    assert identificadores[0].endswith('_001')
    assert identificadores[-1].endswith('_004')


def test_dry_run_sin_iniciar_ros(tmp_path, capsys):
    """Comprueba la vista previa de un escenario sin iniciar ROS."""
    archivo = tmp_path / 'escenarios.yaml'

    archivo.write_text(
        'escenarios:\n'
        '  prueba:\n'
        '    waypoints:\n'
        '      - {x: 1.0, y: 2.0, yaw: 90}\n'
        '      - {x: -3.0, y: 4.0, yaw: -90}\n',
        encoding='utf-8',
    )

    argumentos = [
        '--scenario', 'prueba',
        '--scenarios-file', str(archivo),
        '--repetitions', '2',
        '--dry-run',
    ]

    with patch(
        'navil_expert.trajectory_generator.rclpy.init'
    ) as iniciar_ros:
        codigo = main(argumentos)

    salida = capsys.readouterr().out
    episodios = [
        linea for linea in salida.splitlines()
        if linea.startswith('Episodio ')
    ]

    assert codigo == 0
    assert len(episodios) == 4
    assert '2 objetivos, 2 repeticiones, 4 episodios' in salida
    assert 'x=1.000, y=2.000, yaw=90.0' in salida
    assert 'x=-3.000, y=4.000, yaw=-90.0' in salida
    assert 'Episodio 4: repeticion 2, waypoint 2' in salida

    iniciar_ros.assert_not_called()


@pytest.mark.parametrize(
    'exito, evento_final, resultado, codigo_esperado',
    [
        (True, 'episode_success', 'success', 0),
        (False, 'episode_failed', 'failed', 1),
    ],
)
def test_metricas_de_episodio(
    exito, evento_final, resultado, codigo_esperado
):
    """Comprueba resultado y duracion de un episodio."""
    codigo, eventos, nodo = ejecutar_generador(
        ['--waypoint', '1', '2', '90'],
        resultados=[exito],
        terminado=True,
        tiempos_ns=[
            1_000_000_000,
            1_000_000_000,
            4_250_000_000,
            4_250_000_000,
        ],
    )

    assert codigo == codigo_esperado
    assert nodo.send_goal.call_count == 1
    assert len(eventos) == 2

    inicio, fin = eventos

    assert inicio['event'] == 'episode_start'
    assert fin['event'] == evento_final
    assert fin['outcome'] == resultado
    assert fin['duration_sec'] == pytest.approx(3.25)

    assert inicio['episode_id'] == fin['episode_id']
    assert fin['goal']['x'] == 1.0
    assert fin['goal']['y'] == 2.0
    assert fin['goal']['yaw_deg'] == 90.0


def test_guardar_informe_tras_interrupcion(tmp_path):
    """Guarda un informe parcial cuando falla el primer objetivo."""
    ruta = tmp_path / 'informe.json'

    codigo, eventos, nodo = ejecutar_generador(
        [
            '--waypoint', '0', '0', '0',
            '--waypoint', '1', '1', '0',
            '--report-file', str(ruta),
        ],
        resultados=[False],
        terminado=True,
        tiempos_ns=[
            1_000_000_000,
            1_000_000_000,
            4_000_000_000,
            4_000_000_000,
        ],
    )

    informe = json.loads(ruta.read_text(encoding='utf-8'))

    assert codigo == 1
    assert nodo.send_goal.call_count == 1
    assert len(eventos) == 2
    assert informe['episodes_planned'] == 2
    assert informe['episodes_executed'] == 1
    assert informe['successes'] == 0
    assert informe['failures'] == 1
    assert informe['total_duration_sec'] == 3.0


def test_informe_con_continuacion_tras_fallo(tmp_path):
    """Incluye el fallo y el exito posterior en el informe."""
    ruta = tmp_path / 'informe.json'

    codigo, eventos, nodo = ejecutar_generador(
        [
            '--waypoint', '0', '0', '0',
            '--waypoint', '1', '1', '90',
            '--continue-on-failure',
            '--report-file', str(ruta),
        ],
        resultados=[False, True],
        terminado=True,
        tiempos_ns=[
            1_000_000_000,
            1_000_000_000,
            3_000_000_000,
            3_000_000_000,
            4_000_000_000,
            4_000_000_000,
            7_000_000_000,
            7_000_000_000,
        ],
    )

    informe = json.loads(ruta.read_text(encoding='utf-8'))

    assert codigo == 1
    assert nodo.send_goal.call_count == 2
    assert len(eventos) == 4
    assert informe['episodes_planned'] == 2
    assert informe['episodes_executed'] == 2
    assert informe['successes'] == 1
    assert informe['failures'] == 1
    assert informe['success_rate'] == 50.0
    assert informe['total_duration_sec'] == 5.0
    assert informe['mean_duration_sec'] == 2.5
    assert [
        episodio['outcome']
        for episodio in informe['episodes']
    ] == ['failed', 'success']
