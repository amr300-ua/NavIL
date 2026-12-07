"""Pruebas del flujo completo del generador sin Gazebo."""

import json
from unittest.mock import patch

from navil_expert.trajectory_generator import main
import pytest


def ejecutar_generador(argumentos, resultados, terminado):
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
