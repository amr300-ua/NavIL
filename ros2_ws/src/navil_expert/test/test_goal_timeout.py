
"""Pruebas del tiempo maximo de navegacion."""

from unittest.mock import Mock, patch

from builtin_interfaces.msg import Time
from navil_expert.goal_sender import GoalSender


def test_cancelar_objetivo_al_agotar_tiempo():
    """Comprueba que se solicita cancelar un objetivo bloqueado."""
    nodo = Mock()

    nodo.get_clock.return_value.now.return_value.to_msg.return_value = (
        Time()
    )

    nodo.action_client.wait_for_server.return_value = True

    objetivo = Mock()
    objetivo.accepted = True

    # Simulamos que Nav2 no termina dentro del tiempo maximo.
    resultado = objetivo.get_result_async.return_value
    resultado.done.return_value = False

    # Simulamos que Nav2 acepta la solicitud de cancelacion.
    cancelacion = objetivo.cancel_goal_async.return_value
    cancelacion.done.return_value = True
    cancelacion.result.return_value.goals_canceling = [Mock()]

    envio = nodo.action_client.send_goal_async.return_value
    envio.result.return_value = objetivo

    with patch(
        'navil_expert.goal_sender.rclpy.spin_until_future_complete'
    ) as esperar:
        exito = GoalSender.send_goal(
            nodo,
            1.0,
            2.0,
            90.0,
            timeout_sec=0.1
        )

    assert exito is False

    # El objetivo se envio y se compartio con el resto de modulos.
    nodo.action_client.send_goal_async.assert_called_once()
    nodo.goal_publisher.publish.assert_called_once()

    # Se solicito cancelar la navegacion.
    objetivo.cancel_goal_async.assert_called_once()

    # La espera del resultado utilizo el tiempo configurado.
    assert esperar.call_args_list[1].kwargs['timeout_sec'] == 0.1

    # No podemos continuar si Nav2 no confirma el fin del objetivo.
    assert nodo.last_goal_terminated is False
