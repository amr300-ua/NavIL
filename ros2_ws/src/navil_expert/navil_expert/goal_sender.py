import argparse
import math
import time

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node


class GoalSender(Node):

    def __init__(self):
        super().__init__('goal_sender')
        # Indica si Nav2 ha confirmado el fin del ultimo objetivo.
        self.last_goal_terminated = False
        # Cliente para enviar destinos a Nav2.
        self.action_client = ActionClient(
            self,
            NavigateToPose,
            '/navigate_to_pose'
        )

        # Publicador para comunicar el objetivo a los otros módulos.
        self.goal_publisher = self.create_publisher(
            PoseStamped,
            '/navil/goal_pose',
            10
        )

    def _wait_for_goal_subscribers(self, timeout_sec):
        """Espera (como mucho timeout_sec) a que alguien escuche /navil/goal_pose."""
        deadline = time.monotonic() + timeout_sec
        while (self.goal_publisher.get_subscription_count() == 0
               and time.monotonic() < deadline):
            rclpy.spin_once(self, timeout_sec=0.1)
        if self.goal_publisher.get_subscription_count() == 0:
            self.get_logger().warn(
                'Nadie escucha /navil/goal_pose; se publica igualmente.')

    def send_goal(self, x, y, yaw_deg, timeout_sec=180.0):
        self.last_goal_terminated = False
        self.get_logger().info('Esperando al servidor de Nav2...')

        if not self.action_client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error('Nav2 no está disponible.')
            return False

        # Construimos el objetivo en el sistema de coordenadas del mapa.
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.header.stamp = self.get_clock().now().to_msg()

        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)

        # Convertimos el ángulo en grados a un cuaternión.
        yaw = math.radians(yaw_deg)
        pose.pose.orientation.z = math.sin(yaw / 2.0)
        pose.pose.orientation.w = math.cos(yaw / 2.0)

        # Enviamos la solicitud de navegación.
        goal = NavigateToPose.Goal()
        goal.pose = pose

        self.get_logger().info(
            f'Enviando objetivo: x={x:.2f}, y={y:.2f}, yaw={yaw_deg:.1f}°'
        )

        future = self.action_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future)

        goal_handle = future.result()

        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error('Nav2 ha rechazado el objetivo.')
            return False

        self.get_logger().info('Objetivo aceptado por Nav2.')

        # Compartimos el objetivo con los módulos de datos y control.
        # Un único mensaje se puede perder si el grabador (il_data) o el
        # nodo de control aún no han descubierto este proceso, así que
        # esperamos a que haya suscriptores y repetimos el objetivo cada
        # segundo mientras dura la navegación.
        self._wait_for_goal_subscribers(timeout_sec=3.0)
        self.goal_publisher.publish(pose)
        self.get_logger().info('Objetivo publicado en /navil/goal_pose.')
        republish_timer = self.create_timer(
            1.0, lambda: self.goal_publisher.publish(pose))
        # Esperamos el resultado con un tiempo maximo.
        result_future = goal_handle.get_result_async()

        self.get_logger().info(
            f'Tiempo maximo de navegacion: {timeout_sec:.1f} segundos.'
        )

        rclpy.spin_until_future_complete(
            self,
            result_future,
            timeout_sec=timeout_sec
        )
        self.destroy_timer(republish_timer)

        # Si Nav2 no ha respondido a tiempo, pedimos cancelar.
        if not result_future.done():
            self.get_logger().error(
                f'Tiempo de navegacion agotado ({timeout_sec:.1f} s).'
            )

            cancel_future = goal_handle.cancel_goal_async()

            rclpy.spin_until_future_complete(
                self,
                cancel_future,
                timeout_sec=5.0
            )

            if cancel_future.done():
                respuesta = cancel_future.result()

                if respuesta is not None and respuesta.goals_canceling:
                    self.get_logger().warn(
                        'Nav2 ha aceptado la solicitud de cancelacion.'
                    )
                else:
                    self.get_logger().error(
                        'Nav2 no ha confirmado la cancelacion.'
                    )
            else:
                self.get_logger().error(
                    'Sin respuesta a la solicitud de cancelacion.'
                )

            # Esperamos brevemente el resultado final del objetivo.
            rclpy.spin_until_future_complete(
                self,
                result_future,
                timeout_sec=5.0
            )

            if result_future.done():
                resultado_final = result_future.result()

                estados_finales = (
                    GoalStatus.STATUS_SUCCEEDED,
                    GoalStatus.STATUS_ABORTED,
                    GoalStatus.STATUS_CANCELED,
                )

                if (
                    resultado_final is not None
                    and resultado_final.status in estados_finales
                ):
                    self.last_goal_terminated = True
                    self.get_logger().info(
                        'Nav2 ha confirmado la finalizacion del objetivo.'
                    )
                else:
                    self.get_logger().error(
                        'Nav2 no ha confirmado un estado final valido.'
                    )
            else:
                self.get_logger().error(
                    'No se ha confirmado la finalizacion del objetivo.'
                )

            return False

        result = result_future.result()

        if result is None:
            self.get_logger().error('No se ha recibido el resultado.')
            return False

        estados_finales = (
            GoalStatus.STATUS_SUCCEEDED,
            GoalStatus.STATUS_ABORTED,
            GoalStatus.STATUS_CANCELED,
        )

        self.last_goal_terminated = result.status in estados_finales

        if result.status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info('Objetivo alcanzado correctamente.')
            return True

        self.get_logger().warn(
            f'Navegación no completada. Estado: {result.status}'
        )
        return False


def main(args=None):
    parser = argparse.ArgumentParser(
        description='Enviar un objetivo de navegación a Nav2.'
    )
    parser.add_argument('--x', type=float, required=True)
    parser.add_argument('--y', type=float, required=True)
    parser.add_argument('--yaw', type=float, default=0.0)

    argumentos, ros_args = parser.parse_known_args(args=args)

    rclpy.init(args=ros_args)
    node = GoalSender()

    try:
        node.send_goal(
            argumentos.x,
            argumentos.y,
            argumentos.yaw
        )
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
