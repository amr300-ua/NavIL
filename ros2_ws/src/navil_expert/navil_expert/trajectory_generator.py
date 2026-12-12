import argparse
import json
import math
from pathlib import Path
import time
import uuid

from ament_index_python.packages import get_package_share_directory
from navil_expert.goal_sender import GoalSender
from navil_expert.reporting import construir_informe, guardar_informe
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
import yaml


def cargar_escenario(nombre, ruta_archivo=None):
    """Carga los objetivos de un escenario YAML."""
    if ruta_archivo is None:
        ruta = (
            Path(get_package_share_directory('navil_expert'))
            / 'config'
            / 'scenarios.yaml'
        )
    else:
        ruta = Path(ruta_archivo)

    with ruta.open('r', encoding='utf-8') as archivo:
        configuracion = yaml.safe_load(archivo)

    escenarios = configuracion.get('escenarios', {})

    if nombre not in escenarios:
        disponibles = ', '.join(escenarios.keys())
        raise ValueError(
            f"Escenario '{nombre}' no encontrado. "
            f'Disponibles: {disponibles}'
        )

    escenario = escenarios[nombre]
    puntos = escenario.get('waypoints', [])

    if not puntos:
        raise ValueError(
            f"El escenario '{nombre}' no tiene objetivos."
        )

    return validar_waypoints(puntos)


def validar_waypoints(puntos):
    """Valida y normaliza una lista de objetivos."""
    if not isinstance(puntos, (list, tuple)) or not puntos:
        raise ValueError('El escenario no tiene objetivos.')

    waypoints = []

    for indice, punto in enumerate(puntos, start=1):
        if isinstance(punto, dict):
            try:
                datos = (
                    punto['x'],
                    punto['y'],
                    punto.get('yaw', 0.0)
                )
            except KeyError as error:
                raise KeyError(
                    f'Objetivo {indice}: falta {error.args[0]}'
                ) from error

        elif isinstance(punto, (list, tuple)) and len(punto) == 3:
            datos = punto

        else:
            raise ValueError(
                f'Objetivo {indice}: formato incorrecto.'
            )

        if any(isinstance(valor, bool) for valor in datos):
            raise ValueError(
                f'Objetivo {indice}: no se admiten booleanos.'
            )

        try:
            x, y, yaw = (float(valor) for valor in datos)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                f'Objetivo {indice}: coordenadas no numericas.'
            ) from error

        if not all(math.isfinite(v) for v in (x, y, yaw)):
            raise ValueError(
                f'Objetivo {indice}: coordenadas no finitas.'
            )

        waypoints.append((x, y, yaw))

    return waypoints


def identificar_episodio(ejecucion_id, repeticion, indice, total_objetivos):
    """Genera un identificador unico por episodio y ejecucion."""
    numero = (repeticion - 1) * total_objetivos + indice
    episodio_id = f'{ejecucion_id}_{numero:03d}'
    return numero, episodio_id


def puede_continuar_tras_fallo(permitir_continuar, objetivo_terminado):
    """Decide si es seguro continuar tras un episodio fallido."""
    return permitir_continuar and objetivo_terminado


def publicar_evento(
    publicador, node, evento, episodio_id, escenario, indice,
    total, x, y, yaw, repeticion=1, total_repeticiones=1,
    outcome=None, duration_sec=None
):
    """Publica informacion sobre el estado de un episodio."""
    datos = {
        'event': evento,
        'episode_id': episodio_id,
        'scenario': escenario,
        'waypoint_index': indice,
        'waypoint_total': total,
        'repetition': repeticion,
        'repetitions_total': total_repeticiones,
        'stamp': node.get_clock().now().nanoseconds / 1e9,
        'goal': {
            'x': x,
            'y': y,
            'yaw_deg': yaw
        }
    }

    if outcome is not None:
        datos['outcome'] = outcome

    if duration_sec is not None:
        datos['duration_sec'] = duration_sec

    mensaje = String()
    mensaje.data = json.dumps(datos)

    publicador.publish(mensaje)

    node.get_logger().info(
        f'Evento publicado: {evento} ({episodio_id})'
    )


def main(args=None):
    parser = argparse.ArgumentParser(
        description='Ejecutar rutas automaticas mediante Nav2.'
    )

    grupo = parser.add_mutually_exclusive_group(required=True)

    grupo.add_argument(
        '--waypoint',
        action='append',
        nargs=3,
        type=float,
        metavar=('X', 'Y', 'YAW'),
        help='Destino: X, Y y orientacion en grados.'
    )

    grupo.add_argument(
        '--scenario',
        type=str,
        help='Nombre del escenario definido en scenarios.yaml.'
    )

    parser.add_argument(
        '--scenarios-file',
        type=str,
        default=None,
        help='Ruta a un archivo YAML de escenarios alternativo.'
    )

    parser.add_argument(
            '--repetitions',
            type=int,
            default=1,
            help='Numero de veces que se ejecuta el escenario.'
    )

    parser.add_argument(
        '--goal-timeout',
        type=float,
        default=180.0,
        help='Tiempo maximo en segundos para cada objetivo.'
    )

    parser.add_argument(
        '--continue-on-failure',
        action='store_true',
        help='Continuar tras fallos si Nav2 confirma el fin del objetivo.'
    )

    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Validar y mostrar la ruta sin iniciar ROS ni Nav2.'
    )

    parser.add_argument(
        '--report-file',
        type=str,
        default=None,
        help='Guardar el resumen de ejecucion en un archivo JSON.'
    )

    argumentos, ros_args = parser.parse_known_args(args=args)

    if (
        not math.isfinite(argumentos.goal_timeout)
        or argumentos.goal_timeout <= 0.0
    ):
        parser.error(
            '--goal-timeout debe ser un numero finito mayor que 0.'
        )

    if argumentos.repetitions < 1:
        parser.error('--repetitions debe ser mayor o igual que 1.')

    if argumentos.scenario:
        try:
            waypoints = cargar_escenario(
                argumentos.scenario,
                argumentos.scenarios_file
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(str(error))
    else:
        try:
            waypoints = validar_waypoints(argumentos.waypoint)
        except (ValueError, KeyError, TypeError) as error:
            parser.error(str(error))

    if argumentos.report_file:
        if Path(argumentos.report_file).suffix.lower() != '.json':
            parser.error('--report-file debe terminar en .json.')

    if argumentos.dry_run and argumentos.report_file:
        parser.error('--report-file no se utiliza con --dry-run.')

    if argumentos.dry_run:
        total = len(waypoints)
        print(
            f'Plan valido: {total} objetivos, '
            f'{argumentos.repetitions} repeticiones, '
            f'{total * argumentos.repetitions} episodios.'
        )

        for repeticion in range(1, argumentos.repetitions + 1):
            for indice, (x, y, yaw) in enumerate(waypoints, start=1):
                numero = (repeticion - 1) * total + indice
                print(
                    f'Episodio {numero}: repeticion {repeticion}, '
                    f'waypoint {indice}, x={x:.3f}, y={y:.3f}, '
                    f'yaw={yaw:.1f} grados'
                )

        return 0

    rclpy.init(args=ros_args)
    node = GoalSender()

    # Los eventos se publican como mensajes JSON.
    # Transient local conserva los ultimos mensajes mientras
    # este publicador siga activo.
    qos_eventos = QoSProfile(
        depth=10,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL
    )

    publicador = node.create_publisher(
        String,
        '/navil/episode_event',
        qos_eventos
    )

    # Esperamos brevemente a que ROS 2 descubra los suscriptores.
    # Asi evitamos perder el primer evento por una conexion tardia.
    limite = time.monotonic() + 5.0

    while (
        publicador.get_subscription_count() == 0
        and time.monotonic() < limite
    ):
        rclpy.spin_once(node, timeout_sec=0.1)

    if publicador.get_subscription_count() == 0:
        node.get_logger().warn(
            'No hay suscriptores de /navil/episode_event. '
            'Los eventos podrian perderse.'
        )
    else:
        node.get_logger().info(
            'Suscriptor de episodios conectado.'
        )

    # Identificador diferente para cada ejecucion.
    ejecucion_id = uuid.uuid4().hex[:8]

    escenario = argumentos.scenario or 'manual'
    episodios = []

    try:
        total = len(waypoints)
        total_episodios = total * argumentos.repetitions
        fallos = 0
        node.get_logger().info(
            f'Iniciando {argumentos.repetitions} repeticiones '
            f'con {total} objetivos cada una. '
            f'Total: {total_episodios} episodios.'
        )

        for repeticion in range(1, argumentos.repetitions + 1):
            node.get_logger().info(
                f'Repeticion {repeticion}/{argumentos.repetitions}'
            )

            for indice, (x, y, yaw) in enumerate(
                waypoints, start=1
            ):
                numero_episodio, episodio_id = identificar_episodio(
                    ejecucion_id, repeticion, indice, total
                )

                node.get_logger().info(
                    f'Episodio {numero_episodio}/{total_episodios}: '
                    f'({x:.2f}, {y:.2f}, {yaw:.1f} grados)'
                )

                inicio_episodio_ns = (
                    node.get_clock().now().nanoseconds
                )

                publicar_evento(
                    publicador, node, 'episode_start',
                    episodio_id, escenario, indice, total,
                    x, y, yaw,
                    repeticion=repeticion,
                    total_repeticiones=argumentos.repetitions
                )

                exito = node.send_goal(
                    x, y, yaw,
                    timeout_sec=argumentos.goal_timeout
                )

                duracion_sec = max(
                    0.0,
                    (node.get_clock().now().nanoseconds - inicio_episodio_ns)
                    / 1e9
                )

                episodios.append({
                    'episode_id': episodio_id,
                    'repetition': repeticion,
                    'waypoint_index': indice,
                    'goal': {
                        'x': x,
                        'y': y,
                        'yaw_deg': yaw
                    },
                    'outcome': 'success' if exito else 'failed',
                    'duration_sec': duracion_sec
                })

                if not exito:
                    fallos += 1

                    publicar_evento(
                        publicador, node, 'episode_failed',
                        episodio_id, escenario, indice, total,
                        x, y, yaw,
                        repeticion=repeticion,
                        total_repeticiones=argumentos.repetitions,
                        outcome='failed',
                        duration_sec=duracion_sec
                    )

                    if puede_continuar_tras_fallo(
                        argumentos.continue_on_failure,
                        node.last_goal_terminated
                    ):
                        node.get_logger().warn(
                            f'Episodio {numero_episodio} fallido. '
                            'Nav2 ha terminado y continuamos.'
                        )
                        continue

                    if argumentos.continue_on_failure:
                        node.get_logger().error(
                            'No es seguro continuar: Nav2 no ha '
                            'confirmado la finalizacion del objetivo.'
                        )
                    else:
                        node.get_logger().error(
                            f'Ruta interrumpida en el episodio '
                            f'{numero_episodio}.'
                        )

                    return 1

                publicar_evento(
                    publicador, node, 'episode_success',
                    episodio_id, escenario, indice, total,
                    x, y, yaw,
                    repeticion=repeticion,
                    total_repeticiones=argumentos.repetitions,
                    outcome='success',
                    duration_sec=duracion_sec
                )

        if fallos > 0:
            node.get_logger().warn(
                f'Finalizados {total_episodios} episodios: '
                f'{total_episodios - fallos} correctos y '
                f'{fallos} fallidos.'
            )
            return 1

        node.get_logger().info(
            'Todas las repeticiones completadas correctamente.'
        )
        return 0

    finally:
        try:
            if argumentos.report_file:
                informe = construir_informe(
                    escenario,
                    argumentos.repetitions,
                    len(waypoints),
                    episodios
                )
                destino = guardar_informe(
                    informe, argumentos.report_file
                )
                node.get_logger().info(
                    f'Informe guardado en {destino}'
                )
        finally:
            node.destroy_node()

            if rclpy.ok():
                rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
