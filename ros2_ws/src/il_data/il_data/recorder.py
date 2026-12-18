"""Graba las demostraciones NavIL en un rosbag2 y conserva sus metadatos."""

import argparse
import json
from pathlib import Path
from typing import Any

from .event_utils import (
    episode_ids_from_events,
    outcome_from_events,
    parse_episode_event,
)
from .schema import normalizar_id_episodio


def _registrar_topicos(
    writer: Any,
    topic_metadata: Any,
    especificaciones: list[tuple[str, Any, Any]],
) -> None:
    """Registra tópicos con IDs cuando la versión de ROS los exige."""
    for indice, (topico, tipo, _qos) in enumerate(especificaciones):
        nombre_tipo = f"{tipo.__module__.split('.')[0]}/msg/{tipo.__name__}"
        try:
            metadatos = topic_metadata(
                id=indice,
                name=topico,
                type=nombre_tipo,
                serialization_format="cdr",
            )
        except TypeError:
            metadatos = topic_metadata(
                name=topico,
                type=nombre_tipo,
                serialization_format="cdr",
            )
        writer.create_topic(metadatos)


def _evento_pertenece_a_id_solicitado(
    evento: dict[str, Any], source_episode_id: str | None
) -> bool:
    """Rechaza eventos transient-local retenidos de otro episodio."""
    return (
        source_episode_id is None
        or evento.get("episode_id") == source_episode_id
    )


""" 
Archivo encargado de grabar los datos del robot.

Tópico	              Información
/scan	               LiDAR
/cmd_vel_expert	       Acción experta
/cmd_vel_nav	       Alternativa de velocidad experta
/navil/goal_pose	   Objetivo
/goal_pose	           Alternativa de objetivo
/tf	                   Transformaciones dinámicas
/tf_static	           Transformaciones estáticas
Tópico de cámara	   Imagen
/navil/episode_event   Eventos del episodio
"""
def crear_argumentos() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Graba LiDAR, cámara, eventos, velocidades y poses en rosbag2."
    )
    parser.add_argument("--output", required=True, help="Carpeta del rosbag de salida")
    parser.add_argument(
        "--episode-id",
        help=(
            "ID del episodio si no se publican eventos. Si se omite, se infiere "
            "del tópico de eventos cuando el bag contiene un único episodio."
        ),
    )
    parser.add_argument(
        "--scenario",
        help="Escenario de la demostración si el evento no publica ese dato.",
    )
    parser.add_argument("--scan-topic", default="/scan")
    parser.add_argument(
        "--camera-topic",
        default="/oakd/rgb/preview/image_raw",
        help="Tópico sensor_msgs/Image.",
    )
    parser.add_argument(
        "--no-camera",
        action="store_true",
        help="No grabar imágenes de cámara.",
    )
    parser.add_argument(
        "--episode-event-topic",
        default="/navil/episode_event",
        help="Tópico std_msgs/String con los eventos JSON del episodio.",
    )
    parser.add_argument(
        "--cmd-vel-topic",
        default="auto",
        help=(
            "auto graba /cmd_vel_expert y /cmd_vel_nav; puedes indicar un "
            "tópico concreto. Nunca se graba /cmd_vel"
        ),
    )
    parser.add_argument(
        "--cmd-vel-type",
        choices=("twist", "twist-stamped"),
        default="twist-stamped",
        help="Tipo de mensaje publicado por el tópico experto",
    )
    parser.add_argument(
        "--goal-topic",
        default="auto",
        help="auto graba /navil/goal_pose y /goal_pose para resolver el alias",
    )
    parser.add_argument("--tf-topic", default="/tf")
    parser.add_argument("--tf-static-topic", default="/tf_static")
    
    parser.add_argument("--plan-topic", default="/plan",
        help="Ruta global de Nav2 (nav_msgs/Path); 'off' para no grabarla")
    
    return parser


def main() -> None:
    args, ros_args = crear_argumentos().parse_known_args()
    dataset_episode_id = None
    source_episode_id = None
    if args.episode_id is not None:
        try:
            dataset_episode_id, source_episode_id = normalizar_id_episodio(
                args.episode_id
            )
        except ValueError as error:
            raise SystemExit(str(error)) from error

    ruta_salida = Path(args.output)
    ruta_metadatos = ruta_salida.with_name(ruta_salida.name + ".episode.json")
    if ruta_salida.exists():
        raise SystemExit(f"La ruta de salida ya existe: {ruta_salida}")
    if ruta_metadatos.exists():
        raise SystemExit(f"Los metadatos de salida ya existen: {ruta_metadatos}")
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)

    try:
        import rclpy
        from geometry_msgs.msg import PoseStamped, Twist, TwistStamped
        from rclpy.node import Node
        from rclpy.qos import (
            DurabilityPolicy,
            QoSProfile,
            ReliabilityPolicy,
            qos_profile_sensor_data,
        )
        from rclpy.serialization import serialize_message
        from rosbag2_py import (
            ConverterOptions,
            SequentialWriter,
            StorageOptions,
            TopicMetadata,
        )
        from sensor_msgs.msg import Image, LaserScan
        from nav_msgs.msg import Path as PathMsg
        from std_msgs.msg import String
        from tf2_msgs.msg import TFMessage
    except ImportError as error:
        raise SystemExit(
            "El grabador debe ejecutarse en un entorno con ROS 2 y rosbag2_py."
        ) from error

    class GrabadorNavIL(Node):
        def __init__(self) -> None:
            super().__init__("navil_data_recorder")
            self._writer = SequentialWriter()
            self._writer.open(
                StorageOptions(uri=str(ruta_salida), storage_id="sqlite3"),
                ConverterOptions(
                    input_serialization_format="cdr",
                    output_serialization_format="cdr",
                ),
            )
            self._suscripciones = []
            self._message_counts = {}
            self._episode_events = []

            tipo_velocidad = Twist if args.cmd_vel_type == "twist" else TwistStamped
            topicos_velocidad = (
                ("/cmd_vel_expert", "/cmd_vel_nav")
                if args.cmd_vel_topic == "auto"
                else (args.cmd_vel_topic,)
            )
            topicos_objetivo = (
                ("/navil/goal_pose", "/goal_pose")
                if args.goal_topic == "auto"
                else (args.goal_topic,)
            )
            especificaciones = [
                (args.scan_topic, LaserScan, qos_profile_sensor_data),
                *((topico, tipo_velocidad, 10) for topico in topicos_velocidad),
                *((topico, PoseStamped, 10) for topico in topicos_objetivo),
                (args.tf_topic, TFMessage, 10),
            ]
            qos_eventos = QoSProfile(
                depth=10,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            especificaciones.append(
                (args.episode_event_topic, String, qos_eventos)
            )
            if not args.no_camera:
                especificaciones.append(
                    (args.camera_topic, Image, qos_profile_sensor_data)
                )
            
            if args.plan_topic != "off":
                especificaciones.append((args.plan_topic, PathMsg, 10))

            # Varios nodos publican /tf_static (robot_state_publisher, LiDAR,
            # cámara...) y todos entregan su mensaje a la vez al suscribirse.
            # Con depth=1 solo sobrevive el último y se puede perder la TF del
            # LiDAR (missing_lidar_tf). tf2 usa 100 por este mismo motivo.
            qos_tf_static = QoSProfile(
                depth=100,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            especificaciones.append(
                (args.tf_static_topic, TFMessage, qos_tf_static)
            )

            _registrar_topicos(self._writer, TopicMetadata, especificaciones)
            for topico, tipo, qos in especificaciones:
                callback = (
                    self._recibir_evento
                    if topico == args.episode_event_topic
                    else lambda mensaje, nombre=topico: self._escribir(
                        nombre, mensaje
                    )
                )
                self._suscripciones.append(
                    self.create_subscription(tipo, topico, callback, qos)
                )

            self.get_logger().info(f"Grabando rosbag en {ruta_salida}")
            self.get_logger().info(
                f"Acciones candidatas: {topicos_velocidad} "
                f"({args.cmd_vel_type}) | metas candidatas: {topicos_objetivo} | "
                f"cámara={None if args.no_camera else args.camera_topic} | "
                f"eventos={args.episode_event_topic} | "
                f"use_sim_time={self.get_parameter('use_sim_time').value}"
            )

        def _escribir(self, topico: str, mensaje: object) -> int:
            marca_ns = self.get_clock().now().nanoseconds
            self._writer.write(topico, serialize_message(mensaje), marca_ns)
            self._message_counts[topico] = (
                self._message_counts.get(topico, 0) + 1
            )
            return marca_ns

        def _recibir_evento(self, mensaje: object) -> None:
            try:
                evento = parse_episode_event(mensaje.data)
            except ValueError as error:
                self._escribir(args.episode_event_topic, mensaje)
                self.get_logger().warning(f"Evento de episodio ignorado: {error}")
                return
            if not _evento_pertenece_a_id_solicitado(
                evento, source_episode_id
            ):
                self.get_logger().warning(
                    "Evento retenido de otro episodio ignorado: "
                    f"{evento['episode_id']}"
                )
                return
            marca_ns = self._escribir(args.episode_event_topic, mensaje)
            evento["bag_timestamp_ns"] = marca_ns
            self._episode_events.append(evento)

    rclpy.init(args=ros_args)
    nodo = GrabadorNavIL()
    inicio_ns = nodo.get_clock().now().nanoseconds
    metadatos = {
        "episode_id": source_episode_id,
        "source_episode_id": source_episode_id,
        "dataset_episode_id": dataset_episode_id,
        "scenario": args.scenario,
        "requested_cmd_vel_topic": args.cmd_vel_topic,
        "requested_goal_topic": args.goal_topic,
        "camera_topic": None if args.no_camera else args.camera_topic,
        "episode_event_topic": args.episode_event_topic,
        "bag": ruta_salida.name,
        "outcome": "unknown",
        "use_sim_time": bool(nodo.get_parameter("use_sim_time").value),
        "start_time_ns": inicio_ns,
        "episode_events": [],
        "episode_ids": [],
    }
    with ruta_metadatos.open("w", encoding="utf-8") as archivo:
        json.dump(metadatos, archivo, indent=2)
        archivo.write("\n")

    try:
        rclpy.spin(nodo)
    except KeyboardInterrupt:
        pass
    finally:
        nodo._writer.close()
        fin_ns = nodo.get_clock().now().nanoseconds
        eventos = nodo._episode_events
        episode_ids = episode_ids_from_events(eventos)
        if (
            source_episode_id is not None
            and episode_ids
            and source_episode_id not in episode_ids
        ):
            nodo.get_logger().error(
                "El --episode-id indicado no coincide con los IDs de los "
                "eventos grabados."
            )
        if source_episode_id is None and len(episode_ids) == 1:
            source_episode_id = episode_ids[0]
            try:
                dataset_episode_id, source_episode_id = normalizar_id_episodio(
                    source_episode_id
                )
            except ValueError as error:
                nodo.get_logger().error(
                    f"El ID publicado no puede usarse en el dataset: {error}"
                )
                dataset_episode_id = None

        metadatos.update(
            {
                "episode_id": source_episode_id,
                "source_episode_id": source_episode_id,
                "dataset_episode_id": dataset_episode_id,
                "episode_ids": episode_ids,
                "episode_events": eventos,
                "outcome": (
                    outcome_from_events(eventos, episode_ids[0])
                    if len(episode_ids) == 1
                    else "unknown"
                ),
                "end_time_ns": fin_ns,
                "duration_seconds": max(0.0, (fin_ns - inicio_ns) / 1e9),
                "message_counts": nodo._message_counts,
            }
        )
        nodo.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        with ruta_metadatos.open("w", encoding="utf-8") as archivo:
            json.dump(metadatos, archivo, indent=2)
            archivo.write("\n")


if __name__ == "__main__":
    main()