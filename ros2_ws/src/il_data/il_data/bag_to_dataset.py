"""Convierte un rosbag2 de NavIL al formato NPZ del contrato de entrenamiento."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

from .dataset_io import (
    crear_arrays_dataset,
    crear_informe_calidad,
    guardar_informe_calidad,
    guardar_npz,
)
from .dataset_utils import (
    calcular_objetivo_relativo,
    preprocesar_lidar,
    yaw_desde_cuaternion,
    punto_lookahead
)
from .event_utils import (
    episode_windows,
    outcome_from_events,
    resolve_episode_identity,
)
from .image_utils import IMAGE_HEIGHT, IMAGE_WIDTH, decode_rgb_image
from .schema import (
    MuestraNavegacion,
    RANGO_MAXIMO_LIDAR_METROS,
)


def _stamp_a_nanosegundos(stamp: Any) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _seleccionar_topico(
    solicitado: str,
    candidatos: tuple[str, ...],
    tipos_disponibles: dict[str, str],
    conteos: Any,
) -> str:
    if solicitado == "/cmd_vel":
        raise ValueError(
            "/cmd_vel es la salida del mux; no se admite como acción experta"
        )
    if solicitado != "auto":
        return solicitado
    if isinstance(conteos, dict):
        for candidato in candidatos:
            if conteos.get(candidato, 0) > 0:
                return candidato
    for candidato in candidatos:
        if candidato in tipos_disponibles:
            return candidato
    raise ValueError(
        f"No se encontró ningún tópico candidato: {', '.join(candidatos)}"
    )


def _crear_contextos_episodio(
    metadata: dict[str, Any],
    requested_id: int | str | None,
    requested_outcome: str,
) -> list[dict[str, Any]]:
    """Prepara identidad, intervalo y resultado de cada episodio del bag."""
    events = metadata.get("episode_events", [])
    start_default = metadata.get("start_time_ns", 0)
    end_default = metadata.get("end_time_ns", 2**63 - 1)
    windows = episode_windows(events, start_default, end_default)
    if windows:
        if requested_id is not None and len(windows) > 1:
            raise ValueError(
                "--episode-id no se puede usar con un rosbag que contiene "
                "varios episodios; los IDs se toman de /navil/episode_event."
            )
        contexts = []
        for window in windows:
            episode_id, source_id = resolve_episode_identity(
                requested_id if len(windows) == 1 else None,
                {"episode_events": window["events"]},
            )
            outcome = window.get("outcome", "unknown")
            if outcome == "unknown":
                outcome = outcome_from_events(window["events"], source_id)
            if requested_outcome != "unknown":
                outcome = requested_outcome
            contexts.append(
                {
                    **window,
                    "dataset_episode_id": episode_id,
                    "source_episode_id": source_id,
                    "scenario": window.get("scenario") or metadata.get("scenario"),
                    "outcome": outcome,
                }
            )
        ids = [context["dataset_episode_id"] for context in contexts]
        if len(set(ids)) != len(ids):
            raise ValueError(
                "Dos IDs de episodio producen el mismo entero en el dataset."
            )
        return contexts

    episode_id, source_id = resolve_episode_identity(requested_id, metadata)
    if episode_id is None or source_id is None:
        raise ValueError(
            "Falta el ID del episodio. Graba /navil/episode_event o indica "
            "--episode-id al grabar o convertir."
        )
    outcome = requested_outcome
    if outcome == "unknown":
        outcome = metadata.get("outcome", "unknown")
    return [
        {
            "episode_id": source_id,
            "source_episode_id": source_id,
            "dataset_episode_id": episode_id,
            "start_time_ns": start_default,
            "end_time_ns": end_default,
            "events": [],
            "scenario": metadata.get("scenario"),
            "outcome": outcome,
        }
    ]


"""
Este archivo conecta la grabación con el entrenamiento. 
Hasta ahora hemos grabajo ROS2  pero necesitamos recibir muestras esctructuradas.

Prcedimiento:
1.Abre el ROS Bag.
2.Comprueba que contiene los tópicos necesarios.
3.Lee los mensajes.
4.Mantiene guardadas las últimas observaciones de LiDAR, posición y objetivo.
5.Cuando recibe un comando de velocidad, busca las observaciones anteriores más recientes.
6.Comprueba la antigüedad de LiDAR, pose y objetivo.
7.Calcula la distancia y el ángulo al objetivo.
8.Construye una MuestraNavegacion.
9.Guarda las muestras en el NPZ definido por el contrato de entrenamiento.

"""

def convertir(
    ruta_bag: str | Path,
    ruta_salida: str | Path,
    episode_id: int | str | None = None,
    scan_topic: str = "/scan",
    cmd_vel_topic: str = "auto",
    goal_topic: str = "auto",
    antiguedad_maxima: float = 0.5,
    antiguedad_maxima_objetivo: float = 3600.0,
    rango_maximo_lidar: float = RANGO_MAXIMO_LIDAR_METROS,
    desfase_yaw_lidar: float | None = None,
    resultado_episodio: str = "unknown",
    antiguedad_maxima_pose: float = 2.0,
    base_frame: str = "base_link",
    scan_reduction: str = "interp",
    tf_topic: str = "/tf",
    tf_static_topic: str = "/tf_static",
    image_topic: str = "auto",
    antiguedad_maxima_imagen: float = 0.15,
    goal_source: str = "goal",      # "goal" = objetivo final | "plan" = subobjetivo sobre /plan
    plan_topic: str = "/plan",
    lookahead: float = 1.0,
) -> int:
    """Convierte las velocidades usando las observaciones más recientes."""
    if not math.isfinite(antiguedad_maxima) or antiguedad_maxima <= 0:
        raise ValueError("La antigüedad máxima debe ser positiva y finita")
    if (
        not math.isfinite(antiguedad_maxima_objetivo)
        or antiguedad_maxima_objetivo <= 0
    ):
        raise ValueError("La antigüedad máxima del objetivo debe ser positiva y finita")
    if not math.isfinite(antiguedad_maxima_pose) or antiguedad_maxima_pose <= 0:
        raise ValueError("La antigüedad máxima de TF debe ser positiva y finita")
    if (
        not math.isfinite(antiguedad_maxima_imagen)
        or antiguedad_maxima_imagen <= 0
    ):
        raise ValueError("La antigüedad máxima de imagen debe ser positiva y finita")
    if not math.isfinite(rango_maximo_lidar) or rango_maximo_lidar <= 0:
        raise ValueError("El rango máximo LiDAR debe ser positivo y finito")
    if desfase_yaw_lidar is not None and not math.isfinite(desfase_yaw_lidar):
        raise ValueError("El desfase de orientación LiDAR debe ser finito")
    if scan_reduction not in {"interp", "min"}:
        raise ValueError("scan_reduction debe ser 'interp' o 'min'")
    if not base_frame.strip():
        raise ValueError("base_frame no puede estar vacío")
    resultados_validos = {"success", "failed", "cancelled", "interrupted", "unknown"}
    if resultado_episodio not in resultados_validos:
        raise ValueError(f"Resultado de episodio no válido: {resultado_episodio}")

    ruta_bag = Path(ruta_bag)
    ruta_salida = Path(ruta_salida)
    if ruta_salida.suffix.lower() == ".npz":
        if ruta_salida.exists():
            raise FileExistsError(f"El dataset de salida ya existe: {ruta_salida}")
        ruta_informe_existente = ruta_salida.with_suffix(".metadata.json")
        if ruta_informe_existente.exists():
            raise FileExistsError(
                f"El informe de salida ya existe: {ruta_informe_existente}"
            )
    elif ruta_salida.exists() and not ruta_salida.is_dir():
        raise FileExistsError(
            f"La ruta de salida no es un directorio: {ruta_salida}"
        )
    ruta_metadatos_episodio = ruta_bag.with_name(
        ruta_bag.name + ".episode.json"
    )
    metadatos_episodio: dict[str, Any] = {}
    if ruta_metadatos_episodio.exists():
        with ruta_metadatos_episodio.open("r", encoding="utf-8") as archivo:
            metadatos_episodio = json.load(archivo)
    episodios = _crear_contextos_episodio(
        metadatos_episodio, episode_id, resultado_episodio
    )
    if any(
        isinstance(episode["dataset_episode_id"], bool)
        or not isinstance(episode["dataset_episode_id"], int)
        or episode["dataset_episode_id"] < 0
        for episode in episodios
    ):
        raise ValueError("Los metadatos del rosbag tienen un episode_id no válido")

    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rclpy.time import Time
        from rosidl_runtime_py.utilities import get_message
        from tf2_ros import Buffer, TransformException
    except ImportError as error:
        raise RuntimeError(
            "La conversión de rosbag requiere ROS 2, rosbag2_py, rclpy y tf2_ros."
        ) from error

    lector = rosbag2_py.SequentialReader()
    lector.open(
        rosbag2_py.StorageOptions(uri=str(ruta_bag), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )

    topicos = {entrada.name: entrada.type for entrada in lector.get_all_topics_and_types()}
    conteos = metadatos_episodio.get("message_counts", {})
    cmd_vel_topic = _seleccionar_topico(
        cmd_vel_topic,
        ("/cmd_vel_expert", "/cmd_vel_nav"),
        topicos,
        conteos,
    )
    goal_topic = _seleccionar_topico(
        goal_topic,
        ("/navil/goal_pose", "/goal_pose"),
        topicos,
        conteos,
    )
    if image_topic == "auto":
        topic_grabado = metadatos_episodio.get("camera_topic")
        image_topic = (
            topic_grabado
            if topic_grabado in topicos
            else (
                "/oakd/rgb/preview/image_raw"
                if "/oakd/rgb/preview/image_raw" in topicos
                else None
            )
        )
    elif image_topic.lower() in {"none", "off"}:
        image_topic = None
    requeridos = {
        scan_topic: "sensor_msgs/msg/LaserScan",
        goal_topic: "geometry_msgs/msg/PoseStamped",
        tf_topic: "tf2_msgs/msg/TFMessage",
        tf_static_topic: "tf2_msgs/msg/TFMessage",
    }
    if image_topic is not None:
        requeridos[image_topic] = "sensor_msgs/msg/Image"
    if goal_source == "plan":
        requeridos[plan_topic] = "nav_msgs/msg/Path"
    ausentes = sorted(set(requeridos) - topicos.keys())
    if ausentes:
        raise ValueError(f"El rosbag no contiene los tópicos necesarios: {ausentes}")
    tipos_incorrectos = {
        nombre: (topicos[nombre], tipo)
        for nombre, tipo in requeridos.items()
        if topicos[nombre] != tipo
    }
    tipo_velocidad = topicos.get(cmd_vel_topic)
    tipos_velocidad_validos = {
        "geometry_msgs/msg/Twist",
        "geometry_msgs/msg/TwistStamped",
    }
    if tipo_velocidad not in tipos_velocidad_validos:
        tipos_incorrectos[cmd_vel_topic] = (
            tipo_velocidad,
            "geometry_msgs/msg/Twist o TwistStamped",
        )
    if tipos_incorrectos:
        raise ValueError(f"Tipos de mensaje inesperados: {tipos_incorrectos}")

    tipos = {nombre: get_message(tipo) for nombre, tipo in requeridos.items()}
    tipos[cmd_vel_topic] = get_message(tipo_velocidad)
    if image_topic is not None:
        tipos[image_topic] = get_message("sensor_msgs/msg/Image")
    buffer_tf = Buffer()
    ultimo: dict[str, tuple[int, Any]] = {}
    muestras_por_episodio = {
        episode["dataset_episode_id"]: [] for episode in episodios
    }
    tiempos_por_episodio = {
        episode["dataset_episode_id"]: [] for episode in episodios
    }
    acciones_por_episodio = {
        episode["dataset_episode_id"]: 0 for episode in episodios
    }
    descartadas_por_episodio: dict[int, dict[str, int]] = {
        episode["dataset_episode_id"]: {} for episode in episodios
    }
    primera_marca_ns: int | None = None
    ultima_marca_ns: int | None = None

    def descartar(episode_id: int, motivo: str) -> None:
        descartadas = descartadas_por_episodio[episode_id]
        descartadas[motivo] = descartadas.get(motivo, 0) + 1

    salida = Path(ruta_salida)
    if len(episodios) > 1 and salida.suffix.lower() == ".npz":
        raise ValueError(
            "Para convertir varios episodios, la ruta de salida debe ser "
            "un directorio, no un archivo .npz."
        )
    usar_directorio = salida.suffix.lower() != ".npz"
    rutas_salida: dict[int, Path] = {}
    for episode in episodios:
        nombre = episode["source_episode_id"].replace("/", "_").replace("\\", "_")
        destino = salida / f"{nombre}.npz" if usar_directorio else salida
        metadatos_destino = destino.with_suffix(".metadata.json")
        if destino.exists() or metadatos_destino.exists():
            raise FileExistsError(
                f"El dataset o sus metadatos ya existen: {destino}"
            )
        rutas_salida[episode["dataset_episode_id"]] = destino

    while lector.has_next():
        nombre, datos_serializados, marca_ns = lector.read_next()
        if nombre not in tipos:
            continue
        mensaje = deserialize_message(datos_serializados, tipos[nombre])
        if nombre in {tf_topic, tf_static_topic}:
            insertar_transformacion = (
                buffer_tf.set_transform_static
                if nombre == tf_static_topic
                else buffer_tf.set_transform
            )
            for transformacion in mensaje.transforms:
                insertar_transformacion(transformacion, "il_data_bag")
            continue
        if primera_marca_ns is None:
            primera_marca_ns = marca_ns
        ultima_marca_ns = marca_ns
        if nombre == image_topic:
            ultimo[nombre] = (marca_ns, decode_rgb_image(mensaje))
        else:
            ultimo[nombre] = (marca_ns, mensaje)
        if nombre != cmd_vel_topic:
            continue

        episode = next(
            (
                candidate
                for candidate in reversed(episodios)
                if candidate["start_time_ns"]
                <= marca_ns
                <= candidate["end_time_ns"]
            ),
            None,
        )
        if episode is None:
            continue
        episode_id_dataset = episode["dataset_episode_id"]
        acciones_por_episodio[episode_id_dataset] += 1

        if scan_topic not in ultimo:
            descartar(episode_id_dataset, "missing_scan")
            continue
        if goal_topic not in ultimo:
            descartar(episode_id_dataset, "missing_goal")
            continue
        if image_topic is not None and image_topic not in ultimo:
            descartar(episode_id_dataset, "missing_image")
            continue

        edades = {
            topico: (marca_ns - ultimo[topico][0]) / 1_000_000_000
            for topico in (scan_topic, goal_topic)
        }
        if image_topic is not None:
            edades[image_topic] = (
                marca_ns - ultimo[image_topic][0]
            ) / 1_000_000_000
        motivo_antiguo = next(
            (
                "future_" + topico.removeprefix("/")
                for topico, edad in edades.items()
                if edad < 0
            ),
            None,
        )
        if motivo_antiguo:
            descartar(episode_id_dataset, motivo_antiguo)
            continue
        if edades[scan_topic] > antiguedad_maxima:
            descartar(episode_id_dataset, "stale_scan")
            continue
        if edades[goal_topic] > antiguedad_maxima_objetivo:
            descartar(episode_id_dataset, "stale_goal")
            continue
        if ultimo[goal_topic][0] < episode["start_time_ns"]:
            descartar(episode_id_dataset, "goal_before_episode")
            continue
        if (
            image_topic is not None
            and edades[image_topic] > antiguedad_maxima_imagen
        ):
            descartar(episode_id_dataset, "stale_image")
            continue

        escaneo = ultimo[scan_topic][1]
        objetivo = ultimo[goal_topic][1]
        marco_objetivo = objetivo.header.frame_id
        if not marco_objetivo:
            descartar(episode_id_dataset, "missing_goal_frame")
            continue
        if not escaneo.header.frame_id:
            descartar(episode_id_dataset, "missing_scan_frame")
            continue

        try:
            tf_robot = buffer_tf.lookup_transform(
                marco_objetivo, base_frame, Time()
            )
        except TransformException:
            descartar(episode_id_dataset, "missing_robot_tf")
            continue
        edad_tf = (
            marca_ns - _stamp_a_nanosegundos(tf_robot.header.stamp)
        ) / 1_000_000_000
        if edad_tf < 0:
            descartar(episode_id_dataset, "future_robot_tf")
            continue
        if edad_tf > antiguedad_maxima_pose:
            descartar(episode_id_dataset, "stale_robot_tf")
            continue

        try:
            tf_lidar = buffer_tf.lookup_transform(
                base_frame, escaneo.header.frame_id, Time()
            )
        except TransformException:
            descartar(episode_id_dataset, "missing_lidar_tf")
            continue

        pose_robot = tf_robot.transform
        pose_objetivo = objetivo.pose
        if goal_source == "plan":
            if plan_topic not in ultimo or not ultimo[plan_topic][1].poses:
                descartar(episode_id_dataset, "missing_plan")
                continue
            plan = ultimo[plan_topic][1]
            if plan.header.frame_id != marco_objetivo:
                descartar(episode_id_dataset, "plan_frame_mismatch")
                continue
            px, py = punto_lookahead(plan.poses, pose_robot.translation.x,
                                     pose_robot.translation.y, lookahead)
            pose_objetivo = type("P", (), {})()
            pose_objetivo.position = type("Q", (), {"x": px, "y": py})()
        orientacion = pose_robot.rotation
        try:
            distancia, angulo = calcular_objetivo_relativo(
                pose_robot.translation,
                orientacion,
                pose_objetivo.position,
            )
            giro_lidar = yaw_desde_cuaternion(
                tf_lidar.transform.rotation.x,
                tf_lidar.transform.rotation.y,
                tf_lidar.transform.rotation.z,
                tf_lidar.transform.rotation.w,
            )
            if desfase_yaw_lidar is not None:
                giro_lidar += desfase_yaw_lidar
            scan = preprocesar_lidar(
                escaneo.ranges,
                escaneo.angle_min,
                escaneo.angle_increment,
                escaneo.range_min,
                escaneo.range_max,
                rango_maximo=rango_maximo_lidar,
                desfase_yaw=giro_lidar,
                reduccion=scan_reduction,
            )
            mensaje_velocidad = (
                mensaje.twist if hasattr(mensaje, "twist") else mensaje
            )
            velocidad_lineal = float(mensaje_velocidad.linear.x)
            velocidad_angular = float(mensaje_velocidad.angular.z)
            muestra = MuestraNavegacion(
                marca_temporal=(marca_ns - primera_marca_ns) / 1_000_000_000,
                id_episodio=episode_id_dataset,
                lecturas_lidar=scan,
                distancia_objetivo=distancia,
                angulo_objetivo=angulo,
                velocidad_lineal_experta=velocidad_lineal,
                velocidad_angular_experta=velocidad_angular,
                imagen_rgb=(
                    ultimo[image_topic][1]
                    if image_topic is not None
                    else None
                ),
            )
        except (ValueError, TypeError, AttributeError, OverflowError):
            descartar(episode_id_dataset, "invalid_observation")
            continue
        muestras_por_episodio[episode_id_dataset].append(muestra)
        tiempos_por_episodio[episode_id_dataset].append(muestra.marca_temporal)

    episodios_sin_muestras = [
        episode
        for episode in episodios
        if not muestras_por_episodio[episode["dataset_episode_id"]]
    ]
    if episodios_sin_muestras:
        informes_fallidos = []
        for episode in episodios_sin_muestras:
            episode_id_dataset = episode["dataset_episode_id"]
            informe_fallido = {
                "episode_id": episode_id_dataset,
                "source_episode_id": episode["source_episode_id"],
                "outcome": episode["outcome"],
                "sample_count": 0,
                "action_count": acciones_por_episodio[episode_id_dataset],
                "discarded_count": sum(
                    descartadas_por_episodio[episode_id_dataset].values()
                ),
                "discarded_by_reason": descartadas_por_episodio[episode_id_dataset],
                "valid_percentage": 0.0,
                "bag": str(ruta_bag),
                "dataset": str(rutas_salida[episode_id_dataset]),
            }
            informes_fallidos.append(
                guardar_informe_calidad(
                    informe_fallido, rutas_salida[episode_id_dataset]
                )
            )
        raise ValueError(
            "No se generaron muestras válidas para todos los episodios. "
            f"Informes de descarte: {informes_fallidos}"
        )

    cantidad_total = 0
    for episode in episodios:
        episode_id_dataset = episode["dataset_episode_id"]
        muestras = muestras_por_episodio[episode_id_dataset]
        tiempos_muestra = tiempos_por_episodio[episode_id_dataset]
        descartadas = descartadas_por_episodio[episode_id_dataset]
        acciones_totales = acciones_por_episodio[episode_id_dataset]
        ruta_dataset = rutas_salida[episode_id_dataset]

        cantidad = guardar_npz(muestras, ruta_dataset)
        cantidad_total += cantidad
        arrays = crear_arrays_dataset(muestras)
        informe = crear_informe_calidad(
            arrays,
            tiempos_muestra,
            acciones_totales,
            descartadas,
            episode["outcome"],
        )
        informe.update(
            {
                "bag": str(ruta_bag),
                "dataset": str(ruta_dataset),
                "scan_topic": scan_topic,
                "expert_command_topic": cmd_vel_topic,
                "expert_command_type": tipo_velocidad,
                "image_topic": image_topic,
                "image_shape": (
                    [IMAGE_HEIGHT, IMAGE_WIDTH, 3]
                    if image_topic is not None
                    else None
                ),
                "image_color_order": "RGB" if image_topic is not None else None,
                "pose_source": "tf",
                "base_frame": base_frame,
                "goal_topic": goal_topic,
                "scan_yaw_offset_radians": desfase_yaw_lidar,
                "lidar_tf_yaw_radians": giro_lidar,
                "scan_reduction": scan_reduction,
                "max_scan_age_seconds": antiguedad_maxima,
                "max_image_age_seconds": antiguedad_maxima_imagen,
                "max_tf_pose_age_seconds": antiguedad_maxima_pose,
                "max_goal_age_seconds": antiguedad_maxima_objetivo,
                "recording_time_mode": metadatos_episodio.get(
                    "use_sim_time", "unknown"
                ),
                "source_episode_id": episode["source_episode_id"],
                "scenario": episode["scenario"],
                "episode_events": episode["events"],
                "contract_version": "2.0" if image_topic is not None else "1.0",
            }
        )
        duracion_episodio = (
            episode["end_time_ns"] - episode["start_time_ns"]
        ) / 1e9
        if (
            episode["end_time_ns"] >= 2**62
            and primera_marca_ns is not None
            and ultima_marca_ns is not None
        ):
            duracion_episodio = max(
                0.0, (ultima_marca_ns - episode["start_time_ns"]) / 1e9
            )
        if duracion_episodio >= 0:
            informe["duration_seconds"] = float(duracion_episodio)
        ruta_informe = guardar_informe_calidad(informe, ruta_dataset)
        print(f"Dataset guardado: {cantidad} muestras en {ruta_dataset}")
        print(f"Informe de episodio guardado en {ruta_informe}")
        print(f"Acción experta: {cmd_vel_topic} | objetivo: {goal_topic}")
        print(
            f"Válidas: {informe['valid_percentage']:.1f}% | "
            f"descartadas: {informe['discarded_count']} | "
            f"duración: {informe['duration_seconds']:.2f} s"
        )
    return cantidad_total


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convierte rosbag2 al NPZ para Behavioral Cloning."
    )
    parser.add_argument("bag", help="Carpeta del rosbag2")
    parser.add_argument(
        "output",
        help="Archivo .npz (un episodio) o directorio (varios episodios)",
    )
    parser.add_argument(
        "--episode-id",
        help="ID de Lucas (p. ej. 33f23ed2_001) o ID numérico",
    )
    parser.add_argument("--scan-topic", default="/scan")
    parser.add_argument(
        "--cmd-vel-topic",
        default="auto",
        help=(
            "auto prefiere /cmd_vel_expert y, si no tiene datos, usa "
            "/cmd_vel_nav; nunca usa /cmd_vel"
        ),
    )
    parser.add_argument(
        "--goal-topic",
        default="auto",
        help=(
            "auto prefiere /navil/goal_pose y recurre a /goal_pose solo si "
            "no hay mensajes en el primero"
        ),
    )
    parser.add_argument(
        "--max-age",
        type=float,
        default=0.5,
        help="Antigüedad máxima del LiDAR en segundos",
    )
    parser.add_argument(
        "--pose-max-age",
        type=float,
        default=2.0,
        help="Antigüedad máxima de la pose obtenida mediante TF",
    )
    parser.add_argument(
        "--goal-max-age",
        type=float,
        default=3600.0,
        help=(
            "Antigüedad máxima del último evento de objetivo. La meta suele "
            "publicarse una vez y seguir vigente durante el episodio."
        ),
    )
    parser.add_argument(
        "--outcome",
        choices=("success", "failed", "cancelled", "interrupted", "unknown"),
        default="unknown",
        help="Resultado final del episodio para el informe complementario",
    )
    parser.add_argument(
        "--scan-max-range",
        type=float,
        default=RANGO_MAXIMO_LIDAR_METROS,
        help="Distancia en metros usada para lecturas LiDAR sin retorno",
    )
    parser.add_argument(
        "--scan-yaw-offset",
        type=float,
        default=None,
        help="Corrección adicional al yaw de TF del LiDAR (rad), normalmente 0",
    )
    parser.add_argument(
        "--scan-reduction",
        choices=("interp", "min"),
        default="interp",
        help="Reducción LiDAR; debe coincidir con scan_reduction del controlador",
    )
    parser.add_argument("--base-frame", default="base_link")
    parser.add_argument("--tf-topic", default="/tf")
    parser.add_argument("--tf-static-topic", default="/tf_static")
    parser.add_argument(
        "--image-topic",
        default="auto",
        help=(
            "auto detecta /oakd/rgb/preview/image_raw; usa off para un "
            "dataset v1 sin imagen"
        ),
    )
    parser.add_argument(
        "--image-max-age",
        type=float,
        default=0.15,
        help="Antigüedad máxima de la imagen al asociarla a una acción (s)",
    )
    parser.add_argument("--goal-source", choices=["goal", "plan"], default="goal")
    parser.add_argument("--plan-topic", default="/plan")
    parser.add_argument("--lookahead", type=float, default=1.0,
                        help="m por delante sobre el plan (solo --goal-source plan)")
    args = parser.parse_args()
    convertir(
        args.bag,
        args.output,
        episode_id=args.episode_id,
        scan_topic=args.scan_topic,
        cmd_vel_topic=args.cmd_vel_topic,
        goal_topic=args.goal_topic,
        antiguedad_maxima=args.max_age,
        antiguedad_maxima_pose=args.pose_max_age,
        antiguedad_maxima_objetivo=args.goal_max_age,
        rango_maximo_lidar=args.scan_max_range,
        desfase_yaw_lidar=args.scan_yaw_offset,
        resultado_episodio=args.outcome,
        base_frame=args.base_frame,
        scan_reduction=args.scan_reduction,
        tf_topic=args.tf_topic,
        tf_static_topic=args.tf_static_topic,
        image_topic=args.image_topic,
        antiguedad_maxima_imagen=args.image_max_age,
        goal_source=args.goal_source,
        plan_topic=args.plan_topic,
        lookahead=args.lookahead,
    )


if __name__ == "__main__":
    main()
