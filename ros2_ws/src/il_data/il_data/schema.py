
"""
Define el esquema de datos para el aprendizaje por imitación
en navegación (NavIL).

Cada MuestraNavegacion representa una observación del robot
junto con la acción correspondiente proporcionada por Nav2.

Su función es definir que información tiene que contener
cada muestra de entrenamiento.
En el ciclo 3 hemos añadido que la muestra pueda añadir una imagen.
"""

import math
from dataclasses import dataclass

import numpy as np

from .image_utils import IMAGE_SHAPE


# Configuración del esquema
VERSION_ESQUEMA = "1.0"
VERSION_ESQUEMA_MULTIMODAL = "2.0"

# Número inicial de lecturas LiDAR que utilizará el modelo.
# Este valor podrá modificarse al comprobar la configuración
# real del sensor.
NUM_LECTURAS_LIDAR = 90
RANGO_MAXIMO_LIDAR_METROS = 12.0

"""
Esta función resuelve la diferencia entre los módulos: 
el experto puede generar identificadores de texto, pero el contrato de entrennamiento utiliza identificadores enteros.

"""
def normalizar_id_episodio(identificador: int | str) -> tuple[int, str]:
    """Devuelve el ID entero del NPZ y conserva el ID original del episodio.

    El experto usa identificadores como ``33f23ed2_001``. El NPZ de la
    integrante 3 requiere un entero, así que se usa el sufijo numérico; el ID
    completo se conserva en los metadatos laterales.
    """
    if isinstance(identificador, bool):
        raise ValueError("El identificador del episodio no puede ser booleano")
    if isinstance(identificador, int):
        if identificador < 0:
            raise ValueError("El identificador del episodio debe ser no negativo")
        return identificador, str(identificador)
    if not isinstance(identificador, str) or not identificador.strip():
        raise ValueError("El identificador del episodio debe ser texto o entero")

    identificador = identificador.strip()
    sufijo = identificador.rsplit("_", 1)[-1]
    if not sufijo.isdecimal():
        raise ValueError(
            "El ID textual debe terminar en un sufijo numérico, "
            "por ejemplo 33f23ed2_001"
        )
    return int(sufijo), identificador


@dataclass
class MuestraNavegacion:
    """
    Representa una pareja observación-acción para el aprendizaje
    por imitación.

    Las lecturas LiDAR deben estar previamente procesadas:
    - Longitud fija (NUM_LECTURAS_LIDAR).
    - Distancias expresadas en metros.
    - Sin valores NaN ni infinitos.
    """

    marca_temporal: float
    id_episodio: int
    lecturas_lidar: list[float]

    distancia_objetivo: float
    angulo_objetivo: float

    velocidad_lineal_experta: float
    velocidad_angular_experta: float

    imagen_rgb: np.ndarray | None = None
    version_esquema: str | None = None

    def __post_init__(self) -> None:
        """Comprueba que los datos de la muestra sean válidos."""
        if self.version_esquema is None:
            self.version_esquema = (
                VERSION_ESQUEMA_MULTIMODAL
                if self.imagen_rgb is not None
                else VERSION_ESQUEMA
            )

        if not math.isfinite(self.marca_temporal) or self.marca_temporal < 0:
            raise ValueError(
                "La marca temporal debe ser un número válido y no negativo"
            )

        if (
            isinstance(self.id_episodio, bool)
            or not isinstance(self.id_episodio, int)
            or self.id_episodio < 0
        ):
            raise ValueError("El identificador del episodio debe ser un entero no negativo")

        if len(self.lecturas_lidar) != NUM_LECTURAS_LIDAR:
            raise ValueError(
                f"Las lecturas LiDAR deben contener exactamente "
                f"{NUM_LECTURAS_LIDAR} valores, pero se han recibido "
                f"{len(self.lecturas_lidar)}"
            )

        for indice, distancia in enumerate(self.lecturas_lidar):
            if not math.isfinite(distancia) or distancia < 0:
                raise ValueError(
                    f"Lectura LiDAR no válida en la posición {indice}: "
                    f"{distancia}"
                )

        if not math.isfinite(self.distancia_objetivo) or self.distancia_objetivo < 0:
            raise ValueError(
                "La distancia al objetivo debe ser válida y no negativa"
            )

        if not math.isfinite(self.angulo_objetivo):
            raise ValueError("El ángulo al objetivo debe ser un número válido")

        if not -math.pi <= self.angulo_objetivo <= math.pi:
            raise ValueError("El ángulo al objetivo debe estar entre -pi y pi")

        if not math.isfinite(self.velocidad_lineal_experta):
            raise ValueError("La velocidad lineal experta no es válida")

        if not math.isfinite(self.velocidad_angular_experta):
            raise ValueError("La velocidad angular experta no es válida")
        if self.imagen_rgb is not None:
            if self.imagen_rgb.shape != IMAGE_SHAPE:
                raise ValueError(
                    f"La imagen debe tener forma {IMAGE_SHAPE}, "
                    f"pero se recibió {self.imagen_rgb.shape}"
                )
            if self.imagen_rgb.dtype != np.uint8:
                raise ValueError("La imagen debe tener tipo uint8")
