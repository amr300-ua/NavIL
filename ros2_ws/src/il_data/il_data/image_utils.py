"""Decodificación y redimensionado determinista de imágenes RGB."""

import numpy as np


"""
Su responsabilidad es tranformar las imagenes que llegan desde ROS2 en 
imágenes que pueda utilizar la IA (compañero 3)
"""
IMAGE_HEIGHT = 128
IMAGE_WIDTH = 128
IMAGE_SHAPE = (IMAGE_HEIGHT, IMAGE_WIDTH, 3)


def decode_rgb_image(message: object) -> np.ndarray:
    """Convierte una imagen ROS sin comprimir a RGB uint8 128×128."""
    encoding = message.encoding.lower()
    encodings = {
        "rgb8": (3, "rgb"),
        "bgr8": (3, "bgr"),
        "rgba8": (4, "rgba"),
        "bgra8": (4, "bgra"),
        "mono8": (1, "mono"),
        "8uc1": (1, "mono"),
    }
    if encoding not in encodings:
        raise ValueError(f"Encoding de imagen no compatible: {message.encoding}")

    canales, formato = encodings[encoding]
    alto, ancho, paso = int(message.height), int(message.width), int(message.step)
    if alto <= 0 or ancho <= 0 or paso < ancho * canales:
        raise ValueError("Dimensiones o step de imagen no válidos")
    bytes_necesarios = alto * paso
    datos = np.frombuffer(message.data, dtype=np.uint8)
    if datos.size < bytes_necesarios:
        raise ValueError("Los datos de imagen están incompletos")

    filas = datos[:bytes_necesarios].reshape(alto, paso)
    pixeles = filas[:, : ancho * canales].reshape(alto, ancho, canales)
    if formato in {"bgr", "bgra"}:
        rgb = pixeles[..., :3][..., ::-1]
    elif formato == "rgba":
        rgb = pixeles[..., :3]
    elif formato == "mono":
        rgb = np.repeat(pixeles, 3, axis=2)
    else:
        rgb = pixeles

    return resize_rgb(rgb, IMAGE_HEIGHT, IMAGE_WIDTH)


def resize_rgb(
    image: np.ndarray, height: int, width: int
) -> np.ndarray:
    """Redimensiona RGB uint8 mediante interpolación bilineal."""
    if (
        image.ndim != 3
        or image.shape[2] != 3
        or image.shape[0] <= 0
        or image.shape[1] <= 0
        or image.dtype != np.uint8
    ):
        raise ValueError("La imagen debe ser RGB uint8 con dimensiones positivas")
    if height <= 0 or width <= 0:
        raise ValueError("La resolución de destino debe ser positiva")
    if image.shape[:2] == (height, width):
        return image.copy()

    source_height, source_width = image.shape[:2]
    y = np.linspace(0, source_height - 1, height, dtype=np.float32)
    x = np.linspace(0, source_width - 1, width, dtype=np.float32)
    y0 = np.floor(y).astype(np.intp)
    x0 = np.floor(x).astype(np.intp)
    y1 = np.minimum(y0 + 1, source_height - 1)
    x1 = np.minimum(x0 + 1, source_width - 1)
    wy = (y - y0)[:, None, None]
    wx = (x - x0)[None, :, None]

    top = image[y0, :, :].astype(np.float32)
    bottom = image[y1, :, :].astype(np.float32)
    vertical = top * (1.0 - wy) + bottom * wy
    left = vertical[:, x0, :]
    right = vertical[:, x1, :]
    resized = left * (1.0 - wx) + right * wx
    return np.rint(np.clip(resized, 0, 255)).astype(np.uint8)
