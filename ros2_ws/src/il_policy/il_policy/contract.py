"""Contrato de datos entre il_data, il_policy e il_control.

* **v1** (``CONTRACT_VERSION``): LiDAR de 90 rayos + objetivo ``[dist, ángulo]``.
* **v2** (``MULTIMODAL_CONTRACT_VERSION``, ciclo 3): además ``image``, RGB
  ``uint8`` de 128×128 (la cámara ``/oakd/rgb/preview/image_raw`` que graba
  il_data). La red la reduce a ``image_size``×``image_size`` (64 por defecto)
  con media por bloques, igual en entrenamiento y en inferencia.

No depende de PyTorch.
"""

from dataclasses import asdict, dataclass
import math
from typing import Mapping, Optional, Sequence

import numpy as np

CONTRACT_VERSION = '1.0'             # LiDAR + objetivo
MULTIMODAL_CONTRACT_VERSION = '2.0'  # + cámara (ciclo 3)
SUPPORTED_CONTRACT_VERSIONS = (CONTRACT_VERSION, MULTIMODAL_CONTRACT_VERSION)
SCAN_SIZE = 90
GOAL_SIZE = 2
INPUT_SIZE = SCAN_SIZE + GOAL_SIZE
OUTPUT_SIZE = 2  # (v, w)
IMAGE_SOURCE_SIZE = 128  # lado de las imágenes que guarda il_data (v2)

REQUIRED_KEYS = ('scan', 'goal', 'v', 'w', 'episode_id')
GOAL_ENCODINGS = ('angle', 'sincos')


@dataclass
class ContractConfig:
    """Parámetros de normalización y límites. Se guardan dentro del checkpoint."""

    scan_size: int = SCAN_SIZE
    scan_max_range: float = 12.0
    goal_max_dist: float = 10.0
    v_max: float = 0.30
    w_max: float = 1.50
    image_size: int = 64     # lado de la imagen que ve la CNN (solo modelos con cámara)
    # Ciclo 4: 'angle' = [dist, ángulo/π] (ciclos 1-3); 'sincos' = [dist, sin, cos],
    # sin el salto de +1 a -1 cuando el objetivo queda justo detrás (±π).
    goal_encoding: str = 'angle'

    def __post_init__(self):
        if self.goal_encoding not in GOAL_ENCODINGS:
            raise ValueError(f'goal_encoding debe ser uno de {GOAL_ENCODINGS}')

    @property
    def goal_feature_size(self) -> int:
        return 3 if self.goal_encoding == 'sincos' else 2

    @property
    def input_size(self) -> int:
        return self.scan_size + self.goal_feature_size

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping) -> 'ContractConfig':
        fields = cls.__dataclass_fields__.keys()
        return cls(**{k: d[k] for k in fields if k in d})


def scan_angles(scan_size: int = SCAN_SIZE) -> np.ndarray:
    """Ángulo (rad, en [-pi, pi)) de cada rayo según la convención del contrato."""
    a = np.arange(scan_size) * (2.0 * math.pi / scan_size)
    return wrap_angle(a)


def wrap_angle(a):
    """Normaliza ángulos a [-pi, pi)."""
    return (np.asarray(a) + math.pi) % (2.0 * math.pi) - math.pi


def sanitize_scan(scan, cfg: ContractConfig) -> np.ndarray:
    """Valida y limpia LiDAR. Acepta forma (90,) o (N, 90)."""
    s = np.asarray(scan, dtype=np.float32)
    if s.shape[-1] != cfg.scan_size:
        raise ValueError(
            f'scan debe tener {cfg.scan_size} valores, recibido forma {s.shape}')
    s = np.nan_to_num(s, nan=cfg.scan_max_range, posinf=cfg.scan_max_range,
                      neginf=0.0)
    return np.clip(s, 0.0, cfg.scan_max_range)


def sanitize_goal(goal) -> np.ndarray:
    """Valida el objetivo [distancia, ángulo]. Acepta forma (2,) o (N, 2)."""
    g = np.asarray(goal, dtype=np.float32)
    if g.shape[-1] != GOAL_SIZE:
        raise ValueError(f'goal debe ser [distancia, angulo], recibido forma {g.shape}')
    if not np.all(np.isfinite(g)):
        raise ValueError('goal contiene NaN o inf')
    g = g.copy()
    g[..., 0] = np.maximum(g[..., 0], 0.0)
    g[..., 1] = wrap_angle(g[..., 1])
    return g


def build_features(scan, goal, cfg: ContractConfig) -> np.ndarray:
    """Convierte (scan, goal) en el vector normalizado de entrada a la red.

    scan / max_range -> [0, 1]; dist / goal_max_dist -> [0, 1]; y el ángulo
    como ángulo / pi -> [-1, 1] (``angle``, 92 entradas) o como sin y cos
    (``sincos``, 93 entradas). Devuelve float32 de forma (..., cfg.input_size).
    """
    s = sanitize_scan(scan, cfg) / cfg.scan_max_range
    g = sanitize_goal(goal)
    d = np.clip(g[..., 0:1] / cfg.goal_max_dist, 0.0, 1.0)
    if cfg.goal_encoding == 'sincos':
        a = np.concatenate([np.sin(g[..., 1:2]), np.cos(g[..., 1:2])], axis=-1)
    else:
        a = g[..., 1:2] / math.pi
    return np.concatenate([s, d, a], axis=-1).astype(np.float32)


def observation_to_features(observation: Mapping, cfg: ContractConfig) -> np.ndarray:
    """Valida un diccionario de observación y devuelve el vector (cfg.input_size,)."""
    for key in ('scan', 'goal'):
        if key not in observation:
            raise KeyError(f"La observación debe contener '{key}'")
    return build_features(observation['scan'], observation['goal'], cfg)


def normalize_targets(v, w, cfg: ContractConfig) -> np.ndarray:
    """(v, w) físicos -> objetivo normalizado en [-1, 1] para la red."""
    t = np.stack([np.asarray(v) / cfg.v_max, np.asarray(w) / cfg.w_max], axis=-1)
    return np.clip(t, -1.0, 1.0).astype(np.float32)


def denormalize_targets(t, cfg: ContractConfig):
    """Salida normalizada de la red -> (v, w) físicos."""
    t = np.asarray(t)
    return t[..., 0] * cfg.v_max, t[..., 1] * cfg.w_max


# ------------------------------------------------------------------ cámara
def prepare_images(image, cfg: ContractConfig) -> np.ndarray:
    """RGB ``uint8`` de forma (H, W, 3) o (N, H, W, 3) -> (..., S, S, 3) con
    ``S = cfg.image_size``.

    Si H y W son múltiplos de S (128 -> 64, 32...) se promedia por bloques,
    que es rápido y no introduce aliasing. Si no, se usa el redimensionado
    bilineal de ``il_data.image_utils`` (el mismo del conversor de bags).
    """
    img = np.asarray(image)
    if img.ndim not in (3, 4) or img.shape[-1] != 3:
        raise ValueError(f'image debe ser RGB (H, W, 3) o (N, H, W, 3), recibido {img.shape}')
    if img.dtype != np.uint8:
        raise ValueError(f'image debe ser uint8 (0-255), recibido {img.dtype}')
    size = int(cfg.image_size)
    h, w = img.shape[-3], img.shape[-2]
    if (h, w) == (size, size):
        return img
    if h % size == 0 and w % size == 0 and h // size == w // size:
        k = h // size
        blocks = img.reshape(img.shape[:-3] + (size, k, size, k, 3)).astype(np.float32)
        return np.rint(blocks.mean(axis=(-4, -2))).astype(np.uint8)
    from il_data.image_utils import resize_rgb
    if img.ndim == 3:
        return resize_rgb(img, size, size)
    return np.stack([resize_rgb(i, size, size) for i in img])


def mirror_images(image: np.ndarray) -> np.ndarray:
    """Refleja izquierda <-> derecha (eje de columnas), coherente con el
    reflejo del LiDAR (``scan'[i] = scan[-i]``) y con ``w -> -w``."""
    return np.ascontiguousarray(np.asarray(image)[..., ::-1, :])


def observation_image(observation: Mapping, cfg: ContractConfig) -> np.ndarray:
    """Imagen (S, S, 3) de una observación para un modelo con cámara."""
    if 'image' not in observation or observation['image'] is None:
        raise KeyError("Este modelo usa la cámara: la observación debe contener 'image' "
                       '(RGB uint8, idealmente 128x128 como en il_data)')
    img = prepare_images(observation['image'], cfg)
    if img.ndim != 3:
        raise ValueError('La observación debe contener una sola imagen (H, W, 3)')
    return img


def validate_dataset(data: Mapping[str, np.ndarray], cfg: ContractConfig,
                     require_image: Optional[bool] = None) -> int:
    """Comprueba claves y formas del dataset. Devuelve N.

    ``image`` es opcional (contrato v2); con ``require_image=True`` se exige.
    """
    missing = [k for k in REQUIRED_KEYS if k not in data]
    if missing:
        raise KeyError(f'Faltan claves en el dataset: {missing}')
    n = len(data['v'])
    expected: Sequence = (
        ('scan', (n, cfg.scan_size)), ('goal', (n, GOAL_SIZE)),
        ('w', (n,)), ('episode_id', (n,)),
    )
    for key, shape in expected:
        if data[key].shape != shape:
            raise ValueError(f'{key}: forma {data[key].shape}, esperada {shape}')
    if n == 0:
        raise ValueError('Dataset vacío')
    if require_image and 'image' not in data:
        raise KeyError("El modelo usa la cámara y el dataset no tiene 'image' (contrato v2)")
    if 'image' in data:
        img = data['image']
        if img.ndim != 4 or img.shape[0] != n or img.shape[-1] != 3:
            raise ValueError(f'image: forma {img.shape}, esperada ({n}, H, W, 3)')
        if img.dtype != np.uint8:
            raise ValueError(f'image debe ser uint8, recibido {img.dtype}')
    return n


def contract_version_for(uses_image: bool) -> str:
    return MULTIMODAL_CONTRACT_VERSION if uses_image else CONTRACT_VERSION
