"""Arquitecturas de política.

* ``mlp`` (ciclos 1-2): LiDAR + objetivo, 92 -> 128 -> 128 -> 64 -> 2.
* ``cnn`` (ciclo 3): cámara + LiDAR + objetivo. Una CNN pequeña resume la
  imagen en un vector, una MLP resume LiDAR + objetivo y una cabeza común
  predice ``(v, w)``::

      imagen S×S×3 ─ conv 32 ─ conv 64 ─ conv 96 ─ conv 128 ─ GAP ─ 128 ─┐
                                                                        ├─ 128 ─ 64 ─ tanh ─ (v, w)
      90 LiDAR + [dist, ángulo] ───────────── Dense 128 ─ Dense 64 ─────┘

  Con ``use_lidar: false`` la rama LiDAR solo recibe el objetivo (la red
  navega con cámara + objetivo): sirve para medir qué aporta cada sensor.

Todos los modelos tienen la misma firma ``forward(x, image=None)``: ``x`` es
el vector normalizado (B, 92), o (B, 93) con ``goal_encoding: sincos``, y ``image`` el tensor ``uint8`` (B, S, S, 3)
tal cual sale de ``contract.prepare_images``. La normalización de la imagen
va dentro de la red, así es idéntica al entrenar y en el robot.
"""

from typing import Optional, Sequence

import torch
from torch import nn

from il_policy.contract import GOAL_SIZE, INPUT_SIZE, OUTPUT_SIZE

ARCHITECTURES = ('mlp', 'cnn')


def _mlp(sizes: Sequence[int], dropout: float) -> nn.Sequential:
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class MLPPolicy(nn.Module):
    """MLP de Behavioral Cloning.

    Entrada: vector normalizado (LiDAR + objetivo), forma (B, 92).
    Salida: (v, w) normalizados en [-1, 1] gracias a ``tanh``; la clase
    ``ILPolicy`` los reescala a m/s y rad/s.
    """

    uses_image = False

    def __init__(self, input_size: int = INPUT_SIZE,
                 hidden: Sequence[int] = (128, 128, 64),
                 output_size: int = OUTPUT_SIZE, dropout: float = 0.0):
        super().__init__()
        self.config = {
            'arch': 'mlp', 'input_size': int(input_size),
            'hidden': [int(h) for h in hidden],
            'output_size': int(output_size), 'dropout': float(dropout),
        }
        layers = []
        prev = input_size
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, output_size))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, image: Optional[torch.Tensor] = None) -> torch.Tensor:
        return torch.tanh(self.net(x))


class ConvEncoder(nn.Module):
    """CNN pequeña: bloques conv 3×3 con stride 2 + BatchNorm + ReLU y
    global average pooling. Para 64×64 deja un mapa 4×4 antes del pooling."""

    def __init__(self, channels: Sequence[int] = (32, 64, 96, 128), emb: int = 128,
                 dropout: float = 0.0):
        super().__init__()
        layers, prev = [], 3
        for c in channels:
            layers += [nn.Conv2d(prev, c, 3, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(c), nn.ReLU(inplace=True)]
            prev = c
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        proj = [nn.Flatten(), nn.Linear(prev, emb), nn.ReLU()]
        if dropout > 0:
            proj.append(nn.Dropout(dropout))
        self.proj = nn.Sequential(*proj)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.proj(self.pool(self.features(image)))


class MultimodalPolicy(nn.Module):
    """Cámara + LiDAR + objetivo -> (v, w) normalizados en [-1, 1]."""

    uses_image = True

    def __init__(self, image_size: int = 64, channels: Sequence[int] = (32, 64, 96, 128),
                 image_emb: int = 128, lidar_hidden: Sequence[int] = (128, 64),
                 head_hidden: Sequence[int] = (128, 64), use_lidar: bool = True,
                 dropout: float = 0.1, output_size: int = OUTPUT_SIZE,
                 input_size: int = INPUT_SIZE, goal_size: int = GOAL_SIZE):
        super().__init__()
        self.config = {
            'arch': 'cnn', 'image_size': int(image_size),
            'input_size': int(input_size), 'goal_size': int(goal_size),
            'channels': [int(c) for c in channels], 'image_emb': int(image_emb),
            'lidar_hidden': [int(h) for h in lidar_hidden],
            'head_hidden': [int(h) for h in head_hidden],
            'use_lidar': bool(use_lidar), 'dropout': float(dropout),
            'output_size': int(output_size),
        }
        self.use_lidar = bool(use_lidar)
        self.goal_size = int(goal_size)
        self.encoder = ConvEncoder(channels, image_emb, dropout)
        vec_in = input_size if self.use_lidar else goal_size
        self.vector = _mlp([vec_in, *lidar_hidden], dropout)
        vec_out = lidar_hidden[-1] if lidar_hidden else vec_in
        self.head = nn.Sequential(_mlp([image_emb + vec_out, *head_hidden], dropout),
                                  nn.Linear(head_hidden[-1] if head_hidden
                                            else image_emb + vec_out, output_size))
        # (x/255 - 0.5) / 0.5 -> [-1, 1]
        self.register_buffer('img_scale', torch.tensor(2.0 / 255.0))

    def forward(self, x: torch.Tensor, image: Optional[torch.Tensor] = None) -> torch.Tensor:
        if image is None:
            raise ValueError('MultimodalPolicy necesita la imagen de la cámara')
        img = image.permute(0, 3, 1, 2).float() * self.img_scale - 1.0  # (B, 3, S, S)
        vec = x if self.use_lidar else x[:, -self.goal_size:]
        z = torch.cat([self.encoder(img), self.vector(vec)], dim=1)
        return torch.tanh(self.head(z))


def build_model(config: dict) -> nn.Module:
    """Reconstruye un modelo a partir de ``model.config`` (guardado en el checkpoint)
    o de la sección ``model:`` del YAML (más ``image_size`` del contrato)."""
    arch = config.get('arch', 'mlp')
    if arch == 'mlp':
        return MLPPolicy(
            input_size=config.get('input_size', INPUT_SIZE),
            hidden=config.get('hidden', (128, 128, 64)),
            output_size=config.get('output_size', OUTPUT_SIZE),
            dropout=config.get('dropout', 0.0),
        )
    if arch == 'cnn':
        return MultimodalPolicy(
            image_size=config.get('image_size', 64),
            channels=config.get('channels', (32, 64, 96, 128)),
            image_emb=config.get('image_emb', 128),
            lidar_hidden=config.get('lidar_hidden', (128, 64)),
            head_hidden=config.get('head_hidden', (128, 64)),
            use_lidar=config.get('use_lidar', True),
            dropout=config.get('dropout', 0.1),
            output_size=config.get('output_size', OUTPUT_SIZE),
            input_size=config.get('input_size', INPUT_SIZE),
            goal_size=config.get('goal_size', GOAL_SIZE),
        )
    raise ValueError(f'Arquitectura desconocida: {arch} (disponibles: {ARCHITECTURES})')


def arch_uses_image(model_cfg: dict) -> bool:
    return model_cfg.get('arch', 'mlp') == 'cnn'


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
