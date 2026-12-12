import argparse
import time
from typing import Mapping, Optional, Tuple

import numpy as np
import torch

from il_policy.contract import (SUPPORTED_CONTRACT_VERSIONS, ContractConfig, build_features,
                                denormalize_targets, observation_image,
                                observation_to_features, prepare_images)
from il_policy.model import MLPPolicy, build_model


class ILPolicy:
    """Envuelve modelo + normalización + límites detrás de ``predict``.

    ``uses_image`` indica si el modelo necesita la cámara (contrato v2). En ese
    caso la observación debe llevar ``'image'``: RGB ``uint8`` (H, W, 3), con
    el mismo preprocesado que il_data (``image_from_msg`` lo hace desde un
    ``sensor_msgs/Image``).
    """

    def __init__(self, model: torch.nn.Module, cfg: ContractConfig,
                 device: str = 'cpu', meta: Optional[dict] = None):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.cfg = cfg
        self.meta = meta or {}
        self.uses_image = bool(getattr(model, 'uses_image', False))

    # ------------------------------------------------------------------ carga
    @classmethod
    def load(cls, path: str, device: str = 'cpu') -> 'ILPolicy':
        ckpt = torch.load(path, map_location=device, weights_only=False)
        version = ckpt.get('contract_version')
        if version not in SUPPORTED_CONTRACT_VERSIONS:
            raise RuntimeError(f'Checkpoint con contrato {version}, el código admite '
                               f'{SUPPORTED_CONTRACT_VERSIONS}')
        model = build_model(ckpt['model_config'])
        model.load_state_dict(ckpt['model_state'])
        cfg = ContractConfig.from_dict(ckpt['contract'])
        meta = {k: ckpt.get(k) for k in ('metrics', 'train_args', 'created')}
        return cls(model, cfg, device, meta)

    @classmethod
    def untrained(cls, cfg: Optional[ContractConfig] = None, seed: int = 0,
                  arch: str = 'mlp') -> 'ILPolicy':
        torch.manual_seed(seed)
        cfg = cfg or ContractConfig()
        model = build_model({'arch': arch, 'image_size': cfg.image_size,
                             'input_size': cfg.input_size,
                             'goal_size': cfg.goal_feature_size})
        return cls(model, cfg)

    # -------------------------------------------------------------- inferencia
    @torch.no_grad()
    def predict(self, observation: Mapping) -> Tuple[float, float]:
        """observation = {'scan': 90 floats, 'goal': [dist, ang]} -> (v, w).

        Con un modelo de cámara hace falta además ``'image'`` (RGB uint8)."""
        x = observation_to_features(observation, self.cfg)
        img = None
        if self.uses_image:
            img = torch.from_numpy(observation_image(observation, self.cfg)).unsqueeze(0)
            img = img.to(self.device)
        out = self.model(torch.from_numpy(x).unsqueeze(0).to(self.device), img)
        v, w = denormalize_targets(out[0].cpu().numpy(), self.cfg)
        return self._clip(float(v), float(w))

    @torch.no_grad()
    def predict_batch(self, scan: np.ndarray, goal: np.ndarray,
                      image: Optional[np.ndarray] = None,
                      batch_size: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
        """Versión vectorizada: scan (N, 90), goal (N, 2)[, image (N, H, W, 3)]
        -> v (N,), w (N,). Va por lotes para no llenar la memoria con imágenes."""
        if self.uses_image and image is None:
            raise KeyError("Este modelo usa la cámara: falta 'image'")
        x_all = build_features(scan, goal, self.cfg)
        outs = []
        for i in range(0, len(x_all), batch_size):
            x = torch.from_numpy(x_all[i:i + batch_size]).to(self.device)
            img = None
            if self.uses_image:
                img = torch.from_numpy(prepare_images(image[i:i + batch_size], self.cfg))
                img = img.to(self.device)
            outs.append(self.model(x, img).cpu().numpy())
        out = np.concatenate(outs) if outs else np.zeros((0, 2), np.float32)
        v, w = denormalize_targets(out, self.cfg)
        return (np.clip(v, -self.cfg.v_max, self.cfg.v_max),
                np.clip(w, -self.cfg.w_max, self.cfg.w_max))

    def _clip(self, v: float, w: float) -> Tuple[float, float]:
        if not (np.isfinite(v) and np.isfinite(w)):
            return 0.0, 0.0  # nunca devolver NaN al robot
        return (float(np.clip(v, -self.cfg.v_max, self.cfg.v_max)),
                float(np.clip(w, -self.cfg.w_max, self.cfg.w_max)))


_DEFAULT: Optional[ILPolicy] = None


def predict(observation: Mapping) -> Tuple[float, float]:
    """Función con la firma exacta del contrato. Usa un modelo sin entrenar
    salvo que antes se llame a ``set_default_policy``."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = ILPolicy.untrained()
    return _DEFAULT.predict(observation)


def set_default_policy(policy: ILPolicy) -> None:
    global _DEFAULT
    _DEFAULT = policy


def image_from_msg(msg) -> np.ndarray:
    """``sensor_msgs/Image`` -> RGB uint8 128×128, con el mismo código que usa
    il_data al convertir los bags (así la red ve en el robot lo mismo que vio
    al entrenar). Para il_control: ``obs['image'] = image_from_msg(msg)``."""
    from il_data.image_utils import decode_rgb_image
    return decode_rgb_image(msg)


def main(argv=None):
    """Demo: carga un checkpoint y predice sobre observaciones de ejemplo."""
    p = argparse.ArgumentParser(description='Demo de inferencia de il_policy')
    p.add_argument('--model', default=None, help='checkpoint .pt (si no, modelo sin entrenar)')
    p.add_argument('--n', type=int, default=1000, help='repeticiones para medir latencia')

    p.add_argument('--arch', default='mlp', help='sin --model: mlp o cnn')
    args = p.parse_args(argv)

    policy = (ILPolicy.load(args.model) if args.model
              else ILPolicy.untrained(arch=args.arch))
    print(f'Modelo: {policy.model.config.get("arch")} | cámara: '
          f'{"sí" if policy.uses_image else "no"}')
    cases = {
        'pasillo libre, objetivo delante': {'scan': [5.0] * 90, 'goal': [3.0, 0.0]},
        'objetivo a la izquierda': {'scan': [5.0] * 90, 'goal': [2.0, 1.2]},
        'objetivo a la derecha': {'scan': [5.0] * 90, 'goal': [2.0, -1.2]},
        'pared delante': {'scan': [0.35] * 10 + [5.0] * 71 + [0.35] * 9, 'goal': [3.0, 0.0]},
        'LiDAR con inf/NaN': {'scan': [float('inf')] * 45 + [float('nan')] * 45, 'goal': [1.0, 0.0]},
    }
    if policy.uses_image:  # imagen gris neutra: la demo comprueba la tubería, no la visión
        for obs in cases.values():
            obs['image'] = np.full((128, 128, 3), 128, np.uint8)
    for name, obs in cases.items():
        v, w = policy.predict(obs)
        print(f'{name:35s} -> v={v:+.3f} m/s  w={w:+.3f} rad/s')

    obs = cases['pasillo libre, objetivo delante']
    t0 = time.perf_counter()
    for _ in range(args.n):
        policy.predict(obs)
    dt = (time.perf_counter() - t0) / args.n * 1e3
    print(f'Latencia media de predict(): {dt:.3f} ms')


if __name__ == '__main__':
    main()
