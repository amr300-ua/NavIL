"""Demostraciones de Nav2: carga, control de calidad, limpieza y split.

Los datos los genera ``il_data`` (``navil-bag-to-dataset``): un
``episodio_XXX.npz`` por recorrido con las claves del contrato y, al lado,
``episodio_XXX.metadata.json`` con el resultado del recorrido (``outcome``).
La lectura y validación del .npz se delega en ``il_data.dataset_io.cargar_npz``
para que haya un único lector del formato en todo el proyecto.

Preparación antes de entrenar (sección ``data:`` de ``policy_mlp.yaml``):

* **Recorridos fallidos.** Se descarta un episodio si su ``outcome`` es
  ``failed``/``cancelled``/``interrupted``, si la última muestra queda a más de
  ``goal_tol`` del objetivo, si el LiDAR baja de ``collision_dist`` o si tiene
  menos de ``min_episode_len`` muestras. Clonar fallos enseña a fallar.
* **Muestras paradas.** Mientras Nav2 calcula el plan publica ``(0, 0)`` lejos
  del objetivo; si se dejan, la red aprende a quedarse quieta.
* **Simetría (solo train).** Reflejar izquierda↔derecha da otra demostración
  válida: ``scan'[i] = scan[-i mod 90]``, ángulo → −ángulo, ``w → −w`` y,
  con cámara, la imagen volteada en horizontal. En la MLP se duplica el
  conjunto de train; en los modelos con cámara se aplica al vuelo a la mitad
  de cada lote (``random_mirror_batch``) para no duplicar las imágenes en RAM.

Cámara (ciclo 3, contrato v2): si los ``.npz`` traen ``image`` (RGB 128×128 de
il_data) se cargan reducidas a ``image_size`` (64 por defecto). No se pueden
mezclar ficheros con y sin imagen.

El split train/val/test se hace por episodios y ANTES de limpiar, así el
reparto no depende de la limpieza y las variantes se comparan sobre los
mismos recorridos de test.

Inspección por línea de comandos::

    ros2 run il_policy inspect_dataset --data data/nav2_runs
"""

import argparse
import csv
from dataclasses import asdict, dataclass
import glob
import json
import math
import os
from typing import Dict, List, Mapping, Optional, Tuple, Union

from il_data.dataset_io import CLAVES_DATASET, cargar_npz
import numpy as np
import torch
from torch.utils.data import Dataset

from il_policy.contract import (ContractConfig, build_features, mirror_images,
                                normalize_targets, prepare_images, sanitize_scan,
                                scan_angles, validate_dataset)

PathLike = Union[str, os.PathLike]

# outcome del informe de il_data -> 1 llegó / 0 falló (unknown = sin dato)
OUTCOME_TO_SUCCESS = {'success': 1, 'failed': 0, 'cancelled': 0, 'interrupted': 0}


@dataclass
class DataConfig:
    """Opciones de limpieza y aumento (sección ``data:`` del YAML)."""

    filter_failed: bool = True
    goal_tol: float = 0.5           # m — distancia final máxima para "llegó"
    collision_dist: float = 0.15    # m — LiDAR mínimo por debajo = contacto
    min_episode_len: int = 10       # muestras
    drop_idle: bool = True
    idle_eps: float = 0.01          # m/s y rad/s
    augment_mirror: bool = True
    drop_reverse: bool = False      # ciclo 4: quitar muestras marcha atrás (v < -reverse_eps)
    reverse_eps: float = 0.02       # m/s

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[Mapping]) -> 'DataConfig':
        fields = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in (d or {}).items() if k in fields})


# --------------------------------------------------------------------- carga
def read_outcome(npz_path: PathLike) -> Optional[int]:
    """1 / 0 según el ``outcome`` de ``<fichero>.metadata.json``; None si no hay."""
    meta = os.path.splitext(str(npz_path))[0] + '.metadata.json'
    if not os.path.exists(meta):
        return None
    try:
        with open(meta, encoding='utf-8') as f:
            outcome = json.load(f).get('outcome', 'unknown')
    except (OSError, ValueError):
        return None
    return OUTCOME_TO_SUCCESS.get(str(outcome).lower())


def load_npz(paths: Union[PathLike, List[PathLike]], cfg: ContractConfig,
             load_images: Optional[bool] = None) -> Dict[str, np.ndarray]:
    """Carga uno o varios .npz (o directorios con .npz) y los concatena.

    Los ``episode_id`` se reindexan por fichero para que no colisionen.
    Añade ``success`` por muestra: 1 / 0 desde el informe de il_data o -1 si
    no se conoce (solo se usa el informe si el fichero tiene un único episodio).

    ``load_images``: ``None`` carga ``image`` si los ficheros la traen,
    ``False`` la ignora (ahorra memoria con la MLP) y ``True`` la exige.
    Las imágenes se devuelven ya reducidas a ``cfg.image_size``.
    """
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    files: List[str] = []
    for p in map(str, paths):
        files += sorted(glob.glob(os.path.join(p, '*.npz'))) if os.path.isdir(p) else [p]
    if not files:
        raise FileNotFoundError(f'No se encontraron .npz en {paths}')

    parts = {k: [] for k in CLAVES_DATASET + ('success',)}
    with_image = []
    offset = 0
    for f in files:
        d = cargar_npz(f)
        validate_dataset(d, cfg)
        with_image.append('image' in d)
        if with_image[0] != with_image[-1]:
            raise ValueError('Hay .npz con imagen (v2) y sin imagen (v1) mezclados: '
                             'guárdalos en carpetas distintas')
        if load_images is True and not with_image[-1]:
            raise KeyError(f"{f} no tiene 'image': el modelo con cámara necesita el "
                           'contrato v2 de il_data')
        if with_image[-1] and load_images is not False:
            parts.setdefault('image', []).append(prepare_images(d['image'], cfg))
        n = len(d['v'])
        _, ep = np.unique(d['episode_id'], return_inverse=True)
        flag = read_outcome(f) if ep.max() == 0 else None
        d['episode_id'] = ep.astype(np.int64) + offset
        d['success'] = np.full(n, -1 if flag is None else flag, np.int8)
        offset += int(ep.max()) + 1
        for k in CLAVES_DATASET + ('success',):
            parts[k].append(d[k])
    return {k: np.concatenate(v) for k, v in parts.items()}


def select(data: Mapping[str, np.ndarray], mask: np.ndarray) -> Dict[str, np.ndarray]:
    """Aplica una máscara por muestra a todas las claves."""
    return {k: v[mask] for k, v in data.items()}


# -------------------------------------------------------- control de calidad
def episode_summary(data: Mapping[str, np.ndarray], cfg: ContractConfig,
                    dcfg: DataConfig) -> Dict[str, np.ndarray]:
    """Estadísticas por episodio y motivo de rechazo (vacío = se conserva)."""
    ep = data['episode_id']
    ids, counts = np.unique(ep, return_counts=True)
    min_scan = sanitize_scan(data['scan'], cfg).min(axis=1)
    idle = (np.abs(data['v']) < dcfg.idle_eps) & (np.abs(data['w']) < dcfg.idle_eps)
    s = {k: np.zeros(len(ids), np.float32) for k in
         ('start_dist', 'final_dist', 'min_scan', 'idle_frac', 'mean_v')}
    s.update(episode_id=ids, length=counts, success=np.full(len(ids), -1, np.int8))
    for k, e in enumerate(ids):
        m = np.flatnonzero(ep == e)
        s['start_dist'][k], s['final_dist'][k] = data['goal'][m[0], 0], data['goal'][m[-1], 0]
        s['min_scan'][k] = min_scan[m].min()
        s['idle_frac'][k] = idle[m].mean()
        s['mean_v'][k] = data['v'][m].mean()
        s['success'][k] = data['success'][m[0]]

    reasons = [[] for _ in ids]
    for mask, why in ((s['success'] == 0, 'fallido'),
                      (s['final_dist'] > dcfg.goal_tol, 'no_llega'),
                      (s['min_scan'] < dcfg.collision_dist, 'colision'),
                      (s['length'] < dcfg.min_episode_len, 'corto')):
        for k in np.flatnonzero(mask):
            reasons[k].append(why)
    s['reject_reason'] = np.array([','.join(r) for r in reasons])
    s['keep'] = s['reject_reason'] == ''
    return s


def diagnostics(data: Mapping[str, np.ndarray], cfg: ContractConfig) -> dict:
    """Comprobaciones globales que detectan errores de grabación o de convención."""
    scan = sanitize_scan(data['scan'], cfg)
    v, w = data['v'], data['w']
    moving = np.abs(v) > 0.02
    a = data['goal'][moving, 1]
    corr = (float(np.corrcoef(a, w[moving])[0, 1])
            if moving.sum() > 2 and a.std() > 0 and w[moving].std() > 0 else float('nan'))
    ang = scan_angles(cfg.scan_size)
    front = scan[:, np.abs(ang) < math.radians(30)].min(axis=1)
    d = {
        'muestras': int(len(v)),
        'episodios': int(len(np.unique(data['episode_id']))),
        'v_rango': [float(v.min()), float(v.max())],
        'w_rango': [float(w.min()), float(w.max())],
        'v_saturada': float(np.mean(np.abs(v) > cfg.v_max)),
        'w_saturada': float(np.mean(np.abs(w) > cfg.w_max)),
        'marcha_atras': float(np.mean(v < -0.02)),
        'paradas': float(np.mean((np.abs(v) < 0.01) & (np.abs(w) < 0.01))),
        'dist_objetivo_rango': [float(data['goal'][:, 0].min()),
                                float(data['goal'][:, 0].max())],
        'corr_angulo_w': corr,
        'cerca_obstaculo': float(np.mean(front < 0.8)),
        'rayos_tapados': np.flatnonzero(np.median(scan, axis=0) < 0.25).tolist(),
    }
    if 'image' in data:
        img = data['image']
        bright = img.reshape(len(img), -1).mean(axis=1)
        same = np.zeros(len(img), bool)
        cont = data['episode_id'][1:] == data['episode_id'][:-1]
        same[1:] = cont & np.all(img[1:] == img[:-1], axis=(1, 2, 3))
        d['imagen_brillo_medio'] = float(bright.mean())
        d['imagenes_oscuras'] = float(np.mean(bright < 10))
        d['imagenes_repetidas'] = float(same.mean())
    avisos = []
    if d.get('imagenes_oscuras', 0) > 0.05:
        avisos.append('Más del 5% de imágenes casi negras: ¿la cámara publica en Gazebo?')
    if d.get('imagenes_repetidas', 0) > 0.3:
        avisos.append('Más del 30% de imágenes idénticas a la anterior: la cámara va más '
                      'lenta que cmd_vel o se congela (revisa la sincronización de il_data)')
    if corr == corr and corr < 0:
        avisos.append('corr(ángulo objetivo, w) < 0: el signo del ángulo o de w no sigue '
                      'el contrato (positivo = izquierda)')
    if d['v_saturada'] > 0.02 or d['w_saturada'] > 0.02:
        avisos.append('Más del 2% de acciones fuera de v_max/w_max: súbelos en contract '
                      'o la red no podrá imitar esas maniobras')
    if d['rayos_tapados']:
        avisos.append(f'{len(d["rayos_tapados"])} rayos casi siempre < 0.25 m (¿chasis?)')
    if np.mean(data['goal'][:, 0] > cfg.goal_max_dist) > 0.05:
        avisos.append('Más del 5% de muestras con el objetivo más lejos que goal_max_dist')
    if d['paradas'] > 0.10:
        avisos.append('Más del 10% de muestras paradas: deja drop_idle activado')
    if d['marcha_atras'] > 0.05:
        avisos.append('Más del 5% de muestras marcha atrás (¿recuperaciones de Nav2?)')
    d['avisos'] = avisos
    return d


# ------------------------------------------------------- limpieza y aumento
def clean_dataset(data: Mapping[str, np.ndarray], cfg: ContractConfig, dcfg: DataConfig):
    """Devuelve (datos limpios, informe)."""
    summary = episode_summary(data, cfg, dcfg)
    keep = np.ones(len(data['v']), bool)
    if dcfg.filter_failed:
        keep &= ~np.isin(data['episode_id'], summary['episode_id'][~summary['keep']])
    after_eps = int(keep.sum())
    if dcfg.drop_idle:
        keep &= ~((np.abs(data['v']) < dcfg.idle_eps) & (np.abs(data['w']) < dcfg.idle_eps)
                  & (data['goal'][:, 0] > dcfg.goal_tol))
    after_idle = int(keep.sum())
    if dcfg.drop_reverse:
        keep &= ~(data['v'] < -dcfg.reverse_eps)
    if not keep.any():
        raise ValueError('La limpieza elimina todas las muestras: revisa goal_tol / '
                         'collision_dist o usa --no-filter')
    reasons, counts = np.unique(summary['reject_reason'][~summary['keep']],
                                return_counts=True)
    report = {
        'muestras_entrada': int(len(keep)), 'muestras_salida': int(keep.sum()),
        'episodios_entrada': int(len(summary['episode_id'])),
        'episodios_descartados': int((~summary['keep']).sum()) if dcfg.filter_failed else 0,
        'motivos': {str(r): int(c) for r, c in zip(reasons, counts)},
        'paradas_eliminadas': after_eps - after_idle,
        'marcha_atras_eliminadas': after_idle - int(keep.sum()),
    }
    return select(data, keep), report


def mirror_indices(scan_size: int) -> np.ndarray:
    """Rayo reflejado: ángulo i·Δ -> −i·Δ = (−i mod n)·Δ."""
    return (-np.arange(scan_size)) % scan_size


def mirror_samples(data: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Copia reflejada izquierda↔derecha de las muestras (mismos episode_id)."""
    m = dict(data)
    m['scan'] = data['scan'][:, mirror_indices(data['scan'].shape[1])]
    m['goal'] = data['goal'] * np.array([1.0, -1.0], np.float32)
    m['w'] = -data['w']
    if 'image' in data:
        m['image'] = mirror_images(data['image'])
    return m


def augment_with_mirror(data: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Original + copia reflejada izquierda↔derecha (episodios con id nuevo)."""
    m = mirror_samples(data)
    m['episode_id'] = data['episode_id'] + int(data['episode_id'].max()) + 1
    return {k: np.concatenate([data[k], m[k]]) for k in data}


def random_mirror_batch(x: torch.Tensor, image: torch.Tensor, y: torch.Tensor,
                        p: float = 0.5, generator: Optional[torch.Generator] = None,
                        goal_encoding: str = 'angle'):
    """Simetría al vuelo sobre un lote YA normalizado (modelos con cámara).

    Refleja una fracción ``p`` de las muestras: rayos ``i -> -i``, ángulo del
    objetivo y ``w`` cambian de signo e imagen volteada en horizontal. Con
    ``angle`` el ángulo es la última columna de ``x``; con ``sincos`` cambia
    de signo el seno (penúltima) y el coseno se queda igual.
    """
    flip = torch.rand(len(x), generator=generator) < p
    if not flip.any():
        return x, image, y
    n_goal, sin_col = (3, -2) if goal_encoding == 'sincos' else (2, -1)
    n_scan = x.shape[1] - n_goal
    idx = torch.from_numpy(mirror_indices(n_scan))
    x, image, y = x.clone(), image.clone(), y.clone()
    xf = x[flip]
    xf[:, :n_scan] = xf[:, idx]
    xf[:, sin_col] = -xf[:, sin_col]
    x[flip] = xf
    image[flip] = torch.flip(image[flip], dims=[2])   # (B, H, W, 3): eje de columnas
    y[flip, 1] = -y[flip, 1]
    return x, image, y


# --------------------------------------------------------------------- split
def split_by_episode(episode_id: np.ndarray, val_frac: float, test_frac: float,
                     seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Devuelve índices (train, val, test) sin mezclar muestras de un mismo recorrido."""
    episodes = np.unique(episode_id)
    rng = np.random.default_rng(seed)
    rng.shuffle(episodes)
    n = len(episodes)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    if n >= 3:
        n_test = max(n_test, 1) if test_frac > 0 else 0
        n_val = max(n_val, 1) if val_frac > 0 else 0
    if n - n_test - n_val < 1:
        raise ValueError(f'Muy pocos episodios ({n}) para separar train/val/test')
    test_ep = episodes[:n_test]
    val_ep = episodes[n_test:n_test + n_val]
    train_ep = episodes[n_test + n_val:]

    def idx(eps):
        return np.flatnonzero(np.isin(episode_id, eps))
    return idx(train_ep), idx(val_ep), idx(test_ep)


def split_cv_fold(episode_id: np.ndarray, folds: int, fold: int, val_frac: float,
                  seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validación cruzada por episodios (ciclo 4): los episodios, barajados con
    ``seed``, se reparten en ``folds`` grupos; el grupo ``fold`` es el test y, de
    los demás, una fracción ``val_frac`` (al menos 1 episodio) es validación.
    Al recorrer todos los ``fold`` cada episodio se evalúa exactamente una vez."""
    episodes = np.unique(episode_id)
    if not 0 <= fold < folds:
        raise ValueError(f'cv_fold debe estar en [0, {folds})')
    if len(episodes) < folds + 2:
        raise ValueError(f'Muy pocos episodios ({len(episodes)}) para {folds} particiones')
    rng = np.random.default_rng(seed)
    rng.shuffle(episodes)
    groups = np.array_split(episodes, folds)
    test_ep = groups[fold]
    rest = np.concatenate([g for i, g in enumerate(groups) if i != fold])
    n_val = max(1, int(round(len(rest) * val_frac)))
    val_ep, train_ep = rest[:n_val], rest[n_val:]

    def idx(eps):
        return np.flatnonzero(np.isin(episode_id, eps))
    return idx(train_ep), idx(val_ep), idx(test_ep)


def prepare_splits(data: Dict[str, np.ndarray], cfg: ContractConfig, cfg_dict: dict):
    """Split por episodios + limpieza. Igual en ``train``, ``evaluate`` y ``sweep``.

    Devuelve ``(datos_limpios, (train, val, test), informe)``.
    """
    dcfg = DataConfig.from_dict(cfg_dict.get('data'))
    t = cfg_dict['training']
    if int(t.get('cv_folds') or 0) > 1:
        tr, va, te = split_cv_fold(data['episode_id'], int(t['cv_folds']), int(t['cv_fold']),
                                   t['val_frac'], t['seed'])
    else:
        tr, va, te = split_by_episode(data['episode_id'], t['val_frac'], t['test_frac'],
                                      t['seed'])
    part = np.zeros(len(data['v']), np.int8)
    part[va], part[te] = 1, 2
    data = dict(data, _split=part)
    if dcfg.filter_failed or dcfg.drop_idle or dcfg.drop_reverse:
        data, report = clean_dataset(data, cfg, dcfg)
    else:
        report = {'muestras_entrada': int(len(part)), 'muestras_salida': int(len(part))}
    part = data.pop('_split')
    splits = tuple(np.flatnonzero(part == k) for k in range(3))
    if len(splits[0]) == 0 or len(splits[1]) == 0:
        raise ValueError('Tras la limpieza no quedan muestras en train o val')
    return data, splits, report


class ILDataset(Dataset):
    """Dataset de PyTorch con entradas y objetivos ya normalizados.

    Con ``use_image`` devuelve ``(x, imagen uint8 (S, S, 3), y)``; si no, ``(x, y)``.
    """

    def __init__(self, data: Dict[str, np.ndarray], indices: np.ndarray, cfg: ContractConfig,
                 use_image: bool = False):
        x = build_features(data['scan'][indices], data['goal'][indices], cfg)
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(normalize_targets(data['v'][indices], data['w'][indices], cfg))
        self.image = None
        if use_image:
            if 'image' not in data:
                raise KeyError("El modelo usa la cámara y los datos no tienen 'image'")
            self.image = torch.from_numpy(
                np.ascontiguousarray(prepare_images(data['image'][indices], cfg)))

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i):
        if self.image is None:
            return self.x[i], self.y[i]
        return self.x[i], self.image[i], self.y[i]


# ------------------------------------------------------------------- CLI
def main(argv=None):
    from il_policy.train import default_config_path, load_config

    p = argparse.ArgumentParser(description='Control de calidad del dataset de demostraciones')
    p.add_argument('--data', required=True, nargs='+', help='.npz o directorios con .npz')
    p.add_argument('--config', default=None, help='YAML (por defecto config/policy_mlp.yaml)')
    p.add_argument('--report', default=None, help='guardar informe JSON')
    p.add_argument('--episodes-csv', default=None, help='guardar resumen por episodio')
    args = p.parse_args(argv)

    cfg_dict = load_config(args.config or default_config_path())
    cfg = ContractConfig.from_dict(cfg_dict['contract'])
    dcfg = DataConfig.from_dict(cfg_dict['data'])
    data = load_npz(args.data, cfg)
    diag = diagnostics(data, cfg)
    summary = episode_summary(data, cfg, dcfg)
    _, report = clean_dataset(data, cfg, dcfg)

    print(f'== {diag["muestras"]} muestras, {diag["episodios"]} episodios ==')
    for k, v in diag.items():
        if k in ('muestras', 'episodios', 'avisos', 'rayos_tapados'):
            continue
        v = [round(x, 3) for x in v] if isinstance(v, list) else round(v, 3)
        print(f'  {k:20s} {v}')
    n = summary['length']
    print(f'  {"longitud episodios":20s} min {n.min()} / mediana {int(np.median(n))} / '
          f'max {n.max()}')
    print(f'\n== Limpieza (goal_tol={dcfg.goal_tol} m, collision_dist={dcfg.collision_dist} m) ==')
    print(f'  episodios descartados: {report["episodios_descartados"]} {report["motivos"]}')
    print(f'  muestras paradas eliminadas: {report["paradas_eliminadas"]}')
    if report.get('marcha_atras_eliminadas'):
        print(f'  muestras marcha atrás eliminadas: {report["marcha_atras_eliminadas"]}')
    print(f'  muestras: {report["muestras_entrada"]} -> {report["muestras_salida"]}')
    avisos = '\n'.join(f'  ! {a}' for a in diag['avisos'])
    print('\n' + (avisos or 'Sin avisos.'))

    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        with open(args.report, 'w') as f:
            json.dump({'diagnostico': diag, 'limpieza': report}, f, indent=2)
    if args.episodes_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.episodes_csv)), exist_ok=True)
        cols = ['episode_id', 'length', 'start_dist', 'final_dist', 'min_scan', 'idle_frac',
                'mean_v', 'success', 'keep', 'reject_reason']
        with open(args.episodes_csv, 'w', newline='') as f:
            wr = csv.writer(f)
            wr.writerow(cols)
            for row in zip(*(summary[c] for c in cols)):
                wr.writerow([round(float(x), 4) if isinstance(x, np.floating) else
                             (x.item() if hasattr(x, 'item') else x) for x in row])


if __name__ == '__main__':
    main()
