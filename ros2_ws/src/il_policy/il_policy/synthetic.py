"""Generador de datos ficticios para probar la tubería sin simulador."""

import argparse
import math
import os

import numpy as np

from il_policy.contract import ContractConfig, scan_angles, wrap_angle

ROBOT_RADIUS = 0.18  # m (TurtleBot 4 ≈ 0.17 m)


class World:
    """Habitación [-half, half]^2 con obstáculos circulares."""

    def __init__(self, rng: np.random.Generator, half: float = 4.0,
                 n_obstacles=(3, 8)):
        self.half = half
        k = rng.integers(n_obstacles[0], n_obstacles[1] + 1)
        self.centers = rng.uniform(-half + 0.8, half - 0.8, size=(k, 2))
        self.radii = rng.uniform(0.2, 0.5, size=k)

    def clearance(self, p: np.ndarray) -> float:
        """Distancia desde p a la superficie más cercana (paredes u obstáculos)."""
        walls = self.half - np.abs(p)
        d = float(walls.min())
        if len(self.radii):
            d = min(d, (np.linalg.norm(self.centers - p, axis=1) - self.radii).min())
        return float(d)

    def raycast(self, p: np.ndarray, heading: float, angles: np.ndarray,
                max_range: float, return_hit: bool = False):
        """Distancia a lo largo de cada rayo (vectorizado). Con ``return_hit``
        devuelve también qué se ha tocado: -1 pared, k obstáculo k."""
        th = heading + angles
        d = np.stack([np.cos(th), np.sin(th)], axis=1)  # (R, 2)

        # Paredes: x = ±half, y = ±half
        with np.errstate(divide='ignore', invalid='ignore'):
            tx = np.where(d[:, 0] > 0, (self.half - p[0]) / d[:, 0],
                          (-self.half - p[0]) / d[:, 0])
            ty = np.where(d[:, 1] > 0, (self.half - p[1]) / d[:, 1],
                          (-self.half - p[1]) / d[:, 1])
        tx = np.where(np.isfinite(tx) & (tx > 0), tx, np.inf)
        ty = np.where(np.isfinite(ty) & (ty > 0), ty, np.inf)
        t = np.minimum(tx, ty)

        # Círculos: |p + t d - c|^2 = r^2
        if len(self.radii):
            oc = p - self.centers  # (K, 2)
            b = d @ oc.T  # (R, K)
            c = (oc ** 2).sum(1) - self.radii ** 2  # (K,)
            disc = b ** 2 - c
            with np.errstate(invalid='ignore'):
                tc = -b - np.sqrt(disc)
            tc = np.where((disc >= 0) & (tc > 0), tc, np.inf)
            tmin = tc.min(axis=1)
            hit = np.where(tmin < t, tc.argmin(axis=1), -1)
            t = np.minimum(t, tmin)
        else:
            hit = np.full(len(angles), -1)
        if return_hit:
            return np.minimum(t, max_range), hit
        return np.minimum(t, max_range)

    def sample_free(self, rng: np.random.Generator, margin: float = 0.45) -> np.ndarray:
        for _ in range(1000):
            p = rng.uniform(-self.half + margin, self.half - margin, size=2)
            if self.clearance(p) > margin:
                return p
        raise RuntimeError('No se encontró posición libre')


# ------------------------------------------------------------------ cámara
SKY = np.array([185, 205, 228], np.float32)
WALL = np.array([214, 204, 184], np.float32)
GOAL_COLOR = np.array([40, 190, 70], np.float32)
OBSTACLE_COLORS = np.array([[200, 64, 52], [52, 96, 200], [228, 170, 44],
                            [70, 150, 96], [150, 82, 170]], np.float32)


def render_camera(world: World, pos: np.ndarray, heading: float, goal_xy: np.ndarray,
                  size: int = 128, fov: float = math.radians(70)) -> np.ndarray:
    """Cámara frontal ficticia (RGB uint8 size×size) con *raycasting* por columnas:
    paredes beige, obstáculos de colores, suelo gris y el objetivo como un poste
    verde. Basta para probar la tubería multimodal sin Gazebo."""
    cols = np.linspace(fov / 2, -fov / 2, size)        # columna 0 = izquierda
    t, hit = world.raycast(pos, heading, cols, 20.0, return_hit=True)
    t_perp = np.maximum(t * np.cos(cols), 0.05)
    half_h = np.minimum(0.45 * size / t_perp, size)     # media altura en píxeles
    rows = np.arange(size, dtype=np.float32)[:, None] - (size - 1) / 2

    img = np.empty((size, size, 3), np.float32)
    img[:] = SKY
    floor = rows > 0
    shade_floor = 95 + 70 * (rows / (size / 2))
    img[np.broadcast_to(floor, (size, size))] = 0
    img += np.where(floor, shade_floor, 0)[..., None] * np.array([1.0, 1.0, 1.0])
    color = np.where(hit[:, None] >= 0, OBSTACLE_COLORS[np.maximum(hit, 0) % 5], WALL)
    color = color * np.clip(1.15 - t[:, None] / 10.0, 0.35, 1.0)
    wall = np.abs(rows) <= half_h[None, :]
    img = np.where(wall[..., None], color[None, :, :], img)

    delta = goal_xy - pos
    g_dist = float(np.linalg.norm(delta))
    g_ang = float(wrap_angle(math.atan2(delta[1], delta[0]) - heading))
    if abs(g_ang) < fov / 2 and g_dist > 0.1:
        c = int(round((fov / 2 - g_ang) / fov * (size - 1)))
        wpx = max(1, int(round(0.08 * size / g_dist)))
        cs = np.arange(max(0, c - wpx), min(size, c + wpx + 1))
        cs = cs[t[cs] > g_dist]                          # no se ve tras un obstáculo
        hh = min(0.6 * size / g_dist, size)
        pole = (rows <= 0.45 * size / max(g_dist, 0.05)) & (rows >= -hh)
        img[:, cs] = np.where(pole, 1, 0)[:, :1, None] * GOAL_COLOR + \
            np.where(pole, 0, 1)[:, :1, None] * img[:, cs]
    return np.clip(img, 0, 255).astype(np.uint8)


def expert_action(scan: np.ndarray, goal: np.ndarray, angles: np.ndarray,
                  cfg: ContractConfig):
    """Controlador experto reactivo. Solo usa (scan, goal): es imitable."""
    dist, alpha = float(goal[0]), float(goal[1])
    d_safe = 0.8

    front_mask = np.abs(angles) < math.pi / 2
    near = front_mask & (scan < d_safe)
    # Lado del obstáculo: +1 izquierda, -1 derecha. Para los rayos casi
    # frontales se decide según qué lado está más libre (evita titubeos).
    left_free = scan[(angles > 0) & front_mask].mean()
    right_free = scan[(angles < 0) & front_mask].mean()
    blocked_side = 1.0 if left_free < right_free else -1.0
    sgn = np.where(np.abs(angles) < math.radians(15), blocked_side,
                   np.where(angles >= 0, 1.0, -1.0))
    # Obstáculo a la izquierda (ángulo > 0) => girar a la derecha (w < 0)
    rep = np.sum(-sgn[near] * (d_safe - scan[near]) / d_safe * np.cos(angles[near]))

    w = 1.5 * alpha + 1.2 * rep

    front = scan[np.abs(angles) < math.radians(30)].min()
    v = cfg.v_max
    v *= np.clip((front - 0.30) / 0.6, 0.0, 1.0)            # frena ante obstáculos
    v *= np.clip(dist / 0.6, 0.25, 1.0)                     # frena al llegar
    v *= np.clip(1.0 - abs(alpha) / (math.pi / 2), 0.0, 1.0)  # gira antes de avanzar

    return float(np.clip(v, -cfg.v_max, cfg.v_max)), float(np.clip(w, -cfg.w_max, cfg.w_max))


def run_episode(rng, cfg: ContractConfig, angles, dt=0.1, max_steps=600,
                noise_std=0.01, camera: bool = False):
    world = World(rng)
    pos = world.sample_free(rng)
    for _ in range(100):
        goal_xy = world.sample_free(rng)
        if np.linalg.norm(goal_xy - pos) > 1.5:
            break
    heading = rng.uniform(-math.pi, math.pi)

    rows = {'scan': [], 'goal': [], 'v': [], 'w': []}
    if camera:
        rows['image'] = []
    outcome = 'timeout'
    for _ in range(max_steps):
        scan = world.raycast(pos, heading, angles, cfg.scan_max_range)
        scan = np.clip(scan + rng.normal(0, noise_std, scan.shape), 0.0, cfg.scan_max_range)
        delta = goal_xy - pos
        dist = float(np.linalg.norm(delta))
        alpha = float(wrap_angle(math.atan2(delta[1], delta[0]) - heading))
        goal = np.array([dist, alpha], dtype=np.float32)

        if dist < 0.25:
            outcome = 'success'
            break

        v, w = expert_action(scan, goal, angles, cfg)
        rows['scan'].append(scan.astype(np.float32))
        rows['goal'].append(goal)
        rows['v'].append(v)
        rows['w'].append(w)
        if camera:
            rows['image'].append(render_camera(world, pos, heading, goal_xy))

        heading = float(wrap_angle(heading + w * dt))
        pos = pos + v * dt * np.array([math.cos(heading), math.sin(heading)])
        if world.clearance(pos) < ROBOT_RADIUS:
            outcome = 'collision'
            break
    return rows, outcome


def generate_dataset(n_episodes: int = 200, seed: int = 0,
                     cfg: ContractConfig = None, max_steps: int = 600,
                     only_success: bool = True, camera: bool = False) -> dict:
    """Devuelve un dict con las claves del contrato.

    ``episode_outcome`` guarda el resultado de cada episodio intentado.
    Con ``camera`` añade ``image`` (RGB uint8 128×128, contrato v2).
    Con ``only_success`` se descartan las demostraciones fallidas (igual que
    habría que hacer con las rutas de Nav2 que no llegan al objetivo).
    """
    cfg = cfg or ContractConfig()
    rng = np.random.default_rng(seed)
    angles = scan_angles(cfg.scan_size)
    out = {'scan': [], 'goal': [], 'v': [], 'w': [], 'episode_id': []}
    if camera:
        out['image'] = []
    outcomes = []
    for ep in range(n_episodes):
        rows, outcome = run_episode(rng, cfg, angles, max_steps=max_steps, camera=camera)
        outcomes.append(outcome)
        n = len(rows['v'])
        if n == 0 or (only_success and outcome != 'success'):
            continue
        for k in rows:
            out[k].extend(rows[k])
        out['episode_id'].extend([ep] * n)
    data = {
        'scan': np.asarray(out['scan'], dtype=np.float32),
        'goal': np.asarray(out['goal'], dtype=np.float32),
        'v': np.asarray(out['v'], dtype=np.float32),
        'w': np.asarray(out['w'], dtype=np.float32),
        'episode_id': np.asarray(out['episode_id'], dtype=np.int32),
        'episode_outcome': np.asarray(outcomes),
    }
    if camera:
        data['image'] = (np.asarray(out['image'], dtype=np.uint8) if out['image']
                         else np.zeros((0, 128, 128, 3), np.uint8))
    return data


def main(argv=None):
    p = argparse.ArgumentParser(description='Genera un dataset ficticio con el formato del contrato.')
    p.add_argument('--out', default='data/dummy.npz')
    p.add_argument('--episodes', type=int, default=200)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max-steps', type=int, default=600)
    p.add_argument('--keep-failures', action='store_true',
                   help='guardar también episodios con colisión/timeout')
    p.add_argument('--camera', action='store_true',
                   help='añadir cámara ficticia 128x128 (contrato v2); ~50 KB por muestra')
    args = p.parse_args(argv)

    data = generate_dataset(args.episodes, args.seed, max_steps=args.max_steps,
                            only_success=not args.keep_failures, camera=args.camera)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **data)

    oc = data['episode_outcome']
    n_ep = len(np.unique(data['episode_id']))
    print(f'Guardado {args.out}: {len(data["v"])} muestras de {n_ep}/{args.episodes} episodios '
          f'(éxito {np.mean(oc == "success"):.0%}, colisión {np.mean(oc == "collision"):.0%}, '
          f'timeout {np.mean(oc == "timeout"):.0%})')


if __name__ == '__main__':
    main()
