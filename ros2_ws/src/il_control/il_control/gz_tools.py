"""Utilidades de Gazebo Harmonic para la evaluación (ciclo 3).

* ``spawn_obstacles`` / ``remove_obstacles``: añade y quita obstáculos
  estáticos (cilindros o cajas) declarados en un escenario. Nav2 los ve con el
  LiDAR en su costmap local; la política, en su vector de 90 rayos. No están
  en el mapa, así que miden la evasión de obstáculos *no vistos*.
* ``teleport``: coloca el robot en la pose inicial del escenario antes de
  cada repetición, para que todas empiecen en el mismo sitio sin depender de
  que el controlador evaluado llegue hasta allí.

Las coordenadas de los escenarios están en el marco ``map`` (el del mapa de
SLAM). Gazebo usa su marco ``world``; ``map_to_world`` es la transformada
entre ambos (por defecto la identidad, porque el mapa se construyó con el
robot saliendo del origen del mundo). Si no fuera así, se ajusta con el
parámetro ``map_to_world:="dx,dy,dyaw_grados"``.

Se usa la CLI de Gazebo (``gz service``), que viene con Gazebo Harmonic, en
vez de los puentes de ros_gz, para no tener que añadir puentes de servicios.
También se puede usar desde la terminal::

    ros2 run il_control gz_tools spawn --scenario obstaculos
    ros2 run il_control gz_tools remove --scenario obstaculos
    ros2 run il_control gz_tools teleport --pose "-3.9,-0.9,180"
"""

import argparse
import math
import subprocess
from typing import Iterable, List, Sequence, Tuple

from il_control.episodes import Obstacle

Pose2D = Tuple[float, float, float]  # x, y, yaw (grados)


def map_to_world(pose: Pose2D, tf: Pose2D = (0.0, 0.0, 0.0)) -> Pose2D:
    """Pasa (x, y, yaw_deg) del marco map al marco world de Gazebo."""
    dx, dy, dyaw = tf
    c, s = math.cos(math.radians(dyaw)), math.sin(math.radians(dyaw))
    x, y, yaw = pose
    return dx + c * x - s * y, dy + s * x + c * y, yaw + dyaw


def obstacle_sdf(o: Obstacle, name: str) -> str:
    """SDF de un obstáculo estático (sin dinámica: no se mueve si lo tocan)."""
    if o.shape == 'caja':
        side = 2.0 * o.size
        geom = f'<box><size>{side:.3f} {side:.3f} {o.height:.3f}</size></box>'
    else:
        geom = (f'<cylinder><radius>{o.size:.3f}</radius>'
                f'<length>{o.height:.3f}</length></cylinder>')
    return ('<?xml version="1.0"?><sdf version="1.9">'
            f'<model name="{name}"><static>true</static><link name="link">'
            f'<collision name="c"><geometry>{geom}</geometry></collision>'
            f'<visual name="v"><geometry>{geom}</geometry>'
            '<material><ambient>0.9 0.4 0.1 1</ambient><diffuse>0.9 0.4 0.1 1</diffuse>'
            '</material></visual></link></model></sdf>')


def _pose_msg(x: float, y: float, z: float, yaw_deg: float) -> str:
    h = math.radians(yaw_deg) / 2.0
    return (f'position: {{x: {x:.4f}, y: {y:.4f}, z: {z:.4f}}}, '
            f'orientation: {{x: 0, y: 0, z: {math.sin(h):.6f}, w: {math.cos(h):.6f}}}')


def _escape(text: str) -> str:
    return text.replace('\\', '\\\\').replace('"', '\\"')


def create_request(o: Obstacle, name: str, tf: Pose2D = (0.0, 0.0, 0.0)) -> str:
    x, y, _ = map_to_world((o.x, o.y, 0.0), tf)
    return (f'sdf: "{_escape(obstacle_sdf(o, name))}", name: "{name}", '
            f'pose: {{{_pose_msg(x, y, o.height / 2.0, 0.0)}}}')


def remove_request(name: str) -> str:
    return f'name: "{name}", type: MODEL'


def set_pose_request(model: str, pose: Pose2D, tf: Pose2D = (0.0, 0.0, 0.0),
                     z: float = 0.02) -> str:
    x, y, yaw = map_to_world(pose, tf)
    return f'name: "{model}", {_pose_msg(x, y, z, yaw)}'


def obstacle_names(scenario: str, n: int) -> List[str]:
    return [f'navil_{scenario}_obst_{i}' for i in range(1, n + 1)]


def gz_service(world: str, service: str, reqtype: str, req: str,
               reptype: str = 'gz.msgs.Boolean', timeout_ms: int = 3000) -> Tuple[bool, str]:
    """Llama a /world/<world>/<service>. Devuelve (ok, salida)."""
    cmd = ['gz', 'service', '-s', f'/world/{world}/{service}', '--reqtype', reqtype,
           '--reptype', reptype, '--timeout', str(timeout_ms), '--req', req]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_ms / 1000 + 5)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, str(e)
    out = (r.stdout + r.stderr).strip()
    return r.returncode == 0 and 'data: true' in out, out


def spawn_obstacles(world: str, scenario: str, obstacles: Sequence[Obstacle],
                    tf: Pose2D = (0.0, 0.0, 0.0)) -> List[Tuple[str, bool, str]]:
    res = []
    for name, o in zip(obstacle_names(scenario, len(obstacles)), obstacles):
        ok, out = gz_service(world, 'create', 'gz.msgs.EntityFactory',
                             create_request(o, name, tf))
        res.append((name, ok, out))
    return res


def remove_obstacles(world: str, scenario: str, n: int) -> List[Tuple[str, bool, str]]:
    return [(name, *gz_service(world, 'remove', 'gz.msgs.Entity', remove_request(name)))
            for name in obstacle_names(scenario, n)]


def teleport(world: str, model: str, pose: Pose2D,
             tf: Pose2D = (0.0, 0.0, 0.0)) -> Tuple[bool, str]:
    return gz_service(world, 'set_pose', 'gz.msgs.Pose', set_pose_request(model, pose, tf))


def parse_pose(text: str) -> Pose2D:
    vals = [float(v) for v in text.replace(';', ',').split(',') if v.strip()]
    if len(vals) != 3:
        raise ValueError(f'Se esperaba "x,y,yaw_grados", recibido "{text}"')
    return vals[0], vals[1], vals[2]


def main(argv: Iterable[str] = None):
    from il_control.episodes import load_scenario_specs
    ap = argparse.ArgumentParser(description='Obstáculos y teletransporte en Gazebo')
    ap.add_argument('accion', choices=['spawn', 'remove', 'teleport'])
    ap.add_argument('--scenario', default='obstaculos')
    ap.add_argument('--scenarios-file', action='append', default=None,
                    help='Se puede repetir. Por defecto: navil_expert + il_control')
    ap.add_argument('--pose', default=None, help='"x,y,yaw_grados" en map (teleport)')
    ap.add_argument('--world', default='warehouse')
    ap.add_argument('--model', default='turtlebot4')
    ap.add_argument('--map-to-world', default='0,0,0')
    a = ap.parse_args(argv)
    tf = parse_pose(a.map_to_world)
    if a.accion == 'teleport':
        if not a.pose:
            ap.error('teleport necesita --pose')
        ok, out = teleport(a.world, a.model, parse_pose(a.pose), tf)
        print('ok' if ok else f'ERROR: {out}')
        raise SystemExit(0 if ok else 1)
    if a.scenarios_file:
        files = a.scenarios_file
    else:
        from ament_index_python.packages import get_package_share_directory
        files = default_scenario_files(get_package_share_directory)
    sc = load_scenario_specs(files)[a.scenario]
    if not sc.obstacles:
        print(f"El escenario '{a.scenario}' no tiene obstáculos")
        return
    res = (spawn_obstacles(a.world, sc.name, sc.obstacles, tf) if a.accion == 'spawn'
           else remove_obstacles(a.world, sc.name, len(sc.obstacles)))
    for name, ok, out in res:
        print(f"{name}: {'ok' if ok else 'ERROR ' + out}")
    raise SystemExit(0 if all(ok for _, ok, _ in res) else 1)


def default_scenario_files(share_dir) -> List[str]:
    """navil_expert/config/scenarios.yaml (si está instalado) + el de il_control."""
    import os
    files = []
    try:
        files.append(os.path.join(share_dir('navil_expert'), 'config', 'scenarios.yaml'))
    except Exception:  # navil_expert no instalado: solo los de il_control
        pass
    files.append(os.path.join(share_dir('il_control'), 'config', 'scenarios.yaml'))
    return [f for f in files if os.path.exists(f)]


if __name__ == '__main__':
    main()
