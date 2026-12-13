"""Evaluación en bucle cerrado sobre Gazebo (Gazebo + AMCL ya lanzados).

    # Política (no hace falta Nav2):
    ros2 launch il_control closed_loop.launch.py scenario:=ruta_validada \\
        policy_type:=il_policy model_path:=$HOME/ros2_ws/models/mlp/best.pt repetitions:=5

    # Nav2 por las mismas rutas (Nav2 lanzado). Sin remapeo de Nav2, el mux no
    # se lanza (use_mux:=auto) y la política corre en sombra para medir su MAE:
    ros2 launch il_control closed_loop.launch.py scenario:=ruta_validada controller:=expert

    # Ciclo 3: salida idéntica en cada repetición (teletransporte en Gazebo)
    ros2 launch il_control closed_loop.launch.py scenario:=obstaculos start_mode:=teleport \
        repetitions:=5 policy_type:=il_policy model_path:=... label:=mlp_lidar

Lanza il_policy_node + cmd_vel_mux (arranca en 'stop') + episode_runner. Los
resultados quedan en output_dir/<run_tag>/{episodes.csv, summary.json}.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def _setup(context):
    lc = lambda n: context.launch_configurations[n]  # noqa: E731
    share = get_package_share_directory('il_control')
    sim_time = lc('use_sim_time').lower() == 'true'
    policy_label = lc('policy_type') + (
        f":{os.path.basename(os.path.dirname(lc('model_path')))}/"
        f"{os.path.basename(lc('model_path'))}" if lc('model_path') else '')
    expert = lc('controller') == 'expert'
    nav2 = lc('expert_uses_nav2').lower() == 'true'
    use_mux = lc('use_mux').lower()
    use_mux = (not (expert and nav2)) if use_mux == 'auto' else use_mux == 'true'
    runner_params = {
        'use_sim_time': sim_time,
        'scenario': lc('scenario'),
        'controller': lc('controller'),
        'repetitions': int(lc('repetitions')),
        'output_dir': lc('output_dir'),
        'policy_label': lc('label') or ('nav2' if expert and nav2 else
                                        'experto' if expert else policy_label),
        'expert_uses_nav2': nav2,
        'set_mux_mode': use_mux,
        'start_mode': lc('start_mode'),
        'warmup_legs': int(lc('warmup_legs')),
        'map_to_world': lc('map_to_world'),
        'gz_world': lc('gz_world'),
        'robot_model': lc('robot_model'),
        'expert_cmd_topic': lc('expert_cmd_topic'),
    }
    if lc('scenarios_file'):
        runner_params['scenarios_file'] = lc('scenarios_file')
    if lc('run_tag'):
        runner_params['run_tag'] = lc('run_tag')
    if lc('initial_pose'):
        runner_params['initial_pose'] = lc('initial_pose')
    runner = Node(package='il_control', executable='episode_runner', name='episode_runner',
                  output='screen', emulate_tty=True, parameters=[runner_params])
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, 'launch',
                                                       'il_control.launch.py')),
            launch_arguments={'use_sim_time': lc('use_sim_time'), 'mode': 'stop',
                              'with_mux': str(use_mux).lower(),
                              'policy_type': lc('policy_type'),
                              'model_path': lc('model_path'),
                              'use_stamped': lc('use_stamped')}.items()),
        runner,
        # Al terminar el runner se cierra todo (útil para baterías automáticas)
        RegisterEventHandler(OnProcessExit(target_action=runner,
                                           on_exit=[EmitEvent(event=Shutdown(
                                               reason='episode_runner terminado'))])),
    ]


def generate_launch_description():
    args = [
        ('scenario', 'ruta_validada', 'Nombre en scenarios.yaml'),
        ('scenarios_file', '', 'Vacío = navil_expert + il_control (separar con comas)'),
        ('controller', 'policy', 'policy | expert'),
        ('repetitions', '1', 'Repeticiones de la ruta completa'),
        ('policy_type', 'il_policy', 'il_policy | mock_reactive | mock_goal | zero'),
        ('model_path', '', 'Checkpoint .pt de il_policy'),
        ('output_dir', '~/navil_results', ''),
        ('run_tag', '', 'Subcarpeta de resultados (vacío = automático)'),
        ('initial_pose', '', '"x,y,yaw_deg" en map para AMCL; vacío = no se publica'),
        ('use_sim_time', 'true', ''),
        ('use_stamped', '', 'true=TwistStamped, false=Twist; vacío = YAML'),
        ('expert_uses_nav2', 'true', 'false = experto mock sin acción NavigateToPose'),
        ('use_mux', 'auto', 'auto = sin mux al evaluar Nav2 (publica él en /cmd_vel)'),
        ('label', '', 'Nombre del controlador en las tablas (p. ej. mlp_lidar)'),
        ('start_mode', 'goal', 'goal | teleport (1er waypoint = salida, en Gazebo)'),
        ('warmup_legs', '0', 'Tramos iniciales de cada repetición sin evaluar'),
        ('map_to_world', '0,0,0', '"dx,dy,dyaw" de map a world (teletransporte/obstáculos)'),
        ('gz_world', 'warehouse', 'Nombre del mundo de Gazebo'),
        ('robot_model', 'turtlebot4', 'Nombre del modelo del robot en Gazebo'),
        ('expert_cmd_topic', '/cmd_vel_nav', 'Salida del experto para el MAE en sombra'),
    ]
    return LaunchDescription([DeclareLaunchArgument(n, default_value=d, description=h)
                              for n, d, h in args] + [OpaqueFunction(function=_setup)])
