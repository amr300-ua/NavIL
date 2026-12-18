# Arranque manual del entorno

Esta guía explica cómo lanzar a mano, en terminales separadas, la simulación, la localización, Nav2 y RViz. Para reproducir los resultados no hace falta: `ejecutar.sh` y `demo.sh` arrancan todo esto automáticamente (ver el [README](../README.md)). Es útil para depurar o para probar los paquetes por separado.

## 1. Contenedor

Desde el ordenador anfitrión, en la raíz del repositorio:

```bash
./docker/lanzar_contenedor.sh          # crea o reutiliza el contenedor y abre una terminal dentro
```

El script reutiliza el contenedor `robotica_inteligente_grado` o la imagen de la asignatura si existen y, si no, construye `navil-ros2:jazzy` con `docker/Dockerfile`. La carpeta `ros2_ws/` del repositorio se monta en `/home/developer/ros2_ws`.

Para abrir más terminales dentro del mismo contenedor:

```bash
docker exec -it --user developer robotica_inteligente_grado bash
```

<details>
<summary>Crear el contenedor a mano con <code>docker run</code></summary>

```bash
docker run -it \
  --user developer \
  --network host --ipc host --pid host \
  --env DISPLAY="$DISPLAY" \
  --env QT_X11_NO_MITSHM=1 \
  --env NVIDIA_VISIBLE_DEVICES=all \
  --env NVIDIA_DRIVER_CAPABILITIES=all \
  --env ROS_DOMAIN_ID=2 \
  --volume /tmp/.X11-unix:/tmp/.X11-unix:rw \
  --volume "$PWD/ros2_ws:/home/developer/ros2_ws:rw" \
  --device /dev/dri \
  --gpus all \
  --name robotica_inteligente_grado \
  robotica_inteligente_grado:latest
```

Sin GPU NVIDIA, quitar `--gpus all` y las variables `NVIDIA_*`.
</details>

## 2. Compilar el workspace (dentro del contenedor)

```bash
source /opt/ros/jazzy/setup.bash
cd ~/ros2_ws
colcon build --symlink-install
source install/setup.bash
export ROS_DOMAIN_ID=2

ros2 pkg list | grep -E 'navil_expert|il_data|il_policy|il_control'   # comprobación
```

En cada terminal nueva hay que repetir:

```bash
source /opt/ros/jazzy/setup.bash && source ~/ros2_ws/install/setup.bash && export ROS_DOMAIN_ID=2
```

## 3. Simulación y navegación (una terminal por proceso)

**Terminal 1 — Gazebo y TurtleBot 4**

```bash
ros2 launch turtlebot4_gz_bringup turtlebot4_gz.launch.py use_sim_time:=true
```

Comprobación (frecuencias orientativas: `/clock` ≈ 250 Hz, `/odom` y `/scan` ≈ 50 Hz):

```bash
timeout 6 ros2 topic hz /clock
timeout 6 ros2 topic hz /scan
```

**Terminal 2 — Localización (AMCL) sobre el mapa del almacén**

```bash
ros2 launch turtlebot4_navigation localization.launch.py \
  map:=$HOME/ros2_ws/maps/warehouse.yaml \
  params:=$HOME/ros2_ws/config/localization_navil.yaml \
  use_sim_time:=true
```

**Terminal 3 — Nav2** (solo para el experto; la política aprendida conduce sin Nav2)

```bash
ros2 launch turtlebot4_navigation nav2.launch.py use_sim_time:=true
```

**Terminal 4 — RViz**

```bash
ros2 launch turtlebot4_viz view_navigation.launch.py use_sim_time:=true
```

En RViz, fijar la pose inicial con **2D Pose Estimate** y, para probar Nav2, enviar un destino con **Nav2 Goal**.

## 4. Ejecutar los módulos

```bash
# Experto: un objetivo o un escenario completo de config/scenarios.yaml
ros2 run navil_expert goal_sender --x -3.810 --y -0.725 --yaw 0 --ros-args -p use_sim_time:=true
ros2 run navil_expert trajectory_generator --scenario ruta_validada --ros-args -p use_sim_time:=true

# Política aprendida en bucle cerrado (sin Nav2 lanzado)
ros2 launch il_control closed_loop.launch.py scenario:=pasillo_giro repetitions:=1 \
     policy_type:=il_policy model_path:=$HOME/ros2_ws/models/ciclo4_rectas_giros/mlp/best.pt
```

Los parámetros completos de cada paquete están en su README dentro de `ros2_ws/src/`.

## 5. Problemas frecuentes

| Síntoma | Qué comprobar |
|---|---|
| No llegan `/clock`, `/odom` o `/scan` | Que Gazebo sigue abierto. No lanzar un segundo puente de `/clock`. |
| El mapa no aparece en RViz | La ruta a `maps/warehouse.yaml` (con `warehouse.pgm` al lado) y que la localización está activa. |
| Nav2 no acepta objetivos | Que sus nodos han terminado de arrancar, que hay TF `map → odom → base_link` y que se ha fijado la pose inicial. |
| Errores de TF tras reiniciar Gazebo | Cerrar también AMCL y Nav2 antes de volver a lanzar la simulación: no deben mezclarse relojes de dos simulaciones. |
| Gazebo se cierra (*segmentation fault* de OGRE) | Volver a lanzarlo y comprobar reloj, mapa y TF antes de continuar. |
| `ros2 run` no encuentra un ejecutable | Recompilar con `colcon build --symlink-install` y volver a hacer `source install/setup.bash`. |
| `--gpus all` falla | Controladores NVIDIA y NVIDIA Container Toolkit del anfitrión; sin GPU, quitar esa opción. |
