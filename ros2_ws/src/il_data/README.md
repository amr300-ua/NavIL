# NavIL

Navegación autónoma de robots móviles mediante aprendizaje por imitación en ROS 2.

## Paquete ROS 2 `il_data`

El paquete está en `ros2_ws/src/il_data` y usa `ament_python`. Los NPZ v1 sin
cámara conservan sus cinco claves. Los NPZ v2 añaden la imagen RGB 128×128:

| Clave | Forma | Tipo | Contenido |
|---|---:|---|---|
| `scan` | `(N, 90)` | `float32` | Distancias LiDAR en metros |
| `goal` | `(N, 2)` | `float32` | Distancia en metros y ángulo en radianes |
| `v` | `(N,)` | `float32` | Velocidad lineal experta en m/s |
| `w` | `(N,)` | `float32` | Velocidad angular experta en rad/s |
| `episode_id` | `(N,)` | entero | Identificador numérico del recorrido |
| `image` (v2) | `(N, 128, 128, 3)` | `uint8` | Imagen RGB asociada a la acción |

### Convención LiDAR

Los 90 rayos de `scan` están separados 4 grados y ordenados desde el frente
en sentido antihorario: `scan[0]` apunta delante, `scan[22]` a 88 grados
(izquierda), `scan[45]` detrás y `scan[67]` a 268 grados (derecha). El
conversor utiliza `angle_min` e `angle_increment` del mensaje ROS para
reordenar/interpolar los rayos; no presupone que el primer elemento del mensaje
sea el frontal. Por defecto, el frame de `/scan` debe estar alineado con el
frente del robot; si tiene un giro, indícalo con `--scan-yaw-offset` en
radianes. El resultado se guarda en metros, limitado por defecto a 12 m.
Las lecturas `NaN` o `+inf` se sustituyen por el máximo; `-inf`, por cero.
Los sectores que no cubra un LiDAR de campo de visión parcial también se
rellenan con el máximo.

El objetivo se calcula en el marco del robot y usa ángulo positivo hacia la
izquierda (REP-103). Las velocidades expertas conservan las unidades físicas
del tópico experto seleccionado (`/cmd_vel_expert` o `/cmd_vel_nav`).

## Probar sin ROS 2

Con Python 3.10 o posterior y NumPy, desde la raíz del repositorio:

```powershell
python -m unittest discover -s ros2_ws\src\il_data\test -t ros2_ws\src\il_data -v
$env:PYTHONPATH = "ros2_ws\src\il_data"
python -m il_data.generate_fake_dataset --output dataset_ficticio.npz --samples 100 --seed 42 --episode-id 0
```

El generador es determinista para una misma semilla. Los datos son sintéticos:
sirven para probar el formato, no para entrenar ni evaluar el modelo. El
archivo se puede inspeccionar así:

```powershell
python -c "import numpy as np; d=np.load('dataset_ficticio.npz'); print({k: (d[k].shape, d[k].dtype) for k in d.files})"
```

## Compilar e instalar con ROS 2 Jazzy

Desde la raíz del repositorio:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --packages-select il_data
source install/setup.bash
```

`ros2_ws/src/il_data/package.xml` declara las dependencias ROS, NumPy y
Matplotlib (para la vista previa). `setup.py` registra los comandos
`navil-record`, `navil-bag-to-dataset`, `navil-generate-fake-dataset` y
`navil-build-dataset`.

## Grabar y convertir datos reales

El grabador captura `/scan`, la imagen `/oakd/rgb/preview/image_raw`,
`/navil/episode_event`, `/navil/goal_pose` y `/goal_pose`, los candidatos de
acción experta `/cmd_vel_expert` y `/cmd_vel_nav`, y `/tf` y `/tf_static`.
`/cmd_vel` no se usa como etiqueta porque es la salida del mux. Los nombres se
pueden ajustar con los argumentos del comando; `--no-camera` desactiva la
captura de imagen.

```bash
ros2 run il_data navil-record --output bags/episodio_001
```

Inicia la grabación antes de lanzar la navegación y detenla con Ctrl+C. El
sidecar `.episode.json` conserva los eventos recibidos, los IDs, el escenario
y el resultado. El conversor infiere el ID y el resultado de cada episodio.
Para una trayectoria con eventos, inicia `navil-record` antes de
`trajectory_generator`: así el grabador recibe desde el inicio el ID, escenario
y resultado publicados en `/navil/episode_event`. Si utilizas `goal_sender`,
cuyo flujo puede no publicar eventos, especifica `--episode-id` y `--scenario`
al grabar y confirma el resultado con `--outcome` al convertir. Si no se conoce,
se conserva como `unknown` y el combinador lo excluye del conjunto exitoso por
defecto.

```bash
ros2 run il_data navil-record --output bags/pasillo_001 \
  --episode-id ruta_validada_001 --scenario ruta_validada \
  --cmd-vel-topic /cmd_vel_nav --cmd-vel-type twist-stamped \
  --goal-topic /goal_pose
```

Convierte el bag de un único episodio a NPZ:

```bash
ros2 run il_data navil-bag-to-dataset bags/episodio_001 data/episodio_001.npz
```

Si el bag contiene varios episodios, pasa un directorio de salida: el conversor
crea un NPZ y un informe JSON por cada ID publicado en
`/navil/episode_event`. La acción se asocia a la imagen anterior más reciente,
siempre que no tenga más de 0,15 s; las imágenes se decodifican a RGB y se
redimensionan a 128×128 mediante interpolación bilineal.

```bash
ros2 run il_data navil-bag-to-dataset bags/ejecucion data/ejecucion/
```

### Recogida automatizada de Lucas y comparación v1/v2

El `ros2_ws/scripts/01_grabar_demos.sh` del ZIP de Lucas graba un rosbag por
waypoint usando `goal_sender`; al convertir, el conversor detecta la cámara y
genera v2 por defecto. Ese script pasa un ID y un resultado, pero no pasa el
nombre del escenario al grabador. Para que el informe pueda filtrar escenarios,
añade `--scenario "$SCENARIO"` a la invocación de `navil-record` del script
(junto a `--episode-id "$ep"`). No edites ese script en esta rama; solicita el
cambio a Lucas o aplícalo en tu propia rama de integración.

El grabador se suscribe a `/navil/episode_event` con QoS transient-local. Al
usar un ID explícito, ignora el último evento retenido si pertenece a otro
episodio; esto permite usar `goal_sender` aunque no publique eventos.

Ejecuta el script de Lucas desde un workspace ROS 2 ya compilado, con Gazebo,
AMCL y Nav2 activos:

```bash
cd ~/ros2_ws
./scripts/01_grabar_demos.sh
SCENARIO=ida_vuelta START_ID=100 ./scripts/01_grabar_demos.sh
```

El script de Lucas puede borrar el rosbag previo del mismo ID si no encuentra
un NPZ de salida. Usa directorios `BAGS` y `OUT` nuevos para cada recogida y no
lo ejecutes sobre una carpeta que contenga grabaciones que quieras conservar.

Para generar también el baseline v1 del mismo bag, conviértelo aparte con la
imagen desactivada y guarda el resultado en otro directorio:

```bash
ros2 run il_data navil-bag-to-dataset \
  data/bags/episodio_001 \
  data/ciclo4/v1/episodio_001.npz \
  --image-topic off --outcome success
```

El NPZ que produce el script original es v2; el comando anterior genera v1. No
combines ambos contratos en una misma llamada a `navil-build-dataset`.

Los NPZ con imagen son contrato v2 (RGB 128×128 `uint8`). La copia de
`il_policy`/`il_control` incluida en el ZIP del Ciclo 4 solo usa el contrato v1
sin imagen; mantén v1 y v2 en carpetas distintas y no pases v2 a ese entrenador
esperando que use la cámara. Confirma con los integrantes 3 y 4 la resolución,
la normalización y el soporte multimodal antes de entrenar o ejecutar v2.

LiDAR y pose deben tener como máximo 0,5 s de antigüedad (`--max-age` permite
cambiarlo). El rango para lecturas sin retorno es 12 m por defecto y puede
cambiarse con `--scan-max-range` (en ese caso, configura el mismo
`scan_max_range` en el contrato de entrenamiento). El conversor falla explícitamente si faltan
tópicos, sus tipos son incorrectos, las poses y la meta usan marcos distintos,
o no se puede formar ninguna muestra.

Para comprobar un archivo desde Python, usa
`il_data.dataset_io.cargar_npz(ruta)`: valida las claves, formas y tipos
correspondientes a v1 o v2 y devuelve los arrays.

## Pruebas en ROS 2

```bash
colcon test --packages-select il_data
colcon test-result --verbose
```

## Combinar episodios y reservar escenarios

El conversor genera un NPZ por episodio. Para crear un dataset de entrenamiento
con solo episodios exitosos y excluir, por ejemplo, `no_visto` para reservarlo
para evaluación:

```bash
ros2 run il_data navil-build-dataset data/episodios data/dataset_ciclo3 \
  --exclude-scenario no_visto --preview 8
```

La herramienta escribe `dataset.npz`, `metadata.json` y `estadisticas.json`.
Los episodios fallidos, cancelados o sin resultado conocido se excluyen por
defecto; `--include-failed` los incluye. Se puede repetir
`--exclude-scenario` para reservar más de un escenario. Los IDs del archivo
combinado se reindexan para evitar colisiones y los IDs originales quedan en
`metadata.json`. No se mezclan NPZ v1 y v2. La vista previa requiere
Matplotlib; se puede omitir `--preview` si no se necesita.
