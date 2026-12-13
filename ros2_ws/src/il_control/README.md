# il_control: integración ROS 2 y evaluación (Integrante 4)

Este paquete ejecuta la política aprendida en el robot y decide si al robot le llega Nav2 (experto) o la red (política), **nunca las dos a la vez**. Aplica además una capa de seguridad antes de `/cmd_vel` y **evalúa en bucle cerrado** a Nav2 frente a los modelos aprendidos.

```
 episode_runner ──► /navil/goal_pose ──┐                 /scan  /oakd/rgb/preview/image_raw
   │  (o navil_expert)                 ▼                   │              │
   │                          il_policy_node ◄─────────────┴──────────────┘
   │                       (20 Hz, TF, LiDAR [+ cámara])
   │                                   │ /cmd_vel_policy
   │  Nav2 (remap) ─► /cmd_vel_expert ─┤
   │                                   ▼
   │                         cmd_vel_mux + seguridad ──► /cmd_vel ──► TurtleBot 4
   │                         mode: expert | policy | stop
   ├─► mode (servicio de parámetros del mux)
   ├─► Gazebo: teletransporte y obstáculos (gz_tools)
   └─► /navil/episode_event + episodes.csv + summary.json ──► evaluation_report (tablas y gráficas)
```

## Qué se hizo en cada ciclo

| Ciclo | Contenido |
|---|---|
| 1 | Nodo de inferencia con modelo *mock*, selector exclusivo experto/política, capa de seguridad (límites, *watchdogs*, parada por obstáculo) y simulador ligero para probar sin Gazebo |
| 2 | Inferencia con `ILPolicy` de `il_policy` usando el **mismo preprocesado que el dataset**, objetivo en `/navil/goal_pose` y `episode_runner`: episodios en bucle cerrado con métricas |
| 3 | **Modelo multimodal** (cámara), escenarios de evaluación con **obstáculos** y **recorrido no visto**, salidas idénticas por **teletransporte** en Gazebo, **MAE de la red frente a Nav2 en sombra** y **tabla y gráficas comparativas** |
| 4 | Batería completa con un solo comando (`scripts/05_evaluacion_bucle_cerrado.sh`, `./ejecutar.sh evaluacion`), integración en `RESUMEN.md` y documentación |

## Estructura

| Fichero | Contenido |
|---|---|
| `il_control/observation.py` | **Preprocesado** del LiDAR a 90 valores y del objetivo a `[dist, ángulo]`. Modo `interp` (réplica exacta de `il_data`) y modo `min` |
| `il_control/safety.py` | `SafetyFilter`: límites, *watchdogs* de LiDAR y de comando, frenado y parada por proximidad, rampa |
| `il_control/policies.py` | Modelos detrás de `predict(obs) → (v, w)`: `il_policy` (LiDAR o LiDAR + cámara), `mock_reactive`, `mock_goal` y `zero` |
| `il_control/episodes.py` | Escenarios (formato de `navil_expert`, con obstáculos), decisión de fin de episodio, métricas y MAE en sombra. Sin ROS |
| `il_control/report.py` | `evaluation_report`: tabla comparativa (CSV/JSON/Markdown) y gráficas |
| `il_control/gz_tools.py` | `gz_tools`: añade y quita obstáculos en Gazebo y teletransporta el robot |
| `il_control/policy_node.py` | Nodo de inferencia → `/cmd_vel_policy` |
| `il_control/cmd_vel_mux.py` | Selector exclusivo + seguridad. **Único publicador de `/cmd_vel`** |
| `il_control/episode_runner.py` | Recorre rutas con la política o con Nav2 y mide cada tramo |
| `il_control/fake_sim.py`, `sim_world.py` | Simulador cinemático ligero (sin Gazebo) |
| `config/il_control.yaml` | Parámetros de `il_policy_node` y `cmd_vel_mux` |
| `config/scenarios.yaml` | Escenarios propios: `obstaculos`, `no_visto` y los del simulador ligero. Se combinan con los de `navil_expert` |
| `launch/il_control.launch.py` | Nodo de inferencia + mux (`with_mux:=false` deja solo la política) |
| `launch/closed_loop.launch.py` | Inferencia + mux + runner. Se cierra solo al terminar |
| `launch/mock_test.launch.py` | Lo mismo sobre el simulador ligero |
| `../../scripts/05_evaluacion_bucle_cerrado.sh` | Batería comparativa completa en Gazebo |
| `test/` | 67 tests con pytest |

## Uso

Todo se ejecuta dentro del contenedor, desde `~/ros2_ws` con el workspace compilado (`colcon build --symlink-install && source install/setup.bash`).

### Evaluación comparativa completa (ciclo 3)

```bash
./ejecutar.sh evaluacion                         # compila, pasa los tests y lanza la batería
# o directamente:
REPS=5 ./scripts/05_evaluacion_bucle_cerrado.sh  # lanza Gazebo + AMCL (+ Nav2) por su cuenta
```

Para cada escenario (`pasillo_giro`, `obstaculos`, `no_visto`) evalúa tres controladores:

1. **Nav2**: con la MLP en sombra para medir su error.
2. **MLP solo LiDAR**: `models/ciclo2_mlp/best.pt`.
3. **CNN LiDAR + cámara**: `models/ciclo3_camara/cnn/best.pt`.

Cada repetición empieza en la misma pose (teletransporte). Los resultados quedan en `resultados/evaluacion/`:
- `comparativa_bucle_cerrado.md`, `.csv` y `.json`
- `exito.png`, `tiempo.png` y `seguridad.png`
- `runs/<controlador>_<escenario>/`: `episodes.csv` con cada tramo y `summary.json`
- `logs/`

Variables útiles: `REPS`, `ESCENARIOS`, `CONTROLADORES` (`nav2 mlp multimodal`), `MODELO_MLP`, `MODELO_MULTIMODAL`, `START_MODE=goal` (sin teletransporte), `SIM=0` (si Gazebo y AMCL ya están en marcha). Están documentadas en la cabecera del script.

### Una sola ejecución

```bash
# La red conduce (no hace falta Nav2)
ros2 launch il_control closed_loop.launch.py scenario:=obstaculos repetitions:=5 start_mode:=teleport \
     policy_type:=il_policy model_path:=$HOME/ros2_ws/models/ciclo3_camara/cnn/best.pt label:=cnn

# Nav2 conduce, con la red en sombra (sin mux: Nav2 publica directamente en /cmd_vel)
ros2 launch il_control closed_loop.launch.py scenario:=obstaculos controller:=expert start_mode:=teleport \
     policy_type:=il_policy model_path:=$HOME/ros2_ws/models/ciclo2_mlp/best.pt

ros2 run il_control evaluation_report ~/navil_results --out ~/navil_results   # tabla + gráficas
```

### Sin Gazebo (simulador ligero)

```bash
ros2 launch il_control mock_test.launch.py                       # conduce el "experto" mock
ros2 param set /cmd_vel_mux mode policy                          # conmuta en caliente
ros2 launch il_control mock_test.launch.py runner:=true scenario:=mock_circuito
ros2 launch il_control mock_test.launch.py runner:=true controller:=expert policy_type:=mock_goal
```

### Herramientas de Gazebo

```bash
ros2 run il_control gz_tools spawn --scenario obstaculos         # añade los obstáculos
ros2 run il_control gz_tools remove --scenario obstaculos
ros2 run il_control gz_tools teleport --pose "-3.927,-0.879,180"
```

## Escenarios de evaluación

| Escenario | Origen | Qué mide |
|---|---|---|
| `pasillo_giro` | `navil_expert` (Lucas) | Seguimiento de ruta simple con un cambio de dirección |
| `obstaculos` | `il_control` | La **misma ruta** con un cilindro sobre la línea recta del pasillo largo y una caja 0.4 m a un lado. No están en el mapa ni en las demostraciones: miden la **evasión de obstáculos no vistos** |
| `no_visto` | `il_control` | Trayectos origen-destino que **no aparecen** en el escenario `demostraciones` con el que se grabó el dataset: miden la **generalización** |

Los obstáculos y la ruta `no_visto` se eligieron sobre `maps/warehouse.pgm` con la transformada de distancia del mapa. Todos los tramos tienen visión directa (holgura ≥ 0.45 m respecto a la línea recta) y los obstáculos dejan ≥ 1.9 m libres a cada lado. Así, un fallo de la red se debe al controlador y no a una ruta imposible para un controlador reactivo.

El primer waypoint de cada escenario es la pose de salida:
- Con `start_mode:=teleport`, el robot se coloca ahí antes de cada repetición (`gz service .../set_pose` y `/initialpose` para AMCL).
- Con `start_mode:=goal`, el robot llega conduciendo y ese tramo no se evalúa (`warmup_legs:=1`).

## Métricas de cada tramo (`episodes.csv`)

| Columna | Definición |
|---|---|
| `outcome` | `success` (distancia < `goal_tolerance`, o éxito de Nav2 en modo experto), `timeout`, `stuck`, `collision` o `aborted` (Nav2) |
| `evaluated` | `False` en los tramos de aproximación, que no entran en las tablas |
| `time_s` | Tiempo simulado desde que se publica el objetivo |
| `path_length_m`, `path_efficiency` | Longitud recorrida (odometría) y avance neto hacia el objetivo / longitud (1 = recto) |
| `collisions` | Contactos del bumper (`/hazard_detection`, tipo BUMP) o `/il_control/sim_collision` en el simulador ligero |
| `estop_events` | Veces que la capa de seguridad detuvo el avance por un obstáculo (casi colisiones) |
| `min_obstacle_dist_m` | Distancia mínima del LiDAR a un obstáculo |
| `inference_ms_mean`, `_p95`, `inference_hz` | Tiempo por ciclo de `predict()` en `il_policy_node`. Con cámara incluye la decodificación de la imagen |
| `shadow_mae_v/w`, `shadow_rmse_v/w`, `shadow_samples` | Solo con `controller:=expert`: error de la red frente a `/cmd_vel_nav` (la salida del controlador de Nav2, la misma etiqueta del dataset), emparejando comandos separados como mucho 0.15 s |

En la tabla comparativa:
- La tasa de éxito va con su **intervalo de Wilson al 95 %**. Con 5 repeticiones es ancho, y así no se sobreinterpretan diferencias pequeñas.
- Tiempo, longitud y eficiencia se promedian solo sobre los tramos con éxito.

## Decisiones de diseño (para la memoria y la defensa)

* **Nodo selector propio en vez de `twist_mux`.** `twist_mux` elige por prioridad y por quién publicó último. Aquí hace falta exclusión explícita fijada por el experimento, y que la fuente inactiva se ignore aunque siga publicando.
* **La política corre siempre; el mux elige.** Así la red puede ejecutarse en *modo sombra* mientras conduce Nav2. Comparar en el mismo instante lo que haría la red con lo que hace Nav2 da el **MAE en bucle cerrado sobre los estados del experto**. Si ese MAE es bajo pero la red falla al conducir sola, la causa es el ***covariate shift***: al conducir, los pequeños errores llevan a estados que no están en las demostraciones y se acumulan (*compounding errors*). Es la limitación clásica del *Behavioral Cloning* (la que corrige DAgger).
* **Control a 20 Hz con timer fijo.** Es la frecuencia del `controller_server` de Nav2, la misma con la que se generó el dataset (una muestra por `cmd_vel`). El periodo no depende del LiDAR ni de la cámara. El mux publica también a frecuencia fija, para que el *watchdog* mande ceros aunque se corten las entradas.
* **Preprocesado de inferencia idéntico al del dataset.**
  * LiDAR: `remuestrear_lidar` de `il_data` portado, con un test que comprueba que da exactamente el mismo resultado.
  * Imagen: la misma función `il_data.image_utils.decode_rgb_image`, que deja RGB 128×128 bilineal.
  * Si entrenamiento e inferencia preprocesan distinto (*train/serve skew*), el modelo recibe entradas que nunca vio.
  * La imagen se guarda en el *callback* y solo se decodifica a la frecuencia de control, así no se gasta CPU a la frecuencia de la cámara.
* **Watchdogs.**
  * Sin LiDAR reciente (0.5 s) no se puede garantizar la parada, así que el robot se para.
  * Con un modelo de cámara, tampoco se conduce sin imagen reciente: no hay comando nuevo y el mux para por `cmd_timeout`.
  * Si la fuente activa deja de publicar, el robot se para y no mantiene el último comando.
* **Proximidad por pasillo**, un rectángulo del ancho del robot en la dirección de avance. Solo anula la componente lineal y deja girar, con frenado progresivo. El límite de velocidad es 0.45 m/s, el `v_max` de los modelos entrenados con Nav2.
* **Evaluación de Nav2 sin mux.** Nav2 publica directamente en `/cmd_vel` (no se ha remapeado su salida), así que en las ejecuciones del experto no se lanza el mux (`use_mux:=auto`). Nav2 aplica su propio `collision_monitor`. Las paradas de seguridad solo se cuentan para las políticas aprendidas.
* **Mismas rutas, límites y métricas para todos.** El runner usa los escenarios de `navil_expert`. Con Nav2 manda el objetivo por la acción `NavigateToPose` y con la red lo publica en `/navil/goal_pose`; los eventos siguen el mismo formato JSON.
* **Salidas idénticas por teletransporte.** Si cada repetición empezara donde acabó la anterior, un fallo de la red contaminaría las siguientes. El teletransporte hace las repeticiones independientes. AMCL se reinicia con `/initialpose` y se esperan 4 s a que converja.
* **Longitud con odometría y objetivo en `map`.** Las correcciones de AMCL producen saltos en `map` que inflarían la longitud recorrida.
* **QoS:** `SensorDataQoS` para LiDAR y cámara (un mensaje perdido se sustituye por el siguiente). Fiable con profundidad 10 para los comandos. *Transient local* para `/il_control/mode`.

## Limitaciones conocidas

* **Marco `map` frente a `world`.** El teletransporte y los obstáculos suponen que el marco `map` coincide con el `world` de Gazebo, como pasa cuando el mapa se construyó saliendo del origen. Si no, se ajusta con `MAP_TO_WORLD="dx,dy,dyaw"`. Se comprueba fácilmente: tras teletransportar, la pose de AMCL en RViz debe coincidir con la de Gazebo.
* **La red no puede planificar.** Solo ve el LiDAR y la dirección en línea recta al objetivo. Si el objetivo está detrás de una estantería, Nav2 la rodea con el mapa y la red no sabe por qué lado ir. Por eso los tramos de evaluación tienen visión directa. El subobjetivo sobre `/plan` (ciclo 4 de `il_policy`) es la mejora natural.
* **Bumper.** Si `/hazard_detection` no existe en la simulación, los choques solo se ven como atascos (`stuck`) y paradas de seguridad.

## Contrato con los otros módulos

| Con | Qué | Estado |
|---|---|---|
| `il_policy` (Elena) | `ILPolicy.load(path).predict({'scan', 'goal'[, 'image']}) → (v, w)`. El tamaño del LiDAR, el rango, `v_max`, la codificación del objetivo y si usa cámara se leen del checkpoint | ✅ |
| `il_data` (María) | Mismo preprocesado de LiDAR, objetivo e imagen al grabar y al inferir | ✅ (tests de equivalencia) |
| `navil_expert` (Lucas) | Objetivo en `/navil/goal_pose`, eventos en `/navil/episode_event`, escenarios en el mismo YAML (se leen directamente del suyo) | ✅ |
| Nav2 | Salida del controlador en `/cmd_vel_nav` (MAE en sombra). El remapeo a `/cmd_vel_expert` ya no es necesario | ✅ |
