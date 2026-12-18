# NavIL — Navegación de un robot móvil mediante aprendizaje por imitación

![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-22314E?logo=ros)
![Gazebo Harmonic](https://img.shields.io/badge/Gazebo-Harmonic-F58113)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)
![Licencia MIT](https://img.shields.io/badge/licencia-MIT-green)

Práctica II de Robótica Inteligente (Grado en Ingeniería en Inteligencia Artificial, Universidad de Alicante, curso 2026/2027). — **Opción 2: Imitation Learning en control y planificación (robótica móvil)**.

Un TurtleBot 4 simulado en Gazebo aprende a navegar por un almacén imitando a Nav2 (*Behavioral Cloning*): se graban demostraciones del experto, se entrena una red que pasa de LiDAR 2D (+ cámara) y objetivo a comandos `cmd_vel`, y la red conduce el robot en bucle cerrado con una capa de seguridad.

**Contenido:** [Ejecución en un solo comando](#ejecución-en-un-solo-comando) · [Demostración en directo](#demostración-en-directo) · [Arquitectura](#arquitectura) · [Resultados](#resultados) · [Ciclos de desarrollo](#ciclos-de-desarrollo) · [Estructura](#estructura-del-repositorio) · [Instalación](#instalación) · [Pasos individuales](#pasos-individuales) · [Equipo](#equipo)

## Ejecución en un solo comando

Desde el ordenador anfitrión (fuera de Docker), en la raíz del repositorio:

```bash
./docker/lanzar_contenedor.sh ./ejecutar.sh
```

O, si ya se está **dentro del contenedor**:

```bash
cd ~/ros2_ws && ./ejecutar.sh
```

El script compila el workspace, pasa los tests de los cuatro paquetes, ejecuta toda la tubería de aprendizaje y deja las tablas de resultados en `ros2_ws/resultados/<modo>/RESUMEN.md`.

| Modo | Comando | Necesita | Duración | Qué hace |
|---|---|---|---|---|
| `rapido` (por defecto) | `./ejecutar.sh` | Contenedor | ~5-10 min | Compilación + tests + ciclos 1-4 con datos sintéticos + bucle cerrado en el simulador ligero de `il_control` |
| `datos` | `./ejecutar.sh datos` | Carpeta `nav2_runs` en `ros2_ws/data/` (se entrega aparte, ver [Datos](#datos-de-entrenamiento)) | ~15-60 min | Entrena y evalúa (MLP, CNN con cámara, validación cruzada) con demostraciones reales ya grabadas |
| `completo` | `./ejecutar.sh completo` | Contenedor con pantalla (Gazebo) | ~1-2 h | Lanza Gazebo + AMCL + Nav2, graba las demos del experto, entrena y hace que la política conduzca el robot en Gazebo |
| `evaluacion` | `./ejecutar.sh evaluacion` | Contenedor con pantalla (Gazebo) | ~1-2 h | Evaluación comparativa en bucle cerrado: Nav2 vs MLP vs CNN multimodal en `pasillo_giro`, `obstaculos` y `no_visto`, con tabla y gráficas |
| `tests` | `./ejecutar.sh tests` | Contenedor | ~1 min | Solo compilación y tests |

### Datos de entrenamiento

Las demostraciones grabadas (episodios `.npz`) **no se incluyen en el repositorio** por su tamaño: se entregan en una carpeta aparte llamada `nav2_runs`. Solo hacen falta para volver a entrenar; la demo, el modo `evaluacion` y el modo `rapido` funcionan sin ellas, porque los modelos entrenados de cada ciclo ya están en `ros2_ws/models/`.

Para entrenar con los datos reales, crea la carpeta `data` dentro de `ros2_ws/` y copia en ella la carpeta `nav2_runs` completa, de forma que quede así:

```
NavIL/
├── docker/
├── docs/
└── ros2_ws/
    ├── data/
    │   └── nav2_runs/        
    ├── models/
    ├── scripts/
    └── src/
```

Tiene que estar dentro de `ros2_ws/` porque es la carpeta que se monta en el contenedor. Después, dentro del contenedor:

```bash
cd ~/ros2_ws && ./ejecutar.sh datos
```

`ros2_ws/data/` está en `.gitignore`, así que los datos no se suben al repositorio por accidente. Si no se tienen los datos, `./ejecutar.sh completo` los vuelve a grabar con el experto en Gazebo.

Variables útiles: `SCENARIO=demostraciones` (ruta de grabación), `EVAL_SCENARIO=ruta_validada REPS=3` (evaluación en Gazebo), `INITIAL_POSE="0,0,0"`, `SKIP_CNN=1`, `EPOCHS=N`. Ver la cabecera de `ros2_ws/ejecutar.sh`.

## Demostración en directo

No necesita los datos de entrenamiento, pero **sí PyTorch instalado en el contenedor** (ver [Instalar PyTorch](#instalar-pytorch-en-el-contenedor-obligatorio-antes-de-ejecutar)); `demo.sh` no lo instala. Dentro del contenedor, con el modelo final ya entrenado e incluido en el repositorio (por defecto la MLP `models/ciclo4_rectas_giros/mlp/best.pt`):

```bash
cd ~/ros2_ws
./demo.sh             # Gazebo + AMCL + RViz; la red conduce la ruta sin Nav2 y muestra las métricas
./demo.sh experto     # la misma ruta conducida por Nav2 (navil_expert), para comparar
./demo.sh ligero      # plan B sin Gazebo: simulador ligero de il_control
```

Variables: `MODEL=ruta/best.pt` (p. ej. la CNN multimodal `models/ciclo4_rectas_giros/cnn/best.pt`), `SCENARIO=pasillo_giro|no_visto|obstaculos`, `REPS=3`, `RVIZ=0`. `Ctrl+C` cierra todo; los logs y métricas quedan en `ros2_ws/resultados/demo/` (no se versiona).

## Arquitectura

```
                       ┌──────────────────────── Gazebo (TurtleBot 4, almacén) ─────────────────────────┐
                       │   /scan  /oakd/rgb/preview/image_raw  /odom  TF                /cmd_vel ▲       │
                       └──────┬──────────────────────────────────────────────────────────────────┼──────┘
                              │                                                                   │
 navil_expert ──► Nav2 (NavigateToPose) ──► /cmd_vel_nav ─┐                                       │
   goal_sender /              │                           │                                       │
   trajectory_generator ──► /navil/goal_pose, /navil/episode_event                                │
                              │                           ▼                                       │
                       il_data: navil-record (rosbag) ──► navil-bag-to-dataset ──► episodio_XXX.npz
                                                                                      │
                                                     il_policy: train / evaluate / crossval
                                                                                      │  best.pt
                                                                                      ▼
 il_control: episode_runner ──► /navil/goal_pose ──► il_policy_node ──► /cmd_vel_policy ──► cmd_vel_mux (seguridad) ─┘
```

| Paquete | Función | Documentación |
|---|---|---|
| `navil_expert` | Experto: envía objetivos a Nav2 desde escenarios YAML, publica eventos de episodio, tiempos máximos, recuperación ante fallos e informes de calidad | [README](ros2_ws/src/navil_expert/README.md) |
| `il_data` | Grabación de rosbags y conversión a dataset (LiDAR remuestreado, objetivo relativo, imagen, `cmd_vel` del experto) | [README](ros2_ws/src/il_data/README.md) |
| `il_policy` | Política de Behavioral Cloning (MLP y CNN multimodal), entrenamiento, evaluación offline y validación cruzada | [README](ros2_ws/src/il_policy/README.md) |
| `il_control` | Nodo de inferencia a 20 Hz, multiplexor exclusivo experto/política con capa de seguridad y evaluación en bucle cerrado con métricas | [README](ros2_ws/src/il_control/README.md) |

Interfaces entre módulos: `/navil/goal_pose` (`geometry_msgs/PoseStamped`), `/navil/episode_event` (JSON en `std_msgs/String`), `/cmd_vel_policy`, `/cmd_vel_expert` y `/cmd_vel` (único publicador: `cmd_vel_mux`), acción `/navigate_to_pose` de Nav2.

## Resultados

### Evaluación en bucle cerrado en Gazebo (modelos finales)

Nav2 (experto) frente a las dos políticas finales del ciclo 4 —MLP con LiDAR + objetivo y CNN multimodal con LiDAR + cámara + objetivo— en tres escenarios del almacén. Cada escenario es una ruta de dos tramos (A → B y B → C) que se recorre 3 veces, es decir, 6 tramos por controlador y escenario, saliendo siempre del mismo punto (teletransporte). El éxito y el tiempo se calculan por tramo. Datos completos en [`ros2_ws/resultados/evaluacion_final/`](ros2_ws/resultados/evaluacion_final/comparativa_bucle_cerrado.md).

| Escenario | Controlador | Éxito | Colisiones | Paradas de seguridad | Tiempo (s) | Inferencia (ms) |
|---|---|---|---|---|---|---|
| `pasillo_giro` | Nav2 | 100 % | 0 | 0 | 41.9 ± 16.7 | – |
| `pasillo_giro` | MLP LiDAR | 100 % | 0 | 0 | 35.5 ± 16.4 | 1.0 |
| `pasillo_giro` | CNN LiDAR + cámara | 100 % | 0 | 0 | 35.9 ± 16.4 | 11.8 |
| `no_visto` | Nav2 | 100 % | 0 | 0 | 28.5 ± 4.6 | – |
| `no_visto` | MLP LiDAR | 100 % | 0 | 0 | 24.7 ± 5.7 | 1.0 |
| `no_visto` | CNN LiDAR + cámara | 100 % | 0 | 0 | 24.5 ± 5.9 | 12.0 |
| `obstaculos` | Nav2 | 100 % | 0 | 0 | 42.2 ± 16.5 | – |
| `obstaculos` | MLP LiDAR | 50 % ¹ | 0 | 11 | 20.7 ± 0.6 ² | 1.0 |
| `obstaculos` | CNN LiDAR + cámara | 50 % ¹ | 0 | 2 | 20.7 ± 0.3 ² | 11.7 |

¹ El 50 % no significa que las políticas esquiven el obstáculo la mitad de las veces: **con el obstáculo tienen un 0 % de éxito**. En `obstaculos` el objeto está solo en el segundo tramo (B → C). Las dos políticas completan siempre el primer tramo (A → B, 3 de 3), que no tiene obstáculo, y se quedan bloqueadas en el segundo en las 3 repeticiones (3 de 3 fallos, a unos 10 m del objetivo). Como se cuenta por tramo, el resultado es 3 de 6, es decir, 50 %. Nav2 completa los 6 tramos.

² Media solo de los tramos con éxito, que son los A → B sin obstáculo; por eso no es comparable con el tiempo de Nav2, que incluye también los tramos B → C.

<p align="center">
  <img src="ros2_ws/resultados/evaluacion_final/exito.png" width="48%" alt="Tasa de éxito por escenario">
  <img src="ros2_ws/resultados/evaluacion_final/tiempo.png" width="48%" alt="Tiempo por tramo">
</p>

Las políticas aprendidas igualan a Nav2 en `pasillo_giro` y en el recorrido no visto, con tiempos por tramo algo menores. En cambio, **ninguna de las dos sabe rodear un obstáculo que no aparecía en las demostraciones**: se detienen delante de él y no llegan al objetivo. Aun así no hay ninguna colisión, porque la capa de seguridad de `cmd_vel_mux` frena el robot; la CNN multimodal activa esa parada muchas menos veces que la MLP (2 frente a 11).

### Evaluación offline (conjunto de test, ciclo 4)

| Modelo | Parámetros | MAE v (m/s) | MAE w (rad/s) | R² w | Acierto sentido de giro | Latencia CPU (ms) |
|---|---|---|---|---|---|---|
| MLP LiDAR + objetivo | 36 930 | 0.022 | 0.061 | 0.48 | 78 % | 0.3 |
| CNN LiDAR + cámara + objetivo | 255 714 | 0.026 | 0.066 | 0.46 | 77 % | 3.4 |

Sobre 7 121 muestras de test de 116 episodios de demostración ([`models/ciclo4_rectas_giros/comparativa/`](ros2_ws/models/ciclo4_rectas_giros/comparativa/comparativa.csv)).

## Ciclos de desarrollo

| Ciclo | Contenido | Script | Modelos entregados |
|---|---|---|---|
| 1 | MLP con datos sintéticos (tubería de extremo a extremo) | `scripts/00_prueba_datos_ficticios.sh` | `models/ciclo1_mlp_ficticio/` |
| 2 | Demostraciones reales de Nav2 (29 episodios) y MLP LiDAR + objetivo; bucle cerrado con métricas | `scripts/01_grabar_demos.sh`, `scripts/02_entrenar_mlp.sh` | `models/ciclo2_mlp/` |
| 3 | Cámara RGB: MLP vs CNN multimodal vs CNN solo cámara sobre el mismo test; evaluación comparativa en bucle cerrado (Nav2 vs MLP vs multimodal) en 3 escenarios | `scripts/03_comparar_camara.sh`, `scripts/05_evaluacion_bucle_cerrado.sh` | `models/ciclo3_camara/` (+ `resultados/evaluacion/`) |
| 4 | Validación cruzada por episodios (objetivo final vs subobjetivo sobre `/plan`, codificación del ángulo); modelos finales con 116 demostraciones de rectas y giros; evaluación final en Gazebo | `scripts/04_experimentos_finales.sh`, `scripts/05_evaluacion_bucle_cerrado.sh` | `models/ciclo4_rectas_giros/` (+ `resultados/evaluacion_final/`) |

Las evidencias de ejecuciones reales del experto en Gazebo están en `ros2_ws/evidencias/experto/` (`navegacion_nav2/`, `integracion_il_data/` y `validacion_escenarios/`).

## Estructura del repositorio

```
NavIL/
├── README.md                  este documento
├── docker/
│   ├── Dockerfile             ROS 2 Jazzy + Gazebo Harmonic + Nav2 + TurtleBot 4 + PyTorch (CPU)
│   ├── compose.yaml           alternativa con docker compose (Linux/X11); compose.wsl.yaml para WSL2
│   └── lanzar_contenedor.sh   crea/arranca el contenedor y ejecuta un comando dentro
├── docs/
│   └── INSTRUCCIONES_ENTORNO.md   arranque manual paso a paso (Gazebo, AMCL, Nav2, RViz)
├── LICENSE
└── ros2_ws/                   se monta en /home/developer/ros2_ws dentro del contenedor
    ├── ejecutar.sh            COMANDO ÚNICO
    ├── demo.sh                demostración en directo (Gazebo + la red conduciendo)
    ├── config/                parámetros de AMCL (localization_navil.yaml)
    ├── maps/                  mapa del almacén (SLAM)
    ├── models/                modelos entrenados de cada ciclo (best.pt + métricas + gráficas)
    ├── evidencias/experto/    informes JSON de ejecuciones reales del experto
    ├── scripts/               pasos individuales numerados + resumen_resultados.py
    ├── resultados/            salidas de ejecutar.sh; se versionan las de la entrega
    │   ├── evaluacion_final/  comparativa final en Gazebo (tabla, gráficas, logs)
    │   ├── evaluacion/        comparativa del ciclo 3 y tests
    │   └── rapido/            ejecución del modo rápido (tests)
    └── src/                   navil_expert, il_data, il_policy, il_control
```

## Instalación

Requisitos en el anfitrión: Docker (y, opcionalmente, NVIDIA Container Toolkit para la GPU).

```bash
git clone https://github.com/amr300-ua/NavIL.git
cd NavIL
./docker/lanzar_contenedor.sh            # abre una terminal dentro del contenedor
```

`lanzar_contenedor.sh` reutiliza el contenedor `robotica_inteligente_grado` o la imagen de la asignatura si existen; si no, construye `navil-ros2:jazzy` a partir de `docker/Dockerfile`.

### Instalar PyTorch en el contenedor (obligatorio antes de ejecutar)

La imagen de la asignatura **no incluye PyTorch**, y `lanzar_contenedor.sh` no lo instala. Antes de ejecutar cualquier comando del proyecto hay que instalarlo una vez **dentro del contenedor** (necesita conexión a internet, ~200 MB):

```bash
pip3 install --break-system-packages torch --index-url https://download.pytorch.org/whl/cpu
pip3 install --break-system-packages matplotlib pyyaml pytest
python3 -c "import torch; print(torch.__version__)"    # comprobación
```

- `ejecutar.sh` instala lo que falte por sí mismo, pero **`demo.sh`, `scripts/05_evaluacion_bucle_cerrado.sh` y los `ros2 launch` / `ros2 run` manuales no**: sin PyTorch fallan al cargar el modelo.
- La instalación se conserva mientras exista el contenedor. Si se borra (`docker rm`) o se usa otro equipo, hay que repetirla.
- Si el contenedor se creó desde la imagen propia `navil-ros2:jazzy` (`docker/Dockerfile`), PyTorch ya viene instalado y este paso no hace falta.

Para lanzar los componentes a mano (Gazebo, localización, Nav2 y RViz en terminales separadas) ver [docs/INSTRUCCIONES_ENTORNO.md](docs/INSTRUCCIONES_ENTORNO.md).

## Pasos individuales

Todos se ejecutan desde `~/ros2_ws` con PyTorch instalado (ver [Instalar PyTorch](#instalar-pytorch-en-el-contenedor-obligatorio-antes-de-ejecutar)) y el workspace compilado (`colcon build --symlink-install && source install/setup.bash`):

```bash
./scripts/00_prueba_datos_ficticios.sh                  # ciclo 1, sin simulador
SCENARIO=demostraciones ./scripts/01_grabar_demos.sh    # con Gazebo + AMCL + Nav2 en marcha
./scripts/02_entrenar_mlp.sh                            # data/nav2_runs -> models/ciclo2_mlp
./scripts/03_comparar_camara.sh                         # -> models/ciclo3_camara
./scripts/04_experimentos_finales.sh                    # validación cruzada -> models/ciclo4_final

# La política conduce en Gazebo (sin Nav2 lanzado)
ros2 launch il_control closed_loop.launch.py scenario:=pasillo_giro repetitions:=3 \
     policy_type:=il_policy model_path:=$HOME/ros2_ws/models/ciclo4_rectas_giros/mlp/best.pt

# Comparativa en bucle cerrado (lanza Gazebo + AMCL + Nav2 por su cuenta)
REPS=3 OUT=resultados/evaluacion_final ./scripts/05_evaluacion_bucle_cerrado.sh

python3 scripts/resumen_resultados.py resultados/rapido --models models   # tablas en RESUMEN.md
```

## Equipo

| Integrante | Módulo |
|---|---|
| Lucas Beneyto (`lbs62@alu.ua.es`) | `navil_expert` — experto Nav2, escenarios y demostraciones |
| María Mestre (`mms254@alu.ua.es`) | `il_data` — grabación y construcción del dataset |
| Elena Fernández (`efc37@alu.ua.es`) | `il_policy` — modelos, entrenamiento y evaluación offline |
| Alejandro Martínez (`amr300@alu.ua.es`) | `il_control` — inferencia, seguridad y evaluación en bucle cerrado |

Profesorado: M.A. Muñoz-Bañón y O.M. Mozos — Dpto. de Física, Ingeniería de Sistemas y Teoría de la Señal, Universidad de Alicante.

## Licencia

MIT — ver [LICENSE](LICENSE).
