# NavIL — Navegación de un robot móvil mediante aprendizaje por imitación

Práctica II de Robótica Inteligente (Universidad de Alicante, 2026/2027) — **Opción 2: Imitation Learning en control y planificación (robótica móvil)**.

Un TurtleBot 4 simulado en Gazebo aprende a navegar por un almacén imitando a Nav2 (*Behavioral Cloning*): se graban demostraciones del experto, se entrena una red que pasa de LiDAR 2D (+ cámara) y objetivo a comandos `cmd_vel`, y la red conduce el robot en bucle cerrado con una capa de seguridad.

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
| `datos` | `./ejecutar.sh datos` | Demos en `data/nav2_runs` | ~15-60 min | Entrena y evalúa (MLP, CNN con cámara, validación cruzada) con demostraciones reales ya grabadas |
| `completo` | `./ejecutar.sh completo` | Contenedor con pantalla (Gazebo) | ~1-2 h | Lanza Gazebo + AMCL + Nav2, graba las demos del experto, entrena y hace que la política conduzca el robot en Gazebo |
| `evaluacion` | `./ejecutar.sh evaluacion` | Contenedor con pantalla (Gazebo) | ~1-2 h | Evaluación comparativa en bucle cerrado: Nav2 vs MLP vs CNN multimodal en `pasillo_giro`, `obstaculos` y `no_visto`, con tabla y gráficas |
| `tests` | `./ejecutar.sh tests` | Contenedor | ~1 min | Solo compilación y tests |

Variables útiles: `SCENARIO=demostraciones` (ruta de grabación), `EVAL_SCENARIO=ruta_validada REPS=3` (evaluación en Gazebo), `INITIAL_POSE="0,0,0"`, `SKIP_CNN=1`, `EPOCHS=N`. Ver la cabecera de `ros2_ws/ejecutar.sh`.

## Demostración en directo

Dentro del contenedor, con un modelo ya entrenado (por defecto `models/final/best.pt`, o `models/ciclo2_mlp/best.pt` si no existe):

```bash
cd ~/ros2_ws
./demo.sh             # Gazebo + AMCL + RViz; la red conduce la ruta sin Nav2 y muestra las métricas
./demo.sh experto     # la misma ruta conducida por Nav2 (navil_expert), para comparar
./demo.sh ligero      # plan B sin Gazebo: simulador ligero de il_control
```

Variables: `MODEL=ruta/best.pt`, `SCENARIO=ida_vuelta`, `REPS=3`, `INITIAL_POSE="x,y,yaw"`, `RVIZ=0`. `Ctrl+C` cierra todo; logs y métricas en `ros2_ws/resultados/demo/`.

Para entrenar el modelo de la demo una sola vez, antes de la presentación:

```bash
./ejecutar.sh datos          # o ./ejecutar.sh completo si no hay demostraciones grabadas
ros2 run il_policy train --data data/nav2_runs --out models/final --goal-encoding sincos --drop-reverse
git add -f models/final/best.pt models/final/metrics.json   # .pt está en .gitignore
```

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

## Ciclos de desarrollo y resultados

| Ciclo | Contenido | Script | Modelos entregados |
|---|---|---|---|
| 1 | MLP con datos sintéticos (tubería de extremo a extremo) | `scripts/00_prueba_datos_ficticios.sh` | `models/ciclo1_mlp_ficticio/` |
| 2 | Demostraciones reales de Nav2 (29 episodios) y MLP LiDAR + objetivo; bucle cerrado con métricas | `scripts/01_grabar_demos.sh`, `scripts/02_entrenar_mlp.sh` | `models/ciclo2_mlp/` |
| 3 | Cámara RGB: MLP vs CNN multimodal vs CNN solo cámara sobre el mismo test; evaluación comparativa en bucle cerrado (Nav2 vs MLP vs multimodal) en 3 escenarios | `scripts/03_comparar_camara.sh`, `scripts/05_evaluacion_bucle_cerrado.sh` | `models/ciclo3_camara/` (+ `resultados/evaluacion/`) |
| 4 | Validación cruzada por episodios: objetivo final vs subobjetivo sobre `/plan`, codificación del ángulo | `scripts/04_experimentos_finales.sh` | se genera en `resultados/` |

Las evidencias de ejecuciones reales del experto en Gazebo están en `ros2_ws/evidencias/experto/` (`navegacion_nav2/` e `integracion_il_data/`).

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
└── ros2_ws/                   se monta en /home/developer/ros2_ws dentro del contenedor
    ├── ejecutar.sh            COMANDO ÚNICO
    ├── demo.sh                demostración en directo (Gazebo + la red conduciendo)
    ├── maps/                  mapa del almacén (SLAM)
    ├── models/                modelos entrenados de cada ciclo (best.pt + métricas + gráficas)
    ├── evidencias/experto/    informes JSON de ejecuciones reales del experto
    ├── scripts/               pasos individuales numerados + resumen_resultados.py
    ├── resultados/            salida de ejecutar.sh (no se versiona)
    └── src/                   navil_expert, il_data, il_policy, il_control
```

## Instalación

Requisitos en el anfitrión: Docker (y, opcionalmente, NVIDIA Container Toolkit para la GPU).

```bash
git clone https://github.com/amr300-ua/NavIL.git
cd NavIL
./docker/lanzar_contenedor.sh            # abre una terminal dentro del contenedor
```

`lanzar_contenedor.sh` reutiliza el contenedor `robotica_inteligente_grado` o la imagen de la asignatura si existen; si no, construye `navil-ros2:jazzy` a partir de `docker/Dockerfile`. `ejecutar.sh` instala automáticamente PyTorch y matplotlib si faltan en la imagen.

Para lanzar los componentes a mano (Gazebo, localización, Nav2 y RViz en terminales separadas) ver [docs/INSTRUCCIONES_ENTORNO.md](docs/INSTRUCCIONES_ENTORNO.md).

## Pasos individuales

Todos se ejecutan desde `~/ros2_ws` con el workspace compilado (`colcon build --symlink-install && source install/setup.bash`):

```bash
./scripts/00_prueba_datos_ficticios.sh                  # ciclo 1, sin simulador
SCENARIO=demostraciones ./scripts/01_grabar_demos.sh    # con Gazebo + AMCL + Nav2 en marcha
./scripts/02_entrenar_mlp.sh                            # data/nav2_runs -> models/ciclo2_mlp
./scripts/03_comparar_camara.sh                         # -> models/ciclo3_camara
./scripts/04_experimentos_finales.sh                    # data/bags -> models/ciclo4_final

# La política conduce en Gazebo (sin Nav2 lanzado)
ros2 launch il_control closed_loop.launch.py scenario:=ruta_validada repetitions:=3 \
     policy_type:=il_policy model_path:=$HOME/ros2_ws/models/ciclo2_mlp/best.pt initial_pose:="0,0,0"

# Ciclo 3: comparativa en bucle cerrado (lanza Gazebo + AMCL + Nav2 por su cuenta)
REPS=5 ./scripts/05_evaluacion_bucle_cerrado.sh             # -> resultados/evaluacion

python3 scripts/resumen_resultados.py resultados/rapido --models models   # tablas en RESUMEN.md
```

## Licencia

MIT — ver [LICENSE](LICENSE).
