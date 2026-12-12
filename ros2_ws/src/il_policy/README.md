# il_policy — Política de Behavioral Cloning

Entrena una red que imita a Nav2 y predice `(v, w)`. Usa las demostraciones grabadas con `il_data` y ofrece `ILPolicy.predict(observation)`, que es lo que ejecuta `il_control` en el robot. Hay dos arquitecturas:

```
mlp (ciclos 1-2):  90 LiDAR + [dist, ángulo]  →  Dense 128 → Dense 128 → Dense 64 → tanh  →  (v, w)

cnn (ciclo 3):     cámara 64×64 → conv 32 → 64 → 96 → 128 (stride 2) → GAP → 128 ─┐
                                                                                  ├→ Dense 128 → Dense 64 → tanh → (v, w)
                   90 LiDAR + [dist, ángulo] → Dense 128 → Dense 64 ──────────────┘
```

## Estructura

| Fichero | Contenido |
|---|---|
| `il_policy/contract.py` | Contrato de datos: tamaños, convención de ángulos, normalización y límites. v1 = LiDAR + objetivo; v2 = además `image` (ciclo 3). No depende de PyTorch |
| `il_policy/dataset.py` | Lectura de los `.npz` de `il_data` (con `il_data.dataset_io.cargar_npz`) y de su `outcome`, control de calidad, limpieza, simetría y split por episodios. CLI `inspect_dataset` |
| `il_policy/model.py` | `MLPPolicy` (92→128→128→64→2) y `MultimodalPolicy` (CNN cámara + MLP LiDAR), registradas en `build_model` |
| `il_policy/train.py` | Entrenamiento (AdamW, MSE/Huber, early stopping) y barrido de hiperparámetros (`sweep`) |
| `il_policy/evaluate.py` | Métricas offline (MAE, RMSE, R², baseline, sentido de giro, cerca de obstáculos), latencia, gráficas y comparación de modelos (`compare`) |
| `il_policy/policy.py` | `ILPolicy.load(...)`, `predict(obs) → (v, w)` y `predict_batch` |
| `il_policy/synthetic.py` | Datos ficticios para probar la tubería sin simulador (con `--camera`, también una cámara ficticia) |
| `config/policy_mlp.yaml` | Límites, preparación de datos (`data:`), red y entrenamiento de la MLP |
| `config/policy_cnn.yaml` | Lo mismo para la CNN con cámara (ciclo 3) |
| `config/sweep.yaml` | Rejillas `hiperparametros`, `ablacion`, `modalidades` y `camara` |
| `il_policy/crossval.py` | Ciclo 4: validación cruzada por episodios de las variantes de `config/experimentos.yaml` (CLI `crossval`) |
| `config/experimentos.yaml` | Variantes de los experimentos finales |
| `test/` | 43 tests con pytest (11 del ciclo 3 en `test_multimodal.py`, 8 del ciclo 4 en `test_cycle4.py`) |

Scripts en `ros2_ws/scripts/`: `01_grabar_demos.sh` (grabar el dataset), `02_entrenar_mlp.sh` (entrenar y evaluar la MLP), `03_comparar_camara.sh` (ciclo 3: MLP frente a CNN con cámara) `04_experimentos_finales.sh` (ciclo 4: validación cruzada objetivo final vs subobjetivo) y `00_prueba_datos_ficticios.sh` (prueba rápida con datos ficticios).

## Instalación (dentro del contenedor)

PyTorch se instala con pip (`docker/Dockerfile`); matplotlib solo hace falta para las gráficas:

```bash
pip3 install --break-system-packages matplotlib
cd ~/ros2_ws
colcon build --symlink-install
source install/setup.bash
```

## Flujo completo

### 1. Grabar demostraciones

Con Gazebo, localización, Nav2 y RViz en marcha y la pose inicial dada (ver `docs/INSTRUCCIONES_ENTORNO.md`):

```bash
./scripts/01_grabar_demos.sh
```

Recorre los objetivos del escenario `demostraciones` de `navil_expert/config/scenarios.yaml`. Cada objetivo es un episodio: `navil-record` graba, `goal_sender` manda el objetivo a Nav2 y `navil-bag-to-dataset` lo convierte en `data/nav2_runs/episodio_XXX.npz` y `episodio_XXX.metadata.json`, este último con `outcome` `success` o `failed`. Si se interrumpe, al relanzarlo continúa donde lo dejó.

Variables: `SCENARIO`, `START_ID`, `GOAL_TIMEOUT` y `CMD_VEL_TYPE`. Esta última vale `twist` si `ros2 topic info /cmd_vel_nav` indica `Twist`.

### 2. Entrenar y evaluar

```bash
./scripts/02_entrenar_mlp.sh                 # QC → train → test + gráficas  (models/ciclo2_mlp/)
SWEEP=1 ABLATION=1 ./scripts/02_entrenar_mlp.sh
```

Paso a paso:

```bash
ros2 run il_policy inspect_dataset --data data/nav2_runs
ros2 run il_policy train    --data data/nav2_runs --out models/ciclo2_mlp
ros2 run il_policy evaluate --model models/ciclo2_mlp/best.pt --data data/nav2_runs --plots models/ciclo2_mlp/plots
ros2 run il_policy sweep    --data data/nav2_runs --out models/sweep --grid hiperparametros
```

### 3. Conducir con la red (bucle cerrado)

```bash
ros2 launch il_control closed_loop.launch.py scenario:=ruta_validada repetitions:=5 \
     policy_type:=il_policy model_path:=$HOME/ros2_ws/models/ciclo2_mlp/best.pt
```

## Ciclo 3: modelo mejorado con cámara

Desde el ciclo 3, `il_data` guarda también la cámara (`/oakd/rgb/preview/image_raw`) en cada muestra: contrato **v2**, clave `image` de forma `(N, 128, 128, 3)` y tipo `uint8` RGB. La MLP de los ciclos 1-2 solo ve el LiDAR (90 distancias en un plano). La cámara aporta lo que el LiDAR no ve: obstáculos más bajos o más altos que el plano del láser, el aspecto del suelo y de los pasillos, y en general el contexto. El modelo `cnn` fusiona las dos fuentes:

* **Rama de imagen:** la imagen se reduce a 64×64 (`contract.image_size`, con media por bloques) y pasa por 4 convoluciones 3×3 con stride 2, BatchNorm y ReLU, y después por un *global average pooling* que da un vector de 128. La normalización `(x/255 − 0.5)/0.5` está dentro de la red, así que es la misma al entrenar y en el robot.
* **Rama LiDAR + objetivo:** las mismas 92 entradas normalizadas que la MLP (Dense 128 → 64).
* **Cabeza:** concatenación → Dense 128 → 64 → `tanh`. La salida tiene la misma escala y los mismos límites que la MLP.
* **Regularización:** `dropout 0.2`, `weight_decay 1e-3` y early stopping. Hay pocos recorridos y la CNN tiene ~250 k parámetros (la MLP, 37 k), así que sobreajusta fácilmente.
* **Simetría:** la imagen se voltea en horizontal junto con el LiDAR, el ángulo del objetivo y `w`. En la CNN se aplica al vuelo a la mitad de cada lote en lugar de duplicar el train, porque las imágenes ocupan mucha memoria (~12 KB por muestra a 64×64).
* **Control de calidad:** `inspect_dataset` informa del brillo medio y avisa si hay imágenes casi negras (la cámara no publica) o si muchas son idénticas a la anterior (la cámara se congela o va más lenta que `cmd_vel`).
* `use_lidar: false` (o `train --no-lidar`) entrena una variante **solo cámara + objetivo**, para medir qué aporta cada sensor.

### Entrenar y comparar

Los `.npz` v2 van en su propia carpeta: no se pueden mezclar con v1 (`load_npz` da error). El script entrena tres modelos sobre los **mismos episodios de test** y los compara:

```bash
DATA=data/nav2_runs_v2 ./scripts/03_comparar_camara.sh      # -> models/ciclo3_camara/{mlp_v2,cnn,cnn_camara,comparativa}
DUMMY=1 USE_SOURCE=1 ./scripts/03_comparar_camara.sh        # prueba sin simulador (cámara ficticia)
```

Paso a paso:

```bash
CFG=install/il_policy/share/il_policy/config
ros2 run il_policy inspect_dataset --data data/nav2_runs_v2 --config $CFG/policy_cnn.yaml
ros2 run il_policy train --data data/nav2_runs_v2 --out models/ciclo3_camara/mlp_v2                       # ignora la imagen
ros2 run il_policy train --data data/nav2_runs_v2 --out models/ciclo3_camara/cnn --config $CFG/policy_cnn.yaml
ros2 run il_policy train --data data/nav2_runs_v2 --out models/ciclo3_camara/cnn_camara --config $CFG/policy_cnn.yaml --no-lidar
ros2 run il_policy compare --models models/ciclo3_camara/*/best.pt --data data/nav2_runs_v2 --out models/ciclo3_camara/comparativa
ros2 run il_policy sweep --data data/nav2_runs_v2 --out models/sweep_cam --config $CFG/policy_cnn.yaml --grid camara
```

`compare` deja `comparativa.json` y `comparativa.csv` con MAE, R², acierto en el sentido de giro, error cerca de obstáculos, latencia y parámetros de cada modelo. Para cada modelo con cámara añade **`mae_w_sin_imagen`**: el error cuando se le cambia la imagen por una gris. Si apenas sube, la red no usa la cámara; si sube mucho, depende de ella. Esto hay que tenerlo en cuenta en Gazebo, porque una cámara que falle o se ilumine distinto afectará al modelo. También avisa si los modelos no se evalúan sobre los mismos episodios.

### Resultado de referencia (datos ficticios con cámara, 80 episodios, CPU, ~6 min el script completo)

| modelo | entradas | MAE v (m/s) | MAE w (rad/s) | R² w | MAE w cerca de obstáculos | MAE w sin imagen | latencia |
|---|---|---|---|---|---|---|---|
| `mlp_v2` | LiDAR + objetivo | 0.020 | **0.079** | **0.75** | 0.209 | – | 0.08 ms |
| `cnn` | cámara + LiDAR + objetivo | **0.019** | 0.089 | 0.67 | **0.193** | 0.322 | 1.2 ms |
| `cnn_camara` | cámara + objetivo | 0.019 | 0.145 | 0.08 | 0.371 | 0.173 | 1.3 ms |

En los datos ficticios la cámara no trae información que no esté ya en el LiDAR (el experto solo mira el LiDAR), así que es de esperar que la CNN no gane a la MLP. Lo que demuestra esta tabla es que la tubería funciona de principio a fin. Aun así ya se ven dos cosas que habrá que comprobar con los datos reales: la CNN mejora un poco cerca de los obstáculos y depende mucho de la imagen (sin ella el error de `w` se multiplica por 3.6). **Hay que repetir la tabla con el dataset v2 real para la memoria**, y el integrante 4 debe validar en Gazebo el modelo elegido en bucle cerrado. La CNN tarda ~1.2 ms por predicción en CPU, de sobra para 20 Hz.

## Ciclo 4: experimentos finales

En el ciclo 3, con 29 demos, ningún modelo aprendía el giro (R² w ≈ 0.04). Hay tres causas, y cada una tiene un experimento:

| Problema | Cambio | Dónde |
|---|---|---|
| Nav2 gira siguiendo su ruta, no hacia el objetivo final (que puede estar a 28 m tras una pared) | **Subobjetivo**: el `goal` es un punto de `/plan` a 1 m por delante del robot | il_data: `01_grabar_demos.sh` con `GOAL_SOURCE=plan`, `navil-bag-to-dataset --goal-source plan --lookahead 1.0` |
| Con el objetivo justo detrás, `ángulo/π` salta de +1 a −1: la red ve dos casos opuestos para la misma situación | **`goal_encoding: sincos`**: entrada `[dist, sin, cos]` (93 valores) | `contract.py` |
| Nav2 arranca a veces marcha atrás (3 % de las muestras), y ahí la relación ángulo → giro se invierte | **`data.drop_reverse: true`** | `dataset.py` |
| Con 4 episodios de test las cifras cambian mucho según cuáles toquen | **Validación cruzada por episodios** (5 particiones: cada episodio se evalúa una vez) | `crossval.py` |

### Ejecutar (no necesita Gazebo; solo los bags grabados con `/plan`)

```bash
# 1. Grabar (en el laboratorio, con Gazebo + Nav2): bags con /plan
GOAL_SOURCE=plan BAGS=data/bags OUT=data/nav2_runs_plan ./scripts/01_grabar_demos.sh

# 2. Experimentos: convierte cada bag con objetivo final y con subobjetivo, y hace la validación cruzada
./scripts/04_experimentos_finales.sh                 # ~1 h en CPU con la CNN
SKIP_CNN=1 ./scripts/04_experimentos_finales.sh      # solo las MLP: unos minutos
```

Resultado en `models/ciclo4_final/`: `crossval_summary.csv` (una fila por dataset × variante), `crossval.png` (gráfica para la memoria) y, en cada subcarpeta, `crossval_folds.csv` con el detalle por partición. Las variantes están en `config/experimentos.yaml`:

| variante | qué cambia |
|---|---|
| `mlp_ciclo3` | referencia: la MLP del ciclo 3 |
| `mlp_sincos` | + ángulo en sin/cos |
| `mlp_sincos_sin_atras` | + sin muestras marcha atrás |
| `cnn_sincos_sin_atras` | la CNN con cámara con las dos mejoras |

Cada variante se ejecuta con el objetivo final y con el subobjetivo, sobre los **mismos episodios**, porque los dos datasets salen de los mismos bags. Con el subobjetivo, la distancia se normaliza con `goal_max_dist = 2.0` (no tiene sentido dividir 1 m entre 20 m).

Para leer la tabla: cada celda es el valor **agrupado** (todas las predicciones de test de las 5 particiones juntas) **± la desviación entre particiones**. `ref. MAE w` es el error de predecir siempre la media: un modelo útil tiene que quedar claramente por debajo. Si la diferencia entre dos variantes es menor que su desviación, no se puede decir que una sea mejor.

### Modelo final para il_control

Elige la mejor variante de la tabla y entrénala una vez con el split normal (o coge el `best.pt` de una partición):

```bash
ros2 run il_policy train --data data/final_plan --out models/ciclo4_final/mejor \
     --goal-encoding sincos --drop-reverse --goal-max-dist 2.0
```

* **`sincos` no cambia nada en il_control**: `ILPolicy.predict` sigue recibiendo `goal = [dist, ángulo]` y hace la conversión por dentro.
* **El subobjetivo sí**: il_control tiene que suscribirse a `/plan` y pasar como `goal` el punto a 1 m (el mismo `lookahead`), con `il_data.dataset_utils.punto_lookahead` y `calcular_objetivo_relativo`. Nav2 sigue planificando y la red sustituye solo al controlador local.

Prueba sin ROS: `DUMMY=1 USE_SOURCE=1 EPOCHS=4 ./scripts/04_experimentos_finales.sh` (unos 3 min).

## Preparación de los datos (`data:` en `policy_mlp.yaml`)

| Opción | Qué hace y por qué |
|---|---|
| `filter_failed` | Descarta los recorridos con `outcome` `failed`, `cancelled` o `interrupted`, los que acaban a más de `goal_tol` del objetivo, los que bajan de `collision_dist` en el LiDAR y los de menos de `min_episode_len` muestras. Si se clonan fallos, la red aprende a fallar |
| `drop_idle` | Quita las muestras con `(v, w) ≈ (0, 0)` lejos del objetivo, que es cuando Nav2 está calculando el plan. Si se dejan, la red aprende a quedarse parada |
| `augment_mirror` | Solo en train, refleja izquierda↔derecha (`scan'[i] = scan[-i mod 90]`, ángulo → −ángulo, `w → −w` y, si hay cámara, la imagen volteada). En la MLP duplica los datos; en la CNN se aplica al vuelo. Hace la política simétrica |

El split train/val/test se hace por episodios **antes** de limpiar. Así las variantes de la ablación se comparan sobre los mismos recorridos de test. `evaluate` reconstruye la limpieza y el split a partir del checkpoint.

`inspect_dataset` avisa de errores de grabación. El más grave es que la correlación entre el ángulo del objetivo y `w` salga negativa: significa que hay un signo al revés respecto al contrato. También avisa de acciones fuera de `v_max`/`w_max`, de rayos tapados por el chasis y de exceso de muestras paradas.

## Formato de los datos

Cada `.npz` de `il_data` trae estas claves:

| clave | forma | tipo |
|---|---|---|
| `scan` | (N, 90) | float32, metros |
| `goal` | (N, 2) | float32, [distancia m, ángulo rad] |
| `v`, `w` | (N,) | float32 |
| `episode_id` | (N,) | int |
| `image` (solo v2) | (N, 128, 128, 3) | uint8, RGB |

**Convención del LiDAR:** `scan[i]` es el rayo a `i·4°` en sentido antihorario desde el frente (`scan[0]` delante, `scan[22]` izquierda, `scan[45]` detrás). Un ángulo de objetivo positivo significa que está a la izquierda (REP-103). Las muestras de cada episodio van en orden temporal, a 20 Hz (una por cada `cmd_vel` de Nav2).

## Interfaz de inferencia

```python
from il_policy.policy import ILPolicy

policy = ILPolicy.load('models/ciclo2_mlp/best.pt')   # o ILPolicy.untrained() sin modelo
v, w = policy.predict({'scan': scan_90, 'goal': [dist, ang]})
```

* Acepta listas o arrays de numpy. `inf`/`NaN` en el LiDAR se tratan como "libre".
* La salida va recortada a `v_max = 0.30 m/s` y `w_max = 1.5 rad/s` y nunca es NaN. La seguridad (parada por obstáculo, watchdogs, selector experto/política) está en `il_control`.
* Lanza `ValueError`/`KeyError` si la observación no cumple el contrato.

**Modelos con cámara (ciclo 3).** Se cargan igual (`ILPolicy.load('models/ciclo3_camara/cnn/best.pt')`) y `policy.uses_image` vale `True`. En ese caso la observación debe llevar además la imagen, con el **mismo preprocesado que il_data**:

```python
from il_policy.policy import image_from_msg      # usa il_data.image_utils.decode_rgb_image

obs = {'scan': scan_90, 'goal': [dist, ang], 'image': image_from_msg(msg_camara)}  # RGB uint8 128×128
v, w = policy.predict(obs)
```

Si falta `'image'`, `predict` lanza `KeyError`: hay que publicar velocidad 0, igual que con un LiDAR caducado, y conviene aplicar a la imagen el mismo *watchdog* de antigüedad (en il_data, 0,15 s). Los checkpoints de la MLP siguen siendo contrato `1.0` y funcionan sin cambios; los de la CNN son `2.0`.

## Prueba sin simulador

```bash
USE_SOURCE=1 ./scripts/00_prueba_datos_ficticios.sh
python3 -m pytest src/il_policy/test
```

`data/` y `models/` no se suben a Git.
