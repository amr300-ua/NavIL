# il_policy — Política de Behavioral Cloning

Entrena una red MLP que imita a Nav2: recibe el LiDAR y el objetivo relativo y predice `(v, w)`. Usa las demostraciones grabadas con `il_data` y ofrece `ILPolicy.predict(observation)`, que es lo que ejecuta `il_control` en el robot.

```
90 LiDAR + [dist, ángulo]  →  Dense 128 → Dense 128 → Dense 64 → tanh  →  (v, w)
```

## Estructura

| Fichero | Contenido |
|---|---|
| `il_policy/contract.py` | Contrato de datos: tamaños, convención de ángulos, normalización y límites. No depende de PyTorch |
| `il_policy/dataset.py` | Lectura de los `.npz` de `il_data` (con `il_data.dataset_io.cargar_npz`) y de su `outcome`, control de calidad, limpieza, simetría y split por episodios. CLI `inspect_dataset` |
| `il_policy/model.py` | `MLPPolicy` (92→128→128→64→2) |
| `il_policy/train.py` | Entrenamiento (AdamW, MSE/Huber, early stopping) y barrido de hiperparámetros (`sweep`) |
| `il_policy/evaluate.py` | Métricas offline (MAE, RMSE, R², baseline, sentido de giro, cerca de obstáculos), latencia y gráficas |
| `il_policy/policy.py` | `ILPolicy.load(...)`, `predict(obs) → (v, w)` y `predict_batch` |
| `il_policy/synthetic.py` | Datos ficticios para probar la tubería sin simulador |
| `config/policy_mlp.yaml` | Límites, preparación de datos (`data:`), red y entrenamiento |
| `config/sweep.yaml` | Rejillas `hiperparametros` y `ablacion` |
| `test/` | 24 tests con pytest |

Scripts en `ros2_ws/scripts/`: `record_demos.sh` (grabar el dataset), `train_policy.sh` (entrenar y evaluar) y `train_policy_dummy.sh` (prueba rápida con datos ficticios).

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

Con Gazebo, localización, Nav2 y RViz en marcha y la pose inicial dada (ver `INSTRUCCIONES_ENTORNO.md`):

```bash
./scripts/record_demos.sh
```

Recorre los objetivos del escenario `demostraciones` de `navil_expert/config/scenarios.yaml`. Cada objetivo es un episodio: `navil-record` graba, `goal_sender` manda el objetivo a Nav2 y `navil-bag-to-dataset` lo convierte en `data/nav2_runs/episodio_XXX.npz` y `episodio_XXX.metadata.json`, este último con `outcome` `success` o `failed`. Si se interrumpe, al relanzarlo continúa donde lo dejó.

Variables: `SCENARIO`, `START_ID`, `GOAL_TIMEOUT` y `CMD_VEL_TYPE`. Esta última vale `twist` si `ros2 topic info /cmd_vel_nav` indica `Twist`.

### 2. Entrenar y evaluar

```bash
./scripts/train_policy.sh                 # QC → train → test + gráficas  (models/mlp/)
SWEEP=1 ABLATION=1 ./scripts/train_policy.sh
```

Paso a paso:

```bash
ros2 run il_policy inspect_dataset --data data/nav2_runs
ros2 run il_policy train    --data data/nav2_runs --out models/mlp
ros2 run il_policy evaluate --model models/mlp/best.pt --data data/nav2_runs --plots models/mlp/plots
ros2 run il_policy sweep    --data data/nav2_runs --out models/sweep --grid hiperparametros
```

### 3. Conducir con la red (bucle cerrado)

```bash
ros2 launch il_control closed_loop.launch.py scenario:=ruta_validada repetitions:=5 \
     policy_type:=il_policy model_path:=$HOME/ros2_ws/models/mlp/best.pt
```

## Preparación de los datos (`data:` en `policy_mlp.yaml`)

| Opción | Qué hace y por qué |
|---|---|
| `filter_failed` | Descarta los recorridos con `outcome` `failed`, `cancelled` o `interrupted`, los que acaban a más de `goal_tol` del objetivo, los que bajan de `collision_dist` en el LiDAR y los de menos de `min_episode_len` muestras. Si se clonan fallos, la red aprende a fallar |
| `drop_idle` | Quita las muestras con `(v, w) ≈ (0, 0)` lejos del objetivo, que es cuando Nav2 está calculando el plan. Si se dejan, la red aprende a quedarse parada |
| `augment_mirror` | Solo en train, refleja izquierda↔derecha (`scan'[i] = scan[-i mod 90]`, ángulo → −ángulo, `w → −w`). Duplica los datos y hace la política simétrica |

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

**Convención del LiDAR:** `scan[i]` es el rayo a `i·4°` en sentido antihorario desde el frente (`scan[0]` delante, `scan[22]` izquierda, `scan[45]` detrás). Un ángulo de objetivo positivo significa que está a la izquierda (REP-103). Las muestras de cada episodio van en orden temporal, a 20 Hz (una por cada `cmd_vel` de Nav2).

## Interfaz de inferencia

```python
from il_policy.policy import ILPolicy

policy = ILPolicy.load('models/mlp/best.pt')   # o ILPolicy.untrained() sin modelo
v, w = policy.predict({'scan': scan_90, 'goal': [dist, ang]})
```

* Acepta listas o arrays de numpy. `inf`/`NaN` en el LiDAR se tratan como "libre".
* La salida va recortada a `v_max = 0.30 m/s` y `w_max = 1.5 rad/s` y nunca es NaN. La seguridad (parada por obstáculo, watchdogs, selector experto/política) está en `il_control`.
* Lanza `ValueError`/`KeyError` si la observación no cumple el contrato.

## Prueba sin simulador

```bash
USE_SOURCE=1 ./scripts/train_policy_dummy.sh
python3 -m pytest src/il_policy/test
```

`data/` y `models/` no se suben a Git.
