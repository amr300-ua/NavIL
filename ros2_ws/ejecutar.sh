#!/usr/bin/env bash
# =============================================================================
#  NavIL — comando único para reproducir los resultados (dentro del contenedor)
# =============================================================================
#
#   cd ~/ros2_ws && ./ejecutar.sh [modo]
#
#   rapido    (por defecto, ~5-10 min, SIN Gazebo)
#             compila, pasa los tests de los 4 paquetes, ejecuta la tubería de
#             aprendizaje completa (ciclos 1-4) con datos sintéticos y evalúa en
#             bucle cerrado sobre el simulador ligero de il_control.
#   datos     (SIN Gazebo) entrena y evalúa con demostraciones reales ya grabadas
#             en data/nav2_runs (y data/bags para los experimentos finales).
#   completo  (CON Gazebo, ~1-2 h) lanza Gazebo + AMCL + Nav2, graba las
#             demostraciones del experto, entrena los modelos y evalúa la
#             política aprendida conduciendo el TurtleBot 4 en Gazebo.
#   evaluacion  (CON Gazebo, ~1-2 h) ciclo 3 de il_control: Nav2 vs MLP vs
#             CNN multimodal en bucle cerrado en pasillo_giro, obstaculos y
#             no_visto, con los modelos ya entrenados de models/. Tabla y
#             gráficas en resultados/evaluacion/ (scripts/05_evaluacion_bucle_cerrado.sh).
#   tests     solo compila y pasa los tests.
#
#   Resultados en resultados/<modo>/ y resumen en resultados/<modo>/RESUMEN.md
#
# Variables opcionales (completo):
#   SCENARIO=demostraciones   escenario de navil_expert para grabar (30 objetivos)
#   EVAL_SCENARIO=ruta_validada  REPS=3   ruta y repeticiones en bucle cerrado
#   INITIAL_POSE="0,0,0"     pose inicial del robot en el mapa (x,y,yaw_grados)
#   SKIP_CNN=1               omite las CNN en los experimentos finales (más rápido)
#   EPOCHS=N                 limita las épocas de entrenamiento
#
# Variables opcionales (evaluacion): REPS=5, ESCENARIOS="pasillo_giro obstaculos
#   no_visto", CONTROLADORES="nav2 mlp multimodal", MODELO_MLP=..., MODELO_MULTIMODAL=...,
#   START_MODE=teleport|goal (ver la cabecera de scripts/05_evaluacion_bucle_cerrado.sh)
# =============================================================================
set -uo pipefail

MODO=${1:-rapido}
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$WS"
RES="$WS/resultados/$MODO"
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-2}
export TURTLEBOT4_MODEL=${TURTLEBOT4_MODEL:-standard}
export GZ_VERSION=${GZ_VERSION:-harmonic}

paso() { printf '\n\033[1;34m==== %s ====\033[0m\n' "$*"; }
aviso() { printf '\033[1;33m[aviso]\033[0m %s\n' "$*"; }
error() { printf '\033[1;31m[error]\033[0m %s\n' "$*"; }
FALLOS=()
ejecutar_paso() {  # ejecutar_paso "nombre" comando... (no aborta si falla)
  local nombre=$1; shift
  if "$@"; then echo "  -> $nombre: OK"; else error "$nombre ha fallado"; FALLOS+=("$nombre"); fi
}

case "$MODO" in
  rapido|datos|completo|evaluacion|tests) ;;
  -h|--help|help) sed -n 2,30p "$0"; exit 0 ;;
  *) error "Modo desconocido: $MODO (rapido | datos | completo | evaluacion | tests)"; exit 2 ;;
esac
mkdir -p "$RES"
exec > >(tee "$RES/ejecucion.log") 2>&1
echo "NavIL — modo $MODO — $(date '+%F %T') — resultados en $RES"

# -----------------------------------------------------------------------------
# 1. Entorno: ROS 2, dependencias Python y compilación
# -----------------------------------------------------------------------------
paso "1. Entorno y compilación"
CON_ROS=0
if [[ -f /opt/ros/jazzy/setup.bash ]]; then
  set +u; source /opt/ros/jazzy/setup.bash; set -u
  CON_ROS=1
else
  [[ "$MODO" == completo || "$MODO" == evaluacion ]] && {
    error "El modo $MODO necesita ROS 2 Jazzy (contenedor)"; exit 1; }
  aviso "ROS 2 no encontrado: se ejecuta desde src/ sin colcon y sin bucle cerrado"
fi

faltan=()
for mod in numpy yaml torch matplotlib pytest; do
  python3 -c "import $mod" 2>/dev/null || faltan+=("$mod")
done
if (( ${#faltan[@]} )); then
  aviso "Instalando dependencias Python que faltan: ${faltan[*]}"
  pips=(); for m in "${faltan[@]}"; do
    case $m in yaml) pips+=(pyyaml);; torch) ;; *) pips+=("$m");; esac; done
  [[ " ${faltan[*]} " == *" torch "* ]] && pip3 install --break-system-packages -q torch \
      --index-url https://download.pytorch.org/whl/cpu
  (( ${#pips[@]} )) && pip3 install --break-system-packages -q "${pips[@]}"
fi

if (( CON_ROS )); then
  colcon build --symlink-install 2>&1 | tail -n 15
  if [[ ! -f install/setup.bash ]]; then error "colcon build ha fallado"; exit 1; fi
  set +u; source install/setup.bash; set -u
  export USE_SOURCE=0
else
  export USE_SOURCE=1
  export PYTHONPATH="$WS/src/il_policy:$WS/src/il_data:$WS/src/il_control:$WS/src/navil_expert:${PYTHONPATH:-}"
fi

# -----------------------------------------------------------------------------
# 2. Tests de los cuatro paquetes
# -----------------------------------------------------------------------------
paso "2. Tests (pytest)"
mkdir -p "$RES/tests"
for pkg in navil_expert il_data il_policy il_control; do
  extra=()
  # Los linters de ament y los tests que importan rclpy solo existen con ROS
  (( CON_ROS )) || [[ $pkg != navil_expert ]] || extra=(
      --ignore=test/test_copyright.py --ignore=test/test_flake8.py
      --ignore=test/test_pep257.py --ignore=test/test_goal_timeout.py
      --ignore=test/test_scenarios.py --ignore=test/test_trajectory_execution.py)
  (cd "src/$pkg" && python3 -m pytest -q -p no:cacheprovider test "${extra[@]}") \
      > "$RES/tests/$pkg.log" 2>&1 \
    && echo "  $pkg: $(tail -n 1 "$RES/tests/$pkg.log")" \
    || { error "$pkg: $(tail -n 1 "$RES/tests/$pkg.log") (ver $RES/tests/$pkg.log)"; FALLOS+=("tests $pkg"); }
done
[[ "$MODO" == tests ]] && { python3 scripts/resumen_resultados.py "$RES" --titulo "NavIL — tests"; exit $(( ${#FALLOS[@]} > 0 )); }

# -----------------------------------------------------------------------------
# Funciones de la simulación (modo completo)
# -----------------------------------------------------------------------------
PIDS=()
lanzar() {  # lanzar nombre comando... -> en segundo plano, con su propio grupo de procesos
  local nombre=$1; shift
  setsid "$@" > "$RES/logs/$nombre.log" 2>&1 &
  PIDS+=("$!"); eval "PID_${nombre}=$!"
  echo "  $nombre lanzado (pid $!, log en resultados/$MODO/logs/$nombre.log)"
}
parar() {  # parar pid
  local pid=$1
  kill -INT -- "-$pid" 2>/dev/null
  for _ in $(seq 1 40); do kill -0 "$pid" 2>/dev/null || return 0; sleep 0.5; done
  kill -TERM -- "-$pid" 2>/dev/null; sleep 2; kill -KILL -- "-$pid" 2>/dev/null
}
parar_todo() { for p in "${PIDS[@]}"; do parar "$p"; done; PIDS=(); }
trap 'echo; aviso "Interrumpido: parando la simulación"; parar_todo; exit 130' INT TERM

esperar() {  # esperar "descripción" segundos comando...
  local desc=$1 t=$2; shift 2
  printf '  esperando %s' "$desc"
  for _ in $(seq 1 "$t"); do
    if "$@" >/dev/null 2>&1; then echo " ok"; return 0; fi
    printf '.'; sleep 1
  done
  echo; error "tiempo agotado esperando $desc"; return 1
}
nav2_activo() { ros2 lifecycle get /bt_navigator 2>/dev/null | grep -q active; }
hay_mapa() { ros2 topic list 2>/dev/null | grep -qx /map && ros2 lifecycle get /amcl 2>/dev/null | grep -q active; }
hay_clock() { timeout 5 ros2 topic echo --once /clock; }

pose_inicial() {
  IFS=, read -r px py pyaw <<< "$INITIAL_POSE"
  local qz qw
  qz=$(python3 -c "import math;print(math.sin(math.radians($pyaw)/2))")
  qw=$(python3 -c "import math;print(math.cos(math.radians($pyaw)/2))")
  ros2 topic pub -t 3 -r 1 /initialpose geometry_msgs/msg/PoseWithCovarianceStamped \
    "{header: {frame_id: map}, pose: {pose: {position: {x: $px, y: $py}, orientation: {z: $qz, w: $qw}}, covariance: [0.25,0,0,0,0,0, 0,0.25,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0.07]}}" \
    >/dev/null
}

# -----------------------------------------------------------------------------
# 3. Modo rápido: toda la tubería con datos sintéticos + simulador ligero
# -----------------------------------------------------------------------------
if [[ "$MODO" == rapido ]]; then
  D="$RES/datos_sinteticos"; mkdir -p "$D"
  paso "3. Ciclo 1 — MLP con datos sintéticos"
  ejecutar_paso "ciclo 1" env DATA="$D/ficticio.npz" OUT="$RES/ciclo1_mlp" EPISODES=200 \
      ./scripts/00_prueba_datos_ficticios.sh

  paso "4. Ciclo 3 — MLP vs CNN con cámara (datos sintéticos con cámara)"
  ejecutar_paso "ciclo 3" env DUMMY=1 DUMMY_DATA="$D/camara" EPISODES=60 EPOCHS="${EPOCHS:-10}" \
      OUT="$RES/ciclo3_camara" ./scripts/03_comparar_camara.sh

  paso "5. Ciclo 4 — validación cruzada (objetivo final vs subobjetivo)"
  ejecutar_paso "ciclo 4" env DUMMY=1 EPISODES=40 FOLDS=3 EPOCHS="${EPOCHS:-10}" SKIP_CNN=1 \
      DATA_GOAL="$D/final_goal" DATA_PLAN="$D/final_plan" OUT="$RES/ciclo4_final" \
      ./scripts/04_experimentos_finales.sh

  if (( CON_ROS )); then
    paso "6. Bucle cerrado en el simulador ligero de il_control (sin Gazebo)"
    for ctl in expert policy; do
      args=(scenario:=mock_circuito repetitions:=2 controller:=$ctl
            output_dir:="$RES/bucle_cerrado" run_tag:="stub_$ctl")
      [[ $ctl == policy ]] && args+=(policy_type:=il_policy model_path:="$RES/ciclo1_mlp/best.pt")
      rm -rf "$RES/bucle_cerrado/stub_$ctl"
      ejecutar_paso "bucle cerrado $ctl" timeout 600 \
          ros2 launch il_control mock_test.launch.py runner:=true "${args[@]}"
    done
  else
    aviso "Sin ROS: se omite el bucle cerrado"
  fi
fi

# -----------------------------------------------------------------------------
# 4. Modo completo: grabar demostraciones del experto con Gazebo + Nav2
# -----------------------------------------------------------------------------
INITIAL_POSE=${INITIAL_POSE:-0,0,0}
if [[ "$MODO" == completo ]]; then
  mkdir -p "$RES/logs"
  paso "3. Simulación: Gazebo + localización (AMCL) + Nav2"
  lanzar gazebo ros2 launch turtlebot4_gz_bringup turtlebot4_gz.launch.py use_sim_time:=true
  esperar "a /clock" 180 hay_clock || { parar_todo; exit 1; }
  sleep 10
  lanzar localizacion ros2 launch turtlebot4_navigation localization.launch.py \
      map:="$WS/maps/warehouse.yaml" use_sim_time:=true
  esperar "al mapa y AMCL" 120 hay_mapa || { parar_todo; exit 1; }
  pose_inicial
  echo "  desacoplando el robot de la base de carga"
  timeout 60 ros2 action send_goal /undock irobot_create_msgs/action/Undock '{}' \
      > "$RES/logs/undock.log" 2>&1 || aviso "undock sin respuesta (puede que ya estuviera fuera)"
  lanzar nav2 ros2 launch turtlebot4_navigation nav2.launch.py use_sim_time:=true
  esperar "a que Nav2 esté activo" 180 nav2_activo || { parar_todo; exit 1; }
  pose_inicial

  paso "4. Grabar demostraciones del experto (escenario ${SCENARIO:-demostraciones})"
  ejecutar_paso "grabación" env SCENARIO="${SCENARIO:-demostraciones}" BAGS=data/bags \
      OUT=data/nav2_runs ./scripts/01_grabar_demos.sh
  mkdir -p "$RES/experto"; cp -r data/bags/logs "$RES/experto/logs_grabacion" 2>/dev/null

  paso "5. Parar Nav2 (la política conducirá sola)"
  parar "$PID_nav2"
fi

# -----------------------------------------------------------------------------
# 5. Modos datos y completo: entrenar con las demostraciones reales
# -----------------------------------------------------------------------------
if [[ "$MODO" == datos || "$MODO" == completo ]]; then
  ls data/nav2_runs/*.npz >/dev/null 2>&1 || {
    error "No hay demostraciones en data/nav2_runs. Usa ./ejecutar.sh completo o copia allí los .npz"
    exit 1; }
  echo "Demostraciones: $(ls data/nav2_runs/*.npz | wc -l) episodios en data/nav2_runs"
  EP=(); [[ -n "${EPOCHS:-}" ]] && EP=(EPOCHS="$EPOCHS")

  paso "Ciclo 2 — MLP con LiDAR + objetivo"
  ejecutar_paso "ciclo 2" env DATA=data/nav2_runs OUT="$RES/ciclo2_mlp" ./scripts/02_entrenar_mlp.sh

  paso "Ciclo 3 — MLP vs CNN con cámara"
  ejecutar_paso "ciclo 3" env DATA=data/nav2_runs OUT="$RES/ciclo3_camara" "${EP[@]}" \
      ./scripts/03_comparar_camara.sh

  paso "Ciclo 4 — experimentos finales (validación cruzada)"
  if ls -d data/bags/episodio_* >/dev/null 2>&1; then
    ejecutar_paso "ciclo 4" env BAGS=data/bags OUT="$RES/ciclo4_final" "${EP[@]}" \
        SKIP_CNN="${SKIP_CNN:-0}" ./scripts/04_experimentos_finales.sh
  else
    aviso "No hay rosbags en data/bags: se omiten los experimentos finales"
  fi
fi

# -----------------------------------------------------------------------------
# 6. Modo completo: la política aprendida conduce el robot en Gazebo
# -----------------------------------------------------------------------------
if [[ "$MODO" == completo ]]; then
  MODELO=${MODEL:-$RES/ciclo2_mlp/best.pt}
  paso "Bucle cerrado en Gazebo con $MODELO (ruta ${EVAL_SCENARIO:-ruta_validada}, ${REPS:-3} repeticiones)"
  if [[ -f "$MODELO" ]]; then
    ejecutar_paso "bucle cerrado gazebo" timeout 3600 ros2 launch il_control closed_loop.launch.py \
        scenario:="${EVAL_SCENARIO:-ruta_validada}" repetitions:="${REPS:-3}" \
        policy_type:=il_policy model_path:="$MODELO" initial_pose:="$INITIAL_POSE" \
        output_dir:="$RES/bucle_cerrado" run_tag:=gazebo_politica
  else
    error "No existe el modelo $MODELO"; FALLOS+=("bucle cerrado gazebo")
  fi
  paso "Parando la simulación"
  parar_todo
fi

# -----------------------------------------------------------------------------
# 6b. Modo evaluacion: comparativa en bucle cerrado en Gazebo (ciclo 3, il_control)
# -----------------------------------------------------------------------------
if [[ "$MODO" == evaluacion ]]; then
  paso "Evaluación comparativa en bucle cerrado: Nav2 vs MLP vs CNN multimodal (Gazebo)"
  ejecutar_paso "evaluación comparativa" env OUT="$RES" INITIAL_POSE="$INITIAL_POSE" \
      ./scripts/05_evaluacion_bucle_cerrado.sh
fi

# -----------------------------------------------------------------------------
# 7. Resumen
# -----------------------------------------------------------------------------
paso "Resumen"
python3 scripts/resumen_resultados.py "$RES" --models models --titulo "NavIL — resultados (modo $MODO)"
[[ -d "$WS/evidencias" ]] && echo "Evidencias del experto (ciclo 4): $WS/evidencias/experto"
if (( ${#FALLOS[@]} )); then
  error "Pasos con fallos: ${FALLOS[*]}"; exit 1
fi
echo "Todo correcto. Abre $RES/RESUMEN.md"
