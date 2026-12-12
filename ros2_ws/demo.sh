#!/usr/bin/env bash
# =============================================================================
#  NavIL — demostración en directo con un solo comando (dentro del contenedor)
# =============================================================================
#
#   cd ~/ros2_ws && ./demo.sh [modo]
#
#   politica  (por defecto) Gazebo + AMCL + RViz; la red neuronal conduce el
#             TurtleBot 4 por la ruta, sin Nav2, y se muestran las métricas.
#   experto   Gazebo + AMCL + RViz + Nav2; el experto (navil_expert) recorre la
#             misma ruta. Sirve para comparar con la política aprendida.
#   ligero    Sin Gazebo: la red conduce en el simulador ligero de il_control
#             (plan B si Gazebo falla).
#
# Variables opcionales:
#   MODEL=ruta/best.pt       modelo (por defecto models/final/best.pt, o
#                            models/ciclo2_mlp/best.pt si no existe el final)
#   SCENARIO=ruta_validada   ruta (ruta_validada, ida_vuelta...; en ligero:
#                            mock_circuito, mock_cruce)
#   REPS=1                   repeticiones de la ruta
#   INITIAL_POSE="0,0,0"     pose inicial del robot en el mapa (x,y,yaw_grados)
#   RVIZ=0                   no abrir RViz
#
# Ctrl+C en cualquier momento cierra todo. Los logs y métricas quedan en
# resultados/demo/<fecha>_<modo>/.
# =============================================================================
set -uo pipefail

MODO=${1:-politica}
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$WS"

case "$MODO" in
  politica|experto|ligero) ;;
  -h|--help|help) sed -n 2,27p "$0"; exit 0 ;;
  *) echo "Modo desconocido: $MODO (politica | experto | ligero)"; exit 2 ;;
esac

if [[ -z "${MODEL:-}" ]]; then
  if [[ -f models/final/best.pt ]]; then MODEL="$WS/models/final/best.pt"
  else MODEL="$WS/models/ciclo2_mlp/best.pt"; fi
fi
[[ "$MODEL" = /* ]] || MODEL="$WS/$MODEL"
if [[ "$MODO" == ligero ]]; then SCENARIO=${SCENARIO:-mock_circuito}
else SCENARIO=${SCENARIO:-ruta_validada}; fi
REPS=${REPS:-1}
INITIAL_POSE=${INITIAL_POSE:-0,0,0}
RVIZ=${RVIZ:-1}
RES="$WS/resultados/demo/$(date +%Y%m%d_%H%M%S)_$MODO"
mkdir -p "$RES/logs"

export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-2}
export TURTLEBOT4_MODEL=${TURTLEBOT4_MODEL:-standard}
export GZ_VERSION=${GZ_VERSION:-harmonic}

paso() { printf '\n\033[1;34m==== %s ====\033[0m\n' "$*"; }
error() { printf '\033[1;31m[error]\033[0m %s\n' "$*"; }

# --- Entorno ------------------------------------------------------------------
[[ -f /opt/ros/jazzy/setup.bash ]] || { error "No se encuentra ROS 2 Jazzy: ejecuta la demo dentro del contenedor"; exit 1; }
set +u; source /opt/ros/jazzy/setup.bash; set -u
if [[ ! -f install/setup.bash ]]; then
  paso "Compilando el workspace (solo la primera vez)"
  colcon build --symlink-install 2>&1 | tail -n 5
fi
set +u; source install/setup.bash; set -u
if [[ "$MODO" != experto && ! -f "$MODEL" ]]; then
  error "No existe el modelo $MODEL (entrena antes o indica MODEL=...)"; exit 1
fi

# --- Procesos en segundo plano ------------------------------------------------
PIDS=()
lanzar() {  # lanzar nombre comando...  (grupo de procesos propio, salida a log)
  local nombre=$1; shift
  setsid "$@" > "$RES/logs/$nombre.log" 2>&1 &
  PIDS+=("$!"); eval "PID_${nombre}=$!"
  echo "  $nombre en marcha (log: ${RES#$WS/}/logs/$nombre.log)"
}
parar() {
  local pid=$1
  kill -INT -- "-$pid" 2>/dev/null
  for _ in $(seq 1 40); do kill -0 "$pid" 2>/dev/null || return 0; sleep 0.5; done
  kill -TERM -- "-$pid" 2>/dev/null; sleep 2; kill -KILL -- "-$pid" 2>/dev/null
}
cerrar() {
  paso "Cerrando la simulación"
  local i
  for (( i=${#PIDS[@]}-1; i>=0; i-- )); do parar "${PIDS[$i]}"; done
  PIDS=()
}
trap 'echo; cerrar; exit 130' INT TERM

esperar() {  # esperar "descripción" segundos comando...
  local desc=$1 t=$2; shift 2
  printf '  esperando %s' "$desc"
  for _ in $(seq 1 "$t"); do
    if "$@" >/dev/null 2>&1; then echo " ok"; return 0; fi
    printf '.'; sleep 1
  done
  echo; error "tiempo agotado esperando $desc (ver logs en ${RES#$WS/}/logs)"; return 1
}
hay_clock() { timeout 5 ros2 topic echo --once /clock; }
hay_mapa() { ros2 topic list 2>/dev/null | grep -qx /map && ros2 lifecycle get /amcl 2>/dev/null | grep -q active; }
nav2_activo() { ros2 lifecycle get /bt_navigator 2>/dev/null | grep -q active; }

pose_inicial() {
  local px py pyaw qz qw
  IFS=, read -r px py pyaw <<< "$INITIAL_POSE"
  qz=$(python3 -c "import math;print(math.sin(math.radians($pyaw)/2))")
  qw=$(python3 -c "import math;print(math.cos(math.radians($pyaw)/2))")
  ros2 topic pub -t 3 -r 1 /initialpose geometry_msgs/msg/PoseWithCovarianceStamped \
    "{header: {frame_id: map}, pose: {pose: {position: {x: $px, y: $py}, orientation: {z: $qz, w: $qw}}, covariance: [0.25,0,0,0,0,0, 0,0.25,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0.07]}}" \
    >/dev/null
}

mostrar_metricas() {
  python3 scripts/resumen_resultados.py "$RES" --titulo "NavIL — demo ($MODO)" >/dev/null 2>&1
  if [[ -f "$RES/RESUMEN.md" ]] && grep -q "bucle cerrado" "$RES/RESUMEN.md"; then
    sed -n '/## Navegación en bucle cerrado/,$p' "$RES/RESUMEN.md"
  fi
}

echo "NavIL — demo '$MODO' — ruta $SCENARIO × $REPS — resultados en ${RES#$WS/}"
[[ "$MODO" != experto ]] && echo "Modelo: ${MODEL#$WS/}"

# --- Modo ligero: sin Gazebo ----------------------------------------------------
if [[ "$MODO" == ligero ]]; then
  paso "La red conduce en el simulador ligero de il_control"
  ros2 launch il_control mock_test.launch.py runner:=true scenario:="$SCENARIO" \
      repetitions:="$REPS" policy_type:=il_policy model_path:="$MODEL" \
      output_dir:="$RES" run_tag:=politica_ligero
  paso "Métricas"
  mostrar_metricas
  exit 0
fi

# --- Simulación: Gazebo + localización + RViz ----------------------------------
paso "1/4 Gazebo (TurtleBot 4 en el almacén)"
lanzar gazebo ros2 launch turtlebot4_gz_bringup turtlebot4_gz.launch.py use_sim_time:=true
esperar "a que arranque la simulación" 180 hay_clock || { cerrar; exit 1; }
sleep 10

paso "2/4 Localización (AMCL sobre el mapa del almacén)"
lanzar localizacion ros2 launch turtlebot4_navigation localization.launch.py \
    map:="$WS/maps/warehouse.yaml" use_sim_time:=true
esperar "al mapa y a AMCL" 120 hay_mapa || { cerrar; exit 1; }
pose_inicial
if [[ "$RVIZ" == 1 ]]; then
  lanzar rviz ros2 launch turtlebot4_viz view_navigation.launch.py use_sim_time:=true
fi

paso "3/4 Desacoplar el robot de la base de carga"
timeout 60 ros2 action send_goal /undock irobot_create_msgs/action/Undock '{}' \
    > "$RES/logs/undock.log" 2>&1 && echo "  robot fuera de la base" \
    || echo "  sin respuesta (puede que ya estuviera fuera)"
pose_inicial

# --- La ruta ----------------------------------------------------------------------
if [[ "$MODO" == experto ]]; then
  paso "4/4 El experto (Nav2) recorre la ruta $SCENARIO"
  lanzar nav2 ros2 launch turtlebot4_navigation nav2.launch.py use_sim_time:=true
  esperar "a que Nav2 esté activo" 180 nav2_activo || { cerrar; exit 1; }
  pose_inicial
  ros2 run navil_expert trajectory_generator --scenario "$SCENARIO" \
      --repetitions "$REPS" --continue-on-failure --report-file "$RES/informe_experto.json" \
      --ros-args -p use_sim_time:=true
  paso "Resultado del experto"
  python3 - "$RES/informe_experto.json" <<'EOF' || true
import json, sys
d = json.load(open(sys.argv[1]))
print(f"  episodios: {d.get('episodes_executed')}  éxitos: {d.get('successes')}  "
      f"tasa de éxito: {d.get('success_rate')} %  duración media: {d.get('mean_duration_sec')} s")
EOF
else
  paso "4/4 La red neuronal conduce la ruta $SCENARIO (sin Nav2)"
  echo "  Mientras conduce, en otra terminal: ros2 topic echo /il_control/status"
  ros2 launch il_control closed_loop.launch.py scenario:="$SCENARIO" repetitions:="$REPS" \
      policy_type:=il_policy model_path:="$MODEL" initial_pose:="$INITIAL_POSE" \
      output_dir:="$RES" run_tag:=politica_gazebo
  paso "Métricas de la política"
  mostrar_metricas
fi

echo
read -r -p "Demo terminada. Pulsa Enter para cerrar Gazebo y RViz... " _ || true
cerrar
echo "Resultados guardados en ${RES#$WS/}"
