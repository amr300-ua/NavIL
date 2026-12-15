#!/usr/bin/env bash
# Ciclo 3 — evaluación comparativa en bucle cerrado en Gazebo (il_control).
#
# Nav2 (experto) vs MLP solo LiDAR vs CNN multimodal (LiDAR + cámara) en los
# tres escenarios del plan, con las mismas rutas, repeticiones y métricas:
#   pasillo_giro  seguimiento de ruta simple            (navil_expert)
#   obstaculos    la misma ruta con 2 obstáculos nuevos (il_control, se añaden a Gazebo)
#   no_visto      trayectos que no están en las demos   (il_control)
#
# Para cada controlador y escenario lanza closed_loop.launch.py (il_control) y
# al final junta todo con `evaluation_report`: tabla Markdown/CSV/JSON con
# tasa de éxito (IC 95 %), colisiones, paradas de seguridad, tiempo, longitud,
# eficiencia, latencia de inferencia y MAE de la red frente a Nav2 en sombra,
# más las gráficas exito.png, tiempo.png y seguridad.png.
#
# Uso, desde ros2_ws/ con el workspace compilado y cargado:
#   ./scripts/05_evaluacion_bucle_cerrado.sh                 # lanza Gazebo + AMCL (+ Nav2)
#   SIM=0 ./scripts/05_evaluacion_bucle_cerrado.sh           # Gazebo y AMCL ya en marcha
#   REPS=10 ESCENARIOS="pasillo_giro obstaculos" ./scripts/05_evaluacion_bucle_cerrado.sh
#   CONTROLADORES="mlp" ./scripts/05_evaluacion_bucle_cerrado.sh   # solo la MLP
#   START_MODE=goal ./scripts/05_evaluacion_bucle_cerrado.sh # sin teletransporte
#
# Variables:
#   OUT=resultados/evaluacion       carpeta de resultados
#   ESCENARIOS="pasillo_giro obstaculos no_visto"
#   CONTROLADORES="nav2 mlp multimodal"
#   REPS=5                          repeticiones de cada ruta
#   MODELO_MLP, MODELO_MULTIMODAL   por defecto, models/ciclo4_rectas_giros/{mlp,cnn}/best.pt
#                                   si existen; si no, los de los ciclos 2 y 3
#   START_MODE=teleport             cada repetición empieza en la misma pose
#                                   (gz set_pose + /initialpose). goal: se llega
#                                   conduciendo y ese tramo no se evalúa
#   MAP_TO_WORLD="0.030,-0.188,1.759"  transformada map -> world de Gazebo (x,y,yaw_grados),
#                                   medida con el mapa nuevo (evidencias/experto/validacion_escenarios)
#   INITIAL_POSE="0,0,0"            pose del robot al arrancar (x,y,yaw_grados)
#   LOCALIZACION_PARAMS=config/localization_navil.yaml
#                                   parámetros de AMCL (los de la validación de navil_expert
#                                   en Gazebo). Vacío: los de turtlebot4_navigation
#   SIM=1                           1: lanza Gazebo + mapa + AMCL; 0: ya están lanzados
#   RVIZ=1                          1: abre RViz con el mapa; 0: sin RViz (solo con SIM=1)
set -uo pipefail

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WS" || exit 1
OUT=${OUT:-resultados/evaluacion}
[[ "$OUT" = /* ]] || OUT="$WS/$OUT"
ESCENARIOS=${ESCENARIOS:-pasillo_giro obstaculos no_visto}
CONTROLADORES=${CONTROLADORES:-nav2 mlp multimodal}
REPS=${REPS:-5}
primero_que_exista() { local f; for f in "$@"; do [[ -f "$f" ]] && break; done; echo "$f"; }
MODELO_MLP=${MODELO_MLP:-$(primero_que_exista models/ciclo4_rectas_giros/mlp/best.pt models/ciclo2_mlp/best.pt)}
MODELO_MULTIMODAL=${MODELO_MULTIMODAL:-$(primero_que_exista models/ciclo4_rectas_giros/cnn/best.pt models/ciclo3_camara/cnn/best.pt)}
START_MODE=${START_MODE:-teleport}
MAP_TO_WORLD=${MAP_TO_WORLD:-0.030,-0.188,1.759}
INITIAL_POSE=${INITIAL_POSE:-0,0,0}
LOCALIZACION_PARAMS=${LOCALIZACION_PARAMS-config/localization_navil.yaml}
[[ -z "$LOCALIZACION_PARAMS" || "$LOCALIZACION_PARAMS" = /* ]] \
  || LOCALIZACION_PARAMS="$WS/$LOCALIZACION_PARAMS"
SIM=${SIM:-1}
RVIZ=${RVIZ:-1}
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-2}
export TURTLEBOT4_MODEL=${TURTLEBOT4_MODEL:-standard}
export GZ_VERSION=${GZ_VERSION:-harmonic}
mkdir -p "$OUT/logs"

paso() { printf '\n\033[1;34m==== %s ====\033[0m\n' "$*"; }
aviso() { printf '\033[1;33m[aviso]\033[0m %s\n' "$*"; }
error() { printf '\033[1;31m[error]\033[0m %s\n' "$*"; }
FALLOS=()

PIDS=()
lanzar() {  # lanzar nombre comando...  -> segundo plano, grupo de procesos propio
  local nombre=$1; shift
  setsid "$@" > "$OUT/logs/$nombre.log" 2>&1 &
  PIDS+=("$!"); eval "PID_${nombre}=$!"
  echo "  $nombre lanzado (log en ${OUT#$WS/}/logs/$nombre.log)"
}
parar() {
  local pid=$1
  kill -INT -- "-$pid" 2>/dev/null
  for _ in $(seq 1 40); do kill -0 "$pid" 2>/dev/null || return 0; sleep 0.5; done
  kill -TERM -- "-$pid" 2>/dev/null; sleep 2; kill -KILL -- "-$pid" 2>/dev/null
}
parar_todo() { local i; for (( i=${#PIDS[@]}-1; i>=0; i-- )); do parar "${PIDS[$i]}"; done; PIDS=(); }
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
hay_clock() { timeout 5 ros2 topic echo --once /clock; }
# Estado de un nodo: unconfigured | inactive | active | "" (no responde). Se compara la
# palabra exacta: un "grep active" también daría por bueno "inactive".
estado() { timeout 10 ros2 lifecycle get "$1" 2>/dev/null | awk 'NR==1 {print $1}'; }
nodo_activo() { [[ "$(estado "$1")" == active ]]; }
mapa_publicado() {
  timeout 10 ros2 topic echo --once --qos-durability transient_local \
    --qos-reliability reliable --field info /map
}
hay_mapa() { nodo_activo /map_server && nodo_activo /amcl && mapa_publicado; }
nav2_activo() { nodo_activo /bt_navigator; }

activar() {  # termina a mano el arranque de un nodo que se ha quedado a medias
  local nodo=$1
  for _ in $(seq 1 10); do
    case "$(estado "$nodo")" in
      active) return 0 ;;
      unconfigured) timeout 30 ros2 lifecycle set "$nodo" configure >/dev/null 2>&1 ;;
      inactive) timeout 30 ros2 lifecycle set "$nodo" activate >/dev/null 2>&1 ;;
    esac
    sleep 2
  done
  return 1
}

# Con Gazebo cargando, el gestor de Nav2 puede agotar su tiempo y dejar map_server o
# AMCL sin activar. Se activan a mano y, si no basta, se relanza la localización.
arrancar_localizacion() {
  local intento
  for intento in 1 2 3; do
    lanzar localizacion ros2 launch turtlebot4_navigation localization.launch.py \
        map:="$WS/maps/warehouse.yaml" use_sim_time:=true "${PARAMS_LOC[@]}"
    esperar "al mapa y AMCL (intento $intento/3)" 20 hay_mapa && return 0
    aviso "map_server: $(estado /map_server) | amcl: $(estado /amcl). Activándolos a mano"
    activar /map_server && activar /amcl \
      && esperar "al mapa y AMCL" 10 hay_mapa && return 0
    aviso "La localización no arranca: se cierra y se relanza"
    parar "$PID_localizacion"
    cp "$OUT/logs/localizacion.log" "$OUT/logs/localizacion_intento$intento.log"
  done
  error "No se ha podido cargar el mapa (ver ${OUT#$WS/}/logs/localizacion_intento*.log)"
  return 1
}
arrancar_nav2() {
  local intento
  for intento in 1 2; do
    lanzar nav2 ros2 launch turtlebot4_navigation nav2.launch.py use_sim_time:=true
    esperar "a que Nav2 esté activo (intento $intento/2)" 90 nav2_activo && return 0
    parar "$PID_nav2"
    cp "$OUT/logs/nav2.log" "$OUT/logs/nav2_intento$intento.log"
  done
  return 1
}
pose_inicial() {
  local px py pyaw qz qw
  IFS=, read -r px py pyaw <<< "$INITIAL_POSE"
  qz=$(python3 -c "import math;print(math.sin(math.radians($pyaw)/2))")
  qw=$(python3 -c "import math;print(math.cos(math.radians($pyaw)/2))")
  ros2 topic pub -t 3 -r 1 /initialpose geometry_msgs/msg/PoseWithCovarianceStamped \
    "{header: {frame_id: map}, pose: {pose: {position: {x: $px, y: $py}, orientation: {z: $qz, w: $qw}}, covariance: [0.25,0,0,0,0,0, 0,0.25,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0.07]}}" \
    >/dev/null
}

# --- comprobaciones ---------------------------------------------------------------
command -v ros2 >/dev/null || { error "ROS 2 no está cargado (source install/setup.bash)"; exit 1; }
for c in $CONTROLADORES; do
  case $c in
    nav2) ;;
    mlp) [[ -f "$MODELO_MLP" ]] || { error "No existe $MODELO_MLP"; exit 1; } ;;
    multimodal) [[ -f "$MODELO_MULTIMODAL" ]] || { error "No existe $MODELO_MULTIMODAL"; exit 1; } ;;
    *) error "Controlador desconocido: $c (nav2 | mlp | multimodal)"; exit 2 ;;
  esac
done
[[ -f "$WS/maps/warehouse.yaml" ]] || { error "No existe maps/warehouse.yaml"; exit 1; }
PARAMS_LOC=()
if [[ -n "$LOCALIZACION_PARAMS" ]]; then
  [[ -f "$LOCALIZACION_PARAMS" ]] || { error "No existe $LOCALIZACION_PARAMS"; exit 1; }
  PARAMS_LOC=(params:="$LOCALIZACION_PARAMS")
fi
if [[ "$SIM" == 1 ]]; then
  # Dos Gazebo, dos map_server o dos AMCL a la vez se estorban (TF y nodos duplicados)
  abiertos=$(pgrep -af '(^|/)gz sim|nav2_map_server/map_server|nav2_amcl/amcl|nav2_bt_navigator/bt_navigator' || true)
  if [[ -n "$abiertos" ]]; then
    error "Ya hay una simulación o localización abierta. Ciérrala (Ctrl+C en su terminal) y relanza:"
    cut -c1-110 <<< "$abiertos"
    exit 1
  fi
fi
echo "Modelos: MLP $MODELO_MLP | CNN $MODELO_MULTIMODAL"
echo "ROS_DOMAIN_ID=$ROS_DOMAIN_ID | map_to_world=$MAP_TO_WORLD | AMCL: ${LOCALIZACION_PARAMS:-por defecto}"
echo "Evaluación: [$CONTROLADORES] x [$ESCENARIOS] x $REPS repeticiones, salida $START_MODE -> ${OUT#$WS/}"

# --- 1. simulación ------------------------------------------------------------------
if [[ "$SIM" == 1 ]]; then
  paso "1. Gazebo + localización (AMCL)"
  lanzar gazebo ros2 launch turtlebot4_gz_bringup turtlebot4_gz.launch.py use_sim_time:=true
  esperar "a /clock" 180 hay_clock || { parar_todo; exit 1; }
  sleep 10
  arrancar_localizacion || { parar_todo; exit 1; }
  [[ "$RVIZ" == 1 ]] && lanzar rviz ros2 launch turtlebot4_viz view_navigation.launch.py use_sim_time:=true
  pose_inicial
  timeout 60 ros2 action send_goal /undock irobot_create_msgs/action/Undock '{}' \
      > "$OUT/logs/undock.log" 2>&1 || aviso "undock sin respuesta (puede que ya estuviera fuera)"
  pose_inicial
fi

# Nombres reales del mundo y del robot en Gazebo (para teletransporte y obstáculos)
GZ_WORLD=$(gz service -l 2>/dev/null | sed -n 's#^/world/\([^/]*\)/set_pose$#\1#p' | head -n 1)
GZ_WORLD=${GZ_WORLD:-warehouse}
ROBOT_MODEL=$(gz model --list 2>/dev/null | grep -o 'turtlebot4[A-Za-z0-9_]*' | head -n 1)
ROBOT_MODEL=${ROBOT_MODEL:-turtlebot4}
echo "  mundo de Gazebo: $GZ_WORLD | robot: $ROBOT_MODEL"
if [[ "$START_MODE" == teleport ]]; then
  ARRANQUE=(start_mode:=teleport)
else
  ARRANQUE=(start_mode:=goal warmup_legs:=1)
fi

evaluar() {  # evaluar etiqueta escenario argumentos_extra...
  local etiqueta=$1 escenario=$2; shift 2
  local tag="${etiqueta}_${escenario}"
  rm -rf "${OUT:?}/runs/$tag"
  echo "  -> $etiqueta en $escenario"
  if timeout $(( 900 * REPS )) ros2 launch il_control closed_loop.launch.py \
       scenario:="$escenario" repetitions:="$REPS" label:="$etiqueta" \
       output_dir:="$OUT/runs" run_tag:="$tag" map_to_world:="$MAP_TO_WORLD" \
       gz_world:="$GZ_WORLD" robot_model:="$ROBOT_MODEL" "${ARRANQUE[@]}" "$@" \
       > "$OUT/logs/$tag.log" 2>&1; then
    python3 - "$OUT/runs/$tag/summary.json" <<'EOF' || true
import json, sys
s = json.load(open(sys.argv[1]))['summary']
print(f"     éxito {s['successes']}/{s['episodes']} | colisiones {s['collisions_total']} | "
      f"paradas {s['estop_events_total']} | tiempo medio {s['time_s_mean_success']} s")
EOF
  else
    error "$tag ha fallado (ver ${OUT#$WS/}/logs/$tag.log)"; FALLOS+=("$tag")
  fi
}

# --- 2. experto ---------------------------------------------------------------------
if [[ " $CONTROLADORES " == *" nav2 "* ]]; then
  paso "2. Nav2 (experto). La MLP corre en sombra para medir su error frente a Nav2"
  if arrancar_nav2; then
    for e in $ESCENARIOS; do
      evaluar nav2 "$e" controller:=expert policy_type:=il_policy model_path:="$WS/$MODELO_MLP"
    done
  else
    FALLOS+=("nav2")
  fi
  paso "Parando Nav2 (la red conduce sola)"
  parar "$PID_nav2"
fi

# --- 3. políticas aprendidas --------------------------------------------------------
for c in $CONTROLADORES; do
  case $c in
    mlp) modelo=$MODELO_MLP; etiqueta=mlp_lidar ;;
    multimodal) modelo=$MODELO_MULTIMODAL; etiqueta=cnn_lidar_camara ;;
    *) continue ;;
  esac
  [[ "$modelo" = /* ]] || modelo="$WS/$modelo"
  paso "3. Política $etiqueta (${modelo#$WS/})"
  for e in $ESCENARIOS; do
    evaluar "$etiqueta" "$e" controller:=policy policy_type:=il_policy model_path:="$modelo"
  done
done

[[ "$SIM" == 1 ]] && { paso "Parando la simulación"; parar_todo; }

# --- 4. tabla y gráficas ------------------------------------------------------------
paso "4. Tabla comparativa y gráficas"
ros2 run il_control evaluation_report "$OUT/runs" --out "$OUT" || FALLOS+=("informe")
if (( ${#FALLOS[@]} )); then error "Con fallos: ${FALLOS[*]}"; exit 1; fi
echo "Resultados en ${OUT#$WS/}: comparativa_bucle_cerrado.md, exito.png, tiempo.png, seguridad.png"