#!/usr/bin/env bash
# Graba el dataset de demostraciones de Nav2: un episodio por objetivo del
# escenario (src/navil_expert/config/scenarios.yaml). Para cada objetivo:
#   1. il_data/navil-record graba /scan, la acción de Nav2, /navil/goal_pose y TF
#   2. navil_expert/goal_sender manda el objetivo a Nav2 y espera el resultado
#   3. il_data/navil-bag-to-dataset lo convierte en data/nav2_runs/episodio_XXX.npz
#      (+ episodio_XXX.metadata.json con outcome success / failed)
#
# Requisitos: Gazebo, localización (AMCL), Nav2 y RViz en marcha, pose inicial
# dada con "2D Pose Estimate", y el workspace compilado y cargado (source).
#
# Uso, desde ros2_ws/:
#   ./scripts/01_grabar_demos.sh                                  # escenario "ruta_validada" (3 objetivos, prueba)
#   SCENARIO=demostraciones ./scripts/01_grabar_demos.sh          # dataset completo (30 objetivos)
#   SCENARIO=ruta_validada START_ID=100 ./scripts/01_grabar_demos.sh
#
# Si se corta (Ctrl+C), al relanzarlo se saltan los episodios ya convertidos.
set -uo pipefail
set -m   # el grabador en segundo plano debe recibir SIGINT (como Ctrl+C) para cerrar el bag

SCENARIO=${SCENARIO:-ruta_validada} #valor por defecto
SCENARIOS_FILE=${SCENARIOS_FILE:-src/navil_expert/config/scenarios.yaml}
BAGS=${BAGS:-data/bags}
OUT=${OUT:-data/nav2_runs}
START_ID=${START_ID:-1}                        # episode_id del primer objetivo
GOAL_TIMEOUT=${GOAL_TIMEOUT:-900}              # s máximos por objetivo
GOAL_SOURCE=${GOAL_SOURCE:-goal}                # goal = objetivo final | plan = subobjetivo sobre /plan
CMD_VEL_TYPE=${CMD_VEL_TYPE:-twist-stamped}    # twist | twist-stamped (ros2 topic info /cmd_vel_nav)
SIM=(--ros-args -p use_sim_time:=true)

REC="$(ros2 pkg prefix il_data 2>/dev/null)/lib/il_data/navil-record"
[[ -x "$REC" ]] || { echo "Falta il_data: colcon build y source install/setup.bash"; exit 1; }
ros2 pkg prefix navil_expert >/dev/null 2>&1 || { echo "Falta navil_expert compilado"; exit 1; }
mkdir -p "$BAGS/logs" "$OUT"

stop_recorder() {
  kill -INT "$1" 2>/dev/null
  for _ in $(seq 1 50); do kill -0 "$1" 2>/dev/null || break; sleep 0.2; done
  kill -0 "$1" 2>/dev/null && kill -TERM "$1" 2>/dev/null
  wait "$1" 2>/dev/null
}
rec_pid=
trap 'echo "Interrumpido"; [[ -n "$rec_pid" ]] && stop_recorder "$rec_pid"; exit 130' INT

mapfile -t GOALS < <(python3 - "$SCENARIOS_FILE" "$SCENARIO" <<'EOF'
import sys, yaml
esc = yaml.safe_load(open(sys.argv[1]))['escenarios']
if sys.argv[2] not in esc:
    sys.exit(f'Escenario {sys.argv[2]} no encontrado; hay: {list(esc)}')
for w in esc[sys.argv[2]]['waypoints']:
    print(w['x'], w['y'], w.get('yaw', 0.0))
EOF
) || exit 1
echo "Escenario $SCENARIO: ${#GOALS[@]} objetivos"

ok=0; fail=0; skip=0
for i in "${!GOALS[@]}"; do
  read -r x y yaw <<< "${GOALS[$i]}"
  ep=$((START_ID + i))
  name=$(printf 'episodio_%03d' "$ep")
  if [[ -f "$OUT/$name.npz" ]]; then skip=$((skip + 1)); continue; fi
  rm -rf "$BAGS/$name" "$BAGS/$name.episode.json"
  echo "== [$name] objetivo x=$x y=$y yaw=$yaw"

  "$REC" --output "$BAGS/$name" --episode-id "$ep" --cmd-vel-type "$CMD_VEL_TYPE" \
         "${SIM[@]}" > "$BAGS/logs/$name.record.log" 2>&1 &
  rec_pid=$!
  sleep 3   # que el grabador esté suscrito antes de publicar el objetivo

  timeout "$GOAL_TIMEOUT" ros2 run navil_expert goal_sender --x "$x" --y "$y" --yaw "$yaw" \
          "${SIM[@]}" 2>&1 | tee "$BAGS/logs/$name.goal.log"
  grep -q "alcanzado correctamente" "$BAGS/logs/$name.goal.log" && outcome=success || outcome=failed
  sleep 1
  stop_recorder "$rec_pid"; rec_pid=

  if ros2 run il_data navil-bag-to-dataset "$BAGS/$name" "$OUT/$name.npz" --outcome "$outcome" \
       --goal-source "$GOAL_SOURCE" > "$BAGS/logs/$name.convert.log" 2>&1; then
    echo "[$name] $outcome — $(grep -o 'Dataset guardado: [0-9]* muestras' "$BAGS/logs/$name.convert.log")"
    [[ $outcome == success ]] && ok=$((ok + 1)) || fail=$((fail + 1))
  else
    echo "[$name] no se pudo convertir: ver $BAGS/logs/$name.convert.log"
    fail=$((fail + 1))
  fi
done
echo "== $ok llegaron, $fail fallidos, $skip ya existían. Dataset en $OUT/"
