#!/usr/bin/env bash
set -euo pipefail

# Graba cada waypoint del escenario como episodio independiente. La cámara
# queda en el rosbag y se generan NPZ v2 y, opcionalmente, v1 desde el mismo bag.

WS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCENARIO="${SCENARIO:-ruta_validada}"
SCENARIOS_FILE="${SCENARIOS_FILE:-$WS_ROOT/src/navil_expert/config/scenarios.yaml}"
BAGS="${BAGS:-$WS_ROOT/data/ciclo3/bags}"
OUT_V2="${OUT_V2:-$WS_ROOT/data/ciclo3/episodios_v2}"
OUT_V1="${OUT_V1:-$WS_ROOT/data/ciclo3/episodios_v1}"
START_ID="${START_ID:-1}"
GOAL_TIMEOUT="${GOAL_TIMEOUT:-900}"
CMD_VEL_TOPIC="${CMD_VEL_TOPIC:-/cmd_vel_nav}"
CMD_VEL_TYPE="${CMD_VEL_TYPE:-twist-stamped}"
CAMERA_TOPIC="${CAMERA_TOPIC:-/oakd/rgb/preview/image_raw}"
GENERATE_V1="${GENERATE_V1:-1}"
SIM=(--ros-args -p use_sim_time:=true)

if [[ ! "$START_ID" =~ ^[0-9]+$ ]] || (( START_ID < 0 )); then
    echo "START_ID debe ser un entero no negativo." >&2
    exit 2
fi
if [[ ! "$GOAL_TIMEOUT" =~ ^[1-9][0-9]*$ ]]; then
    echo "GOAL_TIMEOUT debe ser un entero positivo en segundos." >&2
    exit 2
fi
if [[ "$GENERATE_V1" != "0" && "$GENERATE_V1" != "1" ]]; then
    echo "GENERATE_V1 debe ser 0 o 1." >&2
    exit 2
fi

[[ -f "$SCENARIOS_FILE" ]] || {
    echo "No existe el YAML de escenarios: $SCENARIOS_FILE" >&2
    exit 1
}

REC="$(ros2 pkg prefix il_data 2>/dev/null)/lib/il_data/navil-record"
[[ -x "$REC" ]] || {
    echo "Falta il_data compilado; ejecuta colcon build y source install/setup.bash." >&2
    exit 1
}
ros2 pkg prefix navil_expert >/dev/null 2>&1 || {
    echo "Falta navil_expert compilado o cargado en este workspace." >&2
    exit 1
}

EXPECTED_CMD_TYPE="geometry_msgs/msg/TwistStamped"
if [[ "$CMD_VEL_TYPE" == "twist" ]]; then
    EXPECTED_CMD_TYPE="geometry_msgs/msg/Twist"
elif [[ "$CMD_VEL_TYPE" != "twist-stamped" ]]; then
    echo "CMD_VEL_TYPE debe ser twist o twist-stamped." >&2
    exit 2
fi
ACTUAL_CMD_TYPE="$(ros2 topic type "$CMD_VEL_TOPIC" 2>/dev/null || true)"
if [[ "$ACTUAL_CMD_TYPE" != "$EXPECTED_CMD_TYPE" ]]; then
    echo "$CMD_VEL_TOPIC publica '${ACTUAL_CMD_TYPE:-ningún tipo}', se esperaba $EXPECTED_CMD_TYPE." >&2
    exit 1
fi
ACTUAL_CAMERA_TYPE="$(ros2 topic type "$CAMERA_TOPIC" 2>/dev/null || true)"
if [[ "$ACTUAL_CAMERA_TYPE" != "sensor_msgs/msg/Image" ]]; then
    echo "$CAMERA_TOPIC no está disponible como sensor_msgs/msg/Image." >&2
    exit 1
fi

if ! GOALS_OUTPUT="$(
    python3 - "$SCENARIOS_FILE" "$SCENARIO" <<'PY'
import sys
import yaml

with open(sys.argv[1], encoding="utf-8") as file:
    scenarios = yaml.safe_load(file)["escenarios"]
if sys.argv[2] not in scenarios:
    raise SystemExit(
        f"Escenario {sys.argv[2]!r} no encontrado; disponibles: {list(scenarios)}"
    )
waypoints = scenarios[sys.argv[2]].get("waypoints")
if not isinstance(waypoints, list) or not waypoints:
    raise SystemExit(f"El escenario {sys.argv[2]!r} no tiene waypoints.")
for waypoint in waypoints:
    print(waypoint["x"], waypoint["y"], waypoint.get("yaw", 0.0))
PY
)"; then
    exit 1
fi
mapfile -t GOALS <<< "$GOALS_OUTPUT"

mkdir -p "$BAGS/logs" "$OUT_V2"
if [[ "$GENERATE_V1" == "1" ]]; then
    mkdir -p "$OUT_V1"
fi

stop_recorder() {
    local pid="$1"
    kill -INT "$pid" 2>/dev/null || true
    for _ in {1..50}; do
        if ! kill -0 "$pid" 2>/dev/null; then
            wait "$pid" 2>/dev/null || true
            return
        fi
        sleep 0.2
    done
    kill -TERM "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
}

recorder_pid=""
cleanup() {
    if [[ -n "$recorder_pid" ]]; then
        stop_recorder "$recorder_pid"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

success_count=0
failed_count=0
echo "Escenario $SCENARIO: ${#GOALS[@]} objetivos"

for index in "${!GOALS[@]}"; do
    read -r x y yaw <<< "${GOALS[$index]}"
    episode_id=$((START_ID + index))
    name="$(printf 'episodio_%03d' "$episode_id")"
    bag="$BAGS/$name"
    npz_v2="$OUT_V2/$name.npz"
    npz_v1="$OUT_V1/$name.npz"

    if [[ -e "$bag" || -e "$bag.episode.json" || -e "$npz_v2" || -e "$npz_v2.metadata.json" ]]; then
        echo "Ya existen archivos para $name; no se sobrescriben. Revisa $BAGS y $OUT_V2." >&2
        exit 1
    fi
    if [[ "$GENERATE_V1" == "1" && ( -e "$npz_v1" || -e "$npz_v1.metadata.json" ) ]]; then
        echo "Ya existe una salida v1 para $name: $npz_v1" >&2
        exit 1
    fi

    echo "== $name: objetivo x=$x y=$y yaw=$yaw"
    "$REC" --output "$bag" \
        --episode-id "$episode_id" \
        --scenario "$SCENARIO" \
        --cmd-vel-topic "$CMD_VEL_TOPIC" \
        --cmd-vel-type "$CMD_VEL_TYPE" \
        --camera-topic "$CAMERA_TOPIC" \
        --ros-args -p use_sim_time:=true \
        >"$BAGS/logs/$name.record.log" 2>&1 &
    recorder_pid=$!
    sleep 3
    if ! kill -0 "$recorder_pid" 2>/dev/null; then
        cat "$BAGS/logs/$name.record.log" >&2
        echo "El grabador terminó antes de enviar el objetivo." >&2
        exit 1
    fi

    goal_log="$BAGS/logs/$name.goal.log"
    if timeout "$GOAL_TIMEOUT" ros2 run navil_expert goal_sender \
        --x "$x" --y "$y" --yaw "$yaw" "${SIM[@]}" >"$goal_log" 2>&1; then
        cat "$goal_log"
        if grep -Fq "Objetivo alcanzado correctamente." "$goal_log"; then
            outcome="success"
        else
            outcome="failed"
        fi
    else
        command_status=$?
        cat "$goal_log"
        echo "goal_sender terminó con estado $command_status." >&2
        outcome="failed"
    fi

    sleep 1
    stop_recorder "$recorder_pid"
    recorder_pid=""

    convert_log="$BAGS/logs/$name.convert-v2.log"
    if ! ros2 run il_data navil-bag-to-dataset "$bag" "$npz_v2" \
        --outcome "$outcome" >"$convert_log" 2>&1; then
        cat "$convert_log" >&2
        echo "No se pudo crear el NPZ v2 de $name; se conserva el rosbag para revisión." >&2
        failed_count=$((failed_count + 1))
        continue
    fi
    cat "$convert_log"

    if [[ "$GENERATE_V1" == "1" ]]; then
        convert_log="$BAGS/logs/$name.convert-v1.log"
        if ! ros2 run il_data navil-bag-to-dataset "$bag" "$npz_v1" \
            --image-topic off --outcome "$outcome" >"$convert_log" 2>&1; then
            cat "$convert_log" >&2
            echo "No se pudo crear el NPZ v1 de $name; se conserva el rosbag." >&2
            failed_count=$((failed_count + 1))
            continue
        fi
        cat "$convert_log"
    fi

    if [[ "$outcome" == "success" ]]; then
        success_count=$((success_count + 1))
    else
        failed_count=$((failed_count + 1))
    fi
done

echo "Finalizado: $success_count episodios exitosos, $failed_count fallidos o no convertidos."
echo "v2: $OUT_V2"
if [[ "$GENERATE_V1" == "1" ]]; then
    echo "v1: $OUT_V1"
fi
