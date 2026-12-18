#!/usr/bin/env bash
# Ciclo 3 — modelo mejorado con cámara. Con las demostraciones v2 de il_data
# (LiDAR + objetivo + imagen RGB 128x128) entrena y compara, sobre los MISMOS
# episodios de test:
#   1. mlp_v2      MLP de los ciclos 1-2 (solo LiDAR + objetivo)
#   2. cnn         CNN multimodal (cámara + LiDAR + objetivo)
#   3. cnn_camara  CNN solo con cámara + objetivo (qué aporta cada sensor)
# y deja la tabla en $OUT/comparativa/comparativa.{json,csv} y gráficas por modelo.
#
# Uso, desde ros2_ws/ con el workspace compilado y cargado:
#   ./scripts/03_comparar_camara.sh                         # data/nav2_runs_v2 -> models/ciclo3_camara
#   DATA=data/otra_carpeta OUT=models/otra ./scripts/03_comparar_camara.sh
#   ONLY_CAMERA=0 ./scripts/03_comparar_camara.sh           # sin la variante solo-cámara
#   DUMMY=1 USE_SOURCE=1 ./scripts/03_comparar_camara.sh    # prueba sin simulador ni colcon
set -euo pipefail

DATA=${DATA:-data/nav2_runs_v2}
OUT=${OUT:-models/ciclo3_camara}
ONLY_CAMERA=${ONLY_CAMERA:-1}
EPOCHS=${EPOCHS:-}

if [[ "${USE_SOURCE:-0}" == "1" ]]; then
  export PYTHONPATH="$(pwd)/src/il_policy:$(pwd)/src/il_data:${PYTHONPATH:-}"
  CFG_DIR="$(pwd)/src/il_policy/config"
  INSPECT() { python3 -m il_policy.dataset "$@"; }
  TRAIN() { python3 -m il_policy.train "$@"; }
  EVAL() { python3 -m il_policy.evaluate "$@"; }
  COMPARE() { python3 -c 'from il_policy.evaluate import compare_main; compare_main()' "$@"; }
  MAKE() { python3 -m il_policy.synthetic "$@"; }
else
  CFG_DIR="$(ros2 pkg prefix il_policy)/share/il_policy/config"
  INSPECT() { ros2 run il_policy inspect_dataset "$@"; }
  TRAIN() { ros2 run il_policy train "$@"; }
  EVAL() { ros2 run il_policy evaluate "$@"; }
  COMPARE() { ros2 run il_policy compare "$@"; }
  MAKE() { ros2 run il_policy make_dummy_dataset "$@"; }
fi
EXTRA=()
[[ -n "$EPOCHS" ]] && EXTRA+=(--epochs "$EPOCHS")

if [[ "${DUMMY:-0}" == "1" ]]; then
  DATA=${DUMMY_DATA:-data/dummy_camera}
  echo "== 0 Datos ficticios con cámara en $DATA =="
  mkdir -p "$DATA"
  MAKE --out "$DATA/dummy.npz" --episodes "${EPISODES:-80}" --camera
fi

ls "$DATA"/*.npz >/dev/null 2>&1 || {
  echo "No hay .npz en $DATA. Graba con scripts/01_grabar_demos.sh (il_data genera v2 con cámara)"; exit 1; }
mkdir -p "$OUT"

echo "== 1/5 Control de calidad (incluye cámara: imágenes negras o congeladas) =="
INSPECT --data "$DATA" --config "$CFG_DIR/policy_cnn.yaml" \
        --report "$OUT/data_report.json" --episodes-csv "$OUT/episodes.csv"

echo "== 2/5 MLP con LiDAR (referencia de los ciclos 1-2) =="
TRAIN --data "$DATA" --out "$OUT/mlp_v2" --config "$CFG_DIR/policy_mlp.yaml" "${EXTRA[@]}"

echo "== 3/5 CNN con cámara + LiDAR =="
TRAIN --data "$DATA" --out "$OUT/cnn" --config "$CFG_DIR/policy_cnn.yaml" "${EXTRA[@]}"

MODELS=("$OUT/mlp_v2/best.pt" "$OUT/cnn/best.pt")
if [[ "$ONLY_CAMERA" == "1" ]]; then
  echo "== 4/5 CNN solo cámara + objetivo =="
  TRAIN --data "$DATA" --out "$OUT/cnn_camara" --config "$CFG_DIR/policy_cnn.yaml" \
        --no-lidar "${EXTRA[@]}"
  MODELS+=("$OUT/cnn_camara/best.pt")
else
  echo "== 4/5 (variante solo cámara omitida) =="
fi

echo "== 5/5 Comparación en test y gráficas =="
for m in "${MODELS[@]}"; do
  EVAL --model "$m" --data "$DATA" --out "$(dirname "$m")/eval_test.json" \
       --plots "$(dirname "$m")/plots" > /dev/null
done
COMPARE --models "${MODELS[@]}" --data "$DATA" --out "$OUT/comparativa"
echo "Modelos en $OUT. Para conducir con la CNN: policy_type:=il_policy model_path:=$(realpath "$OUT")/cnn/best.pt"
