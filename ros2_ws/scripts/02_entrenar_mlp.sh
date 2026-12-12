#!/usr/bin/env bash
# Entrena la política con las demostraciones de Nav2 grabadas por 01_grabar_demos.sh:
# control de calidad -> entrenamiento (o barrido) -> evaluación en test -> gráficas.
#
# Uso, desde ros2_ws/ con el workspace compilado y cargado:
#   ./scripts/02_entrenar_mlp.sh                     # data/nav2_runs -> models/ciclo2_mlp
#   SWEEP=1 ./scripts/02_entrenar_mlp.sh             # barrido de hiperparámetros (config/sweep.yaml)
#   ABLATION=1 ./scripts/02_entrenar_mlp.sh          # además, ablación de la preparación de datos
set -euo pipefail

DATA=${DATA:-data/nav2_runs}
OUT=${OUT:-models/ciclo2_mlp}
SWEEP=${SWEEP:-0}
ABLATION=${ABLATION:-0}

ls "$DATA"/*.npz >/dev/null 2>&1 || { echo "No hay .npz en $DATA (graba con scripts/01_grabar_demos.sh)"; exit 1; }
mkdir -p "$OUT"

echo "== 1/4 Control de calidad =="
ros2 run il_policy inspect_dataset --data "$DATA" \
     --report "$OUT/data_report.json" --episodes-csv "$OUT/episodes.csv"

if [[ "$SWEEP" == "1" ]]; then
  echo "== 2/4 Barrido de hiperparámetros =="
  ros2 run il_policy sweep --data "$DATA" --out "$OUT" --grid hiperparametros
else
  echo "== 2/4 Entrenamiento =="
  ros2 run il_policy train --data "$DATA" --out "$OUT"
fi

echo "== 3/4 Evaluación en test y gráficas =="
ros2 run il_policy evaluate --model "$OUT/best.pt" --data "$DATA" \
     --out "$OUT/eval_test.json" --plots "$OUT/plots"

if [[ "$ABLATION" == "1" ]]; then
  echo "== 4/4 Ablación (filtro de fallidos, paradas, simetría) =="
  ros2 run il_policy sweep --data "$DATA" --out "$OUT/ablacion" --grid ablacion
else
  echo "== 4/4 (ablación omitida; ABLATION=1 para hacerla) =="
fi
echo "Modelo listo: $OUT/best.pt"
