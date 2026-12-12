#!/usr/bin/env bash
# Ciclo 4 — experimentos finales de il_policy. A partir de los MISMOS bags:
#   1. convierte cada bag dos veces: con el objetivo final (data/final_goal) y
#      con el subobjetivo a LOOKAHEAD m sobre /plan (data/final_plan)
#   2. control de calidad de los dos datasets
#   3. validación cruzada por episodios (FOLDS particiones) de las variantes de
#      config/experimentos.yaml con cada dataset
#   4. tabla y gráfica conjunta en $OUT/crossval_summary.{csv,json} y crossval.png
#
# Uso, desde ros2_ws/ con el workspace compilado y cargado (no hace falta Gazebo):
#   ./scripts/experimentos_finales.sh                          # bags de data/bags_plan
#   BAGS=data/otra_carpeta ./scripts/experimentos_finales.sh
#   SKIP_CNN=1 ./scripts/experimentos_finales.sh               # solo MLP (minutos en vez de ~1 h)
#   ONLY="mlp_ciclo3 mlp_sincos" EPOCHS=20 ./scripts/experimentos_finales.sh
#   DUMMY=1 USE_SOURCE=1 ./scripts/experimentos_finales.sh     # prueba sin ROS con datos ficticios
set -euo pipefail

BAGS=${BAGS:-data/bags_plan}
OUT=${OUT:-models/final}
FOLDS=${FOLDS:-5}
LOOKAHEAD=${LOOKAHEAD:-1.0}
PLAN_GOAL_MAX_DIST=${PLAN_GOAL_MAX_DIST:-2.0}   # normalización de la distancia al subobjetivo
DATA_GOAL=${DATA_GOAL:-data/final_goal}
DATA_PLAN=${DATA_PLAN:-data/final_plan}

if [[ "${USE_SOURCE:-0}" == "1" ]]; then
  export PYTHONPATH="$(pwd)/src/il_policy:$(pwd)/src/il_data:${PYTHONPATH:-}"
  INSPECT() { python3 -m il_policy.dataset "$@"; }
  CROSSVAL() { python3 -m il_policy.crossval "$@"; }
  MAKE() { python3 -m il_policy.synthetic "$@"; }
else
  INSPECT() { ros2 run il_policy inspect_dataset "$@"; }
  CROSSVAL() { ros2 run il_policy crossval "$@"; }
  MAKE() { ros2 run il_policy make_dummy_dataset "$@"; }
fi

ARGS=(--folds "$FOLDS")
[[ -n "${EPOCHS:-}" ]] && ARGS+=(--epochs "$EPOCHS")
if [[ -n "${ONLY:-}" ]]; then
  read -r -a only <<< "$ONLY"; ARGS+=(--only "${only[@]}")
elif [[ "${SKIP_CNN:-0}" == "1" ]]; then
  ARGS+=(--only mlp_ciclo3 mlp_sincos mlp_sincos_sin_atras)
fi

echo "== 1/4 Datasets =="
if [[ "${DUMMY:-0}" == "1" ]]; then
  # Sin ROS: el mismo dataset ficticio en las dos carpetas, solo para probar la tubería
  mkdir -p "$DATA_GOAL" "$DATA_PLAN"
  [[ -f "$DATA_GOAL/dummy.npz" ]] || MAKE --out "$DATA_GOAL/dummy.npz" --episodes "${EPISODES:-40}" --camera
  cp -f "$DATA_GOAL/dummy.npz" "$DATA_PLAN/dummy.npz"
else
  ls -d "$BAGS"/episodio_* >/dev/null 2>&1 || {
    echo "No hay bags en $BAGS. Graba con: GOAL_SOURCE=plan BAGS=$BAGS ./scripts/record_demos.sh"; exit 1; }
  mkdir -p "$DATA_GOAL" "$DATA_PLAN" "$BAGS/logs"
  for bag in "$BAGS"/episodio_*; do
    [[ -d "$bag" ]] || continue
    name=$(basename "$bag")
    outcome=unknown
    if [[ -f "$BAGS/logs/$name.goal.log" ]]; then
      grep -q "alcanzado correctamente" "$BAGS/logs/$name.goal.log" && outcome=success || outcome=failed
    fi
    for src in goal plan; do
      dest=$([[ $src == goal ]] && echo "$DATA_GOAL" || echo "$DATA_PLAN")
      [[ -f "$dest/$name.npz" ]] && continue
      if ! ros2 run il_data navil-bag-to-dataset "$bag" "$dest/$name.npz" --outcome "$outcome" \
             --goal-source "$src" --lookahead "$LOOKAHEAD" > "$BAGS/logs/$name.final_$src.log" 2>&1; then
        echo "  [$name] no se pudo convertir ($src): ver $BAGS/logs/$name.final_$src.log"
      fi
    done
  done
  echo "  $(ls "$DATA_GOAL"/*.npz | wc -l) episodios en $DATA_GOAL, $(ls "$DATA_PLAN"/*.npz | wc -l) en $DATA_PLAN"
fi

echo "== 2/4 Control de calidad =="
mkdir -p "$OUT"
INSPECT --data "$DATA_GOAL" --report "$OUT/data_report_goal.json" | tail -n 12
INSPECT --data "$DATA_PLAN" --report "$OUT/data_report_plan.json" | tail -n 12

echo "== 3/4 Validación cruzada ($FOLDS particiones) =="
echo "-- objetivo final --"
CROSSVAL --data "$DATA_GOAL" --out "$OUT/objetivo_final" "${ARGS[@]}"
echo "-- subobjetivo sobre /plan (lookahead $LOOKAHEAD m) --"
CROSSVAL --data "$DATA_PLAN" --out "$OUT/subobjetivo_plan" "${ARGS[@]}" \
         --set "contract.goal_max_dist=$PLAN_GOAL_MAX_DIST"

echo "== 4/4 Tabla conjunta =="
CROSSVAL --merge "$OUT/objetivo_final" "$OUT/subobjetivo_plan" \
         --labels objetivo_final subobjetivo --out "$OUT"
echo "Resultados en $OUT: crossval_summary.csv, crossval.png y un best.pt por variante y partición"
