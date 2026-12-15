#!/usr/bin/env bash
# =============================================================================
#  NavIL — demostración en directo con un solo comando (dentro del contenedor)
# =============================================================================
#
#   cd ~/ros2_ws && ./demo.sh [modo]
#
#   politica  (por defecto) Gazebo + mapa + AMCL + RViz; la red neuronal conduce
#             el TurtleBot 4 por la ruta, sin Nav2, y se muestran las métricas.
#   experto   la misma ruta conducida por Nav2, para comparar.
#   ligero    Sin Gazebo: la red conduce en el simulador ligero de il_control
#             (plan B si Gazebo falla).
#
# Los modos con Gazebo usan scripts/05_evaluacion_bucle_cerrado.sh, así que la
# demo arranca igual que la evaluación: el robot se coloca en el primer punto de
# la ruta y recorre el resto.
#
# Variables opcionales:
#   MODEL=ruta/best.pt       modelo (por defecto, la MLP final:
#                            models/ciclo4_rectas_giros/mlp/best.pt)
#   SCENARIO=pasillo_giro    ruta (pasillo_giro, no_visto, obstaculos...; en ligero:
#                            mock_circuito, mock_cruce)
#   REPS=1                   repeticiones de la ruta
#   RVIZ=0                   no abrir RViz
#
# Ctrl+C en cualquier momento cierra todo. Los logs y métricas quedan en
# resultados/demo/<fecha>_<modo>/.
# =============================================================================
set -uo pipefail

MODO=${1:-politica}
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$WS" || exit 1

case "$MODO" in
  politica|experto|ligero) ;;
  -h|--help|help) sed -n 2,28p "$0"; exit 0 ;;
  *) echo "Modo desconocido: $MODO (politica | experto | ligero)"; exit 2 ;;
esac

error() { printf '\033[1;31m[error]\033[0m %s\n' "$*"; }

MODEL=${MODEL:-models/ciclo4_rectas_giros/mlp/best.pt}
[[ "$MODEL" = /* ]] || MODEL="$WS/$MODEL"
[[ -f "$MODEL" ]] || { error "No existe el modelo $MODEL (indica MODEL=...)"; exit 1; }
REPS=${REPS:-1}
RES="$WS/resultados/demo/$(date +%Y%m%d_%H%M%S)_$MODO"

[[ -f /opt/ros/jazzy/setup.bash ]] || { error "No se encuentra ROS 2 Jazzy: ejecuta la demo dentro del contenedor"; exit 1; }
set +u; source /opt/ros/jazzy/setup.bash; set -u
if [[ ! -f install/setup.bash ]]; then
  echo "Compilando el workspace (solo la primera vez)"
  colcon build --symlink-install 2>&1 | tail -n 5
fi
set +u; source install/setup.bash; set -u
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-2}

if [[ "$MODO" == ligero ]]; then
  mkdir -p "$RES"
  echo "NavIL — demo ligera (sin Gazebo) con ${MODEL#"$WS"/}"
  ros2 launch il_control mock_test.launch.py runner:=true \
      scenario:="${SCENARIO:-mock_circuito}" repetitions:="$REPS" \
      policy_type:=il_policy model_path:="$MODEL" \
      output_dir:="$RES" run_tag:=politica_ligero
  exit $?
fi

# La CNN y la MLP entran por variables distintas según su arquitectura
controlador=nav2
if [[ "$MODO" == politica ]]; then
  controlador=$(python3 - "$MODEL" <<'EOF'
import sys
from il_policy.policy import ILPolicy
print('multimodal' if ILPolicy.load(sys.argv[1]).uses_image else 'mlp')
EOF
) || { error "No se ha podido cargar $MODEL"; exit 1; }
fi

echo "NavIL — demo '$MODO' ($controlador) — ruta ${SCENARIO:-pasillo_giro} × $REPS"
exec env SIM=1 START_MODE=teleport RVIZ="${RVIZ:-1}" REPS="$REPS" OUT="$RES" \
    ESCENARIOS="${SCENARIO:-pasillo_giro}" CONTROLADORES="$controlador" \
    MODELO_MLP="$MODEL" MODELO_MULTIMODAL="$MODEL" \
    ./scripts/05_evaluacion_bucle_cerrado.sh