#!/usr/bin/env bash
# Arranca (o crea) el contenedor de la asignatura con este repositorio montado en
# /home/developer/ros2_ws y, si se pasan argumentos, los ejecuta dentro.
# Se ejecuta en el ordenador anfitrión (FUERA de Docker):
#
#   ./docker/lanzar_contenedor.sh                       # abre una terminal dentro
#   ./docker/lanzar_contenedor.sh ./ejecutar.sh         # resultados en un solo comando
#   ./docker/lanzar_contenedor.sh ./ejecutar.sh completo
#
# Orden de preferencia:
#   1. contenedor existente  $NOMBRE  (por defecto robotica_inteligente_grado)
#   2. imagen de la asignatura robotica_inteligente_grado:latest
#   3. imagen propia navil-ros2:jazzy, construida con docker/Dockerfile
set -euo pipefail

NOMBRE=${NOMBRE:-robotica_inteligente_grado}
IMAGEN=${IMAGEN:-robotica_inteligente_grado:latest}
IMAGEN_PROPIA=navil-ros2:jazzy
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS="$REPO/ros2_ws"

command -v docker >/dev/null || { echo "Docker no está instalado"; exit 1; }
command -v xhost >/dev/null && xhost +local:docker >/dev/null 2>&1 || true

if docker container inspect "$NOMBRE" >/dev/null 2>&1; then
  montado=$(docker container inspect -f \
    '{{range .Mounts}}{{if eq .Destination "/home/developer/ros2_ws"}}{{.Source}}{{end}}{{end}}' "$NOMBRE")
  if [[ "$montado" != "$WS" ]]; then
    echo "[aviso] El contenedor $NOMBRE monta '$montado' en ~/ros2_ws, no este repositorio ($WS)."
    echo "        Usa NOMBRE=navil ./docker/lanzar_contenedor.sh para crear uno nuevo con este repo."
  fi
  docker start "$NOMBRE" >/dev/null
else
  if ! docker image inspect "$IMAGEN" >/dev/null 2>&1; then
    echo "No existe la imagen $IMAGEN: se construye $IMAGEN_PROPIA con docker/Dockerfile (tarda un rato)"
    docker build -t "$IMAGEN_PROPIA" "$REPO/docker"
    IMAGEN=$IMAGEN_PROPIA
  fi
  GPU=()
  docker info 2>/dev/null | grep -qi nvidia && GPU=(--gpus all
      --env NVIDIA_VISIBLE_DEVICES=all --env NVIDIA_DRIVER_CAPABILITIES=all
      --env __NV_PRIME_RENDER_OFFLOAD=1 --env __GLX_VENDOR_LIBRARY_NAME=nvidia)
  DRI=(); [[ -e /dev/dri ]] && DRI=(--device /dev/dri)
  docker run -d --user developer \
    --network host --ipc host --pid host \
    --env DISPLAY="${DISPLAY:-:0}" --env QT_X11_NO_MITSHM=1 --env ROS_DOMAIN_ID=2 \
    --volume /tmp/.X11-unix:/tmp/.X11-unix:rw \
    --volume "$WS:/home/developer/ros2_ws:rw" \
    "${DRI[@]}" "${GPU[@]}" \
    --name "$NOMBRE" "$IMAGEN" sleep infinity >/dev/null
  echo "Contenedor $NOMBRE creado a partir de $IMAGEN"
fi

if (( $# )); then
  docker exec -it --user developer -w /home/developer/ros2_ws "$NOMBRE" bash -lc "$*"
else
  docker exec -it --user developer -w /home/developer/ros2_ws "$NOMBRE" bash
fi
