#!/usr/bin/env bash
set -euo pipefail

# Start the Glimmer-TT OpenAI-compatible server on 127.0.0.1:8000 via the pinned tt-metal image.
PORT="${GLIMMER_PORT:-8000}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"  # the server runs the code this script lies in
CNAME="${GLIMMER_CONTAINER_NAME:-glimmer_openai_server}"
IMAGE="ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64@sha256:955f52308b34ee907d8f1446d5299769bf9e2d470490565efc5319c0bb141ebe"
MGD="/home/container_app_user/tt-metal/tt_metal/fabric/mesh_graph_descriptors/p300_x2_mesh_graph_descriptor.textproto"
PY="/home/container_app_user/tt-metal/python_env/bin/python3"
OVERLAY_ENABLED="${GLIMMER_TTNN_OVERLAY:-0}"
OVERLAY_SO="/home/ttuser/work/glimmer-tt/overlay/lib/_ttnncpp.so"
OVERLAY_ARGS=()
if [ "$OVERLAY_ENABLED" = "1" ]; then
  if [ ! -f "$OVERLAY_SO" ]; then
    echo "ABORT: GLIMMER_TTNN_OVERLAY=1 requested but $OVERLAY_SO not found"
    exit 92
  fi
  KCACHE_DIR="/home/ttuser/work/scratch/tt_metal_cache_overlay"
  OVERLAY_ARGS=(--volume="${OVERLAY_SO}:/home/container_app_user/tt-metal/build/lib/_ttnncpp.so:ro" -e "GLIMMER_TTNN_BINARY=overlay:$(sha256sum "$OVERLAY_SO" | awk '{print substr($1,1,12)}')")
  TTNN_BIN_DESC="overlay($(sha256sum "$OVERLAY_SO" | awk '{print substr($1,1,12)}'))"
else
  KCACHE_DIR="${GLIMMER_KERNEL_CACHE:-/home/ttuser/work/scratch/tt_metal_cache}"
  OVERLAY_ARGS=(-e "GLIMMER_TTNN_BINARY=stock")
  TTNN_BIN_DESC="stock"
fi
mkdir -p "$KCACHE_DIR"

# 1. Confirm all 4 Tenstorrent pids files are empty
for i in 0 1 2 3; do
  if [ -s "/proc/driver/tenstorrent/$i/pids" ]; then
    echo "ABORT: /proc/driver/tenstorrent/$i/pids is non-empty:"
    cat "/proc/driver/tenstorrent/$i/pids"
    exit 90
  fi
done

# Remove any stopped previous container of the same name
if docker ps -a --format '{{.Names}}' | grep -qx "$CNAME"; then
  if docker ps --format '{{.Names}}' | grep -qx "$CNAME"; then
    echo "ABORT: container $CNAME is already running."
    exit 91
  fi
  docker rm "$CNAME" >/dev/null
fi

CID=$(docker run -d --name "$CNAME" \
  -p "127.0.0.1:${PORT}:8000" \
  --device=/dev/tenstorrent:/dev/tenstorrent \
  --volume=/dev/hugepages-1G:/dev/hugepages-1G \
  --volume="${ROOT}:/workspace/glimmer-tt" \
  --volume=/home/ttuser/work/models:/models:ro \
  --volume=/home/ttuser/work/scratch:/scratch \
  --volume="${KCACHE_DIR}:/home/container_app_user/.cache/tt-metal-cache" \
  "${OVERLAY_ARGS[@]}" \
  --ipc=host \
  -e ARCH_NAME=blackhole \
  -e TT_MESH_GRAPH_DESC_PATH="$MGD" \
  -e PYTHONPATH="/home/container_app_user/tt-metal:/workspace/glimmer-tt" \
  -e TT_METAL_OPERATION_TIMEOUT_SECONDS=30 \
  -e GLIMMER_WEIGHTS="${GLIMMER_WEIGHTS:-original}" \
  -e GLIMMER_MAX_SEQ_LEN="${GLIMMER_MAX_SEQ_LEN:-4096}" \
  -e GLIMMER_DFLASH_CTX_SLOTS="${GLIMMER_DFLASH_CTX_SLOTS:-2048}" \
  --entrypoint "$PY" \
  "$IMAGE" \
  -m uvicorn server.app:app --host 0.0.0.0 --port 8000 --log-level info)

echo "Started $CNAME ($CID) bound to 127.0.0.1:${PORT}. Waiting for /health..."
for _ in $(seq 1 300); do
  if ! docker ps --format '{{.Names}}' | grep -qx "$CNAME"; then
    echo "ERROR: container $CNAME exited during startup:"
    docker logs --tail 40 "$CNAME"
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${PORT}/health" | grep -q '"status":"ok"'; then
    echo "READY: $(curl -sf "http://127.0.0.1:${PORT}/health")"
    exit 0
  fi
  sleep 1
done
echo "TIMEOUT waiting for /health"
exit 2
