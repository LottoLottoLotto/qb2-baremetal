#!/usr/bin/env bash
# Experimental bare-metal launcher for DeepSeek-V4.1 on QuietBox 2.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKED_DIR="${TT_DS_PACKED_DIR:-${TTX_CACHE_DIR:-${HOME}/.cache/ttx/deepseek-v4.1-flash}}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8089}"
MODEL_NAME="deepseek-v4.1-flash"
EXTRA=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --packed-dir) PACKED_DIR="$2"; shift 2 ;;
    --packed-dir=*) PACKED_DIR="${1#*=}"; shift ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --model-name|--served-model-name|--model-id|--model) MODEL_NAME="$2"; shift 2 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

for cand in "${HERE}/runtime/ds-serve" "${HERE}/../../_out/ds-serve" "$(command -v ds-serve 2>/dev/null || true)"; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    exec "$cand" --packed-dir "$PACKED_DIR" --host "$HOST" --port "$PORT" --model-name "$MODEL_NAME" "${EXTRA[@]}"
  fi
done

if command -v ttmx >/dev/null 2>&1; then
  LIB="${HERE}/runtime/libds_regen.so"
  [[ -f "$LIB" ]] || LIB="${HERE}/../../_out/libds_regen.so"
  exec ttmx serve --backend baremetal --baremetal-lib "$LIB" --model-dir "$PACKED_DIR" \
    --host "$HOST" --port "$PORT" --served-model-name "$MODEL_NAME" --in-process --lock-mode emx "${EXTRA[@]}"
fi

echo "run.sh: neither ds-serve nor ttmx found on PATH; see PROVENANCE.json for build instructions." >&2
exit 1
