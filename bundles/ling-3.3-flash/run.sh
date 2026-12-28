#!/usr/bin/env bash
# Experimental bare-metal launcher for inclusionAI/Ling-3.3-flash on QuietBox 2.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKED_DIR="${TT_LING_PACKED_DIR:-${TTX_CACHE_DIR:-${HOME}/.cache/ttx/ling-3.3-flash}}"
PREPARE_ONLY=0
ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prepare-only) PREPARE_ONLY=1; shift ;;
    --packed-dir) PACKED_DIR="$2"; shift 2 ;;
    --packed-dir=*) PACKED_DIR="${1#*=}"; shift ;;
    *) ARGS+=("$1"); shift ;;
  esac
done

BIN="${TT_LING_SERVE_BIN:-}"
if [[ -z "$BIN" ]]; then
  for cand in "${HERE}/runtime/ling-serve" "${HERE}/../../_out/ling-serve" "$(command -v ling-serve 2>/dev/null || true)"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      BIN="$cand"
      break
    fi
  done
fi

if (( PREPARE_ONLY )); then
  PACKER="${HERE}/runtime/ling-pack-stream"
  [[ -x "$PACKER" ]] || PACKER="${HERE}/../../_out/ling-pack-stream"
  if [[ ! -x "$PACKER" ]]; then
    echo "run.sh: ling-pack-stream not found (build via 'python3 make.py _out/ling-pack-stream')" >&2
    exit 1
  fi
  mkdir -p "$PACKED_DIR"
  exec "$PACKER" --out-dir "$PACKED_DIR" --max-shards 53 --threads 8 --min-free-gib 120
fi

if [[ -z "$BIN" || ! -x "$BIN" ]]; then
  echo "run.sh: ling-serve binary not found (build via 'python3 make.py _out/ling-serve')" >&2
  exit 1
fi

exec "$BIN" --packed-dir "$PACKED_DIR" "${ARGS[@]}"
