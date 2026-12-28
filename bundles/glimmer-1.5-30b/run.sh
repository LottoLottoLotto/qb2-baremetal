#!/usr/bin/env bash
# Experimental launcher for Muse-Glimmer-1.5-30B on QuietBox 2.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${TT_GLIMMER_DIR:-${TTX_CACHE_DIR:-${HOME}/.cache/ttx/glimmer-1.5-30b}}"
ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --model-dir=*) MODEL_DIR="${1#*=}"; shift ;;
    *) ARGS+=("$1"); shift ;;
  esac
done

for cand in "${HERE}/runtime/glimmer-serve" "${HERE}/../../_out/glimmer-serve" "$(command -v glimmer-serve 2>/dev/null || true)"; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    exec "$cand" --model-dir "$MODEL_DIR" "${ARGS[@]}"
  fi
done

echo "run.sh: glimmer-serve binary not installed yet; see PROVENANCE.json for experimental build status." >&2
exit 1
