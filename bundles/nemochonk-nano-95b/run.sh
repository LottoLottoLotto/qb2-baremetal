#!/usr/bin/env bash
# run.sh — tt-model-manager v6 bare-metal launcher for NemoChonk-Nano-95B-A7B-Preview on QuietBox 2
# Invoked directly (`bash ./run.sh`) or via `tt-model serve`:
#   bash "$HERE/run.sh" --port <PORT> [extra_args...]
#
# Zero Python, PyTorch, TT-Metal, SFPI, or Docker runtime dependencies are required.
# On first launch, upstream Hugging Face safetensors are converted once by native C++ `tt-lab convert`
# (~90 s for Performance Mode) into a persistent local `.ttq` cache (~13 s warm boot thereafter).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

WEIGHTS_REPO="${TT_NC_WEIGHTS_REPO:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
WEIGHTS_REV="${TT_MODEL_WEIGHTS_REVISION:-001e8a39c5a0559a4da5683056bcc5547f0a2a18}"
NCHIPS=4

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-20000}"
MODEL_ID="mistralai/NemoChonk-Nano-95B-A7B-Preview"
MODE="performance"
USERS="8"
MODEL_DIR=""
TTQ_CACHE_ARG=""
HF_DIR_ARG=""
TEKKEN_ARG=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      HOST="$2"; shift 2 ;;
    --host=*)
      HOST="${1#*=}"; shift ;;
    --port)
      PORT="$2"; shift 2 ;;
    --port=*)
      PORT="${1#*=}"; shift ;;
    --served-model-name|--model-id|--model)
      MODEL_ID="$2"; shift 2 ;;
    --served-model-name=*|--model-id=*|--model=*)
      MODEL_ID="${1#*=}"; shift ;;
    --model-dir)
      MODEL_DIR="$2"; shift 2 ;;
    --model-dir=*)
      MODEL_DIR="${1#*=}"; shift ;;
    --ttq-cache)
      TTQ_CACHE_ARG="$2"; shift 2 ;;
    --ttq-cache=*)
      TTQ_CACHE_ARG="${1#*=}"; shift ;;
    --hf-dir)
      HF_DIR_ARG="$2"; shift 2 ;;
    --hf-dir=*)
      HF_DIR_ARG="${1#*=}"; shift ;;
    --tekken)
      TEKKEN_ARG="$2"; shift 2 ;;
    --tekken=*)
      TEKKEN_ARG="${1#*=}"; shift ;;
    --accuracy-mode)
      MODE="accuracy"; shift ;;
    --mode)
      MODE="$2"; shift 2 ;;
    --mode=*)
      MODE="${1#*=}"; shift ;;
    --users|--max-batch)
      USERS="$2"; shift 2 ;;
    --users=*|--max-batch=*)
      USERS="${1#*=}"; shift ;;
    *)
      EXTRA_ARGS+=("$1"); shift ;;
  esac
done

case "$MODE" in
  perf|performance) MODE="performance" ;;
  accuracy) MODE="accuracy" ;;
  *)
    echo "run.sh: error: invalid --mode '$MODE' (expected 'performance' or 'accuracy')" >&2
    exit 2
    ;;
esac

# Bridge TT_VISIBLE_DEVICES (tt-model / scheduler convention) -> TT_LAB_DEVICES
if [[ -n "${TT_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -ra _GRANT <<< "$TT_VISIBLE_DEVICES"
  if (( ${#_GRANT[@]} < NCHIPS )); then
    echo "run.sh: this model needs $NCHIPS chip(s) but TT_VISIBLE_DEVICES grants ${#_GRANT[@]} ($TT_VISIBLE_DEVICES)" >&2
    exit 1
  fi
  if [[ -z "${TT_LAB_DEVICES:-}" ]]; then
    export TT_LAB_DEVICES="${TT_VISIBLE_DEVICES}"
  fi
fi

REPO_DIR_NAME="models--${WEIGHTS_REPO//\//--}"
XDG_CACHE_BASE="${XDG_CACHE_HOME:-${HOME:-/tmp}/.cache}"
DEFAULT_TTQ_CACHE="${TT_NC_TTQ_CACHE:-${XDG_CACHE_BASE}/tt-model/nemochonk-nano-95b-a7b-preview/${WEIGHTS_REV}}"

if [[ -n "$MODEL_DIR" ]]; then
  TTQ_DIR="$MODEL_DIR"
elif [[ -n "$TTQ_CACHE_ARG" ]]; then
  TTQ_DIR="$TTQ_CACHE_ARG"
else
  TTQ_DIR="$DEFAULT_TTQ_CACHE"
fi

find_hf_snapshot() {
  if [[ -n "$HF_DIR_ARG" ]]; then
    if [[ -f "${HF_DIR_ARG}/tekken.json" ]]; then
      echo "$HF_DIR_ARG"
      return 0
    fi
    return 1
  fi
  if [[ -n "${TT_NC_HF_DIR:-}" && -f "${TT_NC_HF_DIR}/tekken.json" ]]; then
    echo "${TT_NC_HF_DIR}"
    return 0
  fi

  local hub_dirs=()
  [[ -n "${HF_HUB_CACHE:-}" ]] && hub_dirs+=("$HF_HUB_CACHE")
  [[ -n "${HF_HOME:-}" ]] && hub_dirs+=("${HF_HOME}/hub")
  [[ -d "${HERE}/.hf/hub" ]] && hub_dirs+=("${HERE}/.hf/hub")
  hub_dirs+=("${XDG_CACHE_BASE}/huggingface/hub")
  [[ -d "/hf/hub" ]] && hub_dirs+=("/hf/hub")

  local hub model_root rev cand
  for hub in ${hub_dirs[@]+"${hub_dirs[@]}"}; do
    model_root="${hub}/${REPO_DIR_NAME}"
    if [[ -n "$WEIGHTS_REV" && "$WEIGHTS_REV" != "main" && -f "${model_root}/snapshots/${WEIGHTS_REV}/tekken.json" ]]; then
      echo "${model_root}/snapshots/${WEIGHTS_REV}"
      return 0
    fi
    if [[ -f "${model_root}/refs/main" ]]; then
      rev="$(tr -d '\r\n' < "${model_root}/refs/main")"
      if [[ -f "${model_root}/snapshots/${rev}/tekken.json" ]]; then
        echo "${model_root}/snapshots/${rev}"
        return 0
      fi
    fi
    if [[ -d "${model_root}/snapshots" ]]; then
      cand="$(ls -1dt "${model_root}/snapshots/"* 2>/dev/null | head -n 1 || true)"
      if [[ -n "$cand" && -f "${cand}/tekken.json" ]]; then
        echo "$cand"
        return 0
      fi
    fi
  done
  return 1
}

HF_SNAPSHOT="$(find_hf_snapshot || true)"

if [[ -n "$TEKKEN_ARG" ]]; then
  TEKKEN_PATH="$TEKKEN_ARG"
elif [[ -n "$HF_SNAPSHOT" && -f "${HF_SNAPSHOT}/tekken.json" ]]; then
  TEKKEN_PATH="${HF_SNAPSHOT}/tekken.json"
elif [[ -f "${TTQ_DIR}/tekken.json" ]]; then
  TEKKEN_PATH="${TTQ_DIR}/tekken.json"
else
  DEFAULT_HUB="${HF_HUB_CACHE:-${HF_HOME:+${HF_HOME}/hub}}"
  if [[ -z "$DEFAULT_HUB" && -d "${HERE}/.hf/hub" ]]; then
    DEFAULT_HUB="${HERE}/.hf/hub"
  fi
  DEFAULT_HUB="${DEFAULT_HUB:-${XDG_CACHE_BASE}/huggingface/hub}"
  TEKKEN_PATH="${DEFAULT_HUB}/${REPO_DIR_NAME}/snapshots/${WEIGHTS_REV}/tekken.json"
fi

# Dry-run support for `tt-model serve --print`
if [[ "${TT_MODEL_PRINT:-0}" == "1" ]]; then
  echo "TT_NC_WEIGHTS_REPO=${WEIGHTS_REPO} TT_MODEL_WEIGHTS_REVISION=${WEIGHTS_REV} TT_NC_TTQ_CACHE=${TTQ_DIR}"
  CMD=(
    "$HERE/runtime/ld-linux-x86-64.so.2" --library-path "$HERE/runtime"
    "$HERE/runtime/tt-lab" nc-serve
    --model-dir "${TTQ_DIR}"
    --tekken "${TEKKEN_PATH}"
    --served-model-name "${MODEL_ID}"
    --mode "${MODE}"
    --users "${USERS}"
    --host "${HOST}"
    --port "${PORT}"
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  )
  printf '%q ' "${CMD[@]}"
  echo
  exit 0
fi

# Required `.ttq` archives and conversion specs for selected mode
if [[ "$MODE" == "accuracy" ]]; then
  REQ_FILES=(
    "nemochonk-nano-bfp8.ttq"
    "nemochonk-nano-mtp-bfp8.ttq"
    "nemochonk-nano-vision-bfp8.ttq"
  )
  REQ_GIB=(96 4 2)
  REQ_ARGS=(
    "--preset tier3"
    "--mtp --expert-fmt bfp8 --dense-fmt bfp8"
    "--vision"
  )
else
  REQ_FILES=(
    "nemochonk-nano-tier1b.ttq"
    "nemochonk-nano-mtp-expbfp4.ttq"
    "nemochonk-nano-lmh-bfp4.ttq"
    "nemochonk-nano-vision-bfp8.ttq"
  )
  REQ_GIB=(54 2 1 2)
  REQ_ARGS=(
    "--preset tier1b"
    "--mtp --expert-fmt bfp4 --dense-fmt bfp8"
    "--draft-lmhead --lmhead-fmt bfp4"
    "--vision"
  )
fi

MISSING_COUNT=0
NEED_GIB=0
for idx in "${!REQ_FILES[@]}"; do
  if [[ ! -f "${TTQ_DIR}/${REQ_FILES[$idx]}" ]]; then
    MISSING_COUNT=$((MISSING_COUNT + 1))
    NEED_GIB=$((NEED_GIB + REQ_GIB[$idx]))
  fi
done

if (( MISSING_COUNT > 0 )); then
  if [[ -z "$HF_SNAPSHOT" || ! -f "${HF_SNAPSHOT}/consolidated.safetensors.index.json" ]]; then
    echo "run.sh: error: missing ${MISSING_COUNT} .ttq archive(s) in '${TTQ_DIR}' and upstream HF snapshot not found." >&2
    echo "hint:  run \`tt-model pull <bundle-repo> --with-weights\` first, or pass --hf-dir <HF_SNAPSHOT> or --model-dir <PRECONVERTED_TTQ_DIR>." >&2
    exit 1
  fi

  mkdir -p "${TTQ_DIR}"

  # Pre-conversion free-space check (require needed GiB + 2 GiB safety margin)
  AVAIL_KIB="$(df -Pk "${TTQ_DIR}" | awk 'NR==2 {print $4}')"
  REQ_KIB=$(( (NEED_GIB + 2) * 1024 * 1024 ))
  if [[ -n "$AVAIL_KIB" ]] && (( AVAIL_KIB < REQ_KIB )); then
    AVAIL_GIB=$(( AVAIL_KIB / 1024 / 1024 ))
    echo "run.sh: error: insufficient disk space in '${TTQ_DIR}' (${AVAIL_GIB} GiB free, need >= $((NEED_GIB + 2)) GiB for ${MODE} mode .ttq cache)." >&2
    echo "hint:  point --ttq-cache / TT_NC_TTQ_CACHE to a volume with enough free space." >&2
    exit 1
  fi

  TOTAL_STEPS="${#REQ_FILES[@]}"
  echo "run.sh: first-boot native C++ weight conversion (${MODE} mode, ${MISSING_COUNT}/${TOTAL_STEPS} file(s)) -> ${TTQ_DIR}" >&2
  echo "run.sh: source HF snapshot = ${HF_SNAPSHOT}" >&2

  convert_one() {
    local step="$1"
    local total="$2"
    local fname="$3"
    local cargs="$4"
    local dest="${TTQ_DIR}/${fname}"
    local part="${dest}.part.$$"
    local lock="${TTQ_DIR}/.${fname}.lock"

    _do_conv() {
      if [[ -f "$dest" ]]; then
        echo "run.sh: [${step}/${total}] ${fname} already cached" >&2
        return 0
      fi
      echo "run.sh: [${step}/${total}] converting ${fname} ..." >&2
      rm -f "$part"
      # shellcheck disable=SC2086
      if ! "$HERE/runtime/ld-linux-x86-64.so.2" --library-path "$HERE/runtime" \
           "$HERE/runtime/tt-lab" convert --hf-dir "${HF_SNAPSHOT}" -o "${part}" ${cargs} >&2; then
        rm -f "$part"
        return 1
      fi
      mv -f "$part" "$dest"
      echo "run.sh: [${step}/${total}] ${fname} ready" >&2
    }

    if command -v flock >/dev/null 2>&1; then
      (
        flock -x 9
        _do_conv
      ) 9>"$lock"
    else
      _do_conv
    fi
  }

  for idx in "${!REQ_FILES[@]}"; do
    step=$((idx + 1))
    if [[ -f "${TTQ_DIR}/${REQ_FILES[$idx]}" ]]; then
      echo "run.sh: [${step}/${TOTAL_STEPS}] ${REQ_FILES[$idx]} already cached" >&2
    else
      convert_one "$step" "$TOTAL_STEPS" "${REQ_FILES[$idx]}" "${REQ_ARGS[$idx]}"
    fi
  done
fi

if [[ ! -f "${TEKKEN_PATH}" ]]; then
  echo "run.sh: error: tekken.json not found at '${TEKKEN_PATH}'" >&2
  echo "hint:  pass --hf-dir <HF_SNAPSHOT> or --tekken <PATH/TO/tekken.json>" >&2
  exit 1
fi

echo "run.sh: ttq_dir=${TTQ_DIR} mode=${MODE} users=${USERS}" >&2
echo "run.sh: tekken=${TEKKEN_PATH}" >&2
echo "run.sh: serving ${MODEL_ID} on http://${HOST}:${PORT}" >&2
exec "$HERE/runtime/ld-linux-x86-64.so.2" --library-path "$HERE/runtime" \
  "$HERE/runtime/tt-lab" nc-serve \
  --model-dir "${TTQ_DIR}" \
  --tekken "${TEKKEN_PATH}" \
  --served-model-name "${MODEL_ID}" \
  --mode "${MODE}" \
  --users "${USERS}" \
  --host "${HOST}" \
  --port "${PORT}" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
