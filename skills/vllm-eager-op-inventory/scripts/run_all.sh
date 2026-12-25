#!/usr/bin/env bash
# End-to-end driver for vLLM + vllm_metax eager operator inventory & env A/B.
#
# Required:
#   MODEL=/path/to/model OUT=/path/to/run_dir
# Optional:
#   PYTHON=python3              interpreter with vllm + vllm_metax installed
#   GPU=0                       CUDA_VISIBLE_DEVICES
#   PORT=8100                   baseline port
#   TP=1 GPU_MEM_UTIL=0.7 MAX_MODEL_LEN=4096
#   NUM_STEPS=4 PROMPT_REPS=80 DECODE_TOKENS=16
#   BASE_ENV="K=V K2=V2"        env overrides for baseline
#   VARIANT_ENV="K=V"           env overrides for variant (enables A/B diff)
#   VARIANT_PORT=8101
#   ENV_VAR=VLLM_METAX_...      env var to scan statically
#   SRC_ROOT=/path/to/vllm_metax
#   DEFAULTS_FILE=$SRC_ROOT/envs.py
#   SKIP_VARIANT=1
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHON=${PYTHON:-python3}
MODEL=${MODEL:?set MODEL}
OUT=${OUT:?set OUT}
GPU=${GPU:-0}
PORT=${PORT:-8100}
VARIANT_PORT=${VARIANT_PORT:-$((PORT + 1))}
TP=${TP:-1}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.7}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-4096}
NUM_STEPS=${NUM_STEPS:-4}
PROMPT_REPS=${PROMPT_REPS:-80}
DECODE_TOKENS=${DECODE_TOKENS:-16}
PARSE_RANK=${PARSE_RANK:-0}
BASE_ENV=${BASE_ENV:-}
VARIANT_ENV=${VARIANT_ENV:-}
SKIP_VARIANT=${SKIP_VARIANT:-0}
RANK_ARG=()
if [ -n "$PARSE_RANK" ]; then RANK_ARG=(--rank "$PARSE_RANK"); fi

mkdir -p "$OUT"
BASE_DIR="$OUT/base"
VAR_DIR="$OUT/variant"
rm -rf "$BASE_DIR" "$VAR_DIR"
mkdir -p "$BASE_DIR" "$VAR_DIR"

launch() {
  local dir=$1 port=$2 extra=$3
  local env_args=()
  for kv in $extra; do env_args+=(--env "$kv"); done
  "$PYTHON" "$HERE/launch_eager.py" --model-path "$MODEL" --gpu "$GPU" \
    --port "$port" --tp "$TP" --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-model-len "$MAX_MODEL_LEN" --out-dir "$dir" "${env_args[@]}" --wait 900
}

capture() {
  "$PYTHON" "$HERE/capture_eager.py" --base-url "http://127.0.0.1:$2" \
    --out-dir "$1/traces" --profile-id "$3" --mode both --num-steps "$NUM_STEPS" \
    --prompt-reps "$PROMPT_REPS" --decode-tokens "$DECODE_TOKENS" --wait-ready 60
}

echo "== baseline: $MODEL on GPU $GPU port $PORT =="
launch "$BASE_DIR" "$PORT" "$BASE_ENV"
trap '"$PYTHON" "$HERE/launch_eager.py" --out-dir "$BASE_DIR" --stop || true' EXIT
capture "$BASE_DIR" "$PORT" base
"$PYTHON" "$HERE/launch_eager.py" --out-dir "$BASE_DIR" --stop
trap - EXIT
sleep 5

"$PYTHON" "$HERE/parse_trace.py" --capture-meta "$BASE_DIR/traces/base.capture_meta.json" \
  "${RANK_ARG[@]}" --out-dir "$BASE_DIR/inventory"

DIFF_ARG=()
if [ "$SKIP_VARIANT" != "1" ] && [ -n "$VARIANT_ENV" ]; then
  echo "== variant: $VARIANT_ENV on port $VARIANT_PORT =="
  launch "$VAR_DIR" "$VARIANT_PORT" "$VARIANT_ENV"
  trap '"$PYTHON" "$HERE/launch_eager.py" --out-dir "$VAR_DIR" --stop || true' EXIT
  capture "$VAR_DIR" "$VARIANT_PORT" variant
  "$PYTHON" "$HERE/launch_eager.py" --out-dir "$VAR_DIR" --stop
  trap - EXIT
  "$PYTHON" "$HERE/parse_trace.py" --capture-meta "$VAR_DIR/traces/variant.capture_meta.json" \
    "${RANK_ARG[@]}" --out-dir "$VAR_DIR/inventory"
  "$PYTHON" "$HERE/diff_inventory.py" --baseline "$BASE_DIR/inventory/op_inventory.csv" \
    --variant "$VAR_DIR/inventory/op_inventory.csv" --level code --out "$OUT/diff"
  DIFF_ARG=(--diff "$OUT/diff/diff.json")
fi

ENV_ARG=()
if [ -n "${ENV_VAR:-}" ] && [ -n "${SRC_ROOT:-}" ]; then
  "$PYTHON" "$HERE/scan_env_gates.py" --env-var "$ENV_VAR" --source-root "$SRC_ROOT" \
    --defaults-file "${DEFAULTS_FILE:-}" --out "$OUT/env_gates"
  ENV_ARG=(--env-report "$OUT/env_gates/env_gates.json")
fi

"$PYTHON" "$HERE/make_report.py" --inventory "$BASE_DIR/inventory/op_inventory.json" \
  --categories "$BASE_DIR/inventory/category_summary.json" \
  "${DIFF_ARG[@]}" "${ENV_ARG[@]}" --title "vLLM-MetaX eager op inventory: $(basename "$MODEL")" \
  --out "$OUT/REPORT.md"
echo "done: $OUT/REPORT.md"
