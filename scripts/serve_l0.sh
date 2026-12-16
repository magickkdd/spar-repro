#!/usr/bin/env bash
set -euo pipefail

ROOT="${SPAR_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV="${SPAR_VENV:-$ROOT/.venv}"
MODEL="${MODEL:-$ROOT/models/SPAR-9B-RL-LIBERO-Fast}"
PORT="${PORT:-8000}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.95}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-24576}"
LOG="${LOG:-$ROOT/logs/vllm_l0.log}"

mkdir -p "$(dirname "$LOG")"
export PYTHONPATH="$ROOT/spar-main${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MUJOCO_GL=egl

nohup "$VENV/bin/vllm" serve "$MODEL" \
  --served-model-name spar-9b \
  --host 127.0.0.1 \
  --port "$PORT" \
  --dtype bfloat16 \
  --enable-prefix-caching \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --max-num-seqs 8 \
  --mm-processor-cache-gb 2 \
  --limit-mm-per-prompt '{"image": 96}' \
  --trust-remote-code \
  > "$LOG" 2>&1 < /dev/null &

echo "vllm pid=$! log=$LOG"
