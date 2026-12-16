#!/usr/bin/env bash
set -euo pipefail

ROOT="${SPAR_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV="${SPAR_VENV:-$ROOT/.venv}"
ARM="${1:?usage: eval_l1_compare.sh cpt|qlora}"
PORT="${PORT:-8003}"

case "$ARM" in
  cpt)
    MODEL_PATH="${MODEL_PATH:-$ROOT/models/SPAR-9B-CPT}"
    OUT_DIR="${OUT_DIR:-$ROOT/eval_outputs/l1_compare/cpt}"
    ;;
  qlora)
    MODEL_PATH="${MODEL_PATH:-$ROOT/models/SPAR-9B-CPT-QLoRA-Merged}"
    OUT_DIR="${OUT_DIR:-$ROOT/eval_outputs/l1_compare/qlora}"
    ;;
  *)
    echo "usage: $0 cpt|qlora" >&2
    exit 2
    ;;
esac

mkdir -p "$OUT_DIR" "$ROOT/eval_outputs/l1_compare" "$ROOT/logs"
SERVER_LOG="$ROOT/logs/hf_server_${ARM}.log"
EVAL_LOG="$ROOT/logs/eval_l1_compare_${ARM}.log"
GPU_CSV="$ROOT/eval_outputs/l1_compare/gpu_${ARM}.csv"

if curl -fsS "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
  echo "port $PORT already has a server; stop it first" >&2
  exit 1
fi

SPAR_MODEL_PATH="$MODEL_PATH" SPAR_PORT="$PORT" \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1 \
  nohup "$VENV/bin/python" "$ROOT/scripts/hf_openai_server.py" > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
MON_PID=""
cleanup() {
  if [[ -n "$MON_PID" ]]; then kill "$MON_PID" 2>/dev/null || true; fi
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

READY=0
for _ in $(seq 1 180); do
  if curl -fsS "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    READY=1
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "server exited before ready" >&2
    tail -80 "$SERVER_LOG" >&2 || true
    exit 1
  fi
  sleep 2
done
if [[ "$READY" != "1" ]]; then
  echo "server not ready on port $PORT" >&2
  tail -80 "$SERVER_LOG" >&2 || true
  exit 1
fi

nohup bash "$ROOT/scripts/gpu_monitor.sh" "$GPU_CSV" >/dev/null 2>&1 &
MON_PID=$!

OUT_DIR="$OUT_DIR" MODEL_ENDPOINT="http://127.0.0.1:${PORT}/v1" \
  SUITES="libero_spatial libero_object libero_goal libero_10" \
  TASK_IDS="0 4 6" TRIALS_PER_TASK=10 \
  bash "$ROOT/scripts/eval_l0_trend.sh" > "$EVAL_LOG" 2>&1

echo "ARM_DONE=$ARM OUT=$OUT_DIR"
