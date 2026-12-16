#!/usr/bin/env bash
set -euo pipefail

ROOT="${SPAR_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV="${SPAR_VENV:-$ROOT/.venv}"
OUT_DIR="${OUT_DIR:-$ROOT/eval_outputs/l0_trend}"
ENDPOINT="${MODEL_ENDPOINT:-http://127.0.0.1:8003/v1}"
SUITES="${SUITES:-libero_spatial libero_object libero_goal libero_10}"
TASKS="${TASK_IDS:-0 1 2 3 4 5 6 7 8 9}"
TRIALS="${TRIALS_PER_TASK:-10}"

mkdir -p "$OUT_DIR"
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export LIBGL_ALWAYS_SOFTWARE=1
export GALLIUM_DRIVER=llvmpipe
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$ROOT/libero_cfg}"

for suite in $SUITES; do
  for task in $TASKS; do
    out="$OUT_DIR/${suite}_t${task}.json"
    if [ -s "$out" ]; then
      echo "[skip] $out"
      continue
    fi
    echo "[run ] $suite task=$task trials=$TRIALS"
    EXTRA_ARGS=()
    if [ "$suite" = "libero_10" ]; then
      EXTRA_ARGS+=(--compact-window 6 --compact-stride 8)
    fi
    PYTHON_BIN="$VENV/bin/python" \
    MODEL_ENDPOINT="$ENDPOINT" \
    SERVED_NAME=spar-hf \
    MODE=fast \
    SUITES="$suite" \
    TASK_IDS="$task" \
    TRIALS_PER_TASK="$TRIALS" \
    MAX_TURNS=60 \
    OUT_JSON="$out" \
    bash "$ROOT/spar-main/examples/eval/eval_libero.sh" --no-uuid-image-cache "${EXTRA_ARGS[@]}"
  done
done
