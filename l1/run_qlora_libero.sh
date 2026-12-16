#!/usr/bin/env bash
set -euo pipefail

ROOT="${SPAR_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV="${SPAR_VENV:-$ROOT/.venv}"
MODEL="${MODEL:-$ROOT/models/SPAR-9B-CPT}"
DATA="${DATA:-$ROOT/data/cosft_libero_jsonl/train_trunc18.jsonl}"
OUT="${OUT:-$ROOT/outputs/l1_qlora}"

cd "$ROOT"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
EXTRA_ARGS=()
if [[ -n "${RESUME_FROM:-}" ]]; then
  EXTRA_ARGS+=(--resume-from "$RESUME_FROM" --start-step "${START_STEP:-0}")
fi
"$VENV/bin/python" -m l1.train_qlora \
  --model "$MODEL" \
  --train-jsonl "$DATA" \
  --out-dir "$OUT" \
  --max-samples "${MAX_SAMPLES:-500}" \
  --max-steps "${MAX_STEPS:-150}" \
  --batch-size "${BATCH:-1}" \
  --grad-accum "${GRAD_ACCUM:-8}" \
  --max-length "${MAX_LEN:-16384}" \
  --lr "${LR:-1e-4}" \
  --lora-r "${LORA_R:-32}" \
  --lora-alpha "${LORA_ALPHA:-64}" \
  --loss-chunk "${LOSS_CHUNK:-1024}" \
  --save-every "${SAVE_EVERY:-50}" \
  "${EXTRA_ARGS[@]}"
