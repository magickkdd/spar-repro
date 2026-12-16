#!/usr/bin/env bash
set -uo pipefail

ROOT="${SPAR_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV="${SPAR_VENV:-$ROOT/.venv}"
M="$ROOT/models/SPAR-9B-RL-LIBERO-Fast"
RUNLOG="$ROOT/l0_after_rl.log"

exec >> "$RUNLOG" 2>&1

echo "[$(date -Is)] waiting for RL download pid 2575952"
while kill -0 2575952 2>/dev/null; do
  sleep 60
done

echo "[$(date -Is)] download process exited"
want=$(curl -sSI --max-time 60 "https://hf-mirror.com/manyuan97/SPAR-9B-RL-LIBERO-Fast/resolve/main/model.safetensors" | tr -d '\r' | awk 'tolower($1)=="x-linked-size:"{print $2}')
got=$(stat -c %s "$M/model.safetensors" 2>/dev/null || echo 0)
echo "size=$got want=$want"
if [ -z "$want" ] || [ "$got" != "$want" ]; then
  echo "RL_SIZE_BAD"
  exit 1
fi

sha=$(sha256sum "$M/model.safetensors" | cut -d" " -f1)
echo "sha256=$sha"
if [ "$sha" != "c32cd0c48bedc1b59ffc67f556e1fe34144c8aa13d6066adee20011cd5782606" ]; then
  echo "RL_HASH_BAD"
  exit 1
fi

echo "RL_HASH_OK"
mkdir -p "$ROOT/eval_outputs"
bash "$ROOT/scripts/serve_l0.sh"

for _ in $(seq 1 360); do
  if curl -s --max-time 5 http://127.0.0.1:8000/v1/models | grep -q spar-9b; then
    echo "SERVER_READY"
    break
  fi
  sleep 5
done

if ! curl -s --max-time 5 http://127.0.0.1:8000/v1/models | grep -q spar-9b; then
  echo "SERVER_NOT_READY"
  exit 1
fi

nohup bash "$ROOT/scripts/gpu_monitor.sh" "$ROOT/eval_outputs/l0_smoke_gpu.csv" >/dev/null 2>&1 &
MON=$!

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH="$ROOT/libero_cfg"

PYTHON_BIN="$VENV/bin/python" \
MODEL_ENDPOINT=http://127.0.0.1:8000/v1 \
SERVED_NAME=spar-9b \
MODE=fast \
SUITES=libero_spatial \
TASK_IDS=0 \
TRIALS_PER_TASK=10 \
OUT_JSON="$ROOT/eval_outputs/l0_smoke.json" \
bash "$ROOT/spar-main/examples/eval/eval_libero.sh"

kill "$MON" 2>/dev/null || true
echo "SMOKE_DONE"

SMOKE_SR=$("$VENV/bin/python" -c "import json; print(json.load(open('$ROOT/eval_outputs/l0_smoke.json'))['overall_sr_pct'])")
echo "SMOKE_SR=$SMOKE_SR"
if "$VENV/bin/python" -c "import sys; sys.exit(0 if $SMOKE_SR >= 50 else 1)"; then
  nohup bash "$ROOT/scripts/gpu_monitor.sh" "$ROOT/eval_outputs/l0_full_gpu.csv" >/dev/null 2>&1 &
  MON=$!
  bash "$ROOT/scripts/eval_l0_chunked.sh"
  kill "$MON" 2>/dev/null || true
  "$VENV/bin/python" "$ROOT/scripts/agg_l0.py" "$ROOT/eval_outputs/l0" > "$ROOT/eval_outputs/l0_full_summary.txt"
  echo "FULL_EVAL_DONE"
else
  echo "SMOKE_LOW_SR_STOP"
fi
