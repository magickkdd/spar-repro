#!/usr/bin/env bash
set -uo pipefail

ROOT="${SPAR_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV="${SPAR_VENV:-$ROOT/.venv}"

while kill -0 2944933 2>/dev/null; do
  sleep 60
done

sleep 5
"$VENV/bin/python" "$ROOT/scripts/agg_l0.py" "$ROOT/eval_outputs/l0" > "$ROOT/eval_outputs/l0_full_summary.txt"
kill 2944932 2>/dev/null || true
echo FULL_EVAL_WATCHER_DONE
