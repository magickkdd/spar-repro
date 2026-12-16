#!/usr/bin/env bash
set -uo pipefail

ROOT="${SPAR_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV="${SPAR_VENV:-$ROOT/.venv}"
EVAL_PID="${1:?eval pid required}"
MON_PID="${2:-}"

while kill -0 "$EVAL_PID" 2>/dev/null; do
  sleep 60
done

sleep 5
"$VENV/bin/python" "$ROOT/scripts/agg_l0.py" "$ROOT/eval_outputs/l0_trend" > "$ROOT/eval_outputs/l0_trend_summary.txt"
if [ -n "$MON_PID" ]; then kill "$MON_PID" 2>/dev/null || true; fi
echo L0_TREND_WATCHER_DONE
