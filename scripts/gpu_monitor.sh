#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-gpu_monitor.csv}"
INTERVAL="${INTERVAL:-2}"

echo "timestamp,memory_used_mib,utilization_gpu_pct" > "$OUT"
while true; do
  nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader >> "$OUT"
  sleep "$INTERVAL"
done
