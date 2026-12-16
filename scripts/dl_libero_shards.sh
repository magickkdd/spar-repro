#!/usr/bin/env bash
ROOT="${SPAR_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
D="$ROOT/data/cosft_libero/data/libero"
BASE="https://hf-mirror.com/datasets/manyuan97/SPAR-CoSFT-Sim/resolve/main/data/libero"

mkdir -p "$D"
for i in 00000 00001 00002; do
  f="train-${i}-of-00030.parquet"
  echo "[get] $f"
  aria2c -c -x 4 -s 4 -k 4M --min-split-size=8M --file-allocation=none \
    --timeout=180 --connect-timeout=30 --retry-wait=10 --max-tries=20 \
    --console-log-level=warn --summary-interval=0 -d "$D" -o "$f" "$BASE/$f" >/dev/null 2>&1
  echo "[rc=$?] $f size=$(stat -c %s "$D/$f" 2>/dev/null || echo 0)"
done

.venv/bin/python - "$D" <<'PY'
import sys
from pathlib import Path
import pyarrow.parquet as pq
d = Path(sys.argv[1])
for p in sorted(d.glob("*.parquet")):
    f = pq.ParquetFile(p)
    print(p.name, f.metadata.num_rows, "rows", f.metadata.num_row_groups, "row_groups")
print("SHARDS_OK")
PY
