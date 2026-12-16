#!/usr/bin/env python3
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

OFFICIAL = {
    "libero_spatial": 99.6,
    "libero_object": 100.0,
    "libero_goal": 99.8,
    "libero_10": 98.6,
}


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "eval_outputs/l0_trend")
    episodes = []
    for p in sorted(root.glob("*.json")):
        episodes.extend(json.loads(p.read_text()).get("episodes", []))

    grouped = defaultdict(list)
    for ep in episodes:
        grouped[ep["suite"]].append(ep)

    print("| Suite | Success | SR | Official | vs 官方 |")
    print("| --- | ---: | ---: | ---: | ---: |")
    total_ok = 0
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        eps = grouped.get(suite, [])
        if not eps:
            print(f"| {suite} | - | - | {OFFICIAL[suite]:.1f}% | - |")
            continue
        ok = sum(1 for e in eps if e["success"])
        total_ok += ok
        sr = 100.0 * ok / len(eps)
        print(f"| {suite} | {ok}/{len(eps)} | {sr:.1f}% | {OFFICIAL[suite]:.1f}% | {sr - OFFICIAL[suite]:+.1f} pp |")

    if episodes:
        sr = 100.0 * total_ok / len(episodes)
        print(f"| **Overall** | {total_ok}/{len(episodes)} | **{sr:.2f}%** | 99.5% | {sr - 99.5:+.2f} pp |")

    lats = [x for e in episodes for x in e.get("turn_latencies_ms", [])]
    if lats:
        arr = np.asarray(lats, dtype=np.float64)
        print(
            f"\nLatency: n={len(arr)} p50={np.percentile(arr,50):.1f}ms "
            f"p95={np.percentile(arr,95):.1f}ms mean={arr.mean():.1f}ms"
        )

    gpu = root.parent / "l0_trend_gpu.csv"
    if gpu.is_file():
        vals = []
        with gpu.open() as fh:
            for row in csv.DictReader(fh):
                try:
                    vals.append(int(row["memory_used_mib"].split()[0]))
                except Exception:
                    pass
        if vals:
            print(f"GPU peak: {max(vals)} MiB")


if __name__ == "__main__":
    main()
