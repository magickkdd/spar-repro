#!/usr/bin/env python3
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> None:
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "eval_outputs/l0")
    files = sorted(out_dir.glob("*.json"))
    episodes = []
    for p in files:
        data = json.loads(p.read_text())
        episodes.extend(data.get("episodes", []))

    grouped = defaultdict(list)
    for ep in episodes:
        grouped[ep["suite"]].append(ep)

    print(f"files={len(files)} episodes={len(episodes)}")
    total_succ = 0
    for suite, eps in sorted(grouped.items()):
        succ = sum(1 for e in eps if e["success"])
        total_succ += succ
        print(f"{suite:16s} {succ:4d}/{len(eps):4d} = {100.0*succ/len(eps):5.2f}%")

    if episodes:
        print(f"{'overall':16s} {total_succ:4d}/{len(episodes):4d} = {100.0*total_succ/len(episodes):5.2f}%")

    lats = [x for e in episodes for x in e.get("turn_latencies_ms", [])]
    if lats:
        arr = np.asarray(lats, dtype=np.float64)
        print(
            f"turn_latency_ms n={len(arr)} p50={np.percentile(arr,50):.1f} "
            f"p95={np.percentile(arr,95):.1f} mean={arr.mean():.1f}"
        )


if __name__ == "__main__":
    main()
