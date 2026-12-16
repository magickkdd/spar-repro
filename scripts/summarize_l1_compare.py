#!/usr/bin/env python3
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
TASKS = [0, 4, 6]


def load_arm(root: Path) -> list[dict]:
    missing = [
        str(root / f"{suite}_t{task}.json")
        for suite in SUITES
        for task in TASKS
        if not (root / f"{suite}_t{task}.json").is_file()
    ]
    if missing:
        raise FileNotFoundError("missing shards: " + ", ".join(missing))
    episodes = []
    for suite in SUITES:
        for task in TASKS:
            path = root / f"{suite}_t{task}.json"
            data = json.loads(path.read_text())
            episodes.extend(data.get("episodes", []))
    return episodes


def key(episode: dict) -> tuple[str, int, int]:
    return (episode["suite"], int(episode["task_id"]), int(episode["trial_id"]))


def mcnemar_exact(b_wins: int, a_wins: int) -> float:
    n = b_wins + a_wins
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b_wins, a_wins) + 1))
    return min(1.0, 2.0 * tail / (2.0**n))


def bootstrap_ci(a: np.ndarray, b: np.ndarray, reps: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    diffs = (b - a).astype(np.float64)
    indices = rng.integers(0, len(diffs), size=(reps, len(diffs)))
    samples = diffs[indices].mean(axis=1) * 100.0
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(low), float(high)


def latency_stats(episodes: list[dict]) -> tuple[float | None, float | None, int]:
    values = [
        float(value)
        for episode in episodes
        for value in episode.get("turn_latencies_ms", [])
    ]
    if not values:
        return None, None, 0
    arr = np.asarray(values, dtype=np.float64)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95)), len(values)


def parse_stats(episodes: list[dict]) -> dict:
    total_turns = sum(int(episode.get("num_turns", 0)) for episode in episodes)
    parse_turns = sum(int(episode.get("parse_ok_turns", 0)) for episode in episodes)
    episodes_ok = sum(
        1
        for episode in episodes
        if int(episode.get("parse_ok_turns", 0)) == int(episode.get("num_turns", 0))
    )
    return {
        "turn_rate_pct": 100.0 * parse_turns / total_turns if total_turns else 100.0,
        "episode_rate_pct": 100.0 * episodes_ok / len(episodes) if episodes else 0.0,
        "parse_turns": parse_turns,
        "total_turns": total_turns,
    }


def gpu_peak(path: str | None) -> int | None:
    if not path or not Path(path).is_file():
        return None
    values = []
    with Path(path).open() as handle:
        for row in csv.DictReader(handle):
            try:
                values.append(int(row["memory_used_mib"].split()[0]))
            except Exception:
                pass
    return max(values) if values else None


def fmt(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpt-dir", required=True)
    parser.add_argument("--qlora-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--gpu-cpt", default=None)
    parser.add_argument("--gpu-qlora", default=None)
    args = parser.parse_args()

    cpt_eps = load_arm(Path(args.cpt_dir))
    qlora_eps = load_arm(Path(args.qlora_dir))
    cpt_map = {key(episode): episode for episode in cpt_eps}
    qlora_map = {key(episode): episode for episode in qlora_eps}
    if len(cpt_map) != 120 or len(qlora_map) != 120:
        raise ValueError(f"expected 120 unique episodes per arm, got cpt={len(cpt_map)} qlora={len(qlora_map)}")
    if set(cpt_map) != set(qlora_map):
        raise ValueError("paired keys do not match between arms")

    keys = sorted(cpt_map)
    a = np.asarray([int(cpt_map[k]["success"]) for k in keys], dtype=np.int64)
    b = np.asarray([int(qlora_map[k]["success"]) for k in keys], dtype=np.int64)
    n = len(keys)
    a_sr = 100.0 * a.mean()
    b_sr = 100.0 * b.mean()
    diff = b_sr - a_sr
    b_wins = int(((b == 1) & (a == 0)).sum())
    a_wins = int(((b == 0) & (a == 1)).sum())
    both_ok = int(((b == 1) & (a == 1)).sum())
    both_fail = int(((b == 0) & (a == 0)).sum())
    p_value = mcnemar_exact(b_wins, a_wins)
    ci_low, ci_high = bootstrap_ci(a, b)

    a_p50, a_p95, a_turns = latency_stats(cpt_eps)
    b_p50, b_p95, b_turns = latency_stats(qlora_eps)
    a_parse = parse_stats(cpt_eps)
    b_parse = parse_stats(qlora_eps)
    a_gpu = gpu_peak(args.gpu_cpt)
    b_gpu = gpu_peak(args.gpu_qlora)

    suite_rows = []
    for suite in SUITES:
        suite_keys = [k for k in keys if k[0] == suite]
        sa = np.asarray([int(cpt_map[k]["success"]) for k in suite_keys], dtype=np.int64)
        sb = np.asarray([int(qlora_map[k]["success"]) for k in suite_keys], dtype=np.int64)
        suite_rows.append(
            {
                "suite": suite,
                "n": len(suite_keys),
                "a_ok": int(sa.sum()),
                "a_sr": 100.0 * sa.mean() if len(sa) else 0.0,
                "b_ok": int(sb.sum()),
                "b_sr": 100.0 * sb.mean() if len(sb) else 0.0,
                "diff_pp": 100.0 * (sb.mean() - sa.mean()) if len(sa) else 0.0,
                "b_wins": int(((sb == 1) & (sa == 0)).sum()),
                "a_wins": int(((sb == 0) & (sa == 1)).sum()),
            }
        )

    result = {
        "n_per_arm": n,
        "a_success": int(a.sum()),
        "b_success": int(b.sum()),
        "a_sr_pct": a_sr,
        "b_sr_pct": b_sr,
        "diff_pp": diff,
        "b_wins": b_wins,
        "a_wins": a_wins,
        "both_success": both_ok,
        "both_fail": both_fail,
        "mcnemar_exact_p": p_value,
        "bootstrap_ci95_pp": [ci_low, ci_high],
        "latency": {
            "cpt": {"p50_ms": a_p50, "p95_ms": a_p95, "turns": a_turns},
            "qlora": {"p50_ms": b_p50, "p95_ms": b_p95, "turns": b_turns},
        },
        "parse": {"cpt": a_parse, "qlora": b_parse},
        "gpu_peak_mib": {"cpt": a_gpu, "qlora": b_gpu},
        "suites": suite_rows,
        "end_reason": {
            "cpt": dict(Counter(str(e.get("end_reason")) for e in cpt_eps)),
            "qlora": dict(Counter(str(e.get("end_reason")) for e in qlora_eps)),
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# L1 QLoRA A/B LIBERO 对照",
        "",
        "## 设置",
        "",
        "- A：`SPAR-9B-CPT`；B：`SPAR-9B-CPT + QLoRA Co-SFT adapter`（merge 后 BF16）。",
        "- 4 suites × tasks 0/4/6 × 10 trials = **120 episodes/arm**，配对键为 `(suite, task_id, trial_id)`。",
        "- HF/transformers BF16 OpenAI 服务；`MAX_TURNS=60`、temperature=0、OSMesa、`--no-uuid-image-cache`；Long suite 使用官方 M=8/W=6 compaction。",
        "",
        "## 总体",
        "",
        "| Arm | Success | SR | P50 ms | P95 ms | JSON turn % | JSON episode % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| A CPT | {int(a.sum())}/{n} | {a_sr:.2f}% | {fmt(a_p50)} | {fmt(a_p95)} | {a_parse['turn_rate_pct']:.2f}% | {a_parse['episode_rate_pct']:.2f}% |",
        f"| B CPT+QLoRA | {int(b.sum())}/{n} | {b_sr:.2f}% | {fmt(b_p50)} | {fmt(b_p95)} | {b_parse['turn_rate_pct']:.2f}% | {b_parse['episode_rate_pct']:.2f}% |",
        "",
        "## 配对比较（B - A）",
        "",
        "| 指标 | 值 |",
        "| --- | ---: |",
        f"| SR 差值 | {diff:+.2f} pp |",
        f"| Bootstrap 95% CI（paired，10k） | [{ci_low:+.2f}, {ci_high:+.2f}] pp |",
        f"| Discordant：B 成功 / A 失败 | {b_wins} |",
        f"| Discordant：A 成功 / B 失败 | {a_wins} |",
        f"| Both success / Both fail | {both_ok} / {both_fail} |",
        f"| McNemar exact p | {p_value:.4f} |",
        f"| GPU peak A / B (MiB) | {a_gpu if a_gpu is not None else 'n/a'} / {b_gpu if b_gpu is not None else 'n/a'} |",
        "",
        "## 分 Suite",
        "",
        "| Suite | n | A | B | B-A | B wins | A wins |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in suite_rows:
        lines.append(
            f"| {row['suite']} | {row['n']} | {row['a_ok']}/{row['n']} ({row['a_sr']:.1f}%) | "
            f"{row['b_ok']}/{row['n']} ({row['b_sr']:.1f}%) | {row['diff_pp']:+.1f} pp | "
            f"{row['b_wins']} | {row['a_wins']} |"
        )
    lines += [
        "",
        "## 技术失败与限制",
        "",
        f"- End reasons：A={result['end_reason']['cpt']}，B={result['end_reason']['qlora']}。",
        "- 每臂只有 120 个配对样本；二项结果的置信区间很宽，McNemar 只检验 discordant pairs，不能据此过度解读模型能力差异。",
        "- 本对照只使用固定 tasks 0/4/6，不代表 LIBERO-2000 全集；未运行可选 C（官方 RL 上界参考）。",
        "- 未训练、未调参、未修改模型结构/tokenizer/system prompt/动作 schema/评测超参。",
    ]
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
