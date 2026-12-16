#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    records = [json.loads(line) for line in Path(args.metrics).read_text().splitlines() if line.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "loss_curve.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["step", "loss", "lr", "grad_norm", "tokens_per_s", "step_s", "peak_gib"],
        )
        writer.writeheader()
        for record in records:
            writer.writerow({key: record.get(key) for key in writer.fieldnames})

    steps = [record["step"] for record in records]
    losses = [record["loss"] for record in records]
    throughput = [record["tokens_per_s"] for record in records]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(steps, losses, color="tab:blue", linewidth=1.8, label="loss")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("mean loss", color="tab:blue")
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(steps, throughput, color="tab:orange", linewidth=1.0, alpha=0.7, label="tokens/s")
    ax2.set_ylabel("tokens/s", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "loss_curve.png", dpi=160)
    print(f"records={len(records)} csv={csv_path} png={out_dir / 'loss_curve.png'}")


if __name__ == "__main__":
    main()
