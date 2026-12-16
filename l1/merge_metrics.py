#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def read_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run1", required=True)
    parser.add_argument("--resume", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    by_step = {}
    for record in read_records(Path(args.run1)):
        if record["step"] <= 50:
            by_step[record["step"]] = record
    for record in read_records(Path(args.resume)):
        by_step[record["step"]] = record

    steps = sorted(by_step)
    output = Path(args.output)
    output.write_text("".join(json.dumps(by_step[step]) + "\n" for step in steps))
    print(f"merged={len(steps)} first={steps[0]} last={steps[-1]} output={output}")


if __name__ == "__main__":
    main()
