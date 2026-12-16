#!/usr/bin/env python3
"""Convert SPAR-CoSFT-Sim parquet shards into the official EpisodeSFTDataset JSONL format."""
from __future__ import annotations

import argparse
import io
import json
import re
from pathlib import Path


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)[:120]


def image_bytes(image) -> bytes:
    if isinstance(image, dict):
        if image.get("bytes") is not None:
            return image["bytes"]
        if image.get("path"):
            return Path(image["path"]).read_bytes()
    if hasattr(image, "save"):
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=95)
        return buf.getvalue()
    if isinstance(image, (bytes, bytearray)):
        return bytes(image)
    raise TypeError(f"unsupported image value: {type(image)}")


def convert_row(row: dict, image_dir: Path, index: int, enable_thinking: bool) -> dict:
    episode_id = str(row.get("id") or f"episode_{index}")
    prefix = safe_name(episode_id)
    messages = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
    images = row.get("images") or []
    saved = 0

    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if block.get("type") != "image":
                continue
            if "image" in block:
                continue
            image_index = block.get("image_index")
            if image_index is None:
                raise ValueError(f"{episode_id}: image block lacks image_index")
            raw = image_bytes(images[int(image_index)])
            name = f"{prefix}_{saved:05d}.jpg"
            path = image_dir / name
            if not path.exists():
                path.write_bytes(raw)
            block.clear()
            block.update({"type": "image", "image": f"images/{name}"})
            saved += 1

    masked_turns = row.get("masked_turns") or []
    return {
        "id": episode_id,
        "suite": row.get("suite"),
        "task": row.get("task"),
        "embodiment": row.get("embodiment"),
        "turn_n": int(row.get("turn_n") or 0),
        "image_n": int(row.get("image_n") or 0),
        "source": f"sim:{row.get('suite')}",
        "messages": messages,
        "meta": {"masked_turns": [int(x) for x in masked_turns]},
        "enable_thinking": bool(enable_thinking),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--split", choices=["train", "val"], default="train")
    args = parser.parse_args()

    from datasets import load_dataset

    out_dir = Path(args.out_dir)
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset("parquet", data_files=args.parquet, split=args.split, streaming=True)
    out_path = out_dir / f"{args.split}.jsonl"
    written = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for row in dataset:
            if row.get("replay_success") is False:
                continue
            record = convert_row(row, image_dir, written, args.thinking)
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            if written % 50 == 0:
                print(f"written={written}", flush=True)
            if args.limit and written >= args.limit:
                break
    print(f"done written={written} jsonl={out_path}")


if __name__ == "__main__":
    main()
