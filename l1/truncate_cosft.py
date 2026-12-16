#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def truncate_record(record: dict, max_images: int, max_turns: int) -> dict:
    kept = []
    image_count = 0
    turn_count = 0
    for message in record["messages"]:
        role = message.get("role")
        if role == "system":
            kept.append(message)
            continue
        if role == "user":
            content = message.get("content")
            if isinstance(content, list):
                n_images = sum(1 for block in content if block.get("type") == "image")
            else:
                n_images = 0
            if turn_count >= max_turns or image_count + n_images > max_images:
                break
            kept.append(message)
            image_count += n_images
        elif role == "assistant":
            if turn_count >= max_turns:
                break
            kept.append(message)
            turn_count += 1
        else:
            kept.append(message)

    while kept and kept[-1].get("role") == "user":
        kept.pop()

    result = dict(record)
    result["messages"] = kept
    result["turn_n"] = turn_count
    result["image_n"] = image_count
    meta = dict(record.get("meta") or {})
    meta["masked_turns"] = [int(i) for i in meta.get("masked_turns", []) if int(i) < turn_count]
    result["meta"] = meta
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-images", type=int, default=18)
    parser.add_argument("--max-turns", type=int, default=9)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with input_path.open(encoding="utf-8") as src, output_path.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            record = truncate_record(json.loads(line), args.max_images, args.max_turns)
            dst.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
    print(f"written={written} output={output_path}")


if __name__ == "__main__":
    main()
