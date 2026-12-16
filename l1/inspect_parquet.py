#!/usr/bin/env python3
import json
import sys

import pyarrow.parquet as pq

path = sys.argv[1]
pf = pq.ParquetFile(path)
print("schema")
print(pf.schema_arrow)

batch = next(pf.iter_batches(batch_size=1))
row = batch.to_pylist()[0]
print("keys", sorted(row))
print("id", row.get("id"), "suite", row.get("suite"))
print("turn_n", row.get("turn_n"), "image_n", row.get("image_n"))
print("masked_turns", row.get("masked_turns"), "replay", row.get("replay_success"))
messages = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
print("messages", len(messages), [m["role"] for m in messages[:4]])
for block in messages[1]["content"]:
    print("block", {k: (type(v).__name__ if k == "image_index" else v) for k, v in block.items()})
print("assistant keys", sorted(messages[2].keys()))
img = row["images"][0]
print("image0", type(img).__name__, len(img) if isinstance(img, bytes) else getattr(img, "size", None))
print("INSPECT_OK")
