#!/usr/bin/env python3
import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForMultimodalLM, AutoProcessor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    base_dir = Path(args.base)
    adapter_dir = Path(args.adapter)
    out_dir = Path(args.out)
    if out_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {out_dir}")

    t0 = time.time()
    base = AutoModelForMultimodalLM.from_pretrained(base_dir, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, adapter_dir)
    merged = model.merge_and_unload()
    lora_modules = [name for name, _ in merged.named_modules() if "lora" in name.lower()]
    dtype = str(next(merged.parameters()).dtype)
    param_count = sum(param.numel() for param in merged.parameters())
    print(
        f"merged lora_modules={len(lora_modules)} params={param_count} dtype={dtype} "
        f"elapsed={time.time() - t0:.1f}s",
        flush=True,
    )

    merged.save_pretrained(out_dir, safe_serialization=True)
    processor = AutoProcessor.from_pretrained(base_dir)
    processor.save_pretrained(out_dir)
    for filename in ("chat_template.jinja", "generation_config.json"):
        source = base_dir / filename
        target = out_dir / filename
        if source.exists() and not target.exists():
            shutil.copy2(source, target)

    summary = {
        "base": str(base_dir),
        "adapter": str(adapter_dir),
        "out": str(out_dir),
        "lora_modules_remaining": len(lora_modules),
        "param_count": param_count,
        "dtype": dtype,
        "elapsed_s": time.time() - t0,
    }
    (out_dir / "merge_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    del merged, model, base
    gc.collect()


if __name__ == "__main__":
    main()
