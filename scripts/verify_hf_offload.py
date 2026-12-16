#!/usr/bin/env python3
import gc
import json
from collections import Counter
import argparse

import torch
from transformers import AutoModelForMultimodalLM

MODEL = (
    "<WORKSPACE>/"
    "czx-station/models/SPAR-9B-RL-LIBERO-Fast"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-gib", type=float, default=18.0)
    args = parser.parse_args()
    model = AutoModelForMultimodalLM.from_pretrained(
        MODEL,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: f"{args.gpu_gib}GiB", "cpu": "64GiB"},
    )
    device_bytes = Counter()
    layer_devices = {}
    meta_prefixes = Counter()
    for name, param in model.named_parameters():
        device = str(param.device)
        device_bytes[device] += param.numel() * param.element_size()
        if device == "meta":
            parts = name.split(".")
            meta_prefixes[".".join(parts[:3])] += param.numel() * param.element_size()
        parts = name.split(".")
        if "layers" in parts:
            index = parts.index("layers")
            if index + 1 < len(parts) and parts[index + 1].isdigit():
                layer = ".".join(parts[: index + 2])
                layer_devices.setdefault(layer, device)
    offloaded_layers = sorted(layer for layer, device in layer_devices.items() if not device.startswith("cuda"))
    gpu_layers = sorted(layer for layer, device in layer_devices.items() if device.startswith("cuda"))
    summary = {
        "bytes_by_device": dict(device_bytes),
        "offloaded_decoder_layers": len(offloaded_layers),
        "gpu_decoder_layers": len(gpu_layers),
        "offloaded_layer_names": offloaded_layers,
        "gpu_layer_count": len(gpu_layers),
        "meta_prefix_bytes": dict(meta_prefixes),
        "gpu_gib_cap": args.gpu_gib,
    }
    print(json.dumps(summary, indent=2))
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
