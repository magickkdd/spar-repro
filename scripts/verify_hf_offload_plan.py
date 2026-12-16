#!/usr/bin/env python3
import gc
import json
from collections import Counter

import torch
from accelerate import dispatch_model, infer_auto_device_map
from transformers import AutoModelForMultimodalLM

MODEL = (
    "<WORKSPACE>/"
    "czx-station/models/SPAR-9B-RL-LIBERO-Fast"
)


def main() -> None:
    model = AutoModelForMultimodalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    device_map = infer_auto_device_map(
        model,
        max_memory={0: "17GiB", "cpu": "64GiB"},
        no_split_module_classes=["Qwen3_5DecoderLayer"],
    )
    print("raw_device_map", json.dumps(device_map, indent=2))
    for key in ("lm_head", "model.language_model.norm"):
        if device_map.get(key) == "cpu":
            device_map[key] = 0
    model = dispatch_model(model, device_map=device_map)
    device_bytes = Counter()
    layer_devices = {}
    for name, param in model.named_parameters():
        device = str(param.device)
        device_bytes[device] += param.numel() * param.element_size()
        parts = name.split(".")
        if "layers" in parts:
            index = parts.index("layers")
            if index + 1 < len(parts) and parts[index + 1].isdigit():
                layer = ".".join(parts[: index + 2])
                layer_devices.setdefault(layer, device)
    offloaded = sorted(layer for layer, device in layer_devices.items() if not device.startswith("cuda"))
    gpu_layers = sorted(layer for layer, device in layer_devices.items() if device.startswith("cuda"))
    print(
        json.dumps(
            {
                "bytes_by_device": dict(device_bytes),
                "offloaded_decoder_layers": len(offloaded),
                "gpu_decoder_layers": len(gpu_layers),
                "offloaded_layer_names": offloaded,
            },
            indent=2,
        )
    )
    model.eval()
    input_ids = torch.randint(0, 100, (1, 8), device="cuda")
    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits
    print(
        json.dumps(
            {
                "forward_ok": True,
                "logits_shape": list(logits.shape),
                "finite": bool(torch.isfinite(logits).all().item()),
            },
            indent=2,
        )
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
