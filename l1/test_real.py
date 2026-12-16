#!/usr/bin/env python3
import types
from pathlib import Path

from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

from l1.rope_dataset import RopeEpisodeSFTDataset

root = Path(".")
model_dir = root / "models" / "SPAR-9B-RL-LIBERO-Fast"
processor = AutoProcessor.from_pretrained(model_dir)
config = AutoConfig.from_pretrained(model_dir)
rope_model = types.SimpleNamespace(config=config)
rope_model.get_rope_index = types.MethodType(Qwen3_5Model.get_rope_index, rope_model)
rope_model.get_vision_position_ids = types.MethodType(Qwen3_5Model.get_vision_position_ids, rope_model)

ds = RopeEpisodeSFTDataset(
    ["/tmp/l1_real/train.jsonl"],
    processor.tokenizer,
    {"max_length": 65536, "pixel_dtype": "bf16"},
    processor,
    rope_model=rope_model,
)
for i in range(len(ds)):
    item = ds[i]
    print(
        i,
        "tokens", tuple(item["input_ids"].shape),
        "pos", tuple(item["position_ids"].shape),
        "loss", int(item["loss_mask"].sum()),
        "vision", {k: tuple(v.shape) for k, v in item["multi_modal_inputs"].items()},
    )
print("REAL_PIPELINE_OK")
