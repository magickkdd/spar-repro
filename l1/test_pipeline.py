#!/usr/bin/env python3
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, ".")
from l1.convert_cosft_parquet import convert_row


def main() -> None:
    out = Path("/tmp/l1_pipeline_test")
    image_dir = out / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    system = "You are controlling a robot."
    state = '{"arm": {"x": 0.0, "y": 0.0, "z": 0.0}, "gripper": {"width": 0.0}}'
    action = '```json\n{"arm": {"x": 1.0, "y": 0.0, "z": 0.0, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": 1}}\n```'
    messages = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": state},
                {"type": "image", "image_index": 0},
                {"type": "image", "image_index": 1},
            ],
        },
        {"role": "assistant", "content": action, "reasoning_content": "move forward"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": state},
                {"type": "image", "image_index": 2},
                {"type": "image", "image_index": 3},
            ],
        },
        {"role": "assistant", "content": action, "reasoning_content": "move forward"},
    ]
    row = {
        "id": "synthetic/0",
        "suite": "libero",
        "task": "pick",
        "embodiment": "franka_panda",
        "turn_n": 2,
        "image_n": 4,
        "replay_success": True,
        "has_think": True,
        "masked_turns": [],
        "messages": json.dumps(messages),
        "images": [Image.new("RGB", (64, 64), c) for c in [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]],
    }
    record = convert_row(row, image_dir, 0, enable_thinking=True)
    jsonl = out / "train.jsonl"
    jsonl.write_text(json.dumps(record) + "\n")
    print("converted", sorted(p.name for p in image_dir.iterdir()))

    import types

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
        [str(jsonl)],
        processor.tokenizer,
        {"max_length": 8192, "pixel_dtype": "bf16"},
        processor,
        max_samples=1,
        rope_model=rope_model,
    )
    item = ds[0]
    print("input_ids", tuple(item["input_ids"].shape))
    print("position_ids", tuple(item["position_ids"].shape))
    print("loss_mask", int(item["loss_mask"].sum()))
    print("vision keys", sorted(item["multi_modal_inputs"]))
    print("L1_PIPELINE_OK")


if __name__ == "__main__":
    main()
