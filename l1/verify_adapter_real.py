#!/usr/bin/env python3
import argparse
import gc
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

from l1.rope_dataset import RopeEpisodeSFTDataset
from l1.train_qlora import EpisodeCollator, enable_bf16_sdpa, use_torch_delta_rule


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--loss-chunk", type=int, default=512)
    args = parser.parse_args()

    enable_bf16_sdpa()
    use_torch_delta_rule()
    processor = AutoProcessor.from_pretrained(args.model)
    tokenizer = processor.tokenizer
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = AutoModelForMultimodalLM.from_pretrained(
        args.model,
        quantization_config=quant,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    rope_model = base.model
    model = PeftModel.from_pretrained(base, args.adapter)
    hf_base = model.base_model.model
    hf_base.lm_head = hf_base.lm_head.to(torch.bfloat16)
    model.eval()
    lora_params = [(name, param) for name, param in model.named_parameters() if "lora_" in name]
    lora_absmax = max(float(param.detach().abs().max()) for _, param in lora_params)

    dataset = RopeEpisodeSFTDataset(
        [args.train_jsonl],
        tokenizer,
        {"max_length": 16384, "pixel_dtype": "bf16", "require_full_episodes": False},
        processor,
        max_samples=1,
        rope_model=rope_model,
    )
    batch = EpisodeCollator(pad_id)([dataset[0]])
    input_tokens = int(batch["input_ids"].shape[1])
    batch = {key: value.cuda() for key, value in batch.items()}
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        mm_encoder_outputs = None
        if batch.get("pixel_values") is not None:
            mm_encoder_outputs = {
                "image": hf_base.model.get_image_features(
                    batch["pixel_values"],
                    batch.get("image_grid_thw"),
                    return_dict=True,
                )
            }
        outputs = hf_base.model(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            position_ids=batch["position_ids"],
            pixel_values=None,
            image_grid_thw=None,
            mm_encoder_outputs=mm_encoder_outputs,
            use_cache=False,
        )
        hidden = outputs.last_hidden_state[:, :-1].reshape(-1, outputs.last_hidden_state.shape[-1])
        labels = batch["labels"][:, 1:].reshape(-1)
        total = (labels != -100).sum().clamp_min(1)
        loss_sum = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, hidden.shape[0], args.loss_chunk):
            hidden_chunk = hidden[start : start + args.loss_chunk]
            label_chunk = labels[start : start + args.loss_chunk]
            logits = hf_base.lm_head(hidden_chunk.to(torch.bfloat16))
            loss_sum = loss_sum + F.cross_entropy(
                logits.float(),
                label_chunk,
                reduction="sum",
                ignore_index=-100,
            )
        loss = loss_sum / total

    result = {
        "adapter": args.adapter,
        "input_tokens": input_tokens,
        "supervised_tokens": int(total.item()),
        "loss": float(loss.detach()),
        "lora_param_count": len(lora_params),
        "lora_absmax": lora_absmax,
        "peak_gib": torch.cuda.max_memory_allocated() / (1024**3),
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    del model, base, hf_base, dataset, batch
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
