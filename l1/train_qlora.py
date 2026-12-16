#!/usr/bin/env python3
"""QLoRA Co-SFT training on SPAR-CoSFT-Sim using the official episode tokenizer."""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--train-jsonl", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-samples", type=int, default=500)
    p.add_argument("--max-steps", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-length", type=int, default=32768)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--loss-chunk", type=int, default=256)
    p.add_argument("--resume-from", default=None)
    p.add_argument("--start-step", type=int, default=0)
    p.add_argument("--skip-reload-check", action="store_true")
    return p.parse_args()


TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
]


class EpisodeCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, items: list[dict]) -> dict:
        max_len = max(int(x["input_ids"].shape[0]) for x in items)
        input_ids = []
        attention_mask = []
        labels = []
        position_ids = []
        for item in items:
            ids = item["input_ids"]
            mask = item["loss_mask"]
            n = int(ids.shape[0])
            pad = max_len - n
            input_ids.append(torch.cat([ids, torch.full((pad,), self.pad_token_id, dtype=torch.long)]))
            attention_mask.append(torch.cat([torch.ones(n, dtype=torch.long), torch.zeros(pad, dtype=torch.long)]))
            lab = ids.masked_fill(mask == 0, -100)
            labels.append(torch.cat([lab, torch.full((pad,), -100, dtype=torch.long)]))
            pos = item["position_ids"]
            pos_pad = torch.zeros((pos.shape[0], pad), dtype=torch.long)
            position_ids.append(torch.cat([pos, pos_pad], dim=1))

        batch = {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_mask),
            "labels": torch.stack(labels),
            "position_ids": torch.stack(position_ids, dim=1),
        }
        mm = {}
        for key in items[0]["multi_modal_inputs"]:
            mm[key] = torch.cat([x["multi_modal_inputs"][key] for x in items], dim=0)
        batch.update(mm)
        return batch


def enable_bf16_sdpa() -> None:
    from transformers.models.qwen3_5 import modeling_qwen3_5

    original = modeling_qwen3_5.ALL_ATTENTION_FUNCTIONS["sdpa"]

    def bf16_sdpa(module, query, key, value, attention_mask, *args, **kwargs):
        if query.dtype == torch.float32:
            query = query.to(torch.bfloat16)
            key = key.to(torch.bfloat16)
            value = value.to(torch.bfloat16)
        return original(module, query, key, value, attention_mask, *args, **kwargs)

    modeling_qwen3_5.ALL_ATTENTION_FUNCTIONS["sdpa"] = bf16_sdpa


def disable_triton_autotune() -> None:
    from triton.runtime.autotuner import Autotuner

    def bench_noop(self, *args, config, **meta):
        return (0.0, 0.0, 0.0)

    Autotuner._bench = bench_noop


def use_torch_delta_rule() -> None:
    from transformers.models.qwen3_5 import modeling_qwen3_5

    wrapped = modeling_qwen3_5.torch_chunk_gated_delta_rule
    fallback = getattr(wrapped, "__wrapped__", None)
    if fallback is not None:
        modeling_qwen3_5.torch_chunk_gated_delta_rule = fallback


def chunked_loss_from_hidden(base, hidden: torch.Tensor, labels: torch.Tensor, chunk_size: int) -> torch.Tensor:
    hidden = hidden[:, :-1].reshape(-1, hidden.shape[-1])
    labels = labels[:, 1:].reshape(-1)
    total = (labels != -100).sum().clamp_min(1)
    loss_sum = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, hidden.shape[0], chunk_size):
        hidden_chunk = hidden[start : start + chunk_size]
        label_chunk = labels[start : start + chunk_size]
        logits = base.lm_head(hidden_chunk.to(torch.bfloat16))
        loss_sum = loss_sum + F.cross_entropy(
            logits.float(),
            label_chunk,
            reduction="sum",
            ignore_index=-100,
        )
    return loss_sum / total


def chunked_lm_loss(model, batch: dict, chunk_size: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    base = model.base_model.model
    mm_encoder_outputs = None
    if batch.get("pixel_values") is not None:
        with torch.no_grad():
            mm_encoder_outputs = {
                "image": base.model.get_image_features(
                    batch["pixel_values"],
                    batch.get("image_grid_thw"),
                    return_dict=True,
                )
            }
    outputs = base.model(
        input_ids=batch["input_ids"],
        attention_mask=batch.get("attention_mask"),
        position_ids=batch["position_ids"],
        pixel_values=None,
        image_grid_thw=None,
        mm_encoder_outputs=mm_encoder_outputs,
        use_cache=False,
    )
    total = (batch["labels"][:, 1:] != -100).sum().clamp_min(1)
    loss = checkpoint(
        chunked_loss_from_hidden,
        base,
        outputs.last_hidden_state,
        batch["labels"],
        chunk_size,
        use_reentrant=False,
    )
    return loss, total


def reload_adapter_check(args: argparse.Namespace) -> dict:
    from peft import PeftModel
    from transformers import AutoModelForMultimodalLM, BitsAndBytesConfig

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
    adapter_dir = Path(args.out_dir) / "final"
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.base_model.model.lm_head = model.base_model.model.lm_head.to(torch.bfloat16)
    model.eval()
    lora_params = [(name, param) for name, param in model.named_parameters() if "lora_" in name]
    if not lora_params:
        raise RuntimeError("adapter reload found no LoRA parameters")
    lora_absmax = max(float(param.detach().abs().max()) for _, param in lora_params)
    vocab = base.config.text_config.vocab_size
    input_ids = torch.randint(0, vocab, (1, 128), device="cuda")
    attention_mask = torch.ones_like(input_ids)
    position_ids = torch.arange(128, device="cuda").view(1, 1, 128).expand(4, 1, -1)
    labels = input_ids.clone()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        outputs = model.base_model.model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        )
        hidden = outputs.last_hidden_state[:, :-1].reshape(-1, outputs.last_hidden_state.shape[-1])
        logits = model.base_model.model.lm_head(hidden.to(torch.bfloat16))
        loss = F.cross_entropy(logits.float(), labels[:, 1:].reshape(-1), ignore_index=-100)
    loss_value = float(loss.detach())
    if not math.isfinite(loss_value):
        raise RuntimeError(f"adapter reload forward produced non-finite loss: {loss_value}")
    result = {
        "adapter_dir": str(adapter_dir),
        "lora_param_count": len(lora_params),
        "lora_absmax": lora_absmax,
        "loss": loss_value,
        "logits_shape": list(logits.shape),
        "peak_gib": torch.cuda.max_memory_allocated() / (1024**3),
    }
    print(
        f"adapter_reload loss={loss_value:.4f} lora_params={len(lora_params)} "
        f"lora_absmax={lora_absmax:.6f} logits_shape={result['logits_shape']} "
        f"peak_gib={result['peak_gib']:.2f}",
        flush=True,
    )
    del model, base
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    args = parse_args()
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

    from l1.rope_dataset import RopeEpisodeSFTDataset

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_config.json").write_text(
        json.dumps(vars(args), indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    metrics_file = (out_dir / "train_metrics.jsonl").open("w", encoding="utf-8")
    torch.cuda.reset_peak_memory_stats()
    enable_bf16_sdpa()
    disable_triton_autotune()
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
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model,
        quantization_config=quant,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    rope_model = model.model
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    if args.resume_from:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.resume_from, is_trainable=True)
    else:
        lora = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
        )
        model = get_peft_model(model, lora)
    model.base_model.model.gradient_checkpointing_enable()
    model.base_model.model.model.gradient_checkpointing = True
    model.base_model.model.lm_head = model.base_model.model.lm_head.to(torch.bfloat16)
    print(
        "gradient_checkpointing",
        model.base_model.model.model.gradient_checkpointing,
        flush=True,
    )
    model.train()
    model.print_trainable_parameters()

    dataset = RopeEpisodeSFTDataset(
        [args.train_jsonl],
        tokenizer,
        {"max_length": args.max_length, "pixel_dtype": "bf16", "require_full_episodes": False},
        processor,
        max_samples=args.max_samples,
        rope_model=rope_model,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=EpisodeCollator(pad_id),
        num_workers=0,
    )

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    def lr_at(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * (step + 1) / max(1, args.warmup_steps)
        t = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))

    t0 = time.monotonic()
    step = args.start_step
    micro = 0
    tokens_total = 0
    step_tokens = 0
    step_loss_sum = 0.0
    step_loss_count = 0
    step_t0 = t0
    optimizer.zero_grad(set_to_none=True)
    while step < args.max_steps:
        for batch in loader:
            if micro % args.grad_accum == 0:
                step_t0 = time.monotonic()
                step_tokens = 0
                step_loss_sum = 0.0
                step_loss_count = 0

            step_tokens += int(batch["attention_mask"].sum().item())
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            loss_value, _ = chunked_lm_loss(model, batch, args.loss_chunk)
            loss = loss_value / args.grad_accum
            torch.cuda.empty_cache()
            loss.backward()
            step_loss_sum += float(loss_value.detach())
            step_loss_count += 1
            micro += 1
            if micro % args.grad_accum != 0:
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            tokens_total += step_tokens
            step_dt = max(time.monotonic() - step_t0, 1e-9)
            tokens_per_s = step_tokens / step_dt

            if step % args.log_every == 0:
                peak = torch.cuda.max_memory_allocated() / (1024**3)
                elapsed = time.monotonic() - t0
                mean_loss = step_loss_sum / max(1, step_loss_count)
                record = {
                    "step": step,
                    "loss": mean_loss,
                    "lr": lr_at(step),
                    "grad_norm": float(grad_norm),
                    "peak_gib": peak,
                    "elapsed_s": elapsed,
                    "step_tokens": step_tokens,
                    "tokens_per_s": tokens_per_s,
                    "step_s": step_dt,
                }
                print(
                    f"step={step} loss={mean_loss:.4f} lr={lr_at(step):.2e} "
                    f"grad_norm={float(grad_norm):.3f} peak_gib={peak:.2f} "
                    f"tokens_per_s={tokens_per_s:.1f} step_s={step_dt:.1f} elapsed_s={elapsed:.1f}",
                    flush=True,
                )
                metrics_file.write(json.dumps(record) + "\n")
                metrics_file.flush()
            if step % args.save_every == 0 or step >= args.max_steps:
                model.save_pretrained(out_dir / f"checkpoint-{step}")
            if step >= args.max_steps:
                break

    model.save_pretrained(out_dir / "final")
    processor.save_pretrained(out_dir / "final")
    metrics_file.close()

    del loss, loader, dataset, params, optimizer, model, rope_model
    gc.collect()
    torch.cuda.empty_cache()

    wall_s = time.monotonic() - t0
    peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
    summary = {
        "steps": step,
        "tokens_total": tokens_total,
        "wall_s": wall_s,
        "tokens_per_s": tokens_total / max(wall_s, 1e-9),
        "peak_gib": peak_gib,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "loss_chunk": args.loss_chunk,
        "start_step": args.start_step,
        "resume_from": args.resume_from,
        "train_jsonl": str(args.train_jsonl),
        "max_samples": args.max_samples,
    }
    if not args.skip_reload_check:
        summary["adapter_reload"] = reload_adapter_check(args)
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"done steps={step} tokens_total={tokens_total} "
        f"tokens_per_s={summary['tokens_per_s']:.1f} peak_gib={peak_gib:.2f} wall_s={wall_s:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
