#!/usr/bin/env python3
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from accelerate import dispatch_model, infer_auto_device_map
from transformers import AutoModelForMultimodalLM, AutoProcessor

MODEL = Path("./models/SPAR-9B-RL-LIBERO-Fast")

if os.environ.get("SPAR_MODEL_PATH"):
    MODEL = Path(os.environ["SPAR_MODEL_PATH"])
PORT = int(os.environ.get("SPAR_PORT", "8003"))
GPU_GIB = float(os.environ.get("SPAR_GPU_GIB", "17"))
OFFLOAD_LAYERS = int(os.environ.get("SPAR_OFFLOAD_LAYERS", "2"))
if os.environ.get("SPAR_TORCH_DELTA", "0") == "1":
    from transformers.models.qwen3_5 import modeling_qwen3_5

    _wrapped = modeling_qwen3_5.torch_chunk_gated_delta_rule
    _fallback = getattr(_wrapped, "__wrapped__", None)
    if _fallback is not None:
        modeling_qwen3_5.torch_chunk_gated_delta_rule = _fallback

processor = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForMultimodalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
device_map = infer_auto_device_map(
    model,
    max_memory={0: f"{GPU_GIB:g}GiB", "cpu": "64GiB"},
    no_split_module_classes=["Qwen3_5DecoderLayer"],
)
for key in ("lm_head", "model.language_model.norm", "model.language_model.rotary_emb"):
    if key in device_map:
        device_map[key] = 0
layer_keys = sorted(
    key
    for key in device_map
    if key.startswith("model.language_model.layers.") and key.rsplit(".", 1)[-1].isdigit()
)
for key in layer_keys:
    device_map[key] = 0
for key in layer_keys[-OFFLOAD_LAYERS:]:
    device_map[key] = "cpu"
model = dispatch_model(model, device_map=device_map)
model.eval()
lock = threading.Lock()


def generate(payload: dict) -> dict:
    messages = payload["messages"]
    template_kwargs = payload.get("chat_template_kwargs", {})
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=bool(payload.get("add_generation_prompt", False)),
        continue_final_message=bool(payload.get("continue_final_message", False)),
        return_dict=True,
        return_tensors="pt",
        **template_kwargs,
    )
    inputs = {k: v.to("cuda") for k, v in inputs.items()}
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

    with lock, torch.inference_mode():
        torch.cuda.empty_cache()
        out = model.generate(
            **inputs,
            max_new_tokens=int(payload.get("max_tokens", 160)),
            do_sample=False,
        )
    new_tokens = out[0, inputs["input_ids"].shape[1] :]
    text = processor.tokenizer.decode(new_tokens, skip_special_tokens=True)
    if "```" in text:
        text = text.split("```")[0] + "```"
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": payload.get("model", "spar-hf"),
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        ],
        "usage": {
            "prompt_tokens": int(inputs["input_ids"].shape[1]),
            "completion_tokens": int(new_tokens.shape[0]),
            "total_tokens": int(inputs["input_ids"].shape[1] + new_tokens.shape[0]),
        },
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, obj: dict) -> None:
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        self._send({"object": "list", "data": [{"id": "spar-hf", "object": "model"}]})

    def do_POST(self) -> None:
        n = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(n))
        self._send(generate(payload))

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
