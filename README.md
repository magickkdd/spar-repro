# SPAR User-Level Reproduction

This repository contains a user-level reproduction of **SPAR: Scaling Native Robot Control in Foundation Models** on a single RTX 4090D 24GB workstation: official RL checkpoint L0 trend evaluation, a QLoRA Co-SFT L1 training run, the merged LoRA model, and the associated evaluation/blocker artifacts.

## Artifact Links

- Hugging Face Model: <https://huggingface.co/A2bao/SPAR-9B-CPT-QLoRA-Merged>
- Hugging Face Dataset: <https://huggingface.co/datasets/A2bao/spar-repro-artifacts>
- Upstream source snapshot: `spar-main/` (see `UPSTREAM.md` and `spar-main/LICENSE`/`NOTICE`)

## L0: Official RL Checkpoint Trend

Protocol: HF/transformers BF16 OpenAI-compatible service (port 8003), 4 suites x 10 tasks x 10 trials = 400 episodes, `MAX_TURNS=60`, OSMesa (`MUJOCO_GL=osmesa`, `PYOPENGL_PLATFORM=osmesa`, `LIBGL_ALWAYS_SOFTWARE=1`), `--no-uuid-image-cache`; `libero_10` uses official M=8/W=6 vision compaction. vLLM 0.19.x is not used for formal precision (spatial t4 50 episodes: vLLM 0.19.0/0.19.1 70%, HF reference 96%).

| Suite | Success | SR | Official |
| --- | ---: | ---: | ---: |
| libero_spatial | 100/100 | 100.0% | 99.6% |
| libero_object | 100/100 | 100.0% | 100.0% |
| libero_goal | 99/100 | 99.0% | 99.8% |
| libero_10 | 99/100 | 99.0% | 98.6% |
| **Overall** | **398/400** | **99.50%** | **99.5%** |

Turn latency: P50 2770.5 ms, P95 4030.3 ms (8,399 turns). GPU monitor peak: 22,311 MiB.

The formal 400-episode run used an 18GiB cap with all 32 decoder layers on GPU (weights 17.53 GiB; 0 decoder layers offloaded). The later service loader supports explicit 2-layer CPU offload (layers 30/31, `lm_head` on GPU); a 10-episode spatial t0 smoke with that loader was 10/10, P50 6503 ms.

## L1: QLoRA Co-SFT Training

- Base: `SPAR-9B-CPT`, SHA256 `09bc6e6a66617a4a388daca0f9fe354b0a5824d22b6f088d81750e4c74f98493` (not re-uploaded; see `UPSTREAM.md`).
- Data: 500 official SPAR-CoSFT-Sim episodes, truncated to at most 18 images / 9 assistant turns for 24GB memory (raw dataset not re-uploaded).
- Training: 4-bit NF4 (double quant, bf16 compute), LoRA r=32 / alpha=64, gradient checkpointing, batch=1, grad_accum=8, max_len=16384, 150 optimizer steps.
- Loss (merged 150 steps): first-10 mean 0.3032 -> last-10 mean 0.2462 (-18.8%); final step 150 loss 0.2547; minimum 0.2253 (step 143).
- Throughput/memory: 7,886,128 tokens; median 517.2 tokens/s; PyTorch peak 21.82 GiB (run2 21.10 GiB); nvidia-smi total peak 24,189 MiB.
- Run1 stopped at step 76 from an external-process OOM and resumed from `checkpoint-50`; AdamW state was reset at the resume point. See `DEVIATIONS.md` and `outputs/l1_qlora/train_config*.json`.
- Final adapter (weights hosted on the HF Dataset): `outputs/l1_qlora/final` (331 MiB; SHA256 `7bb0a35c19b71a21e9138c88a83973c5f8dd9915734be73b96eac59383e1e63a`); merged BF16 model is on the HF Model repo.
- Adapter reload checks: synthetic 128-token forward finite loss 14.4184 (random labels; only load/finite check), 496 LoRA parameters; real 6,588-token episode forward loss 0.2684, peak 9.42 GiB (`outputs/l1_qlora/adapter_reload_real.json`).

## L1 A/B Comparison Status: Incomplete

The CPT vs CPT+QLoRA LIBERO comparison is **blocked, not completed**. Only one valid CPT arm shard exists (`eval_outputs/l1_compare/cpt/libero_spatial_t0.json`: 0/10, P50 6125 ms). The QLoRA arm and the remaining shards were not completed because CPT's long failed trajectories (45-60 turns) exceed 24GB VRAM without vision compaction. OOM/`RemoteDisconnected` events are recorded as technical failures in `eval_outputs/l1_compare/BLOCKER.md` and `eval_outputs/l1_compare/technical_failures/`; they are not model failures. No complete A/B conclusion is claimed.

## Repository Contents

- `l1/`: training, conversion, merge, adapter reload, metric and plotting code; see `l1/README.md`.
- `scripts/`: HF OpenAI-compatible server, L0/L1 evaluation runners, aggregation and statistical comparison scripts.
- `outputs/l1_qlora/`: training configs, loss curves, metrics, summaries and GPU records (adapter weights are on the HF Dataset).
- `eval_outputs/`: L0/L0_trend/L1_compare JSON results, summaries, old results preserved for provenance, and blocker/technical evidence.
- `logs/`: training, merge, L0/L1 evaluation and technical-failure logs.
- `spar-main/`: fixed upstream source snapshot; see `UPSTREAM.md` for source attribution and snapshot hash.
- `REPORT.md`, `STATUS.md`, `DEVIATIONS.md`, `PLAN.md`, `RESOURCE_LOCATOR.md`, `BLOCKER.md`, `REVIEW.md`, `UPSTREAM.md`.

## Scope and Attribution

This is a user-level reproduction, not an author-level retrain or the official RL checkpoint. Upstream SPAR code/data/model materials remain under their original license and attribution; `spar-main/LICENSE` and `spar-main/NOTICE` are preserved at the repository root. No self-made demo video is included; any upstream media in the source snapshot remains upstream material.
