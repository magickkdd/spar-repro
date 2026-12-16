# Review Notes

## Claims and Evidence

- L0 398/400 (99.50%) is from the official SPAR-9B-RL-LIBERO-Fast checkpoint using HF/transformers BF16, not from the QLoRA-trained merged model. vLLM 0.19.x was not used for formal precision conclusions (spatial t4 50 episodes: vLLM 0.19.0/0.19.1 70%, HF reference 96%).
- L1 training used 500 official CoSFT episodes truncated to at most 18 images / 9 assistant turns; the raw dataset is not re-uploaded. Run1 stopped at step 76 due an external-process OOM; the run resumed from checkpoint-50 to step 150, resetting AdamW state at resume. Loss/throughput/peak-memory values are measured from the merged 150-step metrics.
- L1 A/B comparison is incomplete: only CPT `libero_spatial` t0 (0/10, P50 6125 ms) is a valid shard. The QLoRA arm has not run. OOM and `RemoteDisconnected` events at 45-60-turn CPT trajectories are technical failures, not model failures and not evidence of a QLoRA effect.
- The merged model is BF16 9,409,813,744 parameters with zero remaining LoRA modules; the official 18 GB CPT weights are linked, not re-uploaded.
- No tokens, credentials, private absolute paths, raw training dataset, or venv/cache files are included in the uploaded artifacts. URLs in cards point to the public GitHub/HF targets and upstream sources.

## Historical Results

`eval_outputs/` preserves old/smoke/technical-failure results (including results obtained before final protocol choices). They are kept for provenance and must not be mixed with the final L0 400-episode trend numbers or reported as completed A/B results.
