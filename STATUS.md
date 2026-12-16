# 当前状态（2026-12-14）

## 验收口径

- L0 不要求逐位复现 99.5%；要求 4 个 suite 都保持高成功率、Long 相对略低、分项趋势接近官方。
- L0 正式精度统一使用 HF/transformers OpenAI 兼容服务；vLLM 0.19.x 只保留为吞吐参考。
- 协议：`MAX_TURNS=60`、4 suites × 10 tasks × 10 trials = 400 episodes、OSMesa、`--no-uuid-image-cache`。

## L0 最终结果

| Suite | Success | SR | 官方 |
| --- | ---: | ---: | ---: |
| libero_spatial | 100/100 | 100.0% | 99.6% |
| libero_object | 100/100 | 100.0% | 100.0% |
| libero_goal | 99/100 | 99.0% | 99.8% |
| libero_10 | 99/100 | 99.0% | 98.6% |
| **Overall** | **398/400** | **99.50%** | **99.5%** |

- 延迟：8,399 turns，P50 2770.5ms，P95 4030.3ms，mean 2732.5ms。
- GPU 峰值：22,311 MiB。
- 失败：Goal 1 条；Long t9/tr0 在 58 turns 触发预算上限。
- HF 服务：正式 L0 用 18GiB cap，权重 17.53GiB 全 GPU（0 层 offload）；后续修正为 2 层 CPU offload（layers 30/31，`lm_head` 留 GPU），10-episode spatial t0 smoke 100%、p50 6503ms；`libero_10` 使用 `M=8/W=6` vision compaction。

产物：

- `eval_outputs/l0_trend/`（40 分片）
- `eval_outputs/l0_trend_summary.txt`
- `eval_outputs/l0_trend_report.md`
- `eval_outputs/l0_pip_freeze.txt`
- `eval_outputs/l0_trend_gpu.csv`
- `logs/eval_l0_trend4.log`

## L1 最终结果

- 数据：官方 500 条 CoSFT 样本，截到 ≤18 图 / 9 turns，输出 `data/cosft_libero_jsonl/train_trunc18.jsonl`。
- 配置：SPAR-9B-CPT，4-bit NF4，LoRA r=32/α=64，gradient checkpointing，batch=1，grad_accum=8，max_len=16384，loss chunk 1024（续跑 512），150 steps。
- run1：`logs/l1_qlora_full.log` 到 step 76（step 50 loss 0.2648），因外部进程占 768MiB OOM；`checkpoint-50` 保留，metrics 保存为 `outputs/l1_qlora/train_metrics_run1.jsonl`。
- 续跑：`logs/l1_qlora_resume.log`，从 checkpoint-50 到 150（AdamW 状态重置）；step 51 loss 0.2783 → step 150 loss 0.2547，峰值 21.10GiB，507 tokens/s。
- 合并 150 步：首 10 步平均 loss 0.3032 → 末 10 步 0.2462（-18.8%）；min 0.2253（step 143）；总 tokens 7,886,128；吞吐中位数 517.2 tokens/s；PyTorch 峰值 21.82GiB。
- Adapter reload 通过：496 个 LoRA 参数，absmax 0.019384，finite loss 14.4184，reload 峰值 11.88GiB。
- 最终 adapter：`outputs/l1_qlora/final`，SHA256 `7bb0a35c19b71a21e9138c88a83973c5f8dd9915734be73b96eac59383e1e63a`。
- 曲线：`outputs/l1_qlora/loss_curve.png`、`loss_curve.csv`、`train_metrics_merged.jsonl`。
- 24GB 适配：bf16 SDPA、chunked LM loss、视觉特征 no_grad、PyTorch Gated DeltaNet fallback、关闭 Triton autotune。

## 结论边界

- L0 总体 99.50%，与官方 99.5% 一致；Long 99.0% 低于 Spatial/Object 的 100%，但比官方 98.6% 高 0.4pp，且与 Goal 并列。
- L1 是 150 步小规模方法验证，不是官方完整 Co-SFT 重训；数据截断与续跑偏离已记录。
- 偏离项见 `DEVIATIONS.md`，完整报告见 `REPORT.md`。
