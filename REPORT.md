# SPAR 使用者级复现报告

日期：2026-12-14  
工作站：Ubuntu 22.04，i9-14900K，125GB RAM，RTX 4090D 24GB（驱动 535.309，CUDA 12.2）  
项目根：`.`

## L0：官方 RL checkpoint 趋势评测

### 协议

- checkpoint：`models/SPAR-9B-RL-LIBERO-Fast`，SHA256 `c32cd0c48bedc1b59ffc67f556e1fe34144c8aa13d6066adee20011cd5782606`。
- 后端：HF/transformers OpenAI 兼容服务（端口 8003），BF16。正式 L0 用 `max_memory={0:"18GiB","cpu":"64GiB"}` + `device_map="auto"`；`SPAR-9B-RL-LIBERO-Fast` 参数 17.53GiB 全部在 GPU（0 层 CPU offload）。
- 服务 offload 修正：正式 L0 后补做并验证 2 层 offload：17GiB cap + 显式 device map，`model.language_model.layers.30/31` 在 CPU，`lm_head` 留 GPU。`scripts/verify_hf_offload_plan.py` 确认；10-episode `libero_spatial` t0 smoke 为 **100%（10/10）**，p50 **6503ms**（全 GPU 参考约 2.7s）。正式 400-episode 结果未用该慢速配置重跑。
- 评测：LIBERO 4 suites × 10 tasks × 10 trials = 400 episodes，`MAX_TURNS=60`。
- 渲染：`MUJOCO_GL=osmesa`、`PYOPENGL_PLATFORM=osmesa`、`LIBGL_ALWAYS_SOFTWARE=1`。
- 图像缓存：`--no-uuid-image-cache`。
- Long suite：官方长时程 vision compaction，`--compact-window 6 --compact-stride 8`（`AnchoredCompactionConfig(period_m=8, recent_window_w=6)`）。

### 结果

| Suite | Success | SR | 官方 | 差值 |
| --- | ---: | ---: | ---: | ---: |
| libero_spatial | 100/100 | 100.0% | 99.6% | +0.4 pp |
| libero_object | 100/100 | 100.0% | 100.0% | +0.0 pp |
| libero_goal | 99/100 | 99.0% | 99.8% | -0.8 pp |
| libero_10 | 99/100 | 99.0% | 98.6% | +0.4 pp |
| **Overall** | **398/400** | **99.50%** | **99.5%** | **+0.00 pp** |

- 延迟：8,399 turns，P50 **2770.5ms**，P95 **4030.3ms**，mean 2732.5ms。
- GPU 峰值：**22,311 MiB**（`eval_outputs/l0_trend_gpu.csv`）。
- JSON 解析失败：无；失败均为闭环预算或任务失败。

### 失败与趋势

- `libero_goal`：99/100，仅一个 trial 失败。
- `libero_10`：99/100，t9/tr0 在 58 turns 触发预算上限（`reason=budget`）。
- 总体与官方 99.5% 完全一致；4 个 suite 均保持 ≥99%，Long 为 99.0%，低于 Spatial/Object 的 100%，与官方 Long 最低的趋势一致，但点估计比官方 98.6% 高 0.4pp，且与 Goal 并列。该差异为 100 trials/suite 下的单 episode 量级，未做调参。

### 产物

- `eval_outputs/l0_trend/`：40 个 suite×task 分片 JSON。
- `eval_outputs/l0_trend_summary.txt`、`eval_outputs/l0_trend_report.md`。
- `eval_outputs/l0_pip_freeze.txt`：239 行环境锁。
- `eval_outputs/l0_trend_gpu.csv`、`logs/eval_l0_trend4.log`。
- `eval_outputs/l0_offload_smoke/libero_spatial_t0.json`：2 层 CPU offload 的服务冒烟（10/10，p50 6503ms）。
- `scripts/hf_openai_server.py`（显式 2 层 offload loader）、`scripts/verify_hf_offload_plan.py`。

## L1：Co-SFT QLoRA 管线

### 数据

- 官方 `SPAR-CoSFT-Sim` 的 `libero` 子集，3 个 parquet shard。
- 转换为官方 `EpisodeSFTDataset` JSONL：`data/cosft_libero_jsonl/train.jsonl`，500 条真实 episode + `images/`。
- 24GB 单卡适配：`l1/truncate_cosft.py` 将每条 episode 截到最多 18 张图 / 9 个 assistant turn，输出 `train_trunc18.jsonl`；500 条全部保留。前 4 条实测 6,576–6,598 tokens。

### 配置

- 基座：`models/SPAR-9B-CPT`，SHA256 `09bc6e6a66617a4a388daca0f9fe354b0a5824d22b6f088d81750e4c74f98493`。
- 4-bit NF4（double quant，bf16 compute）+ LoRA r=32 / alpha=64。
- gradient checkpointing，batch=1，grad_accum=8，`max_length=16384`，loss chunk=1024（续跑段 512）。
- AdamW，lr=1e-4，cosine，warmup=10，150 steps。
- 输出：`outputs/l1_qlora/`（`checkpoint-50/100/150`、`final`、`train_metrics.jsonl`、`train_summary.json`）。

### 运行时适配（详见 `DEVIATIONS.md`）

- `dtype=torch.bfloat16` 替代已弃用的 `torch_dtype`。
- bf16 SDPA wrapper：kbit 训练把 norm 转 fp32，q/k/v 需在 SDPA 前转回 bf16 才能走 FlashAttention。
- chunked causal-LM loss：backbone 只算一次 hidden states，lm_head 按 1024 token 分块并 checkpoint，避免 16K×248K fp32 logits。
- 视觉塔冻结：image features 在 `no_grad` 下预计算，走 `mm_encoder_outputs`。
- FLA Triton `chunk_gated_delta_rule` backward 在 24GB 上 OOM；训练改用官方模块内纯 PyTorch fallback，并关闭 Triton autotune 基准。

### 结果

- Smoke（1 step，4 条样本，6.6K）：loss 0.3078，PyTorch 峰值 20.84GiB，513.8 tokens/s，单步 12.8s。
- 正式训练 run1（500 条）：step 1 loss 0.3267 → step 50 loss 0.2648，PyTorch 峰值 21.82GiB；约 518 tokens/s，单步约 101.5s。
- run1 在 step 76 因工作站另一个进程占用 768MiB 触发 OOM；checkpoint-50 完好。从 checkpoint-50 续跑到 150（`--resume-from`，loss chunk 512，AdamW 状态在续跑点重置）。续跑 step 51 loss 0.2783，step 73 loss 0.2687，峰值 21.10GiB，525.7 tokens/s。
- 合并 150 步曲线：
  - 首 10 步平均 loss **0.3032** → 末 10 步平均 **0.2462**（-18.8%）。
  - 最终 step 150 loss **0.2547**，最低 0.2253（step 143）。
  - 总 tokens **7,886,128**；吞吐均值 504.7 tokens/s，中位数 517.2 tokens/s。
  - PyTorch 峰值 **21.82GiB**（run1；续跑段 21.10GiB，<22GiB）；nvidia-smi 设备总占用峰值 24,189 MiB（含桌面与 CUDA context，卡总量 24,564 MiB）。
- Adapter reload 前向验证：随机 128-token 合成输入，loss 14.4184（仅验证 finite，不与训练 loss 对比），496 个 LoRA 参数，`lora_absmax=0.019384`，logits `[127, 248320]`，reload 峰值 11.88GiB。
- 真实 episode reload（`l1/verify_adapter_real.py`）：6,588 input tokens / 618 supervised tokens，loss **0.2684**，496 个 LoRA 参数，absmax 0.019384，峰值 **9.42GiB**。

### 产物

- `outputs/l1_qlora/final/`：最终 LoRA adapter（331MiB）+ tokenizer/processor。
- `outputs/l1_qlora/final/adapter_model.safetensors` SHA256：`7bb0a35c19b71a21e9138c88a83973c5f8dd9915734be73b96eac59383e1e63a`。
- `outputs/l1_qlora/checkpoint-50/100/150/`。
- `outputs/l1_qlora/train_metrics_merged.jsonl`（150 步）、`train_metrics_run1.jsonl`、`train_metrics.jsonl`（51–150）。
- `outputs/l1_qlora/train_summary.json`、`loss_curve.csv`、`loss_curve.png`。
- `outputs/l1_qlora/adapter_reload_real.json`。
- `outputs/l1_qlora/pip_freeze.txt`、`gpu_info.txt`、`outputs/l1_qlora_gpu.csv`。

## 复现边界

- 未改模型结构、tokenizer、L0 评测协议；L0 只使用官方 checkpoint 和官方 compaction 参数。
- vLLM 0.19.x 的精度结果不作为正式结论；它只保留为吞吐参考。
- L1 的截断、chunked loss、纯 PyTorch delta-rule 是 24GB 单卡适配，不是官方 5090D 配置的等价重训。
