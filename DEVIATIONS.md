# SPAR 复现偏离记录

## L0

| 项 | 官方/默认 | 本次设置 | 原因 |
| --- | --- | --- | --- |
| Hugging Face 下载源 | `huggingface.co` | `hf-mirror.com` | 当前网络解析/直连不稳定；镜像文件 SHA256 与目标一致。 |
| Python | `>=3.10` | 3.11.18 venv | `transformers==5.22.2` 与 `vllm==0.19.x` 需要 Python ≥3.11；未改系统 Python。 |
| PyTorch / CUDA | 未锁死 | torch 2.10.0+cu128 | vLLM 0.19.x 的 CUDA 12 构建依赖；所有 wheel 经过哈希校验。 |
| Transformers | 模型卡 5.22.2 | 5.22.2 | 唯一可识别 Qwen3.5 混合架构的已发布版本。 |
| vLLM | 官方 5090D 路径 | 0.19.1，仅吞吐参考 | 0.19.0/0.19.1 在 spatial t4 50 条均为 70%，同输入 HF 参考为 96%；vLLM 精度不作正式结论。 |
| L0 精度后端 | vLLM | HF/transformers + OpenAI 兼容服务 8003 | 避免 vLLM 0.19 的 Qwen3.5 精度损失；服务独占 GPU。 |
| 评测 turn 上限 | 技术报告 `Tmax=60`；脚本默认 35 | `MAX_TURNS=60` | 以技术报告为准；`Tmax=35` 的旧分片全部作废。 |
| 渲染 | 官方 Mesa llvmpipe 软件渲染 | 系统 Mesa OSMesa | `MUJOCO_GL=osmesa`、`PYOPENGL_PLATFORM=osmesa`、`LIBGL_ALWAYS_SOFTWARE=1`；同状态与 GPU EGL 图像 MAE≈1.0/255。 |
| HF 服务显存/offload | 官方 5090D 32GB | 正式 L0：18GiB cap，实际 0 层 offload（权重 17.53GiB 全在 GPU）；后续服务：17GiB cap + 显式 map，offload layers 30/31 两层，`lm_head` 留 GPU | 正式 run 时 18GiB 足以容纳全部 BF16 权重；按用户要求补做 2 层 offload 并验证，10-episode smoke 100% / p50 6503ms；正式 400 条未用慢配置重跑。 |
| Long suite vision compaction | 官方长时程服务 M=8/W=6 | `--compact-window 6 --compact-stride 8`，仅 `libero_10` | 按官方 `AnchoredCompactionConfig(period_m=8, recent_window_w=6)`；其余 suite 不启用。 |
| FLA / CUDA allocator | 未指定 | `flash-linear-attention==0.6.1`，`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | 修复 HF 服务在 object t6/t8 的 OOM；重跑后两片均 100%。 |
| causal_conv1d | 可选优化 | 未安装，使用 reference PyTorch fallback | 服务日志明确 fallback；正确性不受影响，仅推理略慢。 |

## L1

| 项 | 官方/默认 | 本次设置 | 原因 |
| --- | --- | --- | --- |
| 训练阶段 | Co-SFT（CPT→RL 中间阶段） | QLoRA 小规模验证，基座 SPAR-9B-CPT | 使用者级复现；4090D 24GB 不做作者级全参重训。 |
| 精度 | BF16/FP8 依硬件 | 4-bit NF4 + bf16 compute | QLoRA；4090D 无官方 5090D FP8/megakernel 路径。 |
| LoRA | 无（全参） | r=32，alpha=64，dropout=0.05 | 24GB 显存与用户级复现目标。 |
| 数据 | 官方完整 episode，最多 278K context | 500 条官方样本，截到 ≤18 图 / 9 assistant turns | 24GB 下完整 10K+ token episode 即使 chunked loss 仍差 ~0.1–0.2GiB；截断保留 500 条真实样本，前 4 条实测 6.58–6.60K tokens。 |
| max_length | 16384 目标 | 16384（cap；实际截断后约 6.6K） | 保留配置上限；实际序列由 18 图/9 turn 截断决定。 |
| 训练 loss | 模型内置全量 logits + float loss | chunked causal-LM loss，1024 token/块，整段 checkpoint | 16K×248K fp32 logits 在 24GB 上必然 OOM；分块保持同一 cross-entropy 目标。 |
| attention dtype | 模型混合精度 | bf16 SDPA wrapper | `prepare_model_for_kbit_training` 把 norm 转 fp32，q/k/v 变 fp32 后 FlashAttention 不可用；SDPA 前转 bf16。 |
| 视觉塔 | 冻结 | image features 在 `no_grad` 下预计算，传 `mm_encoder_outputs` | 冻结视觉塔不参与 LoRA 梯度；减少激活峰值。 |
| Gated DeltaNet 实现 | FLA Triton kernel | 官方模块内纯 PyTorch fallback | FLA `chunk_gated_delta_rule` backward 在 24GB 上 Triton OOM；PyTorch fallback 可训练但更慢。 |
| Triton autotune | 默认开启 | 关闭基准，直接取第一个配置 | FLA autotune 在 24GB 上 benchmark OOM；不影响数学正确性。 |
| 训练步数 | 官方完整 Co-SFT | 150 steps，batch=1×grad_accum=8 | 用户要求的小规模验证；记录 loss/吞吐/显存，不宣称收敛等价。 |
| 续跑 | 单次连续训练 | run1 到 step 76 因外部进程占显存在 OOM；从 checkpoint-50 续跑，loss chunk 512，AdamW 状态重置 | 保留 run1 metrics；最终 adapter 来自 checkpoint-50 + 100 步续跑，总计 150 步。 |
| 训练后验证 | 官方完整评测 | 重新加载 LoRA adapter，短序列 forward + finite loss | 验证 adapter 可保存/加载；不在 L1 重跑 LIBERO-2000。 |
