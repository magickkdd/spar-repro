# SPAR 使用者级复现：资源定位

## 结论

- 官方代码已公开：`https://github.com/manyuan97/spar`。无需退回 PEAR；PEAR 仅作为 SPAR 致谢的上游项目。
- RL checkpoint：`manyuan97/SPAR-9B-RL-LIBERO-Fast`，`sha=687eef37396ac265732b496f26148beadee94365`，最后修改 `2026-12-11T01:26:34Z`。
- CPT checkpoint：`manyuan97/SPAR-9B-CPT`，`sha=a242de20996b5399d58367fe43dc2bf719de2792`，最后修改 `2026-12-11T01:01:43Z`。
- Co-SFT 数据：`manyuan97/SPAR-CoSFT-Sim`，`sha=0dc523d2169d12942f64d3dd0b8bbe1c687eed3f`，最后修改 `2026-12-11T07:47:37Z`。
- 两个 9B checkpoint 各约 `18.84 GiB`（BF16 参数 9,409,813,744 + 配置/tokenizer）。项目分区可用约 `280 GB`，满足 ≥60GB 要求。

## 网络与镜像

- 当前本地和 workstation 均无法解析 `huggingface.co`；`hf-mirror.com` 可访问。
- 下载统一使用 `https://hf-mirror.com/...`。这是下载源替换，不改模型/tokenizer/评测协议。
- GitHub `raw.githubusercontent.com` 间歇超时；仓库 zip 已下载并复制到工作站 `spar-main/`。
- GitHub REST API 遇到匿名限流，未用作权威来源；README 与源码来自 raw/zip。

## 官方模型卡要点

### SPAR-9B-RL-LIBERO-Fast

- 阶段：Stage 3，Online Multi-Turn RL，0-CoT Fast。
- Backbone：unmodified `Qwen/Qwen3.5-9B`，24 Gated DeltaNet + 8 Full-Attention，无额外 action head、无 vocab surgery。
- 控制：`<think>\n\n</think>` + direct JSON ΔEEF。
- 官方成绩：LIBERO-2000 overall `99.50%` (1990/2000)；Spatial `99.6%` / Object `100.0%` / Goal `99.8%` / Long `98.6%`。
- 官方延迟：单卡 RTX 5090D，`92.0 ms P50`，`7.8 GiB`。
- 推理注意：Fast 模式 prefill 到坐标冒号（`build_bpe_safe_json_prefill`），尾部不带空格，以匹配负数 BPE tokenization。

### SPAR-9B-CPT

- 阶段：Stage 1，Embodied Continual Pre-Training。
- 同样是 unmodified Qwen3.5-9B backbone。
- 用途：L1 的 Co-SFT 基座。

## 官方数据要点

- `SPAR-CoSFT-Sim` 只含仿真操作轨迹，排除 VLM 共训数据与真实机器人轨迹。
- 每条轨迹 deduplicated、closed-loop replay verified；动作是原生相对 `ΔEEF` JSON。
- 字段：`id`, `suite`, `task`, `embodiment`, `turn_n`, `image_n`, `frame_n`, `replay_success`, `has_think`, `masked_turns`, `messages` (JSON 多轮对话字符串), `images` (JPEG bytes 序列)。
- `libero` 子集：6,429 episodes，246,054 images，30 shards，约 `12.82 GiB`；适合 L1 小规模验证。
- 全量仿真数据约 `111.68 GiB`，L1 不需要全量下载。

## 官方代码要点

- 安装：`pip install -e ".[dev]"`；核心依赖下界：`torch>=2.4.0`, `transformers>=4.49.0`, `numpy>=1.24.0`, `pyyaml>=6.0`, `pillow>=10.0.0`。
- LIBERO 评测入口：`MODE=fast bash examples/eval/eval_libero.sh`。
- 官方默认 LIBERO-2000 协议：4 suites，`TRIALS_PER_TASK=50`，即 `4 * 10 * 50 = 2000` episodes。
- 评测客户端默认 `MAX_TURNS=35`、`TEMPERATURE=0.0`；输出包含逐 episode 成功率、p50/mean latency 和按 suite 汇总。
- 服务端默认：`PRECISION=fp8`，`MAX_MODEL_LEN=24576`，`GPU_MEM_UTIL=0.88`，`max_num_seqs=8`，开启 prefix caching / mamba cache align。
- 官方 RTX 5090D 服务依赖 SM120 (`sm_120a`) megakernel；本机 RTX 4090D 是 SM89，不能使用 megakernel 路径。L0 将按官方 README 的通用 vLLM 路径运行（`PRECISION=bf16` 或 `fp8`），具体选择以显存和兼容性测试为准，并记录偏离原因。

## 工作站现状

- SSH：`ssh workstation` 已验证，用户 `czx`，hostname `ubuntu-System-Product-Name`。
- GPU：RTX 4090D 24GB，驱动 `535.309.01`，当前已用约 `641 MiB`。
- CUDA toolkit：`/usr/local/cuda-11.1`、`/usr/local/cuda-11.8`；`nvcc` 不在默认 PATH。
- Python：`/usr/bin/python3` 3.10.12。
- 关键包：torch / transformers / vllm / datasets / peft / bitsandbytes / accelerate / mujoco / libero / huggingface_hub / pyarrow 均未安装。
- 官方仓库源码已复制到：`./spar-main`。

## 最终核对（2026-12-15）

- 实际环境：torch 2.10.0+cu128、transformers 5.22.2、vllm 0.19.1（仅吞吐参考）、HF/transformers 参考后端用于正式 L0；`pip freeze` 在 `eval_outputs/l0_pip_freeze.txt`。
- 官方 README 未锁死版本；实际版本选择与原因记录在 `DEVIATIONS.md`。
- 正式 L0 按调整后验收完成 400 episodes（4 suites × 10 tasks × 10 trials），按 suite×task 分片续跑已实现；未跑 LIBERO-2000。
- RTX 4090D 上未使用 SM120 megakernel；vLLM 0.19.x 因精度问题不作正式结论。
- 服务 offload：正式 L0 运行时 18GiB cap 实际 0 层 CPU offload；后续服务 loader 改为 2 层 offload（layers 30/31），10-episode smoke 100%、p50 6503ms。
