# L1: SPAR CoSFT QLoRA

## 数据链路

`SPAR-CoSFT-Sim` 的 `libero` 子集为 parquet：

- `messages`: JSON 字符串，system/user/assistant 多轮对话；image block 含 `image_index`。
- `images`: `list<struct{bytes, path}>`，JPEG bytes。
- `masked_turns`: 接触卡死、需要从交叉熵中屏蔽的 turn 索引。
- `replay_success`, `has_think`, `turn_n`, `image_n`。

转换命令：

```bash
cd .
.venv/bin/python l1/convert_cosft_parquet.py \
  --parquet data/cosft_libero/data/libero/*.parquet \
  --out-dir data/cosft_libero_jsonl \
  --limit 500
```

输出：

- `train.jsonl`：官方 `EpisodeSFTDataset` 格式；image block 改为 `{"type":"image","image":"images/xxx.jpg"}`。
- `images/`：解包后的 JPEG。
- `meta.masked_turns`：原样保留，官方 tokenizer 会设置 `loss_mask=0`。

24GB 单卡适配数据：

```bash
.venv/bin/python l1/truncate_cosft.py \
  --input data/cosft_libero_jsonl/train.jsonl \
  --output data/cosft_libero_jsonl/train_trunc18.jsonl \
  --max-images 18 --max-turns 9
```

保留 500 条，每条最多 18 张图 / 9 个 assistant turn；前 4 条实测 6,576–6,598 tokens。

真实数据验证结果：

- 2 条 episode 分别为 10,047 / 32,782 tokens，28 / 94 张图。
- 官方 `episode_tokens` 与 4×M-RoPE `position_ids` 正常。
- JSON 合成样本 506 tokens，132 个监督 token。

## 训练

```bash
bash l1/run_qlora_libero.sh
```

默认：SPAR-9B-CPT、4-bit NF4、LoRA r=32/alpha=64、gradient checkpointing、batch=1、grad_accum=8、max_len=16384、500 样本、150 步。

当前默认数据为 `train_trunc18.jsonl`；`max_len=16384` 仍是配置上限，实际序列由 18 图/9 turn 截断决定。训练脚本还启用了：

- `dtype=torch.bfloat16`
- bf16 SDPA wrapper（kbit norm 输出的 fp32 q/k/v 转 bf16，走 FlashAttention）
- chunked causal-LM loss（1024 token/块，整段 checkpoint）
- 视觉塔 image features `no_grad` 预计算
- PyTorch Gated DeltaNet fallback（FLA Triton backward 在 24GB 上 OOM）
- Triton autotune 关闭（直接取第一个配置）

显存控制：

- 默认 `max_len=16384`；当前数据已截到 ≤18 图 / 9 turn。
- 若显存充足可提高 `MAX_LEN` 或 `--max-images`；若不足降低 `MAX_LEN`/`LOSS_CHUNK`。
- 训练结束保存 LoRA adapter 到 `outputs/l1_qlora/final`。

输出：

- `outputs/l1_qlora/train_metrics.jsonl`：每步 loss、lr、grad_norm、tokens/s、step 时间、峰值显存。
- `outputs/l1_qlora/train_summary.json`：总 tokens、平均吞吐、训练峰值、adapter reload 结果。
- `outputs/l1_qlora/checkpoint-50/100/150`、`outputs/l1_qlora/final`。
- `outputs/l1_qlora_gpu.csv`：nvidia-smi 监控。

续跑与曲线：

```bash
RESUME_FROM="$PWD/outputs/l1_qlora/checkpoint-50" START_STEP=50 LOSS_CHUNK=512 \
  bash l1/run_qlora_libero.sh

.venv/bin/python l1/merge_metrics.py \
  --run1 outputs/l1_qlora/train_metrics_run1.jsonl \
  --resume outputs/l1_qlora/train_metrics.jsonl \
  --output outputs/l1_qlora/train_metrics_merged.jsonl

.venv/bin/python l1/plot_metrics.py \
  --metrics outputs/l1_qlora/train_metrics_merged.jsonl \
  --out-dir outputs/l1_qlora
```

实测（500 条，150 steps）：

- 首 10 步平均 loss 0.3032 → 末 10 步 0.2462；最终 step 150 loss 0.2547；最低 0.2253。
- 总 tokens 7,886,128；吞吐中位数 517.2 tokens/s；PyTorch 峰值 21.82GiB（续跑段 21.10GiB）。
- Adapter reload：496 个 LoRA 参数，absmax 0.019384，有限 loss 14.4184，reload 峰值 11.88GiB。
- 真实 episode reload（`l1/verify_adapter_real.py`）：6,588 input tokens / 618 supervised，loss 0.2684，峰值 9.42GiB；结果在 `outputs/l1_qlora/adapter_reload_real.json`。
- 最终 adapter：`outputs/l1_qlora/final`（331MiB），SHA256 `7bb0a35c19b71a21e9138c88a83973c5f8dd9915734be73b96eac59383e1e63a`。

## 自定义数据接入

把自有装配任务转换成同一 JSONL 结构即可：

```json
{
  "id": "my_task/episode_0",
  "suite": "my_suite",
  "task": "assemble_part",
  "embodiment": "my_robot",
  "turn_n": 2,
  "image_n": 4,
  "source": "sim:my_suite",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": [{"type": "text", "text": "{...state...}"}, {"type": "image", "image": "images/x_00000.jpg"}]},
    {"role": "assistant", "content": "```json\\n{...ΔEEF...}\\n```", "reasoning_content": "..."},
    {"role": "user", "content": [{"type": "text", "text": "{...state...}"}, {"type": "image", "image": "images/x_00001.jpg"}]},
    {"role": "assistant", "content": "```json\\n{...ΔEEF...}\\n```", "reasoning_content": "..."}
  ],
  "meta": {"masked_turns": []},
  "enable_thinking": true
}
```

必须保持 system → user → assistant 交替；assistant 只对 `content` 计算损失，`reasoning_content` 仅在 `enable_thinking=true` 时进入监督。

自有装配任务接入时，优先保持官方 episode 结构，只替换 `messages` 中的状态/动作和图像路径；若单条超过 24GB 可训练长度，用 `truncate_cosft.py` 按图像数/turn 数截断，并记录截断策略。
