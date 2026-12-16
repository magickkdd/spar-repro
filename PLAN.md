# SPAR 使用者级复现计划（已完成）

## 验收口径（已调整）

- L0：官方 RL checkpoint，4 suites × 10 tasks × 10 trials = 400 episodes，复现高成功率/Long 略低趋势；不要求精确 99.5%。
- L1：官方 CoSFT 真实数据，4-bit QLoRA 小规模训练验证 loss、显存、吞吐、LoRA 保存/加载。

## L0

- 官方代码 `spar-main/`、RL/CPT checkpoint 已就位并校验 SHA256。
- HF/transformers 参考后端完成 400 episodes：**398/400 = 99.50%**。
- 分项：Spatial 100.0%、Object 100.0%、Goal 99.0%、Long 99.0%。
- 延迟 P50 2770.5ms / P95 4030.3ms；GPU 峰值 22,311 MiB；环境 lock 已保存。
- 正式 L0 用 18GiB cap（权重 17.53GiB，全 GPU）；后续服务 loader 已补做 2 层 CPU offload（layers 30/31），10-episode smoke 100%、p50 6503ms。
- `libero_10` 使用 `--compact-window 6 --compact-stride 8`（官方 M=8/W=6）。

## L1

- 官方 500 条样本转换为 JSONL；为 24GB 适配截到 ≤18 图 / 9 turns，500 条全部保留。
- SPAR-9B-CPT，4-bit NF4，LoRA r=32/α=64，gradient checkpointing，batch=1×grad_accum=8，max_len=16384，150 steps。
- 首 10 步平均 loss 0.3032 → 末 10 步 0.2462；总 7,886,128 tokens；吞吐中位数 517.2 tokens/s；PyTorch 峰值 21.82GiB。
- Final adapter：`outputs/l1_qlora/final`；合成 128-token 与真实 6,588-token episode 重载前向均通过。

## 交付

- 报告：`REPORT.md`、`STATUS.md`、`DEVIATIONS.md`、`l1/README.md`。
- L0：`eval_outputs/l0_trend/`（40 分片）、`eval_outputs/l0_trend_report.md`、`eval_outputs/l0_pip_freeze.txt`。
- L1：`outputs/l1_qlora/`（final、checkpoint-50/100/150、metrics、loss curve、summary）。
- 自定义数据接入：`l1/README.md` + `l1/truncate_cosft.py`。
