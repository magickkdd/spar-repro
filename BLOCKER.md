# L1 QLoRA A/B 对照：技术阻塞报告

日期：2026-12-15 06:40 CST

## 已完成

- CPT `models/SPAR-9B-CPT/model.safetensors` SHA256 已核对：
  `09bc6e6a66617a4a388daca0f9fe354b0a5824d22b6f088d81750e4c74f98493`。
- Adapter `outputs/l1_qlora/final` 存在；`adapter_config.json` 为 LoRA r=32 / alpha=64；训练脚本为 4-bit NF4（`load_in_4bit=True, bnb_4bit_quant_type="nf4"`）。
- `l1/merge_adapter.py` 已将 adapter merge 回 BF16 CPT：
  - 输出：`models/SPAR-9B-CPT-QLoRA-Merged`
  - `merge_summary.json`：`lora_modules_remaining=0`，9,409,813,744 parameters，dtype `torch.bfloat16`。
- A/B 评测框架已就绪：
  - `scripts/eval_l1_compare.sh`（A/B 顺序起服务、4 suites、tasks 0/4/6、10 trials，分片续跑）
  - `scripts/summarize_l1_compare.py`（配对差值、McNemar exact、paired bootstrap 95% CI、JSON 解析率、P50/P95、GPU 峰值）
- A 臂已有 1 个有效分片：`eval_outputs/l1_compare/cpt/libero_spatial_t0.json`，2 层 offload，0/10 成功（26 turns 左右 budget/reached），p50 6125.44ms，wall 1633.2s。

## 阻塞现象（CPT 长失败轨迹 OOM）

CPT 基座在 spatial task 4 不成功时会持续跑到 45–60 turns；在 24GB 4090D 上，full history 的 BF16 9B + 上下文/FLA workspace 超过显存。已实测：

| 配置 | 单 trial 结果 |
| --- | --- |
| 18GiB，0 层 offload | turn 39 OOM（申请 184MiB，free 123.8MiB，进程 22.35GiB；当时另有 dawn_sim 618MiB） |
| 17GiB，2 层 offload，`empty_cache` | turn 45 OOM（申请 248MiB，free 206MiB，进程 23.03GiB；dawn_sim 已退出） |
| 17GiB，3 层 offload，`empty_cache` | turn 48 OOM（申请 264MiB，free 208MiB，进程 23.03GiB） |
| 2 层 offload + embedding CPU offload | turn 45，accelerate hook 搬运时 OOM |
| 2 层 offload + 官方纯 PyTorch Gated DeltaNet fallback | turn 28 OOM（申请 314MiB） |

所有 OOM/`RemoteDisconnected` 已按技术失败处理，未计入 CPT 模型失败；证据日志在
`eval_outputs/l1_compare/technical_failures/` 与 `logs/hf_server_test_t4*.log`。

## 根因

- 协议 `MAX_TURNS=60` 且 spatial/object/goal 未启用 vision compaction；CPT 基座失败轨迹会到 45–60 turns，上下文持续增长。
- 9B BF16 权重 + 长上下文/FLA workspace 在 24GB 卡上即使 3 层 CPU offload 仍达 23.03GiB。
- 官方 serving README 明确提供 anchored periodic vision compaction（M=8, W=6）用于 long-horizon 场景；L0 中仅 `libero_10` 启用了它。
- 期间工作站有外部 `dawn_sim` 进程占约 618MiB，但在其退出后的 2/3 层 offload 测试中 OOM 仍复现，因此不是唯一原因；未触碰该进程。

## 待你决定

1. **允许将官方 M=8/W=6 vision compaction 扩展到全部 suite（A/B 两臂一致）**：预计可在 2 层 offload 或全 GPU 下避免长上下文 OOM，评测可在合理时间完成；但这会偏离 L0“仅 Long 启用 compaction”的协议，需要你明确批准。
2. **保持协议不变，继续提高 offload 层数（4–6 层）**：可能仍接近显存边界，且每 turn 延迟会显著增加，预计需要很多小时。
3. **保持协议不变，改用更大显存 GPU**。

当前所有本次 A/B 评测/HF 服务进程已停止；GPU 424MiB（无本次任务占用）。
