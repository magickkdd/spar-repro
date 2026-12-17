# L1 A/B 对照进度与观察（compacted vision）

日期：2026-12-18  CST

## 状态：对比不完整，**不可下结论**

本文件只记录已完成分片与趋势观察。由于 CPT `libero_goal_t4` 分片被中止（仅 7/10，无 JSON），且 QLoRA `libero_spatial_t6` 有 5 条技术失败，A/B 对照未完整跑完，**不能宣称 QLoRA 有效果或任何最终结论**。

## 协议

- A：`models/SPAR-9B-CPT`；B：`models/SPAR-9B-CPT-QLoRA-Merged`（merge 后 BF16）。
- HF/transformers BF16 OpenAI 服务，`MAX_TURNS=60`，temperature=0，OSMesa，`--no-uuid-image-cache`。
- 非 long suite 也使用官方 `M=8/W=6` anchored vision compaction（`--compact-window 6 --compact-stride 8`），用户已批准；这偏离 L0 的“仅 Long 启用”，记录于 DEVIATIONS。
- tasks 0/4/6 × 10 trials，trial 初始状态固定（`seed(7)` + `init_states[trial_id]`）。

## 已完成分片（每个 x/10）

| 分片 | CPT | QLoRA | 配对完整 | 备注 |
| --- | ---: | ---: | --- | --- |
| libero_spatial_t0 | 0/10 | 0/10 | 是 | 均稳定，无 OOM |
| libero_spatial_t4 | 0/10 | 0/10 | 是 | QLoRA 长失败轨迹 60 turns |
| libero_spatial_t6 | 0/10 | 0/10* | 否 | *QLoRA 仅 5 条有效，5 条 `RemoteDisconnected`/`URLError` 技术失败 |
| libero_object_t0/t4/t6 | 0/10 | - | - | 仅 CPT 完成 |
| libero_goal_t0 | 0/10 | - | - | 仅 CPT 完成 |
| libero_goal_t4 | 0/7（日志） | 2/10 | 否 | CPT 被中止，无 JSON；QLoRA tr1、tr2 成功 |

## 配对差值（仅完全配对分片）

`libero_spatial_t0` + `libero_spatial_t4`：CPT 0/20，QLoRA 0/20，差值 0 pp，无 discordant pairs。

`libero_goal_t4`（仅 QLoRA 有完整分片，CPT 只 7/10）：QLoRA 2/10（20%），tr1、tr2 成功；CPT 未配对，**不能据此得出 QLoRA 有效**。

## 显存 / 延迟 / 上下文压缩

- GPU 峰值：CPT 21,806 MiB，QLoRA 22,010 MiB（均 <24 GB，无 OOM；此前无 compaction 时 45–60 turns 轨迹在 23.03 GiB 就 OOM）。
- P50/P95 延迟：CPT spatial t0 5767/6477 ms；QLoRA spatial t0 6621/7633 ms，spatial t4 6494/7348 ms，goal t4 6488/7452 ms。
- prompt token 压缩证据：各分片最大 prompt 在 11,927–17,302，中位 7,828–11,113；compaction 在第 8 个边界后把 prompt 从 ~17K 压回 ~8–9K，证明上下文被限制。

## 技术失败

- QLoRA `libero_spatial_t6`：tr5 在 turn 28 收到 `RemoteDisconnected`（服务被外部停止），tr6–tr9 连接被拒；共 5 条技术失败，不计入模型失败。
- CPT `libero_goal_t4`：评测在 7/10 时被中止（本次整理操作），无完成分片。

## 明确限制

- 样本量小（完全配对仅 20 episodes/arm），无法进行有意义的统计检验。
- `libero_goal_t4` 的 QLoRA 2/10 是单点观察，不构成效果证明。
- 未运行 object 的 QLoRA 臂、goal 的 CPT 完整臂、libero_10；未修改模型/tokenizer/谓词/评测协议。
