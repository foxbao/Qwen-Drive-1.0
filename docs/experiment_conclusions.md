# 实验结论与后续路线

本文记录截至当前的本地实验结论。除特别说明外，NAVSIM 指本项目整理后的
`navsim_qwen_val.jsonl` 1006 个验证场景，指标是 open-loop ADE/FDE，不等价于官方
NAVSIM PDM/PDMS 闭环评测。

## 1. 已完成的主要结果

| 实验 | ADE (m) | FDE (m) | 说明 |
| --- | ---: | ---: | --- |
| 原始 `planner-sft` | 0.2717 | 0.5967 | 本地 baseline |
| NAVSIM Planning Expert full fine-tune | **0.2580** | **0.5708** | 完整 NAVSIM train split，1 epoch |
| NAVSIM-only VLM LoRA，expert frozen | 0.2687 | 0.5950 | 200-step pilot |
| QA-only VLM LoRA，expert frozen | 0.2743 | 0.6025 | 200-step pilot |
| NAVSIM + DriveLM + A-OKVQA shared LoRA | 0.2751 | 0.5980 | 200-step pilot，expert 也更新 |
| Stage 2 adapter + expert，100-scene pilot | 0.2808 | 0.6177 | 不作为正式 checkpoint |

NAVSIM-only LoRA 与完整 planner 微调的方向一致，说明规划数据更新 VLM 条件并不会天然
破坏规划。QA-only LoRA 在冻结 Planning Expert 时使 ADE 相对 NAVSIM-only 增加约 2.10%；
逐场景比较中 602 个场景变差、403 个变好、1 个持平。最差场景的误差主要沿纵向增长，
横向变化很小。

这组 paired 对照支持以下机制解释：DriveLM/A-OKVQA 的 QA loss 更新了共享 VLM LoRA，
从而改变 NAVSIM 场景的 VLM KV cache；固定的 Planning Expert 接收到不同条件后，规划
轨迹发生退化。它是有控制实验支持的因果线索，但仍不是官方闭环证明。

## 2. Alpamayo-style Stage 2 结论

当前已经验证了“加载 NAVSIM-only adapter、冻结 VLM 和 adapter、只训练 Planning Expert”
的代码机制。100 场景 pilot 的验证结果反而变差，原因更可能是小样本 expert 更新导致的
过拟合或学习率不合适，而不是 adapter 加载本身：

- 用完整 NAVSIM expert 与同一个 NAVSIM-only adapter 直接推理：ADE `0.2589`、FDE `0.5732`，
  与 base VLM 组合的 `0.2580/0.5708` 接近；
- 因此 100-scene Stage 2 checkpoint 不用于正式部署。

正式 Stage 2 应使用完整 NAVSIM train split，降低学习率，保留独立 validation，并在训练
完成后跑完整 1006 场景评估。当前实现仍是本地 open-loop 训练/评估，不声称复现官方
Alpamayo 或 NAVSIM 闭环配方。

## 3. 推荐的模型组织

规划路径推荐使用：

1. NAVSIM-only VLM LoRA adapter；
2. 完整 NAVSIM train split 训练得到的 Planning Expert；
3. direct 或 reasoning-conditioned 模式分别保存和评估，不能混用 cache。

QA 路径使用独立的 QA LoRA。不要把 QA-only adapter 合并进规划部署，也不建议继续扩大
当前均权 shared LoRA，除非先降低 QA 采样/损失权重并重新做 NAVSIM 与 VQA 的 paired 评估。

## 4. 阶段性条件记录（NAVTEST 完成前）

足够进行下一阶段的正式工程实验：

- GPU：NVIDIA A800-SXM4 80GB，当前空闲；
- 数据：NAVSIM train/val、DriveLM、A-OKVQA 均已整理，NAVSIM 为 9018/1006 scenes；
- 磁盘：`/cloud/cloud-ssd1` 约剩 681GB，系统盘约剩 287GB；
- 代码：训练、LoRA、配置化 launcher、open-loop 评估和回归可视化脚本已具备；
- 验证：Python 编译、LoRA 单元测试和已有 smoke test 已通过。

本节是 NAVTEST 数据与 metric cache 接通前的状态快照。当前状态见第 6 节：三种模型都已
完成全量 NAVTEST/PDM 评估。

## 5. 建议执行顺序

1. 以完整 NAVSIM split 做低学习率 Stage 2，保存独立 checkpoint。
2. 在同一 1006 场景上评估 base、NAVSIM-only adapter 和 Stage 2 三组结果。
3. 对 Stage 2 做逐场景回归检查，确认是否仍是纵向过拟合。
4. 继续完成 DriveLM held-out VQA 评估，并记录 QA adapter 的能力变化。
5. 下载并接通官方 navtest 后，再报告 PDM/PDMS 或闭环结果。

## 6. NAVTEST 对照和训练代码可用性（2026-09-28）

官方 NAVTEST 数据、地图和 metric cache 已经接通。Direct baseline、Stage2 full expert、
Reasoning full 三组都完成了相同 12,146 场景的推理与 PDM 评估。统一结果、组件指标和
逐场景差异见 [`model_comparison_2026-09-27.md`](model_comparison_2026-09-27.md)。逐场景审查
配置为 [`navtest_model_comparison.toml`](../configs/navtest_model_comparison.toml)，结果位于
`outputs/navtest-model-comparison/`，包括每组 pair 的全场景 CSV、summary 和最多 20 张
ADE 回归轨迹图。

配对结果概览：Stage2 相比 Direct 的 ADE 在 7,290 个场景变差、4,856 个变好，平均 ADE
增加约 2.15%；Reasoning 相比 Direct 的 ADE 在 6,420 个场景变好、5,726 个变差，平均
ADE 降低约 0.84%。Reasoning 的 PDM aggregate 分数最高，但只比 Direct 高约 0.0025；这
属于小幅差异，不能据此宣称统计显著或各类场景普遍更安全。抽看的最大回归图显示误差
随时间主要沿纵向拉大；它们没有相机/地图内容，原因仍需结合原始场景复核。

就“之后能接入自有数据继续训练”这个工程目标而言，当前已具备可实际运行的训练骨架，
而不是只有 demo：

- `scripts/train_planner.py` 支持冻结 VLM、训练 Planning Expert；配置可选择 direct 或
  reasoning-conditioned cache，也支持 checkpoint、验证和恢复。
- `scripts/train_vlm_lora_multitask.py` 支持 VLM LoRA 与 NAVSIM/DriveLM/A-OKVQA 多任务训练；
  Stage2 可加载并冻结 VLM adapter 后更新 expert。
- TOML 配置、launcher、NAVSIM open-loop 评估、官方 NAVTEST/PDM 评估和逐场景回归审查均已存在。
- NAVSIM 完整训练、Reasoning full、Stage2 full 以及三者的全量 NAVTEST/PDM 路径都实际跑通。

因此，作为可复用研究/工程训练框架，目标基本达成；但它还不是拿到任意自有数据即可
直接训练的通用产品。迁移到自有数据前，仍要实现数据适配器，把内部样本转换为项目的
scene JSONL 契约（相机帧和路径、ego history/status、导航命令、未来轨迹、有效 mask、
坐标系与时间采样），检查 train/validation/test 泄漏，并用少量真实样本跑数据读取、单步
反传和 checkpoint reload smoke test。然后还需确认自有数据的轨迹标签定义、坐标和采样率
是否与当前模型兼容，并为新数据定义可信的离线/闭环评测。当前训练目标仍是 NAVSIM 风格
Planning Expert/LoRA，不覆盖 VLM 全量微调、分布式训练、任意传感器结构或生产部署。

下一步不建议立刻再启动一轮训练。先从回归清单中结合图像/地图复核高影响场景，确认是
模型策略差异、标注/坐标处理还是预测误差；随后把这次自有数据接入检查项整理成数据适配
模板。这样既完成当前 benchmark 分析，也把框架迁移到内部数据所需的最后一段工作界定清楚。
