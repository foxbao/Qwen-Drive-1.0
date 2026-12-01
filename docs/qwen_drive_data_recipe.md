# Qwen-Drive-1.0 训练数据配方整理

本文整理 Qwen-Drive-1.0 技术报告（arXiv:2609.00111）公开的训练数据构成，并与本仓库
本地已经跑通的 NAVSIM 管线做映射，作为「用自有数据微调」时的对照基准。

## 0. 一句话总结

Qwen-Drive-1.0 的训练数据 = **公开驾驶数据集（重写 + 一致性过滤）** ＋ **用 Qwen 自家模型
从公开数据自动生成的衍生数据** ＋ **少量中国路采数据** ＋ **未具名的通用 VL 数据**。
它不依赖任何大规模私有车队数据。

## 1. 四个训练阶段与数据对应

| 阶段 | 训练内容 | 冻结/更新 | 主要数据 |
| --- | --- | --- | --- |
| Stage 1 | 感知头预训练 | 只训 BEV head，视觉/VLM 冻结 | nuScenes、OpenScene |
| Stage 2 | 感知 + VQA 联合训练 | 解冻视觉 + VLM 共享通路 | 感知数据 + 驾驶 VQA + 通用 VL |
| Stage 3 | Planning Expert 预训练 | 只训 Planning Expert，VLM 冻结 | NAVSIM、OpenScene、WOD-E2E、PAI-AV |
| Stage 4 | 强化学习 | 只训 Planning Expert，VLM 冻结 | NAVSIM、PAI-AV、WOD-E2E（带偏好标注） |

关键结构：**VLM（Qwen3.5-4B）始终是共享 backbone；Stage 3/4 冻结 VLM，只训外接的
Planning Expert。** 这也是本仓库 `scripts/train_planner.py` 做的事情。

## 2. 感知数据（Stage 1–2）

只用两个源，共用一个占用头、保留各自原生网格：

| 源 | 相机数 | 训练量 | 验证量 | 备注 |
| --- | --- | --- | --- | --- |
| nuScenes (+nuScenes-OccNet 占用标签) | 6 | 28K 关键帧 | 6K | 官方 split |
| OpenScene | 8 | 607K 帧 | 9K | 留出 16 个 log 平衡城市/时段 |

三任务，标签统一到共享空间：

- **3D 检测**：7 类（vehicle / bicycle / generic_object / pedestrian / traffic_cone / barrier / czone_sign），采用 OpenScene 粒度，nuScenes 类别向上合并。
- **语义占用**：10 类（上述 7 类 + driveable + background + empty）。
- **BEV 地图**：以自车为中心 `x∈[-30,30] m`、`y∈[-15,15] m`、0.15 m 分辨率栅格化为 400×200。

空间对齐策略：不重采样标签，而是**保留两源各自的原生占用网格，在预测特征层用一次
可微三线性采样做对齐**。

## 3. 视觉-语言（VQA）数据（Stage 2）

### 3.1 公开驾驶 VL 数据集（24 个）

CODA-LM、DRAMA、DriveAction、DriveGPT4、DriveLM、DrivingVQA、Impromptu VLA、LingoQA、
MapLM、MM-AU、NAVSIM-ReCogDrive、NuInstruct、NuPlanQA、nuScenes-MQA、nuScenes-QA、
PhysicalAI-AV 的 OOD reasoning 子集、OmniDrive、ROADWork、Senna、STSBench、SURDS、
SUTD-TrafficQA、Talk2Car、WaymoQA。

处理流程：

1. **Qwen3.5-Plus 重写**每个 prompt/response 到统一对话格式（多选题大部分转开放式，保留一部分）。
2. **Qwen3.5-Flash 一致性过滤**：判断重写后与原始标注是否语义一致。
3. 结果：**5.53M → 3.09M（保留率 55.9%）**。
4. 构图分布：61.6% 多视图 / 20.1% 单视图 / 10.1% 单视图时序 / 4.4% 多视图时序 / 3.7% 视频。

### 3.2 自建三块（补公开数据短板）

1. **Planning reasoning（CoC）**：从 **NAVSIM + Waymo + PAI-AV** 的轨迹用规则分类器导出
   纵/横向动作先验，再用 **Qwen3.7-Plus** 生成 CoC trace，多级 judge 审计（动作是否匹配
   GT 轨迹、因子因果角色、剔除泄露未来信息），稀有场景优先采样。两种输出格式：只含
   reasoning，或 reasoning + JSON 轨迹。
2. **相机排序**：打乱环视图像、去掉视角标签，模型自己认前视并恢复顺时针顺序。
3. **In-house 感知 QA**：**30K 条中国路采**，红绿灯 grounding + 3D 检测。

### 3.3 通用 VL 数据

论文未点名来源，只说是「general-purpose vision-language data」，作用是防止灾难性遗忘。

### 3.4 Stage 2 混合比例

| | 重复前（1.54M） | 重复后（有效） |
| --- | ---: | ---: |
| 3D 感知 | 9.7% | 12.7% |
| 通用 VL | 26.0% | 31.0% |
| 驾驶 VL | 64.3% | 56.3% |

公开驾驶数据超过预算，每个源按任务/题型分层抽样约 20%。

## 4. 规划数据（Stage 3）—— 数字最清楚

| 源 | 样本数 | clip 数 |
| --- | ---: | ---: |
| NAVSIM + OpenScene | 890K | 2.5K |
| WOD-E2E | 557K | 2K |
| PAI-AV | 1.38M | 156K |
| **合计** | **2.83M** | — |

- 其中带 planning-reasoning trace 的条件样本：**685K（24.2%）** = NAVSIM 78K + WOD-E2E 142K
  + PAI-AV 465K，其余 75.8% 的 `r = ∅`。
- NAVSIM 与 OpenScene 都派生自 nuPlan，但因 ego-motion 分布不同当**两个独立源**。
- PAI-AV 过大，每个 clip 只均匀保留少量帧。
- 每例输入：前 / 前左 / 前右 三路相机 × 4 个时刻（当前 + 3 历史，0.5 s 间隔）。
  历史图 320p、当前图 720p。
- 轨迹：50 waypoint，5 s @ 10 Hz。归一化尺度 `x/165 m`、`y/25 m`、`θ/(π/2)`。
- WOD-E2E 原始 4 Hz，用自然三次样条插值到 10 Hz。

## 5. 强化学习数据（Stage 4）

- **15K NAVSIM 场景**（navtrain，按导航指令均衡）
- **15K PAI-AV 场景**
- **479 个 WOD-E2E 场景**（带 rater-preference 标注）
- 奖励：NAVSIM 用 PDMS、WOD-E2E 用 RFS，各自再加一个共享位移项。
- 每场景采样 G=8 条 reasoning trace，独立条件化 8 条轨迹 rollout。

## 6. 与本仓库本地管线的映射

本仓库已经实现的 `Planning Expert` 微调链路对应论文的 **Stage 3**：

| 论文 Stage 3 要素 | 本仓库对应 |
| --- | --- |
| Planning scene 输入契约 | `src/qwen_drive/scene.py` `DrivingScene` + `src/qwen_drive/benchmarks.py` `read_scene_file` |
| NAVSIM → JSONL 转换 | `scripts/build_navsim_qwen_scenes.py` |
| 训练 train/val 划分 | `scripts/split_scene_file.py`（按 `scene_token` 划分防泄漏） |
| Planning Expert 训练 | `scripts/train_planner.py` + `configs/navsim_planner_train.toml` |
| 评测 | `scripts/eval_navsim.py` |

用自有数据（青岛 8-LiDAR）落地 Stage 3 的完整步骤见
[`docs/qingdao_planning_finetune.md`](qingdao_planning_finetune.md)。

### 6.1 JSONL scene 契约（每行一条）

```json
{
  "messages": [{"role": "user", "content": [ ...图片与文本... ]},
               {"role": "assistant", "content": []}],
  "meta_info": {"token": "...", "scene_token": "...", "cam_order": [...], ...},
  "trajectory": {
    "hist_traj_10hz":          "[16, 3]  (x, y, heading)",
    "hist_vel_10hz":           "[16, 2]",
    "hist_acc_10hz":           "[16, 2]",
    "future_traj_10hz":        "[50, 3]  5s@10Hz",
    "future_valid_mask_10hz":  "[50]",
    "ego_status": {"ego_velocity": "[2]", "ego_acceleration": "[2]",
                   "driving_command": "[4] one-hot"},
    "nav_command": "0=straight / 1=left / 2=right"
  }
}
```

### 6.2 硬性约束（loader 会检查）

- `messages[0].content` 里图片总数必须是 3 的整数倍（三路视图等分）；顺序为
  `<FRONT VIEW>` → `<FRONT LEFT VIEW>` → `<FRONT RIGHT VIEW>`，每路内部按时间排列。
- `content` 里**最后一个 text 项**才被当作 instruction（`benchmarks.py:122`）。
- 历史轨迹默认 16 点（`num_history_points`），未来 50 点。
- 相机 view 名固定为 `CAMERA_VIEWS = ("<FRONT VIEW>", "<FRONT LEFT VIEW>", "<FRONT RIGHT VIEW>")`。
- `resized_width` / `resized_height` 是**可选**字段；不写就用原图 snap 到 block 网格
  （NAVSIM 管线不写，青岛 smoke 脚本写死 448×358）。

## 7. 与 Alpamayo-R1 / 1.5 的对照

| | Alpamayo-1.5 | Qwen-Drive-1.0 |
| --- | --- | --- |
| reasoning 数据量 | **700K** 视频片段带 CoC | **685K** planning-reasoning trace |
| reasoning 标注方式 | ~90% GPT-5 自动 + ~10% 人工 | Qwen3.7-Plus 生成 + 多级 judge 审计 |
| 底层数据 | **80,000 小时自采私有车队数据**（2,500 城 / 25 国） | 公开数据集 + 公开数据衍生 |
| 公开数据角色 | PAI-AV 只是评测集（644/920） | 公开数据是训练主力 |

**要点**：Alpamayo 的 700K CoC 建在私有 8 万小时数据上；Qwen-Drive 的 685K reasoning
是从公开数据（NAVSIM/Waymo/PAI-AV）用自家 VLM 蒸馏出来的。前者封闭、量大；后者开放、
更依赖自动化标注质量。

## 8. 参考

- [Qwen-Drive-1.0: An Initial Step towards a Vision-Language Foundation Model for Autonomous Driving](https://arxiv.org/abs/2609.00111)
- [Alpamayo-R1: Bridging Reasoning and Action Prediction for Generalizable Autonomous Driving in the Long Tail](https://arxiv.org/abs/2511.00088)
