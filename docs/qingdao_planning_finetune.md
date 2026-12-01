# Qingdao 数据微调 Qwen-Drive Planning Expert

本文记录如何把 `/home/baojiali/Downloads/qwen-drive/datasets/qingdao_8lidar_data`
（8-LiDAR 车、6 相机、~125 Hz 定位、2 Hz 同步传感器索引、3D box 标注）转换成
Qwen-Drive 的规划 scene JSONL，并启动 Planning Expert 微调。

对应论文的 **Stage 3**：冻结 VLM（Qwen3.5-4B），只训外接的 Planning Expert。
数据配方背景见 `docs/qwen_drive_data_recipe.md`。

## 0. 范围

| 做 | 不做 |
| --- | --- |
| Planning Expert SFT（3 视角 × 4 帧 → 50 waypoint） | Stage 1/2 的 BEV 感知头（需要 3D box → 占用/BEV 栅格重标注） |
| 可选 reasoning 条件化（无需标注，见 §7） | Stage 4 强化学习（需要偏好标注 / 奖励模型） |
| 相机 + 定位 → 规划监督 | 用 3D box 标签（本链路未使用） |

## 1. 数据映射

`scripts/build_qingdao_planning_scenes.py` 完成全部转换。

### 1.1 相机

按**光学朝向**选，不按安装位置命名（见 `docs/qingdao_camera_inference.md`）：

| Qwen-Drive view | 青岛相机 |
| --- | --- |
| `<FRONT VIEW>` | `front_image` |
| `<FRONT LEFT VIEW>` | `left_rear_image` |
| `<FRONT RIGHT VIEW>` | `right_rear_image` |

每路取 4 帧（t-1.5s / -1.0s / -0.5s / 0s），顺序必须
`FRONT → FRONT LEFT → FRONT RIGHT`，每路内部按时间排列 —— loader 只在图片总数
能被 3 整除时放行（`src/qwen_drive/benchmarks.py:99`）。

### 1.2 时序

- 传感器索引 `scene_*.json` 是 2 Hz（0.5 s 间隔），因此 4 帧历史正好 1.5 s。
- 定位是 ~125 Hz 独立流，按时间戳插值到 10 Hz（`read_localization` +
  `interpolate`）。
- 历史 16 点（1.5 s@10Hz）、未来 50 点（5 s@10Hz），与 NAVSIM 管线一致。

### 1.3 坐标约定

自车当前帧为原点：`x` 前、`y` 左、heading 正 = 左转。历史窗口的最后一帧恒为
`(0,0,0)`。这与 `DrivingScene` 的约定一致（`src/qwen_drive/scene.py:112`）。

### 1.4 nav_command：规则分类（无路网信号）

青岛记录里**没有路线/导航信号**，因此 `nav_command` 是从未来轨迹反推的弱标签：

```python
heading_end = future[-1, 2]   # 5 s 后的航向变化
lateral_end = future[-1, 1]   # 5 s 后的横向偏移
# |heading| >= 0.30 rad 或 |lateral| >= 1.5 m → 左/右，否则直行
```

阈值可用 `--angle-threshold` / `--lateral-threshold` 调整。
**这是一个里程计读出的事实，不是驾驶意图**：抢道、绕障、变道都会被记成"转向"，
而真正的路口转弯如果起步晚也可能被判成直行。用于 train 没有大问题（它只是条件
输入，不是被优化的目标），但**不要**把它当成导航意图的评测指标。

## 2. 构建

单帧 smoke（先目视一张图确认相机没错）：

```bash
python scripts/build_qingdao_planning_scenes.py \
  --batch 20251027_007 --record 202510270958_record --frame-index 20 \
  --nav-command auto --output outputs/qingdao-smoke/scenes.jsonl
```

全量（一条 JSONL 覆盖所有可读帧）：

```bash
D=/home/baojiali/Downloads/qwen-drive/datasets/qingdao_8lidar_data
python scripts/build_qingdao_planning_scenes.py --all \
  --dataset-root "$D" --output "$D/prepared/qingdao_qwen_all.jsonl"
```

`--dataset-root` 默认指向 `/cloud/cloud-ssd1/...`，与 `/home/baojiali/Downloads/...`
是同一棵目录（软链），打印出的路径会是解析后的真实路径。

其他开关：

| 参数 | 说明 |
| --- | --- |
| `--camera-subdir` | `camera`（默认）/ `camera_undist` / `camera_undist_cx`；去畸变版本几何更干净，但需确认与 NAVSIM 预处理的处理一致 |
| `--resize WxH` | 默认不写 `resized_width/height`，跟随 NAVSIM 管线（原图 snap 到 block 网格）。写死尺寸会与 `configs/navsim_*.toml` 的行为不一致 |
| `--nav-command` | `auto`（默认，规则分类）/ `straight` / `left` / `right`（强制常量） |
| `--limit N` | 只写 N 条，用于冒烟 |

侧车文件：`qingdao_qwen_all.stats.json`。

## 3. 构建结果（2026-10-12 全量）

```json
{"batches": 19, "records": 365, "records_unreadable": 44,
 "frames": 28623, "written": 23786,
 "too_short": 4714, "no_coverage": 123, "missing_image": 0, "error": 0}
```

- **23,786 条 scene / 358 个 record**。
- `too_short` 4,714：车尾 5 s 内的帧，凑不齐未来 50 点，正常丢弃。
- `no_coverage` 123：定位流没有覆盖完整历史/未来的窗口（开头几帧、或定位断档）。
- `missing_image` 0、`error` 0：所有写入的 scene 图片都存在。
- **`records_unreadable` 44** = 36 个 record 缺 `scene_*.json` 索引 + 8 个目录权限不足
  （含 `20251031_007`、`20251105_007`）。前者是采集没写索引，后者需修权限后重跑。
  409 个 record 目录 = 365 可读 + 44 不可读，账目平。

全量 nav 分布：

| nav_command | 条数 | 占比 |
| --- | ---: | ---: |
| GO STRAIGHT | 21,516 | 90.5% |
| TURN LEFT | 1,075 | 4.5% |
| TURN RIGHT | 1,195 | 5.0% |

`|y_end|` p50/p90/p99 = 0.13 / 1.19 / 3.09 m；`|heading_end|` p50/p90/p99 =
0.004 / 0.205 / 0.708 rad。长尾很薄：绝大多数窗口是近乎直线的跟车行驶。

## 4. 划分

按 `scene_token`（= `"{batch}-{record}"`）整段划分，避免相邻窗口既在 train 又在 val：

```bash
P=$D/prepared
python scripts/split_scene_file.py \
  --input "$P/qingdao_qwen_all.jsonl" \
  --train-output "$P/qingdao_qwen_train.jsonl" \
  --val-output "$P/qingdao_qwen_val.jsonl" \
  --val-fraction 0.1 --seed 3407
```

结果：**train 21,760 条 / 325 record**，**val 2,026 条 / 33 record**。

val 的 nav 分布是 94.8% / 2.6% / 2.6%（train 是 90.1% / 4.7% / 5.2%）。整个 val 只有
约 53 条左转 + 53 条右转，**转向指标的置信区间会很大**。如果要认真评转向，把
`--val-fraction` 提到 0.2 或按 nav 分层再抽样。

## 5. 训练

复用通用启动器，只需换 config：

```bash
# 先跑小样本 pilot
LIMIT=200 VAL_LIMIT=50 \
  CONFIG_FILE=configs/qingdao_planner_train.toml \
  bash scripts/run_navsim_planner_train.sh

# 全量
CONFIG_FILE=configs/qingdao_planner_train.toml \
  bash scripts/run_navsim_planner_train.sh
```

关键配置（`configs/qingdao_planner_train.toml`）：

- `image_root = "/"` —— JSONL 里存的是绝对路径，不需要复制图片。
- `learning_rate = 1e-5`，`batch_size = 1`，1 epoch。
- `conditioning_mode = "direct"`。

青岛车与 NAVSIM 训练分布差异极大（相机内参、安装位姿、视场角、道路形态、交通规则），
所以**先跑 pilot 看 loss 是否正常下降**，再决定要不要跑满。

## 6. 已知数据质量问题

- **jerk 不可信**：`docs/qingdao_trajectory_filter.md` 记录 jerk p50 ≈ 84 m/s³，
  是位置差分放大噪声的结果，不能用作舒适性指标，也不要据此过滤数据。
- **长尾薄**：90.5% 直行，转向样本合计不到 10%，且集中在少数 record。
- **44 个 record 不可读**（见 §3），会削弱某些批次的多样性。
- **`camera` vs `camera_undist`**：默认用 `camera`（与既有相机推理文档一致）。
  如果发现几何畸变影响收敛，可换 `--camera-subdir camera_undist` 重跑一次做对照。

## 7. reasoning 条件化（不需要额外标注）

这是本仓库一个值得注意的点：**reasoning 不是数据标签**。训练时冻结的 VLM
自己贪心生成一句话 rationale，其 KV cache 条件化轨迹损失
（`REASONING_REQUEST` 在 `src/qwen_drive/scene.py:55`，
`prefill_conditioned_vlm` / `_prefill_with_reasoning` 在 `src/qwen_drive/training.py`
与 `modeling_qwen_drive.py`）。所以青岛数据**不需要**生成任何 reasoning 文本就能开
reasoning 模式：

```bash
CONDITIONING_MODE=reasoning MAX_REASONING_TOKENS=96 \
  LIMIT=200 VAL_LIMIT=50 \
  CONFIG_FILE=configs/qingdao_planner_reasoning_train.toml \
  bash scripts/run_navsim_planner_train.sh
```

**但是**：当前 VLM 是 NAVSIM/欧洲域训出来的，对青岛图像生成的 rationale 质量
未知。先人工看几十条生成结果，如果内容不可用（胡说八道、认错路况），就用
`direct` 模式，等 VLM 视觉侧适配（LoRA 微调）之后再回到 reasoning 模式。

## 8. 评估

`scripts/eval_navsim.py` 面向 NAVSIM 场景，青岛 val 需要先适配（轨迹指标本身是
通用的：ADE / FDE / 轨迹合法性）。临时方案是直接在 val 上算 ADE/FDE 并可视化：

```bash
python scripts/visualize_qingdao_planning.py   # 已有脚本，可复用其画图逻辑
```

建议顺序：

1. 全量构建 → 目视抽查几条（相机朝向、轨迹贴合）。
2. `LIMIT=200 VAL_LIMIT=50` 的 train smoke，确认 loss 下降、无 shape 报错。
3. 在留出的 33 个青岛 val record 上算 ADE/FDE + 可视化。
4. 再决定是否扩展到 VLM LoRA 微调（Stage 2 路径）或 BEV 感知头（Stage 1 路径，
   需要把 3D box 转成占用/BEV 栅格）。

## 9. 相关文件

| 文件 | 作用 |
| --- | --- |
| `scripts/build_qingdao_planning_scenes.py` | 青岛 → planning JSONL 转换（本文件主角） |
| `configs/qingdao_planner_train.toml` | direct 条件化训练配置 |
| `configs/qingdao_planner_reasoning_train.toml` | reasoning 条件化训练配置 |
| `scripts/split_scene_file.py` | 按 scene_token 划分 train/val |
| `docs/qwen_drive_data_recipe.md` | Qwen-Drive 论文数据配方 |
| `docs/qingdao_camera_inference.md` | 相机朝向映射推导 |
| `docs/qingdao_trajectory_filter.md` | 轨迹窗口质量审计（jerk 不可信的来源） |
