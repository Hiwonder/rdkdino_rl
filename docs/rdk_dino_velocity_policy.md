# RDK_Dino 行走策略（Velocity）续训与低熵收口记录

本文档记录 `Mjlab-Velocity-Flat-RDK_Dino` 从 Wonderduck 045 历史基线（`model_222750.pt`）迁移并续训至当前 RDK_Dino 硬件（`70.stp` 几何 + 最新称重模型 + 013/004 M6 BAM 标定）的**物理差异诊断、续训适配方案、两阶段训练轨迹、34 项 CPU MuJoCo + BAM M6 压测结果以及可复用训练与 Colab 运维经验**。

> **核心结果**：保持 61D 观测 / 14 路动作契约与 26 项奖励权重**完全不变**，仅叠加 3 项物理修正并采用**两阶段续训（Stage 1 `entropy_coef=0.01` 探索 1,000 轮 + Stage 2 `entropy_coef=0.002` 低熵收口 600 轮）**，最终版本 **`model_224350.pt` / `velocity.onnx`** 在 34 项 CPU MuJoCo + BAM M6 标称与 895 g 低压低摩擦压测中取得 **34/34 存活、0 自碰撞**：
> - 标称 `FWD_0.25 / 0.30 / 0.35 / 0.40` 速度分别提升 **+29.9% / +40.2% / +41.8% / +45.3%**（`FWD_0.30` 精确达 **`0.300 m/s`**、偏航 **`-0.003 rad/s`** 降 **95%**）；
> - 895 g 实称低压低摩擦压力工况（`6.8 V / 压降 0.15 / 脚垫 μ=0.50, 脚壳 μ=0.25 / IMU -5°`）下，`PUSH_B0.40` 后推最大倾角从 **`17.6°` 骤降至 `6.8°`（-61%）**，`FWD_0.30–0.40` 提速 **+30%～38%** 且偏航降 **80%～89%**；
> - Stage 2 低熵收口把动作探索标准差 `std_mean` 从 `0.0984` 压回 `0.0576`，训练平均奖励从 `174.2` 跃升至 **`200.1`**，大步长舵机跳变占比从 **`20.5%` 降至 `4.2%`（-80%）**，头部瞬时横滚误差降至 **`1.35°`**。

---

## 1. 部署契约与已合入产物

### 1.1 策略接口契约（严格兼容实机运行时）
| 项目 | 规格 |
| --- | --- |
| 任务 ID | `Mjlab-Velocity-Flat-RDK_Dino`（基线 [rdk_dino_velocity_env_cfg.py](../src/mjlab_microduck/rdk_dino/tasks/rdk_dino_velocity_env_cfg.py) + 续训叠层 [velocity_continuation.py](../src/mjlab_microduck/rdk_dino/tasks/velocity_continuation.py)） |
| 策略网络 | 3 层 MLP `512-256-128 ELU` + 内嵌 61D 观测归一化（确定性导出 ONNX，无动作低通滤波） |
| 输入 / 输出 | `obs [1, 61]` → `actions [1, 14]`（50 Hz 控制，`dt=0.005 s × decimation=4`） |
| 61 维观测布局 | 48 维本体观测 + `[twist(3), head_pose(4), body_pose(6)]` |
| 14 路舵机顺序 | `left_hip_yaw, left_hip_roll, left_hip_pitch, left_knee, left_ankle, neck_pitch, head_pitch, head_yaw, head_roll, right_hip_yaw, right_hip_roll, right_hip_pitch, right_knee, right_ankle` |
| 动作缩放与参考 | `action_scale = 1.0`，`default_joint_pos == policy_joint_reference`（RDK_Dino HOME） |
| 碰撞与执行器 | `collision_profile = walk`（2 橡胶脚垫 + 44 脚壳/脚趾凸包 + 5 自碰撞件），013/004 M6 BAM 标定（`kp_fw = 15.0`，`vin = 7.7 V`，`vin_range = (6.4, 8.4) V`，官方延迟，标定 `SHA256 = dc24ebc6...`） |

### 1.2 仓库已合入产物与本地归档
| 角色 | 文件路径 | 更新轮次 | SHA256（前 16 位） | 说明 |
| --- | --- | ---: | --- | --- |
| **当前首选部署 ONNX** | [velocity.onnx](../training/rdk_dino/policies/velocity.onnx) | 224,351 | `c6a77ca2520986d2` | 9 个 Actor MLP/均值张量与 `model_224350.pt` 逐 bit 一致 |
| **当前训练检查点** | [model_224350.pt](../training/rdk_dino/checkpoints/velocity/model_224350.pt) | 224,351 | `9c6303bb9d1589f7` | `step = 5,384,424`，`lr = 1.71e-4`，`std_mean = 0.0576` |
| **续训配方快照** | [velocity_rdk_dino_224350.json](../training/rdk_dino/source-configs/velocity_rdk_dino_224350.json) | 224,351 | — | 来自 A100 Stage 2 实际 `params/env.yaml` 与 `agent.yaml` |
| **历史基线备份** | [model_222750.pt](../training/rdk_dino/checkpoints/velocity/model_222750.pt) | 222,751 | `06112756555f8458` | Wonderduck 045 起点（原 ONNX `b3e3d59a9579456f`），保留于 `provenance.json` `backup` |

完整哈希与谱系清单见 [training/rdk_dino/provenance.json](../training/rdk_dino/provenance.json)。本地未入库日志与中间检查点保存在 gitignored 目录：
- Stage 1 归档：`logs/rdk_dino_velocity_cont/`（`train_stage1.log`、`model_223250/223750/224250.pt` 与对应 ONNX）
- Stage 2 归档：`logs/rdk_dino_velocity_polish/`（`train.log`、`events.out.tfevents.*`、`model_223800..224350.pt`、`params/`）

---

## 2. 续训动机：Wonderduck → RDK_Dino 物理差异诊断

续训前先量化对比了 Wonderduck 与当前 RDK_Dino（`70.stp` + 最新称重）的动力学和几何差异，并对原 `velocity.onnx`（`222750`）在 RDK_Dino 上做了 CPU MuJoCo + BAM M6 摸底：

1. **显著惯性与质量偏移**：
   - 仿真总质量 `779.89 g → 875.84 g`（`+12.3%`），实机整称 `895 g`（`+14.8%`，仿真与实称尚有 `19.2 g` 差额）；
   - `trunk_base` 质量 `76.30 g → 135.50 g`（`+77.6%`），主惯量增大 **`3.93×～4.24×`**，质心后移 `4.70 mm`；
   - 左右 `ankle` 各 `20.60 g → 29.10 g`（`+41.3%`），惯量 `1.42×～1.76×`；`head_roll + mouth` 增重 `+21.0 g` 且质心后移 `8.19 mm`。
2. **几何与碰撞模型缺口**：
   - 标称站立根高从 `111.848 mm` 增至 `115.154 mm`（`+3.31 mm`），而原注册任务的 `reset_base.z` 仍锚定旧高度 `111.85 ± 5 mm`，导致约 **83%** 回合首帧双脚直接嵌入地面；
   - `70.stp` 脚垫更窄（`42.1×36.3 mm` vs `54.3×47.3 mm`）、整脚内侧间距缩窄（`40.0 mm → 35.9 mm`），且新增的 44 个 PLA 脚壳/脚趾凸包（`GROUND_UPPER_FOOT_GEOMS`）未做低摩擦分离，蹭地时会错误按橡胶高摩擦计算。
3. **基线策略衰减实测**：原 `222750` 在 RDK_Dino 上虽可存活，但高速前向明显偏慢（`FWD_0.40` 仅 `0.254 m/s`，比 Wonderduck 的 `0.306 m/s` 慢 `17%`），直线偏航漂移增大（`wz = +0.03 ~ +0.14 rad/s`），且 895 g 低摩擦后推 `PUSH_B0.40` 倾角高达 `17.6°`。

结论：**策略主体步态已高度成熟，无需从零重训；必须在保留 61D/14D 契约和 26 项奖励的前提下修正 3 项物理失配并同任务续训（`MICRODUCK_WARM_START=0`）**。

---

## 3. 物理修正与续训入口设计

为不破坏既有回归测试（`test_rdk_dino_cfg.py` 锁定 `Mjlab-Velocity-Flat-RDK_Dino` 对齐 Wonderduck 历史基线），沿用本仓 `sitstand_continuation.py` / `ground_pick_continuation.py` 的叠层模式实现 [velocity_continuation.py](../src/mjlab_microduck/rdk_dino/tasks/velocity_continuation.py)：

1. **重置根高对齐 `70.stp` HOME**：`reset_base.pose_range["z"] = (115.154 ± 5.0) mm`，消除首帧穿地。
2. **关键重刚体质量/惯性 DR 扩展**：`randomize_mass_inertia` 覆盖 `("trunk_base", "rear_module", "head_roll")` ±10%，完整包络 `875.8 g ↔ 895 g` 称重差额及头部/后舱偏差。
3. **橡胶脚垫与 44 塑料脚壳/脚趾摩擦分离 + 碰撞缓冲扩容**：
   - 新增 [get_rdk_dino_walk_continuation_spec()](../src/mjlab_microduck/rdk_dino/robot/rdk_dino_constants.py) 保留 `walk` 接触谱（[contact_profiles.py](../src/mjlab_microduck/rdk_dino/robot/contact_profiles.py) 显式映射为 `"walk"`），为 44 个 `GROUND_UPPER_FOOT_GEOMS` 设置 `priority = 1` 与默认塑料摩擦 `0.30`；
   - `foot_friction` 仅作用 2 个橡胶脚垫 `FOOT_PAD_GEOMS`（`0.4–1.5`），新增 startup 事件 `upper_foot_friction` 对 44 个塑料脚壳/脚趾按 `shared_random=True` 随机化至 `0.15–0.55`；
   - `nconmax = 128`、`contact_sensor_maxmatch = 128`。
4. **独立入口与收口参数**：[scripts/train_rdk_dino_velocity.py](../scripts/train_rdk_dino_velocity.py) 复用 `VelocityRunner`（含 `BalancedLearningPriority`），内置训练后检查点/ONNX 元数据/多指令 CPU 推理验收，并提供可选 `--entropy-coef` 用于阶段 2 低熵收口。

---

## 4. 两阶段训练过程与实测曲线（Colab A100, 4096 envs）

### 4.1 硬件实测对比（4096 并行环境）
| GPU | 4096-env 可行性 | 显存峰值 | 稳态速度 | 吞吐 |
| --- | --- | --- | --- | --- |
| NVIDIA L4（24 GB） | 可稳定运行（0 OOM / 0 NaN） | `10,932 MiB` | `4.27–4.33 s/iter` | `~22.7k steps/s` |
| **NVIDIA A100-SXM4-40GB** | **正式训练采用** | **`11,426 MiB`** | **`3.60–3.67 s/iter`** | **`~27k steps/s`** |

### 4.2 Stage 1：高熵适应探索（`222750 → 223750`，`+1,000` 轮，`entropy_coef = 0.01`，耗时 ~61 min）
窗口均线显示策略快速适配了增重、新根高与低脚壳摩擦（`self_collisions` 降 71%、`foot_pair_near_fraction` 降 76%），但在约 500–1,000 轮进入随机奖励平台期（`Mean reward ≈ 174–175`）：

| 指标（窗口均线） | `60–120` | `250–320` | `450–520` | `950–1050` |
| --- | ---: | ---: | ---: | ---: |
| `Mean reward` | `177.64` | `173.94` | `175.03` | `174.24` |
| `Mean episode length` | `993.9` | `990.9` | `993.1` | `992.5` |
| `Mean action std` | `0.0975` | `0.1000` | `0.1000` | `0.1000` |
| `Episode_Reward/action_rate_l2` | `-0.7087` | `-0.7704` | `-0.7231` | `-0.7322` |
| `Episode_Reward/straight_yaw_bias` | `-0.1282` | `-0.1311` | `-0.1273` | `-0.1333` |
| `Episode_Reward/self_collisions` | `-0.0024` | `-0.0010` | `-0.0008` | `-0.0007` |
| `Metrics/twist/error_vel_xy` | `0.2506` | `0.2525` | `0.2508` | `0.2540` |
| `Metrics/twist/error_vel_yaw` | `0.8400` | `0.8525` | `0.8394` | `0.8388` |
| `Metrics/foot_pair_near_fraction` | `0.0034` | `0.0016` | `0.0013` | `0.0008` |
| `Metrics/target_controls_above_acceptance_fraction` | `0.2128` | `0.2229` | `0.2053` | `0.2050` |
| `Metrics/head_roll_instant_abs_error_deg` | `1.709°` | `1.886°` | `1.925°` | `1.906°` |

**根因定位（拆解 `.pt` 权重）**：
- `model_222750.pt` 原动作噪声均值 `std_mean = 0.0771`（范围 `[0.0643, 0.0968]`）；
- Stage 1 的 `entropy_coef = 0.01` 将 `std_mean` 推高了 **+27%** 至 `0.0984`（范围 `[0.0886, 0.1116]`）并长期平衡在该高位；
- 这解释了为何 CPU 确定性评测在 `+500 / +1000 / +1500` 轮大幅超越基线，但中速直线偏航在 `+0.025 → -0.046 → +0.071 rad/s` 之间左右游走，且横移/后退略显保守。

### 4.3 Stage 2：低熵收口精调（`model_223750.pt → 224350`，`+600` 轮，`entropy_coef = 0.002`，耗时 36.5 min）
在综合最锋利的 `+1000` 轮检查点 `model_223750.pt` 上仅将 `entropy_coef` 从 `0.01` 降至 `0.002`（其余 26 项奖励与物理配置一字未改），全部核心指标全面跃升：

| 指标（窗口均线） | Stage 1 末段 (`950–1050`) | Stage 2 `50–150` | Stage 2 `150–300` | Stage 2 `300–450` | **Stage 2 `450–600`** | 相对 Stage 1 变化 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `Mean reward` | `174.24` | `192.31` | `197.55` | `199.48` | **`200.08`** | **+25.84** |
| `Mean episode length` | `992.5` | `995.9` | `996.6` | `996.2` | **`995.9`** | 更稳（`fell_over` -45%） |
| `Mean action std` | `0.1000` | `0.0688` | `0.0600` | `0.0600` | **`0.0600`**（实测 `0.0576`） | 精准收紧、未塌缩 |
| `Mean value loss` | `0.1749` | `0.1272` | `0.1240` | `0.1277` | **`0.1288`** | -26% |
| `Episode_Reward/track_linear_velocity` | `2.0719` | `2.1080` | `2.1240` | `2.1358` | **`2.1300`** | +2.8% |
| `Episode_Reward/track_angular_velocity` | `1.5558` | `1.6729` | `1.7083` | `1.7209` | **`1.7242`** | **+10.8%** |
| `Episode_Reward/action_rate_l2` | `-0.7322` | `-0.3292` | `-0.2694` | `-0.2604` | **`-0.2596`** | **-64.5%** |
| `Episode_Reward/straight_yaw_bias` | `-0.1333` | `-0.0953` | `-0.0841` | `-0.0778` | **`-0.0770`** | **-42.2%**（终轮 `-0.0597`） |
| `Episode_Reward/foot_swing_height` | `-0.0937` | `-0.0770` | `-0.0743` | `-0.0803` | **`-0.0673`** | **-28.2%** |
| `Episode_Reward/head_pose_tracking` | `1.7748` | `1.8037` | `1.8144` | `1.8186` | **`1.8183`** | 新高 |
| `Metrics/twist/error_vel_xy` | `0.2540` | `0.2388` | `0.2305` | `0.2247` | **`0.2248`** | **-11.5%** |
| `Metrics/twist/error_vel_yaw` | `0.8388` | `0.6800` | `0.6236` | `0.6026` | **`0.5982`** | **-28.7%** |
| `Metrics/zero_axis_translation_bias_cost` | `0.0467` | `0.0352` | `0.0331` | `0.0337` | **`0.0327`** | **-30.0%** |
| `Metrics/command_release_yaw_cost` | `0.1802` | `0.1287` | `0.1165` | `0.1075` | **`0.1079`** | **-40.1%** |
| `Metrics/target_controls_above_acceptance_fraction` | `0.2050` | `0.0531` | `0.0429` | `0.0419` | **`0.0421`** | **-79.5%** |
| `Metrics/head_roll_instant_abs_error_deg` | `1.906°` | `1.563°` | `1.448°` | `1.390°` | **`1.353°`** | **-29.0%**（优于原轻机身基线） |

全程 `nan_state = 0.0000`，全部 17 项惩罚项严格 `≤ 0`。

---

## 5. 34 项 CPU MuJoCo + BAM M6 完整对照评测

测试复用官方 [scripts/infer_policy.py](../scripts/infer_policy.py) 的 `VelocityReplayPolicy` + 013/004 M6 BAM 控制器（`kp_fw = 15`，4 子步 20 ms 延迟，`5 ms` 物理步长），每个策略均测 17 项标称 + 17 项压力共 34 条轨迹，**全部 34/34 存活、0 次自碰撞**。

### 5.1 标称工况（`876 g / 7.7 V / 脚垫 μ=1.0, 脚壳 μ=0.30`）
| 场景 | 目标 | 基线 `222750` | `+500` `223250` | `+1000` `223750` | `+1500` `224250` | **低熵收口 `224350`** |
| --- | --- | --- | --- | --- | --- | --- |
| `IDLE` | `0` | `tilt 0.9°` | `tilt 0.9°` | `tilt 0.7°` | `tilt 0.9°` | **`tilt 0.9°, tau 0.07`** |
| `STOP_0.20` | `stop_v=0` | `0.004` | `0.004` | `0.000` | `0.002` | `0.006`（压力 `0.002`） |
| `FWD_0.15` | `0.15, 0` | `+0.143, -0.002` | `+0.138, +0.101` | `+0.122, -0.048` | `+0.129, +0.047` | **`+0.152, +0.039`** |
| `FWD_0.25` | `0.25, 0` | `+0.197, +0.047` | `+0.218, +0.037` | `+0.201, -0.052` | `+0.198, +0.068` | **`+0.256, +0.007`** |
| `FWD_0.30` | `0.30, 0` | `+0.214, +0.058` | `+0.250, +0.025` | `+0.241, -0.046` | `+0.235, +0.071` | **`+0.300, -0.003`** |
| `FWD_0.35` | `0.35, 0` | `+0.237, +0.015` | `+0.276, +0.008` | `+0.275, -0.052` | `+0.265, +0.040` | **`+0.336, -0.013`** |
| `FWD_0.40` | `0.40, 0` | `+0.254, +0.022` | `+0.301, -0.006` | `+0.311, +0.009` | `+0.292, +0.012` | **`+0.369, -0.029`** |
| `BACK_0.25` | `-0.25, 0` | `-0.241, -0.111` | `-0.224, -0.063` | `-0.222, -0.047` | `-0.223, +0.004` | **`-0.252, -0.003`** |
| `LAT_L0.12` | `vy=+0.12` | `+0.099, wz -0.049` | `+0.082, wz +0.013` | `+0.081, wz +0.032` | `+0.077, wz +0.003` | **`+0.101, wz +0.028`** |
| `LAT_L0.20 / R0.20` | `vy=±0.20` | `+0.169 / -0.180` | `+0.158 / -0.167` | `+0.150 / -0.168` | `+0.144 / -0.155` | **`+0.182 / -0.181`** |
| `TURN_L1.4 / R1.4` | `wz=±1.40` | `+1.163 / -1.220` | `+1.464 / -1.282` | `+1.367 / -1.394` | `+1.291 / -1.377` | **`+1.458 / -1.367`（倾角 `3.0°`）** |
| `FWD_TURN` | `(0.25, 0.80)` | `(+0.201, +0.711)` | `(+0.209, +0.829)` | `(+0.207, +0.836)` | `(+0.197, +0.790)` | **`(+0.257, +0.824)`** |
| `PUSH_B0.40` | 抗推 | `tilt 8.0°, tau 0.95` | `tilt 6.5°, tau 0.78` | `tilt 7.7°, tau 0.83` | `tilt 7.4°, tau 0.75` | **`tilt 5.4°, wz -0.001, tau 0.80`** |

### 5.2 压力工况（`895 g / 6.8 V / 压降 0.15 / 脚垫 μ=0.50, 脚壳 μ=0.25 / IMU -5°`）
| 场景 | 基线 `222750` | `+1000` `223750` | **低熵收口 `224350`** | 对比基线 |
| --- | --- | --- | --- | --- |
| `STOP_0.20` 残速 | `0.005 m/s` | `0.002 m/s` | **`0.002 m/s`** | **-60%** |
| `FWD_0.15` | `+0.137, wz -0.030` | `+0.122, wz -0.029` | **`+0.151, wz +0.022`** | 精确达速 |
| `FWD_0.25` | `+0.189, wz +0.018` | `+0.201, wz -0.021` | **`+0.241, wz +0.020`** | **+27.5%** |
| `FWD_0.30` | `+0.214, wz +0.018` | `+0.239, wz -0.008` | **`+0.283, wz +0.007`** | **+32.2%，偏航 `-61%`** |
| `FWD_0.35` | `+0.232, wz +0.066` | `+0.272, wz +0.026` | **`+0.320, wz +0.007`** | **+37.9%，偏航 `-89%`** |
| `FWD_0.40` | `+0.269, wz +0.136` | `+0.297, wz +0.051` | **`+0.351, wz -0.027`** | **+30.5%，偏航 `-80%`** |
| `BACK_0.25` | `-0.221, wz -0.039` | `-0.204, wz -0.033` | **`-0.240, wz -0.006`** | **+8.6%，偏航 `-85%`** |
| `LAT_L0.12` | `+0.095, wz -0.046` | `+0.083, wz +0.019` | **`+0.103, wz +0.009`** | 更快且偏航 `-80%` |
| `LAT_L0.20 / R0.20` | `+0.169 / -0.174` | `+0.149 / -0.166` | **`+0.181 / -0.179`** | 更快、对称、0 自碰撞 |
| `FWD_TURN` | `(+0.192, +0.693)` | `(+0.208, +0.813)` | **`(+0.242, +0.823)`** | 前向 +26%，转向精准 |
| `PUSH_B0.40` | **`tilt 17.6°, tau 0.90`** | `tilt 12.0°, tau 0.86` | **`tilt 6.8°, wz -0.039, tau 0.83`** | **倾角骤降 -61%** |

---

## 6. 训练与工程经验沉淀

1. **已收敛策略续训的“两段式熵调度”是最具性价比的杠杆**：
   - 当旧检查点（如 `std_mean = 0.077`）切到新硬件续训时，沿用 `entropy_coef = 0.01` 在前 ~1,000 轮有利于跳出旧轻机身步态局部最优；但一旦进入平台期，过高的 `entropy_coef` 会把 `std_mean` 顶死在 `0.098+`，制造出“横移略慢、后退略慢、直线偏航左右游走、舵机大跳变 20%”等假性缺陷。
   - **切忌此时急着去改 26 项奖励权重**——先查 `.pt` 的 `distribution.std_param`！本轮仅将 `entropy_coef` 从 `0.01` 降到 `0.002` 收口 600 轮，就在零改动奖励的前提下，把上述全部问题一次性解决（`std_mean` 稳在 `0.0576`，舵机超限跳变降 `80%`，头部误差降 `29%`，速度/直线/抗推全面创纪录）。
2. **新 CAD 修订必须立刻核对 `reset_base.z` 与实测 HOME 高度**：`+3.31 mm` 的高度错配就会让 83% 的重置回合首帧双脚嵌入地面，静默污染早期价值估计与足部接触统计。
3. **复合材质足部必须用 `priority=1` 分离橡胶垫与塑料脚壳摩擦**：为 `GROUND_UPPER_FOOT_GEOMS` 独立设置 `priority=1` 和 `0.15–0.55` DR，可防止塑料脚趾/脚壳边沿蹭地时按高摩擦橡胶结算，避免策略学出依赖脚尖蹭地的脆弱步态。
4. **用独立叠层模块隔离续训配置**：通过 [velocity_continuation.py](../src/mjlab_microduck/rdk_dino/tasks/velocity_continuation.py) 在运行时叠加修正，既保证了 `Mjlab-Velocity-Flat-RDK_Dino` 对齐基线与回归测试零破坏，又让全部可调硬件参数集中在一处，后续实测摩擦/称重更新可直接替换常量。
5. **坚持“随机训练曲线 + 确定性 CPU MuJoCo ONNX”双视角验收**：Stage 1 随机训练总奖励看似平盘在 `174–175`，实测确定性 ONNX 已提速 `+22%`；唯有把中间检查点拉回本地跑固定 34 场景 CPU MuJoCo + BAM M6 对照，才能准确判断何时平台、何时切收口、选哪一个检查点作收口起点。
6. **Colab CLI 远程长训稳定性经验**：
   - **上传瘦身与分片**：剔除未用的显示网格并将 `rdk_dino` 与 `wonderduck` 119/124 个相同网格在远端 `os.link` 硬链接去重，总上传体量从 `179 MB` 缩至 `85.5 MB`，按 `12 MB` 分片带重试上传可彻底规避代理 `ConnectionResetError` / `SSLEOFError`。
   - **防空闲回收 + 防 WebSocket 断连**：训练进程必须 `start_new_session=True` 后台脱离运行（防客户端 WebSocket 断连杀训），同时必须每 10 分钟执行一次短 `colab exec` 巡检脚本重置 Colab 内核空闲计时器（否则约 15 分钟纯 IDLE 会触发回收）；调用 `colab exec` 务必加 `stdin=DEVNULL` 与硬超时自动重试，规避 OAuth 瞬断等待输入或 WebSocket 退出挂死。
   - **跨平台 SHA256 注意**：Windows 检出可能将 `wonderduck.json` 转为 CRLF 导致 Linux 侧标定哈希不匹配，打包走 `git archive` 并在远端兜底归一 LF 可彻底避免。

---

## 7. 复现与回放命令

```bash
# 1. 本地 CPU MuJoCo + BAM M6 默认回放（自动加载已合入的 224350 新版 velocity.onnx）
uv run python scripts/infer_policy.py --robot rdk-dino --lin-vel-x 0.25

# 2. 运行续训配置与合入产物回归测试（含 SHA256 与 61D->14D 推理校验）
uv run --with pytest pytest tests/test_rdk_dino_velocity_continuation.py -v

# 3. 完整两阶段复现（先 64-env 冒烟，再 4096-env 两阶段训练）
uv run python scripts/train_rdk_dino_velocity.py \
  --checkpoint training/rdk_dino/checkpoints/velocity/model_222750.pt \
  --log-dir logs/rdk_dino_velocity_smoke --num-envs 64 --iterations 5 --save-interval 5

uv run python scripts/train_rdk_dino_velocity.py \
  --checkpoint training/rdk_dino/checkpoints/velocity/model_222750.pt \
  --log-dir logs/rdk_dino_velocity_cont --num-envs 4096 --iterations 1000 --save-interval 250

uv run python scripts/train_rdk_dino_velocity.py \
  --checkpoint logs/rdk_dino_velocity_cont/model_223750.pt \
  --log-dir logs/rdk_dino_velocity_polish --num-envs 4096 --iterations 600 --save-interval 150 --entropy-coef 0.002
```
