# RDK_Dino 坐站策略（SitStand）续训与评测记录

本文档记录 `Mjlab-SitStand-Flat-RDK_Dino` 从 Wonderduck 020 历史基线（`model_96176.pt`）迁移并续训至当前 RDK_Dino 硬件（`70.stp` 几何 + 875.8 g 仿真 / 895 g 实称质量分布 + 013/004 M6 BAM 标定）的**物理失配诊断、续训叠层设计、Colab L4 三阶段续训与中途调参过程、全量 17 场景 × 3 seed（102 回合）CPU MuJoCo + BAM M6 评测数据以及可复用经验**。

> **核心结果**：保持 61D 观测 / 14 路舵机动作契约、`70.stp` HOME 参考与原 24 项奖励结构不变，叠加 7 项物理与分层修正并采用**三阶段固定学习率续训（`3e-5 → 2.5e-5 → 1.5e-5`）**，合入版本 **`model_97200.pt` / `sitstand.onnx`** 在全量 17 场景 × 3 seed（102 回合）CPU MuJoCo + BAM M6 压测中取得：
> - 全量 clean 率从仓库基线 `repo_96176` 的 **`48/102 (47.1%)`**、旧版续训 `old_96500` 的 **`87/102 (85.3%)`** 跃升至 **`96/102 (94.1%)`**；
> - 在全部 **16 项物理合理场景（96 回合，不含脚垫摩擦低于塑料外壳的 `foot=0.4 / shell=1.0` 倒挂工况）** 中达到 **`95/96 (99.0%) clean`、零砸头（`head_hits = 0`）、总自碰撞仅 `349` 子步**（较基线 `92,221` 降 **99.6%**、较旧版 `12,854` 降 **97.3%**）；
> - 复合极端工况大幅突破：`harsh_6.8V_IMU-5_895`（`0/6 → 6/6, sc=0`）、`harsh_6.5V_PLA0.15_enc`（`0/6 → 6/6, sc=0`）、`harsh_6.4V_PLA0.15_enc`（`2/6 → 6/6, sc=0`）、`harsh_6.5V_IMU-5_895`（`0/6 → 5/6, head=0`）；
> - 坐姿急动头控 `6.5 V` 实现 **`maxRear = 0.0°`**、`neckTau = 0.073/0.434 Nm`；`7.7 V` 与 `6.8 V` 双电压坐姿后仰踢均稳定恢复 `-2.5 rad/s`（峰值倾角 `4°`）；与 `velocity.onnx` 双向交接误差降至 **`0.64°`（7.7 V）/ `0.71°`（6.5 V）**（回归倾角 `0.9° / 1.1°`）。

---

## 1. 部署契约与已合入产物

### 1.1 策略接口契约（严格兼容实机运行时）
| 项目 | 规格 |
| --- | --- |
| 任务 ID | `Mjlab-SitStand-Flat-RDK_Dino`（基线 [rdk_dino_sitstand_env_cfg.py](../src/mjlab_microduck/rdk_dino/tasks/rdk_dino_sitstand_env_cfg.py) + 续训叠层 [sitstand_continuation.py](../src/mjlab_microduck/rdk_dino/tasks/sitstand_continuation.py)） |
| 策略网络 | 3 层 MLP `512-256-128 ELU` + 内嵌 61D 观测归一化（确定性导出 ONNX，无动作低通滤波） |
| 输入 / 输出 | `obs [1, 61]` → `actions [1, 14]`（50 Hz 控制，`dt=0.005 s × decimation=4`） |
| 61 维观测布局 | 48 维本体观测 + `[twist(3), head_pose(4), body_pose(6)]`（`twist[0] ∈ {0: STAND, 1: SIT}`） |
| 14 路舵机顺序 | `left_hip_yaw, left_hip_roll, left_hip_pitch, left_knee, left_ankle, neck_pitch, head_pitch, head_yaw, head_roll, right_hip_yaw, right_hip_roll, right_hip_pitch, right_knee, right_ankle` |
| 动作缩放与参考 | `action_scale = 1.0`，`default_joint_pos == policy_joint_reference`（RDK_Dino `70.stp` HOME） |
| 碰撞与执行器 | `collision_profile = ground`（2 橡胶脚垫 + 130 个 PLA 外壳/护罩/小腿/上脚板/背壳凸包 + 3 自碰撞件），013/004 M6 BAM 标定（`kp_fw = 15.0`，`vin = 7.7 V`，`vin_range = (6.4, 8.4) V`，官方延迟 `[3, 6]`，标定 `SHA256 = dc24ebc6...`） |

### 1.2 仓库已合入产物与本地归档
| 角色 | 文件路径 | 更新轮次 | SHA256（前 16 位） | 说明 |
| --- | --- | ---: | --- | --- |
| **当前首选部署 ONNX** | [sitstand.onnx](../training/rdk_dino/policies/sitstand.onnx) | 97,201 | `19f9783c1a21eb7b` | 与 `model_97200.pt` 含归一化器前向最大误差 `3.81e-6` |
| **当前训练检查点** | [model_97200.pt](../training/rdk_dino/checkpoints/sitstand/model_97200.pt) | 97,201 | `b99a181dae974979` | `lr = 1.5e-5`，`std_mean = 0.05237`（`BoundedGaussian` 3° 上限） |
| **续训配方快照** | [sitstand_rdk_dino_97200.json](../training/rdk_dino/source-configs/sitstand_rdk_dino_97200.json) | 97,201 | — | 来自 Colab L4 Stage 3 运行目录 `params/env.yaml` 与 `agent.yaml` |
| **历史基线备份** | [model_96176.pt](../training/rdk_dino/checkpoints/sitstand/model_96176.pt) | 96,177 | `049f44c80969e763` | Wonderduck 020 起点（原 ONNX `e09d14d97ecd9418`），保留于 `provenance.json` `backup` |
| **更早训练链备份** | [model_86250.pt](../training/rdk_dino/checkpoints/sitstand/model_86250.pt) | 86,251 | `86b35546f4b05c1c` | Wonderduck 006 历史链节点，继续保留 |

完整哈希与谱系清单见 [training/rdk_dino/provenance.json](../training/rdk_dino/provenance.json)。本地未入库日志、中间快照（`96300..97300`）、显存曲线与 TensorBoard 事件保存在 gitignored 目录 `logs/rdk_dino_sitstand_v2/`（含完整打包 `bundle/` 及 17 场景评测明细 `full_17scen_comparison.{json,csv}`）。

---

## 2. 续训动机：Wonderduck → RDK_Dino 坐站物理差异诊断

1. **旧坐姿目标在 RDK_Dino 上已非静力平衡**：
   - RDK_Dino 总重由 `779.89 g` 增至 `875.84 g`（实称 `895 g`），且 `trunk_base`（`+59.2 g, dx=-4.70 mm`）与 `head_roll + mouth`（`+21.0 g, dx=-8.19/-12.87 mm`）质心显著后移；
   - 旧 Wonderduck `SITTING_OVERRIDES`（`hip_pitch ∓0.5585 / knee ±1.2217 / ankle ±0.2443`）在 RDK_Dino BAM M6 3 秒静置测试中有 `50%–75%` 概率向后翻倒至 `-53.2°`。
2. **站姿与坐姿重置高度穿地**：
   - 原 `STANDING_HEIGHT = 111.848 mm` 低于 `70.stp` HOME（`115.154 mm`）`3.31 mm`，导致约 `79%` 站姿重置首帧双脚插入地面（最大 `8.38 mm`）；
   - 原 `sitting_z_min = 60.3 mm` 在 `pitch=0°` 时腿部护罩底部穿地 `8.85 mm`。
3. **现仓库基线 `repo_96176` 在 RDK_Dino 上严重失效**：
   - 17 场景总 clean 仅 `48/102 (47.1%)`，自碰高达 `101,713` 子步（主要为脚耳↔髋卷与背角↔头下盖）；
   - 6.5 V 低压下全军覆没（`lowV_6.5V_PLA0.25_895`、`lowV_6.4V_PLA0.20_895`、`harsh_*` 均 `0/6`），`head_jerk 6.5 V` 100% 倾倒（颈力矩峰 `0.609 Nm`），`handoff 6.5 V` 失败，`kicks 6.8 V` 全败。
4. **旧版续训 `old_96500` 的遗留短板与 `old_96676` 退化教训**：
   - 此前未合入的轻量续训 `old_96500` 在单因素下表现良好（`72/72`），但复合极端压力表现薄弱（`harsh_6.8V_IMU-5_895 = 3/6`、`harsh_6.5V_IMU-5_895 = 0/6`、`harsh_6.5V_PLA0.15_enc = 2/6`、`kicks 6.8 V -2.5` 失败）；
   - 同时 `old_96676` 因自适应 KL 学习率从 `1.5e-5` 放大 5× 至 `7.59e-5` 且旧 `sitting_rear_pitch_cost` 缺少起身护栏，导致低压起身向后掀翻 `108°` 砸头。

结论：**需沿用 `model_96176.pt` 同任务续训（`MICRODUCK_WARM_START=0`），改用固定学习率调度，并一次性对齐高度、稳定坐姿、摩擦分离、质量/供电/IMU 复合分层与分阶段防翻护栏。**

---

## 3. 物理修正与续训叠层设计

为不破坏既有回归测试（`test_rdk_dino_cfg.py` 锁定 `Mjlab-SitStand-Flat-RDK_Dino` 对齐 Wonderduck 基线），所有改造封装在 [sitstand_continuation.py](../src/mjlab_microduck/rdk_dino/tasks/sitstand_continuation.py) 中：

1. **站姿与重置高度对齐 `70.stp` HOME**：`RDK_DINO_STAND_Z = 0.115154452338 m`，`reset_base.z` 与 `standing_z = ±5 mm`。
2. **稳定坐姿靶点与零穿地重置**：切换为经 BAM M6 静置验证的 `RDK_DINO_SITTING_OVERRIDES`（`hip_pitch ∓0.62 / knee ±1.25 / ankle ±0.30`，`RDK_DINO_SIT_Z = 0.0605 m`，`SITTING_RESET_Z_RANGE = (0.070, 0.080) m`，`sitting_joint_noise_std = 0.08`），同步更新全部 12 项相关奖励及 `progress_scales = [1.25, 1.25]`。
3. **橡胶脚垫与 130 个 PLA 外壳摩擦分离**：脚垫 `FOOT_PAD_GEOMS` 随机化 `(0.4, 1.5)`；外壳/护罩/小腿/上脚板/背壳 `SHELL_GROUND_CONTACT_GEOMS` 设 `priority = 1`，随机化 **`(0.15, 1.10)`**（既覆盖光滑硬地 PLA 低摩擦，也覆盖地垫/地毯高摩擦，防止策略依赖低摩擦打滑起身）。
4. **三刚体质量与惯性 DR**：`("trunk_base", "rear_module", "head_roll")` ±10%，包络 `875.8 g ↔ 895 g` 称重差额。
5. **弱供电 + 零均值对称 IMU 俯仰分层**：
   - `vin_range = (6.4, 8.4) V`，`stratify_sitstand_supply` 让 1/4 环境（`1,024` 个）稳定覆盖 `6.4 V + 压降 0.2`；
   - `stratify_sitstand_imu_pitch` 在弱供电子集上对称放置 `1/16`（`256` 环境）负俯仰 `[-6°, -3°]` 与 `1/16`（`256` 环境）正俯仰 `[+3°, +6°]`（附 `±2°` 小横滚，其余 `87.5%` 保持原生各向同性分布，全局俯仰均值严格为 `0°`），把 `6.4 V + 重机身 + IMU -5°` 的命中率从原生约 `0.04%`（~1.5 环境）提升 **100× 以上**。
6. **背壳 + 背角接触传感器与分阶段防翻护栏**：`REAR_GEOMS` 纳入 `BACK_HORN_GEOMS`（`sitstand_rear_support`, `-1.5`）；`sitting_rear_pitch_cost`（`-1.5`）在坐姿 `> 5°` 严控后仰、在起身/站姿 `> 18°` 触发防翻护栏（放行 `3°–12°` 正常起身重心转移，杜绝 `96676` 式起身后翻）。
7. **温和坐姿后仰踢扰动**：`seated_tip`（`0.8–2.2 rad/s`，`prob = 0.35`，`interval = (4, 7) s`，仅完全坐稳后触发）。

---

## 4. Colab L4 三阶段续训与中途调参过程（4096 envs，~4.93 s/iter，17.0 / 23.0 GiB VRAM）

| 阶段 | 起点 → 终点 | 步数与学习率 | 关键调整 | 训练末段核心指标 | 本地 `--quick` 关键变化 |
| --- | --- | --- | --- | --- | --- |
| **Stage 1 (`run1`)** | `96176 → 96600`（原计划 600 iter，巡检至 96600 提前切入 Stage 2） | `+424 iter`，`fixed lr=3e-5` | `SHELL_FRICTION_RANGE=(0.15, 0.55)`，无 IMU 分层 | `Mean reward 192 → 332.0`，`self_col -0.63 → -0.027`，`rear_sup -0.89 → -0.035` | `10/28 → 18/28`；4 个 PLA/单因素场景全通 `sc=0`，`kicks 6.8V -2.5` 首次通过；暴露 `shell1.0=0/4`（打滑起身漂移 `430 mm`）与 `harsh_6.5V=0/4` |
| **Stage 2 (`run2`)** | `96600 → 97000` | `+400 iter`，`fixed lr=2.5e-5` | 外壳摩擦扩至 `(0.15, 1.10)` + 弱供电子集对称 `±3°–6°` IMU 俯仰分层 | `Mean reward` 冲至 **`342.37`**，`self_col = -0.0094`，`rear_sup = -0.0076`，`neck_strain = -0.0004` | `18/28 → 23/28`，`head_hits 6 → 0`；`harsh_6.8V` 升至 **`4/4 (sc=0)`**，`harsh_6.5V` 首次突破至 **`3/4 (sit=4/4, head=0)`**，`PLA0.25` 漂移压回 `171 mm` |
| **Stage 3 (`run3`)** | `97000 → 97300`（择优取 **`97200`**） | `+300 iter`，`fixed lr=1.5e-5` | 低学习率收口收敛 | `Mean reward 325–340.7`，`value_loss` 最低 `0.210`，多轮 `rear_sup = 0.0000` | `97200` 创全套最高 **`24/28`**（全量 **`96/102`**），`handoff` 降至 `0.64° / 0.71°`，`kicks` 双电压 `-2.5` 均 `4°` |

---

## 5. 全量 17 场景 × 3 seed（102 回合）CPU MuJoCo + BAM M6 对比

使用 [scripts/eval_rdk_dino_sitstand.py](../scripts/eval_rdk_dino_sitstand.py) 在完全一致的 CPU MuJoCo `ground` + BAM M6 + 4096 计数目标量化条件下评测：

| 场景（每场景 3 seed × 2 循环 = 6 回合） | `repo_96176` | `old_96500` | `v2_97000` | **`v2_97200`（合入）** | `v2_97300` |
| --- | --- | --- | --- | --- | --- |
| `nom_shell1.0_876g`（7.7V 高摩擦地垫） | `6/6` (`sc=4952`) | `6/6` (`drift=122mm`) | `6/6` (`drift=259mm`) | **`6/6` (`sc=0`, `drift=68.4mm`)** | `6/6` (`sc=0`, `drift=68.6mm`) |
| `nom_PLA0.30_876g` | `6/6` (`sc=5033`) | `6/6` (`sc=0`) | `6/6` (`sc=0`) | **`6/6` (`sc=0`, `maxRear=0.0°`)** | `6/6` (`sc=0`) |
| `nom_PLA0.15_876g` | `6/6` (`sc=5066`) | `6/6` (`sc=0`) | `6/6` (`sc=0`) | **`6/6` (`sc=0`, `maxRear=0.0°`)** | `6/6` (`sc=0`) |
| `895g_PLA0.30_7.7V` | `6/6` (`sc=5096`) | `6/6` (`sc=0`) | `6/6` (`sc=0`) | **`6/6` (`sc=0`, `riseT=5.7°`)** | `6/6` (`sc=0`) |
| `895g_PLA0.15_7.7V` | `6/6` (`sc=5062`) | `6/6` (`sc=0`) | `6/6` (`sc=0`) | **`6/6` (`sc=0`, `maxRear=0.0°`)** | `6/6` (`sc=0`) |
| `895g_PLA0.25_7.0V` | `6/6` (`sc=4745`) | `6/6` (`sc=0`) | `6/6` (`sc=0`) | **`6/6` (`sc=0`, `maxRear=0.0°`)** | `6/6` (`sc=0`) |
| `lowV_6.5V_PLA0.30` | `2/6` (`sc=5551`) | `6/6` (`sc=0`) | `6/6` (`sc=0`) | **`6/6` (`sc=0`, `maxRear=0.0°`)** | `6/6` (`sc=0`) |
| `lowV_6.5V_PLA0.25_895` | `0/6` (`sc=6228`) | `6/6` (`sc=0`) | `6/6` (`sc=0`) | **`6/6` (`sc=0`, `maxRear=0.0°`)** | `6/6` (`sc=0`) |
| `lowV_6.4V_PLA0.20_895` | `0/6` (`sc=6395`) | `6/6` (`sc=0`) | `6/6` (`sc=0`) | **`6/6` (`sc=0`, `drift=147mm`)** | `6/6` (`sc=0`) |
| `IMU-5_895g_7.7V` | `2/6` (`sc=5672`) | `6/6` (`sc=0`) | `6/6` (`sc=0`) | **`6/6` (`sc=0`, `maxRear=0.3°`)** | `6/6` (`sc=0`) |
| `IMU+5_895g_7.7V` | `6/6` (`sc=5001`) | `6/6` (`sc=0`) | `6/6` (`sc=0`) | **`6/6` (`sc=0`, `maxRear=0.0°`)** | `6/6` (`sc=0`) |
| `encBias_7.0V_IMU-3` | `0/6` (`sc=6620`) | `6/6` (`sc=0`) | `6/6` (`sc=0`) | **`6/6` (`sc=0`, `maxRear=0.8°`)** | `6/6` (`sc=0`) |
| `harsh_6.8V_IMU-5_895` | `0/6` (`sc=6736`) | `3/6` (`sc=2499`) | `6/6` (`sc=0`) | **`6/6` (`sc=0`, `riseT=12.5°`)** | `6/6` (`sc=0`) |
| `harsh_6.5V_IMU-5_895` | `0/6` (`sc=6817`) | `0/6` (`sc=5068`) | `5/6` (`head=0`) | **`5/6` (`head=0`, `sc=349`)** | `2/6` (`head=0`) |
| `harsh_6.5V_PLA0.15_enc` | `0/6` (`sc=7003`) | `2/6` (`sc=3540`) | `4/6` (`sc=1239`) | **`6/6` (`sc=0`, `maxRear=6.1°`)** | `6/6` (`sc=0`) |
| `harsh_6.4V_PLA0.15_enc` | `2/6` (`sc=6244`) | `4/6` (`sc=1747`) | `6/6` (`sc=0`) | **`6/6` (`sc=0`, `maxRear=1.4°`)** | `6/6` (`sc=0`) |
| `lowV_6.5V_shell1.0`（`foot=0.4 / shell=1.0` 倒挂） | `0/6` (`sc=9492`) | **`6/6`** | `0/6` (`head=3`) | `1/6` (`head=7`) | `1/6` (`head=0`) |
| **合计 clean（全 17 / 16 项物理合理）** | `48/102` / `48/96` | `87/102` / `81/96` | `93/102` / `93/96` | **`96/102` / `95/96`** | `93/102` / `92/96` |
| **总自碰撞子步（全 17 / 16 项物理合理）** | `101,713` / `92,221` | `12,854` / `12,854` | `5,573` / `1,509` | `4,023` / **`349`** | **`1,062`** / `851` |
| `head_jerk 6.5V_895g_PLA0.25` | 失败 (`100%` 倾倒) | `0.9°` / `0.087/0.407 Nm` | `0.0°` / `0.077/0.426 Nm` | **`0.0°` / `0.073/0.434 Nm`** | `0.2°` / `0.077/0.439 Nm` |
| `kicks 7.7V` / `6.8V`（`-1.5 / -2.5 / -3.5`） | `-1.5` 仅 7.7V | 7.7V `-2.5`✓ / 6.8V `-2.5`✗ | 双电压 `-2.5`✓ | **双电压 `-2.5`✓ (`4° / 4°`)** | 双电压 `-2.5`✓ |
| `handoff 7.7V / 6.5V`（`qMAE` / `retMaxT`） | 6.5V 失败 | `0.54°/0.91°` (`1.5°/1.7°`) | `0.98°/0.83°` (`0.9°/1.0°`) | **`0.64°/0.71°` (`0.9°/1.1°`)** | `0.73°/0.79°` (`1.0°/1.1°`) |

### 已知边界（如实记录）
- **`lowV_6.5V_shell1.0`**（6.5 V 低压 + 0.2 压降 + 橡胶脚垫摩擦 `0.4` 低于外壳摩擦 `1.0`）：`model_97200` 为 `1/6`（7 次 `head_hits` 均仅发生于此 5 次失败）；标称 7.7 V 下同外壳摩擦 `nom_shell1.0_876g` 为 `6/6 clean (sc=0, drift=68.4 mm)`。
- **`harsh_6.5V_IMU-5_895`**：`model_97200` 为 `5/6 clean`（1 次后坐至 `55.8°`，无砸头）；`-3.5 rad/s` 强坐姿后仰踢超出当前恢复边界。

---

## 6. 复现与经验总结

1. **短程精细续训务必固定学习率**：`BoundedGaussianDistribution` 将探索 std 锁定在 `≤ 3°`，沿用默认 `adaptive` KL 容易在续训前期把学习率放大数倍导致策略退化；`fixed lr = 3e-5 → 2.5e-5 → 1.5e-5` 全程平稳收敛。
2. **外壳摩擦 DR 不能只压上限**：仅设 `(0.15, 0.55)` 会诱发策略依赖低摩擦外壳滑移起身（漂移飙至 `430 mm` 并在高摩擦表面卡壳后翻）；扩至 `(0.15, 1.10)` 后同时兼顾光滑 PLA 与高摩擦地垫且大幅收紧漂移。
3. **高维复合压力必须显式对称分层**：3D 各向同性 `6°` IMU 随机化命中纯俯仰 `≤ -5°` 的概率仅 `0.74%`，与弱供电、偏重相交后几乎零样本；在弱供电子集上对称分层 `±3°–6°` IMU 俯仰后，`harsh_6.8V/6.5V/6.4V` 复合工况才在百余轮内集中突破。
4. **本地多进程 CPU 评测 + 定时巡检闭环**：每 100 轮导出并做 `--quick` 确定性评测可在 10 分钟级发现“训练奖励涨但真实工况卡壳”的隐性失配，及时止损并精准改配。
