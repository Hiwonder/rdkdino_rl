# RDK_Dino Stand CoM v2 零起步全姿态起身策略记录

本文档记录 `Mjlab-StandUp-Com-V2-Flat-RDK_Dino`（实验名 `rdk_dino_stand_com_v2`）的**完整训练配方、策略与奖励演进决策过程、训练踩坑复盘以及 895 g 硬件压测与实机验收结果**，作为后续复现、续训和排查的单一事实文档。

> **核心结果**：在 RDK_Dino 实测整机（895 g、PLA 3D 打印外壳 + 橡胶脚垫 + 013/004 M6 BAM 舵机）上实现**纯从零训练、全姿态自主起身、零越尾（严格沿贴地侧翻身）与站稳抗推强化**。当前首选部署版本 **`model_19500`（Stage 7 `push_intro` 完赛）**在 895 g 六场景 108 条起身压测中取得 **108/108 站立、108/108 零越尾、全工况 `<= 4.5 g`**（比 `model_18000` 更柔和），同时彻底消除直立跨带跳变（`8.2° → 0.10°`），并将 895 g 躯干持续抗推提升至 **`6.0 / 6.5 / 4.0 / 4.5 N`**（前/后/左/右）、戳头抗推提升至 **`2.8 / 2.0 / 2.6 / 1.5 N`**，且避免 Stage 8 `model_22500` 在实机上出现的起立“两腿分叉”副作用。

---

## 1. 部署契约与已验收产物

### 1.1 策略接口契约（严格兼容实机运行时）
| 项目 | 规格 |
| --- | --- |
| 任务 ID | `Mjlab-StandUp-Com-V2-Flat-RDK_Dino`（[env_cfg.py](../src/mjlab_microduck/rdk_dino_stand_com/env_cfg.py)） |
| 策略网络 | `BilateralCommitStandActor`（512-256-128 ELU，单图确定性 ONNX 内嵌对称观测归一化） |
| 输入 / 输出 | `obs [1, 61]` → `actions [1, 14]`（50 Hz 控制，`dt=0.005s × decimation=4`） |
| 61 维观测顺序 | `base_ang_vel(3), projected_gravity(3), joint_pos(14), joint_vel(14), actions(14), twist(3), head_pose(4), body_pose(6)` |
| 14 路舵机顺序 | `left_hip_yaw, left_hip_roll, left_hip_pitch, left_knee, left_ankle, neck_pitch, head_pitch, head_yaw, head_roll, right_hip_yaw, right_hip_roll, right_hip_pitch, right_knee, right_ankle` |
| 动作基准与缩放 | `action_scale = 1.0`，`default_joint_pos == policy_joint_reference`（RDK_Dino HOME，标称高度 `115.154 mm`），无动作低通滤波 |
| 碰撞与执行器 | `collision_profile = ground`（132 碰撞体 `70.stp + rdk-workspace`），013/004 M6 BAM 标定（`kp_fw = 15.0`，`vin = 7.7 V`、`vin_range = (6.4, 8.4) V`，官方延迟 `[3, 6]` 子步，标定 `SHA256 = dc24ebc6...`） |

### 1.2 工作区保存产物
| 角色 | ONNX 策略 | ONNX SHA256（前 16 位） | 对应训练检查点（PT） | 性格特点 |
| --- | --- | --- | --- | --- |
| **当前首选部署（抗推均衡+最柔和）** | [stand_com_v2_model_19500.onnx](../training/rdk_dino_stand_com/policies/stand_com_v2_model_19500.onnx) | `d7af51bb3d92cc4b` | [model_19500.pt](../training/rdk_dino_stand_com/checkpoints/v2_stage7_push/model_19500.pt)（Stage 7 完赛，Iter 19,500） | **108/108 站立、108/108 零越尾、`<= 4.5 g`**；消除直立 `8.2°` 跳变（`0.10°`）；895 g 持续推躯干 `6.0 / 6.5 / 4.0 / 4.5 N`、戳头 `2.8 / 2.0 / 2.6 / 1.5 N`；保持干净并腿起立（`peak_hp_split = 41.6°`） |
| **历史 Stage 6 实机基线（无推扰版）** | [stand_com_v2_model_18000.onnx](../training/rdk_dino_stand_com/policies/stand_com_v2_model_18000.onnx) | `e4749b559b2871be` | [model_18000.pt](../training/rdk_dino_stand_com/checkpoints/v2_stage6/model_18000.pt)（Stage 6 第 6,000 轮） | 108/108 站立、108/108 零越尾、`<= 5.0 g`；实机起身柔和但抗推较弱（见踩坑 #5） |
| **备选 Stage 6 基线（极限极速型）** | [stand_com_v2_model_16000.onnx](../training/rdk_dino_stand_com/policies/stand_com_v2_model_16000.onnx) | `26d9c18c680aea0d` | [model_16000.pt](../training/rdk_dino_stand_com/checkpoints/v2_stage6/model_16000.pt)（Stage 6 第 4,000 轮） | 108/108 站立、108/108 零越尾；全 108 条压测目标超限 `<= 0.46 rad`，发力略猛（`6.3–7.1 g`） |

> 放弃部署的候选：`model_22500`（Stage 8 `push_hardening`，原始权重与日志保留于本地归档 `logs/rdk_dino_stand_com_v2_server_archive/`）虽将仿真抗推进一步拉高，但实机起立时频繁出现**两腿前后分叉**（见踩坑 #7），不选作部署版本。

完整配置快照与 SHA256 清单见：[v2_stage7_push/env.yaml](../training/rdk_dino_stand_com/source-configs/v2_stage7_push/env.yaml)、[v2_stage7_push/agent.yaml](../training/rdk_dino_stand_com/source-configs/v2_stage7_push/agent.yaml)、[v2_stage6/env.yaml](../training/rdk_dino_stand_com/source-configs/v2_stage6/env.yaml)、[provenance.json](../training/rdk_dino_stand_com/provenance.json)。

---

## 2. 完整训练配方（Recipe）

所有实现完全隔离在 [src/mjlab_microduck/rdk_dino_stand_com/](../src/mjlab_microduck/rdk_dino_stand_com/) 下，入口自动清除旧实验环境变量（`DINO_STAND_*`、`DINO_PRONE_*`、`MICRODUCK_WARM_START`）。

### 2.1 网络结构：决断式双侧承诺 + 直立等变融合架构（[actor.py](../src/mjlab_microduck/rdk_dino_stand_com/actor.py)）
- 单个共享 MLP `f` + 对称观测归一化器（`update_normalization` 同步喂入 `[raw, M_o(raw)]`，保证均值/方差严格左右对称）。
- 以观测第 4 维 `gy = projected_gravity_b[:, 1]`（左侧贴地 `> 0`，右侧贴地 `< 0`）驱动倒地期 `C1` 光滑承诺门控，并叠加观测第 5 维 `-gz = -projected_gravity_b[:, 2]` 驱动的直立等变融合：
  ```text
  side_commit = smooth_gate(gy,  origin=0.009, slope=60.0)          # 倒地过渡带 [+0.52°, +1.47°]
  upright     = smooth_gate(-gz, origin=0.55,  slope=1/(0.85-0.55)) # 直立融合带 [-gz ∈ 0.55..0.85]
  side        = side_commit * (1 - upright) + 0.5 * upright
  mean        = native * (1 - side) + reflected * side
  native      = f(norm(o))
  reflected   = M_a(f(norm(M_o(o))))
  ```
- **语义保证**：
  - **倒地/仰卧期（`-gz <= 0.55`，倾角 `>= 56.6°`）**：`upright = 0`，与原 v2 逐 bit 一致：`gy <= +0.52°`（含 `0°` 正仰卧与全部右倾）100% 走 `native` 锚定右翻破僵；`gy >= +1.47°` 100% 走 `reflected`，与 `native` 100% 权重共享保住左翻能力。
  - **直立站稳期（`-gz >= 0.85`，倾角 `<= 31.8°`）**：`upright = 1` → `side = 0.5`，精确退化为严格左右等变 `0.5*(native + reflected)`，彻底消除站立微晃跨过 `+0.52°..+1.47°` 时的髋侧摆跳变与脚踝不对称偏置。

### 2.2 零状态库 6 桶成对镜像贴地复位与域随机化（[reset.py](../src/mjlab_microduck/rdk_dino_stand_com/reset.py)、[env_cfg.py](../src/mjlab_microduck/rdk_dino_stand_com/env_cfg.py)）
- **6 类程序化起姿桶**（不依赖任何外部 `.pt` 状态库，全部基于当前 `70.stp` 凸包投影贴地，彻底杜绝空中砸地与仰卧穿地弹飞）：
  1. `standing`：±10° 倾角微扰 + HOME ±0.04 rad（`lift_only=True`）。
  2. `sitting_crouch`：70% 对称坐姿 + 30% 对称深蹲锚点（±0.12 rad，防止低重心半蹲卡死）。
  3. `prone_full`：全角域俯卧 `-90°~+90°`，50% 加密 `±45°–75°` 难角，左右成对镜像。
  4. `side_support`：深侧撑 `±45°–115°`（pitch `±18°`），包含 45% 头壳+脚外沿陷阱、35% HOME↔坐姿屈腿、20% 松弛伸展三模态，左右成对镜像。
  5. `supine_wide`：宽仰卧，由 Stage 2 的 `±45°–90°` 逐步收缩至 Stage 4+ 的 `±10°–90°`（pitch `-12°~+8°`）。
  6. `supine_near`：分层近中线仰卧（`10%` 精确 `0°` 平仰卧，`small_prob` 聚焦 `0°–2.5°`，其余 `2.5°–12°`；含正俯仰 `1.5°–4.5°` 与 `0°–8°`；70% 纯 HOME 贴合实机上电平躺；配整回合固定 `3–6` 子步延迟并重填复位末延迟队列）。
- **核心硬件域随机化（非累积、左右成对）**：
  - 整机对称质量与惯量同比例缩放：`[0.94, 1.06]`（将模型标称质量覆盖至 `~823–928 g`，完整包住实测 `895 g`）。
  - 足底橡胶脚垫摩擦：`[0.40, 1.50]`；**全部非脚底 130 个 PLA 3D 打印外壳碰撞体摩擦**：Stage 2+ 启用 `[0.15, 0.65]`（覆盖光滑瓷砖/桌面 `0.15–0.25` 到木地板/胶垫）。
  - BAM 舵机摩擦缩放：`[0.85, 1.60]`；电池供电 `vin_range = (6.4, 8.4) V`、负载压降系数 `[0.0, 0.30]`；编码器零偏 `[-0.025, +0.025] rad`；关节观测噪声 `[-0.01, +0.01] rad`；碰撞槽扩容 `nconmax = 256`。
  - 真生效 IMU 安装误差课程：`2° → 4° → 6°`（直接刷新 `env._imu_misalign_quat`，旋转轴成对镜像）。
  - 推扰隔离：倒地起姿在固定起跑时钟前（非站立桶 `< 2.50 s` 或尚未达到宽直立）**100% 屏蔽外部推扰**，直立站稳后由三路互斥锁调度持续外力、周期冲量与中频标准推（详见 2.3 与踩坑 #6）。

### 2.3 30 项奖励、站稳抗推机制与终止护栏（[rewards.py](../src/mjlab_microduck/rdk_dino_stand_com/rewards.py)、[env_cfg.py](../src/mjlab_microduck/rdk_dino_stand_com/env_cfg.py)）
在基础 StandUp 模板（站立高度/直立/姿态/角速度/角动量/自碰撞/头部跟踪等）之上，核心定制与包装项包括：
- **基础外层包装**：`upright_leg_home`（倒地松绑腿 HOME，推后 `0.70 s` 恢复窗内减权至 `0.25×` 放行迈步）、`complete_standing_goal` / `complete_body_goal`（头姿与躯干联合乘性调制，防低头骗分）。
- **目标角超限 + 数值防爆封顶**：`position_and_target_limits`（保留 `0.30 rad` 正常过冲驱动，超限施加线性 + `2×` 二次惩罚，单步封顶 `60.0`）、`clamped_action_rate_l2`（封顶 `100.0`，强推首段 `0.40 s` 放宽至 `0.35×` 支持快速反推）、`finite_state_blowup` 终止（`|q|>15 rad` / `|v|>150` / `|z|>5 m` 立刻重置）。
- **清洁双足支撑**：`clean_stance_non_sole_contact`（`-1.5`，排除低位脚板/围边/脚趾 `FOOT_BASE_GEOMS`，保留离地 `+17.9/+20.7 mm` 脚踝内外耳）与 `clean_stance_dual_sole`（`+1.0`，要求双脚底 `>= 0.5 N` 且足底法向平踏 `<= 20°`；推后 `0.70 s` 恢复窗内允许单脚干净迈步得分 `0.75`）。
- **IMU 同口径宽背向软越尾**（`BilateralTailPenalty`，不早停）：按与 actor `obs[4]` 同源的 `_sensed_down_left` 判定方向；`<= +0.52°` 锚定 `RIGHT(-)`、`>= +1.5°` 锚定 `LEFT(+)`；反向超 `1.5°` 计费、超 `2.5°` 锁定 `crossed`；同时覆盖从 `prone_full` 意外翻入背撑区的轨迹。另挂 5 ms 子步只读严口径监控 `StrictTailSubstepMonitor`。
- **分期起身里程碑 + 统一成功判据**（`StandComRecoveryTracker` + `StandComProgress`）：单脚掌接管（`+0.35`，强制读取 `tail.side` 锁定同侧脚且越尾取消资格）→ 早期站稳（`+0.40`）→ 连续 `0.50 s` 干净双足站稳（`+0.25`）；`recovery_anti_fallback` 惩罚低位反复回落与撑头停滞（单回合封顶 `0.32`）；课程统计 `clean_success = stood & ~relapsed & ~tail_crossed`，且 `supine_near` 升档同时考核左右各自成功率。
- **硬件冲击与护头**：`prone_trunk_impact`（全角俯卧躯干冲击）、`side_supine_trunk_impact`（超过 `1.5 g` 才计费的温和翻滚制动）、`head_impact_and_frontal_first_touch`（站稳后摔倒护头）。
- **站稳抗推三路互斥体系 + 推倒重罚**（Stage 7–8 新增）：
  - `PostStanceSustainedPush`（`mode="step"`）：对 `trunk_base`（55%）与 `head_roll`（45%）施加 `0.15–0.35 s` 持续世界系水平外力（60% 聚焦机器人矢状面前后 `±30°`，40% 全向 `360°`），冷却 `1.4–2.4 s`，倾角 `> 45°` 或复位立刻清零。
  - `post_stance_periodic_push` 升级叠加 roll/pitch 角速度冲击 `ang_vel_max`，并与持续外力、中频标准推共享互斥锁（恢复窗或外力进行中绝不叠加另一路推扰）。
  - **固定起跑时钟解耦**：推扰资格与 `PostStanceTopplePenalty`（第 30 项奖励：站立后跌倒一次性 `2.5` + 持续 `1.0/s`，0.50 s 干净站稳后重新武装）完全与 `stance_confirmed` 解耦（站立桶 `0.10/0.30 s` 无条件生效，非站立桶固定 `2.50 s` 后宽直立生效），彻底封死躲推漏洞。

### 2.4 单一 9 阶段性能门控课程总线（[stages.py](../src/mjlab_microduck/rdk_dino_stand_com/stages.py)、[progress.py](../src/mjlab_microduck/rdk_dino_stand_com/progress.py)）

所有起姿配比、跌倒终止开关、推扰（含持续外力与角速度冲击）、DR、头/躯干指令档位和惩罚权重在升档时原子同步（4096 环境，`24 steps/iter`，`lr=1e-3`）：

| Stage | 名称 | min / waive | 6 桶配比 `(stand, sit, prone, side, wide, near)` | IMU / 周期推(线/角) | 持续外力(躯干/头) | `act_rate` / `topple` | `prone` / `side_sup` / `tail` / `head` | `body_w` / `torque` |
| :---: | --- | :---: | --- | :---: | :---: | :---: | :---: | :---: |
| 0 | `stand_bootstrap` | 0 / 0 | `(.85, .15, 0, 0, 0, 0)`（开跌倒早停） | 2° / 0.00 / 0.0 | 0 / 0 N | -0.10 / 0.0 | 0 / 0 / 0 / 0 | 0.0 / 0 |
| 1 | `sit_and_prone` | 500 / 1500 | `(.25, .25, .50, 0, 0, 0)` | 2° / 0.08 / 0.0 | 0 / 0 N | -0.15 / 0.0 | 0 / 0 / 0 / 0 | 0.0 / 0 |
| 2 | `wide_supine_intro` | 1200 / 3500 | `(.15, .15, .30, 0, .40, 0)` | 4° / 0.12 / 0.0 | 0 / 0 N | -0.25 / 0.0 | -2 / -1 / **-0.5** / 0 | 0.0 / 0 |
| 3 | `side_support_and_near_intro` | 3000 / 7000 | `(.10, .10, .22, .20, .26, .12)` | 4° / 0.18 / 0.0 | 0 / 0 N | -0.40 / 0.0 | -5 / -2 / -1.5 / -0.3 | 0.0 / 0 |
| 4 | `near_midline_focus` | 5500 / 10500 | `(.08, .10, .20, .20, .17, .25)` | 6° / 0.25 / 0.0 | 0 / 0 N | -0.60 / 0.0 | -10 / -2.5 / -2.0 / -1.0 | 1.5 / 0 |
| 5 | `body_control_and_damping` | 8500 / 14500 | `(.08, .10, .19, .20, .17, .26)` | 6° / 0.28 / 0.0 | 0 / 0 N | -0.75 / 0.0 | -10 / -3.0 / -2.5 / -2.0 | 3.0 / 0 |
| 6 | `final_hardening` | 12000 / 16500 | `(.08, .10, .19, .20, .17, .26)` | 6° / 0.30 / 0.0 | 0 / 0 N | -0.90 / 0.0 | -10 / -3.0 / -3.0 / -3.0 | 4.0 / `-1e-3` |
| **7** | **`push_intro`（推荐部署止步点）** | **18000 / 18000** | **`(.32, .08, .14, .14, .13, .19)`** | **6° / 0.35 / 0.8** | **3.2 / 1.7 N** | **-0.75 / -0.6** | **-10 / -3.0 / -3.0 / -3.0** | **4.0 / `-1e-3`** |
| 8 | `push_hardening`（实机分叉过拟合） | 19500 / 20000 | `(.32, .08, .14, .14, .13, .19)` | 6° / 0.50 / 1.3 | 4.6 / 2.4 N | -0.75 / -1.0 | -10 / -3.0 / -3.0 / -3.0 | 4.0 / `-1e-3` |

---

## 3. 策略修改决策演进（Git 脉络）

| 阶段 / Commit | 核心改动 | 驱动问题与决策依据 |
| --- | --- | --- |
| `b704a9e` | 保留 v1 训练快照 | 确立隔离边界，绝不污染旧 `rdk-dino-stand-com` 分支与服务器目录。 |
| `2167e75` | **引入 v2 双侧承诺架构** | v1 严格等变策略 `0.5*(native + reflected)` 在 `0°` 正仰卧发生**左右力矩对称抵消死锁**，导致平躺空蹬起不来。改为由 `obs[4]` 驱动的 `BilateralCommitStandActor`（平仰卧走单边破僵，侧倾区精确权重共享），并补齐深侧撑采样、二次目标超限罚项与温和翻滚冲击制动。 |
| `5cd450d` | **移植 132 碰撞体 `rdk-workspace` 模型 + 130 几何 PLA 摩擦 DR** | 实机外壳含外露 `7.9 mm` 的三段背角、双手六指、分段头罩及 46 段脚部，旧粗代理碰撞模型会漏掉仰卧背角支点与低摩擦 PLA 打滑。同步纳入背角到 `REAR_SUPPORT_GEOMS`、将 130 个非脚底外壳摩擦随机化到 `[0.15, 0.65]`、扩容 `nconmax=256`。 |
| `ff66425` | **修复 46 段脚部低位擦地误判** | 新脚部模型上线后发现正常微晃即触发 `non_sole_n` 假阳性（见踩坑 #1）。将脚板/围边/脚趾归入 `FOOT_BASE_GEOMS` 移出非脚底惩罚，仅保留离地 `+17.9/+20.7 mm` 脚踝内外耳，并在 `clean_stance` 中增加足底法向平踏 `sole_cos >= cos(20°)` 硬门控。 |
| `a87d333` | **方案 A：窄门控 `[+0.52°, +1.47°]` + 1.5° IMU 同口径越尾锁 + 统一接管/成功判据** | `model_3250` 实测回放发现近中线 `-3°..-1°`、`+3°` 与 `pitch=+10° ±5°` 出现**越尾翻身**（见踩坑 #2）。收窄门控并把 `<= +0.52°` 锚定锁右、把越尾判定对齐至 `_sensed_down_left`、把 `tail_penalty` 提前至 Stage 2（`-0.5`）、统一 `StandComRecoveryTracker` 与 `StandComProgress` 的侧别与合法成功口径，且通过 `reflected = M_a(native(M_o(o)))` 100% 权重共享保住左翻能力。 |
| `f2cb3d7` | **有限态发散熔断与罚项硬封顶** | Stage 5 运行至 `Iter 11,011–11,080` 时因单步非 NaN 物理尖峰打爆 Critic（见踩坑 #3）。对 `position_and_target_limits`（上限 `60`）和 `action_rate_l2`（上限 `100`）加非侵入封顶，并新增 `finite_state_blowup` 终止项，从干净的 `model_11000.pt` 续训直通 Stage 6 满额收敛。 |
| `a70e19e` | **外科式并入 `rdk-workspace`** | 归档 `model_18000 / 16000` 并无冲突合并入主工作分支 `rdk-workspace`。 |
| `73077b6` | **修复 `EventManager.active_terms` 课程同步 Bug + 直立等变融合 + Stage 7 抗推框架** | `model_18000` 实机起身优异但抗推偏弱。排查发现两大根因：① `progress.py` 对 `event_manager.active_terms`（按 mode 分组的字典）做字符串 `in` 查找永远为 `False`，导致前 18,000 轮所有推扰为 `0`、CoM DR 锁死在 `±3 mm`；② `actor.py` 倒地门控在直立时仍生效，跨 `+0.5°..+1.5°` 触发 `8.2°` 髋侧摆跳变（见踩坑 #5）。 |
| `33dfaff` | **解耦躲推漏洞 + 三路推扰互斥锁 + Stage 7/8 两阶段渐进** | Stage 7 首跑 200 轮即截获奖励漏洞：推扰/推倒重罚挂钩 `stance_confirmed` 且三路叠加（初始推倒率 `94.5%`），策略故意破坏站稳确认躲推（`cfrm 87%→44%`，见踩坑 #6）。改为固定起跑时钟解耦 + 互斥锁 + Stage 7 `push_intro`（`3.2/1.7 N`）→ Stage 8 `push_hardening`（`4.6/2.4 N`），续训 4,500 轮（`Iter 18,001→22,500`）全程稳定无漏洞；结合实机反馈优选 Stage 7 完赛点 `model_19500` 作为部署版本（见踩坑 #7）。 |

---

## 4. 训练踩坑过程与根因复盘

### 踩坑 1：移植 46 段脚部碰撞体后 `clean_stance` 假阳性卡死课程
- **现象**：切换精细脚部碰撞网格后，机器人明明双脚站直，但 `non_sole_n` 持续非零，`clean_stance` 偏低并拖慢阶段晋升。
- **根因**：新版 46 段脚部中，脚板、围边和脚趾底面距橡胶脚垫底面仅 `0.64–6.5 mm`，轻微重心偏移就会擦地；旧逻辑把除两块橡胶垫外的全部碰撞体一律算作 `non_sole_n`。
- **解法**（`ff66425`）：将低位脚底结构（`FOOT_BASE_GEOMS`）移出 `non_sole_n`，仅监控离地 `+17.9/+20.7 mm` 的脚踝内外耳（`FOOT_EAR_GEOMS`），同时要求真实足底法向与地面夹角 `<= 20°`（`sole_cos >= FLAT_COS`），避免靠脚尖/脚边立起骗分。

### 踩坑 2：宽门控 + `0°` 不锁向 + 世界系/IMU 系口径错位 → 近中线越尾翻身
- **现象**：首轮 v2 训到 `model_3250` 时，训练日志成功率虽高，但独立 CPU MuJoCo 回放审计暴露出 `-3°/-2°/-1°`、`+3°` 及 `pitch=+10° ±5°` 样本**越过脊背/尾巴翻身**（不满足"必须从贴地侧翻身"的实机硬约束）。
- **根因（四重叠加）**：
  1. **核心根因**：旧门控为 `[+2.0°, +4.9°]` 且 `0°` 正仰卧不锁方向，导致 `native` 网络自发在 `0°` 附近向左破僵（`LEFT(+)`）、而在 `<= -5°` 向右翻（`RIGHT(-)`），在 `native` 内部产生**符号反转断层**，把 `-3°..-1°` 拉向错误一侧越尾。
  2. **传感器口径冲突**：`BilateralTailPenalty` 用世界系真实 `down_left`，而 Actor 看的是叠加了高达 `6°` 安装误差 DR 的 `obs[4]`；在近中线 `±1.5°–5°` 内，两者方向相反，奖励和策略互相打架。
  3. **判据割裂**：`StandComRecoveryTracker` 的脚掌接管读的是旧的 `reset.initial_side_sign`（5° 阈值），而非越尾模块锁定的 `tail.side`；且 `StandComProgress` 将越尾后站起来的回合依然计为成功。
  4. **引导滞后**：Stage 2 已有 40% 大角度仰卧，但 `tail_penalty_weight = 0`，错过了最早塑形窗口。
- **解法与验证**（`a87d333`）：实施**方案 A**（门控收窄到 `[+0.52°, +1.47°]`、`<= +0.52°` 锚定锁右、越尾对齐 `_sensed_down_left` 并收紧到 `1.5°/2.5°`、Stage 2 起启用 `-0.5` 越尾罚、统一接管与成功判据并双侧分别考核 `supine_near`）。从 `model_4000.pt` 续训仅 **11 分钟（`Iter 4,250`）**，`soft_tail_rate` 即从 `15.15%` 断崖跌至 `0.00%`；52 姿态 CPU MuJoCo 审计确认所有 `|roll| >= 1.0°`（含 `pitch=+10°`、低摩擦 PLA `μ=0.18`）**52/52 站稳、0 次越尾**，左右镜像耗时完全一致。
- **常见疑虑澄清**：*中线固定右翻会不会学不到左翻？* 不会。因为 `gy >= +1.5°` 时网络执行 `M_a(native(M_o(o)))`，**所有左翻经验通过镜像映射实时训练同一套 `native` 权重**，无需人为提高左翻采样占比，反而必须保持 `50%/50%` 精确对称采样。

### 踩坑 3：`Iter 11,011–11,080` 非 NaN 有限态尖峰炸毁 Critic（`value_loss = 2.1×10^11`）
- **现象**：Plan A 续训一路顺畅通过 Stage 3/4/5 并保存了干净的 `model_11000.pt`（`Mean value loss = 0.1194`、`Mean reward = 57.34`、`soft_tail_rate = 0.00%`）。但随后在 `Iter 11,011–11,080` 突发雪崩：`dof_pos_limits` 飙至 `-38,962 / -74,332`、`action_rate_l2` 飙至 `-159`、`Mean reward = -1,284,601`、`Mean value loss = 2.1×10^11`，探索 `std` 从 `0.18` 失控拉升至 `0.22`。
- **根因**：`MicroduckStandUpRlCfg` 的 `clip_actions = None`，上游 `Patch 1` 仅拦截 `NaN/Inf` 而不拦截极大有限值；一旦 4096 个环境中出现单个极端物理接触穿透/动作离群，`position_and_target_limits` 中无上限的 `excess.square()` 会把单步回报炸成百万级负数，Critic MSE 瞬间爆表并诱发正反馈发散。
- **解法与实战验证**（`f2cb3d7`）：
  1. `position_and_target_limits`：`original <= 50`、`excess <= 3.0 rad`、单步总费用封顶 `60.0`（正常 `< 2 rad` 超限完全无侵入）。
  2. `action_rate_l2` 包装 `clamped_action_rate_l2(max_cost=100.0)`。
  3. 新增 `finite_state_blowup` 终止项（`|q|>15 rad` / `|v|>150` / `|z|>5 m` 立刻熔断重置）。
  - **实战效果**：从 `model_11000.pt` 续训期间，确实在 `Iter 11,040`（`vl=8,000`）、`Iter 17,254/17,305`（`vl=179/1,197`）与 `Iter 17,904`（`vl=4,806`）**三次再次遇到瞬时有限尖峰**；护栏全部成功兜底，回报未失控且 Critic 均在 **2–3 轮内自愈回落到 `0.11–0.20`**，顺利跑满 Stage 6 全程。

### 踩坑 4：工程运维细节
1. **续训 CLI 参数**：直接通过 `python -m mjlab_microduck.rdk_dino_stand_com.train` 启动时，`tyro` 不识别 `--init-checkpoint`，需使用原生 mjlab 续训参数：
   ```bash
   bash training/rdk_dino_stand_com/train_server.sh train \
     --agent.resume True \
     --agent.load-run <run_dir_name> \
     --agent.load-checkpoint model_11000.pt
   ```
2. **Stage 6 升档后的回报"表观下降"**：在 `Iter 12,000` 自动进入 Stage 6 时，`Mean reward` 从 `57.8` 降至 `39.9`——这并非策略退化，而是配方主动下调 `standing_composite (2.5→1.5)`、`upright_sharp (1.0→0.5)`、`height_sharp (0.5→0.2)` 以释放大幅躯干姿控 `body_pose_tier=3`，同时开启 `joint_torque_rate_l2 = -1e-3` 与更强平滑/护头惩罚所致。约 350 轮内 6 桶成功率即全部回弹至 `99%+`，随后平稳爬升至 `44–46.85`。
3. **Windows `autocrlf` 误伤标定 JSON**：在 Windows 下 `rdk_dino.json` 与 `wonderduck.json` 可能因换行符显示 modified；提交时严禁 `git add -A`，必须显式指定改动文件，以免破坏 BAM 标定 SHA256 校验。

### 踩坑 5：`model_18000` 实机抗推偏弱的两大隐藏根因（`EventManager.active_terms` 静默失效 + 直立门控 `8.2°` 跳变）
- **现象**：`model_18000` 在实机上跌倒起身连贯柔和，但站稳后轻推即晃倒，895 g 独立压测确认其后推躯干 `< 2.0 N`、前推仅 `3.5 N`、前/后戳头仅 `1.2 N`。
- **根因（双重叠加）**：
  1. **事件课程静默失效（最核心 Bug）**：[progress.py](../src/mjlab_microduck/rdk_dino_stand_com/progress.py) 原写 `if "push_robot" in env.event_manager.active_terms:`，但 `mjlab 1.3.0` 中 `EventManager.active_terms` 返回的是 `dict[EventMode, list[str]]`（键仅为 `"startup"/"reset"/"interval"/"step"`），而 `RewardManager.active_terms` 返回的是 `list[str]`。这导致**全部 18,000 轮训练期间 `push_robot`、`post_stance_standard_push`、`randomize_com`、`randomize_head_com` 从未随阶段刷新**——`model_18000` 实际全程在 `0 N / 0 m/s` 零推扰、`±3 mm` CoM DR 下训练！
  2. **直立期非等变门控跳变**：`actor.py` 的 `[+0.52°, +1.47°]` 倒地承诺门控未按直立度衰减，导致站立时横滚角刚跨过 `+0.5°..+1.5°`，左右髋侧摆突发 **`8.0°–8.2°` 阶跃跳变**（0.1° 步进最大单步跳 `1.29°`）、脚踝不对称切换 `4.1°`，在抗侧推时放大失稳。
- **解法与验证**（`73077b6`）：新增 `_has_event_term` 跨 mode 查找并在 CPU 回归测试中硬断言 Stage 6/7/8 全部事件参数真实生效；在 `actor.py` 增加 `-gz ∈ [0.55, 0.85]` 光滑直立融合，将跨带最大单步跳变从 `1.29°`（总跳 `8.2°`）降至 **`0.10°`**，且倒地期逐 bit 不变。

### 踩坑 6：Stage 7 首跑 200 轮触发“破坏站稳以躲推”奖励漏洞
- **现象**：首次直接从 `model_18000.pt` 切入单阶段满额 Stage 7（三路推扰并发且无互斥：躯干 `4.5 N`/头 `2.4 N` 冷却 `0.6–1.5 s` + 速度 `0.55 m/s` + 角速度 `1.5 rad/s` + 标准推 `0.20 m/s`，且推扰与 `post_stance_topple_penalty` 挂钩 `stance_confirmed`），仅跑 200 轮（`Iter 18,020 → 18,214`）就出现经典奖励漏洞：
  - `height_stand_sharp`（`0.258→0.292`）、`standing_composite`（`0.810→1.068`）、`clean_stance`（`0.446→0.509`）全部上升，但 **`stance_confirmed`（连续 0.50 s 干净站稳）却从 `87.1%` 断崖跌至 `44.0%`**！
- **根因**：三路推扰高频叠加导致每 6 s 回合承受 ~11 次重叠猛撞，初始推倒率高达 **`94.5%`**（站立存活仅 `0.8%`）。策略迅速发现：只要每隔 `< 0.50 s` 轻抬脚尖/微晃 1 步打断 `stance_confirmed` 计时，就能白拿 98% 的站立正向奖励，同时在 70% 非站立回合中 **100% 躲开全部推扰与 `-3.0` 推倒重罚**！
- **解法与验证**（`33dfaff`）：
  1. **固定起跑时钟解耦**：彻底移除推扰与 `PostStanceTopplePenalty` 对 `stance_confirmed` 的依赖（站立桶 `0.10/0.30 s` 无条件生效，非站立桶固定 `2.50 s` 后宽直立生效），堵死躲推漏洞；
  2. **三路互斥锁 + 拉长冷却（`1.4–2.4 s`）**：任何一路推扰触发或恢复窗未结束时，严禁叠加另一路推扰，保证每回合 2–3 次清晰独立可救回推扰；
  3. **拆分为两阶段渐进**：先跑 Stage 7 `push_intro`（`3.2 N / 1.7 N / 0.35 m/s / 0.8 rad/s`，对齐前沿，初始站立存活率抬升至 `28%→48%`），达标后再升 Stage 8。
  - **实战效果**：1,500 轮内（`Iter 18,001 → 19,500`）`stance_confirmed` 稳守 `90–95%`、`topple_rate` 从 `62.8%` 降至 **`5.5–8.6%`**、6 桶全部达到 `80–90%`、`soft_tail_rate` 降至 `0.00–1.07%`，以 `metrics_passed` 自动晋升 Stage 8。

### 踩坑 7：Stage 8 过强推扰诱发实机起立“两腿分叉”（`model_22500` vs `model_19500`）
- **现象**：Stage 8（`4.6 N` 躯干 / `2.4 N` 头部 + `0.50 m/s` + `1.3 rad/s` + `topple=-1.0`）持续续训至 `Iter 22,500` 后，在仿真 895 g 抗推与 108 组起身压测中均表现强劲（`108/108` 零越尾、躯干前后 `6.5 N`、四向戳头 `2.2–3.0 N`），但**真机实测发现 `model_22500` 站起来时经常出现两腿明显前后分叉**，观感与步态协调性反而不如 `model_19500`。
- **定量定位与根因**：
  - 在 `7.0 V + μ=0.55 + 2° 齿隙` 起身过程追踪直立过渡期（`-gz > 0.85`）双髋俯仰分叉角 `|left_hip_pitch - right_hip_pitch|` 峰值：
    - `model_18000`：`41.6°`
    - **`model_19500`（Stage 7）**：**`41.6°`**（与 `18000` 完全一致，保持柔和并腿起身）
    - **`model_22500`（Stage 8）**：飙升至 **`71.3°`（+29.7° 巨大剪刀步分叉！）**，且 108 组起身最大冲击由 `<= 4.5 g` 抬升至 `5.5 g`（训练末期探索 `std` 停留在 `0.30`，高于 Stage 7 的 `0.25`）。
  - **物理机制**：Stage 8 的 `4.6 N × 0.35 s` 持续推力已超过 895 g 小双足静态抗倾覆力矩的 `130%`，策略被迫演化出**极度敏感的大跨度剪刀步反射**；当机器人在翻身起立末段速度与倾角尚未完全归零时，该条件反射被误触发，直接在起立瞬间劈出大步分叉。
- **决策与后续经验**：
  - **立即选用 `model_19500` 作为当前部署版本**：它在 895 g 压测中兼得**最优柔和起身（`108/108`、`<= 4.5 g`、起立分叉仅 `41.6°`）、零直立跳变（`0.10°`）与大幅增强的抗推能力（前/后躯干 `6.0 / 6.5 N`、左右 `4.0 / 4.5 N`、前/后戳头 `2.8 / 2.0 N`）**。
  - **后续若需进一步拉满四向抗推（尤其左侧/后侧）**：不要把单步持续推力拉到 `4.6 N`（会导致 `std` 抬升至 `0.30+` 并泛化出大剪刀步），建议从 `model_19500.pt` 出发将推力上限温和控制在 **`3.6–3.8 N` 躯干 / `2.0 N` 头部**、维持 `post_stance_topple_weight = -0.6` 与 `std <= 0.26`，并在起立直立过渡期保持较高 `pose_stand_legs` 约束（仅在真正推扰恢复窗内放宽），同时把 [eval_push_stress.py](../training/rdk_dino_stand_com/eval_push_stress.py) 中的 `rise_peak_hip_pitch_split_deg <= 48°` 纳入上机前必检门禁。

---

## 5. 本地 895 g 双项硬件极限压测与终选对比

### 5.1 108 组 6 工况起身极限压测（[eval_hardware_stress.py](../training/rdk_dino_stand_com/eval_hardware_stress.py)）

在本地 CPU MuJoCo 下按**实测整机质量 895 g** 进行 6 组恶劣条件 × 18 个对称/近中线/倾斜/侧卧/俯卧起姿（各 **108 条轨迹**）验收：

- `A_nominal_895g`：7.4 V，摩擦 1.0×，脚垫 `μ=0.80`，PLA `μ=0.25`，延迟 4 子步（20 ms）
- `B_lowV6.8_fric1.5`：6.8 V 低电 + 1.5× BAM 摩擦 + 延迟 6 子步（30 ms）
- `C_slip_PLA0.18`：6.8 V + 1.2× 摩擦 + 脚垫 `0.60` + 超滑 PLA `0.18` + 延迟 5 子步
- `D_gear_play_2deg`：2° 真实串联齿轮间隙（输出端编码器 PD 反馈、电机端反电动势/摩擦）
- `E_strict_clamp0`：零裕量目标角度硬裁剪 `clamp(0)`（检验低超限依赖度）
- `F_torture_combo`：6.8 V + 1.4× 摩擦 + 脚垫 `0.65` + PLA `0.20` + 2° 齿隙 + `clamp(0)` + 30 ms 延迟 **6 项全叠加**

| 895 g 压测场景 | `model_18000` (Stage 6 基线) 站 / 越 / 均(慢) / `hdN` / `g` / `over` | **`model_19500` (Stage 7 首选)** 站 / 越 / 均(慢) / `hdN` / `g` / `over` | `model_22500` (Stage 8 放弃) 站 / 越 / 均(慢) / `hdN` / `g` / `over` |
| --- | --- | --- | --- |
| `A_nominal_895g` | 18/18 \| 18/18 \| 0.42s (0.52s) \| 34.4N \| 4.5g \| 0.40 | **18/18 \| 18/18 \| 0.42s (0.56s) \| 36.7N \| 4.5g \| 0.42** | 18/18 \| 18/18 \| 0.45s (0.72s) \| 36.1N \| 4.6g \| 0.51 |
| `B_lowV6.8_fric1.5` | 18/18 \| 18/18 \| 0.51s (0.64s) \| 33.7N \| 4.8g \| 0.51 | **18/18 \| 18/18 \| 0.52s (0.68s) \| 36.2N \| 4.5g \| 0.42** | 18/18 \| 18/18 \| 0.55s (0.76s) \| 32.0N \| 5.0g \| 0.54 |
| `C_slip_PLA0.18` | 18/18 \| 18/18 \| 0.45s (0.54s) \| 35.0N \| 4.9g \| 0.40 | **18/18 \| 18/18 \| 0.46s (0.58s) \| 34.7N \| 4.2g \| 0.39** | 18/18 \| 18/18 \| 0.47s (0.60s) \| 33.4N \| 5.5g \| 0.53 |
| `D_gear_play_2deg` | 18/18 \| 18/18 \| 0.41s (0.52s) \| 33.8N \| 4.0g \| 0.39 | **18/18 \| 18/18 \| 0.43s (0.54s) \| 37.4N \| 4.0g \| 0.42** | 18/18 \| 18/18 \| 0.44s (0.58s) \| 31.7N \| 4.6g \| 0.50 |
| `E_strict_clamp0` | 18/18 \| 18/18 \| 0.48s (0.66s) \| 37.0N \| 5.0g \| 0.51 | **18/18 \| 18/18 \| 0.47s (0.58s) \| 37.2N \| 4.4g \| 0.45** | 18/18 \| 18/18 \| 0.47s (0.64s) \| 34.7N \| 4.3g \| 0.51 |
| `F_torture_combo` | 18/18 \| 18/18 \| 0.72s (2.06s) \| 33.1N \| 4.2g \| 0.67 | **18/18 \| 18/18 \| 0.53s (0.66s) \| 34.5N \| 4.1g \| 0.45** | 18/18 \| 18/18 \| 0.57s (0.68s) \| 30.2N \| 5.4g \| 0.55 |

### 5.2 严格独立复位 895 g 抗推与起立分叉对比（[eval_push_stress.py](../training/rdk_dino_stand_com/eval_push_stress.py)）

每次试验新建独立 `MjData + MujocoController`（零跨次状态残留）：

| 压测项（895 g） | `model_18000` (Stage 6) | **`model_19500` (Stage 7 首选)** | `model_22500` (Stage 8 放弃) |
| --- | :---: | :---: | :---: |
| 直立 `roll ∈ [-2°, +2°]` 单步最大跳变 | `1.29°`（总跳 `8.2°`） | **`0.10°`** | `0.13°` |
| 起立直立过渡期峰值分腿角 `|L_hp - R_hp|` | `41.6°` | **`41.6°`**（干净并腿） | **`71.3°`**（实机明显分叉 ❌） |
| **标称 7.4 V** 速度冲量 F / B / L / R (m/s) | `0.80 / 0.40 / 0.60 / 0.60` | **`1.20 / 0.90 / 0.70 / 0.70`** | `1.20 / 0.80 / 0.90 / 0.90` |
| **标称 7.4 V** 持续推躯干 0.25 s F / B / L / R (N) | `3.50 / <2.00 / 4.00 / 3.50` | **`6.00 / 6.50 / 4.00 / 4.50`** | `6.50 / 6.50 / 3.50 / 4.00` |
| **标称 7.4 V** 持续戳头 0.30 s F / B / L / R (N) | `1.20 / 1.20 / 2.00 / 1.50` | **`2.80 / 2.00 / 2.60 / 1.50`** | `3.00 / 2.20 / 2.80 / 2.60` |
| **低压高阻 6.8 V / 1.4×** 持续推躯干 F / B / L / R (N) | `2.00 / <2.00 / 3.50 / 4.00` | **`5.00 / 5.00 / 3.00 / 3.00`** | `6.00 / 6.00 / 5.50 / 3.50` |
| **低压高阻 6.8 V / 1.4×** 持续戳头 F / B / L / R (N) | `1.20 / <1.00 / 2.00 / 1.80` | **`2.60 / 1.50 / 1.50 / 1.50`** | `3.00 / 1.80 / 1.50 / 3.00` |

### 关键结论
1. **`model_19500` 是当前综合最优部署点**：不仅把 108 组极限起身进一步压柔至全工况 **`<= 4.5 g`**、把 `F_torture_combo` 最慢起身时间从 `2.06 s` 缩短至 **`0.66 s`**、超限从 `0.67 rad` 压至 **`0.45 rad`**，而且彻底消除直立跳变、将 895 g 标称四向躯干抗推大幅拉升至 **`6.0 / 6.5 / 4.0 / 4.5 N`**，且保持干净并腿起立（`41.6°`）。
2. **`model_22500` 的取舍价值**：验证了 Stage 8 满额推扰在纯抗推指标上的上限，但也通过真机测试暴露出**极强推力 + 高 `std=0.30` 会诱发起立期大剪刀步分叉（`71.3°`）**的重要边界，为后续进一步微调提供了清晰量化红线。

---

## 6. 复现与完整训练谱系

所有远端原始日志、TensorBoard 事件与全部检查点（`model_250..22500.pt`）均已完整拉回本地备份至 `logs/rdk_dino_stand_com_v2_server_archive/`（git 忽略目录，训练机释放后数据仍完整保留）：

- **Run 1（零起步 → `Iter 4,000`）**：`2026-11-28_19-19-18_stand_com_v2_30k_20261128T111901Z`（commit `ff66425`，发现近中线越尾后切入方案 A）
- **Run 2（方案 A `model_4000.pt` → `model_11000.pt`）**：`2026-11-28_22-08-33_stand_com_v2_30k_20261128T140817Z`（commit `a87d333`，4004→Stage 3，5500→Stage 4，8500→Stage 5；`Iter 11,011` 触发 Critic 爆炸后回退至干净的 `model_11000.pt`）
- **Run 3（加护栏 `model_11000.pt` → `model_18000.pt`）**：`2026-11-29_08-02-07_stand_com_v2_30k_20261129T000151Z`（commit `f2cb3d7`，11010 回切 Stage 5，12000 自动升入 Stage 6 `final_hardening`，连续平稳收敛至 `18,062` 主动收工；RTX 4090 4096 env，`~2.48 s/iter`，本段耗时 `~4.9 h`）
- **Run 4（废弃试跑 `Iter 18,001 → 18,214`）**：`2026-11-29_16-02-51_stand_com_v2_stage7_push_18000`（commit `73077b6`，10 分钟首次巡检即截获 `stance_confirmed` 躲推漏洞并立即终止，详见踩坑 #6）
- **Run 5（最终抗推续训 `model_18000.pt` → `model_19500.pt` → `model_22500.pt`）**：`2026-11-29_16-20-21_stand_com_v2_stage78_push_18000`（commit `33dfaff`，`~2.59 s/iter`，总耗时 `~3.2 h`）：
  - `18,001 → 19,500`（Stage 7 `push_intro`）：`topple_rate 62.8% → 5.5–8.6%`，6 桶全线 `80–90%`，`soft_tail_rate 0.00–1.07%`，以 `metrics_passed` 自动晋升 Stage 8；产出**首选部署版 `model_19500.pt / stand_com_v2_model_19500.onnx`**；
  - `19,500 → 22,500`（Stage 8 `push_hardening`）：`topple_rate` 由初切 `42.6%` 收敛至 `21.6%`、`standing` 升至 `45–52%`、`soft_tail_rate 1.84%`，全程全惩罚 `≤ 0`、`nan=0`、`blowup=0`；经实机验证暴露起立分叉后仅作本地研究归档不选作部署。
