# RDK_Dino 综合从零起身站立配方（`rdk_dino_stand_com`）

本目录实现综合四个实验分支实证经验的 RDK_Dino 从头训练起身站立配方：

- **任务 ID**：`Mjlab-StandUp-Com-Flat-RDK_Dino`
- **实验名**：`rdk_dino_stand_com`（默认 `4096` 环境 × `30,000` 轮，每 `250` 轮保存 PT + 内置归一化单图 ONNX）
- **部署契约**：严格锁定公版 `70.stp` 模型（HOME 根高 `115.154 mm`）、`013/004` M6 BAM 标定（`6.4–8.4 V`，`3–6` 个 5 ms 子步延迟）、61 维 actor 观测 → 14 路舵机动作，由 `RdkDinoOnPolicyRunner` 原生导出。

## 核心设计

1. **架构级严格左右等变策略（`actor.py`: `EquivariantStandActor`）**：
   前向执行 $\mu(o) = \tfrac{1}{2}(f(\text{norm}(o)) + M_a f(\text{norm}(M_o(o))))$ 并在 `update_normalization` 同步喂入 `[raw, M_o(raw)]`，从第 0 步起数学上根除单侧翻身坍缩，并在近中线 `gy ≈ 0` 噪声死区天然输出对称起手动作。
2. **单一 7 阶段性能门控课程总线（`stages.py` + `progress.py`）**：
   移除全部 14 个模板固定步数课程，由 `StandComStageCurriculum` 统一原子驱动起姿、跌倒终止、推扰、CoM/头 CoM/IMU/外壳摩擦 DR、头/躯干指令与全部后置惩罚权重；晋升门槛采用真正 **0.50 s 干净双足站稳且无回倒**，并保留步数下限与兜底步数。
3. **零外部状态库 6 桶成对镜像精确贴地复位（`reset.py` + `geometry.py`）**：
   站/坐（含对称深蹲）用 `lift_only=True`，全角俯卧（半数加密 `±45°–75°`）、程序化头壳+脚外沿深侧撑、宽仰卧（由 `±45°–90°` 单调收缩至 `±10°–90°`）与分层近中线仰卧（`±0.15°–12°` 含正俯仰与固定 `3–6` 子步延迟）统一用 `lift_only=False` 精确贴地。
4. **整机对称质量 DR + 全硬件保护 + 软硬解耦越尾（`rewards.py`）**：
   - 全机刚体统一对称密度缩放 `0.94–1.06`（覆盖 `875.843 g → 895 g` 实机质量差）；
   - 光滑门控双足清洁度（`clean_stance_non_sole_contact`, `clean_stance_dual_sole`）根除上脚板/机身蹭地；
   - 基于当前 `70.stp` 凸包拟合足底法向 `≤ 20°` 的分期自主起身里程碑 + 反回落停滞费用；
   - 宽背向双侧越尾软惩罚（`back_up >= 0.20` 或 `rear_n >= 0.5 N`）+ 只读 5 ms 子步严口径监控（无探索窒息早停、不额外调用 `sim.forward()`）；
   - 全角俯卧冲击（`-90°~+90°`）、站后摔倒护头、倒地期 100% 屏蔽外推与站稳后双频抗推扰。

## 校验与运行

```bash
# 纯 CPU 配置核验与回归测试
uv run --no-sync python -m mjlab_microduck.rdk_dino_stand_com.train --check
uv run --no-sync --with pytest pytest -q tests/test_rdk_dino_stand_com.py

# GPU 冒烟测试（64 环境 × 5 轮）
uv run --no-sync python -m mjlab_microduck.rdk_dino_stand_com.train \
  --env.scene.num-envs 64 --env.scene.terrain.num-envs 64 --agent.max-iterations 5

# 正式 30,000 轮从零训练
uv run --no-sync python -m mjlab_microduck.rdk_dino_stand_com.train \
  --env.scene.num-envs 4096 --env.scene.terrain.num-envs 4096 --agent.max-iterations 30000
```
