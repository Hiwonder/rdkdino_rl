"""RDK_Dino 综合从零起身配方的单一 7 阶段全耦合课程总线（纯数据定义）。

所有起姿分布、跌倒终止开关、推扰、域随机化（CoM / 头 CoM / IMU 安装误差 / 外壳摩擦）、
头/躯干指令范围以及全部后置惩罚与精修权重均由同一套 Stage 0..6 表原子驱动，彻底消除
模板固定步数课程与性能门控起姿课程之间的脱节冲突。
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from mjlab_microduck.tasks.microduck_standup_env_cfg import (
    BODY_CMD_ALIVE_ANGLE,
    BODY_CMD_ALIVE_XY,
    BODY_CMD_MAX_ANGLE,
    BODY_CMD_MAX_Z_DOWN,
    BODY_CMD_MAX_Z_UP,
)

STEPS_PER_ITER = 24
DEFAULT_MAX_ITERATIONS = 30000

# 6 类程序化起姿桶（顺序即指标与采样索引，勿随意更改）。
BUCKET_STANDING = 0
BUCKET_SITTING_CROUCH = 1
BUCKET_PRONE_FULL = 2
BUCKET_SIDE_SUPPORT = 3
BUCKET_SUPINE_WIDE = 4
BUCKET_SUPINE_NEAR = 5

BUCKET_NAMES: tuple[str, ...] = (
    "standing",
    "sitting_crouch",
    "prone_full",
    "side_support",
    "supine_wide",
    "supine_near",
)
NUM_BUCKETS = len(BUCKET_NAMES)

# 对齐当前 70.stp RDK_Dino 机械限位的 5 档四轴头部指令范围（rad，相对 HOME）。
HEAD_POSE_RANGE_TIERS: tuple[tuple[tuple[float, float], ...], ...] = (
    ((-0.05, 0.05), (-0.05, 0.05), (-0.07, 0.07), (-0.015, 0.015)),
    ((-0.17, 0.17), (-0.17, 0.17), (-0.21, 0.21), (-0.047, 0.047)),
    ((-0.39, 0.39), (-0.39, 0.39), (-0.49, 0.49), (-0.11, 0.11)),
    ((-0.72, 0.5488242374438812), (-0.72, 0.72), (-0.91, 0.91), (-0.20, 0.20)),
    (
        (-1.10, 0.5488242374438812),
        (-1.10, 1.0988756595172935),
        (-1.40, 1.40),
        (-0.29670597283903605, 0.29670597283903605),
    ),
)

_ALIVE_XY = (-BODY_CMD_ALIVE_XY, BODY_CMD_ALIVE_XY)
_ALIVE_ANG = (-BODY_CMD_ALIVE_ANGLE, BODY_CMD_ALIVE_ANGLE)

# 4 档躯干姿态指令范围 [x, y, z, roll, pitch, yaw]。
BODY_POSE_RANGE_TIERS: tuple[tuple[tuple[float, float], ...], ...] = (
    (_ALIVE_XY, _ALIVE_XY, (-0.005, 0.005), _ALIVE_ANG, _ALIVE_ANG, _ALIVE_ANG),
    (
        _ALIVE_XY,
        _ALIVE_XY,
        (-0.010, 0.005),
        (-math.radians(8.0), math.radians(8.0)),
        (-math.radians(8.0), math.radians(8.0)),
        _ALIVE_ANG,
    ),
    (
        _ALIVE_XY,
        _ALIVE_XY,
        (-0.018, 0.008),
        (-math.radians(12.0), math.radians(12.0)),
        (-math.radians(12.0), math.radians(12.0)),
        _ALIVE_ANG,
    ),
    (
        _ALIVE_XY,
        _ALIVE_XY,
        (-BODY_CMD_MAX_Z_DOWN, BODY_CMD_MAX_Z_UP),
        (-BODY_CMD_MAX_ANGLE, BODY_CMD_MAX_ANGLE),
        (-BODY_CMD_MAX_ANGLE, BODY_CMD_MAX_ANGLE),
        _ALIVE_ANG,
    ),
)


@dataclass(frozen=True)
class StageSpec:
    """单个技能阶段的全部训练参数（单一事实来源）。"""

    stage_id: int
    name: str
    min_iter: int
    waive_iter: int
    require: tuple[tuple[str, float], ...]
    max_soft_tail_rate: float | None
    fall_termination_enabled: bool
    bucket_probs: tuple[float, float, float, float, float, float]
    wide_supine_min_deg: float
    near_small_prob: float
    shell_friction_dr: bool
    periodic_push_max: float
    standard_push_range: tuple[float, float]
    com_range: float
    head_com_range: float
    imu_max_deg: float
    head_pose_tier: int
    body_pose_tier: int
    # 阶段联动奖励权重
    action_rate_weight: float
    dof_pos_limits_weight: float
    prone_impact_weight: float
    side_supine_impact_weight: float
    tail_penalty_weight: float
    anti_fallback_weight: float
    head_protection_weight: float
    body_tracking_weight: float
    height_sharp_weight: float
    upright_sharp_weight: float
    standing_composite_weight: float
    arrival_damping_weight: float
    head_pose_bias_weight: float
    torque_rate_weight: float
    # Stage 7–8 站稳抗推与降抖精修专项字段（Stage 0..6 保持默认，完全无侵入）
    push_interval_s: tuple[float, float] = (3.0, 6.0)
    periodic_push_ang_max: float = 0.0
    sustained_trunk_force_max: float = 0.0
    sustained_head_force_max: float = 0.0
    post_stance_topple_weight: float = 0.0
    idle_stillness_weight: float = 0.0
    standing_plant_weight: float = 0.0
    action_rate_fallen_scale: float = 1.0
    target_limit_margin_rad: float = 0.30
    gyro_noise_amp: float = 0.03
    grav_noise_amp: float = 0.01
    qpos_noise_amp: float = 0.01
    qvel_noise_amp: float = 0.25
    # Stage 10-11 低摩擦/高增益稳态静音锁定与推头防砸专项字段（前置阶段保持默认，完全无侵入）
    joint_friction_scale_range: tuple[float, float] = (0.85, 1.60)
    kp_scale_range: tuple[float, float] = (1.0, 1.0)
    sustained_cooldown_scale: float = 1.0
    idle_stillness_balance_gate: bool = True
    sustained_head_prob: float = 0.45
    standing_neck_guard_weight: float = 0.0

    @property
    def min_step(self) -> int:
        return self.min_iter * STEPS_PER_ITER

    @property
    def waive_step(self) -> int:
        return self.waive_iter * STEPS_PER_ITER

    @property
    def has_fallen_starts(self) -> bool:
        return sum(self.bucket_probs[BUCKET_PRONE_FULL:]) > 0.0

    @property
    def require_dict(self) -> dict[str, float]:
        return dict(self.require)


# Stage 0..6（v2）：先纯站冷启动（带跌倒提前终止），再关终止入全角俯卧，再从 ±45°–90° 易翻角引入仰卧，
# 逐步收缩侧仰卧并强化 45°–115° 深侧撑（占比 20%）与 0°–12° 近中线仰卧，全程配线性+二次超限约束与温和侧/仰卧冲击制动。
STAGES: tuple[StageSpec, ...] = (
    StageSpec(
        stage_id=0,
        name="stand_bootstrap",
        min_iter=0,
        waive_iter=0,
        require=(),
        max_soft_tail_rate=None,
        fall_termination_enabled=True,
        bucket_probs=(0.85, 0.15, 0.00, 0.00, 0.00, 0.00),
        wide_supine_min_deg=45.0,
        near_small_prob=0.50,
        shell_friction_dr=False,
        periodic_push_max=0.0,
        standard_push_range=(0.0, 0.0),
        com_range=0.003,
        head_com_range=0.003,
        imu_max_deg=2.0,
        head_pose_tier=0,
        body_pose_tier=0,
        action_rate_weight=-0.10,
        dof_pos_limits_weight=-1.0,
        prone_impact_weight=0.0,
        side_supine_impact_weight=0.0,
        tail_penalty_weight=0.0,
        anti_fallback_weight=0.0,
        head_protection_weight=0.0,
        body_tracking_weight=0.0,
        height_sharp_weight=1.0,
        upright_sharp_weight=1.5,
        standing_composite_weight=3.75,
        arrival_damping_weight=0.0,
        head_pose_bias_weight=0.0,
        torque_rate_weight=0.0,
    ),
    StageSpec(
        stage_id=1,
        name="sit_and_prone",
        min_iter=500,
        waive_iter=1500,
        require=(("standing", 0.85), ("sitting_crouch", 0.75)),
        max_soft_tail_rate=None,
        fall_termination_enabled=False,
        bucket_probs=(0.25, 0.25, 0.50, 0.00, 0.00, 0.00),
        wide_supine_min_deg=45.0,
        near_small_prob=0.50,
        shell_friction_dr=True,
        periodic_push_max=0.08,
        standard_push_range=(0.0, 0.0),
        com_range=0.005,
        head_com_range=0.005,
        imu_max_deg=2.0,
        head_pose_tier=1,
        body_pose_tier=0,
        action_rate_weight=-0.15,
        dof_pos_limits_weight=-1.0,
        prone_impact_weight=0.0,
        side_supine_impact_weight=0.0,
        tail_penalty_weight=0.0,
        anti_fallback_weight=0.0,
        head_protection_weight=0.0,
        body_tracking_weight=0.0,
        height_sharp_weight=1.0,
        upright_sharp_weight=1.5,
        standing_composite_weight=3.75,
        arrival_damping_weight=0.0,
        head_pose_bias_weight=0.0,
        torque_rate_weight=0.0,
    ),
    StageSpec(
        stage_id=2,
        name="wide_supine_intro",
        min_iter=1200,
        waive_iter=3500,
        require=(("standing", 0.88), ("sitting_crouch", 0.80), ("prone_full", 0.65)),
        max_soft_tail_rate=None,
        fall_termination_enabled=False,
        bucket_probs=(0.15, 0.15, 0.30, 0.00, 0.40, 0.00),
        wide_supine_min_deg=45.0,
        near_small_prob=0.50,
        shell_friction_dr=True,
        periodic_push_max=0.12,
        standard_push_range=(0.0, 0.0),
        com_range=0.008,
        head_com_range=0.008,
        imu_max_deg=4.0,
        head_pose_tier=2,
        body_pose_tier=0,
        action_rate_weight=-0.25,
        dof_pos_limits_weight=-1.5,
        prone_impact_weight=-2.0,
        side_supine_impact_weight=-1.0,
        tail_penalty_weight=-0.5,
        anti_fallback_weight=0.0,
        head_protection_weight=0.0,
        body_tracking_weight=0.0,
        height_sharp_weight=1.0,
        upright_sharp_weight=1.5,
        standing_composite_weight=3.75,
        arrival_damping_weight=0.0,
        head_pose_bias_weight=0.0,
        torque_rate_weight=0.0,
    ),
    StageSpec(
        stage_id=3,
        name="side_support_and_near_intro",
        min_iter=3000,
        waive_iter=7000,
        require=(("prone_full", 0.75), ("supine_wide", 0.70)),
        max_soft_tail_rate=None,
        fall_termination_enabled=False,
        bucket_probs=(0.10, 0.10, 0.22, 0.20, 0.26, 0.12),
        wide_supine_min_deg=12.0,
        near_small_prob=0.55,
        shell_friction_dr=True,
        periodic_push_max=0.18,
        standard_push_range=(0.05, 0.10),
        com_range=0.012,
        head_com_range=0.010,
        imu_max_deg=4.0,
        head_pose_tier=3,
        body_pose_tier=0,
        action_rate_weight=-0.40,
        dof_pos_limits_weight=-2.0,
        prone_impact_weight=-5.0,
        side_supine_impact_weight=-2.0,
        tail_penalty_weight=-1.5,
        anti_fallback_weight=-0.5,
        head_protection_weight=-0.3,
        body_tracking_weight=0.0,
        height_sharp_weight=1.0,
        upright_sharp_weight=1.5,
        standing_composite_weight=3.75,
        arrival_damping_weight=0.0,
        head_pose_bias_weight=0.0,
        torque_rate_weight=0.0,
    ),
    StageSpec(
        stage_id=4,
        name="near_midline_focus",
        min_iter=5500,
        waive_iter=10500,
        require=(
            ("prone_full", 0.82),
            ("side_support", 0.72),
            ("supine_wide", 0.82),
            ("supine_near", 0.55),
        ),
        max_soft_tail_rate=None,
        fall_termination_enabled=False,
        bucket_probs=(0.08, 0.10, 0.20, 0.20, 0.17, 0.25),
        wide_supine_min_deg=10.0,
        near_small_prob=0.60,
        shell_friction_dr=True,
        periodic_push_max=0.25,
        standard_push_range=(0.075, 0.15),
        com_range=0.015,
        head_com_range=0.010,
        imu_max_deg=6.0,
        head_pose_tier=4,
        body_pose_tier=1,
        action_rate_weight=-0.60,
        dof_pos_limits_weight=-2.5,
        prone_impact_weight=-10.0,
        side_supine_impact_weight=-2.5,
        tail_penalty_weight=-2.0,
        anti_fallback_weight=-1.0,
        head_protection_weight=-1.0,
        body_tracking_weight=1.5,
        height_sharp_weight=0.8,
        upright_sharp_weight=1.25,
        standing_composite_weight=3.0,
        arrival_damping_weight=0.0,
        head_pose_bias_weight=0.0,
        torque_rate_weight=0.0,
    ),
    StageSpec(
        stage_id=5,
        name="body_control_and_damping",
        min_iter=8500,
        waive_iter=14500,
        require=(
            ("prone_full", 0.88),
            ("side_support", 0.82),
            ("supine_wide", 0.88),
            ("supine_near", 0.72),
        ),
        max_soft_tail_rate=0.05,
        fall_termination_enabled=False,
        bucket_probs=(0.08, 0.10, 0.19, 0.20, 0.17, 0.26),
        wide_supine_min_deg=10.0,
        near_small_prob=0.60,
        shell_friction_dr=True,
        periodic_push_max=0.28,
        standard_push_range=(0.075, 0.15),
        com_range=0.015,
        head_com_range=0.010,
        imu_max_deg=6.0,
        head_pose_tier=4,
        body_pose_tier=2,
        action_rate_weight=-0.75,
        dof_pos_limits_weight=-3.0,
        prone_impact_weight=-10.0,
        side_supine_impact_weight=-3.0,
        tail_penalty_weight=-2.5,
        anti_fallback_weight=-1.0,
        head_protection_weight=-2.0,
        body_tracking_weight=3.0,
        height_sharp_weight=0.5,
        upright_sharp_weight=1.0,
        standing_composite_weight=2.5,
        arrival_damping_weight=-0.025,
        head_pose_bias_weight=0.5,
        torque_rate_weight=0.0,
    ),
    StageSpec(
        stage_id=6,
        name="final_hardening",
        min_iter=12000,
        waive_iter=16500,
        require=(
            ("standing", 0.92),
            ("sitting_crouch", 0.90),
            ("prone_full", 0.90),
            ("side_support", 0.88),
            ("supine_wide", 0.92),
            ("supine_near", 0.82),
        ),
        max_soft_tail_rate=0.03,
        fall_termination_enabled=False,
        bucket_probs=(0.08, 0.10, 0.19, 0.20, 0.17, 0.26),
        wide_supine_min_deg=10.0,
        near_small_prob=0.60,
        shell_friction_dr=True,
        periodic_push_max=0.30,
        standard_push_range=(0.075, 0.15),
        com_range=0.015,
        head_com_range=0.010,
        imu_max_deg=6.0,
        head_pose_tier=4,
        body_pose_tier=3,
        action_rate_weight=-0.90,
        dof_pos_limits_weight=-3.0,
        prone_impact_weight=-10.0,
        side_supine_impact_weight=-3.0,
        tail_penalty_weight=-3.0,
        anti_fallback_weight=-1.0,
        head_protection_weight=-3.0,
        body_tracking_weight=4.0,
        height_sharp_weight=0.2,
        upright_sharp_weight=0.5,
        standing_composite_weight=1.5,
        arrival_damping_weight=-0.05,
        head_pose_bias_weight=1.5,
        torque_rate_weight=-1.0e-3,
    ),
    StageSpec(
        stage_id=7,
        name="push_intro",
        min_iter=18000,
        waive_iter=18000,
        require=(
            ("standing", 0.92),
            ("sitting_crouch", 0.90),
            ("prone_full", 0.92),
            ("side_support", 0.90),
            ("supine_wide", 0.92),
            ("supine_near", 0.88),
        ),
        max_soft_tail_rate=0.03,
        fall_termination_enabled=False,
        # 阶段 7：对齐 model_18000 当前抗推前沿（躯干 3.2 N / 头部 1.7 N），互斥非叠加引入推扰，
        # 保持 ~60-70% 初始存活率，先稳健建立迈步/反推反射且防止起身退化。
        bucket_probs=(0.32, 0.08, 0.14, 0.14, 0.13, 0.19),
        wide_supine_min_deg=10.0,
        near_small_prob=0.60,
        shell_friction_dr=True,
        periodic_push_max=0.35,
        standard_push_range=(0.08, 0.15),
        com_range=0.015,
        head_com_range=0.010,
        imu_max_deg=6.0,
        head_pose_tier=4,
        body_pose_tier=3,
        action_rate_weight=-0.75,
        dof_pos_limits_weight=-3.0,
        prone_impact_weight=-10.0,
        side_supine_impact_weight=-3.0,
        tail_penalty_weight=-3.0,
        anti_fallback_weight=-1.0,
        head_protection_weight=-3.0,
        body_tracking_weight=4.0,
        height_sharp_weight=0.35,
        upright_sharp_weight=0.80,
        standing_composite_weight=2.20,
        arrival_damping_weight=-0.04,
        head_pose_bias_weight=1.5,
        torque_rate_weight=-1.0e-3,
        push_interval_s=(2.2, 4.0),
        periodic_push_ang_max=0.8,
        sustained_trunk_force_max=3.2,
        sustained_head_force_max=1.7,
        post_stance_topple_weight=-0.6,
    ),
    StageSpec(
        stage_id=8,
        name="push_anti_jitter_polish",
        min_iter=19500,
        waive_iter=19500,
        require=(
            ("standing", 0.70),
            ("prone_full", 0.85),
            ("side_support", 0.82),
            ("supine_wide", 0.85),
            ("supine_near", 0.82),
        ),
        max_soft_tail_rate=0.03,
        fall_termination_enabled=False,
        # 阶段 8（实机限位裁剪 + 倒地免税降抖精修）：
        # - 环境启用与实机上位机一致的 FilteredJointPositionAction(alpha=1.0, clamp0 + 12-bit HX 量化)，
        #   从根源杜绝策略通过把目标角顶出机械限位来榨取仿真虚拟力矩、导致上机后完不成重心转移；
        # - 倒地重心转移期（tilt > 35°）将 action_rate_l2 按 0.625× 回落至与 model_19500 完全一致的 -0.75，
        #   并保持全局 torque_rate = -1e-3，确保侧卧/仰卧发力果断不受阻尼；
        # - 仅在直立稳态且无推扰时施加满额 action_rate=-1.20 + IdleLegStillness=-1.50 并配合真实传感器噪声压低高频微抖。
        bucket_probs=(0.32, 0.08, 0.14, 0.14, 0.13, 0.19),
        wide_supine_min_deg=10.0,
        near_small_prob=0.60,
        shell_friction_dr=True,
        periodic_push_max=0.35,
        standard_push_range=(0.08, 0.14),
        com_range=0.015,
        head_com_range=0.010,
        imu_max_deg=6.0,
        head_pose_tier=4,
        body_pose_tier=3,
        action_rate_weight=-1.20,
        dof_pos_limits_weight=-4.0,
        prone_impact_weight=-10.0,
        side_supine_impact_weight=-3.0,
        tail_penalty_weight=-3.0,
        anti_fallback_weight=-1.0,
        head_protection_weight=-3.0,
        body_tracking_weight=4.0,
        height_sharp_weight=0.35,
        upright_sharp_weight=0.80,
        standing_composite_weight=2.20,
        arrival_damping_weight=-0.04,
        head_pose_bias_weight=1.5,
        torque_rate_weight=-1.0e-3,
        push_interval_s=(2.0, 3.8),
        periodic_push_ang_max=0.8,
        sustained_trunk_force_max=3.2,
        sustained_head_force_max=1.7,
        post_stance_topple_weight=-0.6,
        idle_stillness_weight=-1.50,
        action_rate_fallen_scale=0.625,
        target_limit_margin_rad=0.15,
        gyro_noise_amp=0.10,
        grav_noise_amp=0.03,
        qpos_noise_amp=0.015,
        qvel_noise_amp=0.45,
    ),
    StageSpec(
        stage_id=9,
        name="standing_plant_polish",
        min_iter=20750,
        waive_iter=20750,
        require=(
            ("standing", 0.70),
            ("prone_full", 0.85),
            ("side_support", 0.82),
            ("supine_wide", 0.85),
            ("supine_near", 0.82),
        ),
        max_soft_tail_rate=0.03,
        fall_termination_enabled=False,
        # 阶段 9（站立双脚扎根 + 停步止转 + 保留 clamp0 倒地利落起身）：
        # - 保留 Stage 8 的实机 clamp0+HX 动作边界与倒地免税（fallen_scale=0.789 → 倒地等效 -0.75，torque_rate=-1e-3），
        #   100% 锁住 model_20750 优秀的倒地重心转移；
        # - 新增无 balance_gate 漏洞的 StandingPlantPenalty=-2.50，推后恢复窗结束即强制双脚平踏、禁碎步/禁偏航自转、
        #   站距 >= 95 mm 防窄腿并脚、直立态禁内八；
        # - 回正 action_rate=-0.95 与真实传感器噪声（gyro=0.07, qvel=0.25），恢复稳态踝/髋阻尼而不致盲，
        #   同时拉宽推扰间隔 (2.8–4.8 s) 给足推后 2 s 静止站稳验收窗口。
        bucket_probs=(0.36, 0.06, 0.13, 0.13, 0.13, 0.19),
        wide_supine_min_deg=10.0,
        near_small_prob=0.60,
        shell_friction_dr=True,
        periodic_push_max=0.35,
        standard_push_range=(0.05, 0.12),
        com_range=0.015,
        head_com_range=0.010,
        imu_max_deg=6.0,
        head_pose_tier=4,
        body_pose_tier=3,
        action_rate_weight=-0.95,
        dof_pos_limits_weight=-4.0,
        prone_impact_weight=-10.0,
        side_supine_impact_weight=-3.0,
        tail_penalty_weight=-3.0,
        anti_fallback_weight=-1.0,
        head_protection_weight=-3.0,
        body_tracking_weight=4.0,
        height_sharp_weight=0.35,
        upright_sharp_weight=0.80,
        standing_composite_weight=2.20,
        arrival_damping_weight=-0.04,
        head_pose_bias_weight=1.5,
        torque_rate_weight=-1.0e-3,
        push_interval_s=(2.8, 4.8),
        periodic_push_ang_max=0.8,
        sustained_trunk_force_max=3.2,
        sustained_head_force_max=1.7,
        post_stance_topple_weight=-0.6,
        idle_stillness_weight=-1.20,
        standing_plant_weight=-0.60,
        action_rate_fallen_scale=0.789,
        target_limit_margin_rad=0.15,
        gyro_noise_amp=0.07,
        grav_noise_amp=0.025,
        qpos_noise_amp=0.012,
        qvel_noise_amp=0.25,
    ),
    StageSpec(
        stage_id=10,
        name="standing_calm_lock",
        min_iter=21750,
        waive_iter=21750,
        require=(
            ("standing", 0.75),
            ("prone_full", 0.85),
            ("side_support", 0.82),
            ("supine_wide", 0.85),
            ("supine_near", 0.82),
        ),
        max_soft_tail_rate=0.03,
        fall_termination_enabled=False,
        # 阶段 10（根治实机站立连续碎步/自激踏步，同时 100% 锁住 21750 的 clamp0 倒地起身）：
        # - 训练期直接暴露实机磨合低摩擦 (0.45–1.50) 与高环路增益 (kp_scale 0.90–1.20)，
        #   在保持官方 3–6 子步延迟与 14 自由度拓扑不变的前提下，让高角速度增益/低刚度自激在 GPU 训练期当场现形并被惩罚压死；
        # - 关闭每 0.5–1.0 s 持续微推（standard_push=(0,0)），将角速度推扰降回 0.20 rad/s、持续外力降回 1.8N/0.9N 并拉长冷却 2.5×，
        #   给足每回合 3.5–6.0 s 纯静止站稳窗口，彻底消除“常驻迈步反射”；
        # - 关闭 IdleLegStillness 的 balance_gate 漏洞（倒地与推后恢复窗仍 100% 免罚），
        #   StandingPlantPenalty 脚距下限对齐 HOME（83 mm vs HOME 85.1 mm）消除与 pose_stand_legs 的拉扯，
        #   回正 standing_composite/sharp 权重与观测噪声，恢复强 HOME 位置刚度与低角速度微分增益。
        bucket_probs=(0.38, 0.06, 0.13, 0.13, 0.12, 0.18),
        wide_supine_min_deg=10.0,
        near_small_prob=0.60,
        shell_friction_dr=True,
        periodic_push_max=0.30,
        standard_push_range=(0.0, 0.0),
        com_range=0.015,
        head_com_range=0.010,
        imu_max_deg=6.0,
        head_pose_tier=4,
        body_pose_tier=3,
        action_rate_weight=-1.00,
        dof_pos_limits_weight=-4.0,
        prone_impact_weight=-10.0,
        side_supine_impact_weight=-3.0,
        tail_penalty_weight=-3.0,
        anti_fallback_weight=-1.0,
        head_protection_weight=-3.0,
        body_tracking_weight=4.0,
        height_sharp_weight=0.25,
        upright_sharp_weight=0.60,
        standing_composite_weight=1.80,
        arrival_damping_weight=-0.08,
        head_pose_bias_weight=1.5,
        torque_rate_weight=-1.5e-3,
        push_interval_s=(3.5, 6.0),
        periodic_push_ang_max=0.20,
        sustained_trunk_force_max=1.8,
        sustained_head_force_max=0.9,
        post_stance_topple_weight=-0.4,
        idle_stillness_weight=-1.20,
        standing_plant_weight=-0.80,
        action_rate_fallen_scale=0.75,
        target_limit_margin_rad=0.15,
        gyro_noise_amp=0.05,
        grav_noise_amp=0.020,
        qpos_noise_amp=0.012,
        qvel_noise_amp=0.25,
        joint_friction_scale_range=(0.45, 1.50),
        kp_scale_range=(0.90, 1.20),
        sustained_cooldown_scale=2.5,
        idle_stillness_balance_gate=False,
    ),
    StageSpec(
        stage_id=11,
        name="head_push_calm_guard",
        min_iter=22500,
        waive_iter=22500,
        require=(
            ("standing", 0.75),
            ("prone_full", 0.85),
            ("side_support", 0.82),
            ("supine_wide", 0.85),
            ("supine_near", 0.82),
        ),
        max_soft_tail_rate=0.03,
        fall_termination_enabled=False,
        # 阶段 11（以 model_22500 为起点专项强化抗推头 + 防主动低头砸地，同时 100% 锁住 Stage 10 静音站立与 108/108 起身）：
        # - 完整保留 Stage 10 的低摩擦 (0.45-1.50) + 高增益 (kp_scale 0.90-1.20) + 关微推 + 无 balance_gate 静音惩罚，
        #   确保 5 组站立自激工况保持 0 步 / 0.0% 腾空；
        # - 将持续推头强度提升至 2.6 N（65% 聚焦头部、60% 前后矢状面），持续推躯干 2.4 N，冷却维持 2.0x 给足静止窗；
        # - 堵死 StandingHeadProtection 站立 <35° 触头盲区并加权至 -5.0，叠加 StandingNeckGuard=-1.50 彻底禁止
        #   直立被推头时把 neck_pitch 主动甩至 -130°..-167° 猛砸地面，迫使策略用迈步 + 抬头挺胸稳健化解推头。
        bucket_probs=(0.40, 0.06, 0.12, 0.12, 0.12, 0.18),
        wide_supine_min_deg=10.0,
        near_small_prob=0.60,
        shell_friction_dr=True,
        periodic_push_max=0.30,
        standard_push_range=(0.0, 0.0),
        com_range=0.015,
        head_com_range=0.010,
        imu_max_deg=6.0,
        head_pose_tier=4,
        body_pose_tier=3,
        action_rate_weight=-1.00,
        dof_pos_limits_weight=-4.0,
        prone_impact_weight=-10.0,
        side_supine_impact_weight=-3.0,
        tail_penalty_weight=-3.0,
        anti_fallback_weight=-1.0,
        head_protection_weight=-5.0,
        body_tracking_weight=4.0,
        height_sharp_weight=0.25,
        upright_sharp_weight=0.60,
        standing_composite_weight=1.80,
        arrival_damping_weight=-0.08,
        head_pose_bias_weight=1.5,
        torque_rate_weight=-1.5e-3,
        push_interval_s=(3.5, 6.0),
        periodic_push_ang_max=0.20,
        sustained_trunk_force_max=2.4,
        sustained_head_force_max=2.6,
        post_stance_topple_weight=-0.6,
        idle_stillness_weight=-1.20,
        standing_plant_weight=-0.80,
        action_rate_fallen_scale=0.75,
        target_limit_margin_rad=0.15,
        gyro_noise_amp=0.05,
        grav_noise_amp=0.020,
        qpos_noise_amp=0.012,
        qvel_noise_amp=0.25,
        joint_friction_scale_range=(0.45, 1.50),
        kp_scale_range=(0.90, 1.20),
        sustained_cooldown_scale=2.0,
        idle_stillness_balance_gate=False,
        sustained_head_prob=0.65,
        standing_neck_guard_weight=-0.80,
    ),
)

# 回放平衡分布，便于一次直观观察全部 6 类起姿与满额扰动下的闭环表现。
PLAY_BUCKET_PROBS: tuple[float, float, float, float, float, float] = (
    0.10, 0.10, 0.20, 0.20, 0.20, 0.20
)


def validate_stages(stages: tuple[StageSpec, ...], max_iterations: int) -> None:
    """在构建环境前锁定阶段表的单调性、起姿归一化、终止安全与奖励符号。"""
    if not stages:
        raise ValueError("阶段表不能为空")
    prev_min = -1
    prev_waive = -1
    prev_wide_min = 90.0
    for idx, stage in enumerate(stages):
        if stage.stage_id != idx:
            raise ValueError(f"阶段编号不连续: expected {idx}, got {stage.stage_id}")
        if stage.min_iter <= prev_min or stage.waive_iter < stage.min_iter:
            raise ValueError(f"阶段 {idx} 迭代边界无效: min={stage.min_iter}, waive={stage.waive_iter}")
        if idx > 0 and stage.waive_iter <= prev_waive:
            raise ValueError(f"阶段 {idx} 兜底步数必须严格递增")
        prev_min = stage.min_iter
        prev_waive = stage.waive_iter

        if len(stage.bucket_probs) != NUM_BUCKETS:
            raise ValueError(f"阶段 {idx} 起姿桶数量应为 {NUM_BUCKETS}")
        if any(p < 0.0 for p in stage.bucket_probs) or abs(sum(stage.bucket_probs) - 1.0) > 1e-6:
            raise ValueError(f"阶段 {idx} 起姿概率未归一: {stage.bucket_probs}")

        # 核心防线：一旦出现倒地起姿，跌倒提前终止必须关闭。
        if stage.has_fallen_starts and stage.fall_termination_enabled:
            raise ValueError(f"阶段 {idx} 存在倒地起姿时不得开启跌倒提前终止")

        # 仰卧侧滚必须从大倾角向中线单调收缩，禁止反置。
        if stage.bucket_probs[BUCKET_SUPINE_WIDE] > 0.0:
            if stage.wide_supine_min_deg > prev_wide_min + 1e-6:
                raise ValueError(
                    f"阶段 {idx} 宽仰卧最小侧倾不可扩大: {stage.wide_supine_min_deg} > {prev_wide_min}"
                )
            prev_wide_min = stage.wide_supine_min_deg

        for name, thresh in stage.require:
            if name not in BUCKET_NAMES or not 0.0 < thresh <= 1.0:
                raise ValueError(f"阶段 {idx} 门控门槛无效: {name}={thresh}")

        # 锁定奖励符号，杜绝双重取负。
        for field_name in (
            "action_rate_weight",
            "dof_pos_limits_weight",
            "prone_impact_weight",
            "side_supine_impact_weight",
            "tail_penalty_weight",
            "anti_fallback_weight",
            "head_protection_weight",
            "arrival_damping_weight",
            "torque_rate_weight",
            "post_stance_topple_weight",
            "idle_stillness_weight",
            "standing_plant_weight",
            "standing_neck_guard_weight",
        ):
            if getattr(stage, field_name) > 0.0:
                raise ValueError(f"阶段 {idx} 惩罚权重 {field_name} 必须 <= 0")
        for noise_field in (
            "gyro_noise_amp",
            "grav_noise_amp",
            "qpos_noise_amp",
            "qvel_noise_amp",
        ):
            if getattr(stage, noise_field) < 0.0:
                raise ValueError(f"阶段 {idx} 观测噪声幅度 {noise_field} 必须 >= 0")
        if not (0.0 < stage.action_rate_fallen_scale <= 1.0):
            raise ValueError(f"阶段 {idx} action_rate_fallen_scale 必须在 (0, 1] 内")
        if stage.target_limit_margin_rad < 0.0:
            raise ValueError(f"阶段 {idx} target_limit_margin_rad 必须 >= 0")
        f_lo, f_hi = stage.joint_friction_scale_range
        if f_lo <= 0.0 or f_hi < f_lo:
            raise ValueError(f"阶段 {idx} joint_friction_scale_range 无效: {stage.joint_friction_scale_range}")
        kp_lo, kp_hi = stage.kp_scale_range
        if kp_lo <= 0.0 or kp_hi < kp_lo:
            raise ValueError(f"阶段 {idx} kp_scale_range 无效: {stage.kp_scale_range}")
        if stage.sustained_cooldown_scale <= 0.0:
            raise ValueError(f"阶段 {idx} sustained_cooldown_scale 必须 > 0")
        if not (0.0 <= stage.sustained_head_prob <= 1.0):
            raise ValueError(f"阶段 {idx} sustained_head_prob 必须在 [0, 1] 内")
        for field_name in (
            "body_tracking_weight",
            "height_sharp_weight",
            "upright_sharp_weight",
            "standing_composite_weight",
            "head_pose_bias_weight",
        ):
            if getattr(stage, field_name) < 0.0:
                raise ValueError(f"阶段 {idx} 权重 {field_name} 必须 >= 0")

        if not (0 <= stage.head_pose_tier < len(HEAD_POSE_RANGE_TIERS)):
            raise ValueError(f"阶段 {idx} 头部指令档位越界")
        if not (0 <= stage.body_pose_tier < len(BODY_POSE_RANGE_TIERS)):
            raise ValueError(f"阶段 {idx} 躯干指令档位越界")

    if stages[-1].waive_iter >= max_iterations:
        raise ValueError(
            f"最终阶段兜底轮数 {stages[-1].waive_iter} 必须小于总轮数 {max_iterations}"
        )
