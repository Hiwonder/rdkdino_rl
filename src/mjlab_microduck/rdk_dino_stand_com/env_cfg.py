"""RDK_Dino 综合从零起身站立配方（rdk_dino_stand_com）的环境与 PPO 总装。

完全独立隔离（清除 DINO_STAND_* / DINO_PRONE_* 环境变量），严格锁定部署契约：
- 61 维 actor 观测 → 14 路舵机动作（HOME 基准、013/004 BAM 标定、6.4–8.4 V、3–6 子步延迟）；
- 架构级严格左右等变网络（EquivariantStandActor + 对称归一化）；
- 单一 7 阶段性能门控课程总线驱动全部起姿、推扰、DR、命令与惩罚权重；
- 整机 ±6% 对称质量惯量缩放（覆盖 875.843 g → 895 g 实机差）+ 6 外壳摩擦 DR + 真生效 IMU 课程；
- 全程宽背向软越尾 + 只读 5 ms 严口径监控，不启用窒息探索的硬终止净负清算。
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
import os

from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    MetricsTermCfg,
    RecorderTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from mjlab.sensor import ContactMatch, ContactSensorCfg

from mjlab_microduck.rdk_dino.actuator.fitted_bam import configure_calibration
from mjlab_microduck.rdk_dino.position_target_filter import configure_position_target_filter
from mjlab_microduck.rdk_dino.robot.rdk_dino_constants import (
    RDK_DINO_HOME_BASE_HEIGHT,
    make_rdk_dino_contact_robot_cfg,
)
from mjlab_microduck.rdk_dino.robot.resources import require_current_calibration
from mjlab_microduck.rdk_dino.runner import RdkDinoOnPolicyRunner
from mjlab_microduck.tasks.microduck_standup_env_cfg import (
    MicroduckStandUpRlCfg,
    make_microduck_standup_env_cfg,
)

from .progress import (
    MIN_SAMPLES,
    PROGRESS_FIELDS,
    WINDOW,
    StandComProgress,
    StandComStageCurriculum,
    progress_metric,
)
from .reset import (
    REAR_SUPPORT_GEOMS,
    StandComGroundReset,
    StandComMotorBoundary,
    bucket_share_metric,
    randomize_bam_kp_scale,
    randomize_whole_body_mass_inertia,
)
from .rewards import (
    ALL_FLOOR_GEOMS,
    BODY_CONTACT_SENSOR,
    FLOOR_LOAD_SENSOR,
    HEAD_CONTACT_SENSOR,
    HEAD_CONTACT_SLOTS,
    HEAD_GEOMS,
    REAR_SUBSTEP_SENSOR,
    BilateralTailPenalty,
    FullProneTrunkImpact,
    IdleLegStillness,
    PostStanceSustainedPush,
    PostStanceTopplePenalty,
    SideSupineTrunkImpact,
    StandComRecoveryTracker,
    StandingHeadProtection,
    StandingNeckGuard,
    StandingPlantPenalty,
    StrictTailSubstepMonitor,
    clamped_action_rate_l2,
    clean_stance_dual_sole,
    clean_stance_non_sole_contact,
    complete_body_goal,
    complete_standing_goal,
    diagnostic_metric,
    finite_state_blowup,
    full_prone_impact_rate,
    head_protection_body_geoms,
    head_protection_cost_rate,
    position_and_target_limits,
    post_stance_periodic_push,
    post_stance_standard_push,
    recovery_anti_fallback_rate,
    recovery_stance_complete_rate,
    side_supine_impact_rate,
    stage0_bootstrap_fall,
    upright_leg_home,
)
from .stages import (
    BODY_POSE_RANGE_TIERS,
    BUCKET_NAMES,
    DEFAULT_MAX_ITERATIONS,
    HEAD_POSE_RANGE_TIERS,
    STAGES,
    StageSpec,
    validate_stages,
)

TASK_ID = "Mjlab-StandUp-Com-V2-Flat-RDK_Dino"
EXPERIMENT_NAME = "rdk_dino_stand_com_v2"
ACTOR_CLASS = "mjlab_microduck.rdk_dino_stand_com.actor:BilateralCommitStandActor"
HEAD_BODIES: tuple[str, ...] = (
    "head_pitch",
    "neck_pitch",
    "head_yaw",
    "head_roll",
    "mouth",
)
_ISOLATED_ENV_PREFIXES = ("DINO_STAND_", "DINO_PRONE_")

# 模板中会被单一 7 阶段课程总线完整接管的旧按步数课程名。
_REPLACED_TEMPLATE_CURRICULA: tuple[str, ...] = (
    "ground_state_mix",
    "head_pose_range",
    "com_range",
    "head_com_range",
    "push_magnitude",
    "action_rate_weight",
    "arrival_damping_weight",
    "head_pose_bias_weight",
    "torque_rate_weight",
    "body_pose_tracking_weight",
    "body_pose_range",
    "height_stand_sharp_weight",
    "upright_sharp_weight",
    "standing_composite_weight",
)


@dataclass(frozen=True)
class StandComHyperParams:
    """集中声明综合从零起身配方的核心超参。"""

    num_envs: int = 4096
    max_iterations: int = DEFAULT_MAX_ITERATIONS
    save_interval: int = 250
    seed: int = 42
    learning_rate: float = 1.0e-3
    mass_scale_range: tuple[float, float] = (0.94, 1.06)
    foot_friction_range: tuple[float, float] = (0.4, 1.5)
    joint_friction_scale_range: tuple[float, float] = (0.85, 1.60)
    vin_drop_gain_range: tuple[float, float] = (0.0, 0.30)
    encoder_bias_range: tuple[float, float] = (-0.025, 0.025)
    min_gate_samples: int = MIN_SAMPLES
    progress_window: int = WINDOW
    stages: tuple[StageSpec, ...] = STAGES


DEFAULT_HYPERPARAMS = StandComHyperParams()


@contextmanager
def _isolated_env_flags():
    """屏蔽旧 A/B 与续训环境变量，退出时原样恢复。"""
    saved = {
        key: os.environ.pop(key)
        for key in list(os.environ)
        if key.startswith(_ISOLATED_ENV_PREFIXES)
    }
    try:
        yield
    finally:
        os.environ.update(saved)


def make_stand_com_config(
    *,
    play: bool = False,
    hparams: StandComHyperParams = DEFAULT_HYPERPARAMS,
):
    """构建综合从零起身任务的 (env_cfg, rl_cfg)。"""
    validate_stages(hparams.stages, hparams.max_iterations)

    with _isolated_env_flags():
        env = make_microduck_standup_env_cfg(play=play, rough=False)
        agent = deepcopy(MicroduckStandUpRlCfg)

    # 1. 绑定当前公版 70.stp RDK_Dino 接触模型与经过 SHA256 校验的 013/004 M6 BAM 标定，
    #    显式对齐实测供电包络 (6.4–8.4 V) 与 StandUp 官方 3–6 子步控制延迟。
    calibration_path = require_current_calibration()
    robot = make_rdk_dino_contact_robot_cfg(delay_min_lag=3, delay_max_lag=6)
    dino_actuator, = robot.articulation.actuators
    dino_actuator = replace(
        dino_actuator,
        motor_name=None,
        model=None,
        json_path=str(calibration_path),
        vin=7.7,
        vin_range=(6.4, 8.4),
        vin_drop_gain_range=hparams.vin_drop_gain_range,
    )
    robot.articulation = replace(robot.articulation, actuators=(dino_actuator,))
    env.scene.entities = {"robot": robot}
    configure_calibration(env, calibration_path, "official")
    # 细分碰撞体（手/指/背角/分段头壳/护罩/脚趾）在侧卧翻身时接触点密集，扩容 nconmax 防接触槽溢出。
    env.sim.nconmax = max(256, env.sim.nconmax or 0)

    # 1.5 对齐实机 rdk-dino 上位机动作边界：直通零低通 (alpha=1.0) + 机械限位安全裁剪 (clamp0) + 12-bit HX 量化。
    configure_position_target_filter(env)
    env.actions["joint_pos"].output_lowpass_alpha = 1.0

    # 2. 对齐并加宽 RDK_Dino 硬件域随机化：整机 ±6% 对称质量惯量缩放、足底宽摩擦、
    #    BAM 舵机摩擦缩放 (0.85–1.60)、电池负载压降 (0.0–0.30) 与编码器零偏 ±0.025 rad。
    env.events["randomize_head_com"].params["asset_cfg"].body_names = HEAD_BODIES
    env.observations["actor"].terms["joint_pos"].noise = replace(
        env.observations["actor"].terms["joint_pos"].noise, n_min=-0.01, n_max=0.01
    )
    env.events["foot_friction"].params["ranges"] = hparams.foot_friction_range
    env.events["randomize_joint_friction"].params["scale_range"] = hparams.joint_friction_scale_range
    env.events["encoder_bias"].params["bias_range"] = hparams.encoder_bias_range
    env.events["randomize_mass_inertia"] = EventTermCfg(
        func=randomize_whole_body_mass_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "scale_range": hparams.mass_scale_range,
        },
    )

    # 3. 挂载本配方隔离命名的四组接触传感器（不改变 61D 部署观测）。
    env.scene.sensors += (
        ContactSensorCfg(
            name=FLOOR_LOAD_SENSOR,
            primary=ContactMatch(mode="geom", pattern=ALL_FLOOR_GEOMS, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("force",),
            reduce="netforce",
            history_length=env.decimation,
        ),
        ContactSensorCfg(
            name=REAR_SUBSTEP_SENSOR,
            primary=ContactMatch(mode="geom", pattern=REAR_SUPPORT_GEOMS, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("force",),
            reduce="netforce",
        ),
        ContactSensorCfg(
            name=HEAD_CONTACT_SENSOR,
            primary=ContactMatch(mode="geom", pattern=HEAD_GEOMS, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force", "normal"),
            reduce="maxforce",
            num_slots=HEAD_CONTACT_SLOTS,
        ),
        ContactSensorCfg(
            name=BODY_CONTACT_SENSOR,
            primary=ContactMatch(
                mode="geom", pattern=head_protection_body_geoms(), entity="robot"
            ),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found",),
            num_slots=1,
        ),
    )

    # 4. 统一全部站立高度目标至当前 70.stp 标称 HOME 高度（115.154 mm）。
    for name, field in (
        ("height_stand", "target_height"),
        ("height_stand_sharp", "target_height"),
        ("height_stand_l1", "target_height"),
        ("standing_composite", "target_height"),
        ("body_pose_tracking", "nominal_height"),
        ("upright_sharp", "height_high"),
        ("com_upward_velocity", "max_height"),
    ):
        env.rewards[name].params[field] = RDK_DINO_HOME_BASE_HEIGHT + (
            0.01 if name == "com_upward_velocity" else 0.0
        )

    # 5. 站立基础奖励外层包装：倒地松绑腿 HOME、目标角超限惩罚、完整头/躯干联合得分。
    for name in ("pose_stand_legs", "pose_stand_l1"):
        term = env.rewards[name]
        term.params = {"pose_func": term.func, "pose_params": deepcopy(term.params)}
        term.func = upright_leg_home

    # 6. 选择初始阶段（训练用 Stage 0，回放直接用最终阶段）。
    init_stage = hparams.stages[-1] if play else hparams.stages[0]
    env.events["randomize_joint_friction"].params["scale_range"] = tuple(
        init_stage.joint_friction_scale_range
    )
    env.events["randomize_bam_kp_scale"] = EventTermCfg(
        func=randomize_bam_kp_scale,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "scale_range": tuple(init_stage.kp_scale_range),
        },
    )

    limit_term = env.rewards["dof_pos_limits"]
    limit_term.params = {
        "position_func": limit_term.func,
        "position_params": deepcopy(limit_term.params),
        "margin_rad": float(init_stage.target_limit_margin_rad),
    }
    limit_term.func = position_and_target_limits

    rate_term = env.rewards["action_rate_l2"]
    rate_term.params = {
        "rate_func": rate_term.func,
        "rate_params": deepcopy(rate_term.params),
        "max_cost": 100.0,
        "fallen_scale": float(init_stage.action_rate_fallen_scale),
    }
    rate_term.func = clamped_action_rate_l2

    for name, wrapper in (
        ("standing_composite", complete_standing_goal),
        ("body_pose_tracking", complete_body_goal),
    ):
        term = env.rewards[name]
        term.params = {
            "score_func": term.func,
            "score_params": deepcopy(term.params),
            "head_scale_rad": 0.5,
        }
        term.func = wrapper

    env.commands["head_pose"].ranges = HEAD_POSE_RANGE_TIERS[init_stage.head_pose_tier]
    env.commands["head_pose"].zero_command_prob = 0.5
    env.commands["body_pose"].ranges = BODY_POSE_RANGE_TIERS[init_stage.body_pose_tier]
    env.commands["twist"].rel_forward_envs = 0.0

    # 7. 替换为零状态库 6 桶成对镜像贴地复位与复位末延迟队列钩子。
    env.events["set_ground_state"] = EventTermCfg(
        func=StandComGroundReset,
        mode="reset",
        params={"play": play, "stages": hparams.stages},
    )
    env.recorders["stand_com_motor_boundary"] = RecorderTermCfg(func=StandComMotorBoundary)

    # 8. 倒地起身期 100% 屏蔽外部推扰；站稳后接收周期强推（含角速度冲击）、中频标准推与持续外力推。
    p0 = float(init_stage.periodic_push_max)
    if "push_robot" in env.events:
        env.events["push_robot"].func = post_stance_periodic_push
        env.events["push_robot"].interval_range_s = tuple(init_stage.push_interval_s)
        env.events["push_robot"].params["velocity_range"] = {"x": (-p0, p0), "y": (-p0, p0)}
        env.events["push_robot"].params["ang_vel_max"] = float(init_stage.periodic_push_ang_max)
    env.events["post_stance_standard_push"] = EventTermCfg(
        func=post_stance_standard_push,
        mode="interval",
        interval_range_s=(0.5, 1.0),
        params={
            "min_speed": float(init_stage.standard_push_range[0]),
            "max_speed": float(init_stage.standard_push_range[1]),
        },
    )
    env.events["post_stance_sustained_push"] = EventTermCfg(
        func=PostStanceSustainedPush,
        mode="step",
        params={
            "trunk_force_max": float(init_stage.sustained_trunk_force_max),
            "head_force_max": float(init_stage.sustained_head_force_max),
            "cooldown_scale": float(init_stage.sustained_cooldown_scale),
            "head_prob": float(init_stage.sustained_head_prob),
        },
    )

    # 9. 初始 CoM / 头 CoM 范围与初始 IMU 误差设置（后续由阶段总线动态刷新）。
    env.events["randomize_com"].params["ranges"] = (-init_stage.com_range, init_stage.com_range)
    env.events["randomize_head_com"].params["ranges"] = (
        -init_stage.head_com_range,
        init_stage.head_com_range,
    )
    env.observations["actor"].terms["base_ang_vel"].params["max_angle_deg"] = init_stage.imu_max_deg
    env.observations["actor"].terms["projected_gravity"].params["max_angle_deg"] = (
        init_stage.imu_max_deg
    )
    for obs_name, amp in (
        ("base_ang_vel", init_stage.gyro_noise_amp),
        ("projected_gravity", init_stage.grav_noise_amp),
        ("joint_pos", init_stage.qpos_noise_amp),
        ("joint_vel", init_stage.qvel_noise_amp),
    ):
        obs_term = env.observations["actor"].terms[obs_name]
        if obs_term.noise is not None:
            obs_term.noise = replace(obs_term.noise, n_min=-amp, n_max=amp)

    # 10. 挂载新增靶向奖励项（注意：tail_midline_penalty 排在 recovery_plate_handoff 之前，
    #     确保同控制步内先锁越尾标记再判定里程碑资格）。
    env.rewards["clean_stance_non_sole_contact"] = RewardTermCfg(
        func=clean_stance_non_sole_contact, weight=-1.5
    )
    env.rewards["clean_stance_dual_sole"] = RewardTermCfg(
        func=clean_stance_dual_sole, weight=1.0
    )
    env.rewards["tail_midline_penalty"] = RewardTermCfg(
        func=BilateralTailPenalty, weight=float(init_stage.tail_penalty_weight)
    )
    env.rewards["recovery_plate_handoff"] = RewardTermCfg(
        func=StandComRecoveryTracker, weight=1.0
    )
    env.rewards["recovery_stance_complete"] = RewardTermCfg(
        func=recovery_stance_complete_rate, weight=1.0
    )
    env.rewards["recovery_anti_fallback"] = RewardTermCfg(
        func=recovery_anti_fallback_rate, weight=float(init_stage.anti_fallback_weight)
    )
    env.rewards["prone_trunk_impact"] = RewardTermCfg(
        func=full_prone_impact_rate, weight=float(init_stage.prone_impact_weight)
    )
    env.rewards["side_supine_trunk_impact"] = RewardTermCfg(
        func=side_supine_impact_rate, weight=float(init_stage.side_supine_impact_weight)
    )
    env.rewards["head_impact_and_frontal_first_touch"] = RewardTermCfg(
        func=head_protection_cost_rate, weight=float(init_stage.head_protection_weight)
    )
    env.rewards["post_stance_topple_penalty"] = RewardTermCfg(
        func=PostStanceTopplePenalty, weight=float(init_stage.post_stance_topple_weight)
    )
    env.rewards["idle_leg_stillness"] = RewardTermCfg(
        func=IdleLegStillness,
        weight=float(init_stage.idle_stillness_weight),
        params={"use_balance_gate": bool(init_stage.idle_stillness_balance_gate)},
    )
    env.rewards["standing_plant_penalty"] = RewardTermCfg(
        func=StandingPlantPenalty, weight=float(init_stage.standing_plant_weight)
    )
    env.rewards["standing_neck_guard"] = RewardTermCfg(
        func=StandingNeckGuard, weight=float(init_stage.standing_neck_guard_weight)
    )

    # 同步所有受阶段总线控制的模板奖励初值。
    env.rewards["action_rate_l2"].weight = float(init_stage.action_rate_weight)
    env.rewards["dof_pos_limits"].weight = float(init_stage.dof_pos_limits_weight)
    env.rewards["body_pose_tracking"].weight = float(init_stage.body_tracking_weight)
    env.rewards["height_stand_sharp"].weight = float(init_stage.height_sharp_weight)
    env.rewards["upright_sharp"].weight = float(init_stage.upright_sharp_weight)
    env.rewards["standing_composite"].weight = float(init_stage.standing_composite_weight)
    env.rewards["arrival_damping"].weight = float(init_stage.arrival_damping_weight)
    env.rewards["head_pose_bias"].weight = float(init_stage.head_pose_bias_weight)
    env.rewards["joint_torque_rate_l2"].weight = float(init_stage.torque_rate_weight)

    # 11. 极端有限数值物理发散兜底重置（全阶段开启）+ 仅 Stage 0 生效的跌倒提前终止。
    env.terminations["finite_state_blowup"] = TerminationTermCfg(
        func=finite_state_blowup,
        time_out=False,
    )
    if not play:
        env.terminations["stage0_bootstrap_fall"] = TerminationTermCfg(
            func=stage0_bootstrap_fall,
            time_out=False,
        )

    # 12. 清除所有固定步数的旧模板课程，统一替换为单一 7 阶段性能门控课程总线。
    for old_cur in _REPLACED_TEMPLATE_CURRICULA:
        env.curriculum.pop(old_cur, None)
    if not play:
        env.curriculum["stand_com_stage_bus"] = CurriculumTermCfg(
            func=StandComStageCurriculum,
            params={
                "stages": hparams.stages,
                "min_samples": hparams.min_gate_samples,
            },
        )

    # 13. 注册全套逐子步传感指标、分桶站稳率指标与只读诊断指标。
    env.metrics["stand_com_strict_tail_substep"] = MetricsTermCfg(
        func=StrictTailSubstepMonitor, per_substep=True
    )
    env.metrics["stand_com_prone_impact_samples"] = MetricsTermCfg(
        func=FullProneTrunkImpact, per_substep=True
    )
    env.metrics["stand_com_side_supine_impact_samples"] = MetricsTermCfg(
        func=SideSupineTrunkImpact, per_substep=True
    )
    env.metrics["stand_com_head_protection_samples"] = MetricsTermCfg(
        func=StandingHeadProtection, per_substep=True
    )
    env.metrics["stand_com_progress"] = MetricsTermCfg(
        func=StandComProgress,
        params={"window": hparams.progress_window, "min_samples": hparams.min_gate_samples},
    )
    for field in PROGRESS_FIELDS:
        env.metrics[f"stand_com_{field}"] = MetricsTermCfg(
            func=progress_metric, reduce="last", params={"field": field}
        )
    for bucket_id, bucket_name in enumerate(BUCKET_NAMES):
        env.metrics[f"stand_com_bucket_{bucket_name}"] = MetricsTermCfg(
            func=bucket_share_metric, reduce="last", params={"bucket_id": bucket_id}
        )
    for diag_name, reduce_mode in (
        ("clean_stance", "mean"),
        ("non_sole_n", "mean"),
        ("upper_foot_n", "mean"),
        ("handoff_paid", "last"),
        ("stance_confirmed", "last"),
        ("stance_hold_paid", "last"),
        ("fallback_returns", "last"),
        ("fallback_dwell_s", "last"),
        ("tail_soft_crossed", "last"),
        ("tail_strict_viol", "last"),
        ("tail_max_reverse_deg", "last"),
        ("prone_peak_excess_g", "last"),
        ("side_supine_peak_excess_g", "last"),
        ("head_falls", "last"),
        ("head_peak_n", "last"),
        ("topple_rate", "last"),
    ):
        env.metrics[f"stand_com_{diag_name}"] = MetricsTermCfg(
            func=diagnostic_metric, reduce=reduce_mode, params={"name": diag_name}
        )

    # 14. PPO 与严格等变 Actor 配置：架构级等变无需冗余 mirror_loss，原生导出单图 ONNX。
    env.scene.num_envs = env.scene.terrain.num_envs = hparams.num_envs
    env.seed = agent.seed = hparams.seed
    agent.actor.class_name = ACTOR_CLASS
    agent.actor.hidden_dims = (512, 256, 128)
    agent.actor.activation = "elu"
    agent.actor.obs_normalization = True
    agent.critic.hidden_dims = (512, 256, 128)
    agent.critic.activation = "elu"
    agent.critic.obs_normalization = True
    agent.algorithm.learning_rate = hparams.learning_rate
    agent.algorithm.symmetry_cfg = None
    agent.max_iterations = hparams.max_iterations
    agent.save_interval = hparams.save_interval
    agent.logger = "tensorboard"
    agent.upload_model = False
    agent.resume = False
    agent.load_run = ""
    agent.load_checkpoint = ""
    agent.experiment_name = EXPERIMENT_NAME
    agent.run_name = "stand_com_v2"

    return env, agent


def register_task(hparams: StandComHyperParams = DEFAULT_HYPERPARAMS) -> str:
    """幂等注册综合从零起身任务 ID，不改动仓库其他既有配方。"""
    from mjlab.tasks.registry import list_tasks, register_mjlab_task

    if TASK_ID not in list_tasks():
        train_env, rl_cfg = make_stand_com_config(play=False, hparams=hparams)
        play_env, _ = make_stand_com_config(play=True, hparams=hparams)
        register_mjlab_task(
            task_id=TASK_ID,
            env_cfg=train_env,
            play_env_cfg=play_env,
            rl_cfg=rl_cfg,
            runner_cls=RdkDinoOnPolicyRunner,
        )
    return TASK_ID
