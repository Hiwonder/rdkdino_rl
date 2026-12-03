"""RDK_Dino 左右踢球策略（BallKick）同任务续训适配。

保持 ``Mjlab-BallKick-{Left,Right}-Flat-RDK_Dino`` 已注册基线与 61D 观测 / 14 路动作 /
5D 完结状态机契约不变，在从 Wonderduck 历史检查点续训至当前 RDK_Dino（70.stp + 895 g
实称模型）时叠加五项物理与配方修正：
  1. 接触与传感器缓冲扩容（nconmax=256, contact_sensor_maxmatch=128），消除 70.stp
     132 个触地凸包 + 球体在宽入口姿态下突破旧上限 nconmax=50 的静默丢接触问题；
  2. 重置根高与站立高度目标对齐 70.stp 实测 HOME（115.154–121.154 mm），消除旧基准
     111.848 ± 5 mm 导致的首帧双脚插入地面问题；
  3. 橡胶脚垫（0.4–1.5）与塑料外壳/脚壳/脚趾/头壳（0.15–0.55）摩擦分离，并将关键刚体
     （trunk_base / rear_module / head_roll / left_ankle / right_ankle）质量惯性 DR 扩至 ±10%，
     同时按 1/4 比例分层覆盖低供电 + 高压降工况（6.5 V + 0.2）；
  4. 左踢默认按右踢同款升级至 ``kick_only_feedback`` 配方（DenseReturnProgress 回位约束 +
     LandingImpact 柔落脚 + BatchedTriggerBall + KickOnlyPpo），解决旧 184 配方 65 mm 漂移、
     4.5 BW 砸地冲击及 6.5 V 完结超时问题，同时与 ``model_28258.pt`` 遗留 Adam 时钟无缝接续；
  5. 约束续训期探索标准差上界与熵系数（BoundedGaussianDistribution），兼容检查点与
     Controlled PPO 参数绑定，避免过宽探索导致球速/方向发散。
"""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import onnx
import torch
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.managers.manager_base import ManagerTermBase

from mjlab_microduck.rdk_dino.kick_runner import LeftKickRunner, RightKickRunner
from mjlab_microduck.rdk_dino.position_target_filter import (
    configure_position_target_filter,
)
from mjlab_microduck.rdk_dino.robot.rdk_dino_constants import (
    CONTACT_COLLISIONS,
    RDK_DINO_HOME_BASE_HEIGHT,
    SHELL_DEFAULT_FRICTION,
    get_rdk_dino_supine_contact_spec,
)
from mjlab_microduck.rdk_dino.robot.rdk_dino_contact import (
    FOOT_PAD_GEOMS,
    SHELL_GROUND_CONTACT_GEOMS,
)
from .kick_feedback import configure as configure_feedback
from .kick_return import configure as configure_return
from .kick_sequence import elapsed_steps


# ── 可随实机补测数据直接替换的核心硬件与训练超参 ──────────────────────────────
FOOT_FRICTION_RANGE = (0.4, 1.5)
SHELL_FRICTION_RANGE = (0.15, 0.55)

# 关键重刚体 + 双踝（击球腿末端）±10% 质量/惯性 DR，覆盖 875.84 g → 895 g 整称差额。
MASS_INERTIA_DR_BODIES = (
    "trunk_base",
    "rear_module",
    "head_roll",
    "left_ankle",
    "right_ankle",
)
MASS_INERTIA_DR_RANGE = (0.90, 1.10)

# 70.stp HOME 根高 115.154 mm；零穿模向上留 6 mm 初始高度扰动，避免首帧双脚插地。
RESET_HEIGHT_OFFSETS = (0.0, 0.006)

# 1/4 环境固定覆盖最低供电与最大压降组合（6.5 V + 0.2），强化欠压回位完结裕度。
WEAK_SUPPLY_STRIDE = 4

# MuJoCo Warp 接触与传感器缓冲容量（实测单环境宽入口可达 ncon=95）。
CONTINUATION_SIM_NCONMAX = 256
CONTINUATION_CONTACT_SENSOR_MAXMATCH = 128

# 探索约束：保留足够探索空间让左踢收敛回位/落脚新动作，同时抑制头部与过宽抖动。
EXPLORATION_DISTRIBUTION_CLASS = (
    "mjlab_microduck.rdk_dino.tasks.action_exploration.BoundedGaussianDistribution"
)
EXPLORATION_MIN_STD = 0.005
LEFT_EXPLORATION_MAX_STD = math.radians(12.0)
RIGHT_EXPLORATION_MAX_STD = math.radians(8.0)
LEFT_ENTROPY_COEF = 0.005
RIGHT_ENTROPY_COEF = 0.003

# 落地稳态与防抖精修超参（post_landing_polish=True 时启用；仅在落脚或触球 0.25 s 后生效，不阻碍摆腿击球）。
POST_LANDING_IMPACT_WEIGHT = -0.45
POST_LANDING_JITTER_WEIGHT = -1.5
POST_LANDING_STABILITY_WEIGHT = -2.5
POST_CONTACT_TIME_WEIGHT = -8.0
POST_CONTACT_SETTLE_DELAY_S = 0.25


class _PostLandingSettleBase(ManagerTermBase):
    """跟踪踢球脚离地后首次触地（锁存，防止二次弹跳躲避），并在触球延迟后兜底生效。"""

    def __init__(self, cfg, env):
        super().__init__(env)
        robot = env.scene["robot"]
        self.sensor = env.scene["feet_ground_contact"]
        _, names = robot.find_bodies(self.sensor.cfg.primary.pattern)
        if len(names) != 2 or set(names) != {"left_ankle", "right_ankle"}:
            raise ValueError("Post-landing settle cost requires the two ankle subtrees")
        self.foot = names.index(cfg.params["kicking_foot"] + "_ankle")
        if self.sensor.cfg.history_length != env.cfg.decimation:
            raise ValueError("Post-landing settle cost requires full control-period force history")
        self.airborne = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.has_landed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.airborne[ids] = False
        self.has_landed[ids] = False

    def _settle_mask(self, env) -> torch.Tensor:
        history = self.sensor.data.force_history
        if history is None:
            raise ValueError("Post-landing settle cost requires contact-force history")
        forces = history[:, self.foot].norm(dim=-1).flip(-1)
        elapsed = elapsed_steps(env)
        active = (
            (elapsed > 0)
            & (elapsed <= env._kick_complete_step)
            & ~env._kick_invalid_entry
        )
        for force in forces.unbind(-1):
            contact = force > 0.0
            self.airborne |= active & ~contact
            self.has_landed |= active & self.airborne & contact
        since_contact = elapsed * env.step_dt - env._kick_contact_time
        post_contact_timeout = (env._kick_contact_time >= 0.0) & (
            since_contact >= POST_CONTACT_SETTLE_DELAY_S
        )
        return active & (self.has_landed | post_contact_timeout)


class PostLandingActionRateCost(_PostLandingSettleBase):
    """落脚后额外动作变化率代价（>=0，配负权重抑制落地后反复抖动调整）。"""

    def __call__(self, env, kicking_foot: str) -> torch.Tensor:
        del kicking_foot
        mask = self._settle_mask(env).float()
        delta = env.action_manager.action - env.action_manager.prev_action
        return mask * delta.square().sum(dim=-1)


class PostLandingStabilityCost(_PostLandingSettleBase):
    """落脚后机身倾角、角速度摇晃、腿关节 HOME L1 偏差与速度代价（>=0，配负权重）。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        robot = env.scene["robot"]
        leg_ids = [
            i
            for i, name in enumerate(robot.joint_names)
            if not name.startswith("passive_") and name.startswith(("left_", "right_"))
        ]
        if len(leg_ids) != 10:
            raise ValueError(f"Expected 10 actuated leg joints, found {len(leg_ids)}")
        self.leg_ids = torch.tensor(leg_ids, dtype=torch.long, device=env.device)

    def __call__(self, env, kicking_foot: str) -> torch.Tensor:
        del kicking_foot
        mask = self._settle_mask(env).float()
        robot = env.scene["robot"]
        proj_grav_xy = robot.data.projected_gravity_b[:, :2].square().sum(dim=-1)
        ang_vel_xy = robot.data.root_link_ang_vel_b[:, :2].square().sum(dim=-1)
        leg_err_l1 = (
            robot.data.joint_pos[:, self.leg_ids] - robot.data.default_joint_pos[:, self.leg_ids]
        ).abs().mean(dim=-1)
        leg_vel_l2 = robot.data.joint_vel[:, self.leg_ids].square().mean(dim=-1)
        return mask * (4.0 * proj_grav_xy + 0.15 * ang_vel_xy + 0.6 * leg_err_l1 + 0.08 * leg_vel_l2)


def post_contact_time_cost(env) -> torch.Tensor:
    """触球后至完结门前的逐帧耗时代价（>=0，配负权重消除 22° 悬停刷步漏洞）。"""
    elapsed = elapsed_steps(env)
    active = (
        (elapsed > 0)
        & (elapsed <= env._kick_complete_step)
        & ~env._kick_invalid_entry
    )
    return (active & (env._kick_contact_time >= 0.0)).float()


def stratify_kick_supply(env, env_ids) -> None:
    """让固定比例环境稳定覆盖低供电与高内阻压降组合，避免欠压时卡在完结门外。"""
    if env_ids is not None:
        raise ValueError("BallKick supply stratification expects a startup event")
    actuator, = env.scene["robot"].actuators
    weak_worlds = slice(0, None, WEAK_SUPPLY_STRIDE)
    low_vin = actuator.cfg.vin_range[0]
    high_sag = actuator.cfg.vin_drop_gain_range[1]
    actuator.vin_tensor[weak_worlds] = low_vin
    actuator.vin_drop_gain[weak_worlds] = high_sag
    bam_model = getattr(actuator, "_bam_model", None)
    bam_act = getattr(bam_model, "actuator", None)
    if bam_act is not None and isinstance(getattr(bam_act, "vin", None), torch.Tensor):
        bam_act.vin[weak_worlds] = low_vin


def configure_ball_kick_agent(
    agent,
    foot: str,
    *,
    entropy_coef: float | None = None,
    max_std: float | None = None,
    learning_rate: float | None = None,
    schedule: str | None = None,
) -> None:
    """收紧续训期熵系数并限定高斯探索标准差上界，兼容检查点与优化器绑定。"""
    if foot not in ("left", "right"):
        raise ValueError(f"Unsupported kicking foot: {foot!r}")
    resolved_entropy = (
        (LEFT_ENTROPY_COEF if foot == "left" else RIGHT_ENTROPY_COEF)
        if entropy_coef is None
        else float(entropy_coef)
    )
    resolved_max_std = (
        (LEFT_EXPLORATION_MAX_STD if foot == "left" else RIGHT_EXPLORATION_MAX_STD)
        if max_std is None
        else float(max_std)
    )
    if not math.isfinite(resolved_entropy) or resolved_entropy < 0.0:
        raise ValueError(f"entropy_coef must be finite and non-negative, got {resolved_entropy!r}")
    if not math.isfinite(resolved_max_std) or resolved_max_std < EXPLORATION_MIN_STD:
        raise ValueError(
            f"max_std must be finite and >= {EXPLORATION_MIN_STD}, got {resolved_max_std!r}"
        )
    if learning_rate is not None:
        if not math.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be finite and positive, got {learning_rate!r}")
        agent.algorithm.learning_rate = float(learning_rate)
    if schedule is not None:
        if schedule not in ("adaptive", "fixed"):
            raise ValueError(f"Unsupported schedule: {schedule!r}")
        agent.algorithm.schedule = schedule
    agent.algorithm.entropy_coef = resolved_entropy
    agent.actor.distribution_cfg = dict(
        class_name=EXPLORATION_DISTRIBUTION_CLASS,
        init_std=1.0,
        std_type="scalar",
        min_std=EXPLORATION_MIN_STD,
        max_std=resolved_max_std,
    )


def configure_ball_kick_continuation(
    cfg,
    agent,
    foot: str,
    *,
    play: bool = False,
    upgrade_left_feedback: bool = True,
    board_limit_clip: bool = False,
    post_landing_polish: bool = False,
    entropy_coef: float | None = None,
    max_std: float | None = None,
    learning_rate: float | None = None,
    schedule: str | None = None,
) -> None:
    """在已注册的 RDK_Dino 踢球配置上叠加 70.stp 物理修正与续训配方，不改动基线。"""
    if foot not in ("left", "right"):
        raise ValueError(f"Unsupported kicking foot: {foot!r}")

    # 1. 左踢默认升级为右踢同款 kick_only_feedback 配方（回位 + 柔落脚 + 批量摆球）。
    if foot == "left" and upgrade_left_feedback and "kick_return" not in cfg.rewards:
        configure_return(cfg, play=play)
        configure_feedback(cfg, agent, foot)

    # 2. 接触与传感器容量扩容（覆盖 132 个触地凸包 + 球体在 4096 并发环境下的碰撞）。
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, CONTINUATION_SIM_NCONMAX)
    cfg.sim.contact_sensor_maxmatch = max(
        cfg.sim.contact_sensor_maxmatch, CONTINUATION_CONTACT_SENSOR_MAXMATCH
    )

    # 3. 重置根高与站立目标高度对齐 70.stp 实测 HOME，消除首帧双脚插地。
    z_lo = RDK_DINO_HOME_BASE_HEIGHT + RESET_HEIGHT_OFFSETS[0]
    z_hi = RDK_DINO_HOME_BASE_HEIGHT + RESET_HEIGHT_OFFSETS[1]
    cfg.events["reset_base"].params["pose_range"]["z"] = (z_lo, z_hi)
    cfg.events["set_ground_state"].params.update(
        standing_z_min=z_lo,
        standing_z_max=z_hi,
    )
    cfg.rewards["height_stand"].params["target_height"] = RDK_DINO_HOME_BASE_HEIGHT

    # 4. 关键刚体与双踝 ±10% 质量/惯性 DR，覆盖整称 895 g 差额与摆腿惯量误差。
    mi_lo, mi_hi = MASS_INERTIA_DR_RANGE
    cfg.events["randomize_mass_inertia"].params["asset_cfg"].body_names = (
        MASS_INERTIA_DR_BODIES
    )
    cfg.events["randomize_mass_inertia"].params["alpha_range"] = (
        math.log(mi_lo) / 2.0,
        math.log(mi_hi) / 2.0,
    )

    # 5. 橡胶脚垫与塑料外壳/脚壳/脚趾/头壳摩擦分离，保持 collision_profile == "ground"。
    robot = cfg.scene.entities["robot"]
    robot.spec_fn = get_rdk_dino_supine_contact_spec
    robot.collisions = (
        replace(
            CONTACT_COLLISIONS,
            friction={
                **{f"^{name}$": (1.0,) for name in FOOT_PAD_GEOMS},
                **{
                    f"^{name}$": (float(SHELL_DEFAULT_FRICTION),)
                    for name in SHELL_GROUND_CONTACT_GEOMS
                },
            },
        ),
    )
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_PAD_GEOMS
    cfg.events["foot_friction"].params["ranges"] = FOOT_FRICTION_RANGE
    cfg.events["shell_friction"] = EventTermCfg(
        func=dr.geom_friction,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=SHELL_GROUND_CONTACT_GEOMS),
            "operation": "abs",
            "ranges": SHELL_FRICTION_RANGE,
            "shared_random": True,
        },
    )

    # 6. 弱供电分层采样：25% 环境覆盖 6.5 V + 0.2 压降组合。
    cfg.events["kick_weak_supply"] = EventTermCfg(
        func=stratify_kick_supply, mode="startup"
    )

    # 7. 可选启用板端硬限位裁剪 + HX 4096 量化（默认关闭，沿用 official_native 契约）。
    if board_limit_clip:
        configure_position_target_filter(cfg)
        cfg.actions["joint_pos"].output_lowpass_alpha = 1.0

    # 8. 可选启用落地稳态与防抖精修奖励（不阻塞摆腿，精准压低着地冲击、落地抖动与 22° 悬停耗时）。
    if post_landing_polish:
        if "kick_landing_impact" not in cfg.rewards:
            raise ValueError("post_landing_polish requires kick_only_feedback (kick_landing_impact)")
        cfg.rewards["kick_landing_impact"].weight = POST_LANDING_IMPACT_WEIGHT
        cfg.rewards["kick_post_landing_jitter"] = RewardTermCfg(
            func=PostLandingActionRateCost,
            weight=POST_LANDING_JITTER_WEIGHT,
            params={"kicking_foot": foot},
        )
        cfg.rewards["kick_post_landing_stability"] = RewardTermCfg(
            func=PostLandingStabilityCost,
            weight=POST_LANDING_STABILITY_WEIGHT,
            params={"kicking_foot": foot},
        )
        cfg.rewards["kick_post_contact_time"] = RewardTermCfg(
            func=post_contact_time_cost,
            weight=POST_CONTACT_TIME_WEIGHT,
        )

    # 9. 约束探索标准差上界、熵系数及可选学习率调度。
    configure_ball_kick_agent(
        agent,
        foot,
        entropy_coef=entropy_coef,
        max_std=max_std,
        learning_rate=learning_rate,
        schedule=schedule,
    )


def make_kick_continuation_runner_cls(
    foot: str,
    *,
    upgraded_feedback: bool = True,
    board_limit_clip: bool = False,
):
    """返回匹配当前续训配方的 KickRunner 子类，确保保存配方标签与限位元数据准确。"""
    if foot not in ("left", "right"):
        raise ValueError(f"Unsupported kicking foot: {foot!r}")
    base_cls = LeftKickRunner if foot == "left" else RightKickRunner
    recipe_name = "kick_only_feedback" if (foot == "right" or upgraded_feedback) else base_cls.recipe

    class KickContinuationRunner(base_cls):
        recipe = recipe_name

        def save(self, path, infos=None):
            dist = getattr(self.alg.actor, "distribution", None)
            if dist is not None and hasattr(dist, "min_std") and hasattr(dist, "max_std"):
                with torch.no_grad():
                    if getattr(dist, "std_type", None) == "scalar":
                        dist.std_param.clamp_(dist.min_std, dist.max_std)
                    elif hasattr(dist, "log_std_param"):
                        dist.log_std_param.clamp_(math.log(dist.min_std), math.log(dist.max_std))
            return super().save(path, infos)

        def export_policy_to_onnx(self, path, filename="policy.onnx", verbose=False):
            super().export_policy_to_onnx(path, filename, verbose)
            if not board_limit_clip:
                return
            target = Path(path) / filename
            model = onnx.load(target)
            metadata = {entry.key: entry.value for entry in model.metadata_props}
            metadata.update(
                absolute_position_target_bounds="public_hard_limits",
                output_lowpass_alpha="1.0",
            )
            onnx.helper.set_model_props(model, metadata)
            onnx.checker.check_model(model)
            onnx.save(model, target)

    KickContinuationRunner.__name__ = f"{foot.capitalize()}KickContinuationRunner"
    return KickContinuationRunner
