"""RDK Dino GroundPick 续训适配：70.stp 物理修正、板端滤波对齐、探索约束与触地/回站奖励。"""

from __future__ import annotations

from dataclasses import replace
import math

import mujoco
import torch
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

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
from mjlab_microduck.rdk_dino.robot.resources import ROBOT_XML as RDK_DINO_ROBOT_XML
from mjlab_microduck.tasks.mdp import _gp_phase, phase_pose_blend

from .pick_motion import DESCENT_END, HOLD_END, RISE_END


# ── 可随实机补测数据直接替换的核心硬件与训练超参 ──────────────────────────────
PICKUP_HEIGHT = 0.001

# 实机 rdk-dino (robotd --head-lowpass 1 --legs-lowpass 1, /etc/robot/robotd.toml)
# 对所有策略均关闭动作目标 EMA 低通（直通 + HX 4096 量化）。
BOARD_OUTPUT_LOWPASS_ALPHA = 1.0

# 70.stp HOME 根高为 115.154 mm；零穿模向上留 6 mm 初始高度扰动，避免旧基准
# 111.848 ± 5 mm 导致约 83% 回合首帧双脚嵌入地下。
RESET_HEIGHT_OFFSETS = (0.0, 0.006)

# 关键重刚体质量/惯性 DR（偏向覆盖实机 895 g 与仿真 875.84 g 的 +19.2 g 头部差额）。
MASS_INERTIA_DR_BODIES = ("trunk_base", "rear_module", "head_roll")
MASS_INERTIA_DR_RANGE = (0.92, 1.15)

# 橡胶脚垫与刚性塑料外壳/上脚板/脚趾/头壳/护罩摩擦分离。
FOOT_FRICTION_RANGE = (0.4, 1.5)
SHELL_FRICTION_RANGE = (0.15, 0.55)

# 实机供电、舵机摩擦、编码器零偏与口部负载包络（对齐 rdk_dino_stand_com 实测区间）。
CONTINUATION_VIN_RANGE = (6.4, 8.4)
CONTINUATION_VIN_DROP_GAIN_RANGE = (0.0, 0.25)
WEAK_SUPPLY_STRIDE = 4
WEAK_SUPPLY_VIN = 6.5
WEAK_SUPPLY_DROP_GAIN = 0.20
JOINT_FRICTION_DR_RANGE = (0.85, 1.50)
ENCODER_BIAS_DR_RANGE = (-0.025, 0.025)
MOUTH_PAYLOAD_RANGE_KG = (0.0, 0.06)

# 贴地接近/朝向奖励在 HOLD_END(0.425) 后快速退坡至 0.50，消除底部恋战与 2.0 s 后的爆发猛抬。
APPROACH_RELEASE_END = 0.50

# 起身段防前栽护栏超参：抑猛抬反作用力矩、防踮脚尖翘脚跟、控重心前缘在脚尖(+28.1 mm)内侧。
RISE_MAX_PITCH_UP_SPEED = math.radians(105.0)
RISE_PITCH_SPEED_SCALE = math.radians(45.0)
FOOT_TILT_TOLERANCE = math.radians(1.2)
FOOT_TILT_SCALE = math.radians(3.0)
STAND_MAX_COM_X = 0.006
DOWN_MAX_COM_X = 0.017
COM_MARGIN_SCALE = 0.005

# MuJoCo Warp 接触与传感器缓冲容量（覆盖 132 个触地凸包与 4096 环境并发深蹲）。
CONTINUATION_SIM_NCONMAX = 256
CONTINUATION_CONTACT_SENSOR_MAXMATCH = 128

# 约束续训期探索噪声与熵系数，避免 ~10° 探索抖动在 1 mm 贴地悬崖处将策略均值推高。
EXPLORATION_DISTRIBUTION_CLASS = (
    "mjlab_microduck.rdk_dino.tasks.action_exploration.BoundedGaussianDistribution"
)
EXPLORATION_MIN_STD = 0.005
BASE_EXPLORATION_MAX_STD = math.radians(5.0)
PRECISION_EXPLORATION_MAX_STD = math.radians(3.0)
BASE_ENTROPY_COEF = 0.002
PRECISION_ENTROPY_COEF = 0.001


def _robot_subtree_com_w(data) -> torch.Tensor:
    """读取整机在世界系下的质心位置 (N, 3)，复用 MuJoCo Warp 已计算的 subtree_com。"""
    if hasattr(data, "subtree_com_w"):
        return data.subtree_com_w
    return data.data.subtree_com[:, data.indexing.root_body_id]


def head_support_cost(env, sensor_name: str) -> torch.Tensor:
    """取控制周期内的峰值地面反力，避免短促触地被 50 Hz 奖励采样漏掉。"""
    history = env.scene[sensor_name].data.force_history
    peak = history.sum(dim=1).norm(dim=-1).amax(dim=-1)
    return (peak - 0.25).clamp(0.0, 8.0)


def mouth_below_floor_cost(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """在嘴尖穿过地面时提供连续梯度，保留原有奖励对近地拾取姿态的约束。"""
    data = env.scene[asset_cfg.name].data
    height = data.site_pos_w[:, asset_cfg.site_ids[0], 2] - env.scene.env_origins[:, 2]
    return ((-height / 0.005).clamp_min(0.0).square()).clamp_max(4.0)


def return_back_pitch_cost(
    env, asset_cfg: SceneEntityCfg, command_name: str, rise_end: float
) -> torch.Tensor:
    """在回站尾段减小后仰角度与速度，保留俯身及带载开始起身时的转动自由。"""
    data = env.scene[asset_cfg.name].data
    gravity = data.projected_gravity_b
    pitch = torch.atan2(gravity[:, 0], -gravity[:, 2])
    backward_speed = -data.root_link_ang_vel_b[:, 1]
    # 躯干还前倾时容许更快地向后立起。接近竖直时缩小角速度容差。
    speed_tolerance = 0.25 + 2.5 * pitch.clamp(0.0, math.radians(32.0))
    rear_lean = ((-pitch - math.radians(3.0)) / math.radians(12.0)).clamp_min(0.0)
    rear_speed = ((backward_speed - speed_tolerance) / 0.65).clamp_min(0.0)
    phase = _gp_phase(env, command_name)
    gate = ((phase - 0.60) / (rise_end - 0.60)).clamp(0.0, 1.0)
    return gate * (rear_lean.square() + rear_speed.square()).clamp_max(8.0)


def rise_pitch_speed_cost(
    env, asset_cfg: SceneEntityCfg, command_name: str, hold_end: float, rise_end: float
) -> torch.Tensor:
    """限制起身初段与中段的猛抬俯仰角速度，避免反作用力矩将双脚脚跟翘离地面。"""
    data = env.scene[asset_cfg.name].data
    backward_speed = -data.root_link_ang_vel_b[:, 1]
    phase = _gp_phase(env, command_name)
    gate_in = ((phase - hold_end) / 0.025).clamp(0.0, 1.0)
    gate_out = ((rise_end + 0.05 - phase) / 0.05).clamp(0.0, 1.0)
    excess = (backward_speed - RISE_MAX_PITCH_UP_SPEED).clamp_min(0.0) / RISE_PITCH_SPEED_SCALE
    return (gate_in * gate_out) * excess.square().clamp_max(8.0)


def foot_tilt_cost(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """对超出平踏容差(1.2°)的足底倾角施加清晰二次惩罚，抑制踮脚尖与翘脚跟起身。"""
    quats = env.scene[asset_cfg.name].data.site_quat_w[:, asset_cfg.site_ids]
    w, qx, qy, qz = quats[..., 0], quats[..., 1], quats[..., 2], quats[..., 3]
    zx = 2.0 * (qx * qz + w * qy)
    zy = 2.0 * (qy * qz - w * qx)
    zz = 1.0 - 2.0 * (qx * qx + qy * qy)
    tilt = torch.atan2(torch.hypot(zx, zy), zz)
    excess = (tilt - FOOT_TILT_TOLERANCE).clamp_min(0.0) / FOOT_TILT_SCALE
    return excess.square().sum(dim=-1).clamp_max(8.0)


def forward_com_margin_cost(
    env,
    asset_cfg: SceneEntityCfg,
    feet_cfg: SceneEntityCfg,
    command_name: str,
    descent_end: float,
    hold_end: float,
    rise_end: float,
) -> torch.Tensor:
    """按相位约束整机重心相对双脚中点的前向投影，迫使起身先拉回躯干重心再伸脚踝。"""
    data = env.scene[asset_cfg.name].data
    com_w = _robot_subtree_com_w(data)
    feet_w = env.scene[feet_cfg.name].data.site_pos_w[:, feet_cfg.site_ids].mean(dim=1)
    delta_heading = quat_apply_inverse(yaw_quat(data.root_link_quat_w), com_w - feet_w)
    com_x = delta_heading[:, 0]
    phase = _gp_phase(env, command_name)
    blend = phase_pose_blend(phase, descent_end, hold_end, rise_end)
    max_com_x = STAND_MAX_COM_X + (DOWN_MAX_COM_X - STAND_MAX_COM_X) * blend
    excess = (com_x - max_com_x).clamp_min(0.0) / COM_MARGIN_SCALE
    return excess.square().clamp_max(8.0)


def stratify_ground_pick_supply(env, env_ids) -> None:
    """让固定比例环境稳定覆盖低供电与高内阻压降组合，强化欠压姿态补偿。"""
    if env_ids is not None:
        raise ValueError("GroundPick supply stratification expects a startup event")
    actuator, = env.scene["robot"].actuators
    weak_worlds = slice(0, None, WEAK_SUPPLY_STRIDE)
    actuator.vin_tensor[weak_worlds] = max(actuator.cfg.vin_range[0], WEAK_SUPPLY_VIN)
    actuator.vin_drop_gain[weak_worlds] = min(
        actuator.cfg.vin_drop_gain_range[1], WEAK_SUPPLY_DROP_GAIN
    )


def measure_rdk_dino_home_mouth_height(robot_cfg) -> float:
    """按当前 70.stp 机器人 XML 与 HOME 姿态计算站立嘴尖高度，用于参考路径对齐。"""
    model = mujoco.MjModel.from_xml_path(str(RDK_DINO_ROBOT_XML))
    data = mujoco.MjData(model)
    data.qpos[2] = RDK_DINO_HOME_BASE_HEIGHT
    data.qpos[3:7] = robot_cfg.init_state.rot
    for name, value in robot_cfg.init_state.joint_pos.items():
        data.qpos[int(model.joint(name).qposadr[0])] = value
    mujoco.mj_forward(model, data)
    mouth_height = float(data.site_xpos[model.site("mouth_tip").id, 2])
    if not (math.isfinite(mouth_height) and mouth_height > 0.0):
        raise ValueError("RDK_Dino HOME geometry does not define a positive mouth height")
    return mouth_height


def configure_ground_pick_agent(agent, *, precision_hold: bool = False) -> None:
    """收紧续训期熵系数并限定高斯探索标准差上界，兼容既有检查点张量布局。"""
    max_std = PRECISION_EXPLORATION_MAX_STD if precision_hold else BASE_EXPLORATION_MAX_STD
    entropy = PRECISION_ENTROPY_COEF if precision_hold else BASE_ENTROPY_COEF
    agent.algorithm.entropy_coef = entropy
    agent.actor.distribution_cfg = dict(
        class_name=EXPLORATION_DISTRIBUTION_CLASS,
        init_std=1.0,
        std_type="scalar",
        min_std=EXPLORATION_MIN_STD,
        max_std=max_std,
    )


def configure_ground_pick_continuation(
    cfg, *, output_lowpass_alpha: float = BOARD_OUTPUT_LOWPASS_ALPHA
) -> None:
    """在训练入口叠加 70.stp 物理修正、板端滤波对齐与专项奖励，保持注册基线不变。"""
    if not math.isfinite(output_lowpass_alpha) or not 0.0 < output_lowpass_alpha <= 1.0:
        raise ValueError(
            f"GroundPick output_lowpass_alpha must be finite and in (0, 1], got {output_lowpass_alpha!r}"
        )

    # 1. 接触与传感器容量扩容：覆盖 132 个触地凸包在大批量深蹲时的同时接触。
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, CONTINUATION_SIM_NCONMAX)
    cfg.sim.contact_sensor_maxmatch = max(
        cfg.sim.contact_sensor_maxmatch, CONTINUATION_CONTACT_SENSOR_MAXMATCH
    )

    # 2. 对齐实机 rdk-dino 的目标滤波设置（默认 alpha=1.0 直通，保留安全限位与 HX 量化）。
    cfg.actions["joint_pos"].output_lowpass_alpha = float(output_lowpass_alpha)

    # 3. 重置根高对齐 70.stp HOME（115.154–121.154 mm），消除首帧双脚插地。
    cfg.events["reset_base"].params["pose_range"]["z"] = (
        RDK_DINO_HOME_BASE_HEIGHT + RESET_HEIGHT_OFFSETS[0],
        RDK_DINO_HOME_BASE_HEIGHT + RESET_HEIGHT_OFFSETS[1],
    )

    # 4. 关键重刚体质量/惯性 DR 扩展至 trunk_base / rear_module / head_roll（偏向实机 895 g）。
    mi_lo, mi_hi = MASS_INERTIA_DR_RANGE
    cfg.events["randomize_mass_inertia"].params["asset_cfg"].body_names = MASS_INERTIA_DR_BODIES
    cfg.events["randomize_mass_inertia"].params["alpha_range"] = (
        math.log(mi_lo) / 2.0,
        math.log(mi_hi) / 2.0,
    )

    # 5. 橡胶脚垫与塑料外壳/脚壳/脚趾/头壳摩擦分离，保持 collision_profile == "ground"。
    robot = cfg.scene.entities["robot"]
    actuator, = robot.articulation.actuators
    robot.articulation = replace(
        robot.articulation,
        actuators=(
            replace(
                actuator,
                vin=None,
                vin_range=CONTINUATION_VIN_RANGE,
                vin_drop_gain_range=CONTINUATION_VIN_DROP_GAIN_RANGE,
            ),
        ),
    )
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

    # 6. 实机硬件 DR 加宽（BAM 舵机摩擦、编码器零偏、口部负载）+ 弱供电分层采样。
    cfg.events["randomize_joint_friction"].params["scale_range"] = JOINT_FRICTION_DR_RANGE
    cfg.events["encoder_bias"].params["bias_range"] = ENCODER_BIAS_DR_RANGE
    cfg.events["sample_mouth_payload"].params["min_kg"] = MOUTH_PAYLOAD_RANGE_KG[0]
    cfg.events["sample_mouth_payload"].params["max_kg"] = MOUTH_PAYLOAD_RANGE_KG[1]
    cfg.events["ground_pick_weak_supply"] = EventTermCfg(
        func=stratify_ground_pick_supply, mode="startup"
    )

    # 7. 子步峰值头触地检测 + 70.stp 站立嘴高对齐 + 接近退坡收紧 + 起身防前栽/后仰护栏。
    cfg.scene.sensors = tuple(
        replace(sensor, history_length=cfg.decimation)
        if sensor.name == "head_impact_contact"
        else sensor
        for sensor in cfg.scene.sensors
    )
    cfg.rewards["head_impact_penalty"] = RewardTermCfg(
        func=head_support_cost, weight=-2.0, params={"sensor_name": "head_impact_contact"}
    )
    for name in ("mouth_ground_proximity", "pick_hold_motion", "pick_mouth_path"):
        cfg.rewards[name].params["target_height"] = PICKUP_HEIGHT
    # 贴地与朝向奖励在 HOLD_END(0.425) 后迅速退坡到 0.50，避免底部拖延至 2.0 s 再猛抬。
    for name in ("mouth_ground_proximity", "mouth_forward_down"):
        cfg.rewards[name].params["rise_end"] = APPROACH_RELEASE_END
    cfg.rewards["pick_hold_motion"].params["height_tolerance"] = PICKUP_HEIGHT
    cfg.rewards["pick_mouth_path"].params["stand_height"] = measure_rdk_dino_home_mouth_height(robot)
    cfg.rewards["pick_mouth_below_floor"] = RewardTermCfg(
        func=mouth_below_floor_cost,
        weight=-1.5,
        params={"asset_cfg": SceneEntityCfg("robot", site_names=("mouth_tip",))},
    )
    cfg.rewards["pick_return_back_pitch"] = RewardTermCfg(
        func=return_back_pitch_cost,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "command_name": "twist",
            "rise_end": RISE_END,
        },
    )
    cfg.rewards["pick_rise_pitch_speed"] = RewardTermCfg(
        func=rise_pitch_speed_cost,
        weight=-1.5,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "command_name": "twist",
            "hold_end": HOLD_END,
            "rise_end": RISE_END,
        },
    )
    cfg.rewards["pick_foot_tilt"] = RewardTermCfg(
        func=foot_tilt_cost,
        weight=-2.5,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", site_names=("left_foot", "right_foot"), preserve_order=True
            ),
        },
    )
    cfg.rewards["pick_forward_com"] = RewardTermCfg(
        func=forward_com_margin_cost,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "feet_cfg": SceneEntityCfg(
                "robot", site_names=("left_foot", "right_foot"), preserve_order=True
            ),
            "command_name": "twist",
            "descent_end": DESCENT_END,
            "hold_end": HOLD_END,
            "rise_end": RISE_END,
        },
    )
