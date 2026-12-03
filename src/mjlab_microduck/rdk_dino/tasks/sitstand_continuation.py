"""RDK_Dino 坐站策略（SitStand）同任务续训适配。

保持 ``Mjlab-SitStand-Flat-RDK_Dino`` 历史对齐基线与 61D 观测 / 14 路舵机契约不变，
在从 Wonderduck 第 96176 轮检查点（``model_96176.pt``）续训至当前 RDK_Dino
（``70.stp`` 几何 + 875.8 g / 实称 895 g 质量分布 + 013/004 M6 BAM 标定）时叠加七项修正：
  1. 站立高度与重置对齐 ``70.stp`` HOME（115.154 mm ± 5 mm），消除原 111.848 mm 导致
     79% 站姿重置首帧双脚插入地面以及高度奖励靶点偏低 3.31 mm 的问题；
  2. 坐姿目标与重置切换至经 RDK_Dino BAM M6 静置验证稳定的 ``RDK_DINO_SITTING_OVERRIDES``
     （hip_pitch ∓0.62 / knee ±1.25 / ankle ±0.30，``sit_z = 60.5 mm``，坐姿重置高度
     ``70–80 mm`` 零穿地），取代在 RDK_Dino 上 50%–75% 向后倾倒的旧 Wonderduck 坐姿靶点；
  3. 橡胶脚垫（0.4–1.5）与 130+ 个 PLA 塑料外壳/护罩/小腿/上脚板/背壳（0.15–1.10，
     ``priority=1``）摩擦分离，同时覆盖光滑硬地 PLA 低摩擦与地垫/地毯高摩擦表面；
  4. 质量与惯性 DR 扩展至 ``trunk_base / rear_module / head_roll`` ±10%，完整包络仿真
     875.8 g 与实称 895 g 的 +19.2 g 差额；
  5. 供电电压 DR 扩至 ``(6.4, 8.4) V``，以 1/4 环境分层覆盖 ``6.4 V + 压降 0.2`` 弱供电，
     并在弱供电子集上零均值对称分层覆盖 ``±3°–6°`` IMU 俯仰偏置，避免极端复合工况漏采；
  6. 背壳 + 背角短时触地惩罚（``sitstand_rear_support``）与分阶段后仰防翻护栏
     （``sitstand_rear_pitch``：坐姿 5° 严控，起身/站姿 18° 安全护栏，不阻滞正常起身重心前移、
     同时杜绝低压起身向后掀翻砸头）；
  7. 温和坐姿后仰踢扰动（``seated_tip``：0.8–2.2 rad/s，仅在完全坐稳后触发），补足低压 +
     IMU 偏置复合工况下的在策略后仰恢复数据。
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math

import torch
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from mjlab_microduck.rdk_dino.robot.rdk_dino_constants import (
    CONTACT_COLLISIONS,
    RDK_DINO_HOME_BASE_HEIGHT,
    SHELL_DEFAULT_FRICTION,
    get_rdk_dino_supine_contact_spec,
)
from mjlab_microduck.rdk_dino.robot.rdk_dino_contact import (
    BACK_HORN_GEOMS,
    FOOT_PAD_GEOMS,
    SHELL_GROUND_CONTACT_GEOMS,
)
from mjlab_microduck.tasks import mdp

# ── 可随实机补测数据直接替换的核心硬件参数 ────────────────────────────────────
RDK_DINO_STAND_Z = RDK_DINO_HOME_BASE_HEIGHT  # 0.115154452338 m (70.stp HOME)
RDK_DINO_SIT_Z = 0.0605  # BAM M6 跨摩擦/电压/895g 静置实测 60.3–60.8 mm
RESET_HEIGHT_HALF_WIDTH = 0.005
# 70.stp 坐姿在 pitch=0° 时护罩底部低于根连杆约 69.35 mm；70–80 mm 保证零穿地且 < 90 mm 站姿判据。
SITTING_RESET_Z_RANGE = (0.070, 0.080)
SITTING_RESET_JOINT_NOISE_STD = 0.08
UPRIGHT_TALL_MARGIN = 0.014

# 与 rdk_dino_standup_supine_env_cfg.RDK_DINO_SITTING_POSE 腿部一致（相对旧靶点仅微调 1.6°–3.5°）：
# HOME->SIT 全行程 0 自碰撞，895 g / 6.5 V / PLA 0.15–0.30 下 0/4 后倒、稳态前倾 +2.0°~+2.4°。
RDK_DINO_SITTING_OVERRIDES = {
    1: 0.0,
    2: -0.62,
    3: 1.25,
    4: 0.30,
    10: 0.0,
    11: 0.62,
    12: -1.25,
    13: -0.30,
}

FOOT_FRICTION_RANGE = (0.4, 1.5)
SHELL_FRICTION_DEFAULT = SHELL_DEFAULT_FRICTION  # 0.30
# 下限 0.15 覆盖光滑硬地 PLA；上限 1.10 覆盖地垫/地毯，防止策略依赖低摩擦外壳打滑起身。
SHELL_FRICTION_RANGE = (0.15, 1.10)

MASS_INERTIA_DR_BODIES = ("trunk_base", "rear_module", "head_roll")
MASS_INERTIA_DR_RANGE = (0.90, 1.10)

SUPPLY_VIN_RANGE = (6.4, 8.4)
WEAK_SUPPLY_STRIDE = 4

IMU_MISALIGN_MAX_DEG = 6.0
HARSH_IMU_STRIDE = 16
HARSH_IMU_PITCH_RANGE_DEG = (3.0, 6.0)
HARSH_IMU_ROLL_MAX_DEG = 2.0

SEATED_TIP_INTERVAL_S = (4.0, 7.0)
SEATED_TIP_ANG_VEL_RANGE = (0.8, 2.2)
SEATED_TIP_PROB = 0.35
SEATED_TIP_LATERAL_FRAC = 0.25

CONTINUATION_SIM_NCONMAX = 256
CONTINUATION_CONTACT_SENSOR_MAXMATCH = 128

REAR_GEOMS = (
    "trunk_shell_left_rear_collision",
    "trunk_shell_right_rear_collision",
    "trunk_base_ground_collision",
    *BACK_HORN_GEOMS,
)
REAR_SENSOR = "sitstand_rear_ground_contact"

SIT_REAR_PITCH_START_DEG = 5.0
SIT_REAR_PITCH_SCALE_DEG = 12.0
SIT_REAR_SPEED_START = 0.65
SIT_REAR_SPEED_GATE_LO_DEG = 2.0
SIT_REAR_SPEED_GATE_HI_DEG = 8.0

# 正常起身重心后移峰值约 3°–12°；18° 以上仅在低压向后掀翻（如 96676 退化）时触发。
RISE_REAR_PITCH_START_DEG = 18.0
RISE_REAR_PITCH_SCALE_DEG = 12.0
RISE_REAR_SPEED_START = 1.0
RISE_REAR_SPEED_GATE_LO_DEG = 16.0
RISE_REAR_SPEED_GATE_HI_DEG = 24.0


def rear_support_cost(env, sensor_name: str) -> torch.Tensor:
    """计入每个控制周期全部物理子步中的背壳与背角触地，保留坐姿腿部正常支撑。"""
    history = env.scene[sensor_name].data.force_history
    peak = history.norm(dim=-1).sum(dim=1).amax(dim=-1)
    return ((peak - 0.25) / 1.5).clamp(0.0, 4.0)


def sitting_rear_pitch_cost(env, asset_cfg: SceneEntityCfg, command_name: str) -> torch.Tensor:
    """分阶段约束向后姿态与角速度：坐姿严控后仰，起身/站姿仅在 >18° 翻倒风险区护栏。"""
    robot = env.scene[asset_cfg.name].data
    gravity = robot.projected_gravity_b
    pitch = torch.atan2(gravity[:, 0], -gravity[:, 2])
    rear = -pitch
    back_rate = -robot.root_link_ang_vel_b[:, 1]

    sit_lean = (
        (rear - math.radians(SIT_REAR_PITCH_START_DEG))
        / math.radians(SIT_REAR_PITCH_SCALE_DEG)
    ).clamp_min(0.0)
    sit_speed = (back_rate - SIT_REAR_SPEED_START).clamp_min(0.0)
    sit_gate = (
        (rear - math.radians(SIT_REAR_SPEED_GATE_LO_DEG))
        / math.radians(SIT_REAR_SPEED_GATE_HI_DEG - SIT_REAR_SPEED_GATE_LO_DEG)
    ).clamp(0.0, 1.0)
    sit_cost = (sit_lean.square() + sit_gate * sit_speed.square()).clamp_max(6.0)

    rise_lean = (
        (rear - math.radians(RISE_REAR_PITCH_START_DEG))
        / math.radians(RISE_REAR_PITCH_SCALE_DEG)
    ).clamp_min(0.0)
    rise_speed = (back_rate - RISE_REAR_SPEED_START).clamp_min(0.0)
    rise_gate = (
        (rear - math.radians(RISE_REAR_SPEED_GATE_LO_DEG))
        / math.radians(RISE_REAR_SPEED_GATE_HI_DEG - RISE_REAR_SPEED_GATE_LO_DEG)
    ).clamp(0.0, 1.0)
    rise_cost = (rise_lean.square() + rise_gate * rise_speed.square()).clamp_max(6.0)

    sitting = env.command_manager.get_command(command_name)[:, 0] > 0.5
    return torch.where(sitting, sit_cost, rise_cost)


def _quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def stratify_sitstand_supply(env, env_ids) -> None:
    """让 1/4 场景稳定覆盖最低电压与最大压降组合，避免独立采样很少命中弱供电工况。"""
    if env_ids is not None:
        raise ValueError("SitStand supply stratification expects a startup event")
    actuator, = env.scene["robot"].actuators
    weak_worlds = slice(0, None, WEAK_SUPPLY_STRIDE)
    actuator.vin_tensor[weak_worlds] = actuator.cfg.vin_range[0]
    actuator.vin_drop_gain[weak_worlds] = actuator.cfg.vin_drop_gain_range[1]


def stratify_sitstand_imu_pitch(env, env_ids) -> None:
    """在弱供电环境子集上零均值对称分层覆盖 ±3°–6° IMU 俯仰偏置，补足复合极端工况采样。

    原生 3D 各向同性采样（max=6°）命中纯俯仰 <= -5° 的概率仅约 0.74%，与弱供电及偏重
    交集后 4096 环境中仅约 1–2 个世界；本事件保留 87.5% 世界原各向同性分布，并在
    weak_worlds 子集上对称放置负/正俯仰各 1/16（总均值仍为 0°）。
    """
    if env_ids is not None:
        raise ValueError("SitStand IMU stratification expects a startup event")
    q = mdp._imu_misalignment_quat(env, math.radians(IMU_MISALIGN_MAX_DEG))
    device, dtype = q.device, q.dtype
    lo_rad = math.radians(HARSH_IMU_PITCH_RANGE_DEG[0])
    hi_rad = math.radians(HARSH_IMU_PITCH_RANGE_DEG[1])
    roll_rad = math.radians(HARSH_IMU_ROLL_MAX_DEG)
    for offset, sign in ((0, -1.0), (WEAK_SUPPLY_STRIDE, 1.0)):
        idx = slice(offset, None, HARSH_IMU_STRIDE)
        count = len(range(*idx.indices(q.shape[0])))
        if count == 0:
            continue
        pitch = sign * (lo_rad + (hi_rad - lo_rad) * torch.rand(count, device=device, dtype=dtype))
        roll = (torch.rand(count, device=device, dtype=dtype) * 2.0 - 1.0) * roll_rad
        half_p, half_r = 0.5 * pitch, 0.5 * roll
        zeros = torch.zeros_like(pitch)
        q_pitch = torch.stack((half_p.cos(), zeros, half_p.sin(), zeros), dim=-1)
        q_roll = torch.stack((half_r.cos(), half_r.sin(), zeros, zeros), dim=-1)
        q[idx] = _quat_mul(q_roll, q_pitch)


def configure_sitstand_continuation(cfg) -> None:
    """在已注册的 RDK_Dino 坐站配置上叠加当前模型的物理、摩擦、稳定坐姿与防翻修正。"""
    # 1. 接触与传感器缓冲扩容（132 个触地凸包在坐姿同时接触）。
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, CONTINUATION_SIM_NCONMAX)
    cfg.sim.contact_sensor_maxmatch = max(
        cfg.sim.contact_sensor_maxmatch, CONTINUATION_CONTACT_SENSOR_MAXMATCH
    )

    # 2. 橡胶脚垫与 PLA 外壳摩擦分离，同时扩展供电电压 DR 至 RDK_Dino 标称区间 (6.4, 8.4) V。
    robot = cfg.scene.entities["robot"]
    robot.spec_fn = get_rdk_dino_supine_contact_spec
    robot.collisions = (
        replace(
            CONTACT_COLLISIONS,
            friction={
                **{f"^{name}$": (1.0,) for name in FOOT_PAD_GEOMS},
                **{f"^{name}$": (float(SHELL_FRICTION_DEFAULT),) for name in SHELL_GROUND_CONTACT_GEOMS},
            },
        ),
    )
    actuator, = robot.articulation.actuators
    robot.articulation = replace(
        robot.articulation,
        actuators=(replace(actuator, vin_range=SUPPLY_VIN_RANGE),),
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

    # 3. 质量与惯性 DR 扩展至 trunk_base / rear_module / head_roll ±10%，包络 875.8 g <-> 895 g。
    mi_lo, mi_hi = MASS_INERTIA_DR_RANGE
    cfg.events["randomize_mass_inertia"].params["asset_cfg"].body_names = MASS_INERTIA_DR_BODIES
    cfg.events["randomize_mass_inertia"].params["alpha_range"] = (
        math.log(mi_lo) / 2.0,
        math.log(mi_hi) / 2.0,
    )

    # 4. 重置高度、坐姿靶点与命令高度对齐 70.stp 实测值与 RDK_Dino 稳定坐姿。
    stand_z_lo = RDK_DINO_STAND_Z - RESET_HEIGHT_HALF_WIDTH
    stand_z_hi = RDK_DINO_STAND_Z + RESET_HEIGHT_HALF_WIDTH
    cfg.events["reset_base"].params["pose_range"]["z"] = (stand_z_lo, stand_z_hi)
    cfg.events["set_ground_state"].params.update(
        {
            "sitting_joint_overrides": deepcopy(RDK_DINO_SITTING_OVERRIDES),
            "sitting_joint_noise_std": SITTING_RESET_JOINT_NOISE_STD,
            "sitting_z_min": SITTING_RESET_Z_RANGE[0],
            "sitting_z_max": SITTING_RESET_Z_RANGE[1],
            "standing_z_min": stand_z_lo,
            "standing_z_max": stand_z_hi,
        }
    )
    cfg.commands["twist"].sit_z = RDK_DINO_SIT_Z
    cfg.commands["twist"].stand_z = RDK_DINO_STAND_Z

    # 5. 同步全部坐站奖励项的站高、坐高、稳定坐姿与膝关节进度标尺，保留原奖励权重结构。
    for name in (
        "posture_pose_legs",
        "posture_pose_l1",
        "upright_linear",
        "posture_stillness",
        "posture_composite",
        "posture_sit_start_progress",
    ):
        cfg.rewards[name].params["sit_overrides"] = deepcopy(RDK_DINO_SITTING_OVERRIDES)

    for name in (
        "posture_height",
        "posture_height_sharp",
        "posture_height_l1",
        "upright_linear",
        "posture_stillness",
        "posture_composite",
    ):
        cfg.rewards[name].params["sit_z"] = RDK_DINO_SIT_Z
        cfg.rewards[name].params["stand_z"] = RDK_DINO_STAND_Z

    for name in ("posture_pose_l1", "posture_composite"):
        endpoint = cfg.rewards[name].params["endpoint_composite_params"]
        endpoint["sit_z"] = RDK_DINO_STAND_Z
        endpoint["stand_z"] = RDK_DINO_STAND_Z

    cfg.rewards["rise_bootstrap"].params["max_height"] = RDK_DINO_STAND_Z + 0.01
    cfg.rewards["upright_while_tall"].params["height_low"] = RDK_DINO_SIT_Z + UPRIGHT_TALL_MARGIN
    cfg.rewards["upright_while_tall"].params["height_high"] = RDK_DINO_STAND_Z - UPRIGHT_TALL_MARGIN
    cfg.rewards["posture_sitting_inward"].params["stillness_params"]["sit_z"] = RDK_DINO_SIT_Z
    cfg.rewards["posture_sitting_inward"].params["stillness_params"]["stand_z"] = RDK_DINO_STAND_Z
    cfg.rewards["posture_sit_start_progress"].params["sit_z"] = RDK_DINO_SIT_Z
    cfg.rewards["posture_sit_start_progress"].params["progress_scales"] = [
        abs(RDK_DINO_SITTING_OVERRIDES[3]),
        abs(RDK_DINO_SITTING_OVERRIDES[12]),
    ]

    # 6. 叠加背壳/背角触地传感器、分阶段防后仰护栏、弱供电分层和坐姿后仰扰动。
    cfg.scene.sensors += (
        ContactSensorCfg(
            name=REAR_SENSOR,
            primary=ContactMatch("geom", REAR_GEOMS, entity="robot"),
            secondary=ContactMatch("body", "terrain"),
            fields=("found", "force"),
            reduce="netforce",
            history_length=cfg.decimation,
        ),
    )
    cfg.rewards["sitstand_rear_support"] = RewardTermCfg(
        func=rear_support_cost,
        weight=-1.5,
        params={"sensor_name": REAR_SENSOR},
    )
    cfg.rewards["sitstand_rear_pitch"] = RewardTermCfg(
        func=sitting_rear_pitch_cost,
        weight=-1.5,
        params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "twist"},
    )
    cfg.events["sitstand_weak_supply"] = EventTermCfg(
        func=stratify_sitstand_supply,
        mode="startup",
    )
    cfg.events["sitstand_harsh_imu_pitch"] = EventTermCfg(
        func=stratify_sitstand_imu_pitch,
        mode="startup",
    )
    cfg.events["seated_tip"] = EventTermCfg(
        func=mdp.seated_backward_tip,
        mode="interval",
        interval_range_s=SEATED_TIP_INTERVAL_S,
        params={
            "ang_vel_range": SEATED_TIP_ANG_VEL_RANGE,
            "prob": SEATED_TIP_PROB,
            "lateral_frac": SEATED_TIP_LATERAL_FRAC,
        },
    )
