"""RDK_Dino 综合从零起身配方的 6 桶成对镜像复位、整机对称质量 DR 与真生效 IMU 课程。

关键特性：
1. 零外部 .pt 状态库：全部 6 类起姿（站姿、对称坐/深蹲、全角俯卧含 ±45°–75° 加密、
   程序化头壳+脚外沿/深侧撑、宽仰卧、分层近中线仰卧含正俯仰）基于当前 70.stp 碰撞模型生成；
2. 统一贴地投影：站/坐用 lift_only=True，全部倒地桶统一用 lift_only=False 精确贴地，
   彻底消除俯卧空中砸地与仰卧 119.56 mm 穿地弹飞；
3. 精确左右成对镜像采样 + 对称坐姿/深蹲 + 全机统一 ±6% 密度缩放（覆盖 875.8 g → 895 g
   实机质量差且 100% 保持左右对称）；
4. 6 块躯干外壳摩擦在 Stage 2+ 启用 (0.4, 1.4) 成对随机化，其余阶段自动还原默认值（非累积）；
5. IMU 安装误差课程（2° → 4° → 6°）直接更新缓存的 env._imu_misalign_quat（成对镜像轴）。
"""

from __future__ import annotations

import math

import torch
import warp as wp
from mjlab.managers import SceneEntityCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.recorder_manager import RecorderTerm
from mjlab.utils.lab_api.math import quat_from_angle_axis

from mjlab_microduck.rdk_dino.robot.rdk_dino_constants import RDK_DINO_HOME_BASE_HEIGHT
from mjlab_microduck.rdk_dino.robot.rdk_dino_contact import (
    BACK_HORN_GEOMS,
    GROUND_CONTACT_GEOMS,
    GROUND_UPPER_FOOT_GEOMS,
)

from .geometry import (
    ConvexGroundProjector,
    body_axes,
    mirror_joint_delta,
    prone_quat,
    supine_quat,
    upright_tilt_quat,
)
from .stages import (
    BUCKET_NAMES,
    BUCKET_PRONE_FULL,
    BUCKET_SIDE_SUPPORT,
    BUCKET_SITTING_CROUCH,
    BUCKET_STANDING,
    BUCKET_SUPINE_NEAR,
    BUCKET_SUPINE_WIDE,
    PLAY_BUCKET_PROBS,
    STAGES,
    StageSpec,
)

REAR_SHELL_GEOMS: tuple[str, str] = (
    "trunk_shell_left_rear_collision",
    "trunk_shell_right_rear_collision",
)
# 背角相对后壳外露 7.9 mm，仰卧背撑与严口径越尾监控必须同时纳入后壳与三段背角。
REAR_SUPPORT_GEOMS: tuple[str, ...] = REAR_SHELL_GEOMS + BACK_HORN_GEOMS
# 全部非脚底接地碰撞件均为 3D 打印 PLA 外壳（脚底左右两块为橡胶防滑脚垫，另走 foot_friction）。
PLA_SHELL_GEOMS: tuple[str, ...] = tuple(
    dict.fromkeys(
        name
        for name in (*GROUND_CONTACT_GEOMS.values(), *GROUND_UPPER_FOOT_GEOMS)
        if name not in ("left_foot_collision", "right_foot_collision")
    )
)
# 覆盖 3D 打印 PLA 在光滑桌面/瓷砖 (0.15–0.25)、木地板 (0.25–0.35) 到胶垫/地毯 (0.40–0.65) 的全区间。
SHELL_FRICTION_RANGE: tuple[float, float] = (0.15, 0.65)
INITIAL_SIDE_SIN = math.sin(math.radians(1.5))

# 严格左右对称化的标称坐姿（相对 HOME 镜像不变，且保留 >= 0.02 rad 机械限位余量）。
SYMMETRIC_SITTING_POSE: dict[str, float] = {
    "left_hip_yaw": -0.06062339,
    "left_hip_roll": 0.02792225,
    "left_hip_pitch": -0.55050554,
    "left_knee": 1.24000000,
    "left_ankle": 0.34057659,
    "neck_pitch": 0.42937443,
    "head_pitch": 0.34476825,
    "head_yaw": 0.0,
    "head_roll": 0.0,
    "right_hip_yaw": 0.06062339,
    "right_hip_roll": -0.02792225,
    "right_hip_pitch": 0.55050554,
    "right_knee": -1.24000000,
    "right_ankle": -0.34057659,
}

# 严格左右对称的深蹲恢复锚点（覆盖低重心半蹲卡死盆地）。
SYMMETRIC_CROUCH_POSE: dict[str, float] = {
    "left_hip_yaw": -0.01073787,
    "left_hip_roll": -0.07363108,
    "left_hip_pitch": -1.10000000,
    "left_knee": 1.20000000,
    "left_ankle": 0.10000000,
    "neck_pitch": 0.41110685,
    "head_pitch": 0.34974762,
    "head_yaw": 0.0,
    "head_roll": 0.0,
    "right_hip_yaw": 0.01073787,
    "right_hip_roll": 0.07363108,
    "right_hip_pitch": 1.10000000,
    "right_knee": -1.20000000,
    "right_ankle": -0.10000000,
}


def _split_antithetic_pairs(
    ids: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """将待重置环境随机打乱并拆成左右精确成对的两半，保证批次侧别严格均衡。"""
    n = int(ids.numel())
    perm = ids[torch.randperm(n, device=device)]
    pairs = n // 2
    return perm[:pairs], perm[pairs : 2 * pairs], perm[2 * pairs :]


def _paired_scalar(
    pairs: int, extra_n: int, low: float, high: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """为左右配对样本生成完全相同的标量参数（倾角幅值/俯仰/摩擦）。"""
    base = low + (high - low) * torch.rand(pairs, device=device)
    extra = low + (high - low) * torch.rand(extra_n, device=device)
    return base, base.clone(), extra


@requires_model_fields(
    "body_mass",
    "body_inertia",
    recompute=RecomputeLevel.set_const,
)
def randomize_whole_body_mass_inertia(
    env,
    env_ids: torch.Tensor | None,
    scale_range: tuple[float, float] = (0.94, 1.06),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """整机刚体同比例密度缩放（精确物理一致、非累积、100% 左右对称）。

    将仿真整机 875.843 g 按 [0.94, 1.06] 覆盖至 [823.3 g, 928.4 g]，完整包住
    实测整机 895 g（+2.2%）与装机偏差，同时保持各刚体 CoM 与主惯性轴不变，
    不破坏等变策略的左右对称前提，也不依赖 torch.linalg.det。
    """
    lo, hi = float(scale_range[0]), float(scale_range[1])
    if lo <= 0.0 or hi < lo:
        raise ValueError(f"整机质量缩放范围无效: {scale_range}")
    asset = env.scene[asset_cfg.name]
    body_ids = asset.indexing.body_ids.to(device=env.device, dtype=torch.long)
    if env_ids is None:
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    elif isinstance(env_ids, slice):
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids]
    else:
        ids = env_ids.to(device=env.device, dtype=torch.long)
    if ids.numel() == 0:
        return

    n = int(ids.numel())
    pairs = n // 2
    extra = n - 2 * pairs
    scale_p = lo + (hi - lo) * torch.rand(pairs, device=env.device)
    scale_parts = [scale_p, scale_p.clone()]
    if extra > 0:
        scale_parts.append(lo + (hi - lo) * torch.rand(extra, device=env.device))
    scale = torch.cat(scale_parts, dim=0)

    def_mass = env.sim.get_default_field("body_mass")[body_ids]
    def_inertia = env.sim.get_default_field("body_inertia")[body_ids]
    env_grid, body_grid = torch.meshgrid(ids, body_ids, indexing="ij")
    env.sim.model.body_mass[env_grid, body_grid] = def_mass[None, :] * scale[:, None]
    env.sim.model.body_inertia[env_grid, body_grid] = def_inertia[None, :, :] * scale[:, None, None]


def randomize_bam_kp_scale(
    env,
    env_ids: torch.Tensor | None,
    scale_range: tuple[float, float] = (1.0, 1.0),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """按回合非累积地对 BAM 舵机固件比例增益 kp_scale 做成对对称随机化。"""
    lo, hi = float(scale_range[0]), float(scale_range[1])
    if lo <= 0.0 or hi < lo:
        raise ValueError(f"BAM kp_scale 范围无效: {scale_range}")
    if env_ids is None:
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    elif isinstance(env_ids, slice):
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids]
    else:
        ids = env_ids.to(device=env.device, dtype=torch.long)
    if ids.numel() == 0:
        return

    asset = env.scene[asset_cfg.name]
    for actuator in asset.actuators:
        if hasattr(actuator, "reset_gains") and getattr(actuator, "kp_scale", None) is not None:
            actuator.reset_gains(ids)
            if hi > lo:
                n = int(ids.numel())
                pairs = n // 2
                extra = n - 2 * pairs
                s_p = lo + (hi - lo) * torch.rand((pairs, 1), device=env.device)
                parts = [s_p, s_p.clone()]
                if extra > 0:
                    parts.append(lo + (hi - lo) * torch.rand((extra, 1), device=env.device))
                samples = torch.cat(parts, dim=0)
            else:
                samples = torch.full((int(ids.numel()), 1), lo, dtype=torch.float32, device=env.device)
            actuator.kp_scale[ids] = samples


def apply_imu_misalignment_stage(env, max_angle_deg: float) -> None:
    """动态刷新缓存四元数的真生效 IMU 安装误差课程（2° → 4° → 6°），轴向成对镜像。"""
    target_deg = float(max_angle_deg)
    basis = getattr(env, "_stand_com_imu_basis", None)
    if basis is None:
        n = env.num_envs
        pairs = n // 2
        extra = n - 2 * pairs
        axis_p = torch.randn((pairs, 3), device=env.device)
        axis_p = axis_p / (axis_p.norm(dim=-1, keepdim=True) + 1e-8)
        # 旋转轴为轴向量，关于矢状面镜像时 x/z 取反、y 保持。
        axis_m = axis_p * torch.tensor((-1.0, 1.0, -1.0), device=env.device)
        axes = [axis_p, axis_m]
        u_p = torch.rand(pairs, device=env.device)
        scales = [u_p, u_p.clone()]
        if extra > 0:
            axis_e = torch.randn((extra, 3), device=env.device)
            axis_e = axis_e / (axis_e.norm(dim=-1, keepdim=True) + 1e-8)
            axes.append(axis_e)
            scales.append(torch.rand(extra, device=env.device))
        basis = (torch.cat(axes, dim=0), torch.cat(scales, dim=0))
        env._stand_com_imu_basis = basis
        env._stand_com_imu_applied_deg = None

    if getattr(env, "_stand_com_imu_applied_deg", None) != target_deg:
        axis, unit_scale = basis
        angles = unit_scale * math.radians(target_deg)
        env._imu_misalign_quat = quat_from_angle_axis(angles, axis)
        env._stand_com_imu_applied_deg = target_deg


class StandComGroundReset(ManagerTermBase):
    """零状态库 6 桶成对镜像贴地复位器，由单一阶段总线控制采样分布与外壳摩擦 DR。"""

    def __init__(self, cfg, env) -> None:
        super().__init__(env)
        self._play = bool(cfg.params.get("play", False))
        self._stages: tuple[StageSpec, ...] = tuple(cfg.params.get("stages", STAGES))
        self.stage_idx = len(self._stages) - 1 if self._play else 0
        self._projector = ConvexGroundProjector(env)

        robot = env.scene["robot"]
        joint_names = list(robot.joint_names)
        if len(joint_names) != 14 or set(joint_names) != set(SYMMETRIC_SITTING_POSE):
            raise ValueError("综合从零起身复位要求完整的 14 路主动关节契约")

        self._joint_q_adr = robot.indexing.joint_q_adr.to(device=env.device, dtype=torch.long)
        self._home = robot.data.default_joint_pos[0].to(device=env.device, dtype=torch.float32)
        limits = robot.data.joint_pos_limits[0].to(device=env.device, dtype=torch.float32)
        self._joint_low = limits[:, 0] + 0.02
        self._joint_high = limits[:, 1] - 0.02

        sit_vec = torch.tensor(
            [SYMMETRIC_SITTING_POSE[name] for name in joint_names],
            device=env.device,
            dtype=torch.float32,
        )
        crouch_vec = torch.tensor(
            [SYMMETRIC_CROUCH_POSE[name] for name in joint_names],
            device=env.device,
            dtype=torch.float32,
        )
        if not ((sit_vec >= self._joint_low).all() and (sit_vec <= self._joint_high).all()):
            raise ValueError("对称坐姿超出当前模型安全机械限位")
        if not ((crouch_vec >= self._joint_low).all() and (crouch_vec <= self._joint_high).all()):
            raise ValueError("对称深蹲锚点超出当前模型安全机械限位")
        self._sit_pose = sit_vec
        self._crouch_pose = crouch_vec

        # 仅近中线桶使用整回合固定延迟 3-6 子步，其余桶沿用原生延迟采样。
        self.fixed_lag = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        motor, = robot.actuators
        delay = motor._delay_buffer
        if (delay.min_lag, delay.max_lag) != (3, 6):
            raise ValueError(
                f"综合从零起身配方要求 BAM 延迟区间为 (3, 6)，实际为 {(delay.min_lag, delay.max_lag)}"
            )
        native_sample = delay._sample_lags

        def _choose_lags(mask):
            return torch.where(self.fixed_lag >= 0, self.fixed_lag, native_sample(mask))

        delay._sample_lags = _choose_lags

        # 全部 18 块非脚底 PLA 接地外壳在首次复位时延迟绑定（等待 mjlab 完成 per-env geom_friction 展开）。
        self._shell_geom_ids = torch.tensor(
            [env.sim.mj_model.geom(f"robot/{name}").id for name in PLA_SHELL_GEOMS],
            dtype=torch.long,
            device=env.device,
        )
        self._geom_mu: torch.Tensor | None = None
        self._base_shell_mu: torch.Tensor | None = None

        n = env.num_envs
        dev = env.device
        self.bucket = torch.zeros(n, dtype=torch.long, device=dev)
        self.is_fall_start = torch.zeros(n, dtype=torch.bool, device=dev)
        self.is_prone_start = torch.zeros(n, dtype=torch.bool, device=dev)
        self.is_supine_or_side = torch.zeros(n, dtype=torch.bool, device=dev)
        self.is_near_midline = torch.zeros(n, dtype=torch.bool, device=dev)
        self.initial_side_sign = torch.zeros(n, dtype=torch.float32, device=dev)
        self.last_near_ids = self.bucket[:0]
        self.bucket_counts = torch.zeros(len(BUCKET_NAMES), dtype=torch.long, device=dev)

        env.stand_com_reset = self

    def set_stage(self, stage_idx: int) -> None:
        self.stage_idx = max(0, min(len(self._stages) - 1, int(stage_idx)))

    def _bind_shell_friction(self, env) -> None:
        if self._geom_mu is not None:
            return
        mu = wp.to_torch(env.sim.wp_model.geom_friction)
        if mu.shape[0] != env.num_envs:
            raise ValueError(
                "躯干外壳摩擦随机化需要 per-environment geom_friction，请确保 foot_friction 事件已启用"
            )
        self._geom_mu = mu
        self._base_shell_mu = mu[:, self._shell_geom_ids, 0].clone()

    def _apply_shell_friction_dr(self, ids: torch.Tensor, left_ids: torch.Tensor, right_ids: torch.Tensor, extra: torch.Tensor) -> None:
        if self._geom_mu is None or ids.numel() == 0:
            return
        pairs, extra_n = int(left_ids.numel()), int(extra.numel())
        mu_l, mu_r, mu_e = _paired_scalar(
            pairs, extra_n, SHELL_FRICTION_RANGE[0], SHELL_FRICTION_RANGE[1], ids.device
        )
        all_ids = torch.cat((left_ids, right_ids, extra))
        mu_all = torch.cat((mu_l, mu_r, mu_e))
        self._geom_mu[all_ids[:, None], self._shell_geom_ids, 0] = mu_all[:, None]

    def _write_standing(self, env, ids: torch.Tensor, randomize_shell: bool = False) -> None:
        n = int(ids.numel())
        if n == 0:
            return
        tilt = math.radians(10.0)
        roll = (torch.rand(n, device=env.device) * 2.0 - 1.0) * tilt
        pitch = (torch.rand(n, device=env.device) * 2.0 - 1.0) * tilt
        yaw = torch.rand(n, device=env.device) * math.tau - math.pi
        z = (RDK_DINO_HOME_BASE_HEIGHT - 0.005) + 0.010 * torch.rand(n, device=env.device)
        joints = (self._home[None, :] + 0.04 * torch.randn((n, 14), device=env.device)).clamp(
            self._joint_low, self._joint_high
        )
        qpos = env.sim.data.qpos
        qpos[ids, :2] = env.scene.env_origins[ids, :2]
        qpos[ids, 2] = env.scene.env_origins[ids, 2] + z
        qpos[ids, 3:7] = upright_tilt_quat(roll, pitch, yaw)
        qpos[ids[:, None], self._joint_q_adr] = joints
        env.sim.data.qvel[ids] = 0.0
        self._projector.project(env, ids, lift_only=True)
        if randomize_shell:
            left_ids, right_ids, extra = _split_antithetic_pairs(ids, env.device)
            self._apply_shell_friction_dr(ids, left_ids, right_ids, extra)

    def _write_sitting_crouch(self, env, ids: torch.Tensor, randomize_shell: bool = False) -> None:
        n = int(ids.numel())
        if n == 0:
            return
        is_crouch = torch.rand(n, device=env.device) < 0.30
        base = torch.where(is_crouch[:, None], self._crouch_pose[None, :], self._sit_pose[None, :])
        joints = (base + 0.12 * torch.randn((n, 14), device=env.device)).clamp(
            self._joint_low, self._joint_high
        )
        tilt = math.radians(10.0)
        roll = (torch.rand(n, device=env.device) * 2.0 - 1.0) * tilt
        pitch = (torch.rand(n, device=env.device) * 2.0 - 1.0) * tilt
        yaw = torch.rand(n, device=env.device) * math.tau - math.pi
        z = 0.055 + 0.035 * torch.rand(n, device=env.device)
        qpos = env.sim.data.qpos
        qpos[ids, :2] = env.scene.env_origins[ids, :2]
        qpos[ids, 2] = env.scene.env_origins[ids, 2] + z
        qpos[ids, 3:7] = upright_tilt_quat(roll, pitch, yaw)
        qpos[ids[:, None], self._joint_q_adr] = joints
        env.sim.data.qvel[ids] = 0.0
        self._projector.project(env, ids, lift_only=True)
        if randomize_shell:
            left_ids, right_ids, extra = _split_antithetic_pairs(ids, env.device)
            self._apply_shell_friction_dr(ids, left_ids, right_ids, extra)

    def _write_prone_full(self, env, ids: torch.Tensor, randomize_shell: bool) -> None:
        """全角域俯卧（-90°~+90°），半数加密 ±45°–75° 难角，精确贴地且左右成对。"""
        n = int(ids.numel())
        if n == 0:
            return
        left_ids, right_ids, extra = _split_antithetic_pairs(ids, env.device)
        pairs, extra_n = int(left_ids.numel()), int(extra.numel())

        def _sample_mag(count: int) -> torch.Tensor:
            focus = torch.rand(count, device=env.device) < 0.50
            wide = 90.0 * torch.rand(count, device=env.device)
            hard = 45.0 + 30.0 * torch.rand(count, device=env.device)
            return torch.where(focus, hard, wide)

        mag_p = _sample_mag(pairs)
        delta_p = 0.05 * torch.randn((pairs, 14), device=env.device)
        all_ids = torch.cat((left_ids, right_ids, extra))
        extra_sign = torch.where(torch.rand(extra_n, device=env.device) < 0.5, -1.0, 1.0)
        roll_deg = torch.cat((-mag_p, mag_p, extra_sign * _sample_mag(extra_n)))
        yaw = torch.rand(n, device=env.device) * math.tau - math.pi
        delta = torch.cat(
            (delta_p, mirror_joint_delta(delta_p), 0.05 * torch.randn((extra_n, 14), device=env.device)),
            dim=0,
        )
        joints = (self._home[None, :] + delta).clamp(self._joint_low, self._joint_high)

        qpos = env.sim.data.qpos
        qpos[all_ids, :3] = env.scene.env_origins[all_ids]
        qpos[all_ids, 3:7] = prone_quat(roll_deg, yaw)
        qpos[all_ids[:, None], self._joint_q_adr] = joints
        env.sim.data.qvel[all_ids] = 0.0
        self._projector.project(env, all_ids, lift_only=False)
        if randomize_shell:
            self._apply_shell_friction_dr(all_ids, left_ids, right_ids, extra)

    def _sample_left_side_support_delta(self, count: int, device: torch.device) -> torch.Tensor:
        """程序化构造左侧低三模态侧卧：45% 头壳+脚外沿陷阱、35% HOME↔坐姿屈腿、20% 松弛/伸展侧卧。"""
        alpha = torch.rand((count, 1), device=device)
        interp = (self._sit_pose - self._home)[None, :] * alpha
        scale = torch.tensor(
            [0.14, 0.24, 0.26, 0.28, 0.28, 0.28, 0.28, 0.28, 0.16, 0.14, 0.24, 0.26, 0.28, 0.28],
            device=device,
        )
        delta = interp + (torch.rand((count, 14), device=device) * 2.0 - 1.0) * scale

        mode = torch.rand(count, device=device)
        is_edge_trap = mode < 0.45
        if is_edge_trap.any():
            m = int(is_edge_trap.sum().item())
            edge = torch.zeros((m, 14), device=device)
            edge[:, 0] = -0.15 + 0.30 * torch.rand(m, device=device)
            edge[:, 1] = -0.32 + 0.34 * torch.rand(m, device=device)  # 下侧左髋外展使外沿触地
            edge[:, 2] = -0.30 + 0.60 * torch.rand(m, device=device)
            edge[:, 3] = 0.05 + 0.70 * torch.rand(m, device=device)
            edge[:, 4] = -0.35 + 0.60 * torch.rand(m, device=device)
            edge[:, 5] = -0.20 + 0.35 * torch.rand(m, device=device)
            edge[:, 6] = -0.25 + 0.50 * torch.rand(m, device=device)
            edge[:, 7] = -0.35 + 0.70 * torch.rand(m, device=device)
            edge[:, 8] = -0.12 + 0.24 * torch.rand(m, device=device)
            edge[:, 9] = -0.20 + 0.40 * torch.rand(m, device=device)
            edge[:, 10] = -0.10 + 0.35 * torch.rand(m, device=device)
            edge[:, 11] = -0.20 + 0.75 * torch.rand(m, device=device)
            edge[:, 12] = -0.80 + 0.60 * torch.rand(m, device=device)
            edge[:, 13] = -0.40 + 0.50 * torch.rand(m, device=device)
            delta[is_edge_trap] = edge

        is_relaxed = mode >= 0.80
        if is_relaxed.any():
            r = int(is_relaxed.sum().item())
            relaxed_scale = torch.tensor(
                [0.25, 0.30, 0.55, 0.65, 0.50, 0.40, 0.40, 0.45, 0.20, 0.25, 0.30, 0.55, 0.65, 0.50],
                device=device,
            )
            delta[is_relaxed] = (torch.rand((r, 14), device=device) * 2.0 - 1.0) * relaxed_scale
        return delta

    def _write_side_support(self, env, ids: torch.Tensor, randomize_shell: bool) -> None:
        """程序化深侧撑（±45°–115° 覆盖斜侧倒、标准 90° 侧卧与过倾侧壳），精确成对镜像。"""
        n = int(ids.numel())
        if n == 0:
            return
        left_ids, right_ids, extra = _split_antithetic_pairs(ids, env.device)
        pairs, extra_n = int(left_ids.numel()), int(extra.numel())

        mag_l, mag_r, mag_e = _paired_scalar(pairs, extra_n, 45.0, 115.0, env.device)
        pitch_l, pitch_r, pitch_e = _paired_scalar(pairs, extra_n, -18.0, 18.0, env.device)
        extra_left = torch.rand(extra_n, device=env.device) < 0.5
        extra_sign = torch.where(extra_left, 1.0, -1.0)

        all_ids = torch.cat((left_ids, right_ids, extra))
        angle_deg = torch.cat((mag_l, -mag_r, extra_sign * mag_e))
        pitch_deg = torch.cat((pitch_l, pitch_r, pitch_e))
        yaw = torch.rand(n, device=env.device) * math.tau - math.pi

        delta_l = self._sample_left_side_support_delta(pairs, env.device)
        delta_r = mirror_joint_delta(delta_l)
        delta_e_base = self._sample_left_side_support_delta(extra_n, env.device)
        delta_e = torch.where(extra_left[:, None], delta_e_base, mirror_joint_delta(delta_e_base))
        joints = (self._home[None, :] + torch.cat((delta_l, delta_r, delta_e), dim=0)).clamp(
            self._joint_low, self._joint_high
        )

        qpos = env.sim.data.qpos
        qpos[all_ids, :3] = env.scene.env_origins[all_ids]
        qpos[all_ids, 3:7] = supine_quat(angle_deg, pitch_deg, yaw)
        qpos[all_ids[:, None], self._joint_q_adr] = joints
        env.sim.data.qvel[all_ids] = 0.0
        self._projector.project(env, all_ids, lift_only=False)
        if randomize_shell:
            self._apply_shell_friction_dr(all_ids, left_ids, right_ids, extra)

    def _write_supine_wide(
        self, env, ids: torch.Tensor, min_deg: float, randomize_shell: bool
    ) -> None:
        """宽仰卧（由 Stage 2 的 ±45°–90° 向 ±10°–90° 单调收缩），左右成对镜像。"""
        n = int(ids.numel())
        if n == 0:
            return
        left_ids, right_ids, extra = _split_antithetic_pairs(ids, env.device)
        pairs, extra_n = int(left_ids.numel()), int(extra.numel())

        mag_l, mag_r, mag_e = _paired_scalar(pairs, extra_n, min_deg, 90.0, env.device)
        pitch_l, pitch_r, pitch_e = _paired_scalar(pairs, extra_n, -12.0, 8.0, env.device)
        extra_sign = torch.where(torch.rand(extra_n, device=env.device) < 0.5, 1.0, 1.0 - 2.0)

        all_ids = torch.cat((left_ids, right_ids, extra))
        angle_deg = torch.cat((mag_l, -mag_r, extra_sign * mag_e))
        pitch_deg = torch.cat((pitch_l, pitch_r, pitch_e))
        yaw = torch.rand(n, device=env.device) * math.tau - math.pi

        delta_p = 0.10 * torch.randn((pairs, 14), device=env.device)
        delta_all = torch.cat(
            (delta_p, mirror_joint_delta(delta_p), 0.10 * torch.randn((extra_n, 14), device=env.device)),
            dim=0,
        )
        joints = (self._home[None, :] + delta_all).clamp(self._joint_low, self._joint_high)

        qpos = env.sim.data.qpos
        qpos[all_ids, :3] = env.scene.env_origins[all_ids]
        qpos[all_ids, 3:7] = supine_quat(angle_deg, pitch_deg, yaw)
        qpos[all_ids[:, None], self._joint_q_adr] = joints
        env.sim.data.qvel[all_ids] = 0.0
        self._projector.project(env, all_ids, lift_only=False)
        if randomize_shell:
            self._apply_shell_friction_dr(all_ids, left_ids, right_ids, extra)

    def _write_supine_near(
        self, env, ids: torch.Tensor, small_prob: float, randomize_shell: bool
    ) -> None:
        """分层近中线仰卧（10% 精确 0° 平仰卧，加密 0°–2.5° 实机平躺与 2.5°–12° 过渡带），配固定 3–6 延迟。"""
        n = int(ids.numel())
        if n == 0:
            self.last_near_ids = ids[:0]
            return
        left_ids, right_ids, extra = _split_antithetic_pairs(ids, env.device)
        pairs, extra_n = int(left_ids.numel()), int(extra.numel())

        def _sample_near_mag(count: int) -> torch.Tensor:
            u = torch.rand(count, device=env.device)
            exact_zero = u < 0.10
            is_small = (u >= 0.10) & (u < 0.10 + small_prob)
            is_tiny = torch.rand(count, device=env.device) < 0.50
            tiny = 1.00 * torch.rand(count, device=env.device)
            small = 1.00 + 1.50 * torch.rand(count, device=env.device)
            medium = 2.50 + 9.50 * torch.rand(count, device=env.device)
            mag = torch.where(is_small, torch.where(is_tiny, tiny, small), medium)
            return torch.where(exact_zero, torch.zeros_like(mag), mag)

        def _sample_near_pitch(count: int) -> torch.Tensor:
            u = torch.rand(count, device=env.device)
            neg = -12.0 * torch.rand(count, device=env.device)
            pos_focus = 1.5 + 3.0 * torch.rand(count, device=env.device)
            pos_wide = 8.0 * torch.rand(count, device=env.device)
            return torch.where(u < 0.45, neg, torch.where(u < 0.725, pos_focus, pos_wide))

        mag_p = _sample_near_mag(pairs)
        mag_e = _sample_near_mag(extra_n)
        pitch_p = _sample_near_pitch(pairs)
        pitch_e = _sample_near_pitch(extra_n)
        extra_sign = torch.where(torch.rand(extra_n, device=env.device) < 0.5, 1.0, -1.0)

        all_ids = torch.cat((left_ids, right_ids, extra))
        angle_deg = torch.cat((mag_p, -mag_p, extra_sign * mag_e))
        pitch_deg = torch.cat((pitch_p, pitch_p, pitch_e))
        yaw = torch.rand(n, device=env.device) * math.tau - math.pi

        # 70% 纯 HOME（精确贴合实机上电平躺），30% 轻度成对关节扰动（覆盖落地自然松弛腿姿）。
        jitter_mask_p = (torch.rand(pairs, device=env.device) < 0.30).float()[:, None]
        delta_p = jitter_mask_p * (0.06 * torch.randn((pairs, 14), device=env.device))
        jitter_mask_e = (torch.rand(extra_n, device=env.device) < 0.30).float()[:, None]
        delta_e = jitter_mask_e * (0.06 * torch.randn((extra_n, 14), device=env.device))
        delta_all = torch.cat((delta_p, mirror_joint_delta(delta_p), delta_e), dim=0)
        joints = (self._home[None, :] + delta_all).clamp(self._joint_low, self._joint_high)

        qpos = env.sim.data.qpos
        qpos[all_ids, :3] = env.scene.env_origins[all_ids]
        qpos[all_ids, 3:7] = supine_quat(angle_deg, pitch_deg, yaw)
        qpos[all_ids[:, None], self._joint_q_adr] = joints
        env.sim.data.qvel[all_ids] = 0.0
        self._projector.project(env, all_ids, lift_only=False)

        lag_p = torch.randint(3, 7, (pairs,), device=env.device)
        lag_e = torch.randint(3, 7, (extra_n,), device=env.device)
        self.fixed_lag[all_ids] = torch.cat((lag_p, lag_p, lag_e))
        if randomize_shell:
            self._apply_shell_friction_dr(all_ids, left_ids, right_ids, extra)
        self.last_near_ids = all_ids

    def restore_near_motor_history(self) -> None:
        """复位末重填近中线环境的 HOME 延迟历史队列，使首帧命令经历完整 3-6 步滞后。"""
        ids = self.last_near_ids
        if ids.numel() == 0:
            return
        robot = self._env.scene["robot"]
        motor, = robot.actuators
        delay = motor._delay_buffer
        home = robot.data.default_joint_pos[ids][:, motor.target_ids]
        frames = home[:, None, :].expand(-1, delay.max_lag + 1, -1)
        motor.restore_entry_state(
            ids, target_history=frames, previous_motor_torque=torch.zeros_like(home)
        )
        delay.set_lags(self.fixed_lag[ids], ids)

    def __call__(self, env, env_ids, **params) -> None:
        del params
        if env_ids is None:
            return
        ids = (
            torch.arange(env.num_envs, device=env.device)[env_ids]
            if isinstance(env_ids, slice)
            else env_ids.to(device=env.device, dtype=torch.long)
        )
        if ids.numel() == 0:
            return

        self._bind_shell_friction(env)
        # 先复原 6 块外壳的编译默认摩擦和延迟标记，保证非累积、跨回合无残留。
        self._geom_mu[ids[:, None], self._shell_geom_ids, 0] = self._base_shell_mu[ids]
        self.fixed_lag[ids] = -1
        self.last_near_ids = ids[:0]

        stage = self._stages[self.stage_idx]
        probs_tuple = PLAY_BUCKET_PROBS if self._play else stage.bucket_probs
        probs = torch.tensor(probs_tuple, dtype=torch.float32, device=env.device)
        buckets = torch.multinomial(probs, num_samples=int(ids.numel()), replacement=True)
        self.bucket[ids] = buckets

        for b_idx in range(len(BUCKET_NAMES)):
            self.bucket_counts[b_idx] += (buckets == b_idx).sum()

        self._write_standing(env, ids[buckets == BUCKET_STANDING], stage.shell_friction_dr)
        self._write_sitting_crouch(env, ids[buckets == BUCKET_SITTING_CROUCH], stage.shell_friction_dr)
        self._write_prone_full(env, ids[buckets == BUCKET_PRONE_FULL], stage.shell_friction_dr)
        self._write_side_support(env, ids[buckets == BUCKET_SIDE_SUPPORT], stage.shell_friction_dr)
        self._write_supine_wide(
            env, ids[buckets == BUCKET_SUPINE_WIDE], stage.wide_supine_min_deg, stage.shell_friction_dr
        )
        self._write_supine_near(
            env, ids[buckets == BUCKET_SUPINE_NEAR], stage.near_small_prob, stage.shell_friction_dr
        )

        # 刷新全部语义标志，供奖励、越尾、俯卧冲击、推扰隔离与性能门控进度器读取。
        _, down_left, _ = body_axes(env.sim.data.qpos[ids, 3:7])
        self.is_fall_start[ids] = buckets >= BUCKET_PRONE_FULL
        self.is_prone_start[ids] = buckets == BUCKET_PRONE_FULL
        self.is_supine_or_side[ids] = buckets >= BUCKET_SIDE_SUPPORT
        self.is_near_midline[ids] = buckets == BUCKET_SUPINE_NEAR
        side_sign = torch.where(
            self.is_supine_or_side[ids] & (down_left.abs() >= INITIAL_SIDE_SIN),
            down_left.sign(),
            torch.zeros_like(down_left),
        )
        self.initial_side_sign[ids] = side_sign

        # 在新回合起跑前结算这些环境上一回合的成绩，并登记本回合起点类别。
        progress = getattr(env, "stand_com_progress", None)
        if progress is not None:
            progress.on_reset(ids, buckets, side_sign)


class StandComMotorBoundary(RecorderTerm):
    """在 mjlab 复位流程末尾重填近中线桶的 HOME 延迟队列。"""

    def record_post_reset(self, env_ids) -> None:
        del env_ids
        if hasattr(self._env, "stand_com_reset"):
            self._env.stand_com_reset.restore_near_motor_history()


def bucket_share_metric(env, bucket_id: int) -> torch.Tensor:
    """记录每类起姿桶的采样占比，便于核对阶段切换。"""
    return (env.stand_com_reset.bucket == bucket_id).float()
