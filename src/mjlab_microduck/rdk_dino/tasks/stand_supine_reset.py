"""RDK_Dino 仰卧专项起身的多盆地起姿采样与贴地重置。

RDK_Dino 带有较长的后躯干尾壳（trunk_shell_*_rear），向后跌倒时存在两个典型稳态：
  1. 倚尾半仰盆（pitch ≈ -58°，尾尖与双脚跟撑地）；
  2. 真仰卧 / 侧后仰盆（pitch ≈ -100° ~ -125°，尾壳、头后部与腿护罩撑地）。
而固定 -90° 仅落在横向支承约 5.9 mm 的刀刃临界位置。本模块扩展仰卧俯仰角、
双侧对称滚角（加大 |roll| ≤ 20° 正仰卧密度）与仰卧初始关节扰动，并复用
GroundedReset 的 Warp 网格凸包投影消除首帧穿地。
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Optional

import numpy as np
import torch
from mjlab.entity import Entity
from mjlab.managers import SceneEntityCfg
from mjlab_microduck.tasks.mdp import _env_origin_z, _servo_joint_ids

from .stand_ground_reset import GroundedReset

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _yaw_pitch_quaternion(yaw: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
    """Compute q_yaw(yaw) ⊗ q_y(pitch) in [w, x, y, z] order."""
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)
    cp = torch.cos(pitch * 0.5)
    sp = torch.sin(pitch * 0.5)
    return torch.stack([cy * cp, -sy * sp, cy * sp, sy * cp], dim=1)


def _apply_body_z_roll(quat: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Right-multiply a body-frame rotation about trunk +z (the robot's spine)."""
    ct = torch.cos(theta * 0.5)
    st = torch.sin(theta * 0.5)
    w, x, y, z = quat.unbind(-1)
    return torch.stack(
        [
            w * ct - z * st,
            x * ct + y * st,
            y * ct - x * st,
            w * st + z * ct,
        ],
        dim=1,
    )


def _clamp_servo_positions(
    env,
    env_ids: torch.Tensor,
    asset: Entity,
    servo_ids: list[int],
    margin_rad: float,
) -> None:
    """Clamp sampled servo joint angles strictly inside mechanical limits."""
    if len(env_ids) == 0:
        return
    cols = torch.tensor([7 + j for j in servo_ids], device=env.device, dtype=torch.long)
    idx = torch.tensor(servo_ids, device=env.device, dtype=torch.long)
    limits = asset.data.joint_pos_limits[env_ids.unsqueeze(1).long(), idx.unsqueeze(0)]
    low = limits[..., 0] + margin_rad
    high = limits[..., 1] - margin_rad
    # Fall back to midpoint if a narrow joint has width < 2 * margin_rad.
    mid = 0.5 * (limits[..., 0] + limits[..., 1])
    low = torch.minimum(low, mid)
    high = torch.maximum(high, mid)
    current = env.sim.data.qpos[env_ids.unsqueeze(1).long(), cols.unsqueeze(0)]
    env.sim.data.qpos[env_ids.unsqueeze(1).long(), cols.unsqueeze(0)] = torch.clamp(
        current, low, high
    )


def _resolve_joint_noise_std(
    std: float | Sequence[float],
    num_joints: int,
    device,
) -> torch.Tensor | None:
    """将标量或按舵机顺序排列的噪声标准差转换为可广播张量；全零返回 None。"""
    if isinstance(std, Sequence):
        if len(std) != num_joints:
            raise ValueError(f"Expected {num_joints} per-joint noise stds, got {len(std)}")
        tensor = torch.tensor(std, device=device, dtype=torch.float32)
        if not torch.isfinite(tensor).all() or (tensor < 0.0).any():
            raise ValueError("Per-joint noise stds must be finite and non-negative")
        return tensor.unsqueeze(0) if float(tensor.max()) > 0.0 else None
    val = float(std)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Joint noise std must be finite and non-negative, got {std!r}")
    if val == 0.0:
        return None
    return torch.full((1, num_joints), val, device=device, dtype=torch.float32)


DEFAULT_SUPINE_JOINT_NOISE_STD: tuple[float, ...] = (
    0.08, 0.06, 0.15, 0.15, 0.15,  # left leg: hip_yaw, hip_roll, hip_pitch, knee, ankle
    0.15, 0.15, 0.15, 0.10,        # neck_pitch, head_pitch, head_yaw, head_roll
    0.08, 0.06, 0.15, 0.15, 0.15,  # right leg: hip_yaw, hip_roll, hip_pitch, knee, ankle
)


def set_rdk_dino_supine_ground_state(
    env,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    face_down_prob: float = 0.20,
    face_up_prob: float = 0.50,
    sitting_prob: float = 0.15,
    standing_prob: float = 0.15,
    prone_z_min: float = 0.05,
    prone_z_max: float = 0.09,
    sitting_z_min: float = 0.055,
    sitting_z_max: float = 0.085,
    standing_z_min: float = 0.110,
    standing_z_max: float = 0.120,
    sitting_joint_overrides: Optional[dict[int, float]] = None,
    sitting_joint_noise_std: float | Sequence[float] = 0.08,
    sitting_tilt_max: float = math.radians(8.0),
    # Supine multi-basin pitch mixture (radians, negative = backward fall).
    supine_deep_pitch_range: tuple[float, float] = (math.radians(-125.0), math.radians(-95.0)),
    supine_mid_pitch_range: tuple[float, float] = (math.radians(-95.0), math.radians(-80.0)),
    supine_reclined_pitch_range: tuple[float, float] = (math.radians(-80.0), math.radians(-55.0)),
    supine_deep_prob: float = 0.55,
    supine_mid_prob: float = 0.25,
    supine_reclined_prob: float = 0.20,
    # Bilateral roll mixture about body +z (spine): dense dead-center band + partial-to-side reverse curriculum.
    face_up_flat_roll_max: float = math.radians(20.0),
    face_up_roll_max: float = math.radians(90.0),
    face_up_flat_roll_prob: float = 0.45,
    # Per-joint perturbation on supine starts (keeps hip_roll inside foot-clearance margin).
    face_up_joint_noise_std: float | Sequence[float] = DEFAULT_SUPINE_JOINT_NOISE_STD,
    joint_limit_margin_rad: float = 0.03,
) -> None:
    """Reset to standing, sitting, exact face-down (+90°), or multi-basin supine."""
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device, dtype=torch.long)
    num = len(env_ids)

    total = face_down_prob + face_up_prob + sitting_prob + standing_prob
    if total <= 0.0:
        raise ValueError("Ground state probabilities must sum to a positive value")
    p_fd = face_down_prob / total
    p_fu = (face_down_prob + face_up_prob) / total
    p_sit = (face_down_prob + face_up_prob + sitting_prob) / total

    yaw = torch.rand(num, device=env.device) * (2.0 * np.pi) - np.pi
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)

    # Exact +90° pitch for face-down so ProneRecoveryScope.initial_prone stays aligned.
    face_down = _yaw_pitch_quaternion(yaw, torch.full((num,), 0.5 * math.pi, device=env.device))

    # Multi-basin supine pitch sampling.
    pitch_total = supine_deep_prob + supine_mid_prob + supine_reclined_prob
    if pitch_total <= 0.0:
        raise ValueError("Supine pitch basin probabilities must sum to a positive value")
    q_deep = supine_deep_prob / pitch_total
    q_mid = (supine_deep_prob + supine_mid_prob) / pitch_total
    u_pitch = torch.rand(num, device=env.device)
    u_val = torch.rand(num, device=env.device)

    p_deep = u_val * (supine_deep_pitch_range[1] - supine_deep_pitch_range[0]) + supine_deep_pitch_range[0]
    p_mid = u_val * (supine_mid_pitch_range[1] - supine_mid_pitch_range[0]) + supine_mid_pitch_range[0]
    p_recl = u_val * (supine_reclined_pitch_range[1] - supine_reclined_pitch_range[0]) + supine_reclined_pitch_range[0]
    supine_pitch = torch.where(
        u_pitch < q_deep, p_deep, torch.where(u_pitch < q_mid, p_mid, p_recl)
    )
    face_up = _yaw_pitch_quaternion(yaw, supine_pitch)

    # Bilateral roll sampling around spine (+z): flat dead-center band + partial-to-side reverse curriculum.
    if face_up_roll_max > 0.0:
        flat_max = min(max(face_up_flat_roll_max, 0.0), face_up_roll_max)
        u_band = torch.rand(num, device=env.device)
        sign = torch.where(
            torch.rand(num, device=env.device) < 0.5,
            -torch.ones(num, device=env.device),
            torch.ones(num, device=env.device),
        )
        mag_flat = torch.rand(num, device=env.device) * flat_max
        mag_wide = torch.rand(num, device=env.device) * (face_up_roll_max - flat_max) + flat_max
        theta = sign * torch.where(u_band < face_up_flat_roll_prob, mag_flat, mag_wide)
        face_up = _apply_body_z_roll(face_up, theta)

    # Upright orientation for sitting / standing.
    if sitting_tilt_max > 0.0:
        pitch = (torch.rand(num, device=env.device) * 2.0 - 1.0) * sitting_tilt_max
        roll = (torch.rand(num, device=env.device) * 2.0 - 1.0) * sitting_tilt_max
        cp = torch.cos(pitch * 0.5)
        sp = torch.sin(pitch * 0.5)
        cr = torch.cos(roll * 0.5)
        sr = torch.sin(roll * 0.5)
        sitting = torch.stack(
            [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ],
            dim=1,
        )
    else:
        sitting = torch.stack([cy, torch.zeros_like(cy), torch.zeros_like(cy), sy], dim=1)

    u = torch.rand(num, device=env.device)
    is_fd = u < p_fd
    is_fu = (u >= p_fd) & (u < p_fu)
    is_sit = (u >= p_fu) & (u < p_sit)
    is_stand = u >= p_sit

    new_quat = face_down.clone()
    new_quat[is_fu] = face_up[is_fu]
    new_quat[is_sit] = sitting[is_sit]
    new_quat[is_stand] = sitting[is_stand]

    z_prone = torch.rand(num, device=env.device) * (prone_z_max - prone_z_min) + prone_z_min
    z_sit = torch.rand(num, device=env.device) * (sitting_z_max - sitting_z_min) + sitting_z_min
    z_stand = torch.rand(num, device=env.device) * (standing_z_max - standing_z_min) + standing_z_min
    new_z = torch.where(is_sit, z_sit, torch.where(is_stand, z_stand, z_prone))

    env.sim.data.qpos[env_ids, 2] = new_z + _env_origin_z(env, env_ids)
    env.sim.data.qpos[env_ids, 3:7] = new_quat
    env.sim.data.qvel[env_ids, :6] = 0.0

    asset: Entity = env.scene[asset_cfg.name]
    servo_ids = _servo_joint_ids(env, asset)
    cols = torch.tensor([7 + j for j in servo_ids], device=env.device, dtype=torch.long)

    # Sitting bucket overrides + bounded Gaussian noise.
    sit_env_ids = env_ids[is_sit]
    if sitting_joint_overrides and len(sit_env_ids) > 0:
        for jnt_idx, angle in sitting_joint_overrides.items():
            env.sim.data.qpos[sit_env_ids, 7 + servo_ids[jnt_idx]] = angle
    sit_std = _resolve_joint_noise_std(sitting_joint_noise_std, len(cols), env.device)
    if sit_std is not None and len(sit_env_ids) > 0:
        noise = torch.randn(len(sit_env_ids), len(cols), device=env.device) * sit_std
        env.sim.data.qpos[sit_env_ids.unsqueeze(1), cols.unsqueeze(0)] += noise
        _clamp_servo_positions(env, sit_env_ids, asset, servo_ids, joint_limit_margin_rad)

    # Supine bucket joint perturbation (clamped safely inside mechanical limits).
    fu_env_ids = env_ids[is_fu]
    fu_std = _resolve_joint_noise_std(face_up_joint_noise_std, len(cols), env.device)
    if fu_std is not None and len(fu_env_ids) > 0:
        noise = torch.randn(len(fu_env_ids), len(cols), device=env.device) * fu_std
        env.sim.data.qpos[fu_env_ids.unsqueeze(1), cols.unsqueeze(0)] += noise
        _clamp_servo_positions(env, fu_env_ids, asset, servo_ids, joint_limit_margin_rad)


class SupineGroundedReset(GroundedReset):
    """RDK_Dino 仰卧专项贴地重置：多盆地仰卧采样 + Warp 网格最低点防穿地。"""

    def _sample_state(self, env, env_ids, **params):
        set_rdk_dino_supine_ground_state(env, env_ids, **params)
