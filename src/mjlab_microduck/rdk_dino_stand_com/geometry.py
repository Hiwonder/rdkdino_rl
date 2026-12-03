"""RDK_Dino 综合从零起身配方的自包含几何、姿态四元数与 Warp 无穿地贴地投影。

注意 CUDA Graph 兼容性：遵循 GroundedReset 已在 4090 验证的 `with wp.ScopedDevice(env.device):`
默认 Warp 流捕获模式，不在 PyTorch 遗留空流上启动图捕获。
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch
import warp as wp
from mujoco_warp._src import math as warp_math
from mujoco_warp._src.smooth import _kinematics_branch
from scipy.spatial import ConvexHull

from mjlab_microduck.rdk_dino.robot.rdk_dino_contact import (
    GROUND_CONTACT_GEOMS,
    GROUND_UPPER_FOOT_GEOMS,
)

# 14 路主动舵机左右镜像表（0-4 左腿，5-8 头颈，9-13 右腿）。
JOINT_MIRROR_PERM: tuple[int, ...] = (9, 10, 11, 12, 13, 5, 6, 7, 8, 0, 1, 2, 3, 4)
JOINT_MIRROR_SIGN: tuple[float, ...] = (
    -1.0, -1.0, -1.0, -1.0, -1.0,
    1.0, 1.0, -1.0, -1.0,
    -1.0, -1.0, -1.0, -1.0, -1.0,
)


def body_axes(quaternion: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """从浮动根四元数 (w, x, y, z) 直接解算机身方向投影。

    返回：
    - back_up: 机体 +X 前向轴在世界 +Z 的投影（仰卧 > 0，俯卧 < 0）
    - down_left: 世界向下在机体 +Y 左轴的投影（左侧低 > 0，右侧低 < 0，与 projected_gravity_b[:, 1] 同号）
    - up: 机体 +Z 轴在世界 +Z 的投影（直立接近 +1）
    """
    w, x, y, z = quaternion.unbind(-1)
    back_up = 2.0 * (x * z - w * y)
    down_left = -2.0 * (y * z + w * x)
    up = 1.0 - 2.0 * (x.square() + y.square())
    return back_up, down_left, up


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """批量 wxyz 四元数乘法。"""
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


def yaw_quat(yaw_rad: torch.Tensor) -> torch.Tensor:
    """绕世界 +Z 轴的航向四元数，左乘后保持所有重力投影不变。"""
    half = 0.5 * yaw_rad
    zeros = torch.zeros_like(half)
    return torch.stack((half.cos(), zeros, zeros, half.sin()), dim=-1)


def supine_quat(
    angle_deg: torch.Tensor,
    pitch_deg: torch.Tensor,
    yaw_rad: torch.Tensor | None = None,
) -> torch.Tensor:
    """按独立验收工装同一顺序构造仰卧四元数（正 angle_deg 使左侧低 down_left > 0）。"""
    roll_half = torch.deg2rad(angle_deg) * 0.5
    pitch_half = torch.deg2rad(pitch_deg) * 0.5
    c = roll_half.cos() * math.sqrt(0.5)
    s = roll_half.sin() * math.sqrt(0.5)
    cp, sp = pitch_half.cos(), pitch_half.sin()
    base = torch.stack((c * (cp + sp), s * (sp - cp), c * (sp - cp), s * (cp + sp)), dim=-1)
    quat = base if yaw_rad is None else quat_mul(yaw_quat(yaw_rad), base)
    return quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def prone_quat(roll_deg: torch.Tensor, yaw_rad: torch.Tensor) -> torch.Tensor:
    """构造带纵轴侧转的俯卧四元数（正负严格左右镜像，roll=0 为正俯卧）。"""
    half = torch.deg2rad(roll_deg) * 0.5
    c = half.cos() * math.sqrt(0.5)
    s = half.sin() * math.sqrt(0.5)
    cy, sy = (0.5 * yaw_rad).cos(), (0.5 * yaw_rad).sin()
    quat = torch.stack(
        (cy * c - sy * s, cy * s - sy * c, cy * c + sy * s, cy * s + sy * c),
        dim=-1,
    )
    return quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def upright_tilt_quat(
    roll_rad: torch.Tensor,
    pitch_rad: torch.Tensor,
    yaw_rad: torch.Tensor,
) -> torch.Tensor:
    """按 yaw * pitch * roll 顺序生成站姿/坐姿倾角扰动四元数。"""
    cr, sr = (0.5 * roll_rad).cos(), (0.5 * roll_rad).sin()
    cp, sp = (0.5 * pitch_rad).cos(), (0.5 * pitch_rad).sin()
    cy, sy = (0.5 * yaw_rad).cos(), (0.5 * yaw_rad).sin()
    return torch.stack(
        (
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ),
        dim=-1,
    )


def mirror_joint_delta(delta: torch.Tensor) -> torch.Tensor:
    """对相对 HOME 的 14 维关节增量做左右镜像。"""
    perm = torch.tensor(JOINT_MIRROR_PERM, dtype=torch.long, device=delta.device)
    sign = torch.tensor(JOINT_MIRROR_SIGN, dtype=delta.dtype, device=delta.device)
    return delta.index_select(-1, perm) * sign


def _quat2mat_np(quat: np.ndarray) -> np.ndarray:
    mat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, np.asarray(quat, dtype=np.float64))
    return mat.reshape(3, 3)


def compute_collision_sole_normals(model: mujoco.MjModel) -> np.ndarray:
    """从当前 70.stp 碰撞模型拟合左右足底平面法向（以脚部 site 坐标系表达）。"""
    normals = []
    for side in ("left", "right"):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_foot")
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_foot_collision")
        if sid < 0 or gid < 0:
            raise ValueError(f"模型缺少 {side}_foot site 或 {side}_foot_collision 碰撞几何")
        if model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError(f"{side}_foot_collision 必须是网格凸包几何")
        if model.geom_bodyid[gid] != model.site_bodyid[sid]:
            raise ValueError(f"{side}_foot site 与脚底碰撞网格不在同一刚体上")
        mid = int(model.geom_dataid[gid])
        v0, nv = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        verts = model.mesh_vert[v0 : v0 + nv].astype(np.float64)
        in_body = verts @ _quat2mat_np(model.geom_quat[gid]).T + model.geom_pos[gid]
        in_site = (in_body - model.site_pos[sid]) @ _quat2mat_np(model.site_quat[sid])
        lo, hi = in_site.min(axis=0), in_site.max(axis=0)
        center, span = 0.5 * (lo + hi), hi - lo
        xy = np.array(
            [
                (center[0] + x * span[0], center[1] + y * span[1])
                for x in np.linspace(-0.2, 0.2, 5)
                for y in np.linspace(-0.2, 0.2, 5)
            ]
        )
        hull = ConvexHull(np.unique(in_site, axis=0))
        planes = hull.equations[hull.equations[:, 2] < -1e-10]
        lower = -(xy @ planes[:, :2].T + planes[:, 3]) / planes[:, 2]
        z = lower.max(axis=1)
        if not np.isfinite(z).all():
            raise ValueError(f"{side} 脚底中心凸包采样出现非有限高度")
        design = np.column_stack((xy, np.ones(len(xy))))
        plane = np.linalg.lstsq(design, z, rcond=None)[0]
        residual = float(np.abs(design @ plane - z).max())
        if residual > 1e-4:
            raise ValueError(f"{side} 脚底碰撞凸包底面平面残差过大: {residual * 1000:.3f} mm")
        normal = np.array([-plane[0], -plane[1], 1.0], dtype=np.float64)
        normal /= np.linalg.norm(normal)
        normals.append(normal)
    return np.asarray(normals, dtype=np.float32)


def validate_ground_supports(model: mujoco.MjModel, indices: tuple[int, ...]) -> None:
    """核对全部接地碰撞几何与当前 RDK_Dino 地面接触配置一致。"""
    expected = set(GROUND_CONTACT_GEOMS.values()) | set(GROUND_UPPER_FOOT_GEOMS)
    actual = {model.geom(index).name.removeprefix("robot/") for index in indices}
    if actual != expected:
        raise ValueError(
            "接地碰撞几何与当前 RDK_Dino 地面配置不一致: "
            f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
        )


def extract_support_hull_vertices(
    model: mujoco.MjModel, geom_ids: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """抽取所有可碰地网格的凸包顶点用于快速精确求最低支撑点。"""
    vertices, indices = [], []
    for index in geom_ids:
        if not (model.geom_contype[index] & 1 or model.geom_conaffinity[index] & 1):
            continue
        if model.geom_type[index] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError("贴地凸包投影要求全部接地机器人部件均为网格几何")
        mesh = model.mesh(int(model.geom_dataid[index]))
        start, count = int(mesh.vertadr[0]), int(mesh.vertnum[0])
        points = model.mesh_vert[start : start + count]
        points = points[ConvexHull(points).vertices]
        vertices.append(points)
        indices.extend([index] * len(points))
    if not vertices:
        raise ValueError("未找到任何可与地面接触的机器人碰撞网格")
    return np.concatenate(vertices), np.asarray(indices)


@wp.kernel
def _prepare_selected(
    ids: wp.array(dtype=wp.int64),
    source_qpos: wp.array2d(dtype=float),
    selected_qpos: wp.array2d(dtype=float),
    home_joints: wp.array(dtype=float),
    at_home: wp.array(dtype=int),
    bottom: wp.array(dtype=float),
):
    selected, position = wp.tid()
    selected_qpos[selected, position] = source_qpos[ids[selected], position]
    if position == 0:
        bottom[selected] = 1.0e10
        matches = int(1)
        for joint in range(home_joints.shape[0]):
            if source_qpos[ids[selected], joint + 7] != home_joints[joint]:
                matches = 0
        at_home[selected] = matches


@wp.kernel
def _support_bottom(
    vertices: wp.array(dtype=wp.vec3),
    home_vertices: wp.array(dtype=wp.vec3),
    home_chunks: int,
    chunk_starts: wp.array(dtype=int),
    chunk_ends: wp.array(dtype=int),
    chunk_geoms: wp.array(dtype=int),
    geom_bodyid: wp.array(dtype=int),
    geom_pos: wp.array2d(dtype=wp.vec3),
    geom_quat: wp.array2d(dtype=wp.quat),
    body_xpos: wp.array2d(dtype=wp.vec3),
    body_xquat: wp.array2d(dtype=wp.quat),
    qpos: wp.array2d(dtype=float),
    at_home: wp.array(dtype=int),
    bottom: wp.array(dtype=float),
):
    selected, chunk = wp.tid()
    if at_home[selected] != 0:
        if chunk >= home_chunks:
            return
        rotation = wp.normalize(
            wp.quat(qpos[selected, 3], qpos[selected, 4], qpos[selected, 5], qpos[selected, 6])
        )
        up = warp_math.rot_vec_quat(wp.vec3(0.0, 0.0, 1.0), warp_math.quat_inv(rotation))
        lowest = float(1.0e10)
        for index in range(chunk * 32, wp.min((chunk + 1) * 32, home_vertices.shape[0])):
            lowest = wp.min(lowest, wp.dot(up, home_vertices[index]))
        wp.atomic_min(bottom, selected, lowest + qpos[selected, 2])
        return
    geom = chunk_geoms[chunk]
    body = geom_bodyid[geom]
    body_quat = body_xquat[selected, body]
    rotation = warp_math.mul_quat(body_quat, geom_quat[0, geom])
    up = warp_math.rot_vec_quat(wp.vec3(0.0, 0.0, 1.0), warp_math.quat_inv(rotation))
    origin = body_xpos[selected, body] + warp_math.rot_vec_quat(geom_pos[0, geom], body_quat)
    lowest = float(1.0e10)
    for index in range(chunk_starts[chunk], chunk_ends[chunk]):
        lowest = wp.min(lowest, wp.dot(up, vertices[index]))
    wp.atomic_min(bottom, selected, lowest + origin[2])


@wp.kernel
def _place_on_floor(
    ids: wp.array(dtype=wp.int64),
    bottom: wp.array(dtype=float),
    origins: wp.array(dtype=wp.vec3),
    lift_only: int,
    clearance_m: float,
    qpos: wp.array2d(dtype=float),
):
    selected = wp.tid()
    world = ids[selected]
    floor = origins[world][2]
    target = floor + clearance_m
    if lift_only != 0:
        if bottom[selected] < target:
            qpos[world, 2] += target - bottom[selected]
    else:
        qpos[world, 2] += target - bottom[selected]


class ConvexGroundProjector:
    """基于 Warp 批量运动学的无穿透精确贴地投影器（兼容 CUDA Graph 与 CPU）。"""

    def __init__(self, env) -> None:
        robot = env.scene["robot"]
        model_cpu = env.sim.mj_model
        vertices, geom_ids = extract_support_hull_vertices(
            model_cpu, robot.indexing.geom_ids.cpu().tolist()
        )
        indices = tuple(sorted(set(geom_ids.tolist())))
        validate_ground_supports(model_cpu, indices)
        addresses = robot.indexing.joint_q_adr.cpu().numpy()
        if model_cpu.nq != 21 or set(addresses.tolist()) != set(range(7, 21)):
            raise ValueError("贴地投影要求公版 7 维浮动根 + 14 维主动关节布局")

        reference = mujoco.MjData(model_cpu)
        reference.qpos[:7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        reference.qpos[addresses] = robot.data.default_joint_pos[0].cpu().numpy()
        mujoco.mj_fwdPosition(model_cpu, reference)
        home_points = np.concatenate(
            [
                vertices[geom_ids == index] @ reference.geom_xmat[index].reshape(3, 3).T
                + reference.geom_xpos[index]
                for index in indices
            ]
        )
        home_vertices = home_points[ConvexHull(home_points).vertices].astype(np.float32)

        chunks = []
        for index in indices:
            positions = np.flatnonzero(geom_ids == index)
            if positions[-1] - positions[0] + 1 != len(positions):
                raise ValueError("支撑凸包顶点必须按碰撞几何连续分组")
            for start in range(int(positions[0]), int(positions[-1]) + 1, 32):
                chunks.append((start, min(start + 32, int(positions[-1]) + 1), index))

        device = wp.get_device(env.device)
        self._vertices = wp.array(vertices, dtype=wp.vec3, device=device)
        self._home_vertices = wp.array(home_vertices, dtype=wp.vec3, device=device)
        self._home_joints = wp.array(
            reference.qpos[7:].astype(np.float32), dtype=float, device=device
        )
        self._at_home = wp.empty(env.num_envs, dtype=int, device=device)
        self._home_chunk_count = (len(home_vertices) + 31) // 32
        self._starts = wp.array([item[0] for item in chunks], dtype=int, device=device)
        self._ends = wp.array([item[1] for item in chunks], dtype=int, device=device)
        self._geoms = wp.array([item[2] for item in chunks], dtype=int, device=device)
        self._bottom = wp.empty(env.num_envs, dtype=float, device=device)
        self._origins = wp.from_torch(env.scene.env_origins, dtype=wp.vec3)
        self._chunk_count = len(chunks)

        wp_model = env.sim.wp_model
        fixed_fields = ("qpos0", "body_pos", "body_quat", "jnt_pos", "jnt_axis", "geom_pos", "geom_quat")
        if any(getattr(wp_model, name).shape[0] != 1 for name in fixed_fields) or wp_model.nmocap:
            raise ValueError("批量贴地投影要求各并行环境共享固定几何尺寸")

        self._qpos = wp.empty((env.num_envs, wp_model.nq), dtype=float, device=device)
        self._xpos = wp.zeros((env.num_envs, wp_model.nbody), dtype=wp.vec3, device=device)
        self._xquat = wp.zeros((env.num_envs, wp_model.nbody), dtype=wp.quat, device=device)
        self._xanchor = wp.empty((env.num_envs, wp_model.njnt), dtype=wp.vec3, device=device)
        self._xaxis = wp.empty((env.num_envs, wp_model.njnt), dtype=wp.vec3, device=device)
        self._selected_tensor = torch.empty(env.num_envs, dtype=torch.long, device=env.device)
        self._selected = wp.from_torch(self._selected_tensor, dtype=wp.int64)
        self._graphs: dict[tuple[int, int], wp.Graph] = {}

    def _run_kernels(self, env, selected: wp.array, count: int, lift_only: int, clearance_m: float) -> None:
        model, data = env.sim.wp_model, env.sim.wp_data
        wp.launch(
            _prepare_selected,
            dim=(count, model.nq),
            inputs=[selected, data.qpos, self._qpos, self._home_joints, self._at_home, self._bottom],
        )
        wp.launch(
            _kinematics_branch,
            dim=(count, model.nbranch),
            inputs=[
                model.qpos0, model.body_parentid, model.body_mocapid,
                model.body_jntnum, model.body_jntadr, model.body_pos, model.body_quat,
                model.jnt_type, model.jnt_qposadr, model.jnt_pos, model.jnt_axis,
                model.body_branches, model.body_branch_start, self._qpos,
                data.mocap_pos, data.mocap_quat,
            ],
            outputs=[self._xpos, self._xquat, self._xanchor, self._xaxis],
        )
        wp.launch(
            _support_bottom,
            dim=(count, self._chunk_count),
            inputs=[
                self._vertices, self._home_vertices, self._home_chunk_count,
                self._starts, self._ends, self._geoms,
                model.geom_bodyid, model.geom_pos, model.geom_quat,
                self._xpos, self._xquat, self._qpos, self._at_home, self._bottom,
            ],
        )
        wp.launch(
            _place_on_floor,
            dim=count,
            inputs=[selected, self._bottom, self._origins, lift_only, clearance_m, data.qpos],
        )

    def project(
        self,
        env,
        env_ids: torch.Tensor,
        *,
        lift_only: bool = False,
        clearance_m: float = 1e-6,
    ) -> None:
        """将选中环境按当前姿态精确贴地（或仅抬离穿地），沿用 Warp 默认流确保 CUDA Graph 安全。"""
        if env_ids.numel() == 0:
            return
        ids = env_ids.to(device=env.device, dtype=torch.long).contiguous()
        count = int(ids.numel())
        mode = 1 if lift_only else 0
        with wp.ScopedDevice(env.device):
            if env.sim.use_cuda_graph and clearance_m == 1e-6:
                self._selected_tensor[:count].copy_(ids)
                key = (count, mode)
                if key not in self._graphs:
                    self._run_kernels(env, self._selected, count, mode, clearance_m)
                    with wp.ScopedCapture() as capture:
                        self._run_kernels(env, self._selected, count, mode, clearance_m)
                    self._graphs[key] = capture.graph
                wp.capture_launch(self._graphs[key])
            else:
                self._run_kernels(env, wp.from_torch(ids, dtype=wp.int64), count, mode, clearance_m)
