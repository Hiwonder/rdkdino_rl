"""RDK_Dino 综合从零起身配方的奖励、清洁双足支撑、宽背向软越尾、硬件保护与推扰隔离。

所有惩罚项均返回非负费用率并配负权重（自取负的共享模板项仍配正权重），确保
Episode_Reward/<penalty> 恒 <= 0。核心组成：
1. 站立主干外层包装（upright_leg_home、目标角超限、头/躯干完整完成度）；
2. 光滑门控的纯双足支撑清洁度（clean_stance_non_sole_contact、clean_stance_dual_sole）；
3. 宽背向双侧越尾软惩罚（BilateralTailPenalty，不早停）+ 只读 5 ms 严口径子步监控；
4. 基于 70.stp 凸包足底法向 <= 20° 的分期自主起身里程碑 + 低位反复回落/停滞费用；
5. 全角俯卧躯干冲击（-90°~+90°）与站稳后摔倒护头；
6. 倒地起姿在确认 0.5 s 干净双足站稳前 100% 屏蔽推扰，站稳后恢复双频抗推扰；
7. 仅 Stage 0 生效的站立冷启动跌倒提前终止（进入 Stage 1 后即永久关闭）。
"""

from __future__ import annotations

import math

import mujoco
import torch
from mjlab.entity import Entity
from mjlab.managers import SceneEntityCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from mjlab_microduck.rdk_dino.robot.rdk_dino_constants import RDK_DINO_HOME_BASE_HEIGHT
from mjlab_microduck.rdk_dino.robot.rdk_dino_contact import (
    BACK_HORN_GEOMS,
    FOOT_COLLISION_GEOMS,
    GROUND_CONTACT_GEOMS,
    GROUND_UPPER_FOOT_GEOMS,
    GUARD_SECTIONS,
    HAND_CONTACT_GEOMS,
    HEAD_GROUND_GEOMS,
    TRUNK_SHELL_GEOMS,
)
from mjlab_microduck.tasks.mdp import _NECK_JOINT_PATTERNS

from .actor import COMMIT_GATE_ORIGIN
from .geometry import body_axes, compute_collision_sole_normals
from .reset import INITIAL_SIDE_SIN, REAR_SUPPORT_GEOMS
from .stages import BUCKET_STANDING

FLOOR_LOAD_SENSOR = "stand_com_floor_loads"
REAR_SUBSTEP_SENSOR = "stand_com_rear_substep"
HEAD_CONTACT_SENSOR = "stand_com_head_contact"
BODY_CONTACT_SENSOR = "stand_com_body_presence"

SOLES: tuple[str, str] = ("left_foot_collision", "right_foot_collision")
# 新版 46 段脚部中，脚板/围边/脚趾距脚垫底仅 0.64–6.5 mm，正常微晃即可擦地；
# 真正对应旧版 +15.7 mm 崴脚侧翻触地的是离地 +17.9/+20.7 mm 的脚踝内外耳。
FOOT_EAR_GEOMS: tuple[str, ...] = tuple(
    f"rdk_{side}_foot_{ear}_collision"
    for side in ("left", "right")
    for ear in ("pos_ear", "neg_ear")
)
FOOT_BASE_GEOMS: tuple[str, ...] = tuple(
    name
    for side in ("left", "right")
    for name in FOOT_COLLISION_GEOMS[side]
    if name not in FOOT_EAR_GEOMS
)
HEAD_GEOMS: tuple[str, ...] = HEAD_GROUND_GEOMS
SIDE_GUARD_GEOMS: tuple[str, ...] = GUARD_SECTIONS["left"] + GUARD_SECTIONS["right"]
FALL_BODY_ROLES: tuple[str, ...] = (
    "trunk_base",
    "left_hip_roll",
    "right_hip_roll",
    "left_knee",
    "right_knee",
)
ALL_FLOOR_GEOMS: tuple[str, ...] = tuple(
    dict.fromkeys((*GROUND_CONTACT_GEOMS.values(), *GROUND_UPPER_FOOT_GEOMS))
)
HEAD_CONTACT_SLOTS = 8

# 支撑与验收同口径门槛（N、m、s、rad）。
SOLE_LOAD_N = 0.5
CLEAR_LOAD_N = 0.05
NON_SOLE_DEADZONE_N = 0.02
FLAT_COS = math.cos(math.radians(20.0))
LOW_TILT_COS = math.cos(math.radians(25.0))
STANCE_HEIGHT_MARGIN = 0.015
STANCE_VZ_MAX = 0.10

# 阶段 0 冷启动跌倒提前终止门槛（仅 Stage 0 开启，Stage 1 起关闭）。
BOOTSTRAP_FALL_TILT_RAD = math.radians(55.0)
BOOTSTRAP_FALL_MIN_HEIGHT = 0.075

# 里程碑能量分配（每回合每项至多支付一次，合计 1.00，防 jackpot 且保持足够梯度可见性）。
HANDOFF_BONUS = 0.35
STANCE_EARLY_BONUS = 0.40
STANCE_HOLD_BONUS = 0.25

# 低位反复回落与停滞惩罚参数。
RISE_UP = 0.15
RISE_M = 0.015
RETURN_UP = 0.05
RETURN_M = 0.005
STALL_GRACE_S = 0.60
REPEAT_FALLBACK_COST = 0.08
STALL_DWELL_RATE = 0.12
FALLBACK_EPISODE_CAP = 0.32

# 宽背向双侧越尾软约束参数（与 actor [+0.52°, +1.47°] 窄门控严格同口径对齐：
# <= +0.52° 锚定锁右、>= +1.5° 锁左，彻底杜绝 native 在 0° 附近内部反转与过渡带打架）。
TAIL_BACK_MIN = 0.20
TAIL_VOTE_SIN = math.sin(math.radians(1.5))
TAIL_SOFT_MARGIN = math.sin(math.radians(1.5))
TAIL_CONFIRM_MARGIN = math.sin(math.radians(2.5))
TAIL_FULL_DEPTH = math.sin(math.radians(20.0))
TAIL_ENTRY_COST = 0.40
TAIL_DEPTH_RATE = 2.0

# 侧卧/仰卧温和躯干冲击制动门槛（<=1.5 g 正常翻滚零惩罚，抑制高速弹射与重砸）。
SIDE_SUPINE_IMPACT_EXCESS_G_FLOOR = 1.5

# 站稳后护头常量。
HEAD_CLEAR_TIME_S = 0.04
HEAD_PEAK_EXPOSURE_S = 0.02
HEAD_TOUCH_EXPOSURE_S = 0.10
HEAD_STAND_CONFIRM_S = 0.10
HEAD_SETTLED_CONFIRM_S = 0.10

# 站稳后推扰恢复窗（允许迈步与瞬间反推制动）及站稳后被推倒重罚常量。
# 推扰与推倒惩罚采用固定起跑时钟解耦（不再与 0.5 s stance_confirmed 挂钩），彻底杜绝策略故意破坏站稳以躲避推扰。
PUSH_GRACE_S = 0.70
PUSH_FAST_GRACE_S = 0.40
PUSH_STANDING_DELAY_S = 0.30
PUSH_FALLEN_DELAY_S = 2.50
TOPPLE_UP_COS = math.cos(math.radians(40.0))
TOPPLE_ARM_UP_COS = math.cos(math.radians(35.0))
TOPPLE_HEIGHT_MARGIN = 0.035
TOPPLE_ENTRY_COST = 2.5
TOPPLE_HOLD_RATE = 1.0

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _push_grace_steps(env) -> torch.Tensor | None:
    return getattr(env, "stand_com_push_grace", None)


def _bump_push_grace(env, ids: torch.Tensor) -> None:
    grace = _push_grace_steps(env)
    if grace is None or ids.numel() == 0:
        return
    steps = max(1, math.ceil(PUSH_GRACE_S / float(env.step_dt) - 1e-8))
    grace[ids] = torch.maximum(grace[ids], torch.full_like(grace[ids], steps))


def _smoothstep(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """端点斜率为零的单调光滑阶跃，避免硬阈值门控诱发控制抖动。"""
    t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# 一、基础站立目标外层包装（与公版 RDK_Dino 站立口径完全一致）
# ---------------------------------------------------------------------------


def head_pose_error(
    env,
    command_name: str = "head_pose",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """计算相对 HOME 的四轴头部跟踪误差。"""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    if not hasattr(env, "_stand_com_neck_ids"):
        ids, _ = asset.find_joints_by_actuator_names(_NECK_JOINT_PATTERNS)
        env._stand_com_neck_ids = torch.tensor(ids, device=env.device, dtype=torch.long)
    neck_ids = env._stand_com_neck_ids
    actual = asset.data.joint_pos[:, neck_ids] - asset.data.default_joint_pos[:, neck_ids]
    return actual - cmd


def upright_leg_home(env, pose_func, pose_params) -> torch.Tensor:
    """倒地松绑腿部 HOME，接近直立时按 clamp(-g_z, 0, 1)^2 恢复；推后迈步窗内减权放行迈步。"""
    upright = (-env.scene["robot"].data.projected_gravity_b[:, 2]).clamp(0.0, 1.0)
    scale = upright.square()
    grace = _push_grace_steps(env)
    if grace is not None:
        scale = torch.where(grace > 0, scale * 0.25, scale)
    return pose_func(env, **pose_params) * scale


def position_and_target_limits(
    env, position_func, position_params, margin_rad: float
) -> torch.Tensor:
    """在真实关节限位费用外追加线性+二次目标角超限费用（按裁剪前原始目标计费，防网络漂移饱和）。"""
    original = position_func(env, **position_params).clamp(0.0, 50.0)
    action_term = env.action_manager.get_term("joint_pos")
    ids = action_term.target_ids
    data = env.scene["robot"].data
    limits = data.joint_pos_limits[:, ids]
    # 当启用 FilteredJointPositionAction(clamp0) 时，data.joint_pos_target 已被裁剪到限位内；
    # 优先读取裁剪前目标 _previous_target（alpha=1.0 时即原始目标），防止策略输出漂移到死区深处。
    target = getattr(action_term, "_previous_target", None)
    if target is None:
        target = data.joint_pos_target[:, ids]
    excess = (
        (limits[..., 0] - margin_rad - target).clamp_min(0.0)
        + (target - limits[..., 1] - margin_rad).clamp_min(0.0)
    ).clamp(max=3.0)
    return (original + (excess + 2.0 * excess.square()).sum(dim=-1)).clamp(0.0, 60.0)


def clamped_action_rate_l2(
    env,
    rate_func,
    rate_params,
    max_cost: float = 100.0,
    fallen_scale: float = 1.0,
) -> torch.Tensor:
    """为 action_rate_l2 增加非侵入硬上限：倒地重心转移期按 fallen_scale 减权免税，强推首段恢复窗放宽。"""
    cost = rate_func(env, **rate_params).clamp(0.0, max_cost)
    if fallen_scale < 1.0 and env is not None and hasattr(env, "scene"):
        up = (-env.scene["robot"].data.projected_gravity_b[:, 2]).clamp(0.0, 1.0)
        upright_blend = _smoothstep(up, math.cos(math.radians(35.0)), math.cos(math.radians(15.0)))
        cost = cost * (float(fallen_scale) + (1.0 - float(fallen_scale)) * upright_blend)
    grace = _push_grace_steps(env)
    if grace is not None:
        fast_tail = max(1, math.ceil((PUSH_GRACE_S - PUSH_FAST_GRACE_S) / float(env.step_dt) - 1e-8))
        cost = torch.where(grace > fast_tail, cost * 0.35, cost)
    return cost


def complete_standing_goal(
    env, score_func, score_params, head_scale_rad: float
) -> torch.Tensor:
    """用最差头部轴误差调制站姿综合分，防止站直却低头骗分。"""
    error = head_pose_error(env)
    head_factor = 1.0 / (1.0 + (error / head_scale_rad).square().amax(dim=-1))
    return score_func(env, **score_params) * head_factor


def complete_body_goal(
    env, score_func, score_params, head_scale_rad: float
) -> torch.Tensor:
    """要求 z/roll/pitch 与头姿联合达标，避免折中解。"""
    if tuple(score_params["axis_weights"]) != (0.0, 0.0, 1.0, 1.0, 1.0, 0.0):
        raise ValueError("躯干联合完成度仅适用于 z/roll/pitch 跟踪契约")
    data = env.scene["robot"].data
    command = env.command_manager.get_command(score_params["command_name"])
    q = data.root_link_quat_w
    roll = torch.atan2(
        2.0 * (q[:, 0] * q[:, 1] + q[:, 2] * q[:, 3]),
        1.0 - 2.0 * (q[:, 1].square() + q[:, 2].square()),
    )
    pitch = torch.asin((2.0 * (q[:, 0] * q[:, 2] - q[:, 3] * q[:, 1])).clamp(-1.0, 1.0))
    height = data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    height_err = height - score_params["nominal_height"] - command[:, 2]
    body_err = (
        (height_err / score_params["z_std"]).square()
        + ((roll - command[:, 3]) / score_params["angle_std"]).square()
        + ((pitch - command[:, 4]) / score_params["angle_std"]).square()
    )
    head_err = (head_pose_error(env) / head_scale_rad).square().amax(dim=-1)
    return score_func(env, **score_params) / (1.0 + body_err + head_err)


# ---------------------------------------------------------------------------
# 二、统一接地力快照聚合器 + 光滑门控纯双足支撑清洁度
# ---------------------------------------------------------------------------


def _sensed_down_left(
    env,
    back_up: torch.Tensor,
    down_left: torch.Tensor,
    up: torch.Tensor,
    ids=None,
) -> torch.Tensor:
    """返回与 actor 观测第 4 维同口径的 IMU 侧向重力分量（左侧低 > 0，右侧低 < 0）。"""
    q_imu = getattr(env, "_imu_misalign_quat", None)
    if q_imu is None:
        return down_left
    q_sel = q_imu if ids is None else q_imu[ids]
    g_b = torch.stack((-back_up, down_left, -up), dim=-1)
    return quat_apply(q_sel, g_b)[:, 1]


class StandComGroundHub:
    """每控制步聚合一次全部接地几何的 4 子步平均竖直力，供所有奖励与指标共享同一物理快照。"""

    def __init__(self, env) -> None:
        self.env = env
        self.sensor = env.scene[FLOOR_LOAD_SENSOR]
        names = [
            s.primary_name.split("/")[-1]
            for s in self.sensor._slots
            if s.field_name == "force"
        ]
        if set(names) != set(ALL_FLOOR_GEOMS) or len(names) != len(ALL_FLOOR_GEOMS):
            raise ValueError("stand_com_floor_loads 接触槽与当前 70.stp 接地配置不一致")
        history = self.sensor.data.force_history
        if history is None or tuple(history.shape[1:]) != (len(names), env.cfg.decimation, 3):
            raise ValueError("stand_com_floor_loads 需要一个完整控制周期的三维力历史")
        self.sole_idx = [names.index(n) for n in SOLES]
        self.upper_foot_idx = [names.index(n) for n in FOOT_EAR_GEOMS]
        self.head_idx = [names.index(n) for n in HEAD_GEOMS]
        self.guard_idx = [names.index(n) for n in SIDE_GUARD_GEOMS]
        self.rear_idx = [names.index(n) for n in REAR_SUPPORT_GEOMS]
        self.non_sole_idx = [i for i, n in enumerate(names) if n not in set(FOOT_BASE_GEOMS)]
        compiled = env.cfg.scene.entities["robot"].spec_fn().compile()
        self._sole_normals = torch.tensor(
            compute_collision_sole_normals(compiled), dtype=torch.float32, device=env.device
        )
        self._foot_site_ids = [
            env.sim.mj_model.site(f"robot/{side}_foot").id for side in ("left", "right")
        ]
        self._tick: int | None = None
        self._cache: dict[str, torch.Tensor] | None = None

    def invalidate(self) -> None:
        self._tick = None
        self._cache = None

    def read(self, env) -> dict[str, torch.Tensor]:
        step = int(env.common_step_counter)
        if self._tick != step or self._cache is None:
            load = self.sensor.data.force_history[..., 2].abs().mean(dim=2)
            pose = env.sim.data.qpos
            back_up, down_left, up = body_axes(pose[:, 3:7])
            sensed_down_left = _sensed_down_left(env, back_up, down_left, up)
            height = pose[:, 2] - env.scene.env_origins[:, 2]
            vz = env.sim.data.qvel[:, 2]
            body_cmd_z = env.command_manager.get_command("body_pose")[:, 2].clamp(max=0.0)
            target_h = RDK_DINO_HOME_BASE_HEIGHT + body_cmd_z
            site_mat = env.sim.data.site_xmat[:, self._foot_site_ids].reshape(-1, 2, 3, 3)
            sole_cos = (site_mat[:, :, 2] * self._sole_normals).sum(dim=-1)
            soles = load[:, self.sole_idx]
            upper_foot_n = load[:, self.upper_foot_idx].sum(dim=1)
            head_n = load[:, self.head_idx].sum(dim=1)
            guard_n = load[:, self.guard_idx].sum(dim=1)
            rear_n = load[:, self.rear_idx].sum(dim=1)
            non_sole_n = load[:, self.non_sole_idx].sum(dim=1)
            clean_stance = (
                (soles > SOLE_LOAD_N).all(dim=1)
                & (sole_cos >= FLAT_COS).all(dim=1)
                & (non_sole_n < CLEAR_LOAD_N)
                & (up >= FLAT_COS)
                & (height >= target_h - STANCE_HEIGHT_MARGIN)
                & (vz.abs() <= STANCE_VZ_MAX)
            )
            self._cache = {
                "back_up": back_up,
                "down_left": down_left,
                "sensed_down_left": sensed_down_left,
                "up": up,
                "height": height,
                "target_h": target_h,
                "vz": vz,
                "sole_cos": sole_cos,
                "soles": soles,
                "upper_foot_n": upper_foot_n,
                "head_n": head_n,
                "guard_n": guard_n,
                "rear_n": rear_n,
                "non_sole_n": non_sole_n,
                "clean_stance": clean_stance,
            }
            self._tick = step
        return self._cache


def get_ground_hub(env) -> StandComGroundHub:
    hub = getattr(env, "stand_com_ground_hub", None)
    if hub is None:
        hub = StandComGroundHub(env)
        env.stand_com_ground_hub = hub
    return hub


def clean_stance_non_sole_contact(env) -> torch.Tensor:
    """接近直立或头支三脚架（h > target_h - 45mm）时惩罚非脚底蹭地，低位翻身门控严格为 0。"""
    snap = get_ground_hub(env).read(env)
    g_up = _smoothstep(snap["up"], math.cos(math.radians(35.0)), math.cos(math.radians(15.0)))
    g_h = _smoothstep(snap["height"] - snap["target_h"], -0.045, -0.015)
    excess = ((snap["non_sole_n"] - NON_SOLE_DEADZONE_N) / 2.0).clamp(0.0, 2.0)
    return (g_up * g_h) * excess


def clean_stance_dual_sole(env) -> torch.Tensor:
    """接近直立时奖励双脚底平踏独立承重且全部非脚底离地；推后恢复窗内允许单脚干净迈步得分 0.75。"""
    snap = get_ground_hub(env).read(env)
    g_up = _smoothstep(snap["up"], math.cos(math.radians(35.0)), math.cos(math.radians(15.0)))
    g_h = _smoothstep(snap["height"] - snap["target_h"], -0.045, -0.015)
    dual_sole = (snap["soles"] >= SOLE_LOAD_N).all(dim=1) & (snap["sole_cos"] >= FLAT_COS).all(dim=1)
    clean_body = snap["non_sole_n"] < CLEAR_LOAD_N
    score = (dual_sole & clean_body).float()
    grace = _push_grace_steps(env)
    if grace is not None:
        single_step = (snap["soles"] >= SOLE_LOAD_N).any(dim=1) & clean_body & (grace > 0)
        score = torch.maximum(score, single_step.float() * 0.75)
    return (g_up * g_h) * score


# ---------------------------------------------------------------------------
# 三、宽背向双侧越尾软惩罚（不早停）+ 只读 5 ms 严口径子步监控
# ---------------------------------------------------------------------------


class BilateralTailPenalty(ManagerTermBase):
    """宽背向双侧越尾软费用（返回非负费用率配负权重），覆盖 46 号侧壳盲区且不窒息探索。"""

    def __init__(self, cfg, env) -> None:
        del cfg
        super().__init__(env)
        dt = float(env.step_dt)
        self._dt = dt
        self._vote_debounce = max(1, math.ceil(0.04 / dt - 1e-8))
        self._cross_debounce = max(1, math.ceil(0.04 / dt - 1e-8))
        self._stable_steps = max(1, math.ceil(0.50 / dt - 1e-8))
        self._grace_steps = max(1, math.ceil(0.04 / dt - 1e-8))
        self._hub = get_ground_hub(env)

        n = env.num_envs
        dev = env.device
        self.active = torch.zeros(n, dtype=torch.bool, device=dev)
        self.side = torch.zeros(n, dtype=torch.float32, device=dev)
        self.small_start = torch.zeros(n, dtype=torch.bool, device=dev)
        self.age_steps = torch.zeros(n, dtype=torch.int32, device=dev)
        self.crossed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.vote = torch.zeros(n, dtype=torch.float32, device=dev)
        self.vote_steps = torch.zeros(n, dtype=torch.int32, device=dev)
        self.wrong_steps = torch.zeros(n, dtype=torch.int32, device=dev)
        self.stand_steps = torch.zeros(n, dtype=torch.int32, device=dev)
        env.stand_com_tail = self

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._hub.invalidate()
        reset = self._env.stand_com_reset
        back_up, down_left, up = body_axes(self._env.sim.data.qpos[ids, 3:7])
        sensed_dl = _sensed_down_left(self._env, back_up, down_left, up, ids)
        supine_or_side = reset.is_supine_or_side[ids]
        eligible = reset.is_fall_start[ids]
        # 与 actor.py [+0.52°, +1.47°] 门控完全同口径：
        # 仰/侧卧起姿 >= +1.5° 锁左 (+1)，<= +0.52°（含 0° 平仰卧与全部右倾）锚定锁右 (-1)；
        # 1° 过渡带与俯卧起姿（若意外翻进背撑区）留待首次明确偏向 >1.5° 后投票锁侧。
        locked_side = torch.where(
            sensed_dl >= INITIAL_SIDE_SIN,
            torch.ones_like(sensed_dl),
            torch.where(
                sensed_dl <= COMMIT_GATE_ORIGIN,
                -torch.ones_like(sensed_dl),
                torch.zeros_like(sensed_dl),
            ),
        )
        self.active[ids] = eligible
        self.side[ids] = torch.where(supine_or_side, locked_side, 0.0)
        self.small_start[ids] = supine_or_side & (sensed_dl.abs() < math.sin(math.radians(3.0)))
        self.age_steps[ids] = 0
        self.crossed[ids] = False
        self.vote[ids] = 0.0
        self.vote_steps[ids] = 0
        self.wrong_steps[ids] = 0
        self.stand_steps[ids] = 0

    def __call__(self, env) -> torch.Tensor:
        snap = self._hub.read(env)
        dl = snap["sensed_down_left"]
        self.stand_steps = torch.where(self.active & snap["clean_stance"], self.stand_steps + 1, 0)
        self.active &= self.stand_steps < self._stable_steps

        in_tail_zone = self.active & (snap["up"] < FLAT_COS) & (
            (snap["rear_n"] >= SOLE_LOAD_N) | (snap["back_up"] >= TAIL_BACK_MIN)
        )

        # 仅 (+0.52°, +1.5°) 过渡带开局在首次明确偏向 >1.5° 持续 40 ms 后锁定方向。
        choosing = in_tail_zone & (self.side == 0.0) & (dl.abs() > TAIL_VOTE_SIN)
        vote = torch.where(choosing, dl.sign(), 0.0)
        self.vote_steps = torch.where(
            choosing, torch.where(vote == self.vote, self.vote_steps + 1, 1), 0
        )
        self.vote = vote
        self.side = torch.where(choosing & (self.vote_steps >= self._vote_debounce), vote, self.side)

        locked = in_tail_zone & (self.side != 0.0)
        opposite = (-self.side * dl).clamp_min(0.0)
        early_jitter = self.small_start & (self.age_steps < self._grace_steps)
        soft_margin = torch.where(
            early_jitter,
            torch.full_like(opposite, TAIL_CONFIRM_MARGIN),
            torch.full_like(opposite, TAIL_SOFT_MARGIN),
        )
        soft_depth = ((opposite - soft_margin) / (TAIL_FULL_DEPTH - TAIL_SOFT_MARGIN)).clamp(0.0, 1.0)
        wrong = locked & (opposite > TAIL_CONFIRM_MARGIN)
        self.wrong_steps = torch.where(wrong, self.wrong_steps + 1, 0)
        confirmed = self.wrong_steps >= self._cross_debounce
        first_cross = confirmed & ~self.crossed
        self.crossed |= confirmed
        self.age_steps += 1

        return first_cross.float() * (TAIL_ENTRY_COST / self._dt) + torch.where(
            locked, soft_depth * TAIL_DEPTH_RATE, 0.0
        )


class StrictTailSubstepMonitor(ManagerTermBase):
    """只读 5 ms 严口径越尾监控（不终止、不额外调用 forward()，零额外仿真开销）。"""

    def __init__(self, cfg, env) -> None:
        del cfg
        super().__init__(env)
        self._trunk_id = env.sim.mj_model.body("robot/trunk_base").id
        sensor = env.scene[REAR_SUBSTEP_SENSOR]
        slots = [s for s in sensor._slots if s.field_name == "force"]
        if (
            sensor.cfg.reduce != "netforce"
            or {s.primary_name.split("/")[-1] for s in slots} != set(REAR_SUPPORT_GEOMS)
            or len(slots) != len(REAR_SUPPORT_GEOMS)
        ):
            raise ValueError("严格子步越尾监控需要后壳与三段背角的世界系 netforce 槽")
        self._vertical = [s.data_view.reshape(env.num_envs, 3)[:, 2] for s in slots]
        n = env.num_envs
        dev = env.device
        self.eligible = torch.zeros(n, dtype=torch.bool, device=dev)
        self.side = torch.zeros(n, dtype=torch.float32, device=dev)
        self.violated = torch.zeros(n, dtype=torch.bool, device=dev)
        self.max_reverse_sin = torch.zeros(n, dtype=torch.float32, device=dev)
        env.stand_com_strict_tail = self

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        reset = self._env.stand_com_reset
        _, down_left, _ = body_axes(self._env.sim.data.qpos[ids, 3:7])
        self.eligible[ids] = reset.is_supine_or_side[ids]
        self.side[ids] = torch.where(
            self.eligible[ids] & (down_left.abs() >= INITIAL_SIDE_SIN),
            down_left.sign(),
            torch.zeros_like(down_left),
        )
        self.violated[ids] = False
        self.max_reverse_sin[ids] = 0.0

    def __call__(self, env) -> torch.Tensor:
        z_axis = env.sim.data.xmat[:, self._trunk_id].reshape(-1, 3, 3)[:, 2]
        back = z_axis[:, 0]
        lateral = -z_axis[:, 1]
        up = z_axis[:, 2]
        rear = sum(v.abs() for v in self._vertical)
        if hasattr(env, "stand_com_recovery"):
            self.eligible &= ~env.stand_com_recovery.stance_confirmed
        self.side = torch.where(
            self.eligible & (self.side == 0.0) & (lateral.abs() >= INITIAL_SIDE_SIN),
            lateral.sign(),
            self.side,
        )
        in_rear = (rear > 0.0) | (back > up.abs())
        opposite = (-self.side * lateral).clamp_min(0.0)
        self.max_reverse_sin = torch.where(
            self.eligible & in_rear, torch.maximum(self.max_reverse_sin, opposite), self.max_reverse_sin
        )
        hit = self.eligible & (self.side * lateral < 0.0) & in_rear
        self.violated |= hit
        return self.violated.float()


# ---------------------------------------------------------------------------
# 四、凸包足底法向翻平接管 + 分期双足站稳 + 反反复回落/低位停滞
# ---------------------------------------------------------------------------


class StandComRecoveryTracker(ManagerTermBase):
    """整合足板翻平接管（<=20°）、0.5s/1.5s 分期干净站稳与反回落停滞的共享状态机。"""

    def __init__(self, cfg, env) -> None:
        del cfg
        super().__init__(env)
        dt = float(env.step_dt)
        if dt <= 0.0:
            raise ValueError("恢复状态机要求正的控制周期")
        self._dt = dt
        self._handoff_steps = max(1, math.ceil(0.10 / dt - 1e-8))
        self._stance_early_steps = max(1, math.ceil(0.50 / dt - 1e-8))
        self._stance_hold_steps = max(1, math.ceil(1.50 / dt - 1e-8))
        self._return_debounce = max(1, math.ceil(0.06 / dt - 1e-8))
        self._stall_grace = max(1, math.ceil(STALL_GRACE_S / dt - 1e-8))
        self._hub = get_ground_hub(env)

        compiled = env.cfg.scene.entities["robot"].spec_fn().compile()
        self._sole_normals = torch.tensor(
            compute_collision_sole_normals(compiled), dtype=torch.float32, device=env.device
        )
        self._foot_site_ids = [
            env.sim.mj_model.site(f"robot/{side}_foot").id for side in ("left", "right")
        ]

        n = env.num_envs
        dev = env.device
        self.handoff_streak = torch.zeros(n, dtype=torch.int32, device=dev)
        self.handoff_paid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.stance_ticks = torch.zeros(n, dtype=torch.int32, device=dev)
        self.stance_confirmed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.stance_hold_paid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.disqualified = torch.zeros(n, dtype=torch.bool, device=dev)

        self.low_started = torch.zeros(n, dtype=torch.bool, device=dev)
        self.low_lifted = torch.zeros(n, dtype=torch.bool, device=dev)
        self.anchor_up = torch.zeros(n, dtype=torch.float32, device=dev)
        self.anchor_z = torch.zeros(n, dtype=torch.float32, device=dev)
        self.best_up = torch.zeros(n, dtype=torch.float32, device=dev)
        self.best_z = torch.zeros(n, dtype=torch.float32, device=dev)
        self.quiet_ticks = torch.zeros(n, dtype=torch.int32, device=dev)
        self.return_ticks = torch.zeros(n, dtype=torch.int32, device=dev)
        self.returns = torch.zeros(n, dtype=torch.int32, device=dev)
        self.dwell_s = torch.zeros(n, dtype=torch.float32, device=dev)
        self.charged = torch.zeros(n, dtype=torch.float32, device=dev)

        self._last_step: int | None = None
        self._cached = (
            torch.zeros(n, device=dev),
            torch.zeros(n, device=dev),
            torch.zeros(n, device=dev),
        )
        env.stand_com_recovery = self

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._hub.invalidate()
        self._last_step = None
        for buf in (
            self.handoff_streak,
            self.handoff_paid,
            self.stance_ticks,
            self.stance_confirmed,
            self.stance_hold_paid,
            self.disqualified,
            self.low_started,
            self.low_lifted,
            self.anchor_up,
            self.anchor_z,
            self.best_up,
            self.best_z,
            self.quiet_ticks,
            self.return_ticks,
            self.returns,
            self.dwell_s,
            self.charged,
        ):
            buf[ids] = 0

    def _compute(self, env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        reset = env.stand_com_reset
        snap = self._hub.read(env)
        tail = getattr(env, "stand_com_tail", None)
        if tail is not None:
            self.disqualified |= tail.crossed & reset.is_fall_start

        soles = snap["soles"]
        head_n = snap["head_n"]
        guard_n = snap["guard_n"]
        rear_n = snap["rear_n"]
        up = snap["up"]
        z = snap["height"]
        clean = snap["clean_stance"]

        # 基于当前 70.stp 碰撞凸包拟合的足底法向，要求脚板真正翻平 <= 20° 才计接管。
        site_mat = env.sim.data.site_xmat[:, self._foot_site_ids].reshape(-1, 2, 3, 3)
        sole_cos = (site_mat[:, :, 2] * self._sole_normals).sum(dim=-1)
        left_flat = (soles[:, 0] >= SOLE_LOAD_N) & (sole_cos[:, 0] >= FLAT_COS)
        right_flat = (soles[:, 1] >= SOLE_LOAD_N) & (sole_cos[:, 1] >= FLAT_COS)
        any_flat = left_flat | right_flat

        # 接管脚掌直接复用 BilateralTailPenalty 的统一锁侧状态，避免过渡带投票后仍接受对侧脚。
        side = (
            torch.where(tail.side != 0.0, tail.side, reset.initial_side_sign)
            if tail is not None
            else reset.initial_side_sign
        )
        required_foot = torch.where(
            side > 0.0, left_flat, torch.where(side < 0.0, right_flat, any_flat)
        )
        handoff_ok = required_foot & (head_n < CLEAR_LOAD_N) & (rear_n < CLEAR_LOAD_N)

        # 里程碑仅授予未越尾的倒地起姿；站/坐起姿同样记录 stance_confirmed 供门控进度器统计。
        milestone_ok = reset.is_fall_start & ~self.disqualified
        self.handoff_streak = torch.where(
            milestone_ok & ~self.handoff_paid & handoff_ok, self.handoff_streak + 1, 0
        )
        won_handoff = (
            milestone_ok & ~self.handoff_paid & (self.handoff_streak >= self._handoff_steps)
        )
        self.handoff_paid |= won_handoff

        self.stance_ticks = torch.where(clean, self.stance_ticks + 1, 0)
        newly_confirmed = ~self.stance_confirmed & (self.stance_ticks >= self._stance_early_steps)
        self.stance_confirmed |= newly_confirmed
        won_early = milestone_ok & newly_confirmed
        won_hold = (
            milestone_ok
            & self.stance_confirmed
            & ~self.stance_hold_paid
            & (self.stance_ticks >= self._stance_hold_steps)
        )
        self.stance_hold_paid |= won_hold
        stance_bonus = (
            won_early.float() * STANCE_EARLY_BONUS + won_hold.float() * STANCE_HOLD_BONUS
        )

        # 低位头壳/侧护罩反复回落与停滞费用。
        active_low = reset.is_fall_start & ~self.stance_confirmed
        loaded = (
            active_low
            & (up < LOW_TILT_COS)
            & (rear_n < SOLE_LOAD_N)
            & ((head_n >= SOLE_LOAD_N) | (guard_n >= SOLE_LOAD_N))
        )
        enter = loaded & ~self.low_started
        self.low_started |= enter
        tracking = active_low & self.low_started
        self.anchor_up = torch.where(enter, up, self.anchor_up)
        self.anchor_z = torch.where(enter, z, self.anchor_z)
        raised = (up >= self.anchor_up + RISE_UP) | (z >= self.anchor_z + RISE_M)
        self.low_lifted |= tracking & raised
        low_again = (up <= self.anchor_up + RETURN_UP) & (z <= self.anchor_z + RETURN_M)
        self.return_ticks = torch.where(
            loaded & self.low_lifted & low_again, self.return_ticks + 1, 0
        )
        returned = self.return_ticks >= self._return_debounce
        self.returns += returned.int()
        self.low_lifted &= ~returned
        self.anchor_up = torch.where(returned, up, self.anchor_up)
        self.anchor_z = torch.where(returned, z, self.anchor_z)

        new_up = tracking & (up >= self.best_up + RISE_UP)
        new_z = tracking & (z >= self.best_z + RISE_M)
        self.best_up = torch.where(enter | new_up, up, self.best_up)
        self.best_z = torch.where(enter | new_z, z, self.best_z)
        self.quiet_ticks = torch.where(
            tracking & ~(enter | new_up | new_z), self.quiet_ticks + 1, 0
        )
        stalled = loaded & (self.quiet_ticks >= self._stall_grace)
        self.dwell_s += stalled.float() * self._dt
        fee_req = (returned & (self.returns >= 2)).float() * REPEAT_FALLBACK_COST + (
            stalled.float() * (STALL_DWELL_RATE * self._dt)
        )
        fee = torch.minimum(fee_req, (FALLBACK_EPISODE_CAP - self.charged).clamp_min(0.0))
        self.charged += fee

        return (
            won_handoff.float() * (HANDOFF_BONUS / self._dt),
            stance_bonus / self._dt,
            fee / self._dt,
        )

    def rates(self, env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        step = int(env.common_step_counter)
        if self._last_step != step:
            self._cached = self._compute(env)
            self._last_step = step
        return self._cached

    def __call__(self, env) -> torch.Tensor:
        return self.rates(env)[0]


def recovery_stance_complete_rate(env) -> torch.Tensor:
    return env.stand_com_recovery.rates(env)[1]


def recovery_anti_fallback_rate(env) -> torch.Tensor:
    return env.stand_com_recovery.rates(env)[2]


# ---------------------------------------------------------------------------
# 五、全角俯卧躯干冲击保护 & 站稳后摔倒护头
# ---------------------------------------------------------------------------


class FullProneTrunkImpact(ManagerTermBase):
    """覆盖全部 -90°~+90° 俯卧起姿的逐物理子步躯干冲击保护（站稳自动关窗）。"""

    def __init__(self, cfg, env) -> None:
        del cfg
        super().__init__(env)
        model = env.sim.mj_model
        matches = [
            i
            for i in range(model.nsensor)
            if (name := mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i))
            and name.split("/")[-1] == "imu_accel"
        ]
        if len(matches) != 1 or model.sensor_dim[matches[0]] != 3:
            raise ValueError("全角俯卧冲击保护要求一个三轴躯干 IMU 加速度计")
        self._address = int(model.sensor_adr[matches[0]])
        self._gravity = abs(float(model.opt.gravity[2]))
        if self._gravity <= 0.0:
            raise ValueError("俯卧冲击保护要求非零重力加速度")
        self._grace_substeps = max(1, math.ceil(0.02 / float(env.physics_dt) - 1e-9))
        self.active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.age = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.period = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        self.peak_excess_g = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        self._group: int | None = None
        env.stand_com_prone_impact = self

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.active[ids] = self._env.stand_com_reset.is_prone_start[ids]
        self.age[ids] = 0
        self.period[ids] = 0.0
        self.peak_excess_g[ids] = 0.0

    def __call__(self, env) -> torch.Tensor:
        group = (env._sim_step_counter - 1) // env.cfg.decimation
        if group != self._group:
            self.period.zero_()
            self._group = group
        if hasattr(env, "stand_com_recovery"):
            self.active &= ~env.stand_com_recovery.stance_confirmed
        accel = env.sim.data.sensordata[:, self._address : self._address + 3]
        excess = (torch.linalg.vector_norm(accel, dim=-1) / self._gravity - 1.0).clamp_min(0.0)
        window = self.active & (self.age >= self._grace_substeps)
        self.peak_excess_g = torch.where(
            window, torch.maximum(self.peak_excess_g, excess), self.peak_excess_g
        )
        rate = excess.square() * window
        self.period.add_(rate * float(env.physics_dt))
        self.age.add_(1)
        return rate


def full_prone_impact_rate(env) -> torch.Tensor:
    return env.stand_com_prone_impact.period / float(env.step_dt)


class SideSupineTrunkImpact(ManagerTermBase):
    """覆盖侧卧与仰卧起姿的温和逐物理子步躯干冲击制动（<=1.5g 正常翻滚零惩罚，站稳自动关窗）。"""

    def __init__(self, cfg, env) -> None:
        del cfg
        super().__init__(env)
        model = env.sim.mj_model
        matches = [
            i
            for i in range(model.nsensor)
            if (name := mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i))
            and name.split("/")[-1] == "imu_accel"
        ]
        if len(matches) != 1 or model.sensor_dim[matches[0]] != 3:
            raise ValueError("侧/仰卧冲击保护要求一个三轴躯干 IMU 加速度计")
        self._address = int(model.sensor_adr[matches[0]])
        self._gravity = abs(float(model.opt.gravity[2]))
        if self._gravity <= 0.0:
            raise ValueError("侧/仰卧冲击保护要求非零重力加速度")
        self._grace_substeps = max(1, math.ceil(0.02 / float(env.physics_dt) - 1e-9))
        self.active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.age = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.period = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        self.peak_excess_g = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        self._group: int | None = None
        env.stand_com_side_supine_impact = self

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.active[ids] = self._env.stand_com_reset.is_supine_or_side[ids]
        self.age[ids] = 0
        self.period[ids] = 0.0
        self.peak_excess_g[ids] = 0.0

    def __call__(self, env) -> torch.Tensor:
        group = (env._sim_step_counter - 1) // env.cfg.decimation
        if group != self._group:
            self.period.zero_()
            self._group = group
        if hasattr(env, "stand_com_recovery"):
            self.active &= ~env.stand_com_recovery.stance_confirmed
        accel = env.sim.data.sensordata[:, self._address : self._address + 3]
        excess = (
            torch.linalg.vector_norm(accel, dim=-1) / self._gravity
            - SIDE_SUPINE_IMPACT_EXCESS_G_FLOOR
        ).clamp_min(0.0)
        window = self.active & (self.age >= self._grace_substeps)
        self.peak_excess_g = torch.where(
            window, torch.maximum(self.peak_excess_g, excess), self.peak_excess_g
        )
        rate = excess.square() * window
        self.period.add_(rate * float(env.physics_dt))
        self.age.add_(1)
        return rate


def side_supine_impact_rate(env) -> torch.Tensor:
    return env.stand_com_side_supine_impact.period / float(env.step_dt)


def _frontal_fraction(local_normal: torch.Tensor) -> torch.Tensor:
    other = local_normal[..., 1:].abs().amax(dim=-1)
    return ((local_normal[..., 0] - other + 0.15) / 0.30).clamp(0.0, 1.0)


class StandingHeadProtection(ManagerTermBase):
    """站稳 100 ms 待命、摔倒时按逐子步计费全头面 >2×体重冲击与正脸首触。"""

    def __init__(self, cfg, env) -> None:
        del cfg
        super().__init__(env)
        robot = env.scene["robot"]
        self._head_body = robot.find_bodies("head_roll")[0][0]
        self._body_ids = robot.indexing.body_ids
        self._gravity = abs(float(env.sim.mj_model.opt.gravity[2]))
        if self._gravity <= 0.0:
            raise ValueError("站后护头要求非零重力加速度")
        self._head_sensor = env.scene[HEAD_CONTACT_SENSOR]
        self._body_sensor = env.scene[BODY_CONTACT_SENSOR]

        n = env.num_envs
        dev = env.device
        self.standing_s = torch.zeros(n, device=dev)
        self.settled_s = torch.zeros(n, device=dev)
        self.lowest_upright = torch.ones(n, device=dev)
        self.previous_upright = torch.ones(n, device=dev)
        self.armed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.window_active = torch.zeros(n, dtype=torch.bool, device=dev)
        self.previous_grounded = torch.zeros(n, dtype=torch.bool, device=dev)
        self.falls = torch.zeros(n, device=dev)

        self._impact_armed = torch.zeros(n, dtype=torch.bool, device=dev)
        self._touching = torch.zeros(n, dtype=torch.bool, device=dev)
        self._clear_s = torch.zeros(n, device=dev)
        self._peak_rate = torch.zeros(n, device=dev)
        self._period_cost = torch.zeros(n, device=dev)
        self.head_peak_n = torch.zeros(n, device=dev)
        self._group: int | None = None
        env.stand_com_head_protection = self

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        for tensor in (
            self.standing_s,
            self.settled_s,
            self.armed,
            self.window_active,
            self.previous_grounded,
            self.falls,
            self._impact_armed,
            self._touching,
            self._clear_s,
            self._peak_rate,
            self._period_cost,
            self.head_peak_n,
        ):
            tensor[ids] = 0
        self.lowest_upright[ids] = 1.0
        self.previous_upright[ids] = 1.0

    def __call__(self, env) -> torch.Tensor:
        group = (env._sim_step_counter - 1) // env.cfg.decimation
        if group != self._group:
            self._period_cost.zero_()
            self._group = group

        dt = float(env.physics_dt)
        contact = self._head_sensor.data
        forces = contact.force[..., 0].abs()
        head_total = forces.sum(dim=-1)
        head_quat = env.scene["robot"].data.body_link_quat_w[:, self._head_body]
        local_normals = quat_apply_inverse(
            head_quat[:, None].expand(-1, forces.shape[1], -1), contact.normal
        )
        weight = env.sim.model.body_mass[:, self._body_ids].sum(dim=-1) * self._gravity

        valid = env.episode_length_buf > 0
        robot = env.scene["robot"]
        pose = env.sim.data.qpos[:, robot.indexing.free_joint_q_adr]
        vel = env.sim.data.qvel[:, robot.indexing.free_joint_v_adr]
        upright = 1.0 - 2.0 * pose[:, 4:6].square().sum(dim=-1)
        height = pose[:, 2] - env.scene.env_origins[:, 2]
        vz = vel[:, 2]
        ang_speed = vel[:, 3:6].norm(dim=-1)
        feet_force = env.scene["feet_ground_contact"].data.force[..., 2].abs()
        body_contact = (self._body_sensor.data.found > 0).any(dim=-1)
        target_z = (
            RDK_DINO_HOME_BASE_HEIGHT
            + env.command_manager.get_command("body_pose")[:, 2].clamp(max=0.0)
        )

        grounded = body_contact | (head_total > SOLE_LOAD_N)
        standing = (
            (feet_force > SOLE_LOAD_N).all(dim=-1)
            & ~grounded
            & valid
            & (upright >= FLAT_COS)
            & (height >= target_z - STANCE_HEIGHT_MARGIN)
            & (vz.abs() <= STANCE_VZ_MAX)
        )
        self.standing_s = torch.where(standing, self.standing_s + dt, 0.0)
        ready = self.standing_s >= HEAD_STAND_CONFIRM_S - 1e-6
        self.armed |= ready & ~self.window_active

        tipping = (upright < math.cos(math.radians(35.0))) & (
            (upright < self.previous_upright - 5e-4) | (vz < -0.03)
        )
        dropping = (height < target_z - 0.02) & (vz < -0.10)
        # 即使躯干倾角尚 <35°、质心未跌落，站稳武装后只要头部触地也必须立即开窗计费，
        # 彻底堵死“推头时主动猛砸低头当第三只脚支撑”的护头盲区。
        head_strike = head_total > SOLE_LOAD_N
        entering = self.armed & ~self.window_active & valid & (tipping | dropping | head_strike)
        self.window_active |= entering
        self.armed &= ~entering
        self.lowest_upright = torch.where(
            entering, upright, torch.minimum(self.lowest_upright, upright)
        )
        self.falls += entering.float()

        recovering = (
            self.previous_grounded
            & grounded
            & ~entering
            & ((vz > 0.02) | (upright > self.lowest_upright + 0.03))
        )
        settled = grounded & (vz.abs() <= 0.05) & (ang_speed <= 1.0)
        self.settled_s = torch.where(self.window_active & settled, self.settled_s + dt, 0.0)
        ending = self.window_active & (
            recovering | ready | (self.settled_s >= HEAD_SETTLED_CONFIRM_S - 1e-6)
        )
        mask = self.window_active & valid & ~recovering
        self.window_active &= ~ending
        self.armed &= ~ending
        self.standing_s[ending] = 0.0
        self.previous_grounded.copy_(grounded & valid)
        self.previous_upright.copy_(upright)

        self._touching[entering] = False
        self._clear_s[entering] = 0.0
        self._peak_rate[entering] = 0.0
        self._impact_armed |= entering

        fractions = _frontal_fraction(local_normals)
        frontal = (forces * fractions).sum(dim=-1)
        touching = (head_total > SOLE_LOAD_N) & mask
        first = touching & ~self._touching & self._impact_armed
        share = frontal / head_total.clamp_min(1e-6)
        rate = (head_total / (2.0 * weight) - 1.0).clamp_min(0.0).square() * (
            self._impact_armed & mask
        )
        cost = (
            rate * dt
            + (rate - self._peak_rate).clamp_min(0.0) * HEAD_PEAK_EXPOSURE_S
            + first.float() * share * HEAD_TOUCH_EXPOSURE_S
        )
        self._peak_rate = torch.maximum(self._peak_rate, rate)
        self._clear_s = torch.where(~touching & mask, self._clear_s + dt, 0.0)
        clear = self._clear_s >= HEAD_CLEAR_TIME_S - 1e-6
        self._impact_armed |= clear
        self._peak_rate[clear] = 0.0
        self._touching = touching | (self._touching & ~clear)
        self._period_cost += cost
        self.head_peak_n = torch.maximum(self.head_peak_n, head_total * mask)
        return head_total * mask


def head_protection_cost_rate(env) -> torch.Tensor:
    return env.stand_com_head_protection._period_cost / float(env.step_dt)


def head_protection_body_geoms() -> tuple[str, ...]:
    return (
        tuple(GROUND_CONTACT_GEOMS[name] for name in FALL_BODY_ROLES)
        + TRUNK_SHELL_GEOMS
        + HAND_CONTACT_GEOMS
        + BACK_HORN_GEOMS
    )


# ---------------------------------------------------------------------------
# 六、起身期 100% 推扰隔离、Stage-0 跌倒终止与统一只读诊断指标
# ---------------------------------------------------------------------------


def _push_clock_eligible(env, ids: torch.Tensor) -> torch.Tensor:
    """按固定回合时钟判定推扰资格（与 stance_confirmed 解耦，彻底消除躲推奖励漏洞）。"""
    if not hasattr(env, "stand_com_reset"):
        return torch.ones(int(ids.numel()), dtype=torch.bool, device=env.device)
    dt = float(env.step_dt)
    stand_steps = max(1, round(PUSH_STANDING_DELAY_S / dt))
    fall_steps = max(1, round(PUSH_FALLEN_DELAY_S / dt))
    is_stand = env.stand_com_reset.bucket[ids] == BUCKET_STANDING
    ep = env.episode_length_buf[ids]
    return torch.where(is_stand, ep >= stand_steps, ep >= fall_steps)


def _push_not_busy(env, ids: torch.Tensor) -> torch.Tensor:
    """互斥锁：持续外力进行中或推后恢复窗未结束时禁止叠加另一路推扰。"""
    free = torch.ones(int(ids.numel()), dtype=torch.bool, device=env.device)
    grace = _push_grace_steps(env)
    if grace is not None:
        free &= grace[ids] <= 0
    sus = getattr(env, "stand_com_sustained_push", None)
    if sus is not None:
        free &= sus.remaining_steps[ids] <= 0
    return free


def _push_eligible_ids(env, env_ids, *, require_upright: bool = False) -> torch.Tensor:
    if env_ids is None or isinstance(env_ids, slice):
        ids = torch.arange(env.num_envs, device=env.device)
        if isinstance(env_ids, slice):
            ids = ids[env_ids]
    else:
        ids = env_ids.to(device=env.device, dtype=torch.long)
    if ids.numel() == 0:
        return ids
    allowed = _push_clock_eligible(env, ids) & _push_not_busy(env, ids)
    if require_upright:
        robot = env.scene["robot"]
        up = -robot.data.projected_gravity_b[ids, 2]
        height = robot.data.root_link_pos_w[ids, 2] - env.scene.env_origins[ids, 2]
        body_cmd_z = env.command_manager.get_command("body_pose")[ids, 2].clamp(max=0.0)
        target_h = RDK_DINO_HOME_BASE_HEIGHT + body_cmd_z
        allowed &= (up >= math.cos(math.radians(30.0))) & (height >= target_h - 0.025)
    return ids[allowed]


def post_stance_periodic_push(
    env,
    env_ids,
    velocity_range: dict,
    asset_cfg: SceneEntityCfg,
    ang_vel_max: float = 0.0,
) -> None:
    """周期强推扰（与持续外力互斥不叠加；固定起跑时钟解耦）。"""
    x_lo, x_hi = velocity_range["x"]
    y_lo, y_hi = velocity_range["y"]
    has_lin = x_lo != 0.0 or x_hi != 0.0 or y_lo != 0.0 or y_hi != 0.0
    has_ang = float(ang_vel_max) > 0.0
    if not has_lin and not has_ang:
        return
    selected = _push_eligible_ids(env, env_ids, require_upright=True)
    if selected.numel() == 0:
        return
    if has_lin:
        velocity_mdp.push_by_setting_velocity(
            env, selected, velocity_range=velocity_range, asset_cfg=asset_cfg
        )
    if has_ang:
        ang = float(ang_vel_max)
        delta_ang = (2.0 * torch.rand((int(selected.numel()), 2), device=env.device) - 1.0) * ang
        env.sim.data.qvel[selected, 3:5] += delta_ang
    if has_ang or max(abs(x_lo), abs(x_hi), abs(y_lo), abs(y_hi)) >= 0.30:
        _bump_push_grace(env, selected)


def post_stance_standard_push(env, env_ids, min_speed: float = 0.0, max_speed: float = 0.0) -> None:
    """中频标准推扰（0.5–1.0 s，50% 站立样本，与强推互斥）：对齐评测末窗 0.5 s 抗扰保持。"""
    if max_speed <= 0.0:
        return
    selected = _push_eligible_ids(env, env_ids, require_upright=True)
    if selected.numel() == 0:
        return
    keep = torch.rand(int(selected.numel()), device=env.device) < 0.50
    chosen = selected[keep]
    if chosen.numel() == 0:
        return
    direction = torch.rand(int(chosen.numel()), device=env.device) * math.tau
    speed = min_speed + (max_speed - min_speed) * torch.rand_like(direction)
    delta_xy = speed[:, None] * torch.stack((direction.cos(), direction.sin()), dim=1)
    env.sim.data.qvel[chosen, :2] += delta_xy


class PostStanceSustainedPush(ManagerTermBase):
    """独立非叠加的持续水平外力推扰（模拟实机手指推胸/推背/戳头，0.15–0.35 s，每回合 2–3 次）。"""

    def __init__(self, cfg, env) -> None:
        del cfg
        super().__init__(env)
        robot = env.scene["robot"]
        body_ids, _ = robot.find_bodies(("trunk_base", "head_roll"), preserve_order=True)
        if len(body_ids) != 2:
            raise ValueError("持续外力推扰需要 trunk_base 与 head_roll 两个刚体")
        self._local_body_ids = list(body_ids)
        self._dt = float(env.step_dt)
        self._min_dur_steps = max(1, round(0.15 / self._dt))
        self._max_dur_steps = max(self._min_dur_steps, round(0.35 / self._dt))
        self._min_init_cd_steps = max(1, round(0.40 / self._dt))
        self._max_init_cd_steps = max(self._min_init_cd_steps, round(1.80 / self._dt))
        self._min_cd_steps = max(1, round(1.40 / self._dt))
        self._max_cd_steps = max(self._min_cd_steps, round(2.40 / self._dt))
        self._cooldown_scale = 1.0
        self._abort_up_cos = math.cos(math.radians(45.0))
        self._start_up_cos = math.cos(math.radians(30.0))

        n = env.num_envs
        dev = env.device
        self.grace_steps = torch.zeros(n, dtype=torch.int32, device=dev)
        self.remaining_steps = torch.zeros(n, dtype=torch.int32, device=dev)
        self.cooldown_steps = torch.zeros(n, dtype=torch.int32, device=dev)
        self.active_force = torch.zeros((n, 2, 3), dtype=torch.float32, device=dev)
        self._zero_torque = torch.zeros((n, 2, 3), dtype=torch.float32, device=dev)

        env.stand_com_push_grace = self.grace_steps
        env.stand_com_sustained_push = self

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.grace_steps[ids] = 0
        self.remaining_steps[ids] = 0
        self.active_force[ids] = 0.0
        count = int(self.cooldown_steps[ids].numel())
        if count > 0:
            cd_scale = max(0.1, float(self._cooldown_scale))
            lo_init = max(1, round(self._min_init_cd_steps * cd_scale))
            hi_init = max(lo_init, round(self._max_init_cd_steps * cd_scale))
            self.cooldown_steps[ids] = torch.randint(
                lo_init,
                hi_init + 1,
                (count,),
                dtype=torch.int32,
                device=self._env.device,
            )
            self._env.scene["robot"].write_external_wrench_to_sim(
                self.active_force[ids],
                self._zero_torque[ids],
                env_ids=ids,
                body_ids=self._local_body_ids,
            )

    def __call__(
        self,
        env,
        env_ids,
        trunk_force_max: float = 0.0,
        head_force_max: float = 0.0,
        cooldown_scale: float = 1.0,
        head_prob: float = 0.45,
    ) -> None:
        del env_ids
        self._cooldown_scale = max(0.1, float(cooldown_scale))
        self.grace_steps.sub_(1).clamp_min_(0)

        robot = env.scene["robot"]
        up = -robot.data.projected_gravity_b[:, 2]
        height = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        body_cmd_z = env.command_manager.get_command("body_pose")[:, 2].clamp(max=0.0)
        target_h = RDK_DINO_HOME_BASE_HEIGHT + body_cmd_z
        all_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        eligible = _push_clock_eligible(env, all_ids)

        was_active = self.remaining_steps > 0
        self.remaining_steps = torch.where(was_active, self.remaining_steps - 1, self.remaining_steps)
        should_clear = was_active & (
            (self.remaining_steps <= 0) | (~eligible) | (up < self._abort_up_cos)
        )
        if bool(should_clear.any()):
            clear_ids = should_clear.nonzero(as_tuple=False).squeeze(-1)
            self.remaining_steps[clear_ids] = 0
            self.active_force[clear_ids] = 0.0
            lo_cd = max(1, round(self._min_cd_steps * self._cooldown_scale))
            hi_cd = max(lo_cd, round(self._max_cd_steps * self._cooldown_scale))
            self.cooldown_steps[clear_ids] = torch.randint(
                lo_cd,
                hi_cd + 1,
                (int(clear_ids.numel()),),
                dtype=torch.int32,
                device=env.device,
            )
            robot.write_external_wrench_to_sim(
                self.active_force[clear_ids],
                self._zero_torque[clear_ids],
                env_ids=clear_ids,
                body_ids=self._local_body_ids,
            )

        still_active = self.remaining_steps > 0
        if bool(still_active.any()):
            _bump_push_grace(env, still_active.nonzero(as_tuple=False).squeeze(-1))

        trunk_max = float(trunk_force_max)
        head_max = float(head_force_max)
        if trunk_max <= 0.0 and head_max <= 0.0:
            return

        inactive = self.remaining_steps <= 0
        self.cooldown_steps = torch.where(
            inactive & eligible & (self.cooldown_steps > 0),
            self.cooldown_steps - 1,
            self.cooldown_steps,
        )
        can_start = (
            inactive
            & (self.grace_steps <= 0)
            & eligible
            & (self.cooldown_steps <= 0)
            & (up >= self._start_up_cos)
            & (height >= target_h - 0.025)
        )
        start_ids = can_start.nonzero(as_tuple=False).squeeze(-1)
        if start_ids.numel() == 0:
            return

        m = int(start_ids.numel())
        dur = torch.randint(
            self._min_dur_steps,
            self._max_dur_steps + 1,
            (m,),
            dtype=torch.int32,
            device=env.device,
        )
        if trunk_max > 0.0 and head_max > 0.0:
            use_head = torch.rand(m, device=env.device) < float(head_prob)
        elif head_max > 0.0:
            use_head = torch.ones(m, dtype=torch.bool, device=env.device)
        else:
            use_head = torch.zeros(m, dtype=torch.bool, device=env.device)

        trunk_lo = min(trunk_max, max(1.0, 0.35 * trunk_max))
        head_lo = min(head_max, max(0.5, 0.35 * head_max))
        f_trunk = trunk_lo + (trunk_max - trunk_lo) * torch.rand(m, device=env.device)
        f_head = head_lo + (head_max - head_lo) * torch.rand(m, device=env.device)
        mag = torch.where(use_head, f_head, f_trunk)

        # 60% 聚焦机器人前后矢状面 ±30°（最薄弱倾覆方向），40% 全向 360° 覆盖侧推与斜推。
        heading = robot.data.heading_w[start_ids]
        flip_back = (torch.rand(m, device=env.device) < 0.5).float() * math.pi
        sag_jitter = (2.0 * torch.rand(m, device=env.device) - 1.0) * math.radians(30.0)
        ang_sag = heading + flip_back + sag_jitter
        ang_omni = torch.rand(m, device=env.device) * math.tau
        angle = torch.where(torch.rand(m, device=env.device) < 0.60, ang_sag, ang_omni)

        f_vec = torch.stack((mag * angle.cos(), mag * angle.sin(), torch.zeros_like(mag)), dim=-1)
        forces = torch.zeros((m, 2, 3), dtype=torch.float32, device=env.device)
        forces[:, 0, :] = torch.where(use_head[:, None], 0.0, f_vec)
        forces[:, 1, :] = torch.where(use_head[:, None], f_vec, 0.0)
        self.active_force[start_ids] = forces
        self.remaining_steps[start_ids] = dur
        robot.write_external_wrench_to_sim(
            forces,
            self._zero_torque[start_ids],
            env_ids=start_ids,
            body_ids=self._local_body_ids,
        )
        _bump_push_grace(env, start_ids)


class PostStanceTopplePenalty(ManagerTermBase):
    """站稳后被推倒的非负重罚（配负权重）：按固定时钟与宽直立门槛武装，彻底杜绝躲避站稳漏洞。"""

    def __init__(self, cfg, env) -> None:
        del cfg
        super().__init__(env)
        self._dt = float(env.step_dt)
        self._rearm_steps = max(1, math.ceil(0.50 / self._dt - 1e-8))
        self._stand_arm_steps = max(1, round(0.10 / self._dt))
        self._fall_arm_steps = max(1, round(PUSH_FALLEN_DELAY_S / self._dt))
        self._hub = get_ground_hub(env)

        n = env.num_envs
        dev = env.device
        self.armed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.fallen_active = torch.zeros(n, dtype=torch.bool, device=dev)
        self.toppled = torch.zeros(n, dtype=torch.bool, device=dev)
        self.clean_steps = torch.zeros(n, dtype=torch.int32, device=dev)
        env.stand_com_topple = self

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.armed[ids] = False
        self.fallen_active[ids] = False
        self.toppled[ids] = False
        self.clean_steps[ids] = 0

    def __call__(self, env) -> torch.Tensor:
        snap = self._hub.read(env)
        clean_now = snap["clean_stance"]
        self.clean_steps = torch.where(clean_now, self.clean_steps + 1, 0)

        rearmed = self.fallen_active & (self.clean_steps >= self._rearm_steps)
        self.fallen_active &= ~rearmed
        self.armed |= rearmed

        if hasattr(env, "stand_com_reset"):
            is_stand = env.stand_com_reset.bucket == BUCKET_STANDING
            ep = env.episode_length_buf
            # 站立起姿 0.10 s 后无条件武装（无法通过刻意微蹲/抖脚躲避）；
            # 坐姿与倒地起姿在 2.50 s 起身窗口后只要进入宽直立态 (<=35°) 即武装，彻底与 stance_confirmed 解耦。
            stand_arm = is_stand & (ep >= self._stand_arm_steps)
            post_rise_arm = (~is_stand) & (ep >= self._fall_arm_steps) & (snap["up"] >= TOPPLE_ARM_UP_COS)
            self.armed |= (~self.fallen_active) & (stand_arm | post_rise_arm)
        else:
            self.armed |= (~self.fallen_active) & clean_now

        topple_now = (
            (snap["up"] < TOPPLE_UP_COS)
            | (snap["height"] < snap["target_h"] - TOPPLE_HEIGHT_MARGIN)
            | (snap["non_sole_n"] >= SOLE_LOAD_N)
        )
        entering = self.armed & topple_now
        self.armed &= ~entering
        self.fallen_active |= entering
        self.toppled |= entering

        hold_active = self.fallen_active & ~clean_now
        return entering.float() * (TOPPLE_ENTRY_COST / self._dt) + hold_active.float() * TOPPLE_HOLD_RATE


class IdleLegStillness(ManagerTermBase):
    """直立稳态且无推扰时的腿部静音惩罚（非负费用，配负权重）。

    - 使用连续宽直立门控（up 35°→15°、高度 target_h-30mm→-10mm），不挂钩 clean_stance，
      杜绝策略通过刻意抬脚/微蹲躲避静音税；
    - 推扰恢复窗内（push_grace > 0）完全免罚，且在躯干真实角速度较大时按 exp(-ω_xy²/1.5²)
      平滑放行，确保紧急反推/迈步不受阻尼；
    - 倒地与起身过程中（倾角 >35°）门控为 0，零侵入起身动作；
    - 复位首步屏蔽 Δa 与 Δτ，并对单步原始费用硬封顶 20.0 防数值尖峰。
    """

    def __init__(self, cfg, env) -> None:
        del cfg
        super().__init__(env)
        self._hub = get_ground_hub(env)
        dev = env.device
        action_term = env.action_manager.get_term("joint_pos")
        names = list(action_term.target_names)
        target_ids = list(action_term.target_ids)
        leg_slots = [i for i, n in enumerate(names) if "neck" not in n and "head" not in n]
        if not leg_slots:
            raise ValueError("IdleLegStillness 未找到任何腿部关节")
        self._leg_action_ids = torch.tensor(leg_slots, dtype=torch.long, device=dev)
        self._leg_joint_ids = torch.tensor([int(target_ids[i]) for i in leg_slots], dtype=torch.long, device=dev)
        self._leg_actuator_ids = self._leg_action_ids.clone()
        robot = env.scene["robot"]
        if hasattr(robot, "actuator_names") and len(robot.actuator_names) >= len(names):
            act_names = list(robot.actuator_names)
            if all(names[i] in act_names for i in leg_slots):
                self._leg_actuator_ids = torch.tensor(
                    [act_names.index(names[i]) for i in leg_slots], dtype=torch.long, device=dev
                )
        n = env.num_envs
        self._prev_tau = torch.zeros(n, len(leg_slots), dtype=torch.float32, device=dev)
        self._has_prev = torch.zeros(n, dtype=torch.bool, device=dev)
        self._up_lo = math.cos(math.radians(35.0))
        self._up_hi = math.cos(math.radians(15.0))
        env.stand_com_idle_stillness = self

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._has_prev[ids] = False
        self._prev_tau[ids] = 0.0

    def __call__(self, env, use_balance_gate: bool = True) -> torch.Tensor:
        snap = self._hub.read(env)
        robot = env.scene["robot"]
        leg_vel_sq = robot.data.joint_vel[:, self._leg_joint_ids].square().mean(dim=1)
        da = (
            env.action_manager.action[:, self._leg_action_ids]
            - env.action_manager.prev_action[:, self._leg_action_ids]
        )
        leg_da_sq = torch.where(self._has_prev, da.square().sum(dim=1), 0.0)
        tau = robot.data.actuator_force[:, self._leg_actuator_ids]
        leg_tau_rate_sq = torch.where(
            self._has_prev, (tau - self._prev_tau).square().sum(dim=1), 0.0
        )
        self._prev_tau.copy_(tau)
        self._has_prev[:] = True

        up_gate = _smoothstep(snap["up"], self._up_lo, self._up_hi)
        h_gate = _smoothstep(snap["height"], snap["target_h"] - 0.030, snap["target_h"] - 0.010)
        upright_gate = up_gate * h_gate
        grace = _push_grace_steps(env)
        no_push = (grace == 0).float() if grace is not None else torch.ones_like(upright_gate)
        raw = (0.5 * leg_vel_sq + 1.0 * leg_da_sq + 1.0 * leg_tau_rate_sq).clamp(0.0, 20.0)
        if use_balance_gate:
            ang_xy_sq = robot.data.root_link_ang_vel_b[:, :2].square().sum(dim=1)
            balance_gate = torch.exp(-ang_xy_sq / (1.5**2))
            return raw * upright_gate * no_push * balance_gate
        return raw * upright_gate * no_push


class StandingPlantPenalty(ManagerTermBase):
    """直立稳态且无推扰时的双脚扎根、防碎步、防偏航自转、防窄腿内八惩罚（非负费用，配负权重）。

    - 严格门控于直立稳态（tilt 30°→12°、高度 target_h-25mm→-8mm）且不在推扰恢复窗（grace == 0），
      倒地重心转移（包括利用内八/扭髋起身的阶段）与推后 0.70 s 应急迈步窗口 100% 免罚；
    - 不设 balance_gate 漏洞，直接封死「通过持续微晃/小碎步来规避静止税」的策略偏移；
    - 同时约束：双脚底平稳承重（禁无故抬脚）、足底不翻边、足端 XY 零滑动、躯干 XY 零漂移与零偏航自转、
      舒适站立脚距（>= 95 mm 防并腿失稳）与平行/微外八（禁站立态内八）。
    """

    def __init__(self, cfg, env) -> None:
        del cfg
        super().__init__(env)
        self._hub = get_ground_hub(env)
        self._dt = float(env.step_dt)
        dev = env.device
        action_term = env.action_manager.get_term("joint_pos")
        names = list(action_term.target_names)
        target_ids = list(action_term.target_ids)
        if "left_hip_yaw" not in names or "right_hip_yaw" not in names:
            raise ValueError("StandingPlantPenalty 需要 left_hip_yaw 与 right_hip_yaw 关节")
        self._l_hy_id = int(target_ids[names.index("left_hip_yaw")])
        self._r_hy_id = int(target_ids[names.index("right_hip_yaw")])
        self._foot_site_ids = list(self._hub._foot_site_ids)
        n = env.num_envs
        self._prev_foot_xy = torch.zeros((n, 2, 2), dtype=torch.float32, device=dev)
        self._has_prev = torch.zeros(n, dtype=torch.bool, device=dev)
        self._up_lo = math.cos(math.radians(30.0))
        self._up_hi = math.cos(math.radians(12.0))
        self._sole_flat_cos = math.cos(math.radians(8.0))
        # 对齐标称 HOME 脚距 85.1 mm：>= 83 mm 不与 pose_stand_legs 拉扯，< 83 mm 仍重罚并腿/窄站（如 74 mm）
        self._min_sep_m = 0.083
        self._max_sep_m = 0.125
        self._toe_in_tol_rad = 0.01
        self._toe_out_max_rad = math.radians(10.0)
        env.stand_com_plant = self

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._has_prev[ids] = False
        self._prev_foot_xy[ids] = 0.0

    def __call__(self, env) -> torch.Tensor:
        snap = self._hub.read(env)
        robot = env.scene["robot"]
        foot_xy = env.sim.data.site_xpos[:, self._foot_site_ids, :2]
        foot_v_xy_sq = torch.where(
            self._has_prev,
            ((foot_xy - self._prev_foot_xy) / self._dt).square().sum(dim=(-1, -2)),
            0.0,
        )
        self._prev_foot_xy.copy_(foot_xy)
        self._has_prev[:] = True

        # 1. 无故抬脚 / 单脚踏步与脚板翻边惩罚。
        unplanted = ((SOLE_LOAD_N - snap["soles"]).clamp_min(0.0) / SOLE_LOAD_N).sum(dim=1)
        sole_tilt = (
            ((self._sole_flat_cos - snap["sole_cos"]).clamp_min(0.0) / 0.05)
            .clamp_max(2.0)
            .sum(dim=1)
        )

        # 2. 躯干水平漂移、偏航自转、晃动与足端原地摩擦滑移。
        v_xy_sq = robot.data.root_link_lin_vel_w[:, :2].square().sum(dim=1)
        ang_b = robot.data.root_link_ang_vel_b
        wxy_sq = ang_b[:, :2].square().sum(dim=1)
        wz_sq = ang_b[:, 2].square()

        # 3. 站立脚距与足尖朝向防线（仅站立稳态生效，严格左右镜像不变）。
        sep = torch.linalg.norm(foot_xy[:, 0] - foot_xy[:, 1], dim=-1)
        narrow = (self._min_sep_m - sep).clamp_min(0.0) / 0.008
        wide = (sep - self._max_sep_m).clamp_min(0.0) / 0.020
        sep_cost = 0.8 * (narrow + narrow.square()) + 0.5 * wide.square()

        qpos = robot.data.joint_pos
        toe_in = 0.5 * (qpos[:, self._l_hy_id] - qpos[:, self._r_hy_id])
        toe_in_ex = (toe_in - self._toe_in_tol_rad).clamp_min(0.0) / 0.05
        toe_out_ex = (-toe_in - self._toe_out_max_rad).clamp_min(0.0) / 0.05
        toe_cost = 0.6 * (toe_in_ex + toe_in_ex.square()) + 0.3 * toe_out_ex.square()

        up_gate = _smoothstep(snap["up"], self._up_lo, self._up_hi)
        h_gate = _smoothstep(snap["height"], snap["target_h"] - 0.025, snap["target_h"] - 0.008)
        grace = _push_grace_steps(env)
        no_push = (grace == 0).float() if grace is not None else torch.ones_like(up_gate)

        raw = (
            2.5 * unplanted
            + 1.0 * sole_tilt
            + 2.5 * v_xy_sq
            + 1.5 * wz_sq
            + 0.8 * wxy_sq
            + 3.0 * foot_v_xy_sq
            + sep_cost
            + toe_cost
        ).clamp(0.0, 12.0)
        return raw * up_gate * h_gate * no_push


class StandingNeckGuard(ManagerTermBase):
    """直立态防主动低头砸地惩罚（非负费用，配负权重；推扰恢复窗内依然生效，倒地免罚）。

    - 解决实机前推头部时策略把颈部主动猛甩至 -130°..-167° 把头砸向地面的异常反射；
    - 以相对 head_pose 指令的偏差计费：合法响应低头指令零罚，仰头/拉回抗推零罚；
    - 留出 0.25 rad (14.3°) 自然顺应死区，仅对超出死区的颈部下冲与主动下甩指令施加线性+二次重罚；
    - 严格门控于躯干直立（35°→15°、高度 -30mm→-10mm），倒地起身 100% 零侵入，且严格左右对称。
    """

    def __init__(self, cfg, env) -> None:
        del cfg
        super().__init__(env)
        self._hub = get_ground_hub(env)
        action_term = env.action_manager.get_term("joint_pos")
        names = list(action_term.target_names)
        target_ids = list(action_term.target_ids)
        if "neck_pitch" not in names:
            raise ValueError("StandingNeckGuard 需要 neck_pitch 关节")
        self._neck_act_id = names.index("neck_pitch")
        self._neck_jnt_id = int(target_ids[self._neck_act_id])
        self._up_lo = math.cos(math.radians(35.0))
        self._up_hi = math.cos(math.radians(15.0))
        self._deadband_rad = 0.25  # 14.3 deg natural compliance under head push
        env.stand_com_neck_guard = self

    def __call__(self, env) -> torch.Tensor:
        snap = self._hub.read(env)
        robot = env.scene["robot"]
        cmd_neck = env.command_manager.get_command("head_pose")[:, 0]
        actual_neck = (
            robot.data.joint_pos[:, self._neck_jnt_id]
            - robot.data.default_joint_pos[:, self._neck_jnt_id]
        )
        act_neck = env.action_manager.action[:, self._neck_act_id]

        # 负向为前倾低头方向；仅惩罚低于 (cmd_neck - 0.25 rad) 的异常下冲与主动下甩。
        pos_dive = (cmd_neck - actual_neck - self._deadband_rad).clamp_min(0.0) / 0.25
        cmd_dive = (cmd_neck - act_neck - self._deadband_rad).clamp_min(0.0) / 0.25
        raw = (pos_dive + pos_dive.square() + 0.8 * cmd_dive.square()).clamp(0.0, 12.0)

        up_gate = _smoothstep(snap["up"], self._up_lo, self._up_hi)
        h_gate = _smoothstep(snap["height"], snap["target_h"] - 0.030, snap["target_h"] - 0.010)
        # 仅在站立起姿或已确认站稳后生效，100% 豁免倒地起身过渡期的颈部摆动。
        if hasattr(env, "stand_com_reset") and hasattr(env, "stand_com_recovery"):
            active_stand = (
                (env.stand_com_reset.bucket == BUCKET_STANDING)
                | env.stand_com_recovery.stance_confirmed
            ).float()
        else:
            active_stand = torch.ones_like(up_gate)
        return raw * up_gate * h_gate * active_stand


def stage0_bootstrap_fall(
    env,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    max_tilt_rad: float = BOOTSTRAP_FALL_TILT_RAD,
    min_height: float = BOOTSTRAP_FALL_MIN_HEIGHT,
) -> torch.Tensor:
    """仅 Stage 0（纯站+坐冷启动）生效的跌倒提前终止；一旦进入 Stage 1 立即关闭。"""
    if not getattr(env, "stand_com_fall_termination_enabled", False):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    asset = env.scene[asset_cfg.name]
    up = -asset.data.projected_gravity_b[:, 2]
    height = asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    return (up < math.cos(max_tilt_rad)) | (height < min_height)


def finite_state_blowup(
    env,
    max_joint_pos_rad: float = 15.0,
    max_vel: float = 150.0,
    max_height_m: float = 5.0,
) -> torch.Tensor:
    """兜底拦截未触发 NaN 的有限数值物理/关节发散，在极端异常步立刻重置该环境。"""
    qpos = env.sim.data.qpos
    qvel = env.sim.data.qvel
    bad_joint = qpos[:, 7:].abs().amax(dim=-1) > max_joint_pos_rad
    bad_vel = qvel.abs().amax(dim=-1) > max_vel
    bad_height = (qpos[:, 2] - env.scene.env_origins[:, 2]).abs() > max_height_m
    return bad_joint | bad_vel | bad_height


def diagnostic_metric(env, name: str) -> torch.Tensor:
    """统一读取支撑清洁度、分期里程碑、软/严双口径越尾与硬件冲击诊断指标。"""
    if name == "clean_stance":
        return get_ground_hub(env).read(env)["clean_stance"].float()
    if name == "non_sole_n":
        return get_ground_hub(env).read(env)["non_sole_n"]
    if name == "upper_foot_n":
        return get_ground_hub(env).read(env)["upper_foot_n"]
    if name == "handoff_paid":
        return env.stand_com_recovery.handoff_paid.float()
    if name == "stance_confirmed":
        return env.stand_com_recovery.stance_confirmed.float()
    if name == "stance_hold_paid":
        return env.stand_com_recovery.stance_hold_paid.float()
    if name == "fallback_returns":
        return env.stand_com_recovery.returns.float()
    if name == "fallback_dwell_s":
        return env.stand_com_recovery.dwell_s
    if name == "tail_soft_crossed":
        return env.stand_com_tail.crossed.float()
    if name == "tail_strict_viol":
        return env.stand_com_strict_tail.violated.float()
    if name == "tail_max_reverse_deg":
        return torch.rad2deg(torch.asin(env.stand_com_strict_tail.max_reverse_sin.clamp(0.0, 1.0)))
    if name == "prone_peak_excess_g":
        return env.stand_com_prone_impact.peak_excess_g
    if name == "side_supine_peak_excess_g":
        return env.stand_com_side_supine_impact.peak_excess_g
    if name == "head_falls":
        return env.stand_com_head_protection.falls
    if name == "head_peak_n":
        return env.stand_com_head_protection.head_peak_n
    if name == "topple_rate":
        return env.stand_com_topple.toppled.float()
    raise ValueError(f"未知 stand_com 诊断指标: {name}")
