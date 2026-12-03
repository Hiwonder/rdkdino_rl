"""RDK_Dino 综合从零起身配方的分桶进度追踪器与单一 7 阶段全耦合课程总线。

修复历史性能门控的两个关键短板：
1. 真正 0.5 s 干净站稳且无回倒判据：只把回合内达到 0.50 s 干净双足站稳（含脚背/护罩卸载）
   且之后未发生回倒（relapsed == False）的样本计为成功；
2. 单一阶段总线：所有起姿分布、跌倒终止开关、推扰、CoM/头 CoM/IMU/外壳摩擦 DR、
   头/躯干指令范围以及全部后置惩罚和精修权重均在晋升时原子同步，彻底消除模板课程脱节。
"""

from __future__ import annotations

from collections import deque
import math

import torch
from mjlab.managers import ManagerTermBase

from mjlab_microduck.tasks.mdp import randomize_bam_friction

from .reset import apply_imu_misalignment_stage, randomize_bam_kp_scale
from .rewards import SOLE_LOAD_N, get_ground_hub
from .stages import (
    BODY_POSE_RANGE_TIERS,
    BUCKET_NAMES,
    BUCKET_SUPINE_NEAR,
    HEAD_POSE_RANGE_TIERS,
    NUM_BUCKETS,
    STAGES,
    STEPS_PER_ITER,
    StageSpec,
)

WINDOW = 256
MIN_SAMPLES = 64
RELAPSE_UP_COS = math.cos(math.radians(35.0))

RATE_FIELDS: tuple[str, ...] = tuple(f"rate_{name}" for name in BUCKET_NAMES)
SCALAR_FIELDS: tuple[str, ...] = (
    "stage",
    "stage_iter",
    "gate_margin",
    "relapse_rate",
    "soft_tail_rate",
    "near_left_share",
    "near_rate_left",
    "near_rate_right",
    "near_tts",
    "near_vz",
)
PROGRESS_FIELDS: tuple[str, ...] = SCALAR_FIELDS + RATE_FIELDS


class StandComProgress(ManagerTermBase):
    """按 6 类起姿桶独立统计真正 0.5 s 干净站稳率、回倒率、越尾率、近中线左右分离率与空蹬诊断。"""

    def __init__(self, cfg, env) -> None:
        super().__init__(env)
        self.window = int(cfg.params.get("window", WINDOW))
        self.min_samples = int(cfg.params.get("min_samples", MIN_SAMPLES))
        n = env.num_envs
        dev = env.device

        # 自持有回合状态，不受 RewardManager 与 EventManager 复位先后顺序影响。
        self.live = torch.zeros(n, dtype=torch.bool, device=dev)
        self.bucket = torch.zeros(n, dtype=torch.long, device=dev)
        self.side = torch.zeros(n, dtype=torch.float32, device=dev)
        self.is_near = torch.zeros(n, dtype=torch.bool, device=dev)
        self.is_supine_or_side = torch.zeros(n, dtype=torch.bool, device=dev)
        self.stood = torch.zeros(n, dtype=torch.bool, device=dev)
        self.relapsed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.tail_crossed = torch.zeros(n, dtype=torch.bool, device=dev)

        self.tick = torch.zeros((), dtype=torch.long, device=dev)
        self.start_tick = torch.zeros(n, dtype=torch.long, device=dev)
        self.stand_tick = torch.full((n,), -1, dtype=torch.long, device=dev)
        self._near_vz_sum = torch.zeros((), device=dev)
        self._near_vz_n = torch.zeros((), dtype=torch.long, device=dev)

        self.stage = 0
        self.next_require: dict[str, float] = {}
        self.stage_step = 0

        self._success = [deque(maxlen=self.window) for _ in range(NUM_BUCKETS)]
        self._relapse = deque(maxlen=self.window)
        self._soft_tail = deque(maxlen=self.window)
        self._near_side = deque(maxlen=self.window)
        self._near_success = [deque(maxlen=self.window), deque(maxlen=self.window)]
        self._near_tts = deque(maxlen=self.window)
        self._near_vz_mean = 0.0
        self._cache = {field: torch.zeros(n, device=dev) for field in PROGRESS_FIELDS}
        env.stand_com_progress = self

    def reset(self, env_ids=None) -> None:
        """回合结算与新回合登记由 StandComGroundReset.on_reset 原子驱动，此处保持空操作。"""
        del env_ids

    def set_stage_meta(self, stage: int, next_require: dict[str, float]) -> None:
        self.stage = int(stage)
        self.next_require = dict(next_require)
        self.stage_step = int(self._env.common_step_counter)
        self._refresh()

    def on_reset(self, ids: torch.Tensor, buckets: torch.Tensor, side_sign: torch.Tensor) -> None:
        """在写入新起姿时结算这些环境上一回合的成绩，并登记新回合起姿桶与初始侧。"""
        if ids.numel() == 0:
            return
        env = self._env
        live = self.live[ids]
        if bool(live.any()):
            stood = self.stood[ids]
            relapsed = self.relapsed[ids]
            tail_crossed = self.tail_crossed[ids]
            # 统一合法成功判据：必须 0.5s 干净站稳、无回倒、且全过程未越尾。
            clean_success = stood & ~relapsed & ~tail_crossed
            stood_tick = self.stand_tick[ids]
            columns = torch.stack(
                (
                    clean_success.float(),
                    self.bucket[ids].float(),
                    self.side[ids].float(),
                    relapsed.float(),
                    self.is_supine_or_side[ids].float(),
                    tail_crossed.float(),
                    (stood_tick >= 0).float(),
                    (stood_tick.clamp(min=0) - self.start_tick[ids]).float() * float(env.step_dt),
                ),
                dim=1,
            )
            rows = columns[live].cpu().tolist()
            for ok, b_id, side, rel, sup_side, crossed, has_tts, tts in rows:
                self._record(
                    int(b_id),
                    bool(ok),
                    bool(rel),
                    bool(sup_side),
                    bool(crossed),
                    float(side),
                    tts if has_tts else -1.0,
                )

        count = int(self._near_vz_n.item())
        self._near_vz_mean = float(self._near_vz_sum.item()) / count if count > 0 else 0.0
        self._near_vz_sum.zero_()
        self._near_vz_n.zero_()
        self._refresh()

        self.live[ids] = True
        self.bucket[ids] = buckets
        self.side[ids] = side_sign
        self.is_near[ids] = buckets == BUCKET_SUPINE_NEAR
        self.is_supine_or_side[ids] = buckets >= 3
        self.stood[ids] = False
        self.relapsed[ids] = False
        self.tail_crossed[ids] = False
        self.stand_tick[ids] = -1
        self.start_tick[ids] = self.tick

    def _record(
        self,
        bucket_id: int,
        success: bool,
        relapsed: bool,
        is_supine_or_side: bool,
        tail_crossed: bool,
        side: float,
        tts: float,
    ) -> None:
        self._success[bucket_id].append(success)
        self._relapse.append(relapsed)
        if is_supine_or_side:
            self._soft_tail.append(tail_crossed)
        if bucket_id == BUCKET_SUPINE_NEAR:
            if side != 0.0:
                left = side > 0.0
                self._near_side.append(left)
                self._near_success[int(left)].append(success)
            if tts >= 0.0:
                self._near_tts.append(tts)

    @staticmethod
    def _mean(values: deque) -> float:
        return sum(values) / len(values) if values else -1.0

    def rate(self, bucket_name: str) -> float:
        return self._mean(self._success[BUCKET_NAMES.index(bucket_name)])

    def soft_tail_rate(self) -> float:
        return self._mean(self._soft_tail)

    def meets(
        self,
        require: dict[str, float],
        max_soft_tail_rate: float | None = None,
        min_samples: int | None = None,
    ) -> bool:
        needed = self.min_samples if min_samples is None else int(min_samples)
        for name, threshold in require.items():
            values = self._success[BUCKET_NAMES.index(name)]
            if len(values) < needed or self._mean(values) < threshold:
                return False
            if name == "supine_near":
                side_needed = max(1, needed // 2)
                for side_values in self._near_success:
                    if len(side_values) < side_needed or self._mean(side_values) < threshold:
                        return False
        if max_soft_tail_rate is not None:
            if len(self._soft_tail) < needed or self._mean(self._soft_tail) > max_soft_tail_rate:
                return False
        return True

    def gate_margin(self) -> float:
        if not self.next_require:
            return 1.0
        margins = [
            self._mean(self._success[BUCKET_NAMES.index(name)]) - threshold
            for name, threshold in self.next_require.items()
        ]
        if "supine_near" in self.next_require:
            thr = self.next_require["supine_near"]
            margins.extend(self._mean(side_vals) - thr for side_vals in self._near_success)
        return min(margins)

    def _refresh(self) -> None:
        values = {
            "stage": float(self.stage),
            "stage_iter": float((self._env.common_step_counter - self.stage_step) // STEPS_PER_ITER),
            "gate_margin": float(self.gate_margin()),
            "relapse_rate": float(self._mean(self._relapse)),
            "soft_tail_rate": float(self._mean(self._soft_tail)),
            "near_left_share": float(self._mean(self._near_side)),
            "near_rate_left": float(self._mean(self._near_success[1])),
            "near_rate_right": float(self._mean(self._near_success[0])),
            "near_tts": float(self._mean(self._near_tts)),
            "near_vz": float(self._near_vz_mean),
        }
        values.update({field: float(self.rate(field.removeprefix("rate_"))) for field in RATE_FIELDS})
        for field, val in values.items():
            self._cache[field].fill_(val)

    def __call__(self, env, **_ignored) -> torch.Tensor:
        """每控制步纯 GPU 更新：锁存 0.5s 干净站稳、检测站后回倒、累计近中线空蹬速度。"""
        self.tick += 1
        snap = get_ground_hub(env).read(env)
        if hasattr(env, "stand_com_recovery"):
            confirmed = env.stand_com_recovery.stance_confirmed & self.live
            self.stood |= confirmed
            first = confirmed & (self.stand_tick < 0)
            self.stand_tick = torch.where(first, self.tick.expand_as(first), self.stand_tick)

        # 确认站稳后若躯干明显倾倒（>35°）或非脚底重新承重（>=0.5 N），或护头判摔倒，均记为回倒。
        head_fell = (
            env.stand_com_head_protection.falls > 0
            if hasattr(env, "stand_com_head_protection")
            else torch.zeros_like(self.live)
        )
        relapse_now = self.stood & self.live & (
            (snap["up"] < RELAPSE_UP_COS) | (snap["non_sole_n"] >= SOLE_LOAD_N) | head_fell
        )
        self.relapsed |= relapse_now

        if hasattr(env, "stand_com_tail"):
            self.tail_crossed |= env.stand_com_tail.crossed & self.live

        active_near = self.is_near & ~self.stood & self.live
        self._near_vz_sum += (env.sim.data.qvel[:, 2].square() * active_near).sum()
        self._near_vz_n += active_near.sum()
        return self._cache["stage"]


def progress_metric(env, field: str) -> torch.Tensor:
    return env.stand_com_progress._cache[field]


def _has_event_term(env, name: str) -> bool:
    """兼容 mjlab EventManager.active_terms 返回 dict[EventMode, list[str]] 的查找。"""
    active = env.event_manager.active_terms
    if isinstance(active, dict):
        return any(name in names for names in active.values())
    return name in active


def apply_stage_to_env(env, stage: StageSpec) -> None:
    """将指定 StageSpec 的全部参数原子写入环境各管理器，确保零脱节。"""
    env.stand_com_stage = stage.stage_id
    env.stand_com_fall_termination_enabled = bool(stage.fall_termination_enabled)

    if hasattr(env, "stand_com_reset"):
        env.stand_com_reset.set_stage(stage.stage_id)

    # 1. 推扰幅度与间隔（周期强推 + 角速度冲击 + 站稳后中频标准推 + 持续外力推）。
    if _has_event_term(env, "push_robot"):
        p = float(stage.periodic_push_max)
        push_cfg = env.event_manager.get_term_cfg("push_robot")
        push_cfg.params["velocity_range"] = {
            "x": (-p, p),
            "y": (-p, p),
        }
        push_cfg.params["ang_vel_max"] = float(stage.periodic_push_ang_max)
        push_cfg.interval_range_s = tuple(stage.push_interval_s)
    if _has_event_term(env, "post_stance_standard_push"):
        lo, hi = stage.standard_push_range
        std_cfg = env.event_manager.get_term_cfg("post_stance_standard_push")
        std_cfg.params["min_speed"] = float(lo)
        std_cfg.params["max_speed"] = float(hi)
    if _has_event_term(env, "post_stance_sustained_push"):
        sus_cfg = env.event_manager.get_term_cfg("post_stance_sustained_push")
        sus_cfg.params["trunk_force_max"] = float(stage.sustained_trunk_force_max)
        sus_cfg.params["head_force_max"] = float(stage.sustained_head_force_max)
        sus_cfg.params["cooldown_scale"] = float(stage.sustained_cooldown_scale)
        sus_cfg.params["head_prob"] = float(stage.sustained_head_prob)
        if hasattr(env, "stand_com_sustained_push"):
            env.stand_com_sustained_push._cooldown_scale = float(stage.sustained_cooldown_scale)

    # 2. 质心与头部质心 DR 范围、BAM 关节摩擦/比例增益 DR、真生效 IMU 安装误差课程与观测噪声档位。
    if _has_event_term(env, "randomize_joint_friction"):
        f_range = tuple(float(x) for x in stage.joint_friction_scale_range)
        env.event_manager.get_term_cfg("randomize_joint_friction").params["scale_range"] = f_range
        randomize_bam_friction(env, None, scale_range=f_range)
    if _has_event_term(env, "randomize_bam_kp_scale"):
        kp_range = tuple(float(x) for x in stage.kp_scale_range)
        env.event_manager.get_term_cfg("randomize_bam_kp_scale").params["scale_range"] = kp_range
        randomize_bam_kp_scale(env, None, scale_range=kp_range)
    if _has_event_term(env, "randomize_com"):
        r = float(stage.com_range)
        env.event_manager.get_term_cfg("randomize_com").params["ranges"] = (-r, r)
    if _has_event_term(env, "randomize_head_com"):
        hr = float(stage.head_com_range)
        env.event_manager.get_term_cfg("randomize_head_com").params["ranges"] = (-hr, hr)
    apply_imu_misalignment_stage(env, stage.imu_max_deg)
    obs_noise_map = {
        "base_ang_vel": float(stage.gyro_noise_amp),
        "projected_gravity": float(stage.grav_noise_amp),
        "joint_pos": float(stage.qpos_noise_amp),
        "joint_vel": float(stage.qvel_noise_amp),
    }
    obs_mgr = getattr(env, "observation_manager", None)
    if obs_mgr is not None and "actor" in getattr(obs_mgr, "_group_obs_term_names", {}):
        for term_name, term_cfg in zip(
            obs_mgr._group_obs_term_names["actor"],
            obs_mgr._group_obs_term_cfgs["actor"],
            strict=False,
        ):
            if term_name in obs_noise_map and term_cfg.noise is not None:
                amp = obs_noise_map[term_name]
                if hasattr(term_cfg.noise, "n_min") and hasattr(term_cfg.noise, "n_max"):
                    term_cfg.noise.n_min = -amp
                    term_cfg.noise.n_max = amp
    env._stand_com_obs_noise_applied = obs_noise_map

    # 3. 头部与躯干命令采样范围。
    head_term = env.command_manager.get_term("head_pose")
    if head_term is not None:
        head_term.cfg.ranges = HEAD_POSE_RANGE_TIERS[stage.head_pose_tier]
    body_term = env.command_manager.get_term("body_pose")
    if body_term is not None:
        body_term.cfg.ranges = BODY_POSE_RANGE_TIERS[stage.body_pose_tier]

    # 4. 全部阶段联动奖励权重。
    weight_updates = {
        "action_rate_l2": stage.action_rate_weight,
        "dof_pos_limits": stage.dof_pos_limits_weight,
        "prone_trunk_impact": stage.prone_impact_weight,
        "side_supine_trunk_impact": stage.side_supine_impact_weight,
        "tail_midline_penalty": stage.tail_penalty_weight,
        "recovery_anti_fallback": stage.anti_fallback_weight,
        "head_impact_and_frontal_first_touch": stage.head_protection_weight,
        "body_pose_tracking": stage.body_tracking_weight,
        "height_stand_sharp": stage.height_sharp_weight,
        "upright_sharp": stage.upright_sharp_weight,
        "standing_composite": stage.standing_composite_weight,
        "arrival_damping": stage.arrival_damping_weight,
        "head_pose_bias": stage.head_pose_bias_weight,
        "joint_torque_rate_l2": stage.torque_rate_weight,
        "post_stance_topple_penalty": stage.post_stance_topple_weight,
        "idle_leg_stillness": stage.idle_stillness_weight,
        "standing_plant_penalty": stage.standing_plant_weight,
        "standing_neck_guard": stage.standing_neck_guard_weight,
    }
    for reward_name, weight in weight_updates.items():
        if reward_name in env.reward_manager.active_terms:
            env.reward_manager.get_term_cfg(reward_name).weight = float(weight)
    if "action_rate_l2" in env.reward_manager.active_terms:
        env.reward_manager.get_term_cfg("action_rate_l2").params["fallen_scale"] = float(
            stage.action_rate_fallen_scale
        )
    if "dof_pos_limits" in env.reward_manager.active_terms:
        env.reward_manager.get_term_cfg("dof_pos_limits").params["margin_rad"] = float(
            stage.target_limit_margin_rad
        )
    if "idle_leg_stillness" in env.reward_manager.active_terms:
        env.reward_manager.get_term_cfg("idle_leg_stillness").params["use_balance_gate"] = bool(
            stage.idle_stillness_balance_gate
        )


class StandComStageCurriculum(ManagerTermBase):
    """单一性能门控 7 阶段课程总线：达标或到达兜底步数即原子切换全部训练参数。"""

    def __init__(self, cfg, env) -> None:
        super().__init__(env)
        self.stages: tuple[StageSpec, ...] = tuple(cfg.params.get("stages", STAGES))
        self.min_samples = int(cfg.params.get("min_samples", MIN_SAMPLES))
        self.stage = 0
        self._value = torch.zeros(1, device=env.device)
        self._initialized = False
        env.stand_com_stage_bus = self

    def _sync_progress_meta(self, env) -> None:
        progress = getattr(env, "stand_com_progress", None)
        if progress is None:
            return
        next_req = (
            self.stages[self.stage + 1].require_dict
            if self.stage + 1 < len(self.stages)
            else {}
        )
        progress.set_stage_meta(self.stage, next_req)

    def _enter_stage(self, env, target_stage: int, reason: str) -> None:
        self.stage = int(target_stage)
        spec = self.stages[self.stage]
        apply_stage_to_env(env, spec)
        self._sync_progress_meta(env)
        self._value.fill_(float(self.stage))
        print(
            f"[stand_com_v2] iter={env.common_step_counter // STEPS_PER_ITER} "
            f"-> Stage {spec.stage_id} ({spec.name}, {reason}): "
            f"probs={spec.bucket_probs}, wide_min={spec.wide_supine_min_deg:.0f}deg, "
            f"fall_term={spec.fall_termination_enabled}, act_rate={spec.action_rate_weight:+.2f}, "
            f"lim={spec.dof_pos_limits_weight:+.1f}, prone={spec.prone_impact_weight:+.1f}, "
            f"side_sup={spec.side_supine_impact_weight:+.1f}, tail={spec.tail_penalty_weight:+.1f}, "
            f"imu={spec.imu_max_deg:.0f}deg, body_w={spec.body_tracking_weight:.1f}, "
            f"push={spec.periodic_push_max:.2f}/{spec.periodic_push_ang_max:.1f}@{spec.push_interval_s}, "
            f"wrench={spec.sustained_trunk_force_max:.1f}N/{spec.sustained_head_force_max:.1f}N, "
            f"topple={spec.post_stance_topple_weight:+.1f}, still={spec.idle_stillness_weight:+.2f}"
            f"(bg={spec.idle_stillness_balance_gate}), "
            f"plant={spec.standing_plant_weight:+.2f}, neck_g={spec.standing_neck_guard_weight:+.2f}, "
            f"fric={spec.joint_friction_scale_range}, kp={spec.kp_scale_range}, "
            f"cd={spec.sustained_cooldown_scale:.1f}x(hp={spec.sustained_head_prob:.2f}), "
            f"noise=({spec.gyro_noise_amp:.2f},{spec.grav_noise_amp:.2f},{spec.qpos_noise_amp:.3f},{spec.qvel_noise_amp:.2f})",
            flush=True,
        )

    def __call__(self, env, env_ids, **_ignored) -> torch.Tensor:
        del env_ids
        step = int(env.common_step_counter)
        if not self._initialized:
            # 续训恢复时自动追赶到 common_step_counter 已越过的最高兜底阶段。
            target = 0
            while target + 1 < len(self.stages) and step >= self.stages[target + 1].waive_step:
                target += 1
            self.stage = target
            apply_stage_to_env(env, self.stages[self.stage])
            self._sync_progress_meta(env)
            self._value.fill_(float(self.stage))
            self._initialized = True

        # 允许在续训或人工推进步数时顺次通过已满足兜底步数的阶段。
        while self.stage + 1 < len(self.stages):
            nxt = self.stages[self.stage + 1]
            if step < nxt.min_step:
                break
            waived = step >= nxt.waive_step
            progress = getattr(env, "stand_com_progress", None)
            passed = (
                progress is not None
                and progress.meets(nxt.require_dict, nxt.max_soft_tail_rate, self.min_samples)
            )
            if waived or passed:
                self._enter_stage(env, self.stage + 1, "waive_step" if waived else "metrics_passed")
            else:
                break

        return self._value
