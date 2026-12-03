#!/usr/bin/env python3
"""CPU MuJoCo + BAM M6 批量评测 RDK_Dino 坐站（SitStand）ONNX 策略。

覆盖：
  1. 坐起两轮循环矩阵：标称 7.7 V / 塑料外壳低摩擦（PLA 0.15–0.30）vs 橡胶 1.0 / 实称 895 g /
     低供电大压降（7.0 / 6.5 / 6.4 V）/ IMU ±5° 偏置 / 编码器零偏 / 复合极端压力工况；
  2. 坐姿 4 轴头控急动与带头偏起立（统计后仰占比、最大后仰角、颈部力矩均值/峰值）；
  3. 坐姿后仰踢恢复（-1.5 / -2.5 / -3.5 rad/s）与站姿四向抗推；
  4. 可选与行走策略（velocity.onnx）的双向交接测试。

无 mjlab/warp 重依赖，支持多进程并行，适合续训后挑点验收。

示例：
  uv run python scripts/eval_rdk_dino_sitstand.py training/rdk_dino/policies/sitstand.onnx --quick
  uv run python scripts/eval_rdk_dino_sitstand.py logs/.../sitstand-96400.onnx logs/.../sitstand-96500.onnx --workers 8
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import csv
from dataclasses import asdict, dataclass
import io
import json
import math
import os
from pathlib import Path
import sys
import time

import mujoco
import numpy as np
import onnxruntime as ort

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from infer_policy import load_mujoco_with_bam  # noqa: E402
from mjlab_microduck.rdk_dino.cpu_actuator import load_rdk_dino_model  # noqa: E402
from mjlab_microduck.rdk_dino.robot import resources as dino_res  # noqa: E402
from mjlab_microduck.rdk_dino.robot.contact_profiles import apply_contact_profile  # noqa: E402
from mjlab_microduck.rdk_dino.robot.rdk_dino_contact import (  # noqa: E402
    BACK_HORN_GEOMS,
    FOOT_PAD_GEOMS,
    SHELL_GROUND_CONTACT_GEOMS,
)

PHYSICS_DT = 0.005
DECIMATION = 4
CONTROL_DT = PHYSICS_DT * DECIMATION
KP_FW = 15.0
VIN_MIN = 6.0
SITTING_HEIGHT = 0.0605
DEFAULT_VELOCITY_POLICY = REPO_ROOT / "training/rdk_dino/policies/velocity.onnx"

REAR_GEOMS = (
    "trunk_shell_left_rear_collision",
    "trunk_shell_right_rear_collision",
    "trunk_base_ground_collision",
    *BACK_HORN_GEOMS,
)


def quantize_position_targets(targets: np.ndarray) -> np.ndarray:
    """与板端一致的 4096 计数位置目标量化（避免引入 torch/mjlab 依赖）。"""
    counts = np.clip(np.floor(4096.0 * (math.pi - targets) / math.tau + 0.5), 0.0, 4095.0)
    return math.pi - counts * math.tau / 4096.0


@dataclass(frozen=True)
class CycleScenario:
    name: str
    voltage: float
    sag: float
    motor_lag: int
    imu_lag: int
    foot_mu: float
    shell_mu: float
    extra_mass_g: float
    imu_pitch_deg: float
    enc_bias_std: float


QUICK_SCENARIOS: tuple[CycleScenario, ...] = (
    CycleScenario("nom_PLA0.30_876g",      7.7, 0.10, 4, 0, 1.0, 0.30,  0.0,  0.0, 0.000),
    CycleScenario("895g_PLA0.25_7.0V",     7.0, 0.15, 5, 1, 0.5, 0.25, 19.2,  0.0, 0.000),
    CycleScenario("lowV_6.5V_shell1.0",    6.5, 0.20, 6, 1, 0.4, 1.00,  0.0,  0.0, 0.000),
    CycleScenario("lowV_6.5V_PLA0.25_895", 6.5, 0.20, 6, 1, 0.5, 0.25, 19.2,  0.0, 0.000),
    CycleScenario("IMU-5_895g_7.7V",       7.7, 0.10, 4, 0, 0.6, 0.30, 19.2, -5.0, 0.000),
    CycleScenario("harsh_6.8V_IMU-5_895",  6.8, 0.15, 5, 1, 0.5, 0.20, 19.2, -5.0, 0.010),
    CycleScenario("harsh_6.5V_IMU-5_895",  6.5, 0.20, 6, 1, 0.5, 0.25, 19.2, -5.0, 0.000),
)

FULL_SCENARIOS: tuple[CycleScenario, ...] = (
    CycleScenario("nom_shell1.0_876g",     7.7, 0.10, 4, 0, 1.0, 1.00,  0.0,  0.0, 0.000),
    CycleScenario("nom_PLA0.30_876g",      7.7, 0.10, 4, 0, 1.0, 0.30,  0.0,  0.0, 0.000),
    CycleScenario("nom_PLA0.15_876g",      7.7, 0.10, 4, 0, 0.5, 0.15,  0.0,  0.0, 0.000),
    CycleScenario("895g_PLA0.30_7.7V",     7.7, 0.10, 4, 0, 0.6, 0.30, 19.2,  0.0, 0.000),
    CycleScenario("895g_PLA0.15_7.7V",     7.7, 0.10, 4, 0, 0.5, 0.15, 19.2,  0.0, 0.000),
    CycleScenario("895g_PLA0.25_7.0V",     7.0, 0.15, 5, 1, 0.5, 0.25, 19.2,  0.0, 0.000),
    CycleScenario("lowV_6.5V_shell1.0",    6.5, 0.20, 6, 1, 0.4, 1.00,  0.0,  0.0, 0.000),
    CycleScenario("lowV_6.5V_PLA0.30",     6.5, 0.20, 6, 1, 0.5, 0.30,  0.0,  0.0, 0.000),
    CycleScenario("lowV_6.5V_PLA0.25_895", 6.5, 0.20, 6, 1, 0.5, 0.25, 19.2,  0.0, 0.000),
    CycleScenario("lowV_6.4V_PLA0.20_895", 6.4, 0.20, 6, 1, 0.4, 0.20, 19.2,  0.0, 0.000),
    CycleScenario("IMU-5_895g_7.7V",       7.7, 0.10, 4, 0, 0.6, 0.30, 19.2, -5.0, 0.000),
    CycleScenario("IMU+5_895g_7.7V",       7.7, 0.10, 4, 0, 0.6, 0.30, 19.2, +5.0, 0.000),
    CycleScenario("encBias_7.0V_IMU-3",    7.0, 0.15, 5, 1, 0.5, 0.25, 19.2, -3.0, 0.015),
    CycleScenario("harsh_6.8V_IMU-5_895",  6.8, 0.15, 5, 1, 0.5, 0.20, 19.2, -5.0, 0.010),
    CycleScenario("harsh_6.5V_IMU-5_895",  6.5, 0.20, 6, 1, 0.5, 0.25, 19.2, -5.0, 0.000),
    CycleScenario("harsh_6.5V_PLA0.15_enc",6.5, 0.20, 6, 1, 0.4, 0.15, 19.2, -5.0, 0.015),
    CycleScenario("harsh_6.4V_PLA0.15_enc",6.4, 0.20, 6, 1, 0.4, 0.15, 19.2, -3.0, 0.015),
)

_WORKER_PLANT: SitStandPlant | None = None
_WORKER_POLICIES: dict[str, LoadedPolicy] = {}


class LoadedPolicy:
    """加载并校验 61D->14D RDK_Dino ONNX 策略。"""

    def __init__(self, path: str | Path, joint_names: list[str], home: np.ndarray):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.path = str(path)
        self.session = ort.InferenceSession(self.path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.inp = self.session.get_inputs()[0]
        self.out = self.session.get_outputs()[0]
        if self.inp.shape != [1, 61] or self.out.shape != [1, 14]:
            raise ValueError(f"{path}: expected 61D->14D, got {self.inp.shape}->{self.out.shape}")
        self.meta = self.session.get_modelmeta().custom_metadata_map
        if self.meta.get("joint_names", "").split(",") != joint_names:
            raise ValueError(f"{path}: ONNX joint_names mismatch")
        self.home = np.fromstring(self.meta["default_joint_pos"], sep=",", dtype=np.float64)
        self.reference = np.fromstring(
            self.meta.get("policy_joint_reference", self.meta["default_joint_pos"]),
            sep=",",
            dtype=np.float64,
        )
        np.testing.assert_allclose(self.home, home, rtol=0.0, atol=1e-6)
        self.scale = float(self.meta.get("action_scale", "1.0"))

    def infer(self, obs: np.ndarray) -> np.ndarray:
        action = self.session.run([self.out.name], {self.inp.name: obs[None].astype(np.float32)})[0][0]
        if not np.isfinite(action).all():
            raise ValueError(f"{self.path}: non-finite policy output")
        return action.astype(np.float64)


class SitStandPlant:
    """可复用的 RDK_Dino ground-contact + BAM M6 仿真环境（支持无累积参数覆写）。"""

    def __init__(self):
        spec = mujoco.MjSpec.from_file(str(dino_res.SCENE_XML))
        apply_contact_profile(spec, rdk_dino=True, profile="ground", shell_friction=0.30)
        opt = spec.option
        opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
        opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
        opt.impratio = 1.0
        opt.iterations = 30
        opt.ls_iterations = 50
        opt.ls_tolerance = 0.01

        bam_model = load_rdk_dino_model(KP_FW, 7.7, None)
        with contextlib.redirect_stdout(io.StringIO()):
            self.model, self.data, self.ctrl, _ = load_mujoco_with_bam(
                spec, bam_model, PHYSICS_DT, 0.1, VIN_MIN
            )
        m = self.model
        self.kt = float(bam_model.kt.value)
        self.R = float(bam_model.R.value)
        self.nom_mass = m.body_mass.copy()
        self.nom_inertia = m.body_inertia.copy()
        self.nom_friction = m.geom_friction.copy()

        self.trunk_id = m.body("trunk_base").id
        self.scale_body_ids = [m.body(b).id for b in ("trunk_base", "rear_module", "head_roll")]
        self.root_q = int(m.jnt_qposadr[m.body_jntadr[self.trunk_id]])
        self.root_v = int(m.jnt_dofadr[m.body_jntadr[self.trunk_id]])
        jids = m.actuator_trnid[:, 0]
        self.joint_names = [m.joint(int(j)).name for j in jids]
        self.qids = m.jnt_qposadr[jids]
        self.vids = m.jnt_dofadr[jids]
        self.bounds = m.jnt_range[jids].copy()
        self.floor_id = m.geom("ground").id
        self.foot_geom_ids = [m.geom(name).id for name in FOOT_PAD_GEOMS]
        self.shell_geom_ids = [m.geom(name).id for name in SHELL_GROUND_CONTACT_GEOMS]
        self.head_idx = [self.joint_names.index(n) for n in ("neck_pitch", "head_pitch", "head_yaw", "head_roll")]
        self.neck_idx = self.joint_names.index("neck_pitch")

        home_dict = dino_res.home_joint_positions()
        self.home = np.array([home_dict[n] for n in self.joint_names], dtype=np.float64)

        neck_id = m.body("neck_pitch").id
        self.head_geom_ids = set()
        for gid, bid in enumerate(m.geom_bodyid):
            cur = int(bid)
            while cur != 0 and cur != neck_id:
                cur = int(m.body_parentid[cur])
            if cur == neck_id:
                self.head_geom_ids.add(gid)

        self.rear_geom_ids = {m.geom(n).id for n in REAR_GEOMS}
        self._vel_buf = np.zeros(6)
        self._force_buf = np.zeros(6)

    def configure(self, *, voltage: float, sag: float, foot_mu: float, shell_mu: float, extra_mass_g: float) -> None:
        m = self.model
        m.body_mass[:] = self.nom_mass
        m.body_inertia[:] = self.nom_inertia
        if extra_mass_g != 0.0:
            cur = sum(float(m.body_mass[b]) for b in self.scale_body_ids)
            factor = (cur + extra_mass_g * 1e-3) / cur
            for b in self.scale_body_ids:
                m.body_mass[b] *= factor
                m.body_inertia[b] *= factor
        mujoco.mj_setConst(m, self.data)
        m.geom_friction[:] = self.nom_friction
        for gid in self.foot_geom_ids:
            m.geom_friction[gid, 0] = foot_mu
        for gid in self.shell_geom_ids:
            m.geom_friction[gid, 0] = shell_mu
        self.ctrl.model.actuator.vin = voltage
        self.ctrl.nominal_vin = voltage
        self.ctrl.vin_drop_gain = sag
        flim = voltage * self.kt / self.R
        m.actuator_forcerange[:, 0] = -flim
        m.actuator_forcerange[:, 1] = flim

    def reset(
        self,
        *,
        motor_lag: int,
        imu_lag: int,
        seed: int,
        imu_pitch_deg: float = 0.0,
        enc_bias_std: float = 0.0,
    ) -> None:
        m, d = self.model, self.data
        m.dof_damping[self.vids] = 0.0
        m.dof_frictionloss[self.vids] = 0.0
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        d.ctrl.fill(0.0)
        rng = np.random.default_rng(seed)
        if seed != 0:
            d.qpos[self.qids] += rng.uniform(-0.012, 0.012, 14)
            d.qpos[self.root_q + 2] += rng.uniform(0.0, 0.003)
            d.qvel[self.root_v : self.root_v + 2] = rng.uniform(-0.025, 0.025, 2)
        mujoco.mj_forward(m, d)
        self.ctrl.reset(d.qpos)
        self.ctrl.model.actuator.reset()
        self.ctrl.last_ts = d.time
        start = d.qpos[self.qids].copy()
        self.goals = deque([start] * (motor_lag + 1), maxlen=motor_lag + 1)
        self.imu_hist = deque(maxlen=imu_lag + 1)
        self.last_vel = d.qvel[self.vids].copy()
        self.last_action = np.zeros(14, dtype=np.float64)
        self.enc_bias = (
            rng.uniform(-enc_bias_std, enc_bias_std, 14) if enc_bias_std > 0 else np.zeros(14)
        )
        th = math.radians(imu_pitch_deg)
        c, s = math.cos(th), math.sin(th)
        self.imu_rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)

    def _imu_sample(self) -> np.ndarray:
        m, d = self.model, self.data
        r = d.xmat[self.trunk_id].reshape(3, 3)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.trunk_id, self._vel_buf, 0)
        return np.r_[self.imu_rot @ (r.T @ self._vel_buf[:3]), self.imu_rot @ (-r[2])]

    def step(self, policy: LoadedPolicy, sit_flag: float, head_cmd: np.ndarray | None = None) -> dict:
        m, d = self.model, self.data
        self.imu_hist.append(self._imu_sample())
        cmd = np.zeros(13, dtype=np.float64)
        cmd[0] = sit_flag
        if head_cmd is not None:
            cmd[3:7] = head_cmd
        obs = np.r_[
            self.imu_hist[0],
            (d.qpos[self.qids] + self.enc_bias) - policy.home,
            self.last_vel,
            self.last_action,
            cmd,
        ]
        self.last_vel = d.qvel[self.vids].copy()
        self.last_action = policy.infer(obs)
        raw = policy.reference + policy.scale * self.last_action
        target = quantize_position_targets(np.clip(raw, self.bounds[:, 0], self.bounds[:, 1]))

        head_touch = False
        rear_touch = False
        self_col_substeps = 0
        self_col_pairs: Counter[tuple[str, str]] = Counter()
        max_ncon = 0
        neck_tau = 0.0

        for _ in range(DECIMATION):
            self.goals.append(target)
            self.ctrl.q_target[:] = self.goals[0]
            self.ctrl.update()
            mujoco.mj_step(m, d)
            max_ncon = max(max_ncon, int(d.ncon))
            neck_tau = max(neck_tau, float(abs(d.actuator_force[self.neck_idx])))
            sc_this = False
            for ci in range(int(d.ncon)):
                c = d.contact[ci]
                a, b = int(c.geom1), int(c.geom2)
                if self.floor_id in (a, b):
                    other = b if a == self.floor_id else a
                    if other in self.head_geom_ids or other in self.rear_geom_ids:
                        mujoco.mj_contactForce(m, d, ci, self._force_buf)
                        if float(self._force_buf[0]) >= 0.05:
                            if other in self.head_geom_ids:
                                head_touch = True
                            if other in self.rear_geom_ids:
                                rear_touch = True
                elif m.geom_bodyid[a] != 0 and m.geom_bodyid[b] != 0:
                    sc_this = True
                    self_col_pairs[tuple(sorted((m.geom(a).name, m.geom(b).name)))] += 1
            if sc_this:
                self_col_substeps += 1

        mujoco.mj_forward(m, d)
        r = d.xmat[self.trunk_id].reshape(3, 3)
        z = float(d.xpos[self.trunk_id, 2])
        tilt = math.degrees(math.acos(np.clip(r[2, 2], -1.0, 1.0)))
        pitch = math.degrees(math.atan2(-r[2, 0], r[2, 2]))
        v = d.qvel[self.root_v : self.root_v + 3]
        settled = abs(v[2]) <= 0.05 and float(np.linalg.norm(v[:2])) <= 0.05
        q_cur = d.qpos[self.qids]
        head_target = self.home[self.head_idx] + (head_cmd if head_cmd is not None else 0.0)
        head_err_deg = float(np.rad2deg(np.mean(np.abs(q_cur[self.head_idx] - head_target))))
        yaw_deg = math.degrees(math.atan2(r[1, 0], r[0, 0]))
        return {
            "z_mm": z * 1e3,
            "x_mm": float(d.xpos[self.trunk_id, 0] * 1e3),
            "y_mm": float(d.xpos[self.trunk_id, 1] * 1e3),
            "yaw_deg": yaw_deg,
            "tilt_deg": tilt,
            "pitch_deg": pitch,
            "vz": float(v[2]),
            "seat_ok": bool(abs(z - SITTING_HEIGHT) <= 0.012 and tilt <= 25.0 and settled),
            "stand_ok": bool(z >= 0.095 and tilt <= 15.0 and settled),
            "head_err_deg": head_err_deg,
            "head_touch": head_touch,
            "rear_touch": rear_touch,
            "self_col_substeps": self_col_substeps,
            "self_col_pairs": self_col_pairs,
            "max_ncon": max_ncon,
            "neck_tau": neck_tau,
        }


def _worker_get(policy_path: str) -> tuple[SitStandPlant, LoadedPolicy]:
    global _WORKER_PLANT
    if _WORKER_PLANT is None:
        _WORKER_PLANT = SitStandPlant()
    if policy_path not in _WORKER_POLICIES:
        _WORKER_POLICIES[policy_path] = LoadedPolicy(
            policy_path, _WORKER_PLANT.joint_names, _WORKER_PLANT.home
        )
    return _WORKER_PLANT, _WORKER_POLICIES[policy_path]


def _eval_cycle_job(job: tuple) -> dict:
    policy_path, sc, seeds = job
    plant, pol = _worker_get(policy_path)
    plant.configure(
        voltage=sc.voltage,
        sag=sc.sag,
        foot_mu=sc.foot_mu,
        shell_mu=sc.shell_mu,
        extra_mass_g=sc.extra_mass_g,
    )
    tot = 2 * len(seeds)
    sit_pass = rise_pass = whole_pass = clean_pass = rear_sits = head_hits = tilt45 = sc_tot = max_ncon = 0
    max_rear = max_rise_tilt = max_drift = max_yaw = max_vz = 0.0
    sit_zs, stand_zs = [], []
    top_sc: Counter[tuple[str, str]] = Counter()

    for seed in seeds:
        plant.reset(
            motor_lag=sc.motor_lag,
            imu_lag=sc.imu_lag,
            seed=seed,
            imu_pitch_deg=sc.imu_pitch_deg,
            enc_bias_std=sc.enc_bias_std,
        )
        for _ in range(round(2.0 / CONTROL_DT)):
            init_f = plant.step(pol, 0.0, None)
        x0, y0, yaw0 = init_f["x_mm"], init_f["y_mm"], init_f["yaw_deg"]
        for _ in range(2):
            cyc_ok = cyc_clean = True
            for phase in ("sit", "rise"):
                flag = 1.0 if phase == "sit" else 0.0
                frames = []
                for _ in range(round(5.0 / CONTROL_DT)):
                    f = plant.step(pol, flag, None)
                    frames.append(f)
                    sc_tot += f["self_col_substeps"]
                    top_sc.update(f["self_col_pairs"])
                    max_ncon = max(max_ncon, f["max_ncon"])
                    if phase == "sit":
                        max_vz = max(max_vz, -f["vz"])
                tail = frames[-round(0.8 / CONTROL_DT) :]
                passed = all(fr["seat_ok" if phase == "sit" else "stand_ok"] for fr in tail)
                ht = any(fr["head_touch"] for fr in frames)
                lt = any(fr["tilt_deg"] >= 45.0 for fr in frames)
                rt = any(fr["rear_touch"] for fr in frames)
                if phase == "sit":
                    sit_pass += int(passed)
                    rear_sits += int(rt)
                    max_rear = max(max_rear, max(0.0, -min(fr["pitch_deg"] for fr in frames)))
                    sit_zs.append(frames[-1]["z_mm"])
                else:
                    rise_pass += int(passed)
                    max_rise_tilt = max(max_rise_tilt, max(fr["tilt_deg"] for fr in frames))
                    stand_zs.append(frames[-1]["z_mm"])
                head_hits += int(ht)
                tilt45 += int(lt)
                if not passed:
                    cyc_ok = False
                if not passed or ht or lt or rt:
                    cyc_clean = False
                end = frames[-1]
                max_drift = max(max_drift, math.hypot(end["x_mm"] - x0, end["y_mm"] - y0))
                dyaw = abs((end["yaw_deg"] - yaw0 + 180.0) % 360.0 - 180.0)
                max_yaw = max(max_yaw, dyaw)
            whole_pass += int(cyc_ok)
            clean_pass += int(cyc_clean)

    top_pair = (
        f"{top_sc.most_common(1)[0][0][0]}<>{top_sc.most_common(1)[0][0][1]}:{top_sc.most_common(1)[0][1]}"
        if top_sc
        else "none"
    )
    return {
        "policy": Path(policy_path).name,
        "policy_path": policy_path,
        "scenario": sc.name,
        "cycles": tot,
        "whole_pass": whole_pass,
        "clean_pass": clean_pass,
        "sit_pass": sit_pass,
        "rise_pass": rise_pass,
        "rear_sits": rear_sits,
        "head_hits": head_hits,
        "tilt45": tilt45,
        "max_rear_deg": round(max_rear, 1),
        "max_rise_tilt_deg": round(max_rise_tilt, 1),
        "sit_z_mm": round(float(np.mean(sit_zs)), 1),
        "stand_z_mm": round(float(np.mean(stand_zs)), 1),
        "max_drift_mm": round(max_drift, 1),
        "max_yaw_deg": round(max_yaw, 1),
        "max_down_vz": round(max_vz, 2),
        "self_col_substeps": sc_tot,
        "top_self_col": top_pair,
        "max_ncon": max_ncon,
    }


def _eval_head_and_disturbance_job(job: tuple) -> dict:
    policy_path, velocity_path = job
    plant, pol = _worker_get(policy_path)
    jerk_seq = (
        np.array([-0.8, -0.8, +1.2, +0.25]),
        np.array([+0.45, +0.8, -1.2, -0.25]),
        np.array([-0.9, +0.8, +1.2, -0.25]),
        np.array([+0.45, -0.8, -1.2, +0.25]),
        np.array([-1.0, -1.0,  0.0,  0.0]),
        np.array([+0.50, +1.0,  0.0,  0.0]),
        np.array([ 0.0,  0.0, +1.3, +0.28]),
        np.array([ 0.0,  0.0, -1.3, -0.28]),
        np.array([ 0.0,  0.0,  0.0,  0.0]),
    )
    head_reports = {}
    for label, V, sag, lag, imu_lag, extra_g in (
        ("7.7V_895g_PLA0.25", 7.7, 0.10, 4, 0, 19.2),
        ("6.5V_895g_PLA0.25", 6.5, 0.20, 6, 1, 19.2),
    ):
        plant.configure(voltage=V, sag=sag, foot_mu=0.5, shell_mu=0.25, extra_mass_g=extra_g)
        plant.reset(motor_lag=lag, imu_lag=imu_lag, seed=0)
        for _ in range(round(1.5 / CONTROL_DT)):
            plant.step(pol, 0.0, None)
        for _ in range(round(3.0 / CONTROL_DT)):
            f_sit = plant.step(pol, 1.0, None)
        jframes = []
        for hc in jerk_seq:
            for _ in range(round(0.6 / CONTROL_DT)):
                jframes.append(plant.step(pol, 1.0, hc))
        for _ in range(round(1.5 / CONTROL_DT)):
            jframes.append(plant.step(pol, 1.0, np.zeros(4)))
        rframes = [plant.step(pol, 0.0, np.zeros(4)) for _ in range(round(4.5 / CONTROL_DT))]
        head_reports[label] = {
            "sat_before_jerk": f_sit["seat_ok"],
            "seated_after_jerk": jframes[-1]["seat_ok"],
            "rise_after_jerk": all(fr["stand_ok"] for fr in rframes[-round(0.8 / CONTROL_DT) :]),
            "lean20_pct": round(100.0 * sum(fr["pitch_deg"] < -20.0 for fr in jframes) / len(jframes), 1),
            "max_rear_deg": round(max(0.0, -min(fr["pitch_deg"] for fr in jframes)), 1),
            "neck_tau_mean_nm": round(float(np.mean([fr["neck_tau"] for fr in jframes])), 3),
            "neck_tau_peak_nm": round(max(fr["neck_tau"] for fr in jframes), 3),
        }

    # Seated backward kicks at 7.7V & 6.8V (895g PLA 0.25)
    kick_reports = {}
    for label, V, sag, lag in (("7.7V_895g", 7.7, 0.10, 4), ("6.8V_895g", 6.8, 0.15, 5)):
        plant.configure(voltage=V, sag=sag, foot_mu=0.6, shell_mu=0.25, extra_mass_g=19.2)
        rec = {}
        for wy in (-1.5, -2.5, -3.5):
            plant.reset(motor_lag=lag, imu_lag=0, seed=0)
            for _ in range(round(1.5 / CONTROL_DT)):
                plant.step(pol, 0.0, None)
            for _ in range(round(3.0 / CONTROL_DT)):
                plant.step(pol, 1.0, None)
            r = plant.data.xmat[plant.trunk_id].reshape(3, 3)
            plant.data.qvel[plant.root_v + 3 : plant.root_v + 6] += r @ np.array([0.0, wy, 0.0])
            mujoco.mj_forward(plant.model, plant.data)
            post = [plant.step(pol, 1.0, None) for _ in range(round(4.0 / CONTROL_DT))]
            rec[f"wy={wy:+.1f}"] = {
                "recovered": all(fr["seat_ok"] for fr in post[-25:]),
                "max_rear_deg": round(max(0.0, -min(fr["pitch_deg"] for fr in post)), 1),
            }
        kick_reports[label] = rec

    handoff_reports = {}
    if velocity_path and Path(velocity_path).is_file():
        _, vel_pol = _worker_get(velocity_path)
        for label, V, sag, lag, imu_lag in (
            ("7.7V_895g", 7.7, 0.10, 4, 0),
            ("6.5V_895g", 6.5, 0.20, 6, 1),
        ):
            plant.configure(voltage=V, sag=sag, foot_mu=0.6, shell_mu=0.25, extra_mass_g=19.2)
            plant.reset(motor_lag=lag, imu_lag=imu_lag, seed=0)
            for _ in range(round(2.0 / CONTROL_DT)):
                plant.step(vel_pol, 0.0, None)
            sframes = [plant.step(pol, 1.0, None) for _ in range(round(4.5 / CONTROL_DT))]
            rframes = [plant.step(pol, 0.0, None) for _ in range(round(4.5 / CONTROL_DT))]
            q_mae = float(np.rad2deg(np.mean(np.abs(plant.data.qpos[plant.qids] - plant.home))))
            vback = [plant.step(vel_pol, 0.0, None) for _ in range(round(2.0 / CONTROL_DT))]
            handoff_reports[label] = {
                "vel_to_sit": all(fr["seat_ok"] for fr in sframes[-25:]),
                "rise": all(fr["stand_ok"] for fr in rframes[-25:]),
                "back_to_vel": all(fr["stand_ok"] for fr in vback[-25:]),
                "stand_q_mae_deg": round(q_mae, 2),
                "vel_return_max_tilt_deg": round(max(fr["tilt_deg"] for fr in vback), 1),
            }

    return {
        "policy": Path(policy_path).name,
        "policy_path": policy_path,
        "head_jerks": head_reports,
        "seated_kicks": kick_reports,
        "velocity_handoff": handoff_reports,
    }


def evaluate_policies(
    policy_paths: list[Path],
    *,
    quick: bool = False,
    workers: int = 1,
    velocity_policy: Path | None = DEFAULT_VELOCITY_POLICY,
) -> dict:
    scenarios = QUICK_SCENARIOS if quick else FULL_SCENARIOS
    seeds = (0, 42) if quick else (0, 7, 42)
    vel_str = str(velocity_policy) if velocity_policy and velocity_policy.is_file() else None
    cycle_jobs = [(str(p), sc, seeds) for sc in scenarios for p in policy_paths]
    extra_jobs = [(str(p), vel_str) for p in policy_paths]

    cycle_rows: list[dict] = []
    extra_rows: list[dict] = []
    if workers <= 1:
        cycle_rows = [_eval_cycle_job(j) for j in cycle_jobs]
        extra_rows = [_eval_head_and_disturbance_job(j) for j in extra_jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            cfuts = [ex.submit(_eval_cycle_job, j) for j in cycle_jobs]
            efuts = [ex.submit(_eval_head_and_disturbance_job, j) for j in extra_jobs]
            for fut in as_completed(cfuts):
                cycle_rows.append(fut.result())
            for fut in as_completed(efuts):
                extra_rows.append(fut.result())

    sc_order = {sc.name: idx for idx, sc in enumerate(scenarios)}
    pol_order = {str(p): idx for idx, p in enumerate(policy_paths)}
    cycle_rows.sort(key=lambda r: (sc_order[r["scenario"]], pol_order[r["policy_path"]]))
    extra_rows.sort(key=lambda r: pol_order[r["policy_path"]])
    return {"scenarios": [asdict(sc) for sc in scenarios], "cycles": cycle_rows, "extras": extra_rows}


def print_report(report: dict) -> None:
    print("=" * 100)
    print("RDK_Dino SitStand CPU MuJoCo + BAM M6 Evaluation")
    print("=" * 100)
    cur_sc = None
    for row in report["cycles"]:
        if row["scenario"] != cur_sc:
            cur_sc = row["scenario"]
            print(f"\n--- {cur_sc} ---")
        tot = row["cycles"]
        print(
            f"  {row['policy']:24s} | whole={row['whole_pass']}/{tot} clean={row['clean_pass']}/{tot} "
            f"(sit={row['sit_pass']}/{tot} rise={row['rise_pass']}/{tot}) "
            f"| rear={row['rear_sits']} head={row['head_hits']} t45={row['tilt45']} "
            f"| maxRear={row['max_rear_deg']:5.1f}° riseT={row['max_rise_tilt_deg']:5.1f}° "
            f"| z={row['sit_z_mm']:4.1f}/{row['stand_z_mm']:5.1f}mm "
            f"drift={row['max_drift_mm']:5.1f}mm yaw={row['max_yaw_deg']:4.1f}° "
            f"| sc={row['self_col_substeps']}({row['top_self_col']})"
        )

    print("\n" + "=" * 100)
    print("Summary by Policy (Cycles + Head Jerks + Kicks + Velocity Handoff)")
    print("=" * 100)
    for ex in report["extras"]:
        pol_cycles = [r for r in report["cycles"] if r["policy_path"] == ex["policy_path"]]
        tot_cyc = sum(r["cycles"] for r in pol_cycles)
        tot_whole = sum(r["whole_pass"] for r in pol_cycles)
        tot_clean = sum(r["clean_pass"] for r in pol_cycles)
        tot_sc = sum(r["self_col_substeps"] for r in pol_cycles)
        tot_head = sum(r["head_hits"] for r in pol_cycles)
        print(
            f"\n[{ex['policy']}] cycles: whole={tot_whole}/{tot_cyc} clean={tot_clean}/{tot_cyc} "
            f"head_hits={tot_head} total_self_col={tot_sc}"
        )
        for lbl, hr in ex["head_jerks"].items():
            print(
                f"  head_jerk {lbl:18s}: sat0={int(hr['sat_before_jerk'])} "
                f"endSeat={int(hr['seated_after_jerk'])} rise={int(hr['rise_after_jerk'])} "
                f"lean20={hr['lean20_pct']:4.1f}% maxRear={hr['max_rear_deg']:5.1f}° "
                f"neckTau={hr['neck_tau_mean_nm']:.3f}/{hr['neck_tau_peak_nm']:.3f}Nm"
            )
        for lbl, kr in ex["seated_kicks"].items():
            parts = [f"{k}:rec={int(v['recovered'])}({v['max_rear_deg']:.0f}°)" for k, v in kr.items()]
            print(f"  kicks     {lbl:18s}: {' | '.join(parts)}")
        for lbl, ho in ex["velocity_handoff"].items():
            print(
                f"  handoff   {lbl:18s}: vel->sit={int(ho['vel_to_sit'])} rise={int(ho['rise'])} "
                f"->vel={int(ho['back_to_vel'])} (qMAE={ho['stand_q_mae_deg']:.2f}°, "
                f"retMaxT={ho['vel_return_max_tilt_deg']:.1f}°)"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policies", type=Path, nargs="+", help="待评测的 SitStand ONNX 文件（支持多个对比）")
    parser.add_argument("--quick", action="store_true", help="快速 7 场景 × 2 种子冒烟评测")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(6, os.cpu_count() or 4),
        help="并行进程数（默认最多 6，设为 1 串行）",
    )
    parser.add_argument(
        "--velocity-policy",
        type=Path,
        default=DEFAULT_VELOCITY_POLICY,
        help="用于双向交接评测的 velocity.onnx（传入不存在路径或 --no-handoff 跳过）",
    )
    parser.add_argument("--no-handoff", action="store_true", help="跳过与 velocity.onnx 的交接评测")
    parser.add_argument("--json", type=Path, default=None, help="可选输出完整 JSON 报告路径")
    parser.add_argument("--csv", type=Path, default=None, help="可选输出场景循环 CSV 路径")
    args = parser.parse_args()
    for p in args.policies:
        if not p.is_file():
            parser.error(f"Policy ONNX not found: {p}")
    t0 = time.time()
    report = evaluate_policies(
        [p.resolve() for p in args.policies],
        quick=args.quick,
        workers=max(1, args.workers),
        velocity_policy=None if args.no_handoff else args.velocity_policy,
    )
    print_report(report)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.csv is not None and report["cycles"]:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(report["cycles"][0]))
            writer.writeheader()
            writer.writerows(report["cycles"])
    print(f"\nEvaluation finished in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
