#!/usr/bin/env python3
"""CPU MuJoCo + BAM M6 批量评测 RDK_Dino 跌倒起立（仰卧专项）ONNX 策略。

覆盖四类基础起姿（HOME / RDK_Dino 稳定坐姿 / 正俯卧）与仰卧多盆地矩阵
（倚尾半仰 -58°、尾尖临界 -90°、真仰卧 -115°/-130° × 双侧对称滚角 × 多档塑料外壳摩擦），
输出起立成功率、左右对称性、接触峰值（ncon / 头部触点数）、自碰撞与头部/背角/手指法向载荷。

示例：
  uv run python scripts/eval_rdk_dino_standup.py training/rdk_dino/policies/stand.onnx --quick
  uv run python scripts/eval_rdk_dino_standup.py logs/.../policy.onnx --shell-frictions 0.15,0.25,0.35,0.55
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np
import onnxruntime as ort

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from infer_policy import load_mujoco_with_bam  # noqa: E402
from mjlab_microduck.rdk_dino.cpu_actuator import load_rdk_dino_model  # noqa: E402
from mjlab_microduck.rdk_dino.robot import resources as dino_res  # noqa: E402
from mjlab_microduck.rdk_dino.robot.contact_profiles import apply_contact_profile  # noqa: E402
from mjlab_microduck.rdk_dino.robot.rdk_dino_contact import (  # noqa: E402
    BACK_HORN_GEOMS,
    FOOT_PAD_GEOMS,
    HAND_CONTACT_GEOMS,
    HEAD_GROUND_GEOMS,
)

PHYSICS_DT = 0.005
DECIMATION = 4
CONTROL_DT = PHYSICS_DT * DECIMATION

# 与 rdk_dino_standup_supine_env_cfg.py 保持一致，避免在 CPU 评测时触发 mjlab/warp 重导入。
RDK_DINO_SITTING_POSE = {
    "left_hip_yaw": 0.0,
    "left_hip_roll": 0.0,
    "left_hip_pitch": -0.62,
    "left_knee": 1.25,
    "left_ankle": 0.30,
    "neck_pitch": 0.411106851153,
    "head_pitch": 0.349747619638,
    "head_yaw": 0.0,
    "head_roll": 0.0,
    "right_hip_yaw": 0.0,
    "right_hip_roll": 0.0,
    "right_hip_pitch": 0.62,
    "right_knee": -1.25,
    "right_ankle": -0.30,
}


@dataclass
class CaseResult:
    shell_mu: float
    foot_mu: float
    bucket: str
    case_name: str
    pitch_deg: float
    roll_deg: float
    seed: int
    stood: bool
    rise_time_s: float | None
    end_z_mm: float
    end_tilt_deg: float
    max_ncon: int
    max_head_contacts: int
    self_col_substeps: int
    peak_head_force_bw: float
    peak_horn_force_bw: float
    peak_hand_force_bw: float
    top_self_collision: str


def _quat_from_axis_angle(axis, angle_rad: float) -> np.ndarray:
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_axisAngle2Quat(q, np.asarray(axis, dtype=np.float64), float(angle_rad))
    return q


def _quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = q[0]
    xyz = q[1:4]
    t = np.cross(xyz, v) * 2.0
    return v - w * t + np.cross(xyz, t)


def _place_flush_on_ground(model: mujoco.MjModel, data: mujoco.MjData, clearance: float = 0.001) -> None:
    """将当前姿态最低触地网格顶点贴齐地面以上 clearance 米，模拟 GroundedReset。"""
    mujoco.mj_forward(model, data)
    min_z = float("inf")
    for i in range(model.ngeom):
        if model.geom_bodyid[i] == 0:
            continue
        if not ((model.geom_contype[i] & 1) or (model.geom_conaffinity[i] & 1)):
            continue
        if model.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = int(model.geom_dataid[i])
        s, n = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        verts = model.mesh_vert[s : s + n]
        rot = data.geom_xmat[i].reshape(3, 3)
        lz = float(((verts @ rot[2]) + data.geom_xpos[i, 2]).min())
        if lz < min_z:
            min_z = lz
    if math.isfinite(min_z):
        data.qpos[2] += clearance - min_z
        mujoco.mj_forward(model, data)


def _build_dino_ground_sim(
    *, shell_mu: float, foot_mu: float, kp_fw: float, vin: float, vin_drop_gain: float | None
):
    spec = mujoco.MjSpec.from_file(str(dino_res.SCENE_XML))
    apply_contact_profile(spec, rdk_dino=True, profile="ground", shell_friction=shell_mu)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    spec.option.iterations = 10
    spec.option.ls_iterations = 20
    spec.option.ls_tolerance = 0.01
    bam_model = load_rdk_dino_model(kp_fw, vin, None)
    model, data, bam_ctrl, _ = load_mujoco_with_bam(
        spec, bam_model, PHYSICS_DT, vin_drop_gain, 6.0
    )
    pad_set = set(FOOT_PAD_GEOMS)
    for i in range(model.ngeom):
        if model.geom_bodyid[i] == 0:
            continue
        if model.geom(i).name in pad_set:
            model.geom_friction[i, 0] = foot_mu
    return model, data, bam_ctrl


def _load_policy(policy_path: Path, model: mujoco.MjModel):
    session = ort.InferenceSession(str(policy_path))
    in_info = session.get_inputs()[0]
    out_info = session.get_outputs()[0]
    if in_info.shape[-1] != 61 or out_info.shape[-1] != 14:
        raise ValueError(
            f"Expected 61D->14D policy contract, got {in_info.shape} -> {out_info.shape}"
        )
    meta = session.get_modelmeta().custom_metadata_map
    joints = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
    meta_joints = meta.get("joint_names", "")
    if meta_joints and meta_joints.split(",") != joints:
        raise ValueError(f"ONNX joint_names mismatch: {meta_joints} vs {joints}")
    if "default_joint_pos" in meta:
        home_joints = np.fromstring(meta["default_joint_pos"], sep=",", dtype=np.float32)
    else:
        home_map = dino_res.home_joint_positions()
        home_joints = np.array([home_map[name] for name in joints], dtype=np.float32)
    if "policy_joint_reference" in meta:
        action_ref = np.fromstring(meta["policy_joint_reference"], sep=",", dtype=np.float32)
    else:
        action_ref = home_joints.copy()
    action_scale = float(meta.get("action_scale", "1.0"))
    return session, in_info.name, out_info.name, home_joints, action_ref, action_scale


def run_single_case(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    bam_ctrl,
    policy_bundle,
    *,
    shell_mu: float,
    foot_mu: float,
    bucket: str,
    case_name: str,
    pitch_deg: float,
    roll_deg: float,
    duration_s: float,
    delay_steps: int,
    joint_noise_std: float,
    seed: int,
) -> CaseResult:
    session, in_name, out_name, home_joints, action_ref, action_scale = policy_bundle
    d0 = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, d0, model.key("home").id)
    home_q = d0.qpos.copy()
    stand_z_ref = float(home_q[2])
    jnames = [model.joint(i).name for i in range(1, model.njnt)]
    q_idx = [int(model.jnt_qposadr[model.actuator_trnid[i, 0]]) for i in range(model.nu)]
    v_idx = [int(model.jnt_dofadr[model.actuator_trnid[i, 0]]) for i in range(model.nu)]

    q = home_q.copy()
    rng = np.random.default_rng(seed)
    if bucket == "sit":
        for name, val in RDK_DINO_SITTING_POSE.items():
            q[7 + jnames.index(name)] = val
        q[2] = 0.08
    elif bucket in ("prone", "supine"):
        q_p = _quat_from_axis_angle([0.0, 1.0, 0.0], math.radians(pitch_deg))
        q_r = _quat_from_axis_angle([0.0, 0.0, 1.0], math.radians(roll_deg))
        mujoco.mju_mulQuat(q[3:7], q_p, q_r)
        q[2] = 0.25
        if joint_noise_std > 0.0:
            for i, qadr in enumerate(q_idx):
                jid = int(model.actuator_trnid[i, 0])
                lo, hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
                q[qadr] = float(np.clip(q[qadr] + rng.normal(0.0, joint_noise_std), lo + 0.03, hi - 0.03))

    model.dof_damping[bam_ctrl.dof_indexes] = 0.0
    model.dof_frictionloss[bam_ctrl.dof_indexes] = 0.0
    mujoco.mj_resetData(model, data)
    data.qpos[:] = q
    data.qvel[:] = 0.0
    if bucket != "home":
        _place_flush_on_ground(model, data, clearance=0.001)
    else:
        mujoco.mj_forward(model, data)
    bam_ctrl.reset(data.qpos)
    if hasattr(bam_ctrl.model.actuator, "reset"):
        bam_ctrl.model.actuator.reset()
    bam_ctrl.last_ts = data.time

    imu_ang_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
    imu_ang_adr = int(model.sensor_adr[imu_ang_id])
    imu_site_id = int(model.sensor_objid[imu_ang_id])
    trunk_id = model.body("trunk_base").id
    ground_id = model.geom("ground").id
    body_weight = mujoco.mj_getTotalmass(model) * abs(float(model.opt.gravity[2]))

    head_ids = {model.geom(name).id for name in HEAD_GROUND_GEOMS}
    horn_ids = {model.geom(name).id for name in BACK_HORN_GEOMS}
    hand_ids = {model.geom(name).id for name in HAND_CONTACT_GEOMS}

    last_action = np.zeros(14, dtype=np.float32)
    action_buf = [np.zeros(14, dtype=np.float32) for _ in range(delay_steps + 1)]
    buf_idx = 0
    prev_jvel = data.qvel[v_idx].copy().astype(np.float32)
    zero_cmd = np.zeros(13, dtype=np.float32)
    world_g = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    c_force = np.zeros(6, dtype=np.float64)

    n_steps = int(round(duration_s / CONTROL_DT))
    tail_steps = max(1, int(round(0.5 / CONTROL_DT)))
    confirm_steps = max(1, int(round(0.2 / CONTROL_DT)))
    z_thresh = stand_z_ref - 0.015

    tilts = []
    zs = []
    stand_streak = 0
    rise_time_s = None
    max_ncon = 0
    max_head_contacts = 0
    self_col_substeps = 0
    self_col_pairs: dict[tuple[str, str], int] = {}
    peak_head_n = 0.0
    peak_horn_n = 0.0
    peak_hand_n = 0.0

    for step in range(n_steps):
        raw_gyro = data.sensordata[imu_ang_adr : imu_ang_adr + 3]
        site_to_world = data.site_xmat[imu_site_id].reshape(3, 3)
        body_to_world = data.xmat[trunk_id].reshape(3, 3)
        ang_vel = (body_to_world.T @ (site_to_world @ raw_gyro)).astype(np.float32)
        proj_g = _quat_rotate_inverse(data.xquat[trunk_id].astype(np.float32), world_g)
        jpos_rel = data.qpos[q_idx].astype(np.float32) - home_joints
        obs = np.concatenate([ang_vel, proj_g, jpos_rel, prev_jvel, last_action, zero_cmd])[None, :]
        action = session.run([out_name], {in_name: obs})[0][0].astype(np.float32)
        last_action = action.copy()
        prev_jvel = data.qvel[v_idx].copy().astype(np.float32)

        for _ in range(DECIMATION):
            action_buf[buf_idx] = action.copy()
            delayed = action_buf[(buf_idx - delay_steps) % len(action_buf)]
            buf_idx = (buf_idx + 1) % len(action_buf)
            bam_ctrl.q_target[:] = action_ref + delayed * action_scale
            bam_ctrl.update()
            mujoco.mj_step(model, data)

            max_ncon = max(max_ncon, int(data.ncon))
            head_c = 0
            head_f = 0.0
            horn_f = 0.0
            hand_f = 0.0
            had_sc = False
            for ci in range(int(data.ncon)):
                c = data.contact[ci]
                g1, g2 = int(c.geom1), int(c.geom2)
                if ground_id not in (g1, g2):
                    if c.dist < -1e-4:
                        had_sc = True
                        pair = tuple(sorted((model.geom(g1).name, model.geom(g2).name)))
                        self_col_pairs[pair] = self_col_pairs.get(pair, 0) + 1
                    continue
                other = g2 if g1 == ground_id else g1
                if other in head_ids or other in horn_ids or other in hand_ids:
                    mujoco.mj_contactForce(model, data, ci, c_force)
                    fn = abs(float(c_force[0]))
                    if other in head_ids:
                        head_c += 1
                        head_f += fn
                    elif other in horn_ids:
                        horn_f += fn
                    elif other in hand_ids:
                        hand_f += fn
            if had_sc:
                self_col_substeps += 1
            max_head_contacts = max(max_head_contacts, head_c)
            peak_head_n = max(peak_head_n, head_f)
            peak_horn_n = max(peak_horn_n, horn_f)
            peak_hand_n = max(peak_hand_n, hand_f)

        u = float(data.xmat[trunk_id].reshape(3, 3)[2, 2])
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, u))))
        z_now = float(data.qpos[2])
        tilts.append(tilt)
        zs.append(z_now)
        if tilt < 20.0 and z_now >= z_thresh:
            stand_streak += 1
            if rise_time_s is None and stand_streak >= confirm_steps:
                rise_time_s = (step + 1 - confirm_steps + 1) * CONTROL_DT
        else:
            stand_streak = 0

    end_tilt = float(np.mean(tilts[-tail_steps:]))
    end_z = float(np.mean(zs[-tail_steps:]))
    stood = end_tilt < 20.0 and end_z >= z_thresh
    top_sc = ""
    if self_col_pairs:
        pair, count = max(self_col_pairs.items(), key=lambda kv: kv[1])
        top_sc = f"{pair[0]}<->{pair[1]}({count})"

    return CaseResult(
        shell_mu=shell_mu,
        foot_mu=foot_mu,
        bucket=bucket,
        case_name=case_name,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        seed=seed,
        stood=stood,
        rise_time_s=rise_time_s,
        end_z_mm=end_z * 1000.0,
        end_tilt_deg=end_tilt,
        max_ncon=max_ncon,
        max_head_contacts=max_head_contacts,
        self_col_substeps=self_col_substeps,
        peak_head_force_bw=peak_head_n / body_weight,
        peak_horn_force_bw=peak_horn_n / body_weight,
        peak_hand_force_bw=peak_hand_n / body_weight,
        top_self_collision=top_sc,
    )


def build_case_list(supine_pitches: list[float], supine_rolls: list[float], include_base: bool):
    cases = []
    if include_base:
        cases.extend([
            ("home", "HOME", 0.0, 0.0),
            ("sit", "SIT", 0.0, 0.0),
            ("prone", "PRONE", 90.0, 0.0),
        ])
    for pitch in supine_pitches:
        for roll in supine_rolls:
            cases.append(("supine", f"SUPINE_p{int(round(pitch)):+d}_r{int(round(roll)):+d}", pitch, roll))
    return cases


def _parse_float_list(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def summarize_results(results: list[CaseResult]) -> dict:
    by_mu = {}
    for mu in sorted({r.shell_mu for r in results}):
        sub = [r for r in results if r.shell_mu == mu]
        sup = [r for r in sub if r.bucket == "supine"]
        left = [r for r in sup if r.roll_deg < 0]
        center = [r for r in sup if r.roll_deg == 0]
        right = [r for r in sup if r.roll_deg > 0]
        by_mu[f"{mu:.2f}"] = {
            "total_rate": sum(r.stood for r in sub) / max(1, len(sub)),
            "supine_rate": sum(r.stood for r in sup) / max(1, len(sup)),
            "supine_left_rate": sum(r.stood for r in left) / max(1, len(left)) if left else None,
            "supine_center_rate": sum(r.stood for r in center) / max(1, len(center)) if center else None,
            "supine_right_rate": sum(r.stood for r in right) / max(1, len(right)) if right else None,
            "max_ncon": max((r.max_ncon for r in sub), default=0),
            "max_head_contacts": max((r.max_head_contacts for r in sub), default=0),
            "max_head_bw": max((r.peak_head_force_bw for r in sub), default=0.0),
            "max_horn_bw": max((r.peak_horn_force_bw for r in sub), default=0.0),
            "max_hand_bw": max((r.peak_hand_force_bw for r in sub), default=0.0),
        }
    return by_mu


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path, help="StandUp ONNX 策略路径")
    parser.add_argument("--shell-frictions", default=None, help="逗号分隔的塑料外壳摩擦系数列表（默认 0.20,0.35,0.55,1.0；--quick 时 0.25,1.0）")
    parser.add_argument("--foot-friction", type=float, default=1.0, help="橡胶脚垫摩擦系数")
    parser.add_argument("--supine-pitches", default=None, help="逗号分隔的仰卧俯仰角（度；默认 -58,-90,-115,-125；--quick 时 -58,-90,-120）")
    parser.add_argument("--supine-rolls", default=None, help="逗号分隔的仰卧侧滚角（度；默认 -90,-60,-30,-15,0,15,30,60,90；--quick 时 -30,-15,0,15,30）")
    parser.add_argument("--quick", action="store_true", help="快速网格：未显式指定的项使用 shell_mu=0.25,1.0; pitch=-58,-90,-120; roll=-30,-15,0,15,30")
    parser.add_argument("--supine-only", action="store_true", help="只跑仰卧矩阵，跳过 HOME/SIT/PRONE")
    parser.add_argument("--duration", type=float, default=6.0, help="单回合评测时长（秒）")
    parser.add_argument("--delay-steps", type=int, default=4, help="5 ms 物理步动作延迟（默认 4 步 = 20 ms）")
    parser.add_argument("--vin", type=float, default=7.7, help="BAM 电池电压（V）")
    parser.add_argument("--kp-fw", type=float, default=dino_res.BAM_DEFAULT_KP_FW, help="BAM 固件比例增益")
    parser.add_argument("--vin-drop-gain", type=float, default=0.0, help="负载压降系数（V/Nm）")
    parser.add_argument("--joint-noise-std", type=float, default=0.0, help="仰卧/俯卧初始关节噪声标准差（rad）")
    parser.add_argument("--seeds", type=int, default=1, help="每个测试点重复随机种子数")
    parser.add_argument("--json-out", type=Path, default=None, help="可选：保存完整 JSON 评测结果")
    parser.add_argument("--csv-out", type=Path, default=None, help="可选：保存逐条 CSV 评测结果")
    args = parser.parse_args()

    default_frictions = [0.25, 1.0] if args.quick else [0.20, 0.35, 0.55, 1.0]
    default_pitches = [-58.0, -90.0, -120.0] if args.quick else [-58.0, -90.0, -115.0, -125.0]
    default_rolls = [-30.0, -15.0, 0.0, 15.0, 30.0] if args.quick else [-90.0, -60.0, -30.0, -15.0, 0.0, 15.0, 30.0, 60.0, 90.0]
    shell_frictions = _parse_float_list(args.shell_frictions) if args.shell_frictions is not None else default_frictions
    supine_pitches = _parse_float_list(args.supine_pitches) if args.supine_pitches is not None else default_pitches
    supine_rolls = _parse_float_list(args.supine_rolls) if args.supine_rolls is not None else default_rolls

    cases = build_case_list(supine_pitches, supine_rolls, include_base=not args.supine_only)
    results: list[CaseResult] = []
    vin_drop = args.vin_drop_gain if args.vin_drop_gain > 0.0 else None

    for shell_mu in shell_frictions:
        model, data, bam_ctrl = _build_dino_ground_sim(
            shell_mu=shell_mu,
            foot_mu=args.foot_friction,
            kp_fw=args.kp_fw,
            vin=args.vin,
            vin_drop_gain=vin_drop,
        )
        policy_bundle = _load_policy(args.policy, model)
        print(f"\n=== RDK_Dino StandUp Eval | shell_mu={shell_mu:.2f}, foot_mu={args.foot_friction:.2f}, "
              f"vin={args.vin:.2f}V, delay={args.delay_steps * 5}ms ===")
        for bucket, case_name, pitch_deg, roll_deg in cases:
            for seed in range(args.seeds):
                res = run_single_case(
                    model, data, bam_ctrl, policy_bundle,
                    shell_mu=shell_mu, foot_mu=args.foot_friction,
                    bucket=bucket, case_name=case_name,
                    pitch_deg=pitch_deg, roll_deg=roll_deg,
                    duration_s=args.duration, delay_steps=args.delay_steps,
                    joint_noise_std=args.joint_noise_std, seed=seed,
                )
                results.append(res)
                status = "PASS" if res.stood else "FAIL"
                rt = f"{res.rise_time_s:4.2f}s" if res.rise_time_s is not None else "  -  "
                print(
                    f"  {res.case_name:18s} s={seed}: {status} t={rt} | "
                    f"z={res.end_z_mm:5.1f}mm tilt={res.end_tilt_deg:5.1f}deg | "
                    f"ncon={res.max_ncon:2d} head_c={res.max_head_contacts:2d} sc={res.self_col_substeps:4d} | "
                    f"F(head/horn/hand)={res.peak_head_force_bw:4.2f}/{res.peak_horn_force_bw:4.2f}/{res.peak_hand_force_bw:4.2f}mg"
                )

    summary = summarize_results(results)
    print("\n=== Summary by shell_mu ===")
    for mu_key, row in summary.items():
        l_str = f"{row['supine_left_rate']*100:5.1f}%" if row["supine_left_rate"] is not None else "  n/a "
        c_str = f"{row['supine_center_rate']*100:5.1f}%" if row["supine_center_rate"] is not None else "  n/a "
        r_str = f"{row['supine_right_rate']*100:5.1f}%" if row["supine_right_rate"] is not None else "  n/a "
        print(
            f"  mu={mu_key}: total={row['total_rate']*100:5.1f}% | supine={row['supine_rate']*100:5.1f}% "
            f"(L={l_str} C={c_str} R={r_str}) | max_ncon={row['max_ncon']} max_head_c={row['max_head_contacts']} | "
            f"peak F(head/horn/hand)={row['max_head_bw']:.2f}/{row['max_horn_bw']:.2f}/{row['max_hand_bw']:.2f} mg"
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps({"policy": str(args.policy), "summary": summary, "cases": [asdict(r) for r in results]}, indent=2),
            encoding="utf-8",
        )
    if args.csv_out is not None:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        with args.csv_out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(asdict(results[0]).keys()))
            writer.writeheader()
            for r in results:
                writer.writerow(asdict(r))


if __name__ == "__main__":
    main()
