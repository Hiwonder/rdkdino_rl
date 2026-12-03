"""RDK_Dino 仰卧专项起立任务的仿真配置、摩擦分离、多盆地重置与稳定坐姿回归测试。"""

from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
import tyro
from mjlab.scripts.train import TrainConfig
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import dump_yaml

import mjlab_microduck.rdk_dino.tasks  # noqa: F401
from mjlab_microduck.rdk_dino.cpu_actuator import load_rdk_dino_model
from mjlab_microduck.rdk_dino.robot import resources as dino_resources
from mjlab_microduck.rdk_dino.robot.contact_profiles import (
    apply_contact_profile,
    training_contact_profile,
)
from mjlab_microduck.rdk_dino.robot.rdk_dino_constants import (
    RDK_DINO_HOME_BASE_HEIGHT,
    SHELL_DEFAULT_FRICTION,
)
from mjlab_microduck.rdk_dino.robot.rdk_dino_contact import (
    FOOT_PAD_GEOMS,
    GROUND_FRICTION_PRIORITY_GEOMS,
    SHELL_GROUND_CONTACT_GEOMS,
)
from mjlab_microduck.rdk_dino.runner import RdkDinoOnPolicyRunner
from mjlab_microduck.rdk_dino.tasks.rdk_dino_standup_supine_env_cfg import (
    FOOT_FRICTION_RANGE,
    MASS_INERTIA_DR_BODIES,
    RDK_DINO_SIT_Z,
    RDK_DINO_SITTING_POSE,
    RDK_DINO_STAND_Z,
    SHELL_FRICTION_RANGE,
    SUPINE_CONTACT_SENSOR_MAXMATCH,
    SUPINE_HEAD_CONTACT_SLOTS,
    SUPINE_JOINT_NOISE_STD,
    SUPINE_SIM_NCONMAX,
)
from mjlab_microduck.rdk_dino.tasks.stand_prone import initial_prone
from mjlab_microduck.rdk_dino.tasks.stand_supine_reset import (
    SupineGroundedReset,
    set_rdk_dino_supine_ground_state,
)

TASK_ID = "Mjlab-StandUp-Supine-Flat-RDK_Dino"
BASE_TASK_ID = "Mjlab-StandUp-Flat-RDK_Dino"


def test_supine_task_registered_and_preserves_policy_contract():
    """新任务独立注册，但与基础 StandUp 保持 61D 观测与 14 舵机动作契约一致。"""
    assert {TASK_ID, BASE_TASK_ID} <= set(list_tasks())
    assert load_runner_cls(TASK_ID) is RdkDinoOnPolicyRunner

    agent = load_rl_cfg(TASK_ID)
    base_agent = load_rl_cfg(BASE_TASK_ID)
    assert agent.experiment_name == "rdk_dino_stand_supine"
    assert agent.experiment_name != base_agent.experiment_name

    env_cfg = load_env_cfg(TASK_ID, play=False)
    play_cfg = load_env_cfg(TASK_ID, play=True)
    base_cfg = load_env_cfg(BASE_TASK_ID, play=False)

    assert env_cfg.scene.num_envs == 4096
    assert play_cfg.scene.num_envs == 1
    # play=True 必须把 ground_state_mix 折叠到终态，防止首帧重置把 face_up_prob 覆写回 0%。
    assert play_cfg.events["set_ground_state"].params["face_up_prob"] == pytest.approx(0.50)
    play_mix_stages = play_cfg.curriculum["ground_state_mix"].params["param_stages"]
    assert len(play_mix_stages) == 1
    assert play_mix_stages[0]["step"] == 0
    assert play_mix_stages[0]["params"]["face_up_prob"] == pytest.approx(0.50)

    assert tuple(env_cfg.observations["actor"].terms) == tuple(base_cfg.observations["actor"].terms)
    assert tuple(env_cfg.observations["critic"].terms) == tuple(base_cfg.observations["critic"].terms)
    robot = env_cfg.scene.entities["robot"]
    assert robot.init_state.joint_pos == base_cfg.scene.entities["robot"].init_state.joint_pos
    assert training_contact_profile(robot.spec_fn) == "ground"
    actuator, = robot.articulation.actuators
    assert Path(actuator.json_path).resolve() == dino_resources.BAM_CALIBRATION_PATH

    # 验证 TrainConfig 的 tyro CLI 解析与 env.yaml 导出对分关节噪声 list 完全兼容。
    train_cfg = TrainConfig.from_task(TASK_ID)
    parsed = tyro.cli(
        TrainConfig,
        args=["--env.scene.num-envs", "64", "--agent.max-iterations", "5"],
        default=train_cfg,
    )
    assert parsed.env.scene.num_envs == 64 and parsed.agent.max_iterations == 5
    with tempfile.TemporaryDirectory() as tmpdir:
        yaml_path = Path(tmpdir) / "env.yaml"
        dump_yaml(yaml_path, asdict(parsed.env))
        assert "face_up_joint_noise_std" in yaml_path.read_text(encoding="utf-8")


def test_friction_partition_and_capacity_hardening():
    """脚垫与塑料外壳严格划分且不重叠；接触缓冲与头部传感器槽位完成扩容。"""
    assert set(FOOT_PAD_GEOMS).isdisjoint(SHELL_GROUND_CONTACT_GEOMS)
    assert set(FOOT_PAD_GEOMS) | set(SHELL_GROUND_CONTACT_GEOMS) == set(GROUND_FRICTION_PRIORITY_GEOMS)

    env_cfg = load_env_cfg(TASK_ID, play=False)
    assert env_cfg.sim.nconmax == SUPINE_SIM_NCONMAX >= 128
    assert env_cfg.sim.contact_sensor_maxmatch == SUPINE_CONTACT_SENSOR_MAXMATCH >= 128
    head_sensor = next(s for s in env_cfg.scene.sensors if s.name == "landing_head_contact")
    assert head_sensor.num_slots == SUPINE_HEAD_CONTACT_SLOTS >= 16

    assert tuple(env_cfg.events["foot_friction"].params["asset_cfg"].geom_names) == FOOT_PAD_GEOMS
    assert env_cfg.events["foot_friction"].params["ranges"] == FOOT_FRICTION_RANGE
    assert "shell_friction" in env_cfg.events
    shell_event = env_cfg.events["shell_friction"]
    assert tuple(shell_event.params["asset_cfg"].geom_names) == SHELL_GROUND_CONTACT_GEOMS
    assert shell_event.params["ranges"] == SHELL_FRICTION_RANGE
    assert shell_event.params["operation"] == "abs"
    assert shell_event.params["shared_random"] is True

    # 编译后的 spec 脚垫默认 1.0，其余 130 个触地塑料件默认 SHELL_DEFAULT_FRICTION 且 priority=1。
    model = env_cfg.scene.entities["robot"].spec_fn().compile()
    for name in FOOT_PAD_GEOMS:
        gid = model.geom(name).id
        assert model.geom_priority[gid] == 1
        assert model.geom_friction[gid, 0] == pytest.approx(1.0)
    for name in SHELL_GROUND_CONTACT_GEOMS:
        gid = model.geom(name).id
        assert model.geom_priority[gid] == 1
        assert model.geom_friction[gid, 0] == pytest.approx(SHELL_DEFAULT_FRICTION)


def test_height_alignment_mass_dr_and_reward_signs():
    """站立/坐姿高度对齐 RDK_Dino 实测值，关键重刚体纳入质量 DR，惩罚符号全部合规。"""
    env_cfg = load_env_cfg(TASK_ID, play=False)
    assert RDK_DINO_STAND_Z == pytest.approx(RDK_DINO_HOME_BASE_HEIGHT)
    for name, key in (
        ("height_stand", "target_height"),
        ("height_stand_sharp", "target_height"),
        ("height_stand_l1", "target_height"),
        ("upright_sharp", "height_high"),
    ):
        assert env_cfg.rewards[name].params[key] == pytest.approx(RDK_DINO_STAND_Z)
    assert env_cfg.rewards["standing_composite"].params["score_params"]["target_height"] == pytest.approx(RDK_DINO_STAND_Z)
    assert env_cfg.rewards["body_pose_tracking"].params["score_params"]["nominal_height"] == pytest.approx(RDK_DINO_STAND_Z)
    assert env_cfg.rewards["upright_sharp"].params["height_low"] == pytest.approx(RDK_DINO_SIT_Z)
    assert env_cfg.rewards["com_upward_velocity"].params["max_height"] == pytest.approx(RDK_DINO_STAND_Z + 0.01)

    mi_params = env_cfg.events["randomize_mass_inertia"].params
    assert tuple(mi_params["asset_cfg"].body_names) == MASS_INERTIA_DR_BODIES
    assert mi_params["alpha_range"][0] < -0.04 and mi_params["alpha_range"][1] > 0.04

    # 重置器为多盆地仰卧贴地重置，且后期仰卧占比达 50%。
    assert env_cfg.events["set_ground_state"].func is SupineGroundedReset
    final_mix = env_cfg.curriculum["ground_state_mix"].params["param_stages"][-1]["params"]
    assert final_mix["face_up_prob"] == pytest.approx(0.50)

    # 奖励符号自检：自负函数取正权重，正向代价函数取负权重。
    assert env_cfg.rewards["gentle_rise"].weight > 0.0
    assert env_cfg.rewards["pose_stand_l1"].weight > 0.0
    assert env_cfg.rewards["height_stand_l1"].weight > 0.0
    assert env_cfg.rewards["body_ang_vel"].weight < 0.0
    assert env_cfg.rewards["self_collisions"].weight < 0.0
    assert env_cfg.rewards["prone_trunk_impact"].weight < 0.0


def test_rdk_dino_sitting_pose_is_collision_free_and_bam_stable():
    """验证新坐姿在全摩擦下 BAM M6 静置稳定、HOME->SIT 零自碰撞，且与评测脚本同步。"""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_rdk_dino_standup import RDK_DINO_SITTING_POSE as EVAL_SITTING_POSE
    from infer_policy import load_mujoco_with_bam

    assert EVAL_SITTING_POSE == RDK_DINO_SITTING_POSE

    for mu in (0.15, 0.25, 1.00):
        spec = mujoco.MjSpec.from_file(str(dino_resources.SCENE_XML))
        apply_contact_profile(spec, rdk_dino=True, profile="ground", shell_friction=mu)
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
        bam_model = load_rdk_dino_model(dino_resources.BAM_DEFAULT_KP_FW, 7.7, None)
        model, data, bam_ctrl, _ = load_mujoco_with_bam(spec, bam_model, 0.005, None, 6.0)

        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        home_q = data.qpos.copy()
        jnames = [model.joint(i).name for i in range(1, model.njnt)]
        ground = model.geom("ground").id
        sit_vec = np.array([RDK_DINO_SITTING_POSE[n] for n in jnames])

        if mu == 0.25:
            # 1. HOME -> SIT 全行程无自碰撞。
            start = home_q.copy()
            start[2] = 1.0
            target = start.copy()
            for name, angle in RDK_DINO_SITTING_POSE.items():
                lo, hi = model.jnt_range[model.joint(name).id]
                assert lo + 0.02 <= angle <= hi - 0.02
                target[int(model.joint(name).qposadr[0])] = angle
            for frac in np.linspace(0.0, 1.0, 21):
                data.qpos[:] = start + frac * (target - start)
                mujoco.mj_forward(model, data)
                assert not any(ground not in (c.geom1, c.geom2) and c.dist < -5e-4 for c in data.contact)

            # 2. 仰卧分关节噪声（0% 穿模）与坐姿噪声（std=0.08，<5% 穿模）验证。
            rng = np.random.default_rng(123)
            limits = model.jnt_range[1:]
            sup_std = np.asarray(SUPINE_JOINT_NOISE_STD, dtype=np.float64)
            sup_hits = 0
            sit_hits = 0
            for _ in range(400):
                j_sup = np.clip(home_q[7:] + rng.normal(0.0, sup_std), limits[:, 0] + 0.03, limits[:, 1] - 0.03)
                data.qpos[:] = 0.0
                data.qpos[2] = 1.0
                data.qpos[3] = 1.0
                data.qpos[7:] = j_sup
                mujoco.mj_forward(model, data)
                if any(ground not in (c.geom1, c.geom2) and c.dist < -1e-4 for c in data.contact):
                    sup_hits += 1

                j_sit = np.clip(sit_vec + rng.normal(0.0, 0.08, size=14), limits[:, 0] + 0.03, limits[:, 1] - 0.03)
                data.qpos[:] = 0.0
                data.qpos[2] = 1.0
                data.qpos[3] = 1.0
                data.qpos[7:] = j_sit
                mujoco.mj_forward(model, data)
                if any(ground not in (c.geom1, c.geom2) and c.dist < -1e-4 for c in data.contact):
                    sit_hits += 1
            assert sup_hits == 0, f"Supine per-joint noise hit self-collision {sup_hits}/400"
            assert sit_hits / 400.0 < 0.05, f"Sit noise self-collision too high: {sit_hits}/400"

        # 3. BAM M6 静置 2.5 s 保持直立且高度匹配 RDK_DINO_SIT_Z。
        model.dof_damping[bam_ctrl.dof_indexes] = 0.0
        model.dof_frictionloss[bam_ctrl.dof_indexes] = 0.0
        mujoco.mj_resetData(model, data)
        q = home_q.copy()
        q[7:] = sit_vec
        q[2] = RDK_DINO_SIT_Z + 0.002
        data.qpos[:] = q
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        bam_ctrl.reset(data.qpos)
        if hasattr(bam_ctrl.model.actuator, "reset"):
            bam_ctrl.model.actuator.reset()
        bam_ctrl.last_ts = data.time
        bam_ctrl.q_target[:] = sit_vec
        for _ in range(500):
            bam_ctrl.update()
            mujoco.mj_step(model, data)

        trunk = model.body("trunk_base").id
        upright = float(data.xmat[trunk].reshape(3, 3)[2, 2])
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, upright))))
        assert tilt_deg < 8.0, f"Sit pose tipped at mu={mu}: tilt={tilt_deg:.2f}deg"
        assert abs(float(data.qpos[2]) - RDK_DINO_SIT_Z) < 0.005


def _make_mock_env(num_envs: int):
    """构造最小 CPU torch 环境桩，直接测试仰卧多盆地重置采样的统计分布与限位截断。"""
    model = mujoco.MjSpec.from_file(str(dino_resources.ROBOT_XML)).compile()
    joint_names = [model.joint(i).name for i in range(1, model.njnt)]
    limits = torch.tensor(model.jnt_range[1:], dtype=torch.float32).unsqueeze(0).expand(num_envs, -1, -1).clone()
    home = dino_resources.home_joint_positions()
    home_vec = torch.tensor([home[n] for n in joint_names], dtype=torch.float32)

    qpos = torch.zeros((num_envs, 21), dtype=torch.float32)
    qpos[:, 3] = 1.0
    qpos[:, 7:] = home_vec
    qvel = torch.ones((num_envs, 20), dtype=torch.float32)

    import re

    def _find_joints(pattern):
        rx = re.compile(pattern)
        matched = [(i, n) for i, n in enumerate(joint_names) if rx.match(n)]
        return [i for i, _ in matched], [n for _, n in matched]

    asset = SimpleNamespace(
        joint_names=joint_names,
        data=SimpleNamespace(joint_pos_limits=limits),
        find_joints=_find_joints,
    )
    class _Scene(dict):
        def __init__(self, mapping):
            super().__init__(mapping)
            self.env_origins = torch.zeros((num_envs, 3), dtype=torch.float32)

    env = SimpleNamespace(
        device="cpu",
        num_envs=num_envs,
        sim=SimpleNamespace(data=SimpleNamespace(qpos=qpos, qvel=qvel)),
        scene=_Scene({"robot": asset}),
    )
    return env, limits, home_vec


def test_supine_sampler_covers_basins_bilateral_roll_limits_and_prone_gate():
    """验证多盆地仰卧俯仰、双侧滚角、关节扰动限位截断，以及正俯卧保持 front_z=-1。"""
    torch.manual_seed(0)
    num_envs = 4000
    env, limits, home_vec = _make_mock_env(num_envs)
    ids = torch.arange(num_envs, dtype=torch.long)

    # 1. 纯仰卧采样：检查俯仰分布（从 body +z 在世界 z 上的投影判断）、双侧对称性与关节限位。
    set_rdk_dino_supine_ground_state(
        env, ids, face_down_prob=0.0, face_up_prob=1.0, sitting_prob=0.0, standing_prob=0.0,
    )
    q = env.sim.data.qpos[:, 3:7]
    w, x, y, z = q.unbind(-1)
    # 旋转矩阵第三行 R[2, :]：世界 +z 在机体坐标系的表示。
    # 对于 q_yaw ⊗ q_y(pitch) ⊗ q_z(theta)，R[2, 2] = cos(pitch) 不受 yaw 与 spine-roll 影响！
    r22 = 1.0 - 2.0 * (x * x + y * y)
    # 仰卧 pitch ∈ [-125°, -55°]，故 cos(pitch) ∈ [-0.574, +0.574]：
    #   深仰卧 (-125°..-95°) => r22 < cos(-95°) ≈ -0.087
    #   倚尾半仰 (-80°..-55°) => r22 > cos(-80°) ≈ +0.174
    assert float(r22.min()) >= math.cos(math.radians(-125.0)) - 1e-4
    deep_frac = float((r22 < math.cos(math.radians(-95.0))).float().mean())
    reclined_frac = float((r22 > math.cos(math.radians(-80.0))).float().mean())
    assert 0.48 <= deep_frac <= 0.62
    assert 0.14 <= reclined_frac <= 0.26

    # 侧滚角 theta = atan2(-R[2, 1], R[2, 0])（当 sin(pitch) < 0 时 R[2, 0] = -sin(p)cos(t), R[2, 1] = sin(p)sin(t)）。
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    theta = torch.atan2(-r21, r20)
    flat_frac = float((theta.abs() <= math.radians(20.5)).float().mean())
    left_frac = float((theta < 0.0).float().mean())
    assert 0.38 <= flat_frac <= 0.52
    assert 0.45 <= left_frac <= 0.55

    # 分关节噪声生效（hip_roll 扰动显著小于 hip_pitch），且全部严格留在机械限位内。
    joints = env.sim.data.qpos[:, 7:]
    delta = joints - home_vec
    assert float(delta.abs().mean()) > 0.06
    assert float(delta[:, 1].std()) < float(delta[:, 2].std()) * 0.6
    assert torch.all(joints >= limits[..., 0] + 0.029)
    assert torch.all(joints <= limits[..., 1] - 0.029)
    assert torch.all(env.sim.data.qvel[:, :6] == 0.0)

    # 2. 纯俯卧采样必须保持 front_z == -1，使 ProneRecoveryScope.initial_prone 正常触发。
    env2, _, _ = _make_mock_env(256)
    set_rdk_dino_supine_ground_state(
        env2, torch.arange(256, dtype=torch.long),
        face_down_prob=1.0, face_up_prob=0.0, sitting_prob=0.0, standing_prob=0.0,
    )
    assert bool(initial_prone(env2.sim.data.qpos[:, 3:7]).all())


def test_eval_script_resets_slew_servo_state_between_cases():
    """验证 CPU 评测脚本在切用例时清空 SlewServoActuator 内部平滑状态，避免跨用例串扰。"""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_rdk_dino_standup import _build_dino_ground_sim, _load_policy, run_single_case

    policy_path = Path(__file__).resolve().parents[1] / "training/rdk_dino/policies/stand.onnx"
    model, data, bam_ctrl = _build_dino_ground_sim(
        shell_mu=0.25, foot_mu=1.0, kp_fw=dino_resources.BAM_DEFAULT_KP_FW, vin=7.7, vin_drop_gain=None,
    )
    bundle = _load_policy(policy_path, model)

    # 先跑一条 HOME（改变 q_target_smooth），再跑 SIT；与全新控制器的独立 SIT 结果逐项比对必须一致。
    run_single_case(
        model, data, bam_ctrl, bundle,
        shell_mu=0.25, foot_mu=1.0, bucket="home", case_name="HOME",
        pitch_deg=0.0, roll_deg=0.0, duration_s=0.2, delay_steps=4, joint_noise_std=0.0, seed=0,
    )
    after_home = run_single_case(
        model, data, bam_ctrl, bundle,
        shell_mu=0.25, foot_mu=1.0, bucket="sit", case_name="SIT",
        pitch_deg=0.0, roll_deg=0.0, duration_s=0.4, delay_steps=4, joint_noise_std=0.0, seed=0,
    )

    model2, data2, bam_ctrl2 = _build_dino_ground_sim(
        shell_mu=0.25, foot_mu=1.0, kp_fw=dino_resources.BAM_DEFAULT_KP_FW, vin=7.7, vin_drop_gain=None,
    )
    bundle2 = _load_policy(policy_path, model2)
    fresh = run_single_case(
        model2, data2, bam_ctrl2, bundle2,
        shell_mu=0.25, foot_mu=1.0, bucket="sit", case_name="SIT",
        pitch_deg=0.0, roll_deg=0.0, duration_s=0.4, delay_steps=4, joint_noise_std=0.0, seed=0,
    )
    assert after_home.end_z_mm == pytest.approx(fresh.end_z_mm, abs=1e-6)
    assert after_home.end_tilt_deg == pytest.approx(fresh.end_tilt_deg, abs=1e-6)
    assert after_home.peak_head_force_bw == pytest.approx(fresh.peak_head_force_bw, abs=1e-6)
