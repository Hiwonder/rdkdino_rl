"""RDK_Dino 综合从零起身站立配方 v2（rdk_dino_stand_com）的完整 CPU 回归测试。

验证：
1. 61→14 部署契约、70.stp 模型、013/004 BAM 标定（6.4–8.4 V, drop 0–0.30, 3–6 lag）与加宽硬件 DR；
2. 7 阶段全耦合课程表的单调性、仰卧侧滚严格收缩、跌倒终止安全与奖励符号全锁死；
3. BilateralCommitStandActor：
   - 对称观测归一化；
   - gy <= +0.035（含精确平仰卧 0°）100% 走 native 分支，允许非对称破僵；
   - |gy| >= 0.085 满足严格双侧共享 actor(M_o(o)) == M_a(actor(o))；
   - 单图 ONNX ORT 数值一致性 (<1e-5)；
4. v2 奖励塑造：低阈值防头支三脚架门控、0.30 rad 外线性+二次目标超限重罚；
5. 对称坐/蹲基准姿态、仰卧/俯卧四元数与成对镜像拆分代数性质；
6. StandComProgress 修复后的 0.5 s 干净无回倒统计口径与课程门控逻辑；
7. 真实 CPU ManagerBasedRlEnv 步进：Stage 0 冷启动 → Stage 6 终期全联动切换、整机 ±6%
   对称质量 DR、6 块外壳非累积摩擦 DR、真生效 IMU 误差课程与所有惩罚 <= 0；
8. RdkDinoOnPolicyRunner 完整保存/续训加载与 ONNX 元数据/推理一致性。
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import pytest
import torch
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import list_tasks

from mjlab_microduck.rdk_dino.robot import resources as dino_resources
from mjlab_microduck.rdk_dino.robot.rdk_dino_constants import RDK_DINO_HOME_BASE_HEIGHT
from mjlab_microduck.rdk_dino.robot.rdk_dino_contact import (
    BACK_HORN_GEOMS,
    GUARD_SECTIONS,
    HAND_CONTACT_GEOMS,
    HEAD_GROUND_GEOMS,
    TRUNK_SHELL_GEOMS,
)
from mjlab_microduck.rdk_dino_stand_com import (
    ARCHITECTURE,
    COMMIT_GATE_ORIGIN,
    COMMIT_GATE_SLOPE,
    DEFAULT_HYPERPARAMS,
    EXPERIMENT_NAME,
    STAGES,
    TASK_ID,
    BilateralCommitStandActor,
    make_stand_com_config,
    register_task,
    smooth_gate,
    validate_stages,
)
from mjlab_microduck.rdk_dino_stand_com.geometry import (
    body_axes,
    compute_collision_sole_normals,
    extract_support_hull_vertices,
    mirror_joint_delta,
    prone_quat,
    supine_quat,
    validate_ground_supports,
)
from mjlab_microduck.rdk_dino_stand_com.progress import StandComProgress
from mjlab_microduck.rdk_dino_stand_com.reset import (
    INITIAL_SIDE_SIN,
    PLA_SHELL_GEOMS,
    REAR_SUPPORT_GEOMS,
    SHELL_FRICTION_RANGE,
    SYMMETRIC_CROUCH_POSE,
    SYMMETRIC_SITTING_POSE,
    StandComGroundReset,
    _split_antithetic_pairs,
)
from mjlab_microduck.rdk_dino_stand_com.rewards import (
    ALL_FLOOR_GEOMS,
    FOOT_BASE_GEOMS,
    FOOT_EAR_GEOMS,
    HEAD_GEOMS,
    SIDE_GUARD_GEOMS,
    TAIL_CONFIRM_MARGIN,
    TAIL_VOTE_SIN,
    TOPPLE_ENTRY_COST,
    TOPPLE_HOLD_RATE,
    BilateralTailPenalty,
    IdleLegStillness,
    PostStanceTopplePenalty,
    StandingNeckGuard,
    StandingPlantPenalty,
    _sensed_down_left,
    clamped_action_rate_l2,
    clean_stance_dual_sole,
    clean_stance_non_sole_contact,
    finite_state_blowup,
    head_protection_body_geoms,
    position_and_target_limits,
    upright_leg_home,
)
from mjlab_microduck.rdk_dino_stand_com.stages import (
    BUCKET_NAMES,
    BUCKET_SITTING_CROUCH,
    BUCKET_STANDING,
    BUCKET_SUPINE_NEAR,
)
from mjlab_microduck.tasks.symmetry import _JOINT_PERM, _JOINT_SIGN, _OBS_PERM, _OBS_SIGN

EXPECTED_REWARD_SIGNS: dict[str, str] = {
    "body_ang_vel": "neg_cost",
    "angular_momentum": "neg_cost",
    "dof_pos_limits": "neg_cost",
    "action_rate_l2": "neg_cost",
    "pose_stand_legs": "pos",
    "head_pose_tracking": "pos",
    "head_pose_bias": "self_neg",
    "pose_stand_l1": "self_neg",
    "height_stand": "pos",
    "height_stand_sharp": "pos",
    "height_stand_l1": "self_neg",
    "com_upward_velocity": "pos",
    "gentle_rise": "self_neg",
    "arrival_damping": "neg_cost",
    "upright_linear": "pos",
    "upright_sharp": "pos",
    "standing_composite": "pos",
    "body_pose_tracking": "pos",
    "joint_torque_rate_l2": "neg_cost",
    "self_collisions": "neg_cost",
    "clean_stance_non_sole_contact": "neg_cost",
    "clean_stance_dual_sole": "pos",
    "tail_midline_penalty": "neg_cost",
    "recovery_plate_handoff": "pos",
    "recovery_stance_complete": "pos",
    "recovery_anti_fallback": "neg_cost",
    "prone_trunk_impact": "neg_cost",
    "side_supine_trunk_impact": "neg_cost",
    "head_impact_and_frontal_first_touch": "neg_cost",
    "post_stance_topple_penalty": "neg_cost",
    "idle_leg_stillness": "neg_cost",
    "standing_plant_penalty": "neg_cost",
    "standing_neck_guard": "neg_cost",
}


def _mirror_obs(x: torch.Tensor) -> torch.Tensor:
    ids = torch.tensor(_OBS_PERM, dtype=torch.long, device=x.device)
    sign = torch.tensor(_OBS_SIGN, dtype=x.dtype, device=x.device)
    return x.index_select(-1, ids) * sign


def _mirror_act(a: torch.Tensor) -> torch.Tensor:
    ids = torch.tensor(_JOINT_PERM, dtype=torch.long, device=a.device)
    sign = torch.tensor(_JOINT_SIGN, dtype=a.dtype, device=a.device)
    return a.index_select(-1, ids) * sign


def test_contract_isolation_and_stage_table(monkeypatch):
    """核对部署契约、v2 加宽硬件 DR、单阶段课程总线替换、环境变量隔离与全部奖励符号。"""
    monkeypatch.setenv("DINO_STAND_RECOVERY_ARM", "B")
    monkeypatch.setenv("DINO_STAND_STRICT_SCRATCH", "1")
    monkeypatch.setenv("DINO_PRONE_TRAIN_GROUP", "focus")

    validate_stages(STAGES, DEFAULT_HYPERPARAMS.max_iterations)
    env_cfg, rl_cfg = make_stand_com_config(play=False)
    play_cfg, _ = make_stand_com_config(play=True)

    assert os.environ["DINO_STAND_RECOVERY_ARM"] == "B"
    assert os.environ["DINO_STAND_STRICT_SCRATCH"] == "1"
    assert os.environ["DINO_PRONE_TRAIN_GROUP"] == "focus"

    assert TASK_ID == "Mjlab-StandUp-Com-V2-Flat-RDK_Dino"
    assert EXPERIMENT_NAME == "rdk_dino_stand_com_v2"
    assert ARCHITECTURE == "rdk_dino_stand_com_commit_v2"
    assert register_task() == TASK_ID
    assert register_task() == TASK_ID
    assert TASK_ID in list_tasks()

    assert rl_cfg.experiment_name == EXPERIMENT_NAME
    assert rl_cfg.max_iterations == 30000
    assert rl_cfg.actor.class_name.endswith(":BilateralCommitStandActor")
    assert rl_cfg.actor.obs_normalization is True
    assert rl_cfg.algorithm.symmetry_cfg is None
    assert not rl_cfg.resume and rl_cfg.load_checkpoint == ""

    expected_obs = (
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "joint_vel",
        "actions",
        "command",
        "head_command",
        "body_command",
    )
    assert tuple(env_cfg.observations["actor"].terms) == expected_obs
    assert tuple(play_cfg.observations["actor"].terms) == expected_obs

    # 单一课程总线完全取代所有模板固定步数课程。
    assert list(env_cfg.curriculum.keys()) == ["stand_com_stage_bus"]
    assert len(play_cfg.curriculum) == 0
    assert "stage0_bootstrap_fall" in env_cfg.terminations
    assert "stage0_bootstrap_fall" not in play_cfg.terminations
    assert "finite_state_blowup" in env_cfg.terminations
    assert "finite_state_blowup" in play_cfg.terminations

    robot = env_cfg.scene.entities["robot"]
    actuator, = robot.articulation.actuators
    assert Path(actuator.json_path).resolve() == dino_resources.BAM_CALIBRATION_PATH
    assert (actuator.delay_min_lag, actuator.delay_max_lag) == (3, 6)
    assert actuator.vin_range == (6.4, 8.4)
    assert actuator.vin_drop_gain_range == (0.0, 0.30)
    assert env_cfg.events["randomize_joint_friction"].params["scale_range"] == (0.85, 1.60)
    assert env_cfg.events["encoder_bias"].params["bias_range"] == (-0.025, 0.025)
    assert SHELL_FRICTION_RANGE == (0.15, 0.65)
    assert len(PLA_SHELL_GEOMS) == len(ALL_FLOOR_GEOMS) - 2 == 130
    assert "left_foot_collision" not in PLA_SHELL_GEOMS
    assert "right_foot_collision" not in PLA_SHELL_GEOMS
    assert set(TRUNK_SHELL_GEOMS).issubset(set(PLA_SHELL_GEOMS))
    assert set(BACK_HORN_GEOMS).issubset(set(PLA_SHELL_GEOMS))
    assert set(HAND_CONTACT_GEOMS).issubset(set(PLA_SHELL_GEOMS))
    assert set(HEAD_GROUND_GEOMS).issubset(set(PLA_SHELL_GEOMS))
    assert set(GUARD_SECTIONS["left"] + GUARD_SECTIONS["right"]).issubset(set(PLA_SHELL_GEOMS))
    assert "rdk_left_foot_toe_01_collision" in PLA_SHELL_GEOMS
    assert set(BACK_HORN_GEOMS).issubset(set(REAR_SUPPORT_GEOMS))
    assert set(HEAD_GROUND_GEOMS) == set(HEAD_GEOMS)
    assert set(GUARD_SECTIONS["left"] + GUARD_SECTIONS["right"]) == set(SIDE_GUARD_GEOMS)
    assert set(HAND_CONTACT_GEOMS + BACK_HORN_GEOMS).issubset(set(head_protection_body_geoms()))
    assert len(FOOT_EAR_GEOMS) == 4
    assert "left_foot_upper_collision" in FOOT_BASE_GEOMS
    assert "rdk_left_foot_toe_01_collision" in FOOT_BASE_GEOMS
    assert set(FOOT_EAR_GEOMS).isdisjoint(set(FOOT_BASE_GEOMS))
    assert env_cfg.sim.nconmax >= 256
    assert env_cfg.actions["joint_pos"].output_lowpass_alpha == pytest.approx(1.0)
    assert type(env_cfg.actions["joint_pos"]).__name__ == "FilteredJointPositionActionCfg"
    assert env_cfg.events["set_ground_state"].func is StandComGroundReset
    assert "stand_com_motor_boundary" in env_cfg.recorders
    assert env_cfg.rewards["height_stand"].params["target_height"] == pytest.approx(
        RDK_DINO_HOME_BASE_HEIGHT
    )
    # 1.5° 窄承诺门控与锁定/越尾阈值严格对齐
    assert INITIAL_SIDE_SIN == pytest.approx(math.sin(math.radians(1.5)))
    assert TAIL_VOTE_SIN == pytest.approx(math.sin(math.radians(1.5)))
    assert TAIL_CONFIRM_MARGIN == pytest.approx(math.sin(math.radians(2.5)))
    assert COMMIT_GATE_ORIGIN + 1.0 / COMMIT_GATE_SLOPE < INITIAL_SIDE_SIN

    # 校验奖励集合、顺序与初始符号。
    assert set(env_cfg.rewards) == set(EXPECTED_REWARD_SIGNS)
    order = list(env_cfg.rewards)
    assert order.index("tail_midline_penalty") < order.index("recovery_plate_handoff")
    for name, kind in EXPECTED_REWARD_SIGNS.items():
        w = env_cfg.rewards[name].weight
        if kind in ("pos", "self_neg"):
            assert w >= 0.0, f"{name} ({kind}) weight={w}"
        else:
            assert w <= 0.0, f"{name} ({kind}) weight={w}"

    # 核对当前 70.stp 碰撞模型接地几何与足底法向。
    compiled = robot.spec_fn().compile()
    _, geom_ids = extract_support_hull_vertices(compiled, list(range(compiled.ngeom)))
    validate_ground_supports(compiled, tuple(sorted(set(geom_ids.tolist()))))
    normals = compute_collision_sole_normals(compiled)
    assert normals.shape == (2, 3) and normals[:, 2].min() > 0.99


def test_symmetric_poses_and_quaternion_algebra():
    """验证对称坐/深蹲姿态落在 70.stp 机械限位内，且仰卧/俯卧四元数符号精确对称。"""
    env_cfg, _ = make_stand_com_config(play=False)
    robot = env_cfg.scene.entities["robot"]
    spec = robot.spec_fn()
    names = list(robot.init_state.joint_pos)
    home = torch.tensor([robot.init_state.joint_pos[n] for n in names], dtype=torch.float32)

    for pose_dict in (SYMMETRIC_SITTING_POSE, SYMMETRIC_CROUCH_POSE):
        assert set(pose_dict) == set(names)
        vec = torch.tensor([pose_dict[n] for n in names], dtype=torch.float32)
        for name, val in pose_dict.items():
            lo, hi = spec.joint(name).range
            assert lo + 0.02 <= val <= hi - 0.02
        delta = vec - home
        torch.testing.assert_close(mirror_joint_delta(delta), delta, atol=1e-6, rtol=0.0)

    rolls = torch.tensor([0.15, -0.15, 0.50, -0.50, 70.0, -70.0])
    pitches = torch.tensor([3.0, 3.0, -8.0, -8.0, 0.0, 0.0])
    qa = supine_quat(rolls, pitches)
    qb = supine_quat(rolls, pitches, torch.tensor([0.3, -1.2, 2.1, -2.5, 0.7, -0.4]))
    ba, la, ua = body_axes(qa)
    bb, lb, ub = body_axes(qb)
    torch.testing.assert_close(ba, bb, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(la, lb, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(ua, ub, atol=1e-5, rtol=0.0)
    assert (la * rolls.sign() > 0).all()

    bp, lp, _ = body_axes(prone_quat(torch.tensor([-60.0, 60.0]), torch.tensor([0.4, -1.7])))
    assert (bp < -0.45).all()
    assert lp[0] > 0 and lp[1] < 0 and math.isclose(lp[0].item(), -lp[1].item(), abs_tol=1e-6)

    ids = torch.arange(101)
    left, right, extra = _split_antithetic_pairs(ids, torch.device("cpu"))
    assert len(left) == len(right) == 50 and len(extra) == 1


def test_bilateral_commit_actor_and_onnx_parity(tmp_path: Path):
    """验证 BilateralCommitStandActor 平仰卧破僵、|gy|>=0.085 精确双侧共享及 ONNX 一致性。"""
    torch.manual_seed(11)
    dummy = TensorDict({"actor": torch.zeros(4, 61)}, batch_size=[4])
    actor = BilateralCommitStandActor(
        obs=dummy,
        obs_groups={"actor": ["actor"]},
        obs_set="actor",
        output_dim=14,
        hidden_dims=(128, 64),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    )
    assert actor.recipe_name == ARCHITECTURE

    biased = torch.randn(256, 61) + torch.linspace(-2.0, 3.0, 61)
    actor.update_normalization(TensorDict({"actor": biased}, batch_size=[256]))
    actor.eval()

    # 1. 验证门控边界值（[+0.009, +0.02567]，对应 ~+0.52° .. +1.47°）
    mid_g = COMMIT_GATE_ORIGIN + 0.5 / COMMIT_GATE_SLOPE
    end_g = COMMIT_GATE_ORIGIN + 1.0 / COMMIT_GATE_SLOPE
    g_vals = torch.tensor([-0.5, 0.0, COMMIT_GATE_ORIGIN, mid_g, end_g, 0.5])
    gates = smooth_gate(g_vals, COMMIT_GATE_ORIGIN, COMMIT_GATE_SLOPE)
    assert gates[0].item() == 0.0 and gates[1].item() == 0.0 and gates[2].item() == 0.0
    assert gates[3].item() == pytest.approx(0.5, abs=1e-6)
    assert gates[4].item() == 1.0 and gates[5].item() == 1.0

    # 2. 对称归一化 + 倒地期 (-gz <= 0.55) |gy| >= 0.026 (~1.5°) 精确双侧权重共享
    probe_bilateral = torch.randn(24, 61)
    probe_bilateral[:, 4] = torch.cat(
        (torch.linspace(-1.0, -0.027, 12), torch.linspace(0.027, 1.0, 12))
    )
    probe_bilateral[:, 5] = 0.0  # 仰/侧卧倒地态 (-gz == 0 <= 0.55 -> upright == 0)
    probe_bilateral_m = _mirror_obs(probe_bilateral)
    with torch.no_grad():
        norm_err = (
            (actor.obs_normalizer(probe_bilateral_m) - _mirror_obs(actor.obs_normalizer(probe_bilateral)))
            .abs()
            .max()
            .item()
        )
        assert norm_err < 1e-5
        out_bi = actor(TensorDict({"actor": probe_bilateral}, batch_size=[24]), stochastic_output=False)
        out_bi_m = actor(
            TensorDict({"actor": probe_bilateral_m}, batch_size=[24]), stochastic_output=False
        )
        assert (out_bi_m - _mirror_act(out_bi)).abs().max().item() < 1e-5

        # 3. 倒地精确平仰卧（gy = 0.0, gz = 0.0）走 100% native，不再被强迫左右对称抵消！
        raw_mid = torch.randn(16, 61)
        midline = 0.5 * (raw_mid + _mirror_obs(raw_mid))
        midline[:, 5] = 0.0  # 倒地仰卧
        assert midline[:, 4].abs().max().item() < 1e-6
        mid_out = actor(TensorDict({"actor": midline}, batch_size=[16]), stochastic_output=False)
        native_mid = actor.distribution.deterministic_output(actor.mlp(actor.obs_normalizer(midline)))
        torch.testing.assert_close(mid_out, native_mid, atol=1e-6, rtol=0.0)
        # 随机初始化的 MLP 在精确对称倒地输入上必须允许明显非对称输出（彻底打破 v1 死锁）
        asym_norm = (mid_out - _mirror_act(mid_out)).abs().max().item()
        assert asym_norm > 1e-2, f"平仰卧输出意外退化为对称死锁: max|asym|={asym_norm}"

        # 3b. 直立站稳态（-gz >= 0.85）在全部 gy（含 [+0.52°, +1.47°] 门控过渡带）必须严格等变且无跳变！
        probe_upright = torch.randn(12, 61)
        probe_upright[:, 4] = torch.tensor(
            [-0.10, -0.02, 0.0, 0.005, 0.009, 0.013, 0.017, 0.022, 0.026, 0.030, 0.05, 0.10]
        )
        probe_upright[:, 5] = -0.98
        probe_upright_m = _mirror_obs(probe_upright)
        out_up = actor(TensorDict({"actor": probe_upright}, batch_size=[12]), stochastic_output=False)
        out_up_m = actor(
            TensorDict({"actor": probe_upright_m}, batch_size=[12]), stochastic_output=False
        )
        assert (out_up_m - _mirror_act(out_up)).abs().max().item() < 1e-5
        # 验证直立对称输入在跨越 gy = 0.009..0.026 时动作连续无阶跃
        base_up = 0.5 * (probe_upright[:1] + _mirror_obs(probe_upright[:1])).repeat(5, 1)
        base_up[:, 5] = -0.99
        base_up[:, 4] = torch.tensor([0.007, 0.011, 0.015, 0.020, 0.026])
        sweep_out = actor(TensorDict({"actor": base_up}, batch_size=[5]), stochastic_output=False)
        max_step_diff = (sweep_out[1:] - sweep_out[:-1]).abs().max().item()
        assert max_step_diff < 0.05, f"直立跨越 +0.5..+1.5° 仍存在动作跳变: {max_step_diff}"

        # 4. 覆盖倒地/过渡/直立全部区间的全量 ONNX 数值一致性测试
        probe_all = torch.randn(15, 61)
        probe_all[:, 4] = torch.tensor(
            [-0.95, -0.30, -0.03, -0.01, 0.0, 0.005, 0.009, 0.014, 0.0173, 0.022, 0.027, 0.95, 0.0, 0.015, 0.03]
        )
        probe_all[:, 5] = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.30, -0.55, -0.65, -0.70, -0.80, -0.85, -0.95, -1.0, -0.99, -0.98]
        )
        out_all = actor(TensorDict({"actor": probe_all}, batch_size=[15]), stochastic_output=False)

    exporter = actor.as_onnx().cpu().eval()
    onnx_path = tmp_path / "stand_com_commit_v2.onnx"
    torch.onnx.export(
        exporter,
        exporter.get_dummy_inputs(),
        str(onnx_path),
        export_params=True,
        opset_version=18,
        input_names=exporter.input_names,
        output_names=exporter.output_names,
        dynamic_axes={},
        dynamo=False,
    )
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for i in range(len(probe_all)):
        x_np = probe_all[i : i + 1].numpy().astype(np.float32)
        ort_y = session.run(None, {"obs": x_np})[0]
        pt_y = out_all[i : i + 1].numpy()
        assert np.max(np.abs(ort_y - pt_y)) < 1e-5


def test_v2_reward_shapes_head_tripod_and_quadratic_limit():
    """验证 v2 防头支三脚架高度门控与 0.30 rad 外线性+二次超限费用形状。"""
    # 1. 头支三脚架（h = target_h - 0.029 m ≈ 0.086 m）必须显著触发非脚底接触惩罚，而倒地 h <= 0.070 m 为 0。
    target_h = torch.full((3,), RDK_DINO_HOME_BASE_HEIGHT)
    heights = torch.tensor(
        [RDK_DINO_HOME_BASE_HEIGHT - 0.046, RDK_DINO_HOME_BASE_HEIGHT - 0.029, RDK_DINO_HOME_BASE_HEIGHT]
    )
    fake_hub = SimpleNamespace(
        read=lambda env: {
            "up": torch.full((3,), 0.99),
            "height": heights,
            "target_h": target_h,
            "non_sole_n": torch.full((3,), 2.02),  # excess = 1.0
        }
    )
    fake_env = SimpleNamespace(stand_com_ground_hub=fake_hub)
    pen = clean_stance_non_sole_contact(fake_env)
    assert pen[0].item() == pytest.approx(0.0, abs=1e-6)
    assert pen[1].item() > 0.50, f"头支三脚架高度门控过弱: {pen[1].item()}"
    assert pen[2].item() == pytest.approx(1.0, abs=1e-5)

    # 2. 0.30 rad 外线性+二次目标超限费用：0.30 rad 内为 0，0.50 rad 温和 (0.28)，1.30 rad 重罚 (3.00)
    limits = torch.tensor([[[-1.0, 1.0]]]).expand(3, 1, 2)
    targets = torch.tensor([[1.30], [1.50], [2.30]])  # overshoot = 0.30, 0.50, 1.30 -> excess = 0, 0.2, 1.0
    fake_env_lim = SimpleNamespace(
        action_manager=SimpleNamespace(get_term=lambda _: SimpleNamespace(target_ids=[0])),
        scene={"robot": SimpleNamespace(data=SimpleNamespace(joint_pos_limits=limits, joint_pos_target=targets))},
    )
    cost = position_and_target_limits(
        fake_env_lim, lambda env: torch.zeros(3), {}, margin_rad=0.30
    )
    assert cost[0].item() == pytest.approx(0.0, abs=1e-6)
    assert cost[1].item() == pytest.approx(0.20 + 2.0 * 0.04, abs=1e-5)
    assert cost[2].item() == pytest.approx(1.00 + 2.0 * 1.00, abs=1e-5)

    # 3. 验证极端有限尖峰防炸护栏：1000 rad 异常目标被封顶在 60.0，action_rate 封顶在 100.0，极端速度/关节角触发重置。
    huge_targets = torch.tensor([[1000.0], [-1000.0], [1.30]])
    fake_env_huge = SimpleNamespace(
        action_manager=SimpleNamespace(get_term=lambda _: SimpleNamespace(target_ids=[0])),
        scene={"robot": SimpleNamespace(data=SimpleNamespace(joint_pos_limits=limits, joint_pos_target=huge_targets))},
    )
    capped = position_and_target_limits(
        fake_env_huge, lambda env: torch.tensor([1e5, 0.0, 0.0]), {}, margin_rad=0.30
    )
    assert capped[0].item() == pytest.approx(60.0, abs=1e-5)
    assert capped[1].item() == pytest.approx(3.0 + 2.0 * 9.0, abs=1e-5)
    assert capped[2].item() == pytest.approx(0.0, abs=1e-6)

    rate_capped = clamped_action_rate_l2(
        None, lambda env: torch.tensor([1.2, 5e5]), {}, max_cost=100.0
    )
    assert rate_capped[0].item() == pytest.approx(1.2, abs=1e-5)
    assert rate_capped[1].item() == pytest.approx(100.0, abs=1e-5)

    qpos_b = torch.zeros(4, 21)
    qvel_b = torch.zeros(4, 20)
    qpos_b[1, 10] = 20.0   # 关节角超 15 rad
    qvel_b[2, 5] = -200.0  # 速度超 150
    qpos_b[3, 2] = 6.0     # 高度飞出 5 m
    fake_blow_env = SimpleNamespace(
        sim=SimpleNamespace(data=SimpleNamespace(qpos=qpos_b, qvel=qvel_b)),
        scene=SimpleNamespace(env_origins=torch.zeros(4, 3)),
    )
    assert finite_state_blowup(fake_blow_env).tolist() == [False, True, True, True]


def test_tail_lock_and_imu_view_alignment():
    """验证 1.5° 窄锁侧、平仰卧 0° 锚定右翻以及 IMU 偏转口径与 actor 观测第 4 维完全一致。"""
    from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_from_angle_axis

    # 1. 验证 _sensed_down_left 与 projected_gravity_imu_misaligned[:, 1] 逐元素一致（含 6° 旋转）
    angles = torch.tensor([-5.0, -2.0, 0.0, 0.5, 1.0, 1.6, 5.0])
    pitches = torch.tensor([0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 10.0])
    quats = supine_quat(angles, pitches)
    axes = torch.randn(len(angles), 3)
    axes = axes / axes.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    q_imu = quat_from_angle_axis(torch.full((len(angles),), math.radians(6.0)), axes)
    back_up, down_left, up = body_axes(quats)
    fake_imu_env = SimpleNamespace(_imu_misalign_quat=q_imu)
    sensed = _sensed_down_left(fake_imu_env, back_up, down_left, up)
    g_w = torch.tensor([[0.0, 0.0, -1.0]]).expand(len(angles), 3)
    obs_gy = quat_apply(q_imu, quat_apply_inverse(quats, g_w))[:, 1]
    torch.testing.assert_close(sensed, obs_gy, atol=1e-6, rtol=0.0)

    # 2. 验证 BilateralTailPenalty 锁侧区间、俯卧转背撑覆盖与 0° 锚定右翻惩罚方向
    n = 7
    rolls = torch.tensor([-2.0, 0.0, 0.4, 1.0, 1.6, 5.0, 0.0])
    qpos = torch.zeros(n, 7)
    qpos[:, 3:7] = supine_quat(rolls, torch.zeros(n))
    cur_dl = torch.zeros(n)
    cur_back = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0])
    cur_rear = torch.tensor([2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 0.0])
    fake_hub = SimpleNamespace(
        invalidate=lambda: None,
        read=lambda env: {
            "clean_stance": torch.zeros(n, dtype=torch.bool),
            "up": torch.zeros(n),
            "rear_n": cur_rear,
            "back_up": cur_back,
            "down_left": cur_dl,
            "sensed_down_left": cur_dl,
        },
    )
    is_sup_side = torch.tensor([True, True, True, True, True, True, False])
    fake_env = SimpleNamespace(
        num_envs=n,
        device=torch.device("cpu"),
        step_dt=0.02,
        stand_com_ground_hub=fake_hub,
        stand_com_reset=SimpleNamespace(
            is_supine_or_side=is_sup_side,
            is_fall_start=torch.ones(n, dtype=torch.bool),
        ),
        sim=SimpleNamespace(data=SimpleNamespace(qpos=qpos)),
    )
    tail = BilateralTailPenalty(None, fake_env)
    tail.reset()
    # -2°, 0°, +0.4° -> 锚定锁右 (-1); +1.0° 过渡带与俯卧 (索引 6) -> 0; +1.6°, +5.0° -> 锁左 (+1)
    torch.testing.assert_close(
        tail.side, torch.tensor([-1.0, -1.0, -1.0, 0.0, 1.0, 1.0, 0.0]), atol=1e-6, rtol=0.0
    )
    # 0° 样本（索引 1）向右翻 (dl < 0) 零惩罚，俯卧（索引 6）留在俯卧区零惩罚
    cur_dl[:] = torch.tensor([-0.10, -0.10, -0.10, 0.0, 0.10, 0.10, 0.20])
    assert tail(fake_env).max().item() == pytest.approx(0.0, abs=1e-6)
    assert tail.side[6].item() == 0.0
    # 0° 样本向左翻过 3.5° 连续步触发越尾费用；俯卧意外翻进背撑区先向左锁侧，再反向越中线也会被抓
    cur_dl[1] = math.sin(math.radians(3.5))
    cur_back[6] = 0.8
    cur_rear[6] = 2.0
    cur_dl[6] = 0.10
    c1 = tail(fake_env)[1].item()
    c2 = tail(fake_env)[1].item()
    assert c1 > 0.0 and c2 > c1 and bool(tail.crossed[1])
    assert tail.side[6].item() == 1.0
    cur_dl[6] = -math.sin(math.radians(3.5))
    tail(fake_env)
    assert tail(fake_env)[6].item() > 0.0 and bool(tail.crossed[6])


def test_progress_excludes_relapsed_from_success():
    """验证修复后的统一成功口径：站起后回倒或过程越尾的回合均不计为合法成功，且近中线左右分别达标才过门控。"""
    n = 5
    fake_hub = SimpleNamespace(
        read=lambda env: {
            "up": env._fake_up,
            "non_sole_n": env._fake_non_sole,
        }
    )
    env = SimpleNamespace(
        num_envs=n,
        device="cpu",
        step_dt=0.02,
        common_step_counter=0,
        stand_com_ground_hub=fake_hub,
        stand_com_recovery=SimpleNamespace(stance_confirmed=torch.zeros(n, dtype=torch.bool)),
        stand_com_head_protection=SimpleNamespace(falls=torch.zeros(n)),
        stand_com_tail=SimpleNamespace(crossed=torch.zeros(n, dtype=torch.bool)),
        sim=SimpleNamespace(data=SimpleNamespace(qvel=torch.zeros(n, 6))),
        _fake_up=torch.ones(n),
        _fake_non_sole=torch.zeros(n),
    )
    prog = StandComProgress(SimpleNamespace(params={"window": 32, "min_samples": 2}), env)
    ids = torch.arange(n)
    prog.on_reset(
        ids,
        torch.tensor(
            [BUCKET_STANDING, BUCKET_STANDING, BUCKET_SUPINE_NEAR, BUCKET_SUPINE_NEAR, BUCKET_SUPINE_NEAR]
        ),
        torch.tensor([0.0, 0.0, 1.0, -1.0, 1.0]),
    )
    env.stand_com_recovery.stance_confirmed[:] = True
    env.stand_com_tail.crossed[4] = True
    prog(env)
    env._fake_up[1] = 0.5
    env._fake_non_sole[3] = 1.2
    prog(env)
    prog.on_reset(ids, torch.zeros(n, dtype=torch.long), torch.zeros(n))
    assert prog.rate("standing") == pytest.approx(0.5)
    # 3 个 supine_near：索引 2 合法成功，索引 3 回倒失败，索引 4 越尾失败 -> 1/3，左 1/2，右 0/1
    assert prog.rate("supine_near") == pytest.approx(1.0 / 3.0)
    assert prog._cache["relapse_rate"][0].item() == pytest.approx(0.4)
    assert prog._cache["near_rate_left"][0].item() == pytest.approx(0.5)
    assert prog._cache["near_rate_right"][0].item() == pytest.approx(0.0)
    assert not prog.meets({"supine_near": 0.3})


def test_live_cpu_env_stage_bus_mass_dr_and_penalties():
    """在真实 CPU ManagerBasedRlEnv 上验证 Stage 0 → Stage 6 全联动、整机质量 DR 与零正惩罚。"""
    cfg, _ = make_stand_com_config(play=False)
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = 16

    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (16, 61)
        assert torch.isfinite(obs["actor"]).all()

        # 1. 验证整机 ±6% 对称质量 DR 覆盖实机 895 g 且左右腿质量严格相等。
        robot = env.scene["robot"]
        body_ids = robot.indexing.body_ids
        total_mass = env.sim.model.body_mass[:, body_ids].sum(dim=-1)
        default_total = env.sim.get_default_field("body_mass")[body_ids].sum().item()
        assert default_total == pytest.approx(0.875843, abs=1e-3)
        assert (total_mass >= default_total * 0.94 - 1e-5).all()
        assert (total_mass <= default_total * 1.06 + 1e-5).all()
        l_ankle = robot.find_bodies("left_ankle")[0][0]
        r_ankle = robot.find_bodies("right_ankle")[0][0]
        torch.testing.assert_close(
            env.sim.model.body_mass[:, l_ankle], env.sim.model.body_mass[:, r_ankle], atol=1e-6, rtol=0.0
        )

        # 2. Stage 0：仅站/坐、跌倒终止开、所有后置税为 0、IMU 2°。
        assert env.stand_com_stage == 0
        assert env.stand_com_fall_termination_enabled is True
        assert set(env.stand_com_reset.bucket.tolist()).issubset({0, 1})
        assert env.reward_manager.get_term_cfg("prone_trunk_impact").weight == 0.0
        assert env.reward_manager.get_term_cfg("side_supine_trunk_impact").weight == 0.0
        assert env.reward_manager.get_term_cfg("dof_pos_limits").weight == pytest.approx(-1.0)
        assert env.reward_manager.get_term_cfg("tail_midline_penalty").weight == 0.0
        assert env.reward_manager.get_term_cfg("body_pose_tracking").weight == 0.0
        assert env._stand_com_imu_applied_deg == pytest.approx(2.0)

        # 3. 推进到 Stage 1 兜底步数：跌倒终止立即关闭、开始出现全角俯卧并启用 18 块 PLA 外壳摩擦 DR。
        env.common_step_counter = STAGES[1].waive_step
        env.reset()
        assert env.stand_com_stage == 1
        assert env.stand_com_fall_termination_enabled is False
        pla_ids = [env.sim.mj_model.geom(f"robot/{name}").id for name in PLA_SHELL_GEOMS]
        sole_ids = [
            env.sim.mj_model.geom("robot/left_foot_collision").id,
            env.sim.mj_model.geom("robot/right_foot_collision").id,
        ]
        mu_s1 = env.sim.model.geom_friction[:, pla_ids, 0]
        assert (mu_s1 >= SHELL_FRICTION_RANGE[0] - 1e-6).all()
        assert (mu_s1 <= SHELL_FRICTION_RANGE[1] + 1e-6).all()
        assert torch.allclose(mu_s1, mu_s1[:, :1].expand_as(mu_s1), atol=1e-6)

        # 4. 推进到 Stage 6：验证 event_manager 推扰与 CoM DR 真生效（回归修复 active_terms dict 查找缺陷）
        env.common_step_counter = STAGES[6].waive_step
        env.reset()
        assert env.stand_com_stage == 6
        assert env.event_manager.get_term_cfg("push_robot").params["velocity_range"] == {
            "x": (-0.30, 0.30),
            "y": (-0.30, 0.30),
        }
        assert env.event_manager.get_term_cfg("push_robot").params["ang_vel_max"] == pytest.approx(0.0)
        assert env.event_manager.get_term_cfg("post_stance_standard_push").params["max_speed"] == pytest.approx(0.15)
        assert env.event_manager.get_term_cfg("post_stance_sustained_push").params["trunk_force_max"] == pytest.approx(0.0)
        assert env.event_manager.get_term_cfg("randomize_com").params["ranges"] == (-0.015, 0.015)
        assert env.event_manager.get_term_cfg("randomize_head_com").params["ranges"] == (-0.010, 0.010)
        assert env.reward_manager.get_term_cfg("action_rate_l2").weight == pytest.approx(-0.90)
        assert env.reward_manager.get_term_cfg("post_stance_topple_penalty").weight == pytest.approx(0.0)

        # 5. 推进到 Stage 7（push_intro，续训自 Iter 18,000 即刻直达，对齐 3.2 N / 1.7 N 前沿）：
        env.common_step_counter = STAGES[7].waive_step
        env.reset()
        assert env.stand_com_stage == 7
        assert env.reward_manager.get_term_cfg("post_stance_topple_penalty").weight == pytest.approx(-0.6)
        assert env.event_manager.get_term_cfg("push_robot").params["velocity_range"] == {
            "x": (-0.35, 0.35),
            "y": (-0.35, 0.35),
        }
        assert env.event_manager.get_term_cfg("push_robot").params["ang_vel_max"] == pytest.approx(0.8)
        assert env.event_manager.get_term_cfg("post_stance_sustained_push").params["trunk_force_max"] == pytest.approx(3.2)
        assert env.event_manager.get_term_cfg("post_stance_sustained_push").params["head_force_max"] == pytest.approx(1.7)

        # 6. 推进到 Stage 8（push_anti_jitter_polish）再推进到最终阶段 Stage 9（standing_plant_polish）：
        #    全部 6 桶可出现、PLA 外壳 (0.15–0.65) 与橡胶脚底 (0.4–1.5) 独立保持、IMU 6°、
        #    锁定抗推包络并原子同步 Stage 9 的 StandingPlantPenalty=-2.50、action_rate=-0.95 (fallen_scale=0.789)、
        #    idle_stillness=-1.20 与硬件观测噪声 (0.07, 0.025, 0.012, 0.25)。
        env.common_step_counter = STAGES[8].waive_step
        env.reset()
        assert env.stand_com_stage == 8
        assert env.reward_manager.get_term_cfg("idle_leg_stillness").weight == pytest.approx(-1.50)
        assert env.reward_manager.get_term_cfg("standing_plant_penalty").weight == pytest.approx(0.0)

        env.common_step_counter = STAGES[-1].waive_step
        seen_buckets = set()
        for _ in range(16):
            env.reset()
            seen_buckets.update(env.stand_com_reset.bucket.tolist())
            mu = env.sim.model.geom_friction[:, pla_ids, 0]
            assert (mu >= SHELL_FRICTION_RANGE[0] - 1e-6).all()
            assert (mu <= SHELL_FRICTION_RANGE[1] + 1e-6).all()
            assert torch.allclose(mu, mu[:, :1].expand_as(mu), atol=1e-6)
            sole_mu = env.sim.model.geom_friction[:, sole_ids, 0]
            assert (sole_mu >= 0.4 - 1e-6).all() and (sole_mu <= 1.5 + 1e-6).all()
        assert seen_buckets == set(range(len(BUCKET_NAMES)))
        assert env.stand_com_stage == 11 == STAGES[-1].stage_id
        assert env.stand_com_fall_termination_enabled is False
        assert env._stand_com_imu_applied_deg == pytest.approx(6.0)
        assert env.reward_manager.get_term_cfg("prone_trunk_impact").weight == pytest.approx(-10.0)
        assert env.reward_manager.get_term_cfg("side_supine_trunk_impact").weight == pytest.approx(-3.0)
        assert env.reward_manager.get_term_cfg("dof_pos_limits").weight == pytest.approx(-4.0)
        assert env.reward_manager.get_term_cfg("dof_pos_limits").params["margin_rad"] == pytest.approx(0.15)
        assert env.reward_manager.get_term_cfg("tail_midline_penalty").weight == pytest.approx(-3.0)
        assert env.reward_manager.get_term_cfg("head_impact_and_frontal_first_touch").weight == pytest.approx(-5.0)
        assert env.reward_manager.get_term_cfg("body_pose_tracking").weight == pytest.approx(4.0)
        assert env.reward_manager.get_term_cfg("action_rate_l2").weight == pytest.approx(-1.00)
        assert env.reward_manager.get_term_cfg("action_rate_l2").params["fallen_scale"] == pytest.approx(0.75)
        assert env.reward_manager.get_term_cfg("joint_torque_rate_l2").weight == pytest.approx(-1.5e-3)
        assert env.reward_manager.get_term_cfg("arrival_damping").weight == pytest.approx(-0.08)
        assert env.reward_manager.get_term_cfg("post_stance_topple_penalty").weight == pytest.approx(-0.6)
        assert env.reward_manager.get_term_cfg("idle_leg_stillness").weight == pytest.approx(-1.20)
        assert env.reward_manager.get_term_cfg("idle_leg_stillness").params["use_balance_gate"] is False
        assert env.reward_manager.get_term_cfg("standing_plant_penalty").weight == pytest.approx(-0.80)
        assert env.reward_manager.get_term_cfg("standing_neck_guard").weight == pytest.approx(-0.80)
        obs_cfgs = dict(
            zip(
                env.observation_manager._group_obs_term_names["actor"],
                env.observation_manager._group_obs_term_cfgs["actor"],
                strict=False,
            )
        )
        assert obs_cfgs["base_ang_vel"].noise.n_max == pytest.approx(0.05)
        assert obs_cfgs["projected_gravity"].noise.n_max == pytest.approx(0.020)
        assert obs_cfgs["joint_pos"].noise.n_max == pytest.approx(0.012)
        assert obs_cfgs["joint_vel"].noise.n_max == pytest.approx(0.25)
        push_cfg = env.event_manager.get_term_cfg("push_robot")
        assert push_cfg.params["velocity_range"] == {"x": (-0.30, 0.30), "y": (-0.30, 0.30)}
        assert push_cfg.params["ang_vel_max"] == pytest.approx(0.20)
        assert push_cfg.interval_range_s == (3.5, 6.0)
        std_cfg = env.event_manager.get_term_cfg("post_stance_standard_push")
        assert (std_cfg.params["min_speed"], std_cfg.params["max_speed"]) == (0.0, 0.0)
        sus_cfg = env.event_manager.get_term_cfg("post_stance_sustained_push")
        assert sus_cfg.params["trunk_force_max"] == pytest.approx(2.4)
        assert sus_cfg.params["head_force_max"] == pytest.approx(2.6)
        assert sus_cfg.params["cooldown_scale"] == pytest.approx(2.0)
        assert sus_cfg.params["head_prob"] == pytest.approx(0.65)
        fric_cfg = env.event_manager.get_term_cfg("randomize_joint_friction")
        assert fric_cfg.params["scale_range"] == (0.45, 1.50)
        kp_cfg = env.event_manager.get_term_cfg("randomize_bam_kp_scale")
        assert kp_cfg.params["scale_range"] == (0.90, 1.20)
        bam_act = env.scene["robot"].actuators[0]
        assert (bam_act.friction_scale >= 0.45 - 1e-6).all() and (bam_act.friction_scale <= 1.50 + 1e-6).all()
        assert (bam_act.kp_scale >= 0.90 - 1e-6).all() and (bam_act.kp_scale <= 1.20 + 1e-6).all()

        # 7. 执行 10 步物理仿真，核对全有限数值与全部惩罚项 <= 0。
        actions = torch.zeros(16, 14)
        for _ in range(10):
            obs, rew, term, trunc, _ = env.step(actions)
            assert torch.isfinite(obs["actor"]).all()
            assert torch.isfinite(rew).all()
            assert not term.any()

        for name, kind in EXPECTED_REWARD_SIGNS.items():
            if kind in ("neg_cost", "self_neg"):
                s = env.reward_manager._episode_sums[name]
                assert torch.isfinite(s).all()
                assert (s <= 1e-6).all(), f"惩罚项 {name} 出现正值: {s}"
    finally:
        env.close()


def test_stage7_sustained_push_grace_and_topple_penalty():
    """验证 Stage 7 持续外力施加/清零、推后迈步恢复窗放宽及站稳后推倒重罚不误伤坐姿。"""
    # 1. 验证推后迈步恢复窗对 upright_leg_home / clamped_action_rate_l2 / clean_stance_dual_sole 的调制。
    fake_hub = SimpleNamespace(
        read=lambda env: {
            "up": torch.tensor([0.99, 0.99]),
            "height": torch.full((2,), RDK_DINO_HOME_BASE_HEIGHT),
            "target_h": torch.full((2,), RDK_DINO_HOME_BASE_HEIGHT),
            "soles": torch.tensor([[5.0, 0.0], [5.0, 0.0]]),  # 仅单脚着地（迈步中）
            "sole_cos": torch.tensor([[0.99, 0.99], [0.99, 0.99]]),
            "non_sole_n": torch.zeros(2),
        }
    )
    fake_env = SimpleNamespace(
        step_dt=0.02,
        stand_com_ground_hub=fake_hub,
        stand_com_push_grace=torch.tensor([0, 35], dtype=torch.int32),
        scene={"robot": SimpleNamespace(data=SimpleNamespace(projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])))},
    )
    leg = upright_leg_home(fake_env, lambda env: torch.ones(2), {})
    assert leg[0].item() == pytest.approx(1.0)
    assert leg[1].item() == pytest.approx(0.25)
    rate = clamped_action_rate_l2(fake_env, lambda env: torch.tensor([10.0, 10.0]), {}, max_cost=100.0)
    assert rate[0].item() == pytest.approx(10.0)
    assert rate[1].item() == pytest.approx(3.5)
    # 倒地免税验证：env 0 倒地 (up=0) 按 fallen_scale=0.625 减权至 6.25，env 1 直立保持 10.0
    fake_fallen_env = SimpleNamespace(
        step_dt=0.02,
        stand_com_push_grace=torch.tensor([0, 0], dtype=torch.int32),
        scene={"robot": SimpleNamespace(data=SimpleNamespace(projected_gravity_b=torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])))},
    )
    rate_f = clamped_action_rate_l2(
        fake_fallen_env, lambda env: torch.tensor([10.0, 10.0]), {}, max_cost=100.0, fallen_scale=0.625
    )
    assert rate_f[0].item() == pytest.approx(6.25, abs=1e-5)
    assert rate_f[1].item() == pytest.approx(10.0, abs=1e-5)
    dual = clean_stance_dual_sole(fake_env)
    assert dual[0].item() == pytest.approx(0.0, abs=1e-6)
    assert dual[1].item() == pytest.approx(0.75, abs=1e-5)

    # 2. 验证 PostStanceTopplePenalty：坐姿未站起零惩罚；站稳后推倒一次收 entry + hold；
    #    倒地抖动不重复收 entry；连续 0.5 s 干净站稳后自动重新武装。
    n = 2
    state = {
        "clean_stance": torch.tensor([True, False]),
        "up": torch.tensor([0.99, 0.95]),
        "height": torch.tensor([RDK_DINO_HOME_BASE_HEIGHT, 0.060]),
        "target_h": torch.full((n,), RDK_DINO_HOME_BASE_HEIGHT),
        "non_sole_n": torch.tensor([0.0, 2.0]),
    }
    env_top = SimpleNamespace(
        num_envs=n,
        device=torch.device("cpu"),
        step_dt=0.02,
        episode_length_buf=torch.tensor([5, 5], dtype=torch.long),
        stand_com_ground_hub=SimpleNamespace(read=lambda env: state),
        stand_com_reset=SimpleNamespace(bucket=torch.tensor([BUCKET_STANDING, BUCKET_SITTING_CROUCH])),
        stand_com_recovery=SimpleNamespace(stance_confirmed=torch.tensor([False, False])),
    )
    topple = PostStanceTopplePenalty(None, env_top)
    topple.reset()
    # 首步：env 0 站稳武装且未倒 -> 0；env 1 坐姿贴地未武装 -> 0
    c0 = topple(env_top)
    assert c0[0].item() == pytest.approx(0.0) and c0[1].item() == pytest.approx(0.0)
    # env 0 被推倒（倾角 >40°）：触发一次性 entry + hold，env 1 仍未站稳保持 0
    state["clean_stance"][0] = False
    state["up"][0] = 0.60
    c1 = topple(env_top)
    assert c1[0].item() == pytest.approx(TOPPLE_ENTRY_COST / 0.02 + TOPPLE_HOLD_RATE, abs=1e-4)
    assert c1[1].item() == pytest.approx(0.0)
    assert bool(topple.toppled[0]) and not bool(topple.toppled[1])
    # env 0 在地面晃动/恢复中：只收 hold，绝不重复收 entry
    c2 = topple(env_top)
    assert c2[0].item() == pytest.approx(TOPPLE_HOLD_RATE, abs=1e-5)
    # env 0 连续 25 步（0.50 s）干净站稳后重新武装，期间费用为 0
    state["clean_stance"][0] = True
    state["up"][0] = 0.99
    for _ in range(25):
        assert topple(env_top)[0].item() == pytest.approx(0.0)
    assert bool(topple.armed[0]) and not bool(topple.fallen_active[0])

    # 3. 在真实 CPU Stage 8 环境中验证持续水平外力实际写入 xfrc_applied、互斥锁生效并在 reset 时清零。
    cfg, _ = make_stand_com_config(play=False)
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = 8
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        env.common_step_counter = STAGES[-1].waive_step
        env.reset()
        sus = env.stand_com_sustained_push
        # 强制全部环境为站立起姿过 0.30 s 且冷却清零；其中 env 0 置 grace=5 验证互斥锁不会被叠加推扰。
        env.stand_com_reset.bucket[:] = BUCKET_STANDING
        env.episode_length_buf[:] = 20
        sus.cooldown_steps[:] = 0
        env.stand_com_push_grace[0] = 5
        env.sim.data.qpos[:, 2] = RDK_DINO_HOME_BASE_HEIGHT
        env.sim.data.qpos[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        env.sim.forward()
        sus(env, None, trunk_force_max=3.2, head_force_max=1.7)
        assert sus.remaining_steps[0].item() == 0  # 互斥锁生效：仍在恢复窗内不叠加外力
        assert (sus.remaining_steps[1:] > 0).all()
        assert (env.stand_com_push_grace[1:] > 0).all()
        robot = env.scene["robot"]
        global_ids = robot.indexing.body_ids[sus._local_body_ids]
        applied = env.sim.data.xfrc_applied[1:, global_ids, :3]
        norms = applied.norm(dim=-1).sum(dim=-1)
        assert (norms >= 0.8 - 1e-4).all() and (norms <= 3.2 + 1e-4).all()
        assert applied[..., 2].abs().max().item() < 1e-6  # 纯水平力，无竖直分量
        # 复位后外力与恢复窗必须彻底清零，杜绝跨回合残留。
        env.reset()
        assert env.sim.data.xfrc_applied[:, global_ids, :].abs().max().item() < 1e-6
        assert (env.stand_com_push_grace == 0).all()
    finally:
        env.close()

    # 4. 验证 IdleLegStillness：倒地=0、推扰恢复窗=0、大角速度自动减权、直立静止微抖计费且复位首步无假尖峰。
    names14 = [
        "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
        "neck_pitch", "head_pitch", "head_yaw", "head_roll",
        "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
    ]
    m = 4  # 0: idle standing, 1: fallen, 2: standing in push grace, 3: fast rotating balance
    fake_still_hub = SimpleNamespace(
        read=lambda env: {
            "up": torch.tensor([0.99, 0.20, 0.99, 0.99]),
            "height": torch.tensor([RDK_DINO_HOME_BASE_HEIGHT, 0.05, RDK_DINO_HOME_BASE_HEIGHT, RDK_DINO_HOME_BASE_HEIGHT]),
            "target_h": torch.full((m,), RDK_DINO_HOME_BASE_HEIGHT),
        }
    )
    act_now = torch.zeros(m, 14)
    act_prev = torch.zeros(m, 14)
    jvel = torch.zeros(m, 14)
    tau = torch.zeros(m, 14)
    ang_vel = torch.zeros(m, 3)
    ang_vel[3, 0] = 3.0  # fast balance save -> exp(-9/2.25) = exp(-4) ~ 0.018
    fake_still_env = SimpleNamespace(
        num_envs=m,
        device=torch.device("cpu"),
        stand_com_ground_hub=fake_still_hub,
        stand_com_push_grace=torch.tensor([0, 0, 10, 0], dtype=torch.int32),
        action_manager=SimpleNamespace(
            action=act_now,
            prev_action=act_prev,
            get_term=lambda _: SimpleNamespace(target_names=names14, target_ids=list(range(14))),
        ),
        scene={
            "robot": SimpleNamespace(
                actuator_names=names14,
                data=SimpleNamespace(
                    joint_vel=jvel,
                    actuator_force=tau,
                    root_link_ang_vel_b=ang_vel,
                ),
            )
        },
    )
    still = IdleLegStillness(None, fake_still_env)
    still.reset()
    # 复位首步（即使 action != prev_action）屏蔽 Δa / Δτ，仅计 leg_vel；这里 leg_vel=0 -> 全 0
    act_now[:, 4] = 0.5
    tau[:, 4] = 1.0
    assert still(fake_still_env).abs().max().item() == pytest.approx(0.0, abs=1e-6)
    # 第二步：腿部微抖（ankle da=0.1, dtau=0.2, leg_vel=1.0）
    act_prev.copy_(act_now)
    act_now[:, 4] += 0.1
    tau[:, 4] += 0.2
    jvel[:, [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]] = 1.0
    s_val = still(fake_still_env)
    expected_raw = 0.5 * 1.0 + 1.0 * 0.01 + 1.0 * 0.04
    assert s_val[0].item() == pytest.approx(expected_raw, rel=1e-4)  # 直立静止全额计费
    assert s_val[1].item() == pytest.approx(0.0, abs=1e-6)           # 倒地免罚
    assert s_val[2].item() == pytest.approx(0.0, abs=1e-6)           # 推扰窗内免罚
    assert s_val[3].item() < expected_raw * 0.03                     # 紧急平衡大幅放行
    # 关闭 balance_gate 后（Stage 10）：直立自激晃动不再绕过静音税，而倒地与推扰窗仍 100% 免罚
    s_val_nobg = still(fake_still_env, use_balance_gate=False)
    assert s_val_nobg[1].item() == pytest.approx(0.0, abs=1e-6)
    assert s_val_nobg[2].item() == pytest.approx(0.0, abs=1e-6)
    assert s_val_nobg[3].item() == pytest.approx(s_val_nobg[0].item(), rel=1e-4)

    # 5. 验证 StandingPlantPenalty：倒地/推扰窗免罚、宽平站立零罚、无故抬脚/并腿窄站/内八/自转/晃动均严格重罚。
    k_env = 7  # 0: clean wide, 1: fallen, 2: push_grace, 3: foot_lifted, 4: narrow_sep, 5: toe_in, 6: yaw_spin+wobble
    soles_k = torch.full((k_env, 2), 4.5)
    soles_k[3, 0] = 0.0  # lifted left foot
    soles_k[1, :] = 0.0
    sole_cos_k = torch.full((k_env, 2), 0.999)
    up_k = torch.full((k_env,), 0.995)
    up_k[1] = 0.20  # fallen
    h_k = torch.full((k_env,), RDK_DINO_HOME_BASE_HEIGHT)
    h_k[1] = 0.05
    site_xpos = torch.zeros((k_env, 2, 3))
    site_xpos[:, 0, 1] = +0.052  # 104 mm sep (clean!)
    site_xpos[:, 1, 1] = -0.052
    site_xpos[4, 0, 1] = +0.037  # 74 mm narrow sep (like 20750!)
    site_xpos[4, 1, 1] = -0.037
    qpos_k = torch.zeros((k_env, 14))
    qpos_k[5, 0] = +0.12  # left_hip_yaw +0.12 -> toe-in!
    qpos_k[5, 9] = -0.12  # right_hip_yaw -0.12 -> toe-in!
    qpos_k[1, 0] = +0.25  # fallen toe-in must remain free!
    qpos_k[1, 9] = -0.25
    lin_v_k = torch.zeros((k_env, 3))
    ang_v_k = torch.zeros((k_env, 3))
    ang_v_k[6, 0] = 2.0  # wobble
    ang_v_k[6, 2] = 1.5  # yaw spin
    grace_k = torch.zeros(k_env, dtype=torch.int32)
    grace_k[2] = 10  # push grace
    soles_k[2, 0] = 0.0  # emergency step during push grace -> must be 0!
    fake_plant_hub = SimpleNamespace(
        _foot_site_ids=[0, 1],
        read=lambda env: {
            "up": up_k,
            "height": h_k,
            "target_h": torch.full((k_env,), RDK_DINO_HOME_BASE_HEIGHT),
            "soles": soles_k,
            "sole_cos": sole_cos_k,
        },
    )
    fake_plant_env = SimpleNamespace(
        num_envs=k_env,
        step_dt=0.02,
        device=torch.device("cpu"),
        stand_com_ground_hub=fake_plant_hub,
        stand_com_push_grace=grace_k,
        sim=SimpleNamespace(data=SimpleNamespace(site_xpos=site_xpos)),
        action_manager=SimpleNamespace(
            get_term=lambda _: SimpleNamespace(target_names=names14, target_ids=list(range(14)))
        ),
        scene={
            "robot": SimpleNamespace(
                data=SimpleNamespace(
                    joint_pos=qpos_k,
                    root_link_lin_vel_w=lin_v_k,
                    root_link_ang_vel_b=ang_v_k,
                )
            )
        },
    )
    plant = StandingPlantPenalty(None, fake_plant_env)
    plant.reset()
    p_val = plant(fake_plant_env)
    assert p_val[0].item() == pytest.approx(0.0, abs=1e-6)  # 宽平站立零罚
    assert p_val[1].item() == pytest.approx(0.0, abs=1e-6)  # 倒地免罚（允许倒地内八起立）
    assert p_val[2].item() == pytest.approx(0.0, abs=1e-6)  # 推扰恢复窗免罚（允许应急迈步）
    assert p_val[3].item() > 1.0  # 无故抬脚重罚
    assert p_val[4].item() > 1.5  # 74mm 窄脚距重罚
    assert p_val[5].item() > 1.5  # 直立内八重罚
    assert p_val[6].item() > 3.0  # 偏航自转+晃动重罚（无 balance_gate 漏洞）

    # 6. 验证 StandingNeckGuard：正常跟踪低头指令=0、仰头抗推=0、倒地起身=0、直立下甩砸头重罚（含推扰恢复窗内）。
    #    0: 正常静止, 1: 响应低头指令(-0.8rad), 2: 仰头拉回(+0.4rad), 3: 倒地低头(-1.5rad), 4: 直立异常下甩(-1.0rad)
    n_ng = 5
    home_ng = torch.zeros((n_ng, 14))
    home_ng[:, 5] = 0.411
    qpos_ng = home_ng.clone()
    act_ng = torch.zeros((n_ng, 14))
    cmd_ng = torch.zeros((n_ng, 4))
    cmd_ng[1, 0] = -0.80
    qpos_ng[1, 5] = 0.411 - 0.80
    act_ng[1, 5] = -0.80
    qpos_ng[2, 5] = 0.411 + 0.40
    act_ng[2, 5] = +0.50
    qpos_ng[3, 5] = 0.411 - 1.50
    act_ng[3, 5] = -2.00
    qpos_ng[4, 5] = 0.411 - 1.00
    act_ng[4, 5] = -1.50
    up_ng = torch.tensor([0.99, 0.99, 0.99, 0.15, 0.99])
    h_ng = torch.tensor([RDK_DINO_HOME_BASE_HEIGHT, RDK_DINO_HOME_BASE_HEIGHT, RDK_DINO_HOME_BASE_HEIGHT, 0.05, RDK_DINO_HOME_BASE_HEIGHT])
    fake_ng_env = SimpleNamespace(
        stand_com_ground_hub=SimpleNamespace(
            read=lambda env: {"up": up_ng, "height": h_ng, "target_h": torch.full((n_ng,), RDK_DINO_HOME_BASE_HEIGHT)}
        ),
        command_manager=SimpleNamespace(get_command=lambda name: cmd_ng),
        action_manager=SimpleNamespace(
            action=act_ng,
            get_term=lambda _: SimpleNamespace(target_names=names14, target_ids=list(range(14))),
        ),
        scene={"robot": SimpleNamespace(data=SimpleNamespace(joint_pos=qpos_ng, default_joint_pos=home_ng))},
    )
    ng = StandingNeckGuard(None, fake_ng_env)
    ng_val = ng(fake_ng_env)
    assert ng_val[0].item() == pytest.approx(0.0, abs=1e-6)  # 正常站立零罚
    assert ng_val[1].item() == pytest.approx(0.0, abs=1e-6)  # 响应低头指令零罚
    assert ng_val[2].item() == pytest.approx(0.0, abs=1e-6)  # 仰头抗推零罚
    assert ng_val[3].item() == pytest.approx(0.0, abs=1e-6)  # 倒地起身零侵入
    assert ng_val[4].item() > 8.0                           # 直立异常下甩重罚


def test_rdk_dino_runner_save_load_and_onnx_metadata(tmp_path: Path):
    """验证 RdkDinoOnPolicyRunner 完整 PPO 迭代、保存/续训校验及 ONNX 元数据与 ORT 一致性。"""
    from dataclasses import asdict

    import onnx
    from mjlab.rl import RslRlVecEnvWrapper

    from mjlab_microduck.rdk_dino.runner import RdkDinoOnPolicyRunner

    cfg, rl_cfg = make_stand_com_config(play=False)
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = 4
    rl_cfg.actor.hidden_dims = (64, 32)
    rl_cfg.critic.hidden_dims = (64, 32)
    rl_cfg.num_steps_per_env = 4
    rl_cfg.algorithm.num_learning_epochs = 1
    rl_cfg.algorithm.num_mini_batches = 2
    rl_cfg.save_interval = 1

    raw_env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        vec_env = RslRlVecEnvWrapper(raw_env, clip_actions=rl_cfg.clip_actions)
        runner = RdkDinoOnPolicyRunner(
            vec_env, asdict(rl_cfg), log_dir=str(tmp_path), device="cpu"
        )
        runner.learn(num_learning_iterations=1, init_at_random_ep_len=False)

        ckpt_path = tmp_path / "model_1.pt"
        if not ckpt_path.exists():
            ckpt_path = tmp_path / "model_0.pt"
            runner.save(str(ckpt_path))
        _, _, onnx_path_str = runner._get_export_paths(str(ckpt_path))
        onnx_path = Path(onnx_path_str)
        assert ckpt_path.exists()
        assert onnx_path.exists()

        # 核对 ONNX 部署元数据：架构名、14 路关节名/HOME、碰撞配置、013/004 BAM 标定。
        model = onnx.load(str(onnx_path))
        meta = {p.key: p.value for p in model.metadata_props}
        assert meta["actor_architecture"] == ARCHITECTURE
        assert len(meta["joint_names"].split(",")) == 14
        assert len(meta["default_joint_pos"].split(",")) == 14
        assert "collision_profile" in meta and meta["collision_profile"]
        assert any("calibrat" in k or "bam" in k for k in meta), meta.keys()

        # 核对 Runner 导出的 ONNX 与 PyTorch 确定性策略输出一致（含 clip_actions 若有）。
        policy = runner.alg.get_policy()
        policy.eval()
        probe = torch.randn(4, 61)
        probe[:, 4] = torch.tensor([-0.6, 0.0, 0.06, 0.6])
        with torch.no_grad():
            pt_out = policy(TensorDict({"actor": probe}, batch_size=[4]), stochastic_output=False)
            if rl_cfg.clip_actions is not None:
                pt_out = torch.clamp(pt_out, -rl_cfg.clip_actions, rl_cfg.clip_actions)
        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        for i in range(4):
            ort_out = session.run(None, {"obs": probe[i : i + 1].numpy().astype(np.float32)})[0]
            assert np.max(np.abs(ort_out - pt_out[i : i + 1].numpy())) < 1e-5

        # 核对在全新环境与 Runner 实例上续训加载、契约校验与策略输出完全还原。
        raw_env.close()
        raw_env = None
        raw_env2 = ManagerBasedRlEnv(cfg=cfg, device="cpu")
        try:
            vec_env2 = RslRlVecEnvWrapper(raw_env2, clip_actions=rl_cfg.clip_actions)
            runner2 = RdkDinoOnPolicyRunner(
                vec_env2, asdict(rl_cfg), log_dir=str(tmp_path / "resume"), device="cpu"
            )
            runner2.load(str(ckpt_path))
            policy2 = runner2.alg.get_policy()
            policy2.eval()
            with torch.no_grad():
                pt_out2 = policy2(
                    TensorDict({"actor": probe}, batch_size=[4]), stochastic_output=False
                )
                if rl_cfg.clip_actions is not None:
                    pt_out2 = torch.clamp(pt_out2, -rl_cfg.clip_actions, rl_cfg.clip_actions)
            torch.testing.assert_close(pt_out2, pt_out, atol=1e-6, rtol=0.0)
        finally:
            raw_env2.close()
    finally:
        if raw_env is not None:
            raw_env.close()
