"""验证 GroundPick 续训的 70.stp 物理修正、板端滤波对齐、探索约束与触地/回站成本。"""

from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mjlab.managers import SceneEntityCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import dump_yaml
from rsl_rl.models import MLPModel

import mjlab_microduck.rdk_dino.tasks  # noqa: F401
from mjlab_microduck.rdk_dino.fitted_control import environment_calibration
from mjlab_microduck.rdk_dino.position_target_filter import (
    FilteredJointPositionAction,
    FilteredJointPositionActionCfg,
    quantize_position_targets,
)
from mjlab_microduck.rdk_dino.robot.contact_profiles import training_contact_profile
from mjlab_microduck.rdk_dino.robot.rdk_dino_constants import (
    RDK_DINO_HOME_BASE_HEIGHT,
    SHELL_DEFAULT_FRICTION,
    get_rdk_dino_supine_contact_spec,
)
from mjlab_microduck.rdk_dino.robot.rdk_dino_contact import (
    FOOT_PAD_GEOMS,
    SHELL_GROUND_CONTACT_GEOMS,
)
from mjlab_microduck.rdk_dino.runner import RdkDinoOnPolicyRunner
from mjlab_microduck.rdk_dino.tasks.geometry import RECIPE_BASE_HEIGHT
from mjlab_microduck.rdk_dino.tasks.ground_pick_continuation import (
    APPROACH_RELEASE_END,
    BASE_ENTROPY_COEF,
    BASE_EXPLORATION_MAX_STD,
    BOARD_OUTPUT_LOWPASS_ALPHA,
    CONTINUATION_CONTACT_SENSOR_MAXMATCH,
    CONTINUATION_SIM_NCONMAX,
    CONTINUATION_VIN_DROP_GAIN_RANGE,
    CONTINUATION_VIN_RANGE,
    ENCODER_BIAS_DR_RANGE,
    EXPLORATION_DISTRIBUTION_CLASS,
    EXPLORATION_MIN_STD,
    FOOT_FRICTION_RANGE,
    JOINT_FRICTION_DR_RANGE,
    MASS_INERTIA_DR_BODIES,
    MASS_INERTIA_DR_RANGE,
    MOUTH_PAYLOAD_RANGE_KG,
    PICKUP_HEIGHT,
    PRECISION_ENTROPY_COEF,
    PRECISION_EXPLORATION_MAX_STD,
    RESET_HEIGHT_OFFSETS,
    SHELL_FRICTION_RANGE,
    WEAK_SUPPLY_DROP_GAIN,
    WEAK_SUPPLY_VIN,
    configure_ground_pick_agent,
    configure_ground_pick_continuation,
    foot_tilt_cost,
    forward_com_margin_cost,
    head_support_cost,
    measure_rdk_dino_home_mouth_height,
    mouth_below_floor_cost,
    return_back_pitch_cost,
    rise_pitch_speed_cost,
    stratify_ground_pick_supply,
)
from mjlab_microduck.rdk_dino.tasks.pick_motion import DESCENT_END, HOLD_END, RISE_END
from mjlab_microduck.rdk_dino.tasks.rdk_dino_ground_pick_env_cfg import (
    make_ground_pick_env_cfg,
)

TASK_ID = "Mjlab-GroundPick-Flat-RDK_Dino"
BASE_CHECKPOINT = (
    Path(__file__).resolve().parents[1]
    / "training/rdk_dino/checkpoints/ground_pick/pick_13750.pt"
)


def test_head_penalty_catches_a_single_physics_step():
    """触地脉冲出现在倒数第三个子步时，仍需计入该控制步的成本。"""
    force = torch.zeros((3, 1, 4, 3))
    force[:, 0, 2, 2] = torch.tensor([0.1, 3.25, 50.0])
    env = SimpleNamespace(scene={"head": SimpleNamespace(data=SimpleNamespace(force_history=force))})
    torch.testing.assert_close(head_support_cost(env, "head"), torch.tensor([0.0, 3.0, 8.0]))


def test_mouth_penalty_uses_height_above_the_local_floor():
    """按各环境地面标高计量，跟地面保持正间隙时成本为零。"""
    sites = torch.tensor([[[0.0, 0.0, 0.495]], [[0.0, 0.0, 1.001]]])
    data = SimpleNamespace(site_pos_w=sites)

    class Scene(dict):
        env_origins = torch.tensor([[0.0, 0.0, 0.5], [0.0, 0.0, 1.0]])

    env = SimpleNamespace(scene=Scene(robot=SimpleNamespace(data=data)))
    cfg = SceneEntityCfg("robot", site_ids=[0])
    torch.testing.assert_close(
        mouth_below_floor_cost(env, cfg), torch.tensor([1.0, 0.0]), atol=1e-5, rtol=0.0
    )


def test_return_penalty_tracks_signed_pitch_only_at_tail():
    """相同后仰速度在俯身及尾段产生不同成本，前倾回正保留速度空间。"""
    phase = torch.tensor([0.40, 0.90, 0.90, 0.90, 0.90]) * torch.pi * 2
    command = torch.stack((phase.cos(), phase.sin(), torch.zeros_like(phase)), dim=1)
    pitch = torch.deg2rad(torch.tensor([-10.0, -10.0, 30.0, 0.0, 0.0]))
    data = SimpleNamespace(
        projected_gravity_b=torch.stack((pitch.sin(), torch.zeros_like(pitch), -pitch.cos()), dim=1),
        root_link_ang_vel_b=torch.tensor(
            [
                [0.0, -1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        ),
    )
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=data)},
        command_manager=SimpleNamespace(get_command=lambda name: command),
    )
    costs = return_back_pitch_cost(env, SceneEntityCfg("robot"), "twist", 0.80)
    assert costs[1] > costs[3] > 0.0
    torch.testing.assert_close(costs[[0, 2, 4]], torch.zeros(3))


def test_supply_stratification_keeps_the_unselected_worlds():
    """保证 1/4 环境覆盖 6.5 V + 0.2 压降，其余环境维持原有随机化（含 8.4 V 上限）。"""
    actuator = SimpleNamespace(
        cfg=SimpleNamespace(
            vin_range=CONTINUATION_VIN_RANGE,
            vin_drop_gain_range=CONTINUATION_VIN_DROP_GAIN_RANGE,
        ),
        vin_tensor=torch.full((8, 1), 8.2),
        vin_drop_gain=torch.full((8, 1), 0.1),
    )
    env = SimpleNamespace(scene={"robot": SimpleNamespace(actuators=(actuator,))})
    stratify_ground_pick_supply(env, None)
    torch.testing.assert_close(
        actuator.vin_tensor[:, 0], torch.tensor([WEAK_SUPPLY_VIN, 8.2, 8.2, 8.2] * 2)
    )
    torch.testing.assert_close(
        actuator.vin_drop_gain[:, 0], torch.tensor([WEAK_SUPPLY_DROP_GAIN, 0.1, 0.1, 0.1] * 2)
    )
    with pytest.raises(ValueError, match="startup event"):
        stratify_ground_pick_supply(env, torch.tensor([0]))


def test_rise_pitch_speed_cost_targets_whip_up_during_rise_only():
    """平顺起立(<=105°/s)和俯身期成本为零，起身猛抬(159°/s)产生清晰惩罚。"""
    phase = torch.tensor([0.40, 0.55, 0.55, 0.55, 0.90]) * torch.pi * 2
    command = torch.stack((phase.cos(), phase.sin(), torch.zeros_like(phase)), dim=1)
    speeds = torch.deg2rad(torch.tensor([-160.0, -100.0, -159.0, 120.0, -160.0]))
    ang_vel = torch.zeros((5, 3))
    ang_vel[:, 1] = speeds
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=SimpleNamespace(root_link_ang_vel_b=ang_vel))},
        command_manager=SimpleNamespace(get_command=lambda name: command),
    )
    costs = rise_pitch_speed_cost(env, SceneEntityCfg("robot"), "twist", HOLD_END, RISE_END)
    torch.testing.assert_close(costs[[0, 1, 3, 4]], torch.zeros(4))
    assert float(costs[2]) > 1.0


def test_foot_tilt_cost_catches_toe_tipping_and_ignores_flat_stance():
    """足底平踏(<=1.2°)零成本，踮脚尖(2°~6°)随倾角单调快速放大。"""
    angles = torch.deg2rad(torch.tensor([0.0, 1.0, 2.5, 5.0]))
    quats = torch.zeros((4, 2, 4))
    quats[:, :, 0] = (0.5 * angles).cos()[:, None]
    quats[:, :, 2] = (0.5 * angles).sin()[:, None]
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=SimpleNamespace(site_quat_w=quats))}
    )
    costs = foot_tilt_cost(env, SceneEntityCfg("robot", site_ids=[0, 1]))
    torch.testing.assert_close(costs[:2], torch.zeros(2))
    assert float(costs[3]) > float(costs[2]) > 0.2


def test_forward_com_margin_cost_tightens_during_rise_and_respects_yaw():
    """重心前缘护栏随相位从低位 17mm 收紧到起身中段与站立 6mm，且对世界航向不变。"""
    # 4 个环境：
    # 0: hold(0.40) comX=16mm (<=17mm -> 0)
    # 1: hold(0.40) comX=22mm (>17mm -> 1.0)
    # 2: mid-rise(0.60) comX=16mm (>11.87mm -> >0)
    # 3: stand(0.90) 旋转 +90° 航向后局部前向 comX=11mm (>6mm -> 1.0)
    phases = torch.tensor([0.40, 0.40, 0.60, 0.90]) * torch.pi * 2
    command = torch.stack((phases.cos(), phases.sin(), torch.zeros_like(phases)), dim=1)
    root_quat = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)],
        ]
    )
    feet = torch.zeros((4, 2, 3))
    subtree = torch.zeros((4, 2, 3))
    subtree[0, 1, 0] = 0.016
    subtree[1, 1, 0] = 0.022
    subtree[2, 1, 0] = 0.016
    subtree[3, 1, 1] = 0.011  # +90° yaw 时世界 +Y 即局部前向 +X
    entity_data = SimpleNamespace(
        data=SimpleNamespace(subtree_com=subtree),
        indexing=SimpleNamespace(root_body_id=1),
        site_pos_w=feet,
        root_link_quat_w=root_quat,
    )
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=entity_data)},
        command_manager=SimpleNamespace(get_command=lambda name: command),
    )
    costs = forward_com_margin_cost(
        env,
        SceneEntityCfg("robot"),
        SceneEntityCfg("robot", site_ids=[0, 1]),
        "twist",
        DESCENT_END,
        HOLD_END,
        RISE_END,
    )
    torch.testing.assert_close(costs[0], torch.tensor(0.0))
    torch.testing.assert_close(costs[1], torch.tensor(1.0), atol=1e-5, rtol=0.0)
    assert float(costs[2]) > 0.5
    torch.testing.assert_close(costs[3], torch.tensor(1.0), atol=1e-5, rtol=0.0)


def test_continuation_preserves_policy_contract_and_applies_70stp_fixes():
    """叠加 70.stp 物理修正、板端直通滤波与专项奖励，且不改动已注册基线。"""
    base_cfg = load_env_cfg(TASK_ID, play=False)
    assert load_runner_cls(TASK_ID) is RdkDinoOnPolicyRunner
    assert base_cfg.events["reset_base"].params["pose_range"]["z"] == (
        RECIPE_BASE_HEIGHT - 0.005,
        RECIPE_BASE_HEIGHT + 0.005,
    )
    assert base_cfg.actions["joint_pos"].output_lowpass_alpha == pytest.approx(0.6)

    cfg = make_ground_pick_env_cfg()
    actor_terms = tuple(cfg.observations["actor"].terms)
    action = cfg.actions["joint_pos"]
    phase = cfg.commands["twist"]
    wonderduck_mouth_height = cfg.rewards["pick_mouth_path"].params["stand_height"]

    configure_ground_pick_continuation(cfg)

    # 观测、动作对象与周期契约不变，默认滤波对齐 rdk-dino 板端 alpha=1.0。
    assert tuple(cfg.observations["actor"].terms) == actor_terms
    assert cfg.actions["joint_pos"] is action
    assert cfg.actions["joint_pos"].output_lowpass_alpha == pytest.approx(BOARD_OUTPUT_LOWPASS_ALPHA)
    assert cfg.commands["twist"] is phase and phase.period == 4.0

    # 接触与传感器容量扩容、子步头部接触历史完整。
    head_sensor = next(sensor for sensor in cfg.scene.sensors if sensor.name == "head_impact_contact")
    assert head_sensor.history_length == cfg.decimation
    assert cfg.sim.nconmax == CONTINUATION_SIM_NCONMAX >= 256
    assert cfg.sim.contact_sensor_maxmatch == CONTINUATION_CONTACT_SENSOR_MAXMATCH >= 128

    # 70.stp HOME 根高（无插地）与 70.stp 站立嘴高对齐。
    assert cfg.events["reset_base"].params["pose_range"]["z"] == (
        RDK_DINO_HOME_BASE_HEIGHT + RESET_HEIGHT_OFFSETS[0],
        RDK_DINO_HOME_BASE_HEIGHT + RESET_HEIGHT_OFFSETS[1],
    )
    dino_mouth_height = measure_rdk_dino_home_mouth_height(cfg.scene.entities["robot"])
    assert dino_mouth_height == pytest.approx(0.230607, abs=5e-4)
    assert dino_mouth_height > wonderduck_mouth_height + 0.005
    assert cfg.rewards["pick_mouth_path"].params["stand_height"] == pytest.approx(dino_mouth_height)

    # 关键三刚体 ±10% 质量/惯性 DR。
    mi = cfg.events["randomize_mass_inertia"].params
    assert tuple(mi["asset_cfg"].body_names) == MASS_INERTIA_DR_BODIES
    assert mi["alpha_range"] == pytest.approx(
        (math.log(MASS_INERTIA_DR_RANGE[0]) / 2.0, math.log(MASS_INERTIA_DR_RANGE[1]) / 2.0)
    )

    # 橡胶脚垫与塑料外壳/脚壳/脚趾/头壳摩擦分离，且导出 collision_profile 仍为 ground。
    robot = cfg.scene.entities["robot"]
    assert robot.spec_fn is get_rdk_dino_supine_contact_spec
    assert training_contact_profile(robot.spec_fn) == "ground"
    assert tuple(cfg.events["foot_friction"].params["asset_cfg"].geom_names) == FOOT_PAD_GEOMS
    assert cfg.events["foot_friction"].params["ranges"] == FOOT_FRICTION_RANGE

    shell_ev = cfg.events["shell_friction"]
    assert shell_ev.mode == "startup"
    assert tuple(shell_ev.params["asset_cfg"].geom_names) == SHELL_GROUND_CONTACT_GEOMS
    assert shell_ev.params["ranges"] == SHELL_FRICTION_RANGE
    assert shell_ev.params["operation"] == "abs"
    assert shell_ev.params["shared_random"] is True
    assert set(FOOT_PAD_GEOMS).isdisjoint(SHELL_GROUND_CONTACT_GEOMS)

    # 编译后的 MuJoCo 模型中全部目标刚体与几何存在且摩擦/优先级生效。
    model = robot.spec_fn().compile()
    body_names = {model.body(i).name for i in range(model.nbody)}
    geom_names = {model.geom(i).name for i in range(model.ngeom)}
    assert set(MASS_INERTIA_DR_BODIES) <= body_names
    assert set(FOOT_PAD_GEOMS) <= geom_names
    assert set(SHELL_GROUND_CONTACT_GEOMS) <= geom_names
    for name in FOOT_PAD_GEOMS:
        gid = model.geom(name).id
        assert model.geom_priority[gid] == 1
        assert model.geom_friction[gid, 0] == pytest.approx(1.0)
    for name in SHELL_GROUND_CONTACT_GEOMS:
        gid = model.geom(name).id
        assert model.geom_priority[gid] == 1
        assert model.geom_friction[gid, 0] == pytest.approx(SHELL_DEFAULT_FRICTION)

    # 弱供电分层、扩展硬件 DR 与专项奖励符号检查。
    actuator, = robot.articulation.actuators
    assert actuator.vin is None
    assert actuator.vin_range == CONTINUATION_VIN_RANGE
    assert actuator.vin_drop_gain_range == CONTINUATION_VIN_DROP_GAIN_RANGE
    assert cfg.events["randomize_joint_friction"].params["scale_range"] == JOINT_FRICTION_DR_RANGE
    assert cfg.events["encoder_bias"].params["bias_range"] == ENCODER_BIAS_DR_RANGE
    assert (
        cfg.events["sample_mouth_payload"].params["min_kg"],
        cfg.events["sample_mouth_payload"].params["max_kg"],
    ) == MOUTH_PAYLOAD_RANGE_KG
    assert cfg.events["ground_pick_weak_supply"].mode == "startup"
    assert cfg.rewards["head_impact_penalty"].func is head_support_cost
    assert cfg.rewards["head_impact_penalty"].weight < 0.0
    assert cfg.rewards["pick_mouth_below_floor"].weight < 0.0
    assert cfg.rewards["pick_return_back_pitch"].weight < 0.0
    assert cfg.rewards["pick_rise_pitch_speed"].func is rise_pitch_speed_cost
    assert cfg.rewards["pick_rise_pitch_speed"].weight < 0.0
    assert cfg.rewards["pick_foot_tilt"].func is foot_tilt_cost
    assert cfg.rewards["pick_foot_tilt"].weight < 0.0
    assert cfg.rewards["pick_forward_com"].func is forward_com_margin_cost
    assert cfg.rewards["pick_forward_com"].weight < 0.0
    assert cfg.rewards["mouth_ground_proximity"].params["rise_end"] == pytest.approx(APPROACH_RELEASE_END)
    assert cfg.rewards["mouth_forward_down"].params["rise_end"] == pytest.approx(APPROACH_RELEASE_END)
    assert cfg.rewards["pick_mouth_path"].params["rise_end"] == pytest.approx(RISE_END)
    assert cfg.rewards["pick_hold_motion"].params["height_tolerance"] == PICKUP_HEIGHT
    for name in ("mouth_ground_proximity", "pick_hold_motion", "pick_mouth_path"):
        assert cfg.rewards[name].params["target_height"] == PICKUP_HEIGHT
    site_names = {model.site(i).name for i in range(model.nsite)}
    assert set(cfg.rewards["pick_foot_tilt"].params["asset_cfg"].site_names) <= site_names
    assert set(cfg.rewards["pick_forward_com"].params["feet_cfg"].site_names) <= site_names

    # 标定校验、YAML 序列化及 play 基线未被污染。
    cal = environment_calibration(cfg)
    assert cal is not None and cal["delay_mode"] == "official"
    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "env.yaml"
        dump_yaml(out, asdict(cfg))
        text = out.read_text(encoding="utf-8")
        assert "shell_friction" in text and "ground_pick_weak_supply" in text
    assert make_ground_pick_env_cfg(play=True).rewards["pick_hold_motion"].params["target_height"] == 0.0

    # 无效滤波系数应立即拒绝。
    for bad in (0.0, -0.5, 1.1, float("nan")):
        with pytest.raises(ValueError, match="output_lowpass_alpha"):
            configure_ground_pick_continuation(make_ground_pick_env_cfg(), output_lowpass_alpha=bad)


def test_filtered_action_pass_through_matches_board_without_ema_lag():
    """alpha=1.0 时零滞后直通目标，同时保留关节安全限位和 HX 4096 量化。"""
    limits = torch.tensor([[[-0.5, 0.5], [-1.0, 1.0]]])
    default_pos = torch.tensor([[0.1, -0.2]])
    applied = []
    entity = SimpleNamespace(
        find_joints_by_actuator_names=lambda expr: ([0, 1], ["j0", "j1"]),
        data=SimpleNamespace(
            default_joint_pos=default_pos,
            joint_pos_limits=limits,
            encoder_bias=torch.zeros_like(default_pos),
        ),
        set_joint_position_target=lambda targets, joint_ids: applied.append(targets.clone()),
    )
    env = SimpleNamespace(scene={"robot": entity}, num_envs=1, device="cpu")
    action_cfg = FilteredJointPositionActionCfg(
        entity_name="robot",
        actuator_names=(".*",),
        scale=1.0,
        offset=0.0,
        use_default_offset=True,
        output_lowpass_alpha=BOARD_OUTPUT_LOWPASS_ALPHA,
    )
    term = FilteredJointPositionAction(action_cfg, env)
    term.process_actions(torch.tensor([[0.0, 0.0]]))
    # 第二步阶跃跳变（第一维超限、第二维在限位内），验证无 EMA 滞后且限位+量化生效。
    raw = torch.tensor([[0.8, 0.7]])
    term.process_actions(raw)
    term.apply_actions()
    expected = quantize_position_targets(
        torch.tensor([[0.5, 0.5]], dtype=torch.float64),
        floor=torch.floor,
        clamp=torch.clamp,
    ).float()
    torch.testing.assert_close(term._processed_actions, expected)
    torch.testing.assert_close(applied[-1], expected)
    torch.testing.assert_close(term.raw_action, raw)


def test_agent_continuation_bounds_exploration_and_loads_base_checkpoint():
    """约束熵与高斯标准差后，仍能严格加载原检查点并保持确定性 ONNX 推理完全一致。"""
    base_agent = load_rl_cfg(TASK_ID)
    obs = {"actor": torch.zeros(4, 61)}

    def build_actor(agent_cfg):
        kwargs = {
            k: v
            for k, v in asdict(agent_cfg.actor).items()
            if k in ("hidden_dims", "activation", "obs_normalization", "distribution_cfg")
        }
        return MLPModel(obs, {"actor": ("actor",)}, "actor", 14, **kwargs)

    actor_orig = build_actor(base_agent)
    ckpt = torch.load(BASE_CHECKPOINT, map_location="cpu", weights_only=True)
    actor_orig.load_state_dict(ckpt["actor_state_dict"], strict=True)
    test_obs = {"actor": torch.randn(3, 61)}
    with torch.no_grad():
        baseline_det = actor_orig(test_obs, stochastic_output=False)

    for precision_hold, expected_entropy, expected_max_std in (
        (False, BASE_ENTROPY_COEF, BASE_EXPLORATION_MAX_STD),
        (True, PRECISION_ENTROPY_COEF, PRECISION_EXPLORATION_MAX_STD),
    ):
        agent = load_rl_cfg(TASK_ID)
        configure_ground_pick_agent(agent, precision_hold=precision_hold)
        assert agent.algorithm.entropy_coef == pytest.approx(expected_entropy)
        dist = agent.actor.distribution_cfg
        assert dist["class_name"] == EXPLORATION_DISTRIBUTION_CLASS
        assert dist["min_std"] == pytest.approx(EXPLORATION_MIN_STD)
        assert dist["max_std"] == pytest.approx(expected_max_std)

        actor_bounded = build_actor(agent)
        actor_bounded.load_state_dict(ckpt["actor_state_dict"], strict=True)
        assert [p.shape for p in actor_orig.parameters()] == [
            p.shape for p in actor_bounded.parameters()
        ]
        with torch.no_grad():
            det_before = actor_bounded(test_obs, stochastic_output=False)
            _ = actor_bounded(test_obs, stochastic_output=True)
            det_after = actor_bounded(test_obs, stochastic_output=False)
            clamped_std = actor_bounded.distribution.std_param.detach()
            onnx_out = actor_bounded.as_onnx(verbose=False)(test_obs["actor"])
        torch.testing.assert_close(det_before, baseline_det, atol=1e-7, rtol=0.0)
        torch.testing.assert_close(det_after, baseline_det, atol=1e-7, rtol=0.0)
        torch.testing.assert_close(onnx_out, baseline_det, atol=1e-6, rtol=0.0)
        assert float(clamped_std.max()) <= expected_max_std + 1e-7
        assert float(clamped_std.min()) >= EXPLORATION_MIN_STD - 1e-7

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "agent.yaml"
            dump_yaml(out, asdict(agent))
            assert "BoundedGaussianDistribution" in out.read_text(encoding="utf-8")


def test_ground_pick_train_script_builds_configs_without_gpu():
    """验证训练入口在 CPU 上可组装基础与精度续训配置，且绑定板端直通滤波与 70.stp 基准。"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_rdk_dino_ground_pick

    assert train_rdk_dino_ground_pick.TASK_ID == TASK_ID
    assert train_rdk_dino_ground_pick.BASE_CHECKPOINT.as_posix().endswith(
        "training/rdk_dino/checkpoints/ground_pick/pick_13750.pt"
    )
    ckpt = torch.load(BASE_CHECKPOINT, map_location="cpu", weights_only=True)
    start_step = ckpt["infos"]["env_state"]["common_step_counter"]

    base_cfg, base_agent = train_rdk_dino_ground_pick.build_configs(
        num_envs=64, iterations=5, save_interval=5, seed=42, run_name="gp-base-smoke"
    )
    assert base_cfg.actions["joint_pos"].output_lowpass_alpha == pytest.approx(1.0)
    assert "pick_precision_hold" not in base_cfg.rewards
    assert base_agent.algorithm.entropy_coef == pytest.approx(BASE_ENTROPY_COEF)
    assert base_agent.actor.distribution_cfg["max_std"] == pytest.approx(BASE_EXPLORATION_MAX_STD)

    prec_cfg, prec_agent = train_rdk_dino_ground_pick.build_configs(
        num_envs=4096,
        iterations=600,
        save_interval=100,
        seed=42,
        run_name="gp-precision-cont",
        precision_hold=True,
        start_step=start_step,
    )
    assert prec_cfg.actions["joint_pos"].output_lowpass_alpha == pytest.approx(1.0)
    assert "pick_precision_hold" in prec_cfg.rewards
    assert prec_cfg.rewards["pick_precision_hold"].params["stand_height"] == pytest.approx(
        prec_cfg.rewards["pick_mouth_path"].params["stand_height"]
    )
    assert prec_agent.algorithm.entropy_coef == pytest.approx(PRECISION_ENTROPY_COEF)
    assert prec_agent.actor.distribution_cfg["max_std"] == pytest.approx(
        PRECISION_EXPLORATION_MAX_STD
    )
    assert np.isfinite(
        prec_cfg.rewards["pick_mouth_path"].params["stand_height"]
    )

    with pytest.raises(ValueError, match="start_step"):
        train_rdk_dino_ground_pick.build_configs(
            num_envs=64,
            iterations=5,
            save_interval=5,
            seed=42,
            run_name="missing-step",
            precision_hold=True,
            start_step=None,
        )
