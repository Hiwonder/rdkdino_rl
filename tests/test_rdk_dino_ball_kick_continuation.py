"""RDK_Dino 左右踢球续训适配（70.stp 高度、缓冲、摩擦分离、左踢反馈升级与受控时钟恢复）回归测试。"""

from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import dump_yaml
from rsl_rl.models import MLPModel

import mjlab_microduck.rdk_dino.tasks  # noqa: F401
from mjlab_microduck.rdk_dino.fitted_control import environment_calibration
from mjlab_microduck.rdk_dino.kick_runner import LeftKickRunner, RightKickRunner
from mjlab_microduck.rdk_dino.position_target_filter import FilteredJointPositionActionCfg
from mjlab_microduck.rdk_dino.robot.contact_profiles import training_contact_profile
from mjlab_microduck.rdk_dino.robot.rdk_dino_constants import (
    RDK_DINO_HOME_BASE_HEIGHT,
    SHELL_DEFAULT_FRICTION,
    get_rdk_dino_supine_contact_spec,
)
from mjlab_microduck.rdk_dino.robot.rdk_dino_contact import (
    FOOT_PAD_GEOMS,
    SHELL_GROUND_CONTACT_GEOMS,
    foot_collision_geom_names,
)
from mjlab_microduck.rdk_dino.tasks.ball_kick_continuation import (
    CONTINUATION_CONTACT_SENSOR_MAXMATCH,
    CONTINUATION_SIM_NCONMAX,
    EXPLORATION_DISTRIBUTION_CLASS,
    EXPLORATION_MIN_STD,
    FOOT_FRICTION_RANGE,
    LEFT_ENTROPY_COEF,
    LEFT_EXPLORATION_MAX_STD,
    MASS_INERTIA_DR_BODIES,
    MASS_INERTIA_DR_RANGE,
    POST_CONTACT_SETTLE_DELAY_S,
    POST_CONTACT_TIME_WEIGHT,
    POST_LANDING_IMPACT_WEIGHT,
    POST_LANDING_JITTER_WEIGHT,
    POST_LANDING_STABILITY_WEIGHT,
    PostLandingActionRateCost,
    PostLandingStabilityCost,
    RESET_HEIGHT_OFFSETS,
    RIGHT_ENTROPY_COEF,
    RIGHT_EXPLORATION_MAX_STD,
    SHELL_FRICTION_RANGE,
    configure_ball_kick_continuation,
    make_kick_continuation_runner_cls,
    post_contact_time_cost,
    stratify_kick_supply,
)
from mjlab_microduck.rdk_dino.tasks.geometry import RECIPE_BASE_HEIGHT
from mjlab_microduck.rdk_dino.tasks.kick_feedback import (
    DenseReturnProgress,
    KickOnlyPpo,
    KickOnlyPpoCfg,
    LandingImpact,
    ball_terminal_credit,
    incomplete_kick_penalty,
    kick_finished,
)
from mjlab_microduck.rdk_dino.tasks.kick_placement import BatchedTriggerBall
from mjlab_microduck.rdk_dino.tasks.kick_sequence_ppo import CLOCK_KEY


ROOT = Path(__file__).resolve().parents[1]
TASK_IDS = {
    "left": "Mjlab-BallKick-Left-Flat-RDK_Dino",
    "right": "Mjlab-BallKick-Right-Flat-RDK_Dino",
}
BASE_CHECKPOINTS = {
    "left": ROOT / "training/rdk_dino/checkpoints/ball_kick_left/model_28258.pt",
    "right": ROOT / "training/rdk_dino/checkpoints/ball_kick_right/model_24749.pt",
}


def test_supply_stratification_keeps_unselected_worlds_and_syncs_bam_vin():
    """保证 1/4 环境固定覆盖 6.5 V + 0.2 压降，并同步已克隆的 BAM 控制器电压。"""
    bam_act = SimpleNamespace(vin=torch.full((8, 1), 7.7))
    actuator = SimpleNamespace(
        cfg=SimpleNamespace(vin_range=(6.5, 8.2), vin_drop_gain_range=(0.0, 0.2)),
        vin_tensor=torch.full((8, 1), 7.7),
        vin_drop_gain=torch.full((8, 1), 0.1),
        _bam_model=SimpleNamespace(actuator=bam_act),
    )
    env = SimpleNamespace(scene={"robot": SimpleNamespace(actuators=(actuator,))})
    stratify_kick_supply(env, None)
    torch.testing.assert_close(actuator.vin_tensor[:, 0], torch.tensor([6.5, 7.7, 7.7, 7.7] * 2))
    torch.testing.assert_close(actuator.vin_drop_gain[:, 0], torch.tensor([0.2, 0.1, 0.1, 0.1] * 2))
    torch.testing.assert_close(bam_act.vin[:, 0], torch.tensor([6.5, 7.7, 7.7, 7.7] * 2))
    with pytest.raises(ValueError, match="startup event"):
        stratify_kick_supply(env, torch.tensor([0]))


@pytest.mark.parametrize("foot", ("left", "right"))
def test_ball_kick_continuation_applies_70stp_fixes_without_mutating_baseline(foot):
    """叠加 70.stp 高度、缓冲、摩擦分离、质量 DR、弱供电分层与左踢反馈升级，同时保留已注册基线。"""
    task_id = TASK_IDS[foot]
    base_cfg = load_env_cfg(task_id, play=False)
    assert load_runner_cls(task_id) is (LeftKickRunner if foot == "left" else RightKickRunner)
    assert base_cfg.events["reset_base"].params["pose_range"]["z"] == (
        RECIPE_BASE_HEIGHT - 0.005,
        RECIPE_BASE_HEIGHT + 0.005,
    )
    assert base_cfg.rewards["height_stand"].params["target_height"] == RECIPE_BASE_HEIGHT
    assert base_cfg.sim.nconmax == 50

    cfg, agent = load_env_cfg(task_id, play=False), load_rl_cfg(task_id)
    actor_terms = tuple(cfg.observations["actor"].terms)
    critic_terms = tuple(cfg.observations["critic"].terms)
    action = cfg.actions["joint_pos"]

    configure_ball_kick_continuation(cfg, agent, foot)

    # 1. 观测与默认原生动作契约保持不变，保证检查点兼容。
    assert tuple(cfg.observations["actor"].terms) == actor_terms
    assert tuple(cfg.observations["critic"].terms) == critic_terms
    assert cfg.actions["joint_pos"] is action

    # 2. 左右踢均收敛到同一套 kick_only_feedback 奖励与终止逻辑。
    assert cfg.rewards["kick_return"].func is DenseReturnProgress
    assert cfg.rewards["kick_return"].weight > 0.0
    assert cfg.rewards["kick_landing_impact"].func is LandingImpact
    assert cfg.rewards["kick_landing_impact"].weight < 0.0
    assert cfg.rewards["kick_landing_impact"].params["kicking_foot"] == foot
    assert cfg.rewards["kick_ball_terminal"].func is ball_terminal_credit
    assert cfg.rewards["kick_no_contact_completion"].func is incomplete_kick_penalty
    assert cfg.terminations["kick_finished"].func is kick_finished
    assert cfg.events["kick_trigger"].func is BatchedTriggerBall
    assert isinstance(agent.algorithm, KickOnlyPpoCfg)
    feet_sensor = next(s for s in cfg.scene.sensors if s.name == "feet_ground_contact")
    assert feet_sensor.history_length == cfg.decimation

    # 3. 接触与传感器容量扩容。
    assert cfg.sim.nconmax == CONTINUATION_SIM_NCONMAX >= 256
    assert cfg.sim.contact_sensor_maxmatch == CONTINUATION_CONTACT_SENSOR_MAXMATCH >= 128

    # 4. 70.stp HOME 根高与站立目标高度对齐（零插地）。
    z_lo = RDK_DINO_HOME_BASE_HEIGHT + RESET_HEIGHT_OFFSETS[0]
    z_hi = RDK_DINO_HOME_BASE_HEIGHT + RESET_HEIGHT_OFFSETS[1]
    assert cfg.events["reset_base"].params["pose_range"]["z"] == (z_lo, z_hi)
    assert cfg.events["set_ground_state"].params["standing_z_min"] == z_lo
    assert cfg.events["set_ground_state"].params["standing_z_max"] == z_hi
    assert cfg.rewards["height_stand"].params["target_height"] == RDK_DINO_HOME_BASE_HEIGHT

    # 5. 关键五刚体 ±10% 质量/惯性 DR。
    mi = cfg.events["randomize_mass_inertia"].params
    assert tuple(mi["asset_cfg"].body_names) == MASS_INERTIA_DR_BODIES
    assert mi["alpha_range"] == pytest.approx(
        (math.log(MASS_INERTIA_DR_RANGE[0]) / 2.0, math.log(MASS_INERTIA_DR_RANGE[1]) / 2.0)
    )

    # 6. 橡胶脚垫与塑料外壳/脚壳/脚趾摩擦分离，保持 collision_profile == "ground" 且踢球传感器全脚覆盖。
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

    kick_sensor = next(s for s in cfg.scene.sensors if s.name == "kick_ball_contact")
    assert kick_sensor.primary.pattern == tuple(
        "^" + name + "$" for name in foot_collision_geom_names(foot)
    )

    # 7. 编译 MuJoCo 模型核对刚体、脚垫与塑料几何摩擦与优先级。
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

    # 8. 弱供电分层、探索约束、标定校验与 YAML 序列化。
    assert cfg.events["kick_weak_supply"].mode == "startup"
    expected_entropy = LEFT_ENTROPY_COEF if foot == "left" else RIGHT_ENTROPY_COEF
    expected_max_std = LEFT_EXPLORATION_MAX_STD if foot == "left" else RIGHT_EXPLORATION_MAX_STD
    assert agent.algorithm.entropy_coef == pytest.approx(expected_entropy)
    dist = agent.actor.distribution_cfg
    assert dist["class_name"] == EXPLORATION_DISTRIBUTION_CLASS
    assert dist["min_std"] == pytest.approx(EXPLORATION_MIN_STD)
    assert dist["max_std"] == pytest.approx(expected_max_std)

    cal = environment_calibration(cfg)
    assert cal is not None and cal["delay_mode"] == "official"
    with tempfile.TemporaryDirectory() as tmpdir:
        env_out = Path(tmpdir) / "env.yaml"
        agent_out = Path(tmpdir) / "agent.yaml"
        dump_yaml(env_out, asdict(cfg))
        dump_yaml(agent_out, asdict(agent))
        env_text = env_out.read_text(encoding="utf-8")
        assert "shell_friction" in env_text and "kick_weak_supply" in env_text
        assert "BoundedGaussianDistribution" in agent_out.read_text(encoding="utf-8")


@pytest.mark.parametrize("foot", ("left", "right"))
def test_kick_only_ppo_strictly_resumes_existing_checkpoint_with_bounded_std(foot):
    """验证升级后的 KickOnlyPpo + BoundedGaussianDistribution 能严格加载并保存既有检查点。"""
    task_id = TASK_IDS[foot]
    ckpt_path = BASE_CHECKPOINTS[foot]
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    cfg, agent = load_env_cfg(task_id, play=False), load_rl_cfg(task_id)
    configure_ball_kick_continuation(cfg, agent, foot)

    from tensordict import TensorDict

    # 读取检查点中 Critic 的观测维度。
    critic_dim = int(saved["critic_state_dict"]["obs_normalizer._mean"].shape[-1])
    obs = TensorDict(
        {"actor": torch.zeros(4, 61), "critic": torch.zeros(4, critic_dim)},
        batch_size=[4],
    )
    obs_groups = {"actor": ("actor",), "critic": ("critic",)}

    def build_model(model_cfg, role, out_dim):
        kwargs = {
            k: v
            for k, v in asdict(model_cfg).items()
            if k in ("hidden_dims", "activation", "obs_normalization", "distribution_cfg")
        }
        return MLPModel(obs, obs_groups, role, out_dim, **kwargs)

    # 先验证确定性输出与原始 GaussianDistribution 完全一致。
    orig_actor = build_model(load_rl_cfg(task_id).actor, "actor", 14)
    orig_actor.load_state_dict(saved["actor_state_dict"], strict=True)

    # 通过真实 Runner 调用的 construct_algorithm 构造 KickOnlyPpo（同 MjlabOnPolicyRunner 清理 None 可选字段）。
    train_cfg = asdict(agent)
    train_cfg["multi_gpu"] = None
    for role in ("actor", "critic"):
        for opt in ("cnn_cfg", "distribution_cfg"):
            if train_cfg[role].get(opt) is None:
                train_cfg[role].pop(opt, None)
        if train_cfg[role].get("rnn_type") is None:
            for opt in ("rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
                train_cfg[role].pop(opt, None)
    fake_env = SimpleNamespace(num_actions=14, num_envs=4)
    alg = KickOnlyPpo.construct_algorithm(obs, fake_env, train_cfg, "cpu")
    # 严格加载（内部校验 Adam 时钟绑定并执行 alg.save() 复核）。
    alg.load(saved, strict=True)
    resaved = alg.save()
    assert CLOCK_KEY in resaved

    test_obs = TensorDict({"actor": torch.randn(3, 61)}, batch_size=[3])
    with torch.no_grad():
        det_orig = orig_actor(test_obs, stochastic_output=False)
        det_bounded = alg.actor(test_obs, stochastic_output=False)
        _ = alg.actor(test_obs, stochastic_output=True)
        det_after = alg.actor(test_obs, stochastic_output=False)
        clamped_std = alg.actor.distribution.std_param.detach()
    torch.testing.assert_close(det_bounded, det_orig, atol=1e-7, rtol=0.0)
    torch.testing.assert_close(det_after, det_orig, atol=1e-7, rtol=0.0)
    expected_max_std = LEFT_EXPLORATION_MAX_STD if foot == "left" else RIGHT_EXPLORATION_MAX_STD
    assert float(clamped_std.max()) <= expected_max_std + 1e-7
    assert float(clamped_std.min()) >= EXPLORATION_MIN_STD - 1e-7


def test_optional_board_limit_clip_and_train_script_build():
    """验证可选硬限位模式与训练入口脚本可在 CPU 上无 GPU 组装左右踢配置。"""
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_rdk_dino_ball_kick

    for foot in ("left", "right"):
        assert train_rdk_dino_ball_kick.TASK_IDS[foot] == TASK_IDS[foot]
        assert (ROOT / train_rdk_dino_ball_kick.BASE_CHECKPOINTS[foot]).is_file()
        cfg, agent, runner_cls = train_rdk_dino_ball_kick.build_configs(
            foot=foot, num_envs=64, iterations=5, save_interval=5, seed=42, run_name=f"kick-{foot}-smoke"
        )
        assert not isinstance(cfg.actions["joint_pos"], FilteredJointPositionActionCfg)
        assert runner_cls.foot == foot and runner_cls.recipe == "kick_only_feedback"
        assert isinstance(agent.algorithm, KickOnlyPpoCfg)

    clip_cfg, _, clip_runner = train_rdk_dino_ball_kick.build_configs(
        foot="left",
        num_envs=64,
        iterations=5,
        save_interval=5,
        seed=42,
        run_name="kick-left-clip",
        board_limit_clip=True,
    )
    assert isinstance(clip_cfg.actions["joint_pos"], FilteredJointPositionActionCfg)
    assert clip_cfg.actions["joint_pos"].output_lowpass_alpha == pytest.approx(1.0)
    assert clip_runner.foot == "left"
    assert make_kick_continuation_runner_cls("left", upgraded_feedback=False).recipe == "official_ball_kick"


def test_post_landing_polish_gating_and_signs():
    """验证落地精修奖励仅在落脚后或触球兜底延迟后触发，且全部代价>=0配负权重、不被二次弹跳或悬空绕过。"""
    cfg, agent = load_env_cfg(TASK_IDS["left"], play=False), load_rl_cfg(TASK_IDS["left"])
    configure_ball_kick_continuation(
        cfg,
        agent,
        "left",
        post_landing_polish=True,
        learning_rate=3e-5,
        schedule="fixed",
    )
    assert cfg.rewards["kick_landing_impact"].weight == pytest.approx(POST_LANDING_IMPACT_WEIGHT)
    assert cfg.rewards["kick_post_landing_jitter"].weight == pytest.approx(POST_LANDING_JITTER_WEIGHT)
    assert cfg.rewards["kick_post_landing_stability"].weight == pytest.approx(POST_LANDING_STABILITY_WEIGHT)
    assert cfg.rewards["kick_post_contact_time"].weight == pytest.approx(POST_CONTACT_TIME_WEIGHT)
    assert all(
        cfg.rewards[k].weight < 0.0
        for k in (
            "kick_landing_impact",
            "kick_post_landing_jitter",
            "kick_post_landing_stability",
            "kick_post_contact_time",
        )
    )
    assert agent.algorithm.learning_rate == pytest.approx(3e-5)
    assert agent.algorithm.schedule == "fixed"

    # 构造 3 个并行环境验证状态机：env0=摆腿后落脚并弹跳，env1=触球后持续悬空，env2=未触发
    joint_names = (
        "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
        "neck_pitch", "head_pitch", "head_yaw", "head_roll",
        "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
    )
    force_hist = torch.zeros(3, 2, 4, 3)  # [B, 2 feet, 4 substeps, 3]
    sensor = SimpleNamespace(
        cfg=SimpleNamespace(primary=SimpleNamespace(pattern=("^left_ankle$", "^right_ankle$")), history_length=4),
        data=SimpleNamespace(force_history=force_hist),
    )
    robot_data = SimpleNamespace(
        projected_gravity_b=torch.tensor([[0.2, 0.0, -0.98], [0.2, 0.0, -0.98], [0.2, 0.0, -0.98]]),
        root_link_ang_vel_b=torch.tensor([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.5, 0.5, 0.0]]),
        joint_pos=torch.full((3, 14), 0.3),
        default_joint_pos=torch.zeros(3, 14),
        joint_vel=torch.full((3, 14), 1.0),
    )
    robot = SimpleNamespace(
        joint_names=joint_names,
        data=robot_data,
        find_bodies=lambda _p: ([0, 1], ["left_ankle", "right_ankle"]),
    )
    env = SimpleNamespace(
        num_envs=3,
        device=torch.device("cpu"),
        step_dt=0.02,
        cfg=SimpleNamespace(decimation=4),
        scene={"robot": robot, "feet_ground_contact": sensor},
        action_manager=SimpleNamespace(action=torch.ones(3, 14), prev_action=torch.zeros(3, 14)),
        episode_length_buf=torch.tensor([55, 55, 45]),
        _kick_trigger_step=torch.tensor([50, 50, 50]),
        _kick_complete_step=torch.tensor([100, 100, 100]),
        _kick_invalid_entry=torch.tensor([False, False, False]),
        _kick_contact_time=torch.tensor([0.08, 0.08, -1.0]),
    )
    jitter = PostLandingActionRateCost(cfg.rewards["kick_post_landing_jitter"], env)
    stab = PostLandingStabilityCost(cfg.rewards["kick_post_landing_stability"], env)

    # 1. 摆腿空中期（elapsed=5 -> t=0.10s，触球仅 0.02s < 0.25s，脚离地）：落脚精修应为 0（不阻挡摆腿）
    assert torch.allclose(jitter(env, "left"), torch.zeros(3))
    assert torch.allclose(stab(env, "left"), torch.zeros(3))
    assert torch.allclose(post_contact_time_cost(env), torch.tensor([1.0, 1.0, 0.0]))

    # 2. env0 落脚触地，env1 仍在空中（t=0.14s，未满 0.25s 延迟）：仅 env0 激活
    env.episode_length_buf = torch.tensor([57, 57, 45])
    force_hist[0, 0, 0, 2] = 5.0  # env0 left_ankle touchdown
    j_vals = jitter(env, "left")
    s_vals = stab(env, "left")
    assert j_vals[0] > 0.0 and j_vals[1] == 0.0 and j_vals[2] == 0.0
    assert s_vals[0] > 0.0 and s_vals[1] == 0.0 and s_vals[2] == 0.0

    # 3. env0 二次弹跳离地 + env1 触球后持续悬空满 0.25s（elapsed=17 -> t=0.34s）：env0 保持锁存，env1 兜底激活
    env.episode_length_buf = torch.tensor([67, 67, 45])
    force_hist.zero_()
    j_vals = jitter(env, "left")
    s_vals = stab(env, "left")
    assert j_vals[0] > 0.0 and j_vals[1] > 0.0 and j_vals[2] == 0.0
    assert s_vals[0] > 0.0 and s_vals[1] > 0.0 and s_vals[2] == 0.0

    # 4. reset(env_ids=[0]) 清零 env0 状态
    jitter.reset(torch.tensor([0]))
    stab.reset(torch.tensor([0]))
    env._kick_contact_time[0] = -1.0
    assert jitter(env, "left")[0] == 0.0 and stab(env, "left")[0] == 0.0


def test_mirror_kick_checkpoint_strict_load_and_symmetry(tmp_path):
    """验证右踢 model_24749.pt 镜像为左踢初始检查点后可严格加载进 KickOnlyPpo 且前向严格等价。"""
    import importlib.util
    from tensordict import TensorDict

    spec = importlib.util.spec_from_file_location("mirror_mod", ROOT / "scripts/mirror_rdk_dino_kick_onnx.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    dst_pt = tmp_path / "left_seed_from_24749.pt"
    info = mod.mirror_kick_checkpoint(BASE_CHECKPOINTS["right"], dst_pt)
    assert info["source_foot"] == "right" and info["target_foot"] == "left"

    src_saved = torch.load(BASE_CHECKPOINTS["right"], map_location="cpu", weights_only=False)
    dst_saved = torch.load(dst_pt, map_location="cpu", weights_only=False)
    assert dst_saved["infos"]["kicking_foot"] == "left"

    cfg_l, agent_l = load_env_cfg(TASK_IDS["left"], play=False), load_rl_cfg(TASK_IDS["left"])
    configure_ball_kick_continuation(cfg_l, agent_l, "left", post_landing_polish=True)
    obs = TensorDict({"actor": torch.zeros(4, 61), "critic": torch.zeros(4, 80)}, batch_size=[4])
    train_cfg = asdict(agent_l)
    train_cfg["multi_gpu"] = None
    for role in ("actor", "critic"):
        for opt in ("cnn_cfg", "distribution_cfg"):
            if train_cfg[role].get(opt) is None:
                train_cfg[role].pop(opt, None)
        if train_cfg[role].get("rnn_type") is None:
            for opt in ("rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
                train_cfg[role].pop(opt, None)
    fake_env = SimpleNamespace(num_actions=14, num_envs=4)
    alg_l = KickOnlyPpo.construct_algorithm(obs, fake_env, train_cfg, "cpu")
    alg_l.load(dst_saved, strict=True)

    cfg_r, agent_r = load_env_cfg(TASK_IDS["right"], play=False), load_rl_cfg(TASK_IDS["right"])
    configure_ball_kick_continuation(cfg_r, agent_r, "right")
    train_cfg_r = asdict(agent_r)
    train_cfg_r["multi_gpu"] = None
    for role in ("actor", "critic"):
        for opt in ("cnn_cfg", "distribution_cfg"):
            if train_cfg_r[role].get(opt) is None:
                train_cfg_r[role].pop(opt, None)
        if train_cfg_r[role].get("rnn_type") is None:
            for opt in ("rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
                train_cfg_r[role].pop(opt, None)
    alg_r = KickOnlyPpo.construct_algorithm(obs, fake_env, train_cfg_r, "cpu")
    alg_r.load(src_saved, strict=True)

    obs_perm, obs_sign, j_perm, j_sign = [torch.from_numpy(a) for a in mod._symmetry_arrays()]
    c_perm, c_sign = [torch.from_numpy(a) for a in mod._critic_symmetry_arrays()]
    torch.manual_seed(0)
    a_obs = torch.randn(8, 61)
    c_obs = torch.randn(8, 80)
    with torch.no_grad():
        act_l = alg_l.actor(TensorDict({"actor": a_obs}, batch_size=[8]), stochastic_output=False)
        act_r = alg_r.actor(TensorDict({"actor": a_obs[:, obs_perm] * obs_sign}, batch_size=[8]), stochastic_output=False)
        val_l = alg_l.critic(TensorDict({"critic": c_obs}, batch_size=[8]))
        val_r = alg_r.critic(TensorDict({"critic": c_obs[:, c_perm] * c_sign}, batch_size=[8]))
    torch.testing.assert_close(act_l, act_r[:, j_perm] * j_sign, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(val_l, val_r, atol=1e-5, rtol=1e-5)
