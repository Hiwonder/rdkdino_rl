"""RDK_Dino 坐站续训适配（稳定坐姿、70.stp 高度、PLA 摩擦分离、质量/供电 DR 与防翻护栏）回归测试。"""

from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from mjlab.managers import SceneEntityCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import dump_yaml

import mjlab_microduck.rdk_dino.tasks  # noqa: F401
from mjlab_microduck.rdk_dino.fitted_control import environment_calibration
from mjlab_microduck.rdk_dino.robot.contact_profiles import training_contact_profile
from mjlab_microduck.rdk_dino.robot.rdk_dino_constants import (
    RDK_DINO_HOME_BASE_HEIGHT,
    SHELL_DEFAULT_FRICTION,
    get_rdk_dino_supine_contact_spec,
)
from mjlab_microduck.rdk_dino.robot.rdk_dino_contact import (
    BACK_HORN_GEOMS,
    FOOT_PAD_GEOMS,
    SHELL_GROUND_CONTACT_GEOMS,
)
from mjlab_microduck.rdk_dino.runner import RdkDinoOnPolicyRunner
from mjlab_microduck.rdk_dino.tasks.rdk_dino_sitstand_env_cfg import (
    SITTING_OVERRIDES,
    STANDING_HEIGHT,
    make_sitstand_config,
)
from mjlab_microduck.rdk_dino.tasks.sitstand_continuation import (
    CONTINUATION_CONTACT_SENSOR_MAXMATCH,
    CONTINUATION_SIM_NCONMAX,
    FOOT_FRICTION_RANGE,
    MASS_INERTIA_DR_BODIES,
    MASS_INERTIA_DR_RANGE,
    RDK_DINO_SIT_Z,
    RDK_DINO_SITTING_OVERRIDES,
    RDK_DINO_STAND_Z,
    REAR_GEOMS,
    REAR_SENSOR,
    RESET_HEIGHT_HALF_WIDTH,
    SEATED_TIP_ANG_VEL_RANGE,
    SEATED_TIP_PROB,
    SHELL_FRICTION_RANGE,
    SITTING_RESET_JOINT_NOISE_STD,
    SITTING_RESET_Z_RANGE,
    SUPPLY_VIN_RANGE,
    UPRIGHT_TALL_MARGIN,
    configure_sitstand_continuation,
    rear_support_cost,
    sitting_rear_pitch_cost,
    stratify_sitstand_imu_pitch,
    stratify_sitstand_supply,
)

TASK_ID = "Mjlab-SitStand-Flat-RDK_Dino"


def test_rear_contact_cost_includes_all_physics_substeps():
    """支持力可能只出现在两个控制周期之间，不能只检查最后一个子步。"""
    force = torch.zeros((3, 6, 4, 3))
    force[:, 0, 2, 2] = torch.tensor([0.1, 1.0, 30.0])
    force[1, 1, 2, 2] = 0.75
    env = SimpleNamespace(
        scene={REAR_SENSOR: SimpleNamespace(data=SimpleNamespace(force_history=force))}
    )
    torch.testing.assert_close(rear_support_cost(env, REAR_SENSOR), torch.tensor([0.0, 1.0, 4.0]))


def test_rear_pitch_cost_guards_sitting_and_extreme_rise_without_blocking_normal_rise():
    """坐姿 5° 严控后仰；起身/站姿放行 10° 正常重心前移，但在 25° 后翻风险区强制护栏。"""
    pitch = torch.deg2rad(torch.tensor([-10.0, -10.0, -10.0, 10.0, -1.0, -25.0, -25.0]))
    gravity = torch.stack((pitch.sin(), torch.zeros_like(pitch), -pitch.cos()), dim=1)
    robot_data = SimpleNamespace(
        projected_gravity_b=gravity,
        root_link_ang_vel_b=torch.tensor(
            [
                [0.0, -2.0, 0.0],  # 0: sitting, -10° leaning back fast -> high cost
                [0.0, +2.0, 0.0],  # 1: sitting, -10° recovering forward -> lower cost
                [0.0, -2.0, 0.0],  # 2: rising/standing, -10° normal weight shift -> 0
                [0.0, -2.0, 0.0],  # 3: sitting, +10° forward lean -> 0
                [0.0, -2.0, 0.0],  # 4: sitting, -1° inside deadband -> 0
                [0.0, -2.0, 0.0],  # 5: rising/standing, -25° flipping backward -> high cost
                [0.0, +2.0, 0.0],  # 6: rising/standing, -25° recovering forward -> lower cost
            ]
        ),
    )
    command = torch.zeros(7, 3)
    command[[0, 1, 3, 4], 0] = 1.0
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=robot_data)},
        command_manager=SimpleNamespace(get_command=lambda name: command),
    )
    costs = sitting_rear_pitch_cost(env, SceneEntityCfg("robot"), "twist")
    assert costs[0] > costs[1] > 0.0
    torch.testing.assert_close(costs[2:5], torch.zeros(3))
    assert costs[5] > costs[6] > 0.0


def test_supply_stratification_keeps_the_unselected_worlds():
    """在保证 1/4 世界覆盖弱供电组合的同时，保留其他场景原有的域随机化。"""
    actuator = SimpleNamespace(
        cfg=SimpleNamespace(vin_range=SUPPLY_VIN_RANGE, vin_drop_gain_range=(0.0, 0.2)),
        vin_tensor=torch.full((8, 1), 7.7),
        vin_drop_gain=torch.full((8, 1), 0.1),
    )
    env = SimpleNamespace(scene={"robot": SimpleNamespace(actuators=(actuator,))})
    stratify_sitstand_supply(env, None)
    torch.testing.assert_close(actuator.vin_tensor[:, 0], torch.tensor([6.4, 7.7, 7.7, 7.7] * 2))
    torch.testing.assert_close(actuator.vin_drop_gain[:, 0], torch.tensor([0.2, 0.1, 0.1, 0.1] * 2))
    with pytest.raises(ValueError, match="startup"):
        stratify_sitstand_supply(env, torch.tensor([0]))


def test_imu_pitch_stratification_is_symmetric_and_matches_eval_convention():
    """弱供电子集上对称分层覆盖 ±3°–6° IMU 俯仰偏置，且旋转方向与 CPU 评测矩阵一致。"""
    from mjlab.utils.lab_api.math import quat_apply

    torch.manual_seed(0)
    env = SimpleNamespace(num_envs=32, device=torch.device("cpu"))
    stratify_sitstand_imu_pitch(env, None)
    q = env._imu_misalign_quat
    assert q.shape == (32, 4)
    torch.testing.assert_close(q.norm(dim=-1), torch.ones(32))

    # 重力 [0, 0, -1] 经 IMU 旋转后：负俯仰偏置（如 -5°）使 IMU 读出 +sin(|θ|) 前倾分量
    g = torch.tensor([[0.0, 0.0, -1.0]]).expand(32, 3)
    g_imu = quat_apply(q, g)
    neg_gx = g_imu[[0, 16], 0]
    pos_gx = g_imu[[4, 20], 0]
    assert torch.all(neg_gx >= math.sin(math.radians(2.9)))
    assert torch.all(neg_gx <= math.sin(math.radians(6.1)))
    assert torch.all(pos_gx <= -math.sin(math.radians(2.9)))
    assert torch.all(pos_gx >= -math.sin(math.radians(6.1)))
    with pytest.raises(ValueError, match="startup"):
        stratify_sitstand_imu_pitch(env, torch.tensor([0]))


def test_sitstand_continuation_overlay_aligns_physics_friction_mass_pose_and_contract():
    """验证续训叠层修齐全部物理失配且不破坏原注册基线与 61D/14D 部署契约。"""
    base_cfg = load_env_cfg(TASK_ID, play=False)
    assert base_cfg.commands["twist"].stand_z == STANDING_HEIGHT
    assert base_cfg.events["set_ground_state"].params["sitting_joint_overrides"] == SITTING_OVERRIDES
    assert load_runner_cls(TASK_ID) is RdkDinoOnPolicyRunner

    cfg, _ = make_sitstand_config()
    actor_obs = cfg.observations["actor"]
    critic_obs = cfg.observations["critic"]
    action = cfg.actions["joint_pos"]
    command = cfg.commands["twist"]
    configure_sitstand_continuation(cfg)

    # 1. 观测、动作、命令契约与原 24 项奖励名称完全保留，仅追加两项负权护栏。
    assert cfg.scene.num_envs == 4096
    assert cfg.observations["actor"] is actor_obs
    assert cfg.observations["critic"] is critic_obs
    assert cfg.actions["joint_pos"] is action and cfg.commands["twist"] is command
    assert set(base_cfg.rewards) <= set(cfg.rewards)
    assert cfg.rewards["sitstand_rear_support"].weight < 0.0
    assert cfg.rewards["sitstand_rear_pitch"].weight < 0.0

    # 2. 接触与传感器缓冲扩容 + 背壳与背角全部纳入后仰传感器。
    assert cfg.sim.nconmax == CONTINUATION_SIM_NCONMAX >= 256
    assert cfg.sim.contact_sensor_maxmatch == CONTINUATION_CONTACT_SENSOR_MAXMATCH >= 128
    assert set(BACK_HORN_GEOMS) <= set(REAR_GEOMS)
    sensor = next(s for s in cfg.scene.sensors if s.name == REAR_SENSOR)
    assert sensor.primary.pattern == REAR_GEOMS and sensor.secondary.mode == "body"
    assert sensor.history_length == cfg.decimation and sensor.reduce == "netforce"

    # 3. 橡胶脚垫与 PLA 外壳摩擦分离，导出碰撞配置保持 ground。
    robot = cfg.scene.entities["robot"]
    assert robot.spec_fn is get_rdk_dino_supine_contact_spec
    assert training_contact_profile(robot.spec_fn) == "ground"
    assert tuple(cfg.events["foot_friction"].params["asset_cfg"].geom_names) == FOOT_PAD_GEOMS
    assert cfg.events["foot_friction"].params["ranges"] == FOOT_FRICTION_RANGE
    sf = cfg.events["shell_friction"]
    assert sf.mode == "startup"
    assert tuple(sf.params["asset_cfg"].geom_names) == SHELL_GROUND_CONTACT_GEOMS
    assert sf.params["ranges"] == SHELL_FRICTION_RANGE
    assert sf.params["operation"] == "abs" and sf.params["shared_random"] is True
    assert set(FOOT_PAD_GEOMS).isdisjoint(SHELL_GROUND_CONTACT_GEOMS)

    # 4. 三刚体 ±10% 质量 DR、6.4–8.4 V 供电范围、弱供电分层和温和 seated_tip。
    mi = cfg.events["randomize_mass_inertia"].params
    assert tuple(mi["asset_cfg"].body_names) == MASS_INERTIA_DR_BODIES
    assert mi["alpha_range"] == pytest.approx(
        (math.log(MASS_INERTIA_DR_RANGE[0]) / 2.0, math.log(MASS_INERTIA_DR_RANGE[1]) / 2.0)
    )
    actuator, = robot.articulation.actuators
    assert actuator.vin_range == SUPPLY_VIN_RANGE
    assert SHELL_FRICTION_RANGE[0] <= 0.15 and SHELL_FRICTION_RANGE[1] >= 1.0
    assert cfg.events["sitstand_weak_supply"].mode == "startup"
    assert cfg.events["sitstand_harsh_imu_pitch"].mode == "startup"
    tip = cfg.events["seated_tip"]
    assert tip.mode == "interval"
    assert tip.params["ang_vel_range"] == SEATED_TIP_ANG_VEL_RANGE
    assert tip.params["prob"] == SEATED_TIP_PROB

    # 5. 站高/坐高/稳定坐姿在重置、命令和全部相关奖励项中一致对齐。
    assert RDK_DINO_STAND_Z == pytest.approx(RDK_DINO_HOME_BASE_HEIGHT)
    assert SITTING_RESET_Z_RANGE[1] < 0.09 < (RDK_DINO_STAND_Z - RESET_HEIGHT_HALF_WIDTH)
    assert cfg.events["reset_base"].params["pose_range"]["z"] == (
        RDK_DINO_STAND_Z - RESET_HEIGHT_HALF_WIDTH,
        RDK_DINO_STAND_Z + RESET_HEIGHT_HALF_WIDTH,
    )
    ground_params = cfg.events["set_ground_state"].params
    assert ground_params["sitting_joint_overrides"] == RDK_DINO_SITTING_OVERRIDES
    assert ground_params["sitting_joint_noise_std"] == SITTING_RESET_JOINT_NOISE_STD
    assert (ground_params["sitting_z_min"], ground_params["sitting_z_max"]) == SITTING_RESET_Z_RANGE
    assert (ground_params["standing_z_min"], ground_params["standing_z_max"]) == (
        RDK_DINO_STAND_Z - RESET_HEIGHT_HALF_WIDTH,
        RDK_DINO_STAND_Z + RESET_HEIGHT_HALF_WIDTH,
    )
    assert cfg.commands["twist"].sit_z == RDK_DINO_SIT_Z
    assert cfg.commands["twist"].stand_z == RDK_DINO_STAND_Z

    for name in (
        "posture_pose_legs",
        "posture_pose_l1",
        "upright_linear",
        "posture_stillness",
        "posture_composite",
        "posture_sit_start_progress",
    ):
        assert cfg.rewards[name].params["sit_overrides"] == RDK_DINO_SITTING_OVERRIDES
    for name in (
        "posture_height",
        "posture_height_sharp",
        "posture_height_l1",
        "upright_linear",
        "posture_stillness",
        "posture_composite",
    ):
        assert cfg.rewards[name].params["sit_z"] == RDK_DINO_SIT_Z
        assert cfg.rewards[name].params["stand_z"] == RDK_DINO_STAND_Z
    for name in ("posture_pose_l1", "posture_composite"):
        ep = cfg.rewards[name].params["endpoint_composite_params"]
        assert ep["sit_z"] == ep["stand_z"] == RDK_DINO_STAND_Z
    assert cfg.rewards["rise_bootstrap"].params["max_height"] == pytest.approx(RDK_DINO_STAND_Z + 0.01)
    assert cfg.rewards["upright_while_tall"].params["height_low"] == pytest.approx(
        RDK_DINO_SIT_Z + UPRIGHT_TALL_MARGIN
    )
    assert cfg.rewards["upright_while_tall"].params["height_high"] == pytest.approx(
        RDK_DINO_STAND_Z - UPRIGHT_TALL_MARGIN
    )
    assert cfg.rewards["posture_sitting_inward"].params["stillness_params"]["stand_z"] == RDK_DINO_STAND_Z
    assert cfg.rewards["posture_sit_start_progress"].params["progress_scales"] == [1.25, 1.25]

    # 6. 编译后模型中全部选择器和几何路径检查（零自碰撞、零坐姿初始穿地、摩擦分离正确）。
    model = robot.spec_fn().compile()
    body_names = {model.body(i).name for i in range(model.nbody)}
    geom_names = {model.geom(i).name for i in range(model.ngeom)}
    assert set(MASS_INERTIA_DR_BODIES) <= body_names
    assert set(FOOT_PAD_GEOMS) <= geom_names
    assert set(SHELL_GROUND_CONTACT_GEOMS) <= geom_names
    assert set(REAR_GEOMS) <= geom_names
    for name in FOOT_PAD_GEOMS:
        gid = model.geom(name).id
        assert model.geom_priority[gid] == 1 and model.geom_friction[gid, 0] == pytest.approx(1.0)
    for name in SHELL_GROUND_CONTACT_GEOMS:
        gid = model.geom(name).id
        assert model.geom_priority[gid] == 1 and model.geom_friction[gid, 0] == pytest.approx(
            SHELL_DEFAULT_FRICTION
        )

    # 核对 HOME -> RDK_DINO_SITTING_OVERRIDES 路径关节限位与零自碰撞，以及坐姿重置下界零穿地。
    data = mujoco.MjData(model)
    joint_names = [model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
    qids = [int(model.joint(n).qposadr[0]) for n in joint_names]
    home = np.array([robot.init_state.joint_pos[n] for n in joint_names], dtype=np.float64)
    sit = home.copy()
    for idx, angle in RDK_DINO_SITTING_OVERRIDES.items():
        lo, hi = model.jnt_range[model.joint(joint_names[idx]).id]
        assert lo <= angle <= hi
        sit[idx] = angle
    for frac in np.linspace(0.0, 1.0, 21):
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 1.0
        data.qpos[3] = 1.0
        data.qpos[qids] = home + frac * (sit - home)
        mujoco.mj_forward(model, data)
        assert not any(
            model.geom_bodyid[c.geom1] != 0 and model.geom_bodyid[c.geom2] != 0
            for c in data.contact[: data.ncon]
        )

    # 7. 标定校验与 env.yaml 序列化通过。
    cal = environment_calibration(cfg)
    assert cal is not None and cal["delay_mode"] == "official"
    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "env.yaml"
        dump_yaml(out, asdict(cfg))
        text = out.read_text(encoding="utf-8")
        assert "shell_friction" in text and "seated_tip" in text and "sitstand_rear_pitch" in text


def test_sitstand_train_and_eval_scripts_load_without_gpu():
    """验证训练与 CPU 评测脚本无 GPU 时可正常加载，且默认指向正式注册任务与最新 97200 轮检查点。"""
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import eval_rdk_dino_sitstand
    import train_rdk_dino_sitstand

    assert train_rdk_dino_sitstand.TASK_ID == TASK_ID
    assert train_rdk_dino_sitstand.BASE_CHECKPOINT.as_posix().endswith(
        "training/rdk_dino/checkpoints/sitstand/model_97200.pt"
    )
    assert load_rl_cfg(TASK_ID).experiment_name == "rdk_dino_sitstand"
    assert len(eval_rdk_dino_sitstand.QUICK_SCENARIOS) >= 5
    assert len(eval_rdk_dino_sitstand.FULL_SCENARIOS) >= 15
    assert set(BACK_HORN_GEOMS) <= set(eval_rdk_dino_sitstand.REAR_GEOMS)


def test_promoted_rdk_dino_sitstand_policy_and_provenance():
    """验证合入的 RDK_Dino 坐站策略、检查点、历史备份与 provenance.json 哈希及推理契约一致。"""
    import hashlib
    import json

    import onnxruntime as ort
    from mjlab_microduck.rdk_dino.robot.resources import home_joint_positions

    root = Path(__file__).resolve().parents[1] / "training/rdk_dino"
    prov = json.loads((root / "provenance.json").read_text(encoding="utf-8"))["sitstand"]
    assert prov["task_id"] == TASK_ID
    assert prov["completed_updates"] == 97201

    policy_path = root / prov["policy"]
    ckpt_path = root / prov["checkpoint"]
    backup_path = root / prov["backup"]["checkpoint"]
    earlier_backup_path = root / prov["backup"]["earlier_chain_backup"]["checkpoint"]
    snap_path = root / prov["recipe_snapshot"]
    for p in (policy_path, ckpt_path, backup_path, earlier_backup_path, snap_path):
        assert p.is_file(), f"Missing promoted artifact: {p}"

    assert hashlib.sha256(policy_path.read_bytes()).hexdigest() == prov["onnx_sha256"]
    assert hashlib.sha256(ckpt_path.read_bytes()).hexdigest() == prov["checkpoint_sha256"]
    assert hashlib.sha256(backup_path.read_bytes()).hexdigest() == prov["backup"]["sha256"]
    assert (
        hashlib.sha256(earlier_backup_path.read_bytes()).hexdigest()
        == prov["backup"]["earlier_chain_backup"]["sha256"]
    )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(policy_path), sess_options=opts, providers=["CPUExecutionProvider"])
    inp, = sess.get_inputs()
    out_meta, = sess.get_outputs()
    assert inp.shape == [1, 61] and out_meta.shape == [1, 14]
    meta = sess.get_modelmeta().custom_metadata_map
    assert meta["collision_profile"] == "ground"
    jnames = meta["joint_names"].split(",")
    assert len(jnames) == 14
    home = home_joint_positions()
    expected_home = np.array([home[n] for n in jnames], dtype=np.float64)
    np.testing.assert_allclose(
        np.fromstring(meta["default_joint_pos"], sep=",", dtype=np.float64),
        expected_home,
        rtol=0.0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.fromstring(meta["policy_joint_reference"], sep=",", dtype=np.float64),
        expected_home,
        rtol=0.0,
        atol=1e-6,
    )
    assert "actuator_calibration" in meta
    for sit_flag, head_cmd in ((0.0, (0.0, 0.0, 0.0, 0.0)), (1.0, (0.45, 0.85, 0.0, 0.0))):
        obs = np.zeros((1, 61), dtype=np.float32)
        obs[0, 5] = -1.0
        obs[0, 48] = sit_flag
        obs[0, 51:55] = head_cmd
        out, = sess.run(None, {inp.name: obs})
        assert out.shape == (1, 14) and np.isfinite(out).all()
