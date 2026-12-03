"""RDK_Dino 行走策略续训适配（reset 高度、质量 DR、塑料脚壳摩擦与导出契约）回归测试。"""

from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path
import tempfile

import pytest
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import dump_yaml

import mjlab_microduck.rdk_dino.tasks  # noqa: F401
from mjlab_microduck.rdk_dino.fitted_control import environment_calibration
from mjlab_microduck.rdk_dino.robot.contact_profiles import training_contact_profile
from mjlab_microduck.rdk_dino.robot.rdk_dino_constants import (
    RDK_DINO_HOME_BASE_HEIGHT,
    SHELL_DEFAULT_FRICTION,
    get_rdk_dino_walk_continuation_spec,
)
from mjlab_microduck.rdk_dino.robot.rdk_dino_contact import (
    FOOT_PAD_GEOMS,
    GROUND_UPPER_FOOT_GEOMS,
)
from mjlab_microduck.rdk_dino.tasks.geometry import RECIPE_BASE_HEIGHT
from mjlab_microduck.rdk_dino.tasks.velocity_continuation import (
    CONTINUATION_CONTACT_SENSOR_MAXMATCH,
    CONTINUATION_SIM_NCONMAX,
    FOOT_FRICTION_RANGE,
    MASS_INERTIA_DR_BODIES,
    MASS_INERTIA_DR_RANGE,
    RESET_HEIGHT_HALF_WIDTH,
    UPPER_FOOT_FRICTION_RANGE,
    configure_velocity_continuation,
)
from mjlab_microduck.rdk_dino.velocity_runner import VelocityRunner

TASK_ID = "Mjlab-Velocity-Flat-RDK_Dino"


def test_velocity_continuation_overlay_fixes_height_mass_and_upper_foot_friction():
    """续训适配修正 70.stp 根高、三刚体质量 DR、44 脚壳塑料摩擦与缓冲容量，同时不改动基线。"""
    base_cfg = load_env_cfg(TASK_ID, play=False)
    assert base_cfg.events["reset_base"].params["pose_range"]["z"] == (
        RECIPE_BASE_HEIGHT - 0.005,
        RECIPE_BASE_HEIGHT + 0.005,
    )
    assert load_runner_cls(TASK_ID) is VelocityRunner

    cfg = load_env_cfg(TASK_ID, play=False)
    actor_obs = cfg.observations["actor"]
    critic_obs = cfg.observations["critic"]
    action = cfg.actions["joint_pos"]
    twist = cfg.commands["twist"]
    configure_velocity_continuation(cfg)

    # 观测、动作、命令和奖励契约完全不变，确保 model_222750.pt 零误差续训。
    assert cfg.observations["actor"] is actor_obs
    assert cfg.observations["critic"] is critic_obs
    assert cfg.actions["joint_pos"] is action
    assert cfg.commands["twist"] is twist
    assert tuple(cfg.rewards) == tuple(base_cfg.rewards)

    # 1. 重置高度对齐 70.stp 实测 HOME。
    assert cfg.events["reset_base"].params["pose_range"]["z"] == (
        RDK_DINO_HOME_BASE_HEIGHT - RESET_HEIGHT_HALF_WIDTH,
        RDK_DINO_HOME_BASE_HEIGHT + RESET_HEIGHT_HALF_WIDTH,
    )

    # 2. 接触与传感器缓冲扩容。
    assert cfg.sim.nconmax == CONTINUATION_SIM_NCONMAX >= 128
    assert cfg.sim.contact_sensor_maxmatch == CONTINUATION_CONTACT_SENSOR_MAXMATCH >= 128

    # 3. 质量与惯性 DR 扩展到 trunk_base / rear_module / head_roll ±10%。
    mi = cfg.events["randomize_mass_inertia"].params
    assert tuple(mi["asset_cfg"].body_names) == MASS_INERTIA_DR_BODIES
    assert mi["alpha_range"] == pytest.approx(
        (math.log(MASS_INERTIA_DR_RANGE[0]) / 2.0, math.log(MASS_INERTIA_DR_RANGE[1]) / 2.0)
    )

    # 4. 橡胶脚垫与 44 个塑料脚壳/脚趾摩擦分离，且导出 profile 仍为 walk。
    robot = cfg.scene.entities["robot"]
    assert robot.spec_fn is get_rdk_dino_walk_continuation_spec
    assert training_contact_profile(robot.spec_fn) == "walk"
    assert tuple(cfg.events["foot_friction"].params["asset_cfg"].geom_names) == FOOT_PAD_GEOMS
    assert cfg.events["foot_friction"].params["ranges"] == FOOT_FRICTION_RANGE

    uf = cfg.events["upper_foot_friction"]
    assert uf.mode == "startup"
    assert tuple(uf.params["asset_cfg"].geom_names) == GROUND_UPPER_FOOT_GEOMS
    assert uf.params["ranges"] == UPPER_FOOT_FRICTION_RANGE
    assert uf.params["operation"] == "abs"
    assert uf.params["shared_random"] is True
    assert set(FOOT_PAD_GEOMS).isdisjoint(GROUND_UPPER_FOOT_GEOMS)

    # 5. 编译后的 MuJoCo 模型中 2 脚垫 μ=1.0、44 脚壳 priority=1 且 μ=0.30，且全部选择器命中。
    model = robot.spec_fn().compile()
    body_names = {model.body(i).name for i in range(model.nbody)}
    geom_names = {model.geom(i).name for i in range(model.ngeom)}
    assert set(MASS_INERTIA_DR_BODIES) <= body_names
    assert set(FOOT_PAD_GEOMS) <= geom_names
    assert set(GROUND_UPPER_FOOT_GEOMS) <= geom_names
    for name in FOOT_PAD_GEOMS:
        gid = model.geom(name).id
        assert model.geom_priority[gid] == 1
        assert model.geom_friction[gid, 0] == pytest.approx(1.0)
    for name in GROUND_UPPER_FOOT_GEOMS:
        gid = model.geom(name).id
        assert model.geom_priority[gid] == 1
        assert model.geom_friction[gid, 0] == pytest.approx(SHELL_DEFAULT_FRICTION)

    # 6. ONNX 标定导出检查与 env.yaml 序列化通过。
    cal = environment_calibration(cfg)
    assert cal is not None and cal["delay_mode"] == "official"
    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "env.yaml"
        dump_yaml(out, asdict(cfg))
        assert "upper_foot_friction" in out.read_text(encoding="utf-8")


def test_velocity_train_script_loads_without_gpu():
    """验证训练入口脚本默认指向已注册任务与最新 224350 轮检查点。"""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_rdk_dino_velocity

    assert train_rdk_dino_velocity.TASK_ID == TASK_ID
    assert train_rdk_dino_velocity.BASE_CHECKPOINT.as_posix().endswith(
        "training/rdk_dino/checkpoints/velocity/model_224350.pt"
    )
    assert load_rl_cfg(TASK_ID).experiment_name == "rdk_dino_velocity"


def test_promoted_rdk_dino_velocity_policy_and_provenance():
    """验证合入的 RDK_Dino 行走策略、检查点、历史备份与 provenance.json 哈希与推理契约一致。"""
    import hashlib
    import json

    import numpy as np
    import onnxruntime as ort

    root = Path(__file__).resolve().parents[1] / "training/rdk_dino"
    prov = json.loads((root / "provenance.json").read_text(encoding="utf-8"))["velocity"]
    assert prov["task_id"] == TASK_ID
    assert prov["completed_updates"] == 224351

    policy_path = root / prov["policy"]
    ckpt_path = root / prov["checkpoint"]
    backup_path = root / prov["backup"]["checkpoint"]
    snap_path = root / prov["recipe_snapshot"]
    for p in (policy_path, ckpt_path, backup_path, snap_path):
        assert p.is_file(), f"Missing promoted artifact: {p}"

    assert hashlib.sha256(policy_path.read_bytes()).hexdigest() == prov["onnx_sha256"]
    assert hashlib.sha256(ckpt_path.read_bytes()).hexdigest() == prov["checkpoint_sha256"]
    assert hashlib.sha256(backup_path.read_bytes()).hexdigest() == prov["backup"]["sha256"]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(policy_path), sess_options=opts, providers=["CPUExecutionProvider"])
    inp, = sess.get_inputs()
    assert inp.shape == [1, 61]
    meta = sess.get_modelmeta().custom_metadata_map
    assert meta["collision_profile"] == "walk"
    assert len(meta["joint_names"].split(",")) == 14
    assert "actuator_calibration" in meta
    obs = np.zeros((1, 61), dtype=np.float32)
    obs[0, 5] = -1.0
    obs[0, 48] = 0.25
    out, = sess.run(None, {inp.name: obs})
    assert out.shape == (1, 14) and np.isfinite(out).all()
