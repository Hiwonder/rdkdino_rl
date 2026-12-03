"""从 RDK_Dino 最新坐站检查点（默认第 97200 轮）同任务续训 SitStand（坐站策略）。"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends

import mjlab_microduck.rdk_dino.tasks  # noqa: F401
from mjlab_microduck.rdk_dino.tasks.sitstand_continuation import (
    configure_sitstand_continuation,
)

TASK_ID = "Mjlab-SitStand-Flat-RDK_Dino"
BASE_CHECKPOINT = Path("training/rdk_dino/checkpoints/sitstand/model_97200.pt")


def verify_exports(directory: Path, iteration: int, step: int, joint_contract: dict) -> None:
    """释放训练 GPU 前核对检查点恢复状态、ONNX 元数据及坐/站/头控 CPU 推理。"""
    checkpoint = torch.load(
        directory / f"model_{iteration}.pt", map_location="cpu", weights_only=False
    )
    assert checkpoint["iter"] == iteration
    assert checkpoint["infos"]["joint_contract"] == joint_contract
    assert checkpoint["infos"]["env_state"]["common_step_counter"] == step
    assert checkpoint["optimizer_state_dict"]["state"]
    for group in ("actor_state_dict", "critic_state_dict"):
        assert all(torch.isfinite(value).all() for value in checkpoint[group].values())

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(directory / f"{directory.name}.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    actor_input, = session.get_inputs()
    assert actor_input.shape == [1, 61]
    metadata = session.get_modelmeta().custom_metadata_map
    assert metadata["collision_profile"] == "ground"
    assert metadata["joint_names"].split(",") == joint_contract["joint_names"]
    np.testing.assert_allclose(
        np.fromstring(metadata["default_joint_pos"], sep=","),
        joint_contract["home"],
        rtol=0.0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.fromstring(metadata["policy_joint_reference"], sep=","),
        joint_contract.get("policy_reference", joint_contract["home"]),
        rtol=0.0,
        atol=1e-6,
    )
    assert "actuator_calibration" in metadata

    probe_commands = (
        (0.0, (0.0, 0.0, 0.0, 0.0)),
        (1.0, (0.0, 0.0, 0.0, 0.0)),
        (1.0, (0.45, 0.85, 0.0, 0.0)),
        (1.0, (-0.85, -0.85, 1.2, 0.2)),
    )
    for flag, head_cmd in probe_commands:
        observations = np.zeros((1, 61), dtype=np.float32)
        observations[0, 5] = -1.0  # projected_gravity z = -1 (upright)
        observations[0, 48] = flag
        observations[0, 51:55] = head_cmd
        output, = session.run(None, {actor_input.name: observations})
        assert output.shape == (1, 14) and np.isfinite(output).all()


def train(args: argparse.Namespace) -> None:
    """用正式注册的环境和 RdkDinoOnPolicyRunner 接续 Adam、归一化与课程。"""
    if not torch.cuda.is_available():
        raise RuntimeError("SitStand continuation requires a CUDA GPU")
    os.environ["MICRODUCK_WARM_START"] = "0"
    configure_torch_backends()
    cfg, agent = load_env_cfg(TASK_ID), load_rl_cfg(TASK_ID)
    cfg.seed = agent.seed = args.seed
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = args.num_envs
    agent.max_iterations = args.iterations
    agent.save_interval = args.save_interval
    agent.run_name = args.log_dir.name
    if args.entropy_coef is not None:
        agent.algorithm.entropy_coef = args.entropy_coef
    if args.desired_kl is not None:
        agent.algorithm.desired_kl = args.desired_kl
    if args.schedule is not None:
        agent.algorithm.schedule = args.schedule
    if args.learning_rate is not None:
        agent.algorithm.learning_rate = args.learning_rate
    configure_sitstand_continuation(cfg)

    args.log_dir.mkdir(parents=True, exist_ok=False)
    dump_yaml(args.log_dir / "params/env.yaml", asdict(cfg))
    dump_yaml(args.log_dir / "params/agent.yaml", asdict(agent))
    device = "cuda:0"
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        observations = wrapped.get_observations()
        assert observations["actor"].shape == (args.num_envs, 61) and wrapped.num_actions == 14
        assert all(torch.isfinite(value).all() for value in observations.values())
        runner = load_runner_cls(TASK_ID)(wrapped, asdict(agent), str(args.log_dir), device)
        runner.load(str(args.checkpoint), map_location=device)
        if args.learning_rate is not None:
            runner.alg.learning_rate = args.learning_rate
            for group in runner.alg.optimizer.param_groups:
                group["lr"] = args.learning_rate
        first, initial_step = runner.current_learning_iteration, env.common_step_counter
        print(
            f"RESUME first_iteration={first} common_step_counter={initial_step} "
            f"lr={runner.alg.learning_rate:.3e} schedule={agent.algorithm.schedule} "
            f"desired_kl={agent.algorithm.desired_kl} entropy_coef={agent.algorithm.entropy_coef} "
            f"envs={env.num_envs} iterations={args.iterations} gpu={torch.cuda.get_device_name(0)}",
            flush=True,
        )
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
        last = first + args.iterations - 1
        step = initial_step + args.iterations * agent.num_steps_per_env
        assert runner.current_learning_iteration == last and env.common_step_counter == step
        verify_exports(args.log_dir, last, step, runner._joint_contract())
        print(
            f"VERIFIED iteration={last} common_step_counter={step} "
            f"envs={env.num_envs} input=61 output=14 onnx_cpu=finite",
            flush=True,
        )
    finally:
        env.close()


def main() -> None:
    """指定追加轮数、环境数和新日志目录，防止覆盖之前的训练。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=BASE_CHECKPOINT)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="加载检查点后可选覆盖 Adam 学习率（如固定 3e-5 防止自适应学习率过冲）",
    )
    parser.add_argument(
        "--schedule",
        choices=("adaptive", "fixed"),
        default=None,
        help="可选覆盖 PPO 学习率调度策略（推荐短程精细续训配合 --schedule fixed --learning-rate 3e-5）",
    )
    parser.add_argument(
        "--desired-kl",
        type=float,
        default=None,
        help="可选覆盖 adaptive 调度的 desired_kl（默认 0.01，调低可抑制学习率过快放大）",
    )
    parser.add_argument(
        "--entropy-coef",
        type=float,
        default=None,
        help="可选覆盖 PPO entropy_coef（默认 0.01）",
    )
    args = parser.parse_args()
    if min(args.num_envs, args.iterations, args.save_interval) <= 0:
        parser.error("num-envs, iterations and save-interval must be positive")
    if args.learning_rate is not None and args.learning_rate <= 0.0:
        parser.error("learning-rate must be positive")
    if args.desired_kl is not None and args.desired_kl <= 0.0:
        parser.error("desired-kl must be positive")
    if args.entropy_coef is not None and args.entropy_coef < 0.0:
        parser.error("entropy-coef must be non-negative")
    train(args)


if __name__ == "__main__":
    main()
