"""从现有 RDK Dino 检查点运行 GroundPick 续训。"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import math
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
from mjlab_microduck.rdk_dino.tasks.ground_pick_continuation import (
    BOARD_OUTPUT_LOWPASS_ALPHA,
    configure_ground_pick_agent,
    configure_ground_pick_continuation,
)
from mjlab_microduck.rdk_dino.tasks.ground_pick_precision import (
    configure_ground_pick_precision,
)


TASK_ID = "Mjlab-GroundPick-Flat-RDK_Dino"
BASE_CHECKPOINT = Path("training/rdk_dino/checkpoints/ground_pick/pick_13750.pt")
VERIFY_PHASES = (0.0, 0.4, 0.6, 0.9)


def verify_export(
    directory: Path,
    iteration: int,
    step: int,
    joint_contract: dict,
    *,
    max_std: float | None = None,
) -> None:
    """在释放训练运行时之前，用 CPU 验证检查点恢复状态与多相位部署图推理。"""
    checkpoint = torch.load(
        directory / f"model_{iteration}.pt", map_location="cpu", weights_only=True
    )
    assert checkpoint["iter"] == iteration
    assert checkpoint["infos"]["joint_contract"] == joint_contract
    assert checkpoint["infos"]["env_state"]["common_step_counter"] == step
    assert checkpoint["optimizer_state_dict"]["state"]
    for group in ("actor_state_dict", "critic_state_dict"):
        assert all(torch.isfinite(value).all() for value in checkpoint[group].values())
    if max_std is not None and "distribution.std_param" in checkpoint["actor_state_dict"]:
        std_param = checkpoint["actor_state_dict"]["distribution.std_param"]
        # BoundedGaussianDistribution.update() 在每次前向/采样前裁剪 std_param，而 save()
        # 紧跟最后一次 minibatch 的 optimizer.step()，故允许至多单步 Adam 学习率量级的微小越界。
        assert float(std_param.max()) <= max_std + 0.01

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    policy = ort.InferenceSession(
        str(directory / f"{directory.name}.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    actor_input, = policy.get_inputs()
    metadata = policy.get_modelmeta().custom_metadata_map
    assert metadata["collision_profile"] == "ground"
    assert metadata["joint_names"].split(",") == joint_contract["joint_names"]
    np.testing.assert_allclose(
        np.fromstring(metadata["default_joint_pos"], sep=","),
        joint_contract["home"],
        rtol=0.0,
        atol=1e-6,
    )
    assert "actuator_calibration" in metadata
    assert actor_input.shape == [1, 61]
    for phase in VERIFY_PHASES:
        obs = np.zeros((1, 61), dtype=np.float32)
        obs[0, 5] = -1.0  # projected_gravity z = -1 (upright)
        angle = math.tau * phase
        obs[0, 48] = math.cos(angle)
        obs[0, 49] = math.sin(angle)
        action, = policy.run(None, {actor_input.name: obs})
        assert action.shape == (1, 14) and np.isfinite(action).all()


def build_configs(
    *,
    num_envs: int,
    iterations: int,
    save_interval: int,
    seed: int,
    run_name: str,
    output_lowpass_alpha: float = BOARD_OUTPUT_LOWPASS_ALPHA,
    precision_hold: bool = False,
    start_step: int | None = None,
):
    """组装续训环境与 PPO 配置，供 GPU 训练与 CPU 回归测试复用同一构建逻辑。"""
    cfg, agent = load_env_cfg(TASK_ID), load_rl_cfg(TASK_ID)
    cfg.seed = agent.seed = seed
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = num_envs
    agent.max_iterations = iterations
    agent.save_interval = save_interval
    agent.run_name = run_name
    configure_ground_pick_continuation(cfg, output_lowpass_alpha=output_lowpass_alpha)
    configure_ground_pick_agent(agent, precision_hold=precision_hold)
    if precision_hold:
        if start_step is None:
            raise ValueError("start_step is required when precision_hold is enabled")
        configure_ground_pick_precision(
            cfg,
            start_step=start_step,
            rollout_steps=agent.num_steps_per_env,
        )
    return cfg, agent


def train(args: argparse.Namespace) -> None:
    """复用注册任务与 Runner，延续 Adam、观测归一化和课程步数。"""
    if not torch.cuda.is_available():
        raise RuntimeError("GroundPick continuation requires a CUDA GPU")
    os.environ["MICRODUCK_WARM_START"] = "0"
    configure_torch_backends()
    start_step = None
    if args.precision_hold:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        start_step = checkpoint["infos"]["env_state"]["common_step_counter"]
    cfg, agent = build_configs(
        num_envs=args.num_envs,
        iterations=args.iterations,
        save_interval=args.save_interval,
        seed=args.seed,
        run_name=args.log_dir.name,
        output_lowpass_alpha=args.output_lowpass_alpha,
        precision_hold=args.precision_hold,
        start_step=start_step,
    )
    args.log_dir.mkdir(parents=True, exist_ok=False)
    dump_yaml(args.log_dir / "params/env.yaml", asdict(cfg))
    dump_yaml(args.log_dir / "params/agent.yaml", asdict(agent))
    device = "cuda:0"
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        obs = wrapped.get_observations()
        assert obs["actor"].shape == (args.num_envs, 61) and wrapped.num_actions == 14
        assert all(torch.isfinite(value).all() for value in obs.values())
        runner = load_runner_cls(TASK_ID)(wrapped, asdict(agent), str(args.log_dir), device)
        runner.load(str(args.checkpoint), map_location=device)
        first = runner.current_learning_iteration
        resumed_step = env.common_step_counter
        max_std = agent.actor.distribution_cfg["max_std"]
        print(
            f"RESUME first_iteration={first} common_step_counter={resumed_step} "
            f"envs={args.num_envs} iterations={args.iterations} "
            f"alpha={args.output_lowpass_alpha:g} precision_hold={args.precision_hold} "
            f"entropy={agent.algorithm.entropy_coef:g} max_std={max_std:.4f}",
            flush=True,
        )
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
        last = first + args.iterations - 1
        final_step = resumed_step + args.iterations * agent.num_steps_per_env
        assert runner.current_learning_iteration == last
        assert env.common_step_counter == final_step
        verify_export(
            args.log_dir,
            last,
            final_step,
            runner._joint_contract(),
            max_std=max_std,
        )
        print(
            f"VERIFIED iteration={last} common_step_counter={final_step} "
            "input=61 output=14 onnx_cpu=finite",
            flush=True,
        )
    finally:
        env.close()


def main() -> None:
    """显式传入日志目录与追加轮数，防止误覆盖、误读总轮数或默用 CPU。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=BASE_CHECKPOINT)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-lowpass-alpha",
        type=float,
        default=BOARD_OUTPUT_LOWPASS_ALPHA,
        help="动作目标低通系数，默认 1.0 对齐 rdk-dino 板端直通配置",
    )
    parser.add_argument("--precision-hold", action="store_true", help="启用近地停留专项课程")
    args = parser.parse_args()
    if min(args.iterations, args.num_envs, args.save_interval) <= 0:
        parser.error("iterations, num-envs and save-interval must be positive")
    if not math.isfinite(args.output_lowpass_alpha) or not 0.0 < args.output_lowpass_alpha <= 1.0:
        parser.error("output-lowpass-alpha must be finite and in (0, 1]")
    train(args)


if __name__ == "__main__":
    main()
