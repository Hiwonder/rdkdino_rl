"""从现有 RDK_Dino 左右踢球检查点运行 70.stp 适配续训。"""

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
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends

import mjlab_microduck.rdk_dino.tasks  # noqa: F401
from mjlab_microduck.rdk_dino.tasks.ball_kick_continuation import (
    configure_ball_kick_continuation,
    make_kick_continuation_runner_cls,
)
from mjlab_microduck.rdk_dino.tasks.kick_policy import KickPolicySession
from mjlab_microduck.rdk_dino.tasks.kick_sequence_ppo import (
    inspect_controlled_optimizer_clock,
)


TASK_IDS = {
    "left": "Mjlab-BallKick-Left-Flat-RDK_Dino",
    "right": "Mjlab-BallKick-Right-Flat-RDK_Dino",
}
BASE_CHECKPOINTS = {
    "left": Path("training/rdk_dino/checkpoints/ball_kick_left/model_28258.pt"),
    "right": Path("training/rdk_dino/checkpoints/ball_kick_right/model_24749.pt"),
}


def verify_export(
    directory: Path,
    iteration: int,
    step: int,
    joint_contract: dict,
    *,
    foot: str,
    steps_per_update: int,
    max_std: float | None = None,
    board_limit_clip: bool = False,
) -> None:
    """在释放训练 GPU 前核对检查点、受控优化器时钟及带 5D 状态机 ONNX 的 CPU 推理。"""
    checkpoint = torch.load(
        directory / f"model_{iteration}.pt", map_location="cpu", weights_only=False
    )
    assert checkpoint["iter"] == iteration
    assert checkpoint["infos"]["kicking_foot"] == foot
    assert checkpoint["infos"]["joint_contract"] == joint_contract
    assert checkpoint["infos"]["env_state"]["common_step_counter"] == step
    assert checkpoint["optimizer_state_dict"]["state"]
    inspect_controlled_optimizer_clock(checkpoint, iteration + 1, steps_per_update)
    for group in ("actor_state_dict", "critic_state_dict"):
        assert all(torch.isfinite(value).all() for value in checkpoint[group].values())
    if max_std is not None and "distribution.std_param" in checkpoint["actor_state_dict"]:
        std_param = checkpoint["actor_state_dict"]["distribution.std_param"]
        assert float(std_param.max()) <= max_std + 1e-6

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    onnx_path = directory / f"{directory.name}.onnx"
    raw = ort.InferenceSession(
        str(onnx_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    metadata = raw.get_modelmeta().custom_metadata_map
    assert metadata["collision_profile"] == "ground"
    assert metadata["kicking_foot"] == foot
    assert metadata["kick_phase_clock"] == "elapsed_control"
    assert metadata["kick_completion"] == "swing_home_hold"
    expected_bounds = "public_hard_limits" if board_limit_clip else "official_native"
    assert metadata["absolute_position_target_bounds"] == expected_bounds
    assert metadata["joint_names"].split(",") == joint_contract["joint_names"]
    np.testing.assert_allclose(
        np.fromstring(metadata["default_joint_pos"], sep=","),
        joint_contract["home"],
        rtol=0.0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.fromstring(metadata["policy_joint_reference"], sep=","),
        joint_contract["home"],
        rtol=0.0,
        atol=1e-6,
    )
    assert "actuator_calibration" in metadata

    session = KickPolicySession(raw)
    assert session.clocked is True
    session.reset()
    for tick in range(5):
        obs = np.zeros((61,), dtype=np.float32)
        obs[5] = -1.0  # projected_gravity z = -1 (upright)
        if tick == 2:
            obs[session.hip_index] = 0.4  # simulate hip excursion
        action = session.act(obs)
        assert action.shape == (14,) and np.isfinite(action).all()


def build_configs(
    *,
    foot: str,
    num_envs: int,
    iterations: int,
    save_interval: int,
    seed: int,
    run_name: str,
    upgrade_left_feedback: bool = True,
    board_limit_clip: bool = False,
    post_landing_polish: bool = False,
    entropy_coef: float | None = None,
    max_std_deg: float | None = None,
    learning_rate: float | None = None,
    schedule: str | None = None,
):
    """组装续训环境与 PPO 配置，供 GPU 训练与 CPU 回归测试复用同一构建逻辑。"""
    if foot not in TASK_IDS:
        raise ValueError(f"Unsupported kicking foot: {foot!r}")
    task_id = TASK_IDS[foot]
    cfg, agent = load_env_cfg(task_id), load_rl_cfg(task_id)
    cfg.seed = agent.seed = seed
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = num_envs
    agent.max_iterations = iterations
    agent.save_interval = save_interval
    agent.run_name = run_name
    max_std = math.radians(max_std_deg) if max_std_deg is not None else None
    configure_ball_kick_continuation(
        cfg,
        agent,
        foot,
        play=False,
        upgrade_left_feedback=upgrade_left_feedback,
        board_limit_clip=board_limit_clip,
        post_landing_polish=post_landing_polish,
        entropy_coef=entropy_coef,
        max_std=max_std,
        learning_rate=learning_rate,
        schedule=schedule,
    )
    runner_cls = make_kick_continuation_runner_cls(
        foot,
        upgraded_feedback=upgrade_left_feedback,
        board_limit_clip=board_limit_clip,
    )
    return cfg, agent, runner_cls


def train(args: argparse.Namespace) -> None:
    """复用注册任务与 KickRunner，接续 Adam、观测归一化、受控时钟与课程步数。"""
    if not torch.cuda.is_available():
        raise RuntimeError("BallKick continuation requires a CUDA GPU")
    os.environ["MICRODUCK_WARM_START"] = "0"
    configure_torch_backends()
    checkpoint_path = args.checkpoint or BASE_CHECKPOINTS[args.foot]
    cfg, agent, runner_cls = build_configs(
        foot=args.foot,
        num_envs=args.num_envs,
        iterations=args.iterations,
        save_interval=args.save_interval,
        seed=args.seed,
        run_name=args.log_dir.name,
        upgrade_left_feedback=not args.keep_legacy_left_recipe,
        board_limit_clip=args.board_limit_clip,
        post_landing_polish=args.post_landing_polish,
        entropy_coef=args.entropy_coef,
        max_std_deg=args.max_std_deg,
        learning_rate=args.learning_rate,
        schedule=args.schedule,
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
        runner = runner_cls(wrapped, asdict(agent), str(args.log_dir), device)
        runner.load(str(checkpoint_path), map_location=device)
        if args.learning_rate is not None:
            runner.alg.learning_rate = float(args.learning_rate)
            for group in runner.alg.optimizer.param_groups:
                group["lr"] = float(args.learning_rate)
        first = runner.current_learning_iteration
        resumed_step = env.common_step_counter
        max_std = agent.actor.distribution_cfg["max_std"]
        print(
            f"RESUME foot={args.foot} recipe={runner.recipe} first_iteration={first} "
            f"common_step_counter={resumed_step} envs={args.num_envs} iterations={args.iterations} "
            f"lr={runner.alg.learning_rate:g} schedule={runner.alg.schedule} "
            f"entropy={agent.algorithm.entropy_coef:g} max_std_deg={math.degrees(max_std):.2f} "
            f"post_landing_polish={args.post_landing_polish} "
            f"board_limit_clip={args.board_limit_clip} gpu={torch.cuda.get_device_name(0)}",
            flush=True,
        )
        # 踢球序列使用随机 trigger_step ∈ [25, 75]，关闭 init_at_random_ep_len 避免首帧越过触发点。
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
        last = first + args.iterations - 1
        final_step = resumed_step + args.iterations * agent.num_steps_per_env
        assert runner.current_learning_iteration == last
        assert env.common_step_counter == final_step
        steps_per_update = agent.algorithm.num_mini_batches * agent.algorithm.num_learning_epochs
        verify_export(
            args.log_dir,
            last,
            final_step,
            runner._joint_contract(),
            foot=args.foot,
            steps_per_update=steps_per_update,
            max_std=max_std,
            board_limit_clip=args.board_limit_clip,
        )
        print(
            f"VERIFIED foot={args.foot} iteration={last} common_step_counter={final_step} "
            "input=61+5+5 output=14+5+5 onnx_cpu=finite",
            flush=True,
        )
    finally:
        env.close()


def main() -> None:
    """显式指定踢球脚、日志目录、环境数与追加轮数，防止误覆盖历史产物。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foot", choices=("left", "right"), required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--save-interval", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--keep-legacy-left-recipe",
        action="store_true",
        help="保留左踢旧 184 配方（不升级至 kick_only_feedback；默认启用升级）",
    )
    parser.add_argument(
        "--board-limit-clip",
        action="store_true",
        help="启用 jnt_range 硬限位裁剪与 HX 4096 量化（默认关闭，沿用 official_native）",
    )
    parser.add_argument(
        "--post-landing-polish",
        action="store_true",
        help="启用落地稳态与防抖精修奖励（LandingImpact=-0.45 + 落脚后防抖/倾角/HOME L1 + 触球后抗悬停）",
    )
    parser.add_argument("--entropy-coef", type=float, default=None)
    parser.add_argument("--max-std-deg", type=float, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--schedule", choices=("adaptive", "fixed"), default=None)
    args = parser.parse_args()
    if min(args.num_envs, args.iterations, args.save_interval) <= 0:
        parser.error("num-envs, iterations and save-interval must be positive")
    if args.entropy_coef is not None and (not math.isfinite(args.entropy_coef) or args.entropy_coef < 0.0):
        parser.error("entropy-coef must be finite and non-negative")
    if args.max_std_deg is not None and (not math.isfinite(args.max_std_deg) or args.max_std_deg <= 0.0):
        parser.error("max-std-deg must be finite and positive")
    if args.learning_rate is not None and (not math.isfinite(args.learning_rate) or args.learning_rate <= 0.0):
        parser.error("learning-rate must be finite and positive")
    train(args)


if __name__ == "__main__":
    main()
