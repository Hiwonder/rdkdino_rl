"""RDK_Dino 综合从零起身配方（rdk_dino_stand_com）的独立启动与配置检查入口。

用法示例：
  python -m mjlab_microduck.rdk_dino_stand_com.train --check
  python -m mjlab_microduck.rdk_dino_stand_com.train --env.scene.num-envs 64 --agent.max-iterations 5
  python -m mjlab_microduck.rdk_dino_stand_com.train --play --agent.resume True --agent.load-run ...
"""

from __future__ import annotations

import argparse
import sys

from .env_cfg import EXPERIMENT_NAME, TASK_ID, make_stand_com_config, register_task
from .reset import PLA_SHELL_GEOMS, SHELL_FRICTION_RANGE
from .stages import BUCKET_NAMES, STAGES


def _print_summary() -> None:
    env_cfg, rl_cfg = make_stand_com_config(play=False)
    robot = env_cfg.scene.entities["robot"]
    actuator, = robot.articulation.actuators
    print(f"Task ID          : {TASK_ID}")
    print(f"Experiment       : {EXPERIMENT_NAME}")
    print(f"Num envs         : {env_cfg.scene.num_envs}")
    print(f"Max iterations   : {rl_cfg.max_iterations} (save every {rl_cfg.save_interval})")
    print(
        f"Actor            : {rl_cfg.actor.class_name} hidden={rl_cfg.actor.hidden_dims} "
        f"norm={rl_cfg.actor.obs_normalization}"
    )
    print(f"Symmetry cfg     : {rl_cfg.algorithm.symmetry_cfg}")
    print(f"BAM calibration  : {actuator.json_path}")
    print(
        f"BAM delay (5ms)  : [{actuator.delay_min_lag}, {actuator.delay_max_lag}] "
        f"vin={actuator.vin} range={actuator.vin_range} drop={actuator.vin_drop_gain_range}"
    )
    print(
        f"Hardware DR      : joint_fric={env_cfg.events['randomize_joint_friction'].params['scale_range']} "
        f"enc_bias={env_cfg.events['encoder_bias'].params['bias_range']} "
        f"foot_fric={env_cfg.events['foot_friction'].params['ranges']} "
        f"pla_shell_fric={SHELL_FRICTION_RANGE} ({len(PLA_SHELL_GEOMS)} geoms)"
    )
    action_cfg = env_cfg.actions["joint_pos"]
    print(
        f"Action boundary  : {type(action_cfg).__name__} "
        f"alpha={getattr(action_cfg, 'output_lowpass_alpha', 1.0)} (clamp0+HX)"
    )
    print(f"nconmax          : {env_cfg.sim.nconmax}")
    print(f"Actor obs terms  : {list(env_cfg.observations['actor'].terms.keys())}")
    print(f"Rewards ({len(env_cfg.rewards):2d})     : {list(env_cfg.rewards.keys())}")
    print(f"Curricula ({len(env_cfg.curriculum):2d})   : {list(env_cfg.curriculum.keys())}")
    print(f"Reset buckets    : {BUCKET_NAMES}")
    for s in STAGES:
        print(
            f"  Stage {s.stage_id} ({s.name:28s}) min={s.min_iter:5d} waive={s.waive_iter:5d} "
            f"fall={str(s.fall_termination_enabled):5s} wide_min={s.wide_supine_min_deg:2.0f}deg "
            f"act={s.action_rate_weight:+.2f} lim={s.dof_pos_limits_weight:+.1f} "
            f"prone={s.prone_impact_weight:+.1f} side_sup={s.side_supine_impact_weight:+.1f} "
            f"tail={s.tail_penalty_weight:+.1f} head={s.head_protection_weight:+.1f} "
            f"body={s.body_tracking_weight:.1f} imu={s.imu_max_deg:.0f}deg "
            f"push={s.periodic_push_max:.2f}/{s.periodic_push_ang_max:.1f} "
            f"wrench={s.sustained_trunk_force_max:.1f}/{s.sustained_head_force_max:.1f}N "
            f"topple={s.post_stance_topple_weight:+.1f} still={s.idle_stillness_weight:+.2f} "
            f"plant={s.standing_plant_weight:+.2f} "
            f"noise=({s.gyro_noise_amp:.2f},{s.grav_noise_amp:.2f},{s.qpos_noise_amp:.3f},{s.qvel_noise_amp:.2f})"
        )


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--check", action="store_true", help="纯 CPU 校验并打印配方摘要")
    parser.add_argument("--play", action="store_true", help="以回放模式运行")
    known, rest = parser.parse_known_args(args)
    if known.check:
        _print_summary()
        return 0

    task_id = register_task()
    if not rest or rest[0].startswith("-"):
        sys.argv = [sys.argv[0], task_id, *rest]
    else:
        sys.argv = [sys.argv[0], *rest]

    if known.play:
        from mjlab.scripts.play import main as mjlab_play_main

        return int(mjlab_play_main() or 0)

    from mjlab_microduck.train_cli import main as train_main

    return int(train_main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
