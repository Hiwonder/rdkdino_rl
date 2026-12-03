"""训练用的近地停留课程，保留 GroundPick 的四秒执行契约。"""

import math

from mjlab.managers import RewardTermCfg, SceneEntityCfg

from mjlab_microduck.tasks.mdp import _gp_phase

from .ground_pick_continuation import PICKUP_HEIGHT, head_support_cost
from .motion_tracking import refinement_fraction
from .pick_motion import DESCENT_END, HOLD_END, PERIOD, RISE_END, direction_score, pick_path


REACH_START = 0.30
REACH_RELEASE = 0.45
COARSE_WIDTH = 0.060
INITIAL_WIDTH = 0.014
FINAL_WIDTH = 0.0025
ALIGNMENT_ANGLE_STD = math.radians(6.0)
PRECISION_START_ITERATION_OFFSET = 50
PRECISION_END_ITERATION_OFFSET = 450


def precision_hold_reward(
    env, asset_cfg, command_name, stand_height, feet_sensor, head_sensor,
    precision_start_step, precision_end_step,
):
    """沿原下探轨迹给悬空嘴尖持续梯度，并把高分留给双足支撑的近地姿态。"""
    phase = _gp_phase(env, command_name)
    phase_in = ((phase - REACH_START) / (DESCENT_END - REACH_START)).clamp(0.0, 1.0)
    phase_out = ((REACH_RELEASE - phase) / (REACH_RELEASE - HOLD_END)).clamp(0.0, 1.0)
    target, _ = pick_path(phase, stand_height, PICKUP_HEIGHT, PERIOD, DESCENT_END, HOLD_END, RISE_END)
    data = env.scene[asset_cfg.name].data
    height = data.site_pos_w[:, asset_cfg.site_ids[0], 2] - env.scene.env_origins[:, 2]
    error = (height - target).abs()
    progress = refinement_fraction(env, precision_start_step, precision_end_step)
    width = INITIAL_WIDTH + progress * (FINAL_WIDTH - INITIAL_WIDTH)
    coarse = (1.0 - error / COARSE_WIDTH).clamp(0.0, 1.0)
    precise = (-(error / width).square()).exp()
    alignment = direction_score(
        env, math.radians(12.0), asset_cfg, ALIGNMENT_ANGLE_STD, command_name,
        DESCENT_END, HOLD_END, RISE_END, -1, 0,
    )
    feet_down = (env.scene[feet_sensor].data.found > 0).all(dim=-1)
    head_clear = head_support_cost(env, head_sensor) == 0.0
    valid = feet_down & head_clear & (height >= 0.0)
    return valid * phase_in * phase_out * (0.55 * coarse + 0.45 * precise) * (0.35 + 0.65 * alignment)


def configure_ground_pick_precision(cfg, *, start_step: int, rollout_steps: int) -> None:
    """根据恢复后的步数安排收紧时间，使已有 Adam 和课程可以原样接续。"""
    if start_step < 0 or rollout_steps <= 0:
        raise ValueError("Invalid GroundPick precision curriculum clock")
    head_term = cfg.rewards["head_impact_penalty"]
    feet_term = cfg.rewards["feet_grounded"]
    path_term = cfg.rewards["pick_mouth_path"]
    cfg.rewards["pick_precision_hold"] = RewardTermCfg(
        func=precision_hold_reward,
        weight=8.0,
        params=dict(
            asset_cfg=SceneEntityCfg("robot", site_names=("mouth_tip",)),
            command_name="twist",
            stand_height=path_term.params["stand_height"],
            feet_sensor=feet_term.params["sensor_name"],
            head_sensor=head_term.params["sensor_name"],
            precision_start_step=start_step + PRECISION_START_ITERATION_OFFSET * rollout_steps,
            precision_end_step=start_step + PRECISION_END_ITERATION_OFFSET * rollout_steps,
        ),
    )
    # 增加接触容量余量，覆盖大批量深蹲时多个碰撞段同时接触的情况。
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 256)
