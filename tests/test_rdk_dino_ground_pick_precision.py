"""验证续训奖励在贴地前提供梯度，收紧俯仰对齐并保留支撑与部署判据。"""

import math
from types import SimpleNamespace

import pytest
import torch
from mjlab.managers import SceneEntityCfg

from mjlab_microduck.rdk_dino.tasks.ground_pick_continuation import (
    BOARD_OUTPUT_LOWPASS_ALPHA,
    configure_ground_pick_continuation,
    measure_rdk_dino_home_mouth_height,
)
from mjlab_microduck.rdk_dino.tasks.ground_pick_precision import (
    ALIGNMENT_ANGLE_STD,
    FINAL_WIDTH,
    PRECISION_END_ITERATION_OFFSET,
    PRECISION_START_ITERATION_OFFSET,
    configure_ground_pick_precision,
    precision_hold_reward,
)
from mjlab_microduck.rdk_dino.tasks.rdk_dino_ground_pick_env_cfg import make_ground_pick_env_cfg


def make_reward_env(
    heights,
    phases,
    *,
    step=100,
    head_load=None,
    one_foot=None,
    site_pitch_rad=None,
):
    """让相同的局部几何处于不同场景原点，避免奖励混用世界高度和离地高度。"""
    n = len(heights)
    origins = torch.zeros(n, 3)
    origins[::2, 2] = 0.3
    pos = origins[:, None, :].clone()
    pos[:, 0, 2] += torch.tensor(heights)
    root_quat = torch.zeros(n, 4)
    root_quat[:, 0] = 1.0
    site_quat = root_quat.clone()
    if site_pitch_rad is not None:
        half = 0.5 * torch.tensor(site_pitch_rad, dtype=torch.float32)
        site_quat[:, 0] = half.cos()
        site_quat[:, 2] = half.sin()
    robot = SimpleNamespace(
        site_pos_w=pos, site_quat_w=site_quat[:, None], root_link_quat_w=root_quat
    )
    found = torch.ones(n, 2)
    force = torch.zeros(n, 1, 4, 3)
    if one_foot is not None:
        found[one_foot, 0] = 0.0
    if head_load is not None:
        force[head_load, 0, -1, 2] = 1.0
    scene = type("Scene", (dict,), {})(
        robot=SimpleNamespace(data=robot),
        feet=SimpleNamespace(data=SimpleNamespace(found=found)),
        head=SimpleNamespace(data=SimpleNamespace(force_history=force)),
    )
    scene.env_origins = origins
    angle = torch.tensor(phases) * (2.0 * torch.pi)
    twist = torch.stack((angle.cos(), angle.sin(), torch.zeros_like(angle)), dim=-1)
    return SimpleNamespace(
        scene=scene,
        command_manager=SimpleNamespace(get_command=lambda name: twist),
        common_step_counter=step,
    )


def evaluate(env):
    """固定宽度课程和传感器入口，以便比较单个工况变化。"""
    return precision_hold_reward(
        env, SceneEntityCfg("robot", site_ids=[0]), "twist", 0.23, "feet", "head", 100, 200
    )


def test_precision_reward_keeps_a_gradient_from_high_poses():
    """旧策略悬空约 24 毫米，两端课程仍需鼓励向目标靠近，并保留 2.5 mm 收紧宽度。"""
    assert FINAL_WIDTH == pytest.approx(0.0025)
    heights = [0.001, 0.004, 0.012, 0.024, 0.033]
    coarse = evaluate(make_reward_env(heights, [0.40] * len(heights)))
    precise = evaluate(make_reward_env(heights, [0.40] * len(heights), step=200))
    assert torch.all(coarse[:-1] > coarse[1:]) and coarse[-1] > 0.0
    assert torch.all(precise[:-1] > precise[1:]) and precise[-1] > 0.0
    torch.testing.assert_close(precise[:1], coarse[:1])
    assert precise[1] < coarse[1]


def test_precision_reward_requires_supported_hold_without_head_contact():
    """悬空、头部反力或穿地时不能领取贴地奖励，结束后允许自由回站。"""
    env = make_reward_env(
        [0.001, 0.001, 0.001, -0.001, 0.001, 0.001, 0.001],
        [0.40, 0.40, 0.40, 0.40, 0.20, 0.43, 0.80],
        head_load=1,
        one_foot=2,
    )
    result = evaluate(env)
    assert result[0] > result[5] > 0.0
    torch.testing.assert_close(result[[1, 2, 3, 4, 6]], torch.zeros(5))


def test_precision_reward_penalizes_five_degree_axis_error_meaningfully():
    """收紧俯仰对齐尺度（6°）后，0°/3°/5°/10° 存在明显单调区分，避免 6.5 V 卡在 5.1° 边缘。"""
    assert ALIGNMENT_ANGLE_STD == pytest.approx(math.radians(6.0))
    target_pitch = math.radians(12.0)
    errors_deg = (0.0, 3.0, 5.0, 10.0)
    pitches = [target_pitch + math.radians(err) for err in errors_deg]
    env = make_reward_env(
        [0.001] * len(errors_deg),
        [0.40] * len(errors_deg),
        step=200,
        site_pitch_rad=pitches,
    )
    scores = evaluate(env)
    assert torch.all(scores[:-1] > scores[1:])
    # 5° 偏差相比 0° 对齐应有显著扣分（> 25% 奖励落差），驱动欠压姿态回到 5° 门控以内。
    assert float(scores[2] / scores[0]) < 0.75


def test_precision_overlay_keeps_the_registered_policy_contract():
    """新课程依附续训入口，继承 70.stp 站立嘴高与板端滤波契约，且不污染已注册回放配置。"""
    cfg = make_ground_pick_env_cfg()
    configure_ground_pick_continuation(cfg)
    start_step = 338424
    terms = tuple(cfg.observations["actor"].terms)
    action = cfg.actions["joint_pos"]
    command = cfg.commands["twist"]
    contact_cost = cfg.rewards["head_impact_penalty"]
    expected_stand_height = measure_rdk_dino_home_mouth_height(cfg.scene.entities["robot"])

    configure_ground_pick_precision(cfg, start_step=start_step, rollout_steps=24)

    term = cfg.rewards["pick_precision_hold"]
    assert term.weight > 0.0 and term.func is precision_hold_reward
    assert term.params["stand_height"] == pytest.approx(expected_stand_height)
    assert (
        term.params["precision_start_step"]
        == start_step + PRECISION_START_ITERATION_OFFSET * 24
    )
    assert (
        term.params["precision_end_step"]
        == start_step + PRECISION_END_ITERATION_OFFSET * 24
    )
    assert tuple(cfg.observations["actor"].terms) == terms
    assert cfg.actions["joint_pos"] is action
    assert cfg.actions["joint_pos"].output_lowpass_alpha == pytest.approx(BOARD_OUTPUT_LOWPASS_ALPHA)
    assert cfg.commands["twist"] is command and command.period == 4.0
    assert cfg.rewards["head_impact_penalty"] is contact_cost
    assert "pick_precision_hold" not in make_ground_pick_env_cfg(play=True).rewards
