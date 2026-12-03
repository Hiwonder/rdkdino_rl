"""RDK_Dino Stand 的 P15 奖励修正。

沿用基础评分函数与权重课程，在外层约束腿部回正时机、关节目标越界
和多轴姿态完成度。各函数输出每个并行环境的单项得分或费用。
"""

import torch

from mjlab.entity import Entity
from mjlab.managers import SceneEntityCfg
from mjlab_microduck.tasks.mdp import _NECK_JOINT_PATTERNS

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def head_pose_error(
    env, command_name: str = "head_pose", asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """用相对 HOME 的编码器侧关节角比较四轴头部指令。

    间隙变体的编码器观测跨过被动铰链，奖励采用相同的几何侧。这里用
    该侧的真实角度形成误差，观测额外叠加的随机零偏单独保留在观测端。
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)  # 每环境四轴，单位 rad。

    # 以执行器次序解析索引，并与共享头姿奖励复用缓存。
    # 普通模型用槽 0 占位，随后乘 0 掩码；只有存在被动间隙的关节会加上该铰链角。
    if not hasattr(env, "_head_pose_neck_ids"):
        ids, names = asset.find_joints_by_actuator_names(_NECK_JOINT_PATTERNS)
        env._head_pose_neck_ids = torch.tensor(ids, device=env.device, dtype=torch.long)
        name_to_id = {n: i for i, n in enumerate(asset.joint_names)}
        bl = [name_to_id.get(f"passive_{n}_backlash") for n in names]
        env._head_pose_bl_ids = torch.tensor(
            [0 if b is None else b for b in bl], device=env.device, dtype=torch.long
        )
        env._head_pose_bl_mask = torch.tensor(
            [0.0 if b is None else 1.0 for b in bl], device=env.device
        )

    neck_ids = env._head_pose_neck_ids
    joint_pos = asset.data.joint_pos
    measured = (
        joint_pos[:, neck_ids]
        + joint_pos[:, env._head_pose_bl_ids] * env._head_pose_bl_mask
    )
    actual = measured - asset.data.default_joint_pos[:, neck_ids]
    return actual - cmd


def upright_leg_home(env, pose_func, pose_params):
    """令基础 HOME 得分和费用都随直立程度恢复。

    -g_z 是机体竖直轴和世界竖直的余弦。截断后平方使倒地、翻身时的
    腿部约束较弱，接近站直时才使原权重充分起效。得分与负费用符号都保留。
    """
    upright = (-env.scene['robot'].data.projected_gravity_b[:, 2]).clamp(0., 1.)
    return pose_func(env, **pose_params) * upright.square()


def position_and_target_limits(env, position_func, position_params, margin_rad):
    """在关节实际位置费用上叠加目标越界费用。

    用动作项的目标索引对齐机械上下限与实际下发的目标角。允许在止挡外
    保留 margin_rad 的余量，超出部分按各关节的弧度求和。这项只计费用，
    位置目标仍由原控制链处理。
    """
    original = position_func(env, **position_params)
    ids = env.action_manager.get_term('joint_pos').target_ids
    data = env.scene['robot'].data
    limits, target = data.joint_pos_limits[:, ids], data.joint_pos_target[:, ids]
    excess = ((limits[..., 0] - margin_rad - target).clamp_min(0.)
              + (target - limits[..., 1] - margin_rad).clamp_min(0.))
    return original + excess.sum(dim=-1)


def complete_standing_goal(env, score_func, score_params, head_scale_rad):
    """把最差头部轴纳入站姿综合分，避免其误差被其他轴的好成绩稀释。

    以 head_scale_rad 归一化误差，最差轴恰好偏离一个尺度时乘数为 1/2。
    因子连续衰减，起身尚未到位时仍能得到梯度信号。
    """
    error = head_pose_error(env)
    head_accuracy = 1. / (1. + (error / head_scale_rad).square().amax(dim=-1))
    return score_func(env, **score_params) * head_accuracy


def complete_body_goal(env, score_func, score_params, head_scale_rad):
    """让同时满足 z、roll、pitch 和头姿的解优先于仅跟好部分轴的解。

    继承的躯干分数是逐轴高斯的平均值，部分轴跟得准时仍能获得较高分。
    分母叠加三个躯干轴的误差平方和及最差头部轴的误差平方，一项偏离就
    会压低整个分数。做归一化后米和弧度的误差可直接相加。
    """
    if tuple(score_params['axis_weights']) != (0., 0., 1., 1., 1., 0.):
        raise ValueError('Body completion requires the declared height/roll/pitch contract')
    data = env.scene['robot'].data
    command = env.command_manager.get_command(score_params['command_name'])
    # 与共享评分保持同一世界姿态坐标和地形原点。命令的 z 为标称高度偏移。
    q = data.root_link_quat_w
    roll = torch.atan2(2. * (q[:, 0] * q[:, 1] + q[:, 2] * q[:, 3]),
                       1. - 2. * (q[:, 1].square() + q[:, 2].square()))
    pitch = torch.asin((2. * (q[:, 0] * q[:, 2] - q[:, 3] * q[:, 1])).clamp(-1., 1.))
    height = data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2]
    height_error = height - score_params['nominal_height'] - command[:, 2]
    body_error = ((height_error / score_params['z_std']).square()
                  + ((roll - command[:, 3]) / score_params['angle_std']).square()
                  + ((pitch - command[:, 4]) / score_params['angle_std']).square())
    head_error = (head_pose_error(env) / head_scale_rad).square().amax(dim=-1)
    return score_func(env, **score_params) / (1. + body_error + head_error)
