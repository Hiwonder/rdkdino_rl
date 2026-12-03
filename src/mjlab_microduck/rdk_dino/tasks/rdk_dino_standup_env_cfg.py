"""RDK_Dino 平地起身任务的环境和 PPO 配方。

复用 Microduck 的四类起姿、61 维观测和 14 路动作。在此适配当前 Dino 的
触地几何、HOME、舵机标定，以及站稳后摔倒与俯卧起身的两套冲击费用。
"""

from copy import deepcopy
from dataclasses import replace
import math

from mjlab.managers import CurriculumTermCfg
from mjlab_microduck.tasks import mdp as stand_policy
from mjlab_microduck.tasks.microduck_standup_env_cfg import (
    MicroduckStandUpRlCfg,
    make_microduck_standup_env_cfg,
)

from mjlab_microduck.rdk_dino.actuator.fitted_bam import configure_calibration
from mjlab_microduck.rdk_dino.robot.rdk_dino_constants import (
    make_rdk_dino_contact_robot_cfg,
)
from mjlab_microduck.rdk_dino.robot.resources import require_current_calibration
from .geometry import RECIPE_BASE_HEIGHT
from . import stand_objectives
from .stand_prone import configure_prone_impact
from .stand_protection import configure_head_protection


# 头部命令以这四个受控关节的 HOME 为参考。质心随机化按刚体名选择，
# 口部虽没有独立动作通道，也会改变整套头部的质量分布。
HEAD_JOINTS = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
HEAD_BODIES = ("head_pitch", "neck_pitch", "head_yaw", "head_roll", "mouth")

# 交给起身策略的标称坐姿，单位是 rad，角度以各关节自身坐标系为准。
# 用关节名记录 14 个绝对角度，安装到共享重置事件时再映射到舵机索引，
# 以免更换模型后把左右腿或颈部坐姿写到错误的关节上。
SITTING_POSE = {
    "left_hip_yaw": -0.10200915430689816,
    "left_hip_roll": 0.004844023184119599,
    "left_hip_pitch": -0.5432310966261384,
    "left_knee": 1.2915436464758039,
    "left_ankle": 0.32817395551813483,
    "right_hip_yaw": 0.01923762496923255,
    "right_hip_roll": -0.05100048615862445,
    "right_hip_pitch": 0.5577799750362862,
    "right_knee": -1.2915436464758039,
    "right_ankle": -0.35297921742536864,
    "neck_pitch": 0.4293744289442481,
    "head_pitch": 0.3447682492767556,
    "head_yaw": 0.0014528326402642373,
    "head_roll": -0.007223391306365117,
}


def head_limits_at_mechanical_stops(env, env_ids, asset_cfg):
    """为需要完整头部行程的任务对齐软限位与机械限位。

    被注册为事件时，对选定头部关节统一使用模型的机械范围，避免软限位
    留出的保护余量提前约束此类任务的端点指令。
    """
    del env_ids
    data = env.scene[asset_cfg.name].data
    data.soft_joint_pos_limits[:, asset_cfg.joint_ids] = data.joint_pos_limits[:, asset_cfg.joint_ids]


def make_stand_config(*, play=False):
    """在共享起身模板上构造适配 Dino 模型的历史 Stand 配方。

    观测、动作和课程时钟沿用同一套契约，便于复用原有起身设计和同任务续训。
    每次独立构建环境与 PPO 配置，供训练和回放分别持有。专项采样只在训练时启用。
    """
    # Stand 直接取 Microduck 工厂的配置，沿用 6 s 回合、四类重置以及奖励课程。
    # PPO 配置另行深拷贝，覆盖实验名、步数等参数时不会污染 Microduck 的注册项。
    env = make_microduck_standup_env_cfg(play=play)
    agent = deepcopy(MicroduckStandUpRlCfg)
    # 先复制 Stand 模板的 BAM 配置以保留电压随机化和其他执行器选项，
    # 再清除 motor_name/model 选择，强制用经过路径和 SHA256 校验的 013/004 标定。
    # 当前 M6 标定选择 servo_p 控制律。official 的 3–6 个 5 ms 物理子步
    # 对应 15–30 ms 控制指令延迟，JSON 中的台架拟合延迟另作标定记录。
    official_actuator, = deepcopy(env.scene.entities["robot"].articulation.actuators)
    parameters = require_current_calibration()
    official_actuator = replace(official_actuator, motor_name=None, model=None, json_path=str(parameters))
    robot = make_rdk_dino_contact_robot_cfg(delay_min_lag=3, delay_max_lag=6)
    robot.articulation = replace(robot.articulation, actuators=(official_actuator,))
    env.scene.entities = {"robot": robot}
    configure_calibration(env, parameters, "official")
    # 将头部 DR 的选择器对齐 Dino 的刚体命名。关节位置均匀噪声只扩大
    # actor 通道的范围，与继承的每环境编码器偏置叠加。足底摩擦覆盖 0.4–1.5。
    env.events["randomize_head_com"].params["asset_cfg"].body_names = HEAD_BODIES
    env.observations["actor"].terms["joint_pos"].noise = replace(
        env.observations["actor"].terms["joint_pos"].noise, n_min=-.01, n_max=.01)
    env.events["foot_friction"].params["ranges"] = (.4, 1.5)

    # 直立高度的目标使用 Wonderduck 基准，以保持训练与回放的数值一致。
    # 这里用相对地形原点的高度（m），与场景关键帧提供的关节 HOME 分开。
    # 上升速度项额外留 1 cm，最后一段伸展仍能得分。低位门槛与起姿采样
    # 区间沿用模板，重置时的几何穿透由后面的 GroundedReset 单独修正。
    for name, field in (
        ("height_stand", "target_height"), ("height_stand_sharp", "target_height"),
        ("height_stand_l1", "target_height"), ("standing_composite", "target_height"),
        ("body_pose_tracking", "nominal_height"), ("upright_sharp", "height_high"),
        ("com_upward_velocity", "max_height"),
    ):
        env.rewards[name].params[field] = RECIPE_BASE_HEIGHT + (
            .01 if name == "com_upward_velocity" else 0.)

    # 共享重置器按舵机索引应用坐姿。先检查标称姿态的关节集合和机械范围，
    # 再以模型的 HOME 顺序转换索引。训练时仍继承模板的坐姿角度扰动。
    names = list(robot.init_state.joint_pos)
    if len(names) != 14 or set(names) != set(SITTING_POSE):
        raise ValueError("Standing reset requires the complete fourteen-joint seated pose")
    spec = robot.spec_fn()
    for name, angle in SITTING_POSE.items():
        lower, upper = spec.joint(name).range
        if not math.isfinite(angle) or not lower <= angle <= upper:
            raise ValueError(f"Seated pose lies outside the mechanical limit: {name}")
    env.events["set_ground_state"].params["sitting_joint_overrides"] = {
        names.index(name): angle for name, angle in SITTING_POSE.items()}

    # 四轴指令是相对 HOME 的角度增量。早期小幅采样沿用模板，后两档
    # 按 Dino 的可达范围收窄，颈俯仰的正向余量尤其小。50% 全零采样
    # 明确练习部署时的默认头姿，微小 twist 仍保留在观测契约中。
    stages = env.curriculum["head_pose_range"].params["range_stages"]
    stages[3]["ranges"] = ((-.72, .5488242374438812), (-.72, .72), (-.91, .91), (-.20, .20))
    stages[4]["ranges"] = ((-1.10, .5488242374438812), (-1.10, 1.0988756595172935),
                            (-1.40, 1.40), (-.29670597283903605, .29670597283903605))
    env.commands["head_pose"].ranges = stages[0]["ranges"]
    env.commands["head_pose"].zero_command_prob = .5
    env.commands["twist"].rel_forward_envs = 0.

    # 保留原函数及其参数，分别包装高斯得分和 L1 费用。两项都乘
    # clamp(-g_z, 0, 1)^2，地面翻身时腿可自由离开 HOME，接近直立才强调归位。
    for name in ("pose_stand_legs", "pose_stand_l1"):
        term = env.rewards[name]
        term.params = {"pose_func": term.func, "pose_params": deepcopy(term.params)}
        term.func = stand_objectives.upright_leg_home
    # 原费用约束真实关节位置。额外按目标超出机械上下限 0.3 rad 之外
    # 的幅度线性计费，防止策略用过远的目标持续压住机械止挡。
    term = env.rewards["dof_pos_limits"]
    term.params = {"position_func": term.func, "position_params": deepcopy(term.params), "margin_rad": .3}
    term.func = stand_objectives.position_and_target_limits
    # 站姿综合分乘 1 / (1 + max_i((e_i / 0.5)^2))，取四个头部关节中最大的误差平方。
    # 躯干指令分也同时按高度、roll、pitch 和头部误差衰减，减少仅满足
    # 部分轴依然拿到较高均分的折中姿势。保留原权重和课程项名称。
    for name, function in (("standing_composite", stand_objectives.complete_standing_goal),
                           ("body_pose_tracking", stand_objectives.complete_body_goal)):
        term = env.rewards[name]
        term.params = {"score_func": term.func, "score_params": deepcopy(term.params), "head_scale_rad": .5}
        term.func = function

    # 头部费用在“确认站稳 → 实际摔倒”的窗口内按物理子步测量。
    # 所有头部碰撞方向都会计入超出 2 倍体重的法向力费用和峰值增量，
    # 正脸首次触地额外计费。躯干触地检测包含外壳，以便在恢复或落定后关窗。
    # 每轮 PPO 采 24 个环境步，48000/72000/108000 步对应约 2000/3000/4500 轮。
    # 分档加重费用给起身探索留时间。同任务续训沿用检查点的课程时钟。
    configure_head_protection(env)
    env.rewards["head_impact_and_frontal_first_touch"].weight = 0.
    env.curriculum["head_protection_weight"] = CurriculumTermCfg(
        func=stand_policy.reward_weight, params={
            "reward_name": "head_impact_and_frontal_first_touch",
            "weight_stages": [{"step": 0, "weight": 0.}, {"step": 48000, "weight": -.3},
                              {"step": 72000, "weight": -1.}, {"step": 108000, "weight": -3.}],
        })
    # 俯卧费用从一开始以 -10 生效。正俯卧起步且度过 20 ms 重置宽限后，
    # 逐子步积分躯干 IMU 的 max(||a|| / g - 1, 0)^2，第一次确认站稳后停止。
    # 同时挂接 GroundedReset，用当前模型的碰撞支撑最低点消除采样时的穿地。
    configure_prone_impact(env)

    # 地形与场景使用相同的并行环境数，环境随机化与 PPO 使用同一个种子。
    env.scene.num_envs = env.scene.terrain.num_envs = 4096
    env.seed = agent.seed = 42
    # 历史配方的小学习率和 40389 轮预算属于从已完成 19611 轮继续训练的设置。
    # 工厂写入从头训练的初始学习率和 60000 轮预算。续训时 Runner 从优化器
    # 恢复已有学习率，额外训练轮数可由入口参数指定。
    agent.algorithm.learning_rate = 1.e-3
    agent.max_iterations = 60000
    agent.save_interval = 250
    agent.logger = "tensorboard"
    agent.upload_model = False
    agent.experiment_name = "rdk_dino_stand"
    agent.run_name = "stand"
    return env, agent
