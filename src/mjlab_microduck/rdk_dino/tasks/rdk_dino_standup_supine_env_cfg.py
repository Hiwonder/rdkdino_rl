"""RDK_Dino 仰卧专项起身任务（跌倒后起立，重点针对仰卧与低摩擦塑料外壳）。

与 Wonderduck 历史对齐配方 ``Mjlab-StandUp-Flat-RDK_Dino`` 独立注册，保留相同
的 61 维观测与 14 路舵机动作契约（可直接热切换部署），并针对 RDK_Dino 实机特性
修正以下关键差异：
  1. 脚垫与塑料外壳摩擦分离：橡胶脚垫 DR (0.4, 1.5)，塑料外壳/头壳/护罩/背角/手/
     脚壳独立 DR (0.15, 0.55)，避免策略依赖 μ=1.0 外壳抓地力；
  2. 接触与传感器扩容：nconmax=200、contact_sensor_maxmatch=128、头部接触槽=24，
     匹配 RDK_Dino 的 132 个触地凸包与 32 分段头壳；
  3. 高度与坐姿对齐 RDK_Dino 实测值：STAND_Z=115.154 mm（70.stp HOME 实高），
     SITTING_POSE 经 BAM M6 跨摩擦/倾角静置验证（z≈60.5 mm）；
  4. 多盆地仰卧重置（SupineGroundedReset）：覆盖倚尾半仰 (-58°)、尾尖临界 (-90°)
     与真仰卧 (-100°~-125°)，加厚 |roll|≤20° 正仰卧双侧样本并加入无穿模分关节扰动；
  5. 扩大关键重刚体质量/惯性 DR（trunk_base/rear_module/head_roll ±10%），并适度
     缓和早期翻身阻滞正则（body_ang_vel=-0.025、拉长 action_rate_l2 课程）。

所有硬件实测可替换参数集中在顶部常量区，补测实机摩擦/质量/延迟后直接修改即可。
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math

from mjlab.envs.mdp import dr
from mjlab.managers import CurriculumTermCfg, EventTermCfg, SceneEntityCfg
from mjlab_microduck.tasks import mdp as stand_policy
from mjlab_microduck.tasks.microduck_standup_env_cfg import (
    MicroduckStandUpRlCfg,
    make_microduck_standup_env_cfg,
)

from mjlab_microduck.rdk_dino.actuator.fitted_bam import configure_calibration
from mjlab_microduck.rdk_dino.robot.rdk_dino_constants import (
    RDK_DINO_HOME_BASE_HEIGHT,
    SHELL_DEFAULT_FRICTION,
    make_rdk_dino_supine_contact_robot_cfg,
)
from mjlab_microduck.rdk_dino.robot.rdk_dino_contact import (
    FOOT_PAD_GEOMS,
    SHELL_GROUND_CONTACT_GEOMS,
)
from mjlab_microduck.rdk_dino.robot.resources import require_current_calibration
from . import stand_objectives
from .stand_prone import configure_prone_impact
from .stand_protection import configure_head_protection
from .stand_supine_reset import SupineGroundedReset

# ── 可随实机补测数据直接替换的核心硬件参数 ────────────────────────────────────
HEAD_JOINTS = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
HEAD_BODIES = ("head_pitch", "neck_pitch", "head_yaw", "head_roll", "mouth")

# 摩擦 DR：橡胶脚垫 vs 塑料壳体（外壳/头壳/护罩/背角/手/上脚板/脚趾）
FOOT_FRICTION_RANGE = (0.4, 1.5)
SHELL_FRICTION_DEFAULT = SHELL_DEFAULT_FRICTION  # 0.30
SHELL_FRICTION_RANGE = (0.15, 0.55)

# 质量与惯性 DR：覆盖未定位的 ~19.2 g 差额以及头壳/后舱装配偏差
MASS_INERTIA_DR_BODIES = ("trunk_base", "rear_module", "head_roll")
MASS_INERTIA_DR_RANGE = (0.90, 1.10)

# 执行器延迟档位（由 configure_calibration 按 DELAY_STEPS 统一生效并校验 ONNX 导出）：
# 可选 "current"(1–2 步=5–10 ms)、"official"(3–6 步=15–30 ms)、"combined"(1–6 步=5–30 ms)
ACTUATOR_DELAY_MODE = "official"

# MuJoCo Warp 接触与传感器容量（RDK_Dino ground 配置共 132 个触地凸包，头壳 32 段）
SUPINE_SIM_NCONMAX = 200
SUPINE_CONTACT_SENSOR_MAXMATCH = 128
SUPINE_HEAD_CONTACT_SLOTS = 24

# 高度基准（m）：对齐 70.stp 实测 HOME 根高与 BAM 静置坐高
RDK_DINO_STAND_Z = RDK_DINO_HOME_BASE_HEIGHT  # 0.115154452338 m
RDK_DINO_SIT_Z = 0.0605  # BAM M6 跨四档摩擦静置测得 59.9–61.5 mm (mu=0.15..1.00)

# 经 BAM M6 跨四档摩擦（0.15/0.25/0.55/1.00）与 -3°/0°/+5° 倾角静置验证的 RDK_Dino 稳定坐姿：
# 全行程 HOME -> SIT 零自碰撞，四档摩擦最大倾角 4.12°，std=0.08 噪声下脚耳穿模率仅 2.0%。
RDK_DINO_SITTING_POSE = {
    "left_hip_yaw": 0.0,
    "left_hip_roll": 0.0,
    "left_hip_pitch": -0.62,
    "left_knee": 1.25,
    "left_ankle": 0.30,
    "neck_pitch": 0.411106851153,
    "head_pitch": 0.349747619638,
    "head_yaw": 0.0,
    "head_roll": 0.0,
    "right_hip_yaw": 0.0,
    "right_hip_roll": 0.0,
    "right_hip_pitch": 0.62,
    "right_knee": -1.25,
    "right_ankle": -0.30,
}

# 仰卧起立分关节初始扰动（14 路舵机顺序，用 list 保证 YAML 原生序列化）：
# hip_roll(0.06)/hip_yaw(0.08) 留在双脚 11.5° 碰脚边界内，2000 次采样零自碰撞。
SUPINE_JOINT_NOISE_STD = [
    0.08, 0.06, 0.15, 0.15, 0.15,  # left leg: hip_yaw, hip_roll, hip_pitch, knee, ankle
    0.15, 0.15, 0.15, 0.10,        # neck_pitch, head_pitch, head_yaw, head_roll
    0.08, 0.06, 0.15, 0.15, 0.15,  # right leg: hip_yaw, hip_roll, hip_pitch, knee, ankle
]

# 仰卧起立正则化与课程参数
SUPINE_BODY_ANG_VEL_WEIGHT = -0.025  # 轻于 Wonderduck 的 -0.05，避免压制重机身低摩擦翻身
SUPINE_RESET_PARAMS = {
    "supine_deep_pitch_range": (math.radians(-125.0), math.radians(-95.0)),
    "supine_mid_pitch_range": (math.radians(-95.0), math.radians(-80.0)),
    "supine_reclined_pitch_range": (math.radians(-80.0), math.radians(-55.0)),
    "supine_deep_prob": 0.55,
    "supine_mid_prob": 0.25,
    "supine_reclined_prob": 0.20,
    "face_up_flat_roll_max": math.radians(20.0),
    "face_up_roll_max": math.radians(90.0),
    "face_up_flat_roll_prob": 0.45,
    "face_up_joint_noise_std": list(SUPINE_JOINT_NOISE_STD),
    "joint_limit_margin_rad": 0.03,
    "sitting_joint_noise_std": 0.08,
    "sitting_tilt_max": math.radians(8.0),
    "prone_z_min": 0.05,
    "prone_z_max": 0.09,
    "sitting_z_min": RDK_DINO_SIT_Z - 0.005,
    "sitting_z_max": RDK_DINO_SIT_Z + 0.025,
    "standing_z_min": RDK_DINO_STAND_Z - 0.005,
    "standing_z_max": RDK_DINO_STAND_Z + 0.005,
}

# 起姿混合课程：先巩固坐起/俯卧起立，再把仰卧占比推高到 50%（每轮 24 env steps）
GROUND_STATE_MIX_STAGES = [
    {"step": 0,         "params": {"standing_prob": 0.40, "sitting_prob": 0.35, "face_down_prob": 0.25, "face_up_prob": 0.00}},
    {"step": 500 * 24,  "params": {"standing_prob": 0.25, "sitting_prob": 0.25, "face_down_prob": 0.30, "face_up_prob": 0.20}},
    {"step": 1250 * 24, "params": {"standing_prob": 0.15, "sitting_prob": 0.20, "face_down_prob": 0.25, "face_up_prob": 0.40}},
    {"step": 2250 * 24, "params": {"standing_prob": 0.15, "sitting_prob": 0.15, "face_down_prob": 0.20, "face_up_prob": 0.50}},
]

# 动作平滑课程：延后到仰卧满配（2250 轮）之后再压到 -1.0，给低摩擦翻身留足探索窗口
ACTION_RATE_STAGES = [
    {"step": 0,         "weight": -0.1},
    {"step": 600 * 24,  "weight": -0.2},
    {"step": 1200 * 24, "weight": -0.4},
    {"step": 1800 * 24, "weight": -0.6},
    {"step": 2500 * 24, "weight": -0.8},
    {"step": 3500 * 24, "weight": -1.0},
]


def make_standup_supine_config(*, play: bool = False):
    """构造 RDK_Dino 仰卧专项起立环境与 PPO 配置。"""
    env = make_microduck_standup_env_cfg(play=play)
    agent = deepcopy(MicroduckStandUpRlCfg)

    # 1. 机器人接触模型（橡胶脚垫 vs 塑料壳体分离）与 BAM 013/004 标定。
    official_actuator, = deepcopy(env.scene.entities["robot"].articulation.actuators)
    parameters = require_current_calibration()
    official_actuator = replace(
        official_actuator, motor_name=None, model=None, json_path=str(parameters)
    )
    robot = make_rdk_dino_supine_contact_robot_cfg(
        shell_friction=SHELL_FRICTION_DEFAULT,
    )
    robot.articulation = replace(robot.articulation, actuators=(official_actuator,))
    env.scene.entities = {"robot": robot}
    configure_calibration(env, parameters, ACTUATOR_DELAY_MODE)

    # 2. 接触与传感器容量扩容，避免 132 凸包 / 32 分段头壳溢出。
    env.sim.nconmax = SUPINE_SIM_NCONMAX
    env.sim.contact_sensor_maxmatch = SUPINE_CONTACT_SENSOR_MAXMATCH

    # 3. 观测噪声与域随机化：分离脚垫与塑料外壳摩擦，扩展关键重刚体质量/惯性 DR。
    env.events["randomize_head_com"].params["asset_cfg"].body_names = HEAD_BODIES
    env.observations["actor"].terms["joint_pos"].noise = replace(
        env.observations["actor"].terms["joint_pos"].noise, n_min=-0.01, n_max=0.01
    )
    env.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_PAD_GEOMS
    env.events["foot_friction"].params["ranges"] = FOOT_FRICTION_RANGE
    env.events["shell_friction"] = EventTermCfg(
        func=dr.geom_friction,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=SHELL_GROUND_CONTACT_GEOMS),
            "operation": "abs",
            "ranges": SHELL_FRICTION_RANGE,
            "shared_random": True,
        },
    )
    mi_lo, mi_hi = MASS_INERTIA_DR_RANGE
    env.events["randomize_mass_inertia"].params["asset_cfg"].body_names = MASS_INERTIA_DR_BODIES
    env.events["randomize_mass_inertia"].params["alpha_range"] = (
        math.log(mi_lo) / 2.0,
        math.log(mi_hi) / 2.0,
    )

    # 4. 所有高度目标与门控对齐 RDK_Dino 实测站立/坐姿高度。
    for name, field in (
        ("height_stand", "target_height"),
        ("height_stand_sharp", "target_height"),
        ("height_stand_l1", "target_height"),
        ("standing_composite", "target_height"),
        ("body_pose_tracking", "nominal_height"),
        ("upright_sharp", "height_high"),
        ("com_upward_velocity", "max_height"),
    ):
        env.rewards[name].params[field] = RDK_DINO_STAND_Z + (
            0.01 if name == "com_upward_velocity" else 0.0
        )
    env.rewards["upright_sharp"].params["height_low"] = RDK_DINO_SIT_Z
    env.rewards["arrival_damping"].params["height_low"] = RDK_DINO_STAND_Z - 0.025
    env.rewards["arrival_damping"].params["height_high"] = RDK_DINO_STAND_Z - 0.005
    env.rewards["head_pose_bias"].params["gate_height_low"] = RDK_DINO_STAND_Z - 0.025
    env.rewards["head_pose_bias"].params["gate_height_high"] = RDK_DINO_STAND_Z - 0.005
    env.events["reset_base"].params["pose_range"]["z"] = (
        RDK_DINO_STAND_Z - 0.005,
        RDK_DINO_STAND_Z + 0.005,
    )

    # 5. 核验 RDK_Dino 稳定坐姿关节范围并转换为舵机索引。
    names = list(robot.init_state.joint_pos)
    if len(names) != 14 or set(names) != set(RDK_DINO_SITTING_POSE):
        raise ValueError("Supine StandUp requires the complete fourteen-joint seated pose")
    spec = robot.spec_fn()
    for name, angle in RDK_DINO_SITTING_POSE.items():
        lower, upper = spec.joint(name).range
        if not math.isfinite(angle) or not lower <= angle <= upper:
            raise ValueError(f"Seated pose lies outside the mechanical limit: {name}")
    sitting_overrides = {names.index(name): angle for name, angle in RDK_DINO_SITTING_POSE.items()}

    # 6. 头部指令按 Dino 可达范围收窄；50% 全零采样保留部署默认头姿。
    stages = env.curriculum["head_pose_range"].params["range_stages"]
    stages[3]["ranges"] = ((-0.72, 0.5488242374438812), (-0.72, 0.72), (-0.91, 0.91), (-0.20, 0.20))
    stages[4]["ranges"] = (
        (-1.10, 0.5488242374438812),
        (-1.10, 1.0988756595172935),
        (-1.40, 1.40),
        (-0.29670597283903605, 0.29670597283903605),
    )
    env.commands["head_pose"].ranges = stages[0]["ranges"]
    env.commands["head_pose"].zero_command_prob = 0.5
    env.commands["twist"].rel_forward_envs = 0.0

    # 7. 保留 Stand P15 奖励包装（直立才强约束腿归位、越界目标惩罚、最差轴耦合）。
    for name in ("pose_stand_legs", "pose_stand_l1"):
        term = env.rewards[name]
        term.params = {"pose_func": term.func, "pose_params": deepcopy(term.params)}
        term.func = stand_objectives.upright_leg_home
    term = env.rewards["dof_pos_limits"]
    term.params = {
        "position_func": term.func,
        "position_params": deepcopy(term.params),
        "margin_rad": 0.3,
    }
    term.func = stand_objectives.position_and_target_limits
    for name, function in (
        ("standing_composite", stand_objectives.complete_standing_goal),
        ("body_pose_tracking", stand_objectives.complete_body_goal),
    ):
        term = env.rewards[name]
        term.params = {
            "score_func": term.func,
            "score_params": deepcopy(term.params),
            "head_scale_rad": 0.5,
        }
        term.func = function

    # 8. 站后摔倒头部保护（扩容至 24 槽）+ 正俯卧躯干冲击保护。
    configure_head_protection(env, contact_slots=SUPINE_HEAD_CONTACT_SLOTS)
    env.rewards["head_impact_and_frontal_first_touch"].weight = 0.0
    env.curriculum["head_protection_weight"] = CurriculumTermCfg(
        func=stand_policy.reward_weight,
        params={
            "reward_name": "head_impact_and_frontal_first_touch",
            "weight_stages": [
                {"step": 0, "weight": 0.0},
                {"step": 48000, "weight": -0.3},
                {"step": 72000, "weight": -1.0},
                {"step": 108000, "weight": -3.0},
            ],
        },
    )
    configure_prone_impact(env)

    # 9. 切换为多盆地仰卧贴地重置，并调整仰卧友好的正则与起姿课程。
    reset_term = env.events["set_ground_state"]
    reset_term.func = SupineGroundedReset
    stage0_mix = GROUND_STATE_MIX_STAGES[0]["params"]
    reset_term.params = {
        **stage0_mix,
        "sitting_joint_overrides": sitting_overrides,
        **SUPINE_RESET_PARAMS,
    }
    if play:
        # 回放默认直接混入高占比仰卧，同时折叠 ground_state_mix 课程单阶段，
        # 避免 play 时 common_step_counter=0 在首帧重置把 face_up_prob 覆写回 0%。
        final_mix = deepcopy(GROUND_STATE_MIX_STAGES[-1]["params"])
        reset_term.params.update(final_mix)
        env.curriculum["ground_state_mix"].params["param_stages"] = [
            {"step": 0, "params": deepcopy(final_mix)},
        ]
    else:
        env.curriculum["ground_state_mix"].params["param_stages"] = deepcopy(GROUND_STATE_MIX_STAGES)
    env.rewards["body_ang_vel"].weight = SUPINE_BODY_ANG_VEL_WEIGHT
    env.curriculum["action_rate_weight"].params["weight_stages"] = deepcopy(ACTION_RATE_STAGES)

    # 10. 场景并行数与 PPO 配置（独立实验名）。
    env.scene.num_envs = env.scene.terrain.num_envs = 1 if play else 4096
    env.seed = agent.seed = 42
    agent.algorithm.learning_rate = 1.0e-3
    agent.max_iterations = 60000
    agent.save_interval = 250
    agent.logger = "tensorboard"
    agent.upload_model = False
    agent.resume = False
    agent.load_run = agent.load_checkpoint = ""
    agent.experiment_name = "rdk_dino_stand_supine"
    agent.run_name = "stand_supine"
    return env, agent
