"""按子步测量正俯卧起身时的躯干冲击。

费用从重置宽限之后持续到首次确认站稳。与负责站稳后再次摔倒的头部
保护共享站稳判据，使起身冲击和重新摔倒的保护各自有明确的作用范围。
"""

import math
import mujoco
import torch
from mjlab.managers import MetricsTermCfg, RewardTermCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab_microduck.tasks.mdp import set_random_ground_state
from .stand_ground_reset import GroundedReset


def upright_from_quaternion(quaternion):
    """从根四元数估计直立程度，并把水平或倒立状态压到零。"""
    return (1. - 2. * (quaternion[:, 1].square() + quaternion[:, 2].square())).clamp(0., 1.)


def initial_prone(quaternion):
    """按机体前向朝下识别共享采样器的正俯卧起姿。

    使用世界 z 上的前向投影判断，可接受任意起始偏航。侧转起点的实验
    则由各自的重置标签判定，避免把倾倒后的新接触混作俯卧开局。
    """
    w, x, y, z = quaternion.unbind(-1)
    front_z = 2. * (x * z - w * y)
    return torch.isclose(front_z, -torch.ones_like(front_z), atol=1.e-5, rtol=0.)


class ProneTrunkImpact(ManagerTermBase):
    """累积单个控制周期内的躯干加速度超额，保留短时撞击。"""

    def __init__(self, cfg, env):
        """按模型传感器名定位三个加速度分量，以仿真重力为计费基准。"""
        del cfg
        super().__init__(env)
        model = env.sim.mj_model
        matches = [i for i in range(model.nsensor)
                   if (name := mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i))
                   and name.split("/")[-1] == "imu_accel"]
        if len(matches) != 1 or model.sensor_dim[matches[0]] != 3:
            raise ValueError("Stand requires one three-axis trunk IMU accelerometer")
        self.address = int(model.sensor_adr[matches[0]])
        self.gravity = abs(float(model.opt.gravity[2]))
        if self.gravity <= 0.:
            raise ValueError("Stand requires nonzero gravity")
        self.grace_substeps = math.ceil(.1 / env.physics_dt - 1.e-9)
        self.age = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.period = torch.zeros(env.num_envs, device=env.device)
        self.group = None
        env.prone_trunk_impact = self

    def reset(self, env_ids=None):
        """只清零已重置世界的计龄与积分，保留其他并行回合的测量。"""
        ids = slice(None) if env_ids is None else env_ids
        self.age[ids] = 0
        self.period[ids] = 0.

    def __call__(self, env):
        """对宽限后且尚未确认站稳的世界按物理子步积分。"""
        # 物理步编号从 1 开始，先减 1 再除以 decimation 才能把一整个控制周期分到同组。
        group = (env._sim_step_counter - 1) // env.cfg.decimation
        if group != self.group:
            self.period.zero_()
            self.group = group
        acceleration = env.sim.data.sensordata[:, self.address:self.address + 3]
        # 静置的比力约为 1g。只收取超出该基准的平方费用，使短时大冲击更显著。
        excess = (torch.linalg.vector_norm(acceleration, dim=-1) / self.gravity - 1.).clamp_min(0.)
        active = env.prone_guidance.active & (self.age >= self.grace_substeps)
        rate = excess.square() * active
        self.period.add_(rate * env.physics_dt)
        self.age.add_(1)
        return rate


def prone_trunk_impact_rate(env):
    """返回控制步平均费用率，让奖励管理器的 dt 缩放恢复子步积分。"""
    return env.prone_trunk_impact.period / env.step_dt


class ProneTrunkImpactEarly(ProneTrunkImpact):
    """把早期实验的重置宽限缩到 40 ms，覆盖较早的落地冲击。"""

    grace_seconds = .04

    def __init__(self, cfg, env):
        """将宽限秒数换算成完整物理子步，避免向下截断导致提前计费。"""
        super().__init__(cfg, env)
        self.grace_substeps = math.ceil(self.grace_seconds / env.physics_dt - 1.e-9)


class ProneTrunkImpactResponsive(ProneTrunkImpactEarly):
    """默认配方采用 20 ms 宽限，在更早的恢复瞬间开始测量。"""

    grace_seconds = .02


class ProneRecoveryScope(ManagerTermBase):
    """仅给正俯卧开局打开窗口，首次站稳后保持关闭直到下次重置。"""

    def __init__(self, cfg, env):
        """保存编译后的根位姿索引，让重置时可以直接读取已写入的 qpos。"""
        del cfg
        super().__init__(env)
        self.root_qaddr = env.scene["robot"].indexing.free_joint_q_adr
        self.active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env.prone_guidance = self

    def reset(self, env_ids=None):
        """根据刚写入的根姿态锁定回合起点，避免读取上回合的派生观测。"""
        ids = slice(None) if env_ids is None else env_ids
        quaternion = self._env.sim.data.qpos[ids][:, self.root_qaddr][:, 3:7]
        self.active[ids] = initial_prone(quaternion)

    def __call__(self, env):
        """复用头部保护的站稳确认信号，关闭后续的俯卧费用。"""
        self.active &= ~env.landing_quality.phase.armed
        return self.active.float()


def configure_prone_impact(env):
    """在已装好头部保护的历史基线上安装俯卧费用与地面投影。

    装配前核对奖励、课程和重置入口，避免误用于不同任务或重复挂载。
    状态窗口按控制步管理，IMU 采样则在每个物理子步进行。
    """
    if (len(env.rewards) != 21 or len(env.curriculum) != 15
            or env.events["set_ground_state"].func is not set_random_ground_state
            or "head_protection_samples" not in env.metrics
            or any(name in env.rewards or name in env.metrics
                   for name in ("prone_recovery_scope", "prone_trunk_impact",
                                "prone_trunk_impact_samples"))):
        raise ValueError("The recorded Stand recipe does not match the required baseline")
    env.events["set_ground_state"].func = GroundedReset
    env.metrics["prone_recovery_scope"] = MetricsTermCfg(func=ProneRecoveryScope)
    env.metrics["prone_trunk_impact_samples"] = MetricsTermCfg(
        func=ProneTrunkImpactResponsive, per_substep=True)
    env.rewards["prone_trunk_impact"] = RewardTermCfg(func=prone_trunk_impact_rate, weight=-10.)
    return env
