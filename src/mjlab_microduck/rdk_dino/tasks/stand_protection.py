"""按物理子步计量头部触地，并用站稳和摔倒状态限定费用窗口。

StandUp 复用落地计量的积分、峰值和正脸分类。摔倒窗口由 FallWindow
维护，覆盖从确认摔倒到触地后的初始承重阶段。各环境独立计时和重置。
"""

import math
import torch
from mjlab.managers import MetricsTermCfg, RewardTermCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab_microduck.rdk_dino.robot.rdk_dino_contact import (
    BACK_HORN_GEOMS, GROUND_CONTACT_GEOMS, HAND_CONTACT_GEOMS, HEAD_GROUND_GEOMS, TRUNK_SHELL_GEOMS,
)

HEAD_GEOMS = HEAD_GROUND_GEOMS
CONTACT_SLOTS = 8
# 秒制阈值直接用于物理子步积分。连续离地 40 ms 才把后续接触视为新的一次落地。
CLEAR_TIME_S = .04
PEAK_EXPOSURE_S = .02
TOUCH_EXPOSURE_S = .1
STANDING_CONFIRM_S = .1
SETTLED_CONFIRM_S = .1
BODY_ROLES = ('trunk_base', 'left_hip_roll', 'right_hip_roll', 'left_knee', 'right_knee')


def frontal_fraction(local_normal):
    """把头部局部外法线转换为正脸接触比例，用于首次触地费用。

    局部 +X 指向正脸，+Z 指向头顶，±Y 指向两侧。比较 +X 分量与
    其他轴的最大绝对分量，在斜角附近连续混合，减少接触点跳动造成的分类抖动。
    """
    other = local_normal[..., 1:].abs().amax(dim=-1)
    return ((local_normal[..., 0] - other + .15) / .3).clamp(0., 1.)


class LandingQuality(ManagerTermBase):
    """汇总已求解的接触子步，保留短促峰值及每回合诊断指标。"""

    def __init__(self, cfg, env):
        """缓存头部坐标系和整机刚体索引，以各世界的实际重量归一化冲击。"""
        super().__init__(env)
        self._head = env.scene['robot'].find_bodies('head_roll')[0][0]
        self._bodies = env.scene['robot'].indexing.body_ids
        self._gravity = abs(float(env.sim.mj_model.opt.gravity[2]))
        if self._gravity <= 0.:
            raise ValueError('Head landing sensing requires vertical gravity')
        sensor = env.scene['landing_head_contact'] if 'landing_head_contact' in env.scene.sensors else None
        self._contact_slots = int(getattr(getattr(sensor, 'cfg', None), 'num_slots', CONTACT_SLOTS))
        self._step = None
        self._armed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._touching = torch.zeros_like(self._armed)
        self._clear_s = torch.zeros(env.num_envs, device=env.device)
        self._peak_rate = torch.zeros_like(self._clear_s)
        self._head_period = torch.zeros_like(self._clear_s)
        self._flight_period = torch.zeros_like(self._clear_s)
        self._previous_path = torch.zeros_like(self._clear_s)
        self._previous_air_s = torch.zeros_like(self._clear_s)
        self._flight_closed = torch.zeros_like(self._armed)
        self._bout_counts = torch.zeros_like(self._clear_s)
        self._totals = {name: torch.zeros_like(self._clear_s) for name in (
            'head_cost_s', 'flight_cost_m', 'frontal_impulse_ns', 'frontal_peak_n',
            'first_touches', 'frontal_first_touches', 'sensor_overflow', 'flight_ground_ends',
            'head_impulse_ns', 'head_peak_n')}
        env.landing_quality = self

    def reset(self, env_ids=None):
        """只清空重置行的接触记忆、控制步积分和回合统计。"""
        ids = slice(None) if env_ids is None else env_ids
        for value in (self._armed, self._touching, self._clear_s, self._peak_rate,
                      self._head_period, self._flight_period, self._previous_path,
                      self._previous_air_s, self._flight_closed, self._bout_counts,
                      *self._totals.values()):
            value[ids] = 0

    def observe(self, forces, local_normals, body_weight, airborne_path, airborne_s,
                valid, dt, step, overflow=None, grounded=None, bouts=None,
                all_head_impacts=False):
        """把接触力、正脸比例及有效窗口换算成单个子步的费用。

        GPU 训练和 CPU 回放复用同一张量接口。控制步积分每步清零，
        峰值和冲量等回合统计则保留到对应环境重置。
        """
        if self._step != step:
            self._head_period.zero_()
            self._flight_period.zero_()
            self._step = step
        fractions = frontal_fraction(local_normals)
        total = forces.sum(-1)
        frontal = (forces * fractions).sum(-1)
        touching = (total > .5) & valid
        first = touching & ~self._touching & self._armed
        share = frontal / total.clamp_min(1e-6)
        # StandUp 用全部头部法向力的合计值，从 2 倍体重开始按平方计冲击。
        # 峰值超额只计本次落地中的正增量。首触项另按正脸法向力占比收费。
        impact_force = total if all_head_impacts else frontal
        rate = (impact_force / (2. * body_weight) - 1.).clamp_min(0.).square()
        rate *= self._armed & valid
        cost = (rate * dt + (rate - self._peak_rate).clamp_min(0.) * PEAK_EXPOSURE_S
                + first * share * TOUCH_EXPOSURE_S)
        self._peak_rate = torch.maximum(self._peak_rate, rate)
        self._clear_s = torch.where(~touching & valid, self._clear_s + dt, 0.)
        clear = self._clear_s >= CLEAR_TIME_S - 1e-6
        self._armed |= clear
        self._peak_rate[clear] = 0.
        # 短时弹跳仍属于同一次落地，避免重复收取首触和峰值增量费用。
        self._touching = touching | (self._touching & ~clear)
        path_delta = (airborne_path - self._previous_path).clamp_min(0.) * valid
        time_delta = (airborne_s - self._previous_air_s).clamp_min(0.) * valid
        self._previous_path.copy_(airborne_path)
        self._previous_air_s.copy_(airborne_s)
        flight = path_delta + .05 * time_delta
        if grounded is not None:
            if bouts is None:
                raise ValueError('Flight phase boundaries require the push bout count')
            self._flight_closed &= ~(bouts > self._bout_counts)
            self._bout_counts.copy_(bouts)
            # 保留当次落地的滞空费用，之后交由原恢复指标处理，下一次推扰再开始累计。
            flight *= ~self._flight_closed
            ended = grounded & valid & (bouts > 0.) & ~self._flight_closed
            self._totals['flight_ground_ends'] += ended
            self._flight_closed |= ended
        self._head_period += cost
        self._flight_period += flight
        self._totals['head_cost_s'] += cost
        self._totals['flight_cost_m'] += flight
        self._totals['frontal_impulse_ns'] += frontal * valid * dt
        self._totals['frontal_peak_n'] = torch.maximum(
            self._totals['frontal_peak_n'], frontal * valid)
        self._totals['head_impulse_ns'] += total * valid * dt
        self._totals['head_peak_n'] = torch.maximum(self._totals['head_peak_n'], total * valid)
        self._totals['first_touches'] += first
        self._totals['frontal_first_touches'] += first * share
        if overflow is not None:
            self._totals['sensor_overflow'] += overflow * valid
        return frontal

    def __call__(self, env, end_flight_on_ground=False, nominal_height=None,
                 all_head_impacts=False):
        """通用落地计量可接平衡任务的滞空数据，并在指定条件下截断费用。"""
        contact = env.scene['landing_head_contact'].data
        # maxforce 保留接触坐标系，首分量是法向力。世界法线另行转入头部局部系。
        forces = contact.force[..., 0].abs()
        quaternion = env.scene['robot'].data.body_link_quat_w[:, self._head]
        quaternion = quaternion[:, None].expand(-1, forces.shape[1], -1)
        normals = quat_apply_inverse(quaternion, contact.normal)
        weight = env.sim.model.body_mass[:, self._bodies].sum(-1) * self._gravity
        overflow = (contact.found > self._contact_slots).any(dim=-1)
        grounded, bouts = None, None
        if end_flight_on_ground:
            if nominal_height is None:
                raise ValueError('Flight phase boundaries require the standing height')
            data = env.scene['robot'].data
            feet = env.scene['feet_ground_contact'].data.force[..., 2].abs().sum(-1)
            body = env.scene['recovery_body_ground_contact'].data.force[..., 2].abs().sum(-1)
            target = nominal_height + env.command_manager.get_command('body_pose')[:, 2].clamp(max=0.)
            low = data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2] < target - .025
            fallen = (-data.projected_gravity_b[:, 2] < .5) | low
            grounded = (fallen & (body > .5) & (body > .1 * (feet + body))
                        & env.balance_travel.metric('unfinished').bool())
            bouts = env.balance_travel.metric('bouts')
        return self.observe(forces, normals, weight,
            env.balance_travel.metric('airborne_path_m'),
            env.balance_travel.metric('airborne_s'), env.episode_length_buf > 0,
            env.physics_dt, env.common_step_counter, overflow, grounded, bouts, all_head_impacts)

    def cost(self, name, step_dt):
        """将累计量换成每控制步的平均率，供乘以 dt 的奖励管理器使用。"""
        period = self._head_period if name == 'head' else self._flight_period
        return period / step_dt

    def metric(self, name):
        """提供回合累计指标的当前值，便于日志保留终值。"""
        return self._totals[name]


def landing_cost(env, name):
    """把子步采样的平均率接到控制步奖励，复用同一份积分缓冲。"""
    return env.landing_quality.cost(name, env.step_dt)


def landing_metric(env, name):
    """独立提供诊断量，便于区分费用权重和实际冲击的变化。"""
    return env.landing_quality.metric(name)


class FallWindow:
    """确认站稳后待命，摔倒时打开计费，恢复、站回或落定后关窗。"""

    def __init__(self, count, device):
        """将计时、待命和计费标志分开，允许每个世界独立进入下一次摔倒。"""
        zero = torch.zeros(count, device=device)
        self.standing_s = zero.clone()
        self.settled_s = zero.clone()
        self.lowest_upright = torch.ones_like(zero)
        self.previous_upright = torch.ones_like(zero)
        self.armed = zero.bool()
        self.active = zero.bool()
        self.previous_grounded = zero.bool()
        self.falls = zero.clone()
        self.active_s = zero.clone()
        self.recovery_ends = zero.clone()

    def reset(self, ids=None):
        """新回合必须重新确认站稳，避免把倒地起姿计为站后摔倒。"""
        ids = slice(None) if ids is None else ids
        for value in (self.standing_s, self.settled_s, self.armed, self.active,
                      self.previous_grounded, self.falls, self.active_s, self.recovery_ends):
            value[ids] = 0
        self.lowest_upright[ids] = self.previous_upright[ids] = 1.

    def observe(self, height, upright, vertical_speed, angular_speed, feet_force,
                body_contact, head_force, target_height, valid, dt):
        """返回本子步计费掩码和新摔倒掩码，供冲击积分器更新。"""
        grounded = body_contact | (head_force > .5)
        # 连续 100 ms 由双脚支撑，且头、身体均离地。高度、倾角和速度阈值
        # 把短暂掠过直立状态与稳定站立区分开。
        standing = ((feet_force > .5).all(-1) & ~grounded & valid
            & (upright >= math.cos(math.radians(20.)))
            & (height >= target_height - .015) & (vertical_speed.abs() <= .1))
        self.standing_s = torch.where(standing, self.standing_s + dt, 0.)
        ready = self.standing_s >= STANDING_CONFIRM_S - 1e-6
        self.armed |= ready & ~self.active
        # 待命后，以明显倾倒且姿态继续恶化或正在下落，或躯干过低且下坠，确认真实摔倒。
        tipping = ((upright < math.cos(math.radians(35.)))
                   & ((upright < self.previous_upright - .0005) | (vertical_speed < -.03)))
        dropping = (height < target_height - .02) & (vertical_speed < -.1)
        entering = self.armed & ~self.active & valid & (tipping | dropping)
        self.active |= entering
        self.armed &= ~entering
        self.lowest_upright = torch.where(entering, upright,
            torch.minimum(self.lowest_upright, upright))
        self.falls += entering
        # 连续两个子步都有非足部接触才接受向上或回正为恢复进展，让首次撞击的
        # 瞬时反弹仍计费。关窗后再次进入必须先重新确认站稳。
        recovering = (self.previous_grounded & grounded & ~entering
            & ((vertical_speed > .02) | (upright > self.lowest_upright + .03)))
        # 持续落定 100 ms 也结束窗口，后续地面动作交回给基础起身奖励。
        settled = grounded & (vertical_speed.abs() <= .05) & (angular_speed <= 1.)
        self.settled_s = torch.where(self.active & settled, self.settled_s + dt, 0.)
        ending = self.active & (recovering | ready
            | (self.settled_s >= SETTLED_CONFIRM_S - 1e-6))
        mask = self.active & valid & ~recovering
        self.recovery_ends += ending
        self.active_s += mask * dt
        self.active &= ~ending
        self.armed &= ~ending
        self.standing_s[ending] = 0.
        self.previous_grounded.copy_(grounded & valid)
        self.previous_upright.copy_(upright)
        return mask, entering


class HeadProtection(LandingQuality):
    """在 StandUp 的摔倒窗口内单独统计头部触地与载荷峰值。"""

    def __init__(self, cfg, env):
        """复用基础子步积分器，以零滞空量和专用状态机接入 StandUp。"""
        super().__init__(cfg, env)
        self._zero = torch.zeros_like(self._clear_s)
        self._sensor = env.scene['landing_head_contact']
        self._body_sensor = env.scene['fall_body_presence']
        self.phase = FallWindow(env.num_envs, env.device)

    def reset(self, env_ids=None):
        """对同一批复位行清空冲击积分和摔倒窗口，保持两者同步。"""
        super().reset(env_ids)
        self.phase.reset(env_ids)

    def __call__(self, env):
        """在求解后读取头地接触，再按新摔倒信号初始化该次落地的计费状态。"""
        contact = self._sensor.data
        forces = contact.force[..., 0].abs()
        quaternion = env.scene['robot'].data.body_link_quat_w[:, self._head]
        normals = quat_apply_inverse(
            quaternion[:, None].expand(-1, forces.shape[1], -1), contact.normal)
        weight = env.sim.model.body_mass[:, self._bodies].sum(-1) * self._gravity
        valid = env.episode_length_buf > 0
        robot = env.scene['robot']
        pose = env.sim.data.qpos[:, robot.indexing.free_joint_q_adr]
        velocity = env.sim.data.qvel[:, robot.indexing.free_joint_v_adr]
        upright = 1. - 2. * pose[:, 4:6].square().sum(-1)
        height = pose[:, 2] - env.scene.env_origins[:, 2]
        # 判定基准跟随负的高度命令，允许按指令下蹲。向上伸展命令沿用标称高度判据。
        target = env.cfg.rewards['height_stand'].params['target_height']
        target += env.command_manager.get_command('body_pose')[:, 2].clamp(max=0.)
        mask, entering = self.phase.observe(height, upright, velocity[:, 2],
            velocity[:, 3:6].norm(dim=-1),
            env.scene['feet_ground_contact'].data.force[..., 2].abs(),
            (self._body_sensor.data.found > 0).any(-1), forces.sum(-1),
            target, valid, env.physics_dt)
        # 摔倒窗口是一次新的计费机会。立刻待命以覆盖进入窗口同一子步的触地。
        self._touching[entering] = False
        self._clear_s[entering] = self._peak_rate[entering] = 0.
        self._armed |= entering
        return self.observe(forces, normals, weight, self._zero, self._zero,
            mask, env.physics_dt, env.common_step_counter,
            overflow=(contact.found > self._contact_slots).any(dim=-1),
            all_head_impacts=True)

    def metric(self, name):
        """用统一入口输出摔倒次数、窗口时长及基础冲击统计。"""
        if name in ('falls', 'active_s', 'recovery_ends'):
            return getattr(self.phase, name)
        return super().metric(name)


def configure_head_protection(cfg, *, contact_slots=CONTACT_SLOTS):
    """一次挂载摔倒保护需要的传感器、子步采样和单项费用。

    头部接触保留法向力和法线方向，躯干接触只需判断是否存在。后仰时
    外壳可先于头部承重，因此把外壳也加入躯干判定。权重课程由环境工厂接管。
    """
    if contact_slots < 1:
        raise ValueError('Head contact sensor requires at least one slot')
    if any(sensor.name == 'landing_head_contact' for sensor in cfg.scene.sensors):
        raise ValueError('Head protection must be configured exactly once')
    # 手部固定在躯干上，手先撑地也应计入头部落地保护的首次支撑。
    body_geoms = (*[GROUND_CONTACT_GEOMS[name] for name in BODY_ROLES],
                  *TRUNK_SHELL_GEOMS, *HAND_CONTACT_GEOMS, *BACK_HORN_GEOMS)
    cfg.scene.sensors += (ContactSensorCfg(
        name='landing_head_contact',
        primary=ContactMatch(mode='geom', pattern=HEAD_GEOMS, entity='robot'),
        secondary=ContactMatch(mode='body', pattern='terrain'),
        fields=('found', 'force', 'normal'), reduce='maxforce', num_slots=int(contact_slots)),
        ContactSensorCfg(name='fall_body_presence',
            primary=ContactMatch(mode='geom', pattern=body_geoms, entity='robot'),
            secondary=ContactMatch(mode='body', pattern='terrain'),
            fields=('found',), num_slots=1))
    # 采样频率以物理步为准，训练日志读取积分与回合终值，保留控制步之间的载荷峰值。
    cfg.metrics['head_protection_samples'] = MetricsTermCfg(
        func=HeadProtection, per_substep=True)
    for name in ('head_cost_s', 'head_impulse_ns', 'head_peak_n',
                 'frontal_impulse_ns', 'frontal_peak_n', 'first_touches',
                 'frontal_first_touches', 'sensor_overflow', 'falls', 'active_s', 'recovery_ends'):
        cfg.metrics['head_protection_' + name] = MetricsTermCfg(
            func=landing_metric, reduce='last', params=dict(name=name))
    cfg.rewards['head_impact_and_frontal_first_touch'] = RewardTermCfg(
        func=landing_cost, weight=-3., params=dict(name='head'))
    return cfg
