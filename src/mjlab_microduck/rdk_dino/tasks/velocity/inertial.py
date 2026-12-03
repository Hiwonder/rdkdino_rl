"""Head and stop objectives from the deployed walking recipe."""

from dataclasses import dataclass
import math

import numpy as np
import torch
from mjlab.managers import RewardTermCfg, SceneEntityCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.utils.lab_api.math import quat_conjugate, quat_from_angle_axis, quat_mul

from ..velstand_terms import (
    BalancedHeadCommand, BalancedHeadCommandCfg, HEAD_JOINTS,
    configure_head_coverage, head_joints, tilt_gate,
)
from .tracking import HeadingRateMeasurement, head_pose_error


SINGLE_AXIS_FRACTION = .2
AVERAGING_TIME_S = .5


class SingleAxisHeadCommand(BalancedHeadCommand):
    """Add ordinary one-axis requests while retaining the original ranges."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        active = self._command[env_ids].ne(0.).any(dim=1)
        selected = env_ids[active & (torch.rand(len(env_ids), device=self.device)
                                    < SINGLE_AXIS_FRACTION)]
        axis = torch.randint(0, self._command.shape[1], (len(selected),), device=self.device)
        mask = torch.nn.functional.one_hot(axis, num_classes=self._command.shape[1])
        self._command[selected] *= mask


@dataclass(kw_only=True)
class SingleAxisHeadCommandCfg(BalancedHeadCommandCfg):
    def build(self, env):
        # Run the original validation before constructing the extended sampler.
        super().build(env)
        return SingleAxisHeadCommand(self, env)


def commanded_head_pitch(joints):
    """Head forward-axis pitch for the commanded joints and an upright torso."""
    neck, pitch, yaw = joints[..., 0], joints[..., 1], joints[..., 2]
    return torch.asin((torch.sin(pitch - neck) * torch.cos(yaw)).clamp(-1., 1.))


def world_head_pitch(quat):
    """Pitch of a body quaternion's forward axis, independent of world yaw."""
    w, x, y, z = quat.unbind(-1)
    return torch.asin((2. * (w * y - x * z)).clamp(-1., 1.))


def verify_head_chain(model):
    """Fail if the public head chain no longer matches the reference kinematics."""
    axes = ((0., -1., 0.), (0., 1., 0.), (0., 0., 1.), (-1., 0., 0.))
    bodies = ('head_pitch', 'neck_pitch', 'head_yaw', 'head_roll')
    parents = ('trunk_base', 'head_pitch', 'neck_pitch', 'head_yaw')
    for joint, body, parent, axis in zip(HEAD_JOINTS, bodies, parents, axes, strict=True):
        jid = model.joint('robot/' + joint).id
        bid = model.body('robot/' + body).id
        pid = model.body('robot/' + parent).id
        if (int(model.jnt_bodyid[jid]) != bid or int(model.body_parentid[bid]) != pid
                or not np.allclose(model.jnt_axis[jid], axis, atol=1.e-8, rtol=0)
                or not np.allclose(model.body_quat[bid], (1., 0., 0., 0.), atol=1.e-8, rtol=0)
                or not np.isclose(model.qpos0[model.jnt_qposadr[jid]], 0., atol=1.e-8, rtol=0)):
            raise ValueError('Current head kinematics differ from the world-pitch reference')


def smooth_excess(bias, free_rad, smooth_rad):
    """Continuous, zero-slope onset and approximately linear large errors."""
    excess = (bias - free_rad).clamp_min(0.)
    return excess.square() / (excess + smooth_rad)


def smooth_ramp(age, start, end):
    fraction = ((age - start) / (end - start)).clamp(0., 1.)
    return fraction.square() * (3. - 2. * fraction)


def neck_command_error(env, command_name, asset_cfg=SceneEntityCfg('robot')):
    """Price the measured neck error without changing the commanded angle."""
    return head_pose_error(env, command_name, asset_cfg)[:, 0].abs()


class WalkingHeadPitchBand(ManagerTermBase):
    """Keep walking head pitch in its command-aware band."""

    def __init__(self, cfg, env):
        super().__init__(env)
        robot = env.scene[cfg.params['asset_cfg'].name]
        self._joints = head_joints(robot)
        ids, names = robot.find_bodies('^head_roll$')
        if names != ['head_roll']:
            raise ValueError('Walking head guidance requires the public head body')
        self._head = ids[0]
        verify_head_chain(env.sim.mj_model)
        self._bias = torch.zeros(env.num_envs, device=env.device)
        self._neutral = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._bias[ids] = 0.
        self._neutral[ids] = False

    def __call__(self, env, command_name, velocity_command_name, free_rad, smooth_rad,
                 tau_s, gate_tilt_full_deg, gate_tilt_zero_deg, asset_cfg=SceneEntityCfg('robot')):
        if free_rad < 0. or smooth_rad <= 0. or tau_s <= 0. or gate_tilt_full_deg >= gate_tilt_zero_deg:
            raise ValueError('Invalid walking head guidance parameters')
        robot = env.scene[asset_cfg.name]
        command = env.command_manager.get_command(command_name)
        desired = robot.data.default_joint_pos[:, self._joints] + command
        limits = robot.data.joint_pos_limits[:, self._joints]
        feasible = torch.maximum(torch.minimum(desired, limits[..., 1]), limits[..., 0])
        neutral = command.eq(0.).all(dim=1)
        # A user-requested head pose keeps the original command-aware target.
        reference = commanded_head_pitch(feasible)
        reference = torch.where(neutral, torch.zeros_like(reference), reference)
        changed = neutral != self._neutral
        self._bias = torch.where(changed, torch.zeros_like(self._bias), self._bias)
        self._neutral.copy_(neutral)
        actual = world_head_pitch(robot.data.body_link_quat_w[:, self._head])
        moving = env.command_manager.get_command(velocity_command_name).ne(0.).any(dim=1)
        gate = tilt_gate(env, asset_cfg, gate_tilt_full_deg, gate_tilt_zero_deg) * moving
        alpha = min(1., float(env.step_dt) / tau_s)
        self._bias = (1. - alpha) * self._bias + alpha * (actual - reference) * gate
        down = smooth_excess(self._bias, free_rad, smooth_rad)
        # A linear soft cost keeps a correction signal close to horizontal;
        # a quadratic onset can be outweighed by the existing HOME bias.
        up = (-self._bias).clamp_min(0.) * neutral
        return (down + up) * gate


class HeadAwareReleaseSettling(ManagerTermBase):
    """Price torso angular motion after release and settled head requests."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self._was_moving = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._released = torch.zeros_like(self._was_moving)
        self._age = torch.zeros(env.num_envs, device=env.device)
        self._heading = HeadingRateMeasurement(env)
        self._head_previous = torch.zeros(env.num_envs, 4, device=env.device)
        self._head_age = torch.zeros(env.num_envs, device=env.device)
        self._head_seen = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._was_moving[ids] = False
        self._released[ids] = False
        self._age[ids] = 0.
        self._heading.reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._head_previous[ids] = 0.
        self._head_age[ids] = 0.
        self._head_seen[ids] = False

    def __call__(self, env, command_name, head_command_name, ramp_start_s, ramp_end_s,
                 gate_tilt_full_deg, gate_tilt_zero_deg, asset_cfg=SceneEntityCfg('robot')):
        if not 0. <= ramp_start_s < ramp_end_s or gate_tilt_full_deg >= gate_tilt_zero_deg:
            raise ValueError('Invalid stop-settling phase parameters')
        target = env.command_manager.get_term(command_name).target_command
        command = env.command_manager.get_command(command_name)
        moving = target.ne(0.).any(dim=1)
        first = self._was_moving & ~moving
        active = ~moving & (self._released | first)
        self._age = torch.where(first, 0., torch.where(active, self._age + float(env.step_dt), 0.))
        self._released.copy_(active)
        self._was_moving.copy_(moving)
        fraction = ((self._age - ramp_start_s) / (ramp_end_s - ramp_start_s)).clamp(0., 1.)
        ramp = fraction.square() * (3. - 2. * fraction)
        robot = env.scene[asset_cfg.name]
        angular = robot.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :].squeeze(1)
        heading_rate = self._heading.measure(robot.data.heading_w)
        residual_yaw = heading_rate - command[:, 2]
        head = env.command_manager.get_command(head_command_name)
        changed = ~self._head_seen | head.ne(self._head_previous).any(dim=1)
        self._head_age = torch.where(changed, 0., self._head_age + float(env.step_dt))
        self._head_previous.copy_(head)
        self._head_seen[:] = True
        # A changing head request can require compensating body motion.  Reuse
        # the existing settling ramp before charging a settled nonzero request.
        head_fraction = ((self._head_age-ramp_start_s) / (ramp_end_s-ramp_start_s)).clamp(0., 1.)
        head_ramp = head_fraction.square() * (3. - 2. * head_fraction)
        head_gate = torch.where(head.eq(0.).all(dim=1), torch.ones_like(head_ramp), head_ramp)
        gate = active * head_gate * tilt_gate(env, asset_cfg, gate_tilt_full_deg, gate_tilt_zero_deg)
        return (angular[:, :2].square().sum(dim=1) + residual_yaw.square()) * ramp * gate


class WalkingHeadWorldStability(ManagerTermBase):
    """Price head motion in space while allowing intentional head and body turns."""

    def __init__(self, cfg, env):
        super().__init__(env)
        params = cfg.params
        if (params['yaw_time_constant_s'] <= 0. or params['scale_rad_s'] <= 0.
                or not 0. <= params['settle_start_s'] < params['settle_end_s']
                or params['tracking_width_rad'] <= 0.):
            raise ValueError('Invalid walking head stabilization parameters')
        self.alpha = 1. - math.exp(-float(env.step_dt) / params['yaw_time_constant_s'])
        self.yaw = torch.zeros(env.num_envs, device=env.device)
        self.head = torch.zeros(env.num_envs, 4, device=env.device)
        self.target_yaw = torch.zeros(env.num_envs, device=env.device)
        self.age = torch.zeros(env.num_envs, device=env.device)
        self.seen = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.yaw[ids] = 0.
        self.head[ids] = 0.
        self.target_yaw[ids] = 0.
        self.age[ids] = 0.
        self.seen[ids] = False

    def __call__(self, env, command_name, head_command_name, yaw_time_constant_s,
                 scale_rad_s, settle_start_s, settle_end_s, tracking_width_rad,
                 gate_tilt_full_deg, gate_tilt_zero_deg, asset_cfg=SceneEntityCfg('robot')):
        del yaw_time_constant_s
        robot = env.scene[asset_cfg.name]
        head = env.command_manager.get_command(head_command_name)
        target = env.command_manager.get_term(command_name).target_command
        changed = (~self.seen | head.ne(self.head).any(dim=1)
                   | target[:, 2].ne(self.target_yaw))
        self.head.copy_(head)
        self.target_yaw.copy_(target[:, 2])
        self.seen[:] = True
        self.age = torch.where(changed, 0., self.age + float(env.step_dt))

        body_yaw = robot.data.root_link_ang_vel_w[:, 2]
        self.yaw += self.alpha * (body_yaw - self.yaw)
        head_rate = robot.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :].squeeze(1)
        reference = torch.stack((torch.zeros_like(self.yaw), torch.zeros_like(self.yaw), self.yaw), dim=1)
        error = (head_rate - reference).square().sum(dim=1) / scale_rad_s ** 2

        fraction = ((self.age - settle_start_s) / (settle_end_s - settle_start_s)).clamp(0., 1.)
        settled = fraction.square() * (3. - 2. * fraction)
        tracking = head_pose_error(env, head_command_name).abs().amax(dim=1) <= tracking_width_rad
        moving = target.ne(0.).any(dim=1)
        upright = tilt_gate(env, asset_cfg, gate_tilt_full_deg, gate_tilt_zero_deg)
        return error * settled * tracking * moving * upright


class CommandedLinearProgress(ManagerTermBase):
    """Give modest direction-following credit independent of turn error."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self._alpha = 1. - math.exp(-float(env.step_dt) / AVERAGING_TIME_S)
        self._velocity = torch.zeros(env.num_envs, 2, device=env.device)
        self._reference = torch.zeros_like(self._velocity)
        self._initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._velocity[ids] = 0.
        self._reference[ids] = 0.
        self._initialized[ids] = False

    def __call__(self, env, command_name, asset_cfg=SceneEntityCfg('robot')):
        robot = env.scene[asset_cfg.name]
        command = env.command_manager.get_command(command_name)[:, :2]
        target = env.command_manager.get_term(command_name).target_command[:, :2]
        self._velocity += self._alpha * (robot.data.root_link_lin_vel_b[:, :2] - self._velocity)
        self._reference.copy_(torch.where(self._initialized[:, None], self._reference, command))
        self._initialized[:] = True
        self._reference += self._alpha * (command - self._reference)
        speed = self._reference.norm(dim=1)
        direction = self._reference / speed.clamp_min(1.e-6)[:, None]
        projected = (self._velocity * direction).sum(dim=1)
        progress = (projected / speed.clamp_min(.05)).clamp(0., 1.)
        significant = self._reference.abs() >= .05
        coverage = (self._velocity * self._reference.sign()
                    / self._reference.abs().clamp_min(.05)).clamp(0., 1.)
        progress = torch.where(significant.all(dim=1), coverage.amin(dim=1), progress)
        cross = self._velocity - projected[:, None] * direction
        lateral_quality = torch.exp(-cross.square().sum(dim=1) / .04)
        upright = (-robot.data.projected_gravity_b[:, 2]).clamp(0., 1.)
        # The requested stop is authoritative even while the command EMA decays.
        requested_translation = target.ne(0.).any(dim=1)
        return progress * lateral_quality * upright * requested_translation


class StopPhysicalMotion(ManagerTermBase):
    """Price stop acceleration and unnecessary fast leg motion, without clipping."""

    def __init__(self, cfg, env):
        super().__init__(env)
        model = env.sim.mj_model
        self._sensor_address = int(model.sensor_adr[model.sensor('robot/imu_accel').id])
        self._site = model.site('robot/imu').id
        self._gravity = torch.tensor(model.opt.gravity.copy(), device=env.device, dtype=torch.float32)
        if not math.isclose(float(self._gravity.norm()), 9.81, rel_tol=0., abs_tol=.01):
            raise ValueError('The public IMU gravity differs from the reviewed stop objective')
        self._was_moving = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._released = torch.zeros_like(self._was_moving)
        self._age = torch.zeros(env.num_envs, device=env.device)
        self._head = torch.zeros(env.num_envs, 4, device=env.device)
        self._head_age = torch.zeros_like(self._age)
        self._head_seen = torch.zeros_like(self._was_moving)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._was_moving[ids] = False
        self._released[ids] = False
        self._age[ids] = 0.
        self._head[ids] = 0.
        self._head_age[ids] = 0.
        self._head_seen[ids] = False

    def __call__(self, env, command_name, head_command_name, asset_cfg):
        command = env.command_manager.get_term(command_name).target_command
        moving = command.ne(0.).any(dim=1)
        first = self._was_moving & ~moving
        active = ~moving & (self._released | first)
        self._age = torch.where(first, 0., torch.where(active, self._age + float(env.step_dt), 0.))
        self._released.copy_(active)
        self._was_moving.copy_(moving)

        head = env.command_manager.get_command(head_command_name)
        changed = ~self._head_seen | head.ne(self._head).any(dim=1)
        self._head_age = torch.where(changed, 0., self._head_age + float(env.step_dt))
        self._head.copy_(head)
        self._head_seen[:] = True
        head_gate = torch.where(head.eq(0.).all(dim=1), torch.ones_like(self._age),
                                smooth_ramp(self._head_age, .2, .5))
        phase = smooth_ramp(self._age, .02, .1) * active * head_gate

        data = env.scene[asset_cfg.name].data
        simulation = env.sim.data
        specific = simulation.sensordata[:, self._sensor_address:self._sensor_address + 3]
        rotation = simulation.site_xmat[:, self._site].reshape(env.num_envs, 3, 3)
        linear = torch.bmm(rotation, specific.unsqueeze(-1)).squeeze(-1) + self._gravity
        acceleration = linear.square().sum(dim=1) / (9.81 ** 2)
        leg_speed = data.joint_vel[:, asset_cfg.joint_ids].square().mean(dim=1) / (2. ** 2)
        # Keep necessary quick balance corrections inexpensive while the torso
        # is already rotating rapidly. No motor target or action is limited.
        balance = torch.exp(-data.root_link_ang_vel_b[:, :2].square().sum(dim=1) / (1.5 ** 2))
        upright = tilt_gate(env, asset_cfg, 20., 40.)
        return (acceleration + .25 * leg_speed * balance) * phase * upright


class WalkingHeadTargetStability(ManagerTermBase):
    """Softly discourage rapid world-frame target oscillation, not head compensation."""

    def __init__(self, cfg, env):
        super().__init__(env)
        robot = env.scene[cfg.params['asset_cfg'].name]
        verify_head_chain(env.sim.mj_model)
        self._joints = head_joints(robot)
        names = env.action_manager.get_term('joint_pos').target_names
        if len(names) != 14 or any(names.count(name) != 1 for name in HEAD_JOINTS):
            raise ValueError('Walking head target requires the current fourteen-axis action order')
        self._actions = [names.index(name) for name in HEAD_JOINTS]
        self._previous = torch.zeros(env.num_envs, 4, device=env.device)
        self._previous[:, 0] = 1.
        self._rate = torch.zeros(env.num_envs, 3, device=env.device)
        self._yaw = torch.zeros(env.num_envs, device=env.device)
        self._head = torch.zeros(env.num_envs, 4, device=env.device)
        self._target_yaw = torch.zeros(env.num_envs, device=env.device)
        self._age = torch.zeros(env.num_envs, device=env.device)
        self._seen = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._axis_x = torch.zeros(env.num_envs, 3, device=env.device)
        self._axis_y = torch.zeros_like(self._axis_x)
        self._axis_z = torch.zeros_like(self._axis_x)
        self._axis_x[:, 0] = self._axis_y[:, 1] = self._axis_z[:, 2] = 1.
        self._rate_alpha = 1. - math.exp(-float(env.step_dt) / .1)
        self._yaw_alpha = 1. - math.exp(-float(env.step_dt) / .3)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._previous[ids] = 0.
        self._previous[ids, 0] = 1.
        self._rate[ids] = 0.
        self._yaw[ids] = 0.
        self._head[ids] = 0.
        self._target_yaw[ids] = 0.
        self._age[ids] = 0.
        self._seen[ids] = False

    def __call__(self, env, command_name, head_command_name, asset_cfg):
        robot = env.scene[asset_cfg.name]
        head = env.command_manager.get_command(head_command_name)
        target = env.command_manager.get_term(command_name).target_command
        changed = ~self._seen | head.ne(self._head).any(dim=1) | target[:, 2].ne(self._target_yaw)
        self._age = torch.where(changed, 0., self._age + float(env.step_dt))
        self._head.copy_(head)
        self._target_yaw.copy_(target[:, 2])

        joints = robot.data.default_joint_pos[:, self._joints] + env.action_manager.action[:, self._actions]
        pitch = quat_from_angle_axis(joints[:, 1] - joints[:, 0], self._axis_y)
        yaw = quat_from_angle_axis(joints[:, 2], self._axis_z)
        roll = quat_from_angle_axis(-joints[:, 3], self._axis_x)
        world = quat_mul(robot.data.root_link_quat_w, quat_mul(quat_mul(pitch, yaw), roll))
        delta = quat_mul(world, quat_conjugate(self._previous))
        delta = torch.where(delta[:, :1] < 0., -delta, delta)
        norm = delta[:, 1:].norm(dim=1)
        angle = 2. * torch.atan2(norm, delta[:, 0].clamp_min(0.))
        rate = delta[:, 1:] * (angle / norm.clamp_min(1.e-8) / float(env.step_dt))[:, None]
        rate = torch.where(self._seen[:, None], rate, torch.zeros_like(rate))
        self._rate += self._rate_alpha * (rate - self._rate)
        self._previous.copy_(world)
        self._seen[:] = True
        self._yaw += self._yaw_alpha * (robot.data.root_link_ang_vel_w[:, 2] - self._yaw)
        reference = torch.stack((torch.zeros_like(self._yaw), torch.zeros_like(self._yaw), self._yaw), dim=1)
        cost = (self._rate - reference).square().sum(dim=1) / 4.
        tracking = head_pose_error(env, head_command_name).abs().amax(dim=1) <= .5
        return (cost * smooth_ramp(self._age, .2, .5) * tracking * target.ne(0.).any(dim=1)
                * tilt_gate(env, asset_cfg, 20., 40.))


def configure_inertial_rewards(env):
    """Apply the deployed walking-head, direction and release objectives."""
    configure_head_coverage(env)
    head = env.commands['head_pose']
    env.commands['head_pose'] = SingleAxisHeadCommandCfg(**vars(head))
    env.rewards['neck_command_error'] = RewardTermCfg(
        func=neck_command_error, weight=-.5, params=dict(command_name='head_pose'))
    env.rewards['walking_world_head_sag'] = RewardTermCfg(
        func=WalkingHeadPitchBand, weight=-2.,
        params=dict(command_name='head_pose', velocity_command_name='twist',
                    free_rad=math.radians(6.), smooth_rad=.1, tau_s=1.,
                    gate_tilt_full_deg=20., gate_tilt_zero_deg=40.,
                    asset_cfg=SceneEntityCfg('robot')))
    env.rewards['release_angular_settling'] = RewardTermCfg(
        func=HeadAwareReleaseSettling, weight=-.2,
        params=dict(command_name='twist', head_command_name='head_pose',
                    ramp_start_s=.2, ramp_end_s=.5, gate_tilt_full_deg=20.,
                    gate_tilt_zero_deg=40.,
                    asset_cfg=SceneEntityCfg('robot', body_names=('trunk_base',))))
    env.rewards['walking_head_motion'] = RewardTermCfg(
        func=WalkingHeadWorldStability, weight=-.1,
        params=dict(command_name='twist', head_command_name='head_pose',
                    yaw_time_constant_s=.3, scale_rad_s=2., settle_start_s=.2,
                    settle_end_s=.5, tracking_width_rad=.5, gate_tilt_full_deg=20.,
                    gate_tilt_zero_deg=40.,
                    asset_cfg=SceneEntityCfg('robot', body_names=('head_roll',))))
    env.rewards['commanded_linear_progress'] = RewardTermCfg(
        func=CommandedLinearProgress, weight=.35,
        params=dict(command_name='twist', asset_cfg=SceneEntityCfg('robot')))
    env.rewards['stop_physical_motion'] = RewardTermCfg(
        func=StopPhysicalMotion, weight=-.05,
        params=dict(command_name='twist', head_command_name='head_pose',
                    asset_cfg=SceneEntityCfg('robot', joint_names=('left_.*', 'right_.*'))))
    env.rewards['walking_head_target_stability'] = RewardTermCfg(
        func=WalkingHeadTargetStability, weight=-.05,
        params=dict(command_name='twist', head_command_name='head_pose',
                    asset_cfg=SceneEntityCfg('robot')))
