"""Окружение Go1: наблюдение, ПД и награда как в Go1GoFast, шаг — MuJoCo MJX."""

from typing import Callable

import flax
import jax
import numpy as np
from jax import numpy as jp

from brax.envs.base import State
from brax.envs.go1_go_fast import ControlCommand, Go1GoFast
from brax.math import eulerzyx_to_quat, inv_rotate, rotate
from brax.robots.go1.utils import Go1Utils

from mjx_go1 import dynamics as dyn
from mjx_go1.model import load_mjx, load_mujoco


@flax.struct.dataclass
class Pipe:
    """Состояние, которое читает код наблюдений (.q, .qd) и физика (.dx)."""
    q: jp.ndarray
    qd: jp.ndarray
    dx: jp.ndarray


class _Nv:
    """Минимальный sys: обучающий скрипт спрашивает только qd_size."""

    def __init__(self, nv: int, nu: int):
        self._nv = nv
        self._nu = nu

    def qd_size(self) -> int:
        return self._nv

    def act_size(self) -> int:
        return self._nu


class Go1Mjx(Go1GoFast):
    """Go1GoFast с физикой MuJoCo MJX.

    Конструктор родителя не вызывается: Brax System не загружается.
    Награда, походка и ПД берутся из методов Go1GoFast.
    """

    def __init__(
        self,
        policy_repeat=4,
        forward_cmd_vel_type='constant',
        forward_cmd_vel_range=(0.0, 0.0),
        forward_cmd_vel_period_range=(5.0, 10.0),
        turn_cmd_rate_range=(-jp.pi / 8, jp.pi / 8),
        initial_yaw_range=(-0.0, 0.0),
        contact_time_const=0.02,
        contact_time_const_range=None,
        contact_damping_ratio=1.0,
        friction_range=(0.6, 0.6),
        ground_roll_range=(0.0, 0.0),
        ground_pitch_range=(0.0, 0.0),
        joint_damping_perc_range=(1.0, 1.0),
        joint_gain_range=(1.0, 1.0),
        link_mass_perc_range=(1.0, 1.0),
        forward_vel_rew_weight=1.0,
        turn_rew_weight=0.5,
        pitch_rew_weight=0.20,
        roll_rew_weight=0.25,
        yaw_rew_weight=0.00,
        side_motion_rew_weight=0.25,
        z_vel_change_rew_weight=0.0,
        ang_vel_rew_weight=0.00,
        ang_change_rew_weight=0.25,
        joint_lim_rew_weight=0.15,
        torque_lim_rew_weight=0.15,
        joint_acc_rew_weight=0.05,
        action_rew_weight=0.1,
        cosmetic_rew_weight=0.0,
        energy_rew_weight=0.0,
        foot_z_rew_weight=0.0,
        torque_lim_penalty_weight=1.0,
        fallen_roll=jp.pi / 4,
        fallen_pitch=jp.pi / 4,
        forces_in_q_coords=True,
        include_height_in_obs=False,
        body_height_in_action_space=True,
        gains_in_action_space=False,
        backend='mjx',
        reward_type='normalized',
        used_cached_systems=False,
        healthy_delta_radius=2.0,
        healthy_delta_yaw=1.57,
        **kwargs
    ):
        del (turn_cmd_rate_range, ground_roll_range, ground_pitch_range,
             joint_gain_range, used_cached_systems, healthy_delta_radius,
             healthy_delta_yaw, backend, kwargs)

        if not forces_in_q_coords:
            raise ValueError(
                'MJX-модель SSRL ждёт силы в координатах q '
                '(forces_in_q_coords=true).')

        self.sim_dt = 1 / 400
        self.policy_repeat = int(policy_repeat)
        self._period = 0.50
        fwd = jp.atleast_1d(jp.array(forward_cmd_vel_range))
        self._forward_cmd_vel = jp.mean(fwd)
        self._forward_cmd_vel_range = (fwd if fwd.shape == (2,)
                                       else jp.array([fwd[0], fwd[0]]))
        self._forward_cmd_vel_period_range = forward_cmd_vel_period_range
        self._forward_cmd_vel_type = forward_cmd_vel_type
        self._initial_yaw_range = initial_yaw_range
        if contact_time_const_range is None:
            self._contact_time_const_range = (contact_time_const,
                                              contact_time_const)
        else:
            self._contact_time_const_range = contact_time_const_range
        self._contact_damping_ratio = contact_damping_ratio
        self._friction_range = friction_range
        self._joint_damping_perc_range = joint_damping_perc_range
        self._link_mass_perc_range = link_mass_perc_range
        self._fallen_roll = fallen_roll
        self._fallen_pitch = fallen_pitch
        self._include_height_in_obs = include_height_in_obs
        self._body_height_in_action_space = body_height_in_action_space
        self._gains_in_action_space = gains_in_action_space
        self._qfc_fn = lambda state, forces: forces

        if reward_type == 'normalized':
            self._reward_fn = self._reward_normalized
        elif reward_type == 'weighted_quadratic':
            self._reward_fn = self._reward_weighted_quadratic
        elif reward_type == 'quadratic_hardware':
            self._reward_fn = self._reward_quadratic_hardware
        else:
            raise ValueError(f'Invalid reward_type: {reward_type}')

        self._init_slices_and_weights(
            forward_vel_rew_weight, turn_rew_weight, pitch_rew_weight,
            roll_rew_weight, yaw_rew_weight, side_motion_rew_weight,
            z_vel_change_rew_weight, ang_vel_rew_weight, ang_change_rew_weight,
            joint_lim_rew_weight, torque_lim_rew_weight, joint_acc_rew_weight,
            action_rew_weight, cosmetic_rew_weight, energy_rew_weight,
            foot_z_rew_weight, torque_lim_penalty_weight)

        friction = float(jp.mean(jp.array(friction_range)))
        sol_time = float(jp.mean(jp.array(self._contact_time_const_range)))
        damp_scale = float(jp.mean(jp.array(joint_damping_perc_range)))
        mass_scale = float(jp.mean(jp.array(link_mass_perc_range)))
        mj_model = load_mujoco(
            self.sim_dt, friction, sol_time, float(contact_damping_ratio),
            damp_scale, mass_scale)
        (self._step_fn, self._factor_smooth, self._integrate,
         self._mul_m) = dyn.bind_api()
        _, mx, dx = load_mjx(mj_model)
        self._mx = mx
        self._dx0 = dx
        self._data_fields = set(getattr(dx, '__dataclass_fields__', {}))
        self._nu = 12
        self._nv = 18
        self.sys = _Nv(self._nv, self._nu)
        self._init_q = jp.asarray(np.array(mj_model.qpos0))

    def _init_slices_and_weights(
        self, forward_vel_rew_weight, turn_rew_weight, pitch_rew_weight,
        roll_rew_weight, yaw_rew_weight, side_motion_rew_weight,
        z_vel_change_rew_weight, ang_vel_rew_weight, ang_change_rew_weight,
        joint_lim_rew_weight, torque_lim_rew_weight, joint_acc_rew_weight,
        action_rew_weight, cosmetic_rew_weight, energy_rew_weight,
        foot_z_rew_weight, torque_lim_penalty_weight):
        self._xml_quat_idxs = jp.s_[3:7]
        self._xml_q_idxs = jp.s_[7:19]
        self._xml_base_vel_idxs = jp.s_[0:3]
        self._xml_rpy_rate_idxs = jp.s_[3:6]
        self._xml_qd_idxs = jp.s_[6:18]
        self._xml_h_idxs = jp.s_[2:3]

        self._quat_idxs = jp.s_[0:4]
        self._q_idxs = jp.s_[4:16]
        self._base_vel_idxs = jp.s_[16:19]
        self._forward_vel_idx = jp.s_[16]
        self._y_vel_idx = jp.s_[17]
        self._z_vel_idx = jp.s_[18]
        self._rpy_rate_idxs = jp.s_[19:22]
        self._roll_rate_idx = jp.s_[19]
        self._pitch_rate_idx = jp.s_[20]
        self._turn_rate_idx = jp.s_[21]
        self._qd_idxs = jp.s_[22:34]
        self._cos_phase_idx = jp.s_[34]
        self._sin_phase_idx = jp.s_[35]
        self._h_idx = jp.s_[36]

        self._observation_size = 37 if self._include_height_in_obs else 36
        self.obs_limits = jp.ones((self._observation_size, 2))
        self.obs_limits = self.obs_limits.at[:, 0].set(-1.)
        self.obs_limits = self.obs_limits.at[self._q_idxs, 0].set(
            jp.tile(Go1Utils.LOWER_JOINT_LIMITS, 4) - 0.25)
        self.obs_limits = self.obs_limits.at[self._q_idxs, 1].set(
            jp.tile(Go1Utils.UPPER_JOINT_LIMITS, 4) + 0.25)
        self.obs_limits = self.obs_limits.at[self._forward_vel_idx, 0].set(-0.2)
        self.obs_limits = self.obs_limits.at[self._forward_vel_idx, 1].set(2.5)
        self.obs_limits = self.obs_limits.at[self._y_vel_idx, 0].set(-0.5)
        self.obs_limits = self.obs_limits.at[self._y_vel_idx, 1].set(0.5)
        self.obs_limits = self.obs_limits.at[self._z_vel_idx, 0].set(-0.25)
        self.obs_limits = self.obs_limits.at[self._z_vel_idx, 1].set(0.25)
        self.obs_limits = self.obs_limits.at[self._roll_rate_idx, 0].set(-1.5)
        self.obs_limits = self.obs_limits.at[self._roll_rate_idx, 1].set(1.5)
        self.obs_limits = self.obs_limits.at[self._pitch_rate_idx, 0].set(-1.5)
        self.obs_limits = self.obs_limits.at[self._pitch_rate_idx, 1].set(1.5)
        self.obs_limits = self.obs_limits.at[self._turn_rate_idx, 0].set(-1.5)
        self.obs_limits = self.obs_limits.at[self._turn_rate_idx, 1].set(1.5)
        self.obs_limits = self.obs_limits.at[self._qd_idxs, 0].set(-3.5)
        self.obs_limits = self.obs_limits.at[self._qd_idxs, 1].set(3.5)
        self.obs_limits = self.obs_limits.at[self._cos_phase_idx, 0].set(-1.0)
        self.obs_limits = self.obs_limits.at[self._cos_phase_idx, 1].set(1.0)
        self.obs_limits = self.obs_limits.at[self._sin_phase_idx, 0].set(-1.0)
        self.obs_limits = self.obs_limits.at[self._sin_phase_idx, 1].set(1.0)
        if self._include_height_in_obs:
            self.obs_limits = self.obs_limits.at[self._h_idx, 0].set(0.0)
            self.obs_limits = self.obs_limits.at[self._h_idx, 1].set(0.5)

        self._action_size = 8
        if self._body_height_in_action_space:
            self._action_size = 33 if self._gains_in_action_space else 9
        self._ac_delta_pdes_idxs = jp.s_[0:8]
        self._ac_delta_pdes_x_idxs = jp.s_[0:4]
        self._ac_delta_pdes_y_idxs = jp.s_[4:8]
        self._ac_dbody_h_idx = jp.s_[8]
        self._ac_Kp_idxs = jp.s_[9:21]
        self._ac_Kd_idxs = jp.s_[21:33]

        dx = 0.150
        dy = 0.075
        dkp = 30.0
        dkd = 1.0
        self._ac_space = jp.ones((self._action_size, 2)).at[:, 0].set(-1.)
        self._ac_space = self._ac_space.at[self._ac_delta_pdes_x_idxs, 0].set(-dx)
        self._ac_space = self._ac_space.at[self._ac_delta_pdes_x_idxs, 1].set(dx)
        self._ac_space = self._ac_space.at[self._ac_delta_pdes_y_idxs, 0].set(-dy)
        self._ac_space = self._ac_space.at[self._ac_delta_pdes_y_idxs, 1].set(dy)
        if self._body_height_in_action_space:
            self._ac_space = self._ac_space.at[self._ac_dbody_h_idx, 0].set(-0.1)
            self._ac_space = self._ac_space.at[self._ac_dbody_h_idx, 1].set(0.0)
        if self._gains_in_action_space:
            self._ac_space = self._ac_space.at[self._ac_Kp_idxs, 0].set(-dkp)
            self._ac_space = self._ac_space.at[self._ac_Kp_idxs, 1].set(dkp)
            self._ac_space = self._ac_space.at[self._ac_Kd_idxs, 0].set(-dkd)
            self._ac_space = self._ac_space.at[self._ac_Kd_idxs, 1].set(dkd)

        weights = jp.array([
            forward_vel_rew_weight, turn_rew_weight, pitch_rew_weight,
            roll_rew_weight, yaw_rew_weight, side_motion_rew_weight,
            z_vel_change_rew_weight, ang_vel_rew_weight, ang_change_rew_weight,
            joint_lim_rew_weight, torque_lim_rew_weight, joint_acc_rew_weight,
            action_rew_weight, cosmetic_rew_weight, energy_rew_weight,
            foot_z_rew_weight,
        ])
        weights = weights / weights.sum()
        self._reward_weights = jp.concatenate(
            [weights, jp.array([torque_lim_penalty_weight])])

    @property
    def backend(self) -> str:
        return 'mjx'

    def _blank(self, q, qd):
        kw = {'qpos': q, 'qvel': qd}
        if 'qacc' in self._data_fields:
            kw['qacc'] = jp.zeros_like(qd)
        if 'ctrl' in self._data_fields:
            kw['ctrl'] = jp.zeros((self._nu,))
        if 'qfrc_applied' in self._data_fields:
            kw['qfrc_applied'] = jp.zeros_like(qd)
        if 'time' in self._data_fields:
            kw['time'] = jp.zeros(())
        return self._dx0.replace(**kw)

    def _pipe(self, dx) -> Pipe:
        return Pipe(q=dx.qpos, qd=dx.qvel, dx=dx)

    def _zero_metrics(self):
        keys = (
            'step_count', 'forward_vel', 'rew_forward_vel', 'rew_turn',
            'rew_pitch', 'rew_roll', 'rew_yaw', 'rew_side_motion',
            'rew_z_vel_change', 'rew_ang_vel', 'rew_ang_change',
            'rew_joint_limits', 'rew_torque_limits', 'rew_joint_acc',
            'rew_action', 'rew_cosmetic', 'rew_energy', 'rew_foot_z',
            'penalty_torque_lim',
        )
        return {k: jp.zeros(()) for k in keys}

    def reset(self, rng: jp.ndarray) -> State:
        rng, rng_yaw = jax.random.split(rng)
        initial_yaw = jax.random.uniform(
            rng_yaw, shape=(),
            minval=self._initial_yaw_range[0] * 180 / jp.pi,
            maxval=self._initial_yaw_range[1] * 180 / jp.pi)
        initial_quat = eulerzyx_to_quat(jp.array([0.0, 0.0, initial_yaw]))
        q = self._init_q.at[self._xml_quat_idxs].set(initial_quat)
        qd = jp.zeros((self._nv,))
        dx = self._blank(q, qd)
        pipe = self._pipe(dx)
        metrics = self._zero_metrics()
        norm_obs = self._get_obs(pipe, metrics)
        info = {
            'friction': jp.mean(jp.array(self._friction_range)),
            'contact_time_const': jp.mean(
                jp.array(self._contact_time_const_range)),
            'contact_damping_ratio': jp.asarray(self._contact_damping_ratio),
            'joint_damping_perc': jp.mean(
                jp.array(self._joint_damping_perc_range)),
            'link_mass_perc': jp.mean(jp.array(self._link_mass_perc_range)),
            'cmd': ControlCommand(
                q_des=jp.zeros((12,)), qd_des=jp.zeros((12,)),
                Kp=jp.zeros((12,)), Kd=jp.zeros((12,)),
                contact=jp.array([True, True, True, True]),
                leg_phases=jp.zeros((4,)), pdes=jp.zeros((12,))),
        }
        return State(pipe, norm_obs, jp.zeros(()), jp.zeros(()), metrics,
                     info=info, u=jp.zeros((self._action_size,)))

    def step(self, state: State, action: jp.ndarray) -> State:
        prev_norm_obs = self._get_obs(state.pipeline_state, state.metrics)
        scaled_action = self.scale_action(action)

        def substep(dx, _):
            norm_obs = self._get_obs(self._pipe(dx), state.metrics)
            torque, _ = self.torque_pd_control(scaled_action, norm_obs)
            dx = dx.replace(
                ctrl=torque,
                qfrc_applied=jp.zeros_like(dx.qvel))
            dx = self._step_fn(self._mx, dx)
            return dx, None

        dx, _ = jax.lax.scan(
            substep, state.pipeline_state.dx, (), self.policy_repeat)
        pipe = self._pipe(dx)
        state.metrics.update(step_count=state.metrics['step_count'] + 1)
        new_norm_obs = self._get_obs(pipe, state.metrics)
        state.metrics.update(
            forward_vel=self._denormalize_obs(
                new_norm_obs)[self._forward_vel_idx])
        reward, parts = self.compute_reward(
            new_norm_obs, prev_norm_obs, jp.zeros(()), action)
        state.metrics.update(**parts)
        _, cmd = self.torque_pd_control(scaled_action, prev_norm_obs)
        info = state.info
        info['cmd'] = cmd
        return state.replace(
            pipeline_state=pipe, obs=new_norm_obs, reward=reward,
            done=self.is_done(new_norm_obs), u=scaled_action, info=info)

    def _rollout_fn(self, norm_obs, scaled_action, ext_forces, norm_obs_next,
                    with_contact: bool):
        obs = self._denormalize_obs(norm_obs)
        obs_next = self._denormalize_obs(norm_obs_next)
        q, qd = self.q_and_qd_from_obs(obs)
        dx = self._blank(q, qd)
        if ext_forces is None:
            ext_forces = jp.zeros((self._nv,))

        if with_contact:
            def substep(dx, _):
                nobs = self._get_obs_approx(self._pipe(dx), obs)
                torque, _ = self.torque_pd_control(scaled_action, nobs)
                dx = dx.replace(
                    ctrl=torque, qfrc_applied=jp.zeros_like(dx.qvel))
                dx = self._step_fn(self._mx, dx)
                return dx, None
        else:
            dx, qfrc_smooth = self._factor_smooth(self._mx, dx)

            def substep(dx, _):
                nobs = self._get_obs_approx(self._pipe(dx), obs)
                torque, _ = self.torque_pd_control(scaled_action, nobs)
                qfrc = (qfrc_smooth + dyn.torque_to_qfrc(torque)
                        + ext_forces)
                dx = self._integrate(self._mx, dx, qfrc)
                return dx, None

        dx, _ = jax.lax.scan(substep, dx, (), self.policy_repeat)
        return self._get_obs_approx(self._pipe(dx), obs_next)

    def approx_dynamics(self, norm_obs, u, ext_forces=None,
                        norm_obs_next=None):
        return self._rollout_fn(norm_obs, u, ext_forces, norm_obs_next, False)

    def dynamics_contact_integrate_only(
            self, norm_obs, u, ext_forces=None, norm_obs_next=None):
        return self._rollout_fn(norm_obs, u, ext_forces, norm_obs_next, False)

    def exact_dynamics(self, norm_obs, u, ext_forces=None,
                       norm_obs_next=None):
        del ext_forces
        return self._rollout_fn(norm_obs, u, None, norm_obs_next, True)

    def q_and_qd_from_obs(self, obs: jp.ndarray):
        """qpos/qvel MuJoCo. Угловая скорость свободного сустава — в осях тела."""
        q = self._init_q
        quat = obs[self._quat_idxs]
        quat = quat / jp.linalg.norm(quat)
        q = q.at[self._xml_quat_idxs].set(quat)
        q = q.at[self._xml_q_idxs].set(obs[self._q_idxs])
        if self._include_height_in_obs:
            q = q.at[self._xml_h_idxs].set(obs[self._h_idx])
        qd = jp.zeros((self._nv,))
        qd = qd.at[self._xml_base_vel_idxs].set(
            rotate(obs[self._base_vel_idxs], quat))
        qd = qd.at[self._xml_rpy_rate_idxs].set(obs[self._rpy_rate_idxs])
        qd = qd.at[self._xml_qd_idxs].set(obs[self._qd_idxs])
        return q, qd

    def _get_basic_obs(self, pipeline_state) -> jp.ndarray:
        """Линейная скорость — в осях тела, угловая уже в осях тела (MJX)."""
        quat = pipeline_state.q[self._xml_quat_idxs]
        quat = quat / jp.linalg.norm(quat)
        q = pipeline_state.q[self._xml_q_idxs]
        base_vel_body = inv_rotate(
            pipeline_state.qd[self._xml_base_vel_idxs], quat)
        ang_vel_body = pipeline_state.qd[self._xml_rpy_rate_idxs]
        qd = pipeline_state.qd[self._xml_qd_idxs]
        return jp.concatenate([quat, q, base_vel_body, ang_vel_body, qd])

    def estimate_generalized_contact(self, norm_obs, norm_obs_next,
                                     scaled_action):
        """Оценка контактной обобщённой силы по двум соседним наблюдениям."""
        obs = self._denormalize_obs(norm_obs)
        obs_next = self._denormalize_obs(norm_obs_next)
        q, qd = self.q_and_qd_from_obs(obs)
        _, qd_next = self.q_and_qd_from_obs(obs_next)
        qdd = (qd_next - qd) / self.dt
        dx = self._blank(q, qd)
        dx, qfrc_smooth = self._factor_smooth(self._mx, dx)
        torque, _ = self.torque_pd_control(scaled_action, norm_obs)
        inertia_force = self._mul_m(self._mx, dx, qdd)
        return inertia_force - (qfrc_smooth + dyn.torque_to_qfrc(torque))

    def make_ssrl_dynamics_fn(self, fn_type) -> Callable:
        fn = {
            'approx': self.approx_dynamics,
            'contact_integrate_only': self.dynamics_contact_integrate_only,
            'exact': self.exact_dynamics,
            'mbpo': self.mbpo_dynamics,
        }[fn_type]

        def dynamics_fn(norm_obs: jp.ndarray, u: jp.ndarray,
                        pred: jp.ndarray):
            obs_next = self._denormalize_obs(norm_obs)
            new_phase = (jp.arctan2(obs_next[self._sin_phase_idx],
                                    obs_next[self._cos_phase_idx])
                         + 2 * jp.pi * self.dt / self._period)
            obs_next = obs_next.at[self._cos_phase_idx].set(jp.cos(new_phase))
            obs_next = obs_next.at[self._sin_phase_idx].set(jp.sin(new_phase))
            return fn(norm_obs, self.scale_action(u), pred,
                      self._normalize_obs(obs_next))

        return dynamics_fn
