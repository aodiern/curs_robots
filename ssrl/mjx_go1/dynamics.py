"""Белая часть динамики SSRL на MJX.

Настоящий шаг среды — mjx.step (контакты MuJoCo).
Модель для обучения — та же матрица масс и силы смещения (гравитация,
Кориолис, демпфирование), без решателя контактов; нейросеть добавляет
обобщённую силу размерности nv.
"""

import inspect

from jax import numpy as jp


def bind_api():
    """Привязывает функции MJX один раз, вне JIT."""
    from mjx_go1.compat import ensure_mjx_importable
    ensure_mjx_importable()
    from mujoco import mjx
    from mujoco.mjx._src import forward as mjx_forward
    from mujoco.mjx._src import smooth as mjx_smooth

    def pick(*names):
        for space in (mjx, mjx_forward, mjx_smooth):
            for name in names:
                if hasattr(space, name):
                    return getattr(space, name)
        raise AttributeError('MJX не содержит ' + '/'.join(names))

    step = pick('step')
    kinematics = pick('kinematics')
    com_pos = pick('com_pos')
    crb = pick('crb')
    factor_m = pick('factor_m')
    passive = pick('passive')
    rne = pick('rne')
    solve_m = pick('solve_m', 'solveM')
    mul_m = pick('mul_m', 'mulM')
    euler = getattr(mjx_forward, 'euler', None) or getattr(mjx, 'euler', None)
    rne_params = inspect.signature(rne).parameters
    rne_has_flag = 'flg_acc' in rne_params

    def bias_force(mx, dx):
        dx = dx.replace(qacc=jp.zeros_like(dx.qvel))
        if rne_has_flag:
            out = rne(mx, dx, False)
        else:
            out = rne(mx, dx)
        if hasattr(out, 'ndim'):
            return out
        return out.qfrc_bias

    def factor_smooth(mx, dx):
        """Факторизует M(q) и считает пассивные силы и силу смещения."""
        dx = kinematics(mx, dx)
        dx = com_pos(mx, dx)
        dx = crb(mx, dx)
        dx = factor_m(mx, dx)
        dx = passive(mx, dx)
        qfrc_bias = bias_force(mx, dx)
        return dx, dx.qfrc_passive - qfrc_bias

    def integrate(mx, dx, qfrc):
        qacc = solve_m(mx, dx, qfrc)
        dx = dx.replace(qacc=qacc)
        if euler is not None:
            return euler(mx, dx)
        return _euler(mx, dx)

    return step, factor_smooth, integrate, mul_m


def torque_to_qfrc(torque):
    """Моменты 12 шарниров → обобщённая сила (свободный сустав + шарниры)."""
    return jp.zeros((18,)).at[6:].set(torque)


def _quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return jp.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _integrate_pos(qpos, qvel, dt):
    """mj_integratePos для свободного сустава и 12 шарниров."""
    pos = qpos[0:3] + qvel[0:3] * dt
    ang = qvel[3:6] * dt
    norm = jp.linalg.norm(ang)
    half = 0.5 * norm
    scale = jp.where(norm < 1e-8, 0.5, jp.sin(half) / jp.maximum(norm, 1e-8))
    dq = jp.array([jp.cos(half), ang[0] * scale, ang[1] * scale, ang[2] * scale])
    quat = _quat_mul(qpos[3:7], dq)
    quat = quat / jp.linalg.norm(quat)
    hinges = qpos[7:] + qvel[6:] * dt
    return jp.concatenate([pos, quat, hinges])


def _euler(mx, dx):
    """Явный Эйлер MuJoCo: позиция по старой скорости, затем скорость."""
    dt = mx.opt.timestep
    qpos = _integrate_pos(dx.qpos, dx.qvel, dt)
    qvel = dx.qvel + dx.qacc * dt
    return dx.replace(qpos=qpos, qvel=qvel)
