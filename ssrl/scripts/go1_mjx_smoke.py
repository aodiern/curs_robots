"""Короткий прогон Go1 на MJX: reset, шаг, один прогноз модели.

Запуск из каталога ssrl/ssrl:
    python scripts/go1_mjx_smoke.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jax import config
config.update('jax_enable_x64', False)

import jax
from jax import numpy as jp

from mjx_go1.env import Go1Mjx


def main() -> None:
    print('devices', jax.devices())
    env = Go1Mjx()
    print('obs', env.observation_size, 'act', env.action_size,
          'nv', env.sys.qd_size())
    reset = jax.jit(env.reset)
    step = jax.jit(env.step)
    state = reset(jax.random.PRNGKey(0))
    z0 = float(state.pipeline_state.q[2])
    action = jp.zeros((env.action_size,))
    for _ in range(20):
        state = step(state, action)
    z1 = float(state.pipeline_state.q[2])
    print(f'z0={z0:.3f} z20={z1:.3f} reward={float(state.reward):.3f} '
          f'done={float(state.done):.0f}')
    if z1 < 0.15:
        raise SystemExit('корпус провалился: контакты стоп не держат пол')
    dyn = jax.jit(env.make_ssrl_dynamics_fn('contact_integrate_only'))
    nxt = dyn(state.obs, action, jp.zeros((env.sys.qd_size(),)))
    print('dynamics ok', float(jp.mean(jp.abs(nxt - state.obs))))
    print('smoke ok')


if __name__ == '__main__':
    main()
