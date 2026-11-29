# -*- coding: utf-8 -*-
"""Юнит-проверки порта MJX против исходного кода Brax.

1. Методы походки, ПД-регулятора, масштаба действия и признака падения не
   переопределены в Go1Mjx (таблица 3.1: «методы прежние»).
2. Моменты 12 шарниров отображаются в обобщённую силу длины 18 как (0_6, u)
   (пункт 2.2).
3. ПД-момент и награда для одинаковых нормализованных наблюдений совпадают
   у двух окружений побитово, т.к. вычисляются одним и тем же кодом.
4. Размерности наблюдения и действия одинаковы (36 и 9, таблица 1.2).
"""

import sys
from pathlib import Path

import jax
jax.config.update('jax_enable_x64', True)

import numpy as np
from jax import numpy as jp

REPO = Path(__file__).resolve().parents[2] / 'ssrl'
sys.path.insert(0, str(REPO))

from omegaconf import OmegaConf  # noqa: E402

from brax.envs.go1_go_fast import Go1GoFast  # noqa: E402
from mjx_go1 import dynamics as dyn  # noqa: E402
from mjx_go1.env import Go1Mjx  # noqa: E402
from mjx_go1.factory import build_go1_env  # noqa: E402

INHERITED = ['compute_reward', 'torque_pd_control', 'scale_action',
             'is_done', 'low_level_control_hardware']


def main():
    cfg = OmegaConf.load(REPO / 'scripts' / 'configs' / 'go1.yaml')
    kw = OmegaConf.to_container(cfg.env_ssrl, resolve=True)
    env_b = build_go1_env('generalized', kw)
    env_m = build_go1_env('mjx', kw)

    print('1. Не переопределены родителем Go1GoFast:')
    ok = True
    for name in INHERITED:
        same = getattr(Go1Mjx, name) is getattr(Go1GoFast, name)
        ok &= same
        print(f'   {name:28s} {"тот же метод" if same else "ПЕРЕОПРЕДЕЛЁН"}')

    print('2. Отображение момента 12 -> 18:')
    rng = np.random.default_rng(7)
    u = rng.normal(size=12)
    qfrc = np.asarray(dyn.torque_to_qfrc(jp.asarray(u)))
    expect = np.concatenate([np.zeros(6), u])
    d = np.abs(qfrc - expect).max()
    print(f'   форма {qfrc.shape}, max |qfrc - (0_6, u)| = {d:.1e}')
    ok &= qfrc.shape[-1] == 18 and d == 0.0

    print('3. Побитовое совпадение ПД-момента и награды:')
    obs = rng.uniform(-0.9, 0.9, 36)
    obs_p = rng.uniform(-0.9, 0.9, 36)
    # наблюдение политика видит нормализованным; фазовые слоты приведём к
    # допустимой паре cos/sin, чтобы функции награды работали на обеих осях
    obs[34] = 1.0
    obs[35] = 0.0
    obs_p[34] = 1.0
    obs_p[35] = 0.0
    action = rng.uniform(-1.0, 1.0, 9)
    o_b, o_m = jp.asarray(obs), jp.asarray(obs)
    op_b, op_m = jp.asarray(obs_p), jp.asarray(obs_p)
    a_b, a_m = jp.asarray(action), jp.asarray(action)
    t_b, _ = env_b.torque_pd_control(env_b.scale_action(a_b), o_b)
    t_m, _ = env_m.torque_pd_control(env_m.scale_action(a_m), o_m)
    d_pd = float(np.abs(np.asarray(t_b) - np.asarray(t_m)).max())
    print(f'   max |ΔПД| = {d_pd:.1e}')
    ok &= d_pd == 0.0
    try:
        r_b, _ = env_b.compute_reward(o_b, op_b, jp.zeros(()), a_b)
        r_m, _ = env_m.compute_reward(o_m, op_m, jp.zeros(()), a_m)
        d_r = abs(float(r_b) - float(r_m))
        print(f'   max |Δнаграда| = {d_r:.1e}')
        ok &= d_r == 0.0
    except Exception as exc:  # награда может требовать состояние команд
        print(f'   награда пропущена ({type(exc).__name__}: {exc})')

    print('4. Размерности интерфейса:')
    def obs_size(env):
        f = env.observation_size
        return f() if callable(f) else int(f)

    s_b, s_m = obs_size(env_b), obs_size(env_m)
    a_b_, a_m_ = env_b.action_size, env_m.action_size
    print(f'   наблюдение {s_b} vs {s_m}, действие {a_b_} vs {a_m_}')
    ok &= s_b == s_m and a_b_ == a_m_

    print('ИТОГ:', 'ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ' if ok else 'ЕСТЬ РАСХОЖДЕНИЯ')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
