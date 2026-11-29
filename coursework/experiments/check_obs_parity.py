# -*- coding: utf-8 -*-
"""Сверка сборки наблюдения: Brax generalized против порта MuJoCo MJX.

Одно и то же физическое состояние робота записывается в векторы q/qd обоих
движков в их собственных соглашениях об осях (Brax: угловая скорость
корпуса в qd требует поворота rotate(., quat); MuJoCo: qvel[3:6] уже в осях
корпуса). Затем обе функции _get_basic_obs вызываются как есть, и их
34-мерные выходы сравниваются поэлементно. Расхождение выше допуска укажет,
в каком блоке наблюдения (кватернион, шарниры, скорости) соглашение порта
нарушено. Дополнительно проверяется обратный пересчёт q_and_qd_from_obs:
для каждого движка наблюдение -> (q, qd) -> наблюдение должно вернуться
к исходному.
"""

import sys
from pathlib import Path

import jax
jax.config.update('jax_enable_x64', True)

import numpy as np
from jax import numpy as jp
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2] / 'ssrl'
sys.path.insert(0, str(REPO))

from omegaconf import OmegaConf  # noqa: E402

from brax.math import inv_rotate, rotate  # noqa: E402
from mjx_go1.factory import build_go1_env  # noqa: E402

TOL = 1e-9
N_STATES = 8


def quat_from_euler(roll, pitch, yaw):
    """Кватернион (w, x, y, z) = qz(yaw) * qy(pitch) * qx(roll)."""
    def mul(a, b):
        aw, ax, ay, az = a
        bw, bx, by, bz = b
        return np.array([
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ])
    cx, sx = np.cos(roll / 2), np.sin(roll / 2)
    cy, sy = np.cos(pitch / 2), np.sin(pitch / 2)
    cz, sz = np.cos(yaw / 2), np.sin(yaw / 2)
    qx = np.array([cx, sx, 0, 0])
    qy = np.array([cy, 0, sy, 0])
    qz = np.array([cz, 0, 0, sz])
    return mul(mul(qz, qy), qx)


def main():
    cfg = OmegaConf.load(REPO / 'scripts' / 'configs' / 'go1.yaml')
    env_kwargs = OmegaConf.to_container(cfg.env_ssrl, resolve=True)

    print('Сборка Brax generalized ...')
    env_b = build_go1_env('generalized', env_kwargs)
    print('Сборка MuJoCo MJX ...')
    env_m = build_go1_env('mjx', env_kwargs)

    q_b0 = np.asarray(env_b.sys.init_q)
    joint_names_ok = (
        env_b._xml_q_idxs == env_m._xml_q_idxs
        and env_b._xml_quat_idxs == env_m._xml_quat_idxs
    )
    print('Срезы q совпадают:', joint_names_ok)

    rng = np.random.default_rng(42)
    blocks = ['кватернион', 'углы шарниров (12)', 'лин. скорость (3)',
              'угл. скорость (3)', 'скорости шарниров (12)']
    worst = np.zeros(5)
    worst_rt = 0.0

    worst_cf = 0.0
    for k in range(N_STATES):
        quat = quat_from_euler(rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3),
                               rng.uniform(-np.pi, np.pi))
        quat = quat / np.linalg.norm(quat)
        joints = np.asarray(q_b0[7:19]) + rng.uniform(-0.35, 0.35, 12)
        v_world = rng.uniform(-0.6, 0.6, 3)
        w_body = rng.uniform(-1.2, 1.2, 3)
        qd_j = rng.uniform(-3.0, 3.0, 12)

        # --- Brax: q/qd в соглашении generalized (угл. скорость доворачивается)
        q_b = q_b0.copy()
        q_b[3:7] = quat
        q_b[7:19] = joints
        qd_b = np.zeros(env_b.sys.qd_size())
        qd_b[0:3] = v_world
        # Brax: obs_ang = rotate(stored, quat) => stored = inv_rotate(w_body)
        qd_b[3:6] = np.asarray(inv_rotate(jp.asarray(w_body),
                                          jp.asarray(quat)))
        qd_b[6:18] = qd_j

        # --- MJX: qpos/qvel MuJoCo (qvel[3:6] — угл. скорость в осях корпуса)
        q_m = np.array(env_m._init_q, copy=True)
        q_m[3:7] = quat
        q_m[7:19] = joints
        qd_m = np.zeros(18)
        qd_m[0:3] = v_world
        qd_m[3:6] = w_body
        qd_m[6:18] = qd_j

        obs_b = np.asarray(env_b._get_basic_obs(
            SimpleNamespace(q=jp.asarray(q_b), qd=jp.asarray(qd_b))))
        obs_m = np.asarray(env_m._get_basic_obs(
            SimpleNamespace(q=jp.asarray(q_m), qd=jp.asarray(qd_m))))
        assert obs_b.shape == (34,) and obs_m.shape == (34,)

        diffs = np.abs(obs_b - obs_m)
        slices = [slice(0, 4), slice(4, 16), slice(16, 19),
                  slice(19, 22), slice(22, 34)]
        worst = np.maximum(worst, [diffs[s].max() for s in slices])

        # обратный пересчёт внутри каждого движка: obs -> q,qd -> obs
        for name, env in (('brax', env_b), ('mjx', env_m)):
            q_r, qd_r = env.q_and_qd_from_obs(
                jp.asarray(obs_b if name == 'brax' else obs_m))
            obs_r = np.asarray(env._get_basic_obs(
                SimpleNamespace(q=q_r, qd=qd_r)))
            d = np.abs(obs_r - (obs_b if name == 'brax' else obs_m)).max()
            worst_rt = max(worst_rt, float(d))
            print(f'  state {k}: round-trip {name}: max |diff| = {d:.3e}')

        # Контрольный прогон: ту же угловую скорость записываем в MJX в
        # браксовом соглашении (как при механическом переносе поворота).
        qd_m_cf = qd_m.copy()
        qd_m_cf[3:6] = np.asarray(inv_rotate(jp.asarray(w_body),
                                             jp.asarray(quat)))
        obs_m_cf = np.asarray(env_m._get_basic_obs(
            SimpleNamespace(q=jp.asarray(q_m), qd=jp.asarray(qd_m_cf))))
        worst_cf = max(worst_cf,
                       float(np.abs(obs_m_cf[19:22] - obs_b[19:22]).max()))

    print(f'Контроль (повтор браксова поворота на данных MJX, худший '
          f'случай): max |diff| блока угл. скорости = {worst_cf:.3e}')

    print('\nХудшее расхождение по блокам наблюдения (8 состояний):')
    for b, w in zip(blocks, worst):
        print(f'  {b:35s} {w:.3e}')
    print(f'  {"round-trip наблюдение<->q,qd (оба)":35s} {worst_rt:.3e}')
    ok = max(worst.max(), worst_rt, ) < TOL
    print('ИТОГ:', 'СОСТАВЛЕНО' if ok else 'РАСХОЖДЕНИЕ',
          f'(допуск {TOL:.0e}, '
          f'максимум {max(worst.max(), worst_rt):.3e})')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
