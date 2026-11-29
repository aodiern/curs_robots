"""Оценка точности длинного прогноза сохранённой модели динамики (SSRL/MBPO).

Загружает MbpoState, сохранённый go1_train.py (dill), прогоняет
авторегрессионную развёртку по переходам из буфера и пишет пошаговые
кривые ошибки в CSV и PNG.

Запуск из каталога ssrl/ :
    python scripts/go1_model_error_eval.py ^
        model_eval.data_path="outputs\\2026-11-05\\02-03-56\\ssrl_2026-11-05_0204_01ssrl_state.pkl"
"""
import csv
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dill
import hydra
from omegaconf import DictConfig

REPO_DIR = Path.cwd()


@hydra.main(config_path='configs', config_name='go1', version_base=None)
def evaluate(cfg: DictConfig):
    if cfg.model_eval.x64:
        from jax import config as jax_config
        jax_config.update('jax_enable_x64', True)

    os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '.90'

    import functools as ft

    import jax
    import numpy as np
    from jax import numpy as jp
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from brax.training.agents.ssrl import base
    from brax.training.agents.ssrl import losses as ssrl_losses
    from brax.training.agents.ssrl import networks as ssrl_networks
    from brax.training.agents.ssrl import train as ssrl

    data_path = cfg.model_eval.data_path
    if not data_path:
        raise SystemExit('Укажите model_eval.data_path=<...>ssrl_state.pkl')
    data_path = Path(data_path)
    if not data_path.is_absolute():
        data_path = REPO_DIR / data_path
    print(f'Загрузка модели: {data_path}')
    with open(data_path, 'rb') as f:
        state = dill.load(f)

    if hasattr(state, 'constants'):
        ms = state
    else:
        # старый формат: кортеж (ts, sac_ts, env_buffer_state),
        # сохраняется текущим go1_train.py
        if not (isinstance(state, tuple) and len(state) == 3):
            raise SystemExit('неизвестный формат pkl: ни MbpoState, ни кортеж')
        ts, sac_ts, env_buffer_state = state

        from brax.robots.go1 import networks as go1_networks
        from mjx_go1.factory import build_go1_env

        env = build_go1_env(str(cfg.get('backend', 'mjx')), cfg.env_ssrl)

        for section in ('ssrl', 'actor_network'):
            for k, v in cfg[section].items():
                if v in ('None', 'none'):
                    cfg[section][k] = None

        dynamics_fn = env.make_ssrl_dynamics_fn(cfg.ssrl_dynamics_fn)
        (sac_network_factory,
         model_network_factory) = go1_networks.ssrl_network_factories(cfg)
        init_train_fn = add_kwargs_to_fn(
            ft.partial(ssrl.initizalize_training), **cfg.ssrl)
        mhf = cfg.ssrl_linear_threshold_fn
        model_horizon_fn = ssrl.make_linear_threshold_fn(
            mhf.start_epoch, mhf.end_epoch,
            mhf.start_model_horizon, mhf.end_model_horizon)
        huf = cfg.ssrl_hupts_fn
        hupts_fn = ssrl.make_linear_threshold_fn(
            huf.start_epoch, huf.end_epoch, huf.start_hupts, huf.end_hupts)
        output_dim = (env.observation_size if cfg.ssrl_dynamics_fn == 'mbpo'
                      else env.sys.qd_size())
        ms = init_train_fn(
            environment=env,
            low_level_control_fn=env.low_level_control,
            dynamics_fn=dynamics_fn,
            reward_fn=env.ssrl_reward_fn,
            model_output_dim=output_dim,
            model_horizon_fn=model_horizon_fn,
            hallucination_updates_per_training_step=hupts_fn,
            sac_training_state=None,
            model_network_factory=model_network_factory,
            sac_network_factory=sac_network_factory,
            num_timesteps=0,
            progress_fn=lambda *args: None,
            policy_params_fn=lambda *args: None,
            eval_env=env)
        ms = ms.replace(
            sac_state=ms.sac_state.replace(training_state=sac_ts),
            env_buffer_state=env_buffer_state)
        if not cfg.model_eval.retrain:
            # свежесозданный ms содержит случайные веса модели -
            # подставляем обученные из pkl
            ms = ms.replace(training_state=ts)
        else:
            # для дообучения базлайна оставляем свежие случайные веса
            print('retrain=True: веса модели будут обучены заново '
                  'на буфере из pkl')

    if cfg.model_eval.state_pkl and not cfg.model_eval.retrain:
        spath = Path(cfg.model_eval.state_pkl)
        if not spath.is_absolute():
            spath = REPO_DIR / spath
        print(f'Загрузка весов модели: {spath}')
        with open(spath, 'rb') as f:
            ms = ms.replace(training_state=dill.load(f))

    if cfg.model_eval.dataset_pkl:
        # внешний набор переходов (например, из сдвинутой среды)
        from brax.training.types import Transition as BraxTransition
        dpath = Path(cfg.model_eval.dataset_pkl)
        if not dpath.is_absolute():
            dpath = REPO_DIR / dpath
        print(f'Загрузка датасета: {dpath}')
        with open(dpath, 'rb') as f:
            d = dill.load(f)
        n = len(d['reward'])
        trans = BraxTransition(
            observation=jp.asarray(d['observation']),
            action=jp.asarray(d['action']),
            reward=jp.asarray(d['reward']),
            discount=jp.asarray(d['discount']),
            next_observation=jp.asarray(d['next_observation']),
            extras={'state_extras': {'truncation': jp.zeros((n,))},
                    'policy_extras': {}})
        buf = ms.env_buffer
        bs = buf.init(jax.random.PRNGKey(1))
        cap = int(getattr(buf, '_max_replay_size', n))
        for i in range(0, n, max(cap, 1)):
            chunk = jax.tree_util.tree_map(
                lambda x: x[i:i + cap] if hasattr(x, '__getitem__') else x,
                trans)
            bs = buf.insert(bs, chunk)
        ms = ms.replace(env_buffer_state=bs)
        print(f'Датасет загружен: {n} переходов')

    if cfg.model_eval.retrain:
        print('Обучение модели на буфере (это может занять часы)...')
        training_state, model_metrics = ssrl.train_model(
            ms.training_state, ms.env_buffer_state, ms.env_buffer,
            ms.constants, ms.local_key)
        ms = ms.replace(training_state=training_state)
        try:
            print('model_metrics:', {k: float(v)
                                     for k, v in model_metrics.items()})
        except Exception:  # noqa: BLE001
            pass
        if cfg.model_eval.save_state_path:
            sp = Path(cfg.model_eval.save_state_path)
            if not sp.is_absolute():
                sp = REPO_DIR / sp
            sp.parent.mkdir(parents=True, exist_ok=True)
            with open(sp, 'wb') as f:
                dill.dump(ms.training_state, f)
            print(f'Весы модели сохранены: {sp}')

    # --- определение архитектуры модели по (обученным) весам ---
    obs = ms.constants.obs_size
    qd = ms.env.sys.qd_size()
    pm = ms.training_state.model_params['params']
    feat = int(pm['ed5']['bias'].shape[-1])
    prob = False
    if feat == qd:
        output_dim = qd
    elif feat == obs:
        output_dim = obs
    elif feat == qd + obs:
        output_dim, prob = qd, True
    elif feat == 2 * obs:
        output_dim, prob = obs, True
    else:
        raise SystemExit(f'не распознал output_dim: ed5={feat}, obs={obs}, qd={qd}')
    kind = ('mbpo (obs)' if output_dim == obs else 'ssrl (q, qdot)')
    print(f'output_dim={output_dim} [{kind}], probabilistic={prob}, '
          f'ensemble={pm["ed1"]["bias"].shape[0]}')

    c = ms.constants.replace(model_loss_horizon=int(cfg.model_eval.horizon))
    model_network = ssrl_networks.make_model_network(
        obs, output_dim,
        hidden_size=cfg.ssrl_model.hidden_size,
        ensemble_size=cfg.ssrl_model.ensemble_size,
        num_elites=cfg.ssrl_model.num_elites,
        probabilistic=prob)
    model_loss = ssrl_losses.make_losses(
        model_network, base.Scaler.transform, c,
        mean_loss_over_horizon=True, return_diagnostics=True)

    # --- выборка стартовых сегментов из буфера ---
    env_buffer = ms.env_buffer
    buffer_size = env_buffer.size(ms.env_buffer_state)
    data = ms.env_buffer_state.data[:buffer_size]
    all_transitions = env_buffer._unflatten_fn(data)
    dataset = base.Dataset(all_transitions, c.model_loss_horizon)
    num_samples = int(cfg.model_eval.num_samples)
    key = jax.random.PRNGKey(int(cfg.model_eval.seed))
    idxs = jax.random.randint(key, (num_samples,), minval=0,
                              maxval=len(dataset))
    test_transitions = dataset[idxs]
    print(f'Буфер: {buffer_size} переходов, выборка: {num_samples} '
          f'сегментов по {c.model_loss_horizon} шагов')

    # (ensemble, samples, horizon, dim) -> (samples, horizon, ensemble, dim)
    test_transitions = jax.tree_util.tree_map(
        lambda x: jp.tile(x[None], (c.model_ensemble_size,) + (1,) * x.ndim),
        test_transitions)
    test_transitions = jax.tree_util.tree_map(
        lambda x: jp.swapaxes(x, 0, 1), test_transitions)
    test_transitions = jax.tree_util.tree_map(
        lambda x: jp.swapaxes(x, 1, 2), test_transitions)

    params = ms.training_state.model_params
    model_params = dict(params)
    inner_params = model_params.pop('params')
    _, mean_loss, diag = jax.jit(model_loss)(
        inner_params, model_params,
        ms.training_state.scaler_params,
        test_transitions.observation,
        test_transitions.next_observation,
        test_transitions.action,
        test_transitions.discount)

    diag = jax.tree_util.tree_map(np.asarray, diag)
    steps = list(range(1, len(diag['mse']) + 1))

    # расхождение предсказаний членов ансамбля (неопределённость модели)
    def ensemble_disagreement():
        p_obs, p_act = base.Scaler.transform(
            test_transitions.observation, test_transitions.action,
            ms.training_state.scaler_params)
        x = jp.concatenate([p_obs, p_act], axis=-1)  # (b,h,E,in)
        pd = {'params': inner_params, **model_params}
        # apply ожидает x вида (E, in) -> обходим (b, h) двумя vmap
        means, _ = jax.vmap(jax.vmap(lambda xt: model_network.apply(pd, xt)))(x)
        # means: (b, h, E, out) -> std по ансамблю, среднее по выборке и осям
        return jp.mean(jp.std(means, axis=2), axis=(0, 2))
    try:
        disag = np.asarray(ensemble_disagreement())
    except Exception as e:  # noqa: BLE001
        print(f'расхождение ансамбля пропущено: {e}')
        disag = None

    # --- сохранение ---
    out = Path(cfg.model_eval.out_prefix) if cfg.model_eval.out_prefix else (
        REPO_DIR / 'model_error_curve')
    if not out.is_absolute():
        out = REPO_DIR / out
    csv_path = out.with_suffix('.csv')
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    keys = ['mse', 'norm_err', 'max_norm_err'] + (
        ['nll'] if 'nll' in diag else []) + (
        ['ens_disagreement'] if disag is not None else [])
    if disag is not None:
        diag['ens_disagreement'] = disag
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['step'] + keys)
        for i, s in enumerate(steps):
            w.writerow([s] + [f'{diag[k][i]:.8e}' for k in keys])
    print(f'CSV: {csv_path}')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].semilogy(steps, diag['mse'], 'o-', label='MSE')
    if 'nll' in diag:
        axes[0].semilogy(steps, diag['nll'], 's--', label='NLL')
    axes[0].set(xlabel='шаг прогноза', ylabel='ошибка (лог)')
    axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].semilogy(steps, diag['norm_err'], 'o-', label='norm err / dim')
    axes[1].semilogy(steps, diag['max_norm_err'], 'x:', label='max (p95-подобн.)')
    if disag is not None:
        axes[1].semilogy(steps, disag, '^-.', label='разброс ансамбля')
    axes[1].set(xlabel='шаг прогноза', ylabel='||ŝ−s||/dim (лог)')
    axes[1].legend(); axes[1].grid(alpha=.3)
    fig.suptitle('Ошибка длинного прогноза модели динамики '
                 f'(k={len(steps)}, {kind})')
    fig.tight_layout()
    png_path = out.with_suffix('.png')
    fig.savefig(png_path, dpi=150)
    print(f'PNG: {png_path}')

    print('\n шаг |      mse |  norm_err |' +
          ('      nll |' if 'nll' in diag else ''))
    for i, s in enumerate(steps):
        line = f'{s:4d} | {diag["mse"][i]:.3e} | {diag["norm_err"][i]:.3e} |'
        if 'nll' in diag:
            line += f' {diag["nll"][i]:.3e} |'
        print(line)


def add_kwargs_to_fn(partial_fn, **kwargs):
    for param in kwargs:
        partial_fn.keywords[param] = kwargs[param]
    return partial_fn


if __name__ == '__main__':
    evaluate()
