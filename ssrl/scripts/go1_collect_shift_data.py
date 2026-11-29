"""Сбор данных в сдвинутой среде (другое трение/жёсткость контакта).

Катает записанный SAC-политикой (из ssrl_state.pkl) эпизоды в env с
изменёнными параметрами и сохраняет переходы в pkl для
go1_model_error_eval.py (model_eval.dataset_pkl=...).

Запуск из каталога ssrl/ :
    python scripts/go1_collect_shift_data.py ^
        model_eval.data_path="outputs\\...\\ssrl_state.pkl" ^
        shift_collect.out_path="C:\\...\\shift_data.pkl"
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dill
import hydra
from omegaconf import DictConfig

REPO_DIR = Path.cwd()


@hydra.main(config_path='configs', config_name='go1', version_base=None)
def collect(cfg: DictConfig):
    import jax
    from flax import linen
    from jax import numpy as jp
    import numpy as np

    from brax.training.agents.sac2 import networks as sac_networks
    from mjx_go1.factory import build_go1_env

    sc = cfg.shift_collect
    data_path = Path(cfg.model_eval.data_path)
    if not data_path.is_absolute():
        data_path = REPO_DIR / data_path
    out_path = Path(sc.out_path)
    if not out_path.is_absolute():
        out_path = REPO_DIR / out_path

    # --- окружение со сдвигом ---
    from omegaconf import OmegaConf
    overrides = json.loads(sc.overrides) if sc.overrides else {}
    env_kwargs = OmegaConf.to_container(cfg.env_ssrl, resolve=True)
    env_kwargs.update(overrides)
    print('env kwargs:', {k: v for k, v in overrides.items()})
    env_raw = build_go1_env(str(cfg.get('backend', 'mjx')), env_kwargs)
    from brax.envs.wrappers.training import FrameStackWrapper
    env = FrameStackWrapper(env_raw, int(cfg.common.obs_history_length))
    obs_stack_size = env_raw.observation_size * int(
        cfg.common.obs_history_length)

    # --- политика из ssrl_state.pkl ---
    with open(data_path, 'rb') as f:
        state = dill.load(f)
    sac_ts = state[1] if isinstance(state, tuple) else state.sac_state.training_state
    activation = {
        'swish': linen.swish, 'tanh': linen.tanh}[cfg.actor_network.activation]

    def normalize(x, y):
        return x

    sac_network = sac_networks.make_sac_networks(
        obs_stack_size, env.action_size,
        preprocess_observations_fn=normalize,
        hidden_layer_sizes=(
            (cfg.actor_network.hidden_size,) * cfg.actor_network.hidden_layers),
        activation=activation,
        policy_max_std=cfg.actor_network.max_std)
    params = (sac_ts.normalizer_params, sac_ts.policy_params)
    policy = sac_networks.make_inference_fn(sac_network)(
        params, deterministic=bool(sc.deterministic))

    # --- сбор переходов ---
    reset_fn = jax.jit(env.reset)
    step_fn = jax.jit(env.step)
    policy_fn = jax.jit(lambda o, k: policy(o, k)[0])
    key = jax.random.PRNGKey(int(sc.seed))
    rows = {k: [] for k in ('observation', 'action', 'reward', 'discount',
                            'next_observation')}
    n_episodes, ep_len = int(sc.num_episodes), int(sc.episode_length)
    for ep in range(n_episodes):
        key, k0, k1 = jax.random.split(key, 3)
        k = jax.random.fold_in(k0, ep)
        s = reset_fn(k)
        ep_reward, steps = 0.0, 0
        for t in range(ep_len):
            a = policy_fn(s.obs, jax.random.fold_in(k1, t))
            s_next = step_fn(s, a)
            rows['observation'].append(np.asarray(s.obs, np.float32))
            rows['action'].append(np.asarray(a, np.float32))
            rows['reward'].append(float(s_next.reward))
            rows['discount'].append(float(1.0 - s_next.done))
            rows['next_observation'].append(np.asarray(s_next.obs, np.float32))
            ep_reward += float(s_next.reward)
            steps += 1
            s = s_next
        print(f'эпизод {ep + 1}/{n_episodes}: reward={ep_reward:.0f}, '
              f'steps={steps}, done={float(s.done):.0f}', flush=True)

    # --- сохранение ---
    out = {k: np.stack(v) for k, v in rows.items()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'wb') as f:
        dill.dump(out, f)
    print(f'Сохранено {len(out["reward"])} переходов -> {out_path}')


if __name__ == '__main__':
    collect()
