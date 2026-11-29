"""Сборка окружения Go1: MJX или прежний Brax generalized."""


def build_go1_env(backend: str, env_kwargs):
    """backend: 'mjx' или 'generalized'. env_kwargs — dict или DictConfig."""
    if not isinstance(env_kwargs, dict):
        from omegaconf import OmegaConf
        env_kwargs = OmegaConf.to_container(env_kwargs, resolve=True)
    env_kwargs = dict(env_kwargs)
    env_kwargs.pop('backend', None)
    if backend in ('mjx', 'mujoco'):
        from mjx_go1.env import Go1Mjx
        return Go1Mjx(**env_kwargs)
    if backend != 'generalized':
        raise ValueError(
            f'backend должен быть mjx или generalized, получено {backend}')
    from brax.envs.go1_go_fast import Go1GoFast
    return Go1GoFast(backend='generalized', **env_kwargs)
