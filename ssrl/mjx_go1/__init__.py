"""Go1 на MuJoCo MJX: физика для обучения SSRL и запуска в Colab."""

from mjx_go1.factory import build_go1_env
from mjx_go1.env import Go1Mjx

__all__ = ['Go1Mjx', 'build_go1_env']
