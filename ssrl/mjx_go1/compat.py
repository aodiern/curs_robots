"""Совместимость MJX 3.13 со старым JAX (в Colab и в локальном venv)."""


def ensure_mjx_importable() -> None:
    """MJX 3.13 аннотирует jax.tree_util.KeyPath, которого нет в JAX 0.4.30."""
    import jax.tree_util as tree_util

    if not hasattr(tree_util, 'KeyPath'):
        tree_util.KeyPath = tuple
    if not hasattr(tree_util, 'SequenceKey'):
        class SequenceKey:
            pass
        tree_util.SequenceKey = SequenceKey
    if not hasattr(tree_util, 'GetAttrKey'):
        class GetAttrKey:
            def __init__(self, name):
                self.name = name
        tree_util.GetAttrKey = GetAttrKey
