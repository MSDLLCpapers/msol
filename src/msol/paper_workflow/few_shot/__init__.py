"""Canonical few-shot protocols: pure support and whole-binary-system support."""

from importlib import import_module

__all__ = ["prepare_run", "run_shard", "assemble_run"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    value = getattr(import_module(".pipeline", __name__), name)
    globals()[name] = value
    return value
