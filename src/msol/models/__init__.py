"""Solubility models for binary-solvent Jouyban-Acree (JA) prediction.

One module per model class, all subclassing :class:`SolubilityModel` (a lean
dataclass base with a single ``fit`` / ``predict`` stage -- the old ``*_meta``
abstraction is gone). This package re-exports every public name so callers keep
importing from :mod:`msol.models` regardless of which file a model lives in:

- :class:`SolubilityModel` (``base``) -- shared column conventions + interface.
- :class:`MSol` / :func:`production_msol` / :class:`AutoGluonEndpoint` (``msol``) --
  the AutoGluon-based JA model and its pure-solvent endpoint regressor (optionally
  support-anchored per solute for few-shot use via its ``set_support``).
- :class:`FusionCycle` (``fusion_cycle``) -- the external thermodynamic model.
- :class:`Unifac` (``unifac``) -- DynoChem Regressed UNIFAC (few-shot only).
- :class:`Lovette` (``lovette``) -- Hansen-parameter sigmoid (few-shot only).
"""

from importlib import import_module

_MODULES = {
    "SolubilityModel": "base",
    "MSol": "msol",
    "production_msol": "msol",
    "AutoGluonEndpoint": "msol",
    "FusionCycle": "fusion_cycle",
    "Unifac": "unifac",
    "Lovette": "lovette",
}


def __getattr__(name):
    module = _MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "SolubilityModel",
    "MSol",
    "production_msol",
    "AutoGluonEndpoint",
    "FusionCycle",
    "Unifac",
    "Lovette",
]
