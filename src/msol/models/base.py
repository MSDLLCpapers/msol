"""Shared base for every solubility model.

:class:`SolubilityModel` is a lean dataclass carrying the column-name conventions
shared across the codebase plus the ``fit`` / ``predict`` interface. There is a
single fit/predict stage (the old ``*_meta`` abstraction is gone). Every concrete
model in :mod:`msol.models` subclasses it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from msol.utils import canonicalize_smiles


def _load_solute_features(
    path: str, columns: tuple[str, ...] | None = None
) -> pd.DataFrame:
    """Read the per-solute feature CSV, canonicalize its SMILES key, dedup.

    ``columns`` optionally restricts to a curated subset (missing columns are
    silently ignored). The returned frame is indexed by canonical solute SMILES.
    """
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in ("compound_id",) if c in df.columns])
    df["_key"] = df["smiles"].map(canonicalize_smiles)
    df = df.drop(columns=["smiles"]).dropna(subset=["_key"])
    df = df.drop_duplicates(subset=["_key"], keep="first").set_index("_key")
    if columns is not None:
        keep = [c for c in columns if c in df.columns]
        df = df[keep]
    return df


# =============================================================================
# Base
# =============================================================================
@dataclass
class SolubilityModel:
    """Column-name conventions + the fit/predict interface shared by all models."""

    solute_smiles_column: str = "solute_smiles"
    solvent_smiles_columns: tuple[str, ...] = (
        "solvent_smiles_1",
        "solvent_smiles_2",
    )
    required_solvent_columns: tuple[str, ...] = ("solvent_smiles_1",)
    mole_fraction_columns: tuple[str, ...] = (
        "mole_fraction_1",
        "mole_fraction_2",
    )
    fraction_columns: tuple[str, ...] | None = None
    temperature_column: str = "temperature_K"
    solubility_column: str = "concentration (mol/L solvent)"

    def __post_init__(self):
        if len(self.solvent_smiles_columns) != len(self.mole_fraction_columns):
            raise ValueError(
                "Number of solvent smiles columns must match number of mole "
                "fraction columns."
            )
        self.solvent_smiles_columns = list(self.solvent_smiles_columns)
        self.mole_fraction_columns = list(self.mole_fraction_columns)
        if self.fraction_columns is None:
            self.fraction_columns = list(self.mole_fraction_columns)
        else:
            self.fraction_columns = list(self.fraction_columns)

    def fit(self, train: pd.DataFrame):
        raise NotImplementedError("Subclasses implement fit().")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict solubility (linear mol/L) for the rows in ``X``."""
        raise NotImplementedError("Subclasses implement predict().")

    @property
    def config(self) -> dict:
        return asdict(self)
