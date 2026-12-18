"""Shared persisted Direct features and binary/pure publication predictions.

The scientific descriptor pipeline is persisted separately from the estimator;
its cleaning function lives here so pickles never depend on __main__. Predictors
may be AutoGluon heads or real sklearn Pipelines returning NumPy arrays.
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from msol.constants import (
    CONCENTRATION_COLUMN,
    FRACTION_COLUMNS,
    FRACTION_TYPE,
    GRID_STEP,
    LOG_CONCENTRATION_CUTOFF,
    MOLE_FRACTION_COLUMNS_LIST,
    SOLUTE_COLUMN,
    SOLVENT_COLUMNS,
    SOLVENT_SYSTEM_COLUMN,
    TEMPERATURE_COLUMN,
)
from msol.descriptors import make_mixture_descriptor_transformer
from msol.jouyban_acree import curve_solvents
from msol.pipeline import explode_curve_points

SERIES = "AutoGluon-Direct"


def inf_to_nan(values):
    return np.where(np.isinf(values), np.nan, values)


def make_direct_descriptor_pipeline():
    return Pipeline(
        [
            (
                "descriptors",
                make_mixture_descriptor_transformer(
                    solvent_smiles_columns=SOLVENT_COLUMNS,
                    volume_fraction_columns=FRACTION_COLUMNS,
                    required_solvent_columns=[SOLVENT_COLUMNS[0]],
                    solute_smiles_column=SOLUTE_COLUMN,
                    n_jobs=-1,
                    cache_results=True,
                ),
            ),
            ("clean_inf", FunctionTransformer(inf_to_nan)),
            ("impute", SimpleImputer(strategy="median")),
        ]
    )


def transform_direct_points(points, descriptor_pipeline):
    """Apply the saved descriptor transform and preserve fitted feature names."""
    features = pd.DataFrame(descriptor_pipeline.transform(points))
    features.columns = [f"f{i}" for i in range(features.shape[1])]
    features[TEMPERATURE_COLUMN] = points[TEMPERATURE_COLUMN].to_numpy(dtype=float)
    return features


def format_direct_pure_points(frame):
    rows = []
    for _, row in frame.iterrows():
        log_s = float(
            np.log10(
                np.clip(
                    float(row[CONCENTRATION_COLUMN]), LOG_CONCENTRATION_CUTOFF, None
                )
            )
        )
        if not np.isfinite(log_s):
            raise ValueError("Nonfinite Direct pure-solvent observation")
        rows.append(
            {
                SOLUTE_COLUMN: row[SOLUTE_COLUMN],
                SOLVENT_COLUMNS[0]: row[SOLVENT_COLUMNS[0]],
                SOLVENT_COLUMNS[1]: None,
                MOLE_FRACTION_COLUMNS_LIST[0]: 1.0,
                MOLE_FRACTION_COLUMNS_LIST[1]: 0.0,
                FRACTION_COLUMNS[0]: 1.0,
                FRACTION_COLUMNS[1]: 0.0,
                TEMPERATURE_COLUMN: float(row[TEMPERATURE_COLUMN]),
                "f1": 1.0,
                "logS": log_s,
            }
        )
    return pd.DataFrame(rows)


def _predictions(points, descriptor_pipeline, predictor):
    values = np.asarray(
        predictor.predict(transform_direct_points(points, descriptor_pipeline)),
        dtype=float,
    )
    if values.shape != (len(points),) or not np.isfinite(values).all():
        raise ValueError("Direct predictions must be finite and cover every point")
    return values


def direct_prediction_records(table, descriptor_pipeline, predictor, seed, fold):
    """Score curve tables, or formatted pure points, in the shared long schema."""
    if table.empty:
        return []
    pure = SOLVENT_SYSTEM_COLUMN not in table.columns
    points = table if pure else explode_curve_points(table)[0]
    values = _predictions(points, descriptor_pipeline, predictor)
    records = []
    for (_, row), value in zip(points.iterrows(), values):
        records.append(
            {
                "seed": seed,
                "fold": fold,
                "solute_smiles": row[SOLUTE_COLUMN],
                "solvent_system": row[SOLVENT_COLUMNS[0]]
                if pure
                else row[SOLVENT_SYSTEM_COLUMN],
                "temperature_K": float(row[TEMPERATURE_COLUMN]),
                "f1": float(row["f1"]),
                "mf1": float(row[MOLE_FRACTION_COLUMNS_LIST[0]]),
                "logS_true": float(row["logS"]),
                "logS_pred": float(value),
                "measurement_type": "pure" if pure else "binary",
                "series": SERIES,
            }
        )
    if not np.isfinite([r["logS_true"] for r in records]).all():
        raise ValueError("Nonfinite Direct observations")
    return records


def direct_grid_records(table, descriptor_pipeline, predictor, seed, fold):
    """Dense active-coordinate grid with physically converted mole fractions."""
    from msol.paper_workflow.evaluation import active_to_mole_fractions

    rows = []
    for _, row in table.iterrows():
        solvent1, solvent2 = curve_solvents(row[SOLVENT_SYSTEM_COLUMN])
        for fraction in np.arange(0.0, 1.0 + GRID_STEP / 2, GRID_STEP):
            rows.append(
                {
                    SOLUTE_COLUMN: row[SOLUTE_COLUMN],
                    SOLVENT_SYSTEM_COLUMN: row[SOLVENT_SYSTEM_COLUMN],
                    SOLVENT_COLUMNS[0]: solvent1,
                    SOLVENT_COLUMNS[1]: solvent2,
                    TEMPERATURE_COLUMN: float(row[TEMPERATURE_COLUMN]),
                    "f1": float(fraction),
                    FRACTION_COLUMNS[0]: float(fraction),
                    FRACTION_COLUMNS[1]: 1.0 - float(fraction),
                }
            )
    if not rows:
        return []
    points = active_to_mole_fractions(pd.DataFrame(rows), FRACTION_TYPE)
    values = _predictions(points, descriptor_pipeline, predictor)
    return [
        {
            "seed": seed,
            "fold": fold,
            "solute_smiles": row[SOLUTE_COLUMN],
            "solvent_system": row[SOLVENT_SYSTEM_COLUMN],
            "temperature_K": float(row[TEMPERATURE_COLUMN]),
            "f1": float(row["f1"]),
            "mf1": float(row[MOLE_FRACTION_COLUMNS_LIST[0]]),
            "logS": float(value),
            "series": SERIES,
        }
        for (_, row), value in zip(points.iterrows(), values)
    ]
