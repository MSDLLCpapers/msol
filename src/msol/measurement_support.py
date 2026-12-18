"""Shared genuine-pure-support schemas and retained-J inference.

The semi-empirical concentration conversion preserves its established convention.
Fusion Cycle uses positive_log_solubility instead: no epsilon floor or clipping.
These helpers do not load or fit a persisted model; AIR orchestration owns that
boundary and must supply an already verified leakage-safe owner model.
"""

import numpy as np
import pandas as pd

from msol.constants import (
    CONCENTRATION_COLUMN,
    ENDPOINT_COLUMNS_SRC,
    LOG_CONCENTRATION_CUTOFF,
    MOLE_FRACTION_COLUMNS,
    SOLUTE_COLUMN,
    SOLVENT_COLUMNS,
    SOLVENT_SYSTEM_COLUMN,
    TEMPERATURE_COLUMN,
)
from msol.jouyban_acree import curve_solvents, temperature_bin
from msol.pipeline import pooled_records, populate_endpoints


def add_concentration(points: pd.DataFrame) -> pd.DataFrame:
    """Restore linear mol/L for the established semi-empirical input schema."""
    points = points.copy()
    points[CONCENTRATION_COLUMN] = np.power(10.0, points["logS"].to_numpy(float))
    return points


def semi_log_solubility(concentrations: np.ndarray) -> np.ndarray:
    """Preserve the accepted UNIFAC/Lovette export convention, NaN-safe."""
    concentrations = np.asarray(concentrations, dtype=float)
    result = np.full(concentrations.shape, np.nan)
    finite = np.isfinite(concentrations)
    result[finite] = np.log10(
        np.clip(concentrations[finite], LOG_CONCENTRATION_CUTOFF, None)
    )
    return result


def positive_log_solubility(concentrations: np.ndarray) -> np.ndarray:
    """Physical FC concentrations: finite positive values with no log floor."""
    concentrations = np.asarray(concentrations, dtype=float)
    result = np.full(concentrations.shape, np.nan)
    valid = np.isfinite(concentrations) & (concentrations > 0)
    result[valid] = np.log10(concentrations[valid])
    return result


def pure_support_points(solute: str, measured: dict) -> pd.DataFrame:
    """One measured pure row per solvent/isotherm in the Lovette-safe schema.

    Solvent2 equals solvent1 at physical mole2=0, so the two-solvent id filter
    retains a pure support measurement. FC lookup must normalize solvent2 to an
    empty string and mole1=1; this fitting schema is not an FC binary cache key.
    """
    columns = [
        SOLUTE_COLUMN,
        SOLVENT_SYSTEM_COLUMN,
        *SOLVENT_COLUMNS,
        *MOLE_FRACTION_COLUMNS,
        TEMPERATURE_COLUMN,
        "f1",
        "logS",
        CONCENTRATION_COLUMN,
    ]
    rows = []
    for (identity, solvent, tbin), value in measured.items():
        if identity != solute or not np.isfinite(value):
            continue
        rows.append(
            {
                SOLUTE_COLUMN: solute,
                SOLVENT_SYSTEM_COLUMN: repr((solvent, solvent)),
                SOLVENT_COLUMNS[0]: solvent,
                SOLVENT_COLUMNS[1]: solvent,
                MOLE_FRACTION_COLUMNS[0]: 1.0,
                MOLE_FRACTION_COLUMNS[1]: 0.0,
                TEMPERATURE_COLUMN: float(tbin),
                "f1": 1.0,
                "logS": float(value),
                CONCENTRATION_COLUMN: float(np.power(10.0, value)),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def audit_pure_support(frame: pd.DataFrame, measured: dict, solutes):
    """Check endpoint medians against actual pure rows, never saved predictions.

    Inspect all source slots independently of binary packing/endpoint extraction.
    Return the contributing observations and their endpoint-level lineage so AIR
    receipts can prove which measurements entered J features/reconstruction.
    """
    frame = frame.loc[frame[SOLUTE_COLUMN].isin(solutes)].copy()
    solvent_columns = [f"solvent_smiles_{i}" for i in (1, 2, 3)]
    fraction_columns = [f"mole_fraction_{i}" for i in (1, 2, 3)]
    occupied = frame.reindex(columns=solvent_columns).notna()
    fractions = frame.reindex(columns=fraction_columns)
    active = occupied.to_numpy() & ~fractions.eq(0).to_numpy()
    pure = active.sum(axis=1) == 1
    observations = frame.loc[pure].copy()
    slots = active[pure].argmax(axis=1)
    observations["endpoint_solvent_smiles"] = observations.reindex(
        columns=solvent_columns
    ).to_numpy()[np.arange(len(observations)), slots]
    observations["endpoint_temperature_K"] = temperature_bin(
        observations[TEMPERATURE_COLUMN]
    )
    concentrations = observations[CONCENTRATION_COLUMN].to_numpy(float)
    if not np.isfinite(concentrations).all() or (concentrations < 0).any():
        raise ValueError(
            "Pure-support provenance requires finite nonnegative concentrations"
        )
    observations["endpoint_observation_logS"] = np.log10(
        np.clip(concentrations, LOG_CONCENTRATION_CUTOFF, None)
    )
    keys = [SOLUTE_COLUMN, "endpoint_solvent_smiles", "endpoint_temperature_K"]
    grouped = observations.groupby(keys, sort=True)
    audit = grouped.endpoint_observation_logS.agg(
        endpoint_logS="median", n_source_rows="size"
    ).reset_index()
    audit["source_row_ids"] = grouped.row_id.agg(
        lambda values: repr(sorted(values.astype(str)))
    ).to_numpy()
    canonical = dict(
        zip(audit[keys].itertuples(index=False, name=None), audit.endpoint_logS)
    )
    selected = {k: v for k, v in measured.items() if k[0] in solutes}
    if canonical.keys() != selected.keys() or any(
        not np.isclose(value, selected[key], atol=1e-12, rtol=0)
        for key, value in canonical.items()
    ):
        raise ValueError(
            "Measured support differs from independently audited true-pure rows"
        )
    observations = observations.merge(audit, on=keys, validate="many_to_one")
    return observations, audit


def augment_curve_endpoints(query_table: pd.DataFrame, measured: dict) -> pd.DataFrame:
    """Add measured pure endpoints to curve arrays solely for companion exports.

    Existing binary arrays and observed physical mf1 stay unchanged. Query-only
    scoring excludes the injected f1=0/1 rows using explicit endpoint flags.
    """
    table = query_table.copy()
    fractions, truths = [], []
    has_mf1 = "mf1" in table.columns
    physical_fractions = [] if has_mf1 else None
    for _, row in table.iterrows():
        solute = row[SOLUTE_COLUMN]
        first, second = curve_solvents(row[SOLVENT_SYSTEM_COLUMN])
        tbin = float(temperature_bin(np.array([row[TEMPERATURE_COLUMN]]))[0])
        f1 = list(np.asarray(row["f1"], dtype=float))
        mf1 = list(np.asarray(row["mf1"], dtype=float)) if has_mf1 else None
        log_s = list(np.asarray(row["logS"], dtype=float))
        if len(f1) != len(log_s) or (has_mf1 and len(mf1) != len(f1)):
            raise ValueError(
                "Query active/physical coordinates and truth differ in length"
            )
        for fraction, solvent in ((1.0, first), (0.0, second)):
            endpoint = measured.get((solute, solvent, tbin))
            if endpoint is not None and not any(np.isclose(f, fraction) for f in f1):
                f1.append(fraction)
                if has_mf1:
                    mf1.append(fraction)
                log_s.append(float(endpoint))
        order = np.argsort(f1)
        fractions.append(np.asarray(f1)[order])
        truths.append(np.asarray(log_s)[order])
        if has_mf1:
            physical_fractions.append(np.asarray(mf1)[order])
    table["f1"], table["logS"] = fractions, truths
    if has_mf1:
        table["mf1"] = physical_fractions
    return table


def predict_msol_few_shot(model, query_table, measured):
    """Retained leakage-safe J-model with measured endpoints; never a J refit."""
    query = populate_endpoints(
        query_table,
        "experimental",
        measured=measured,
        endpoint_columns=ENDPOINT_COLUMNS_SRC,
    )
    features = model.featurize(query, fit=False)
    j0, j1 = model.predict_j(features)
    return pooled_records(query, j0, j1, "query", model, J2=model.predict_j2(features))
