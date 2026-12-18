"""Self-contained snapshot builder for the Jouyban-Acree solubility benchmark.

Builds ``data/05_model_input/benchmark_snapshot.csv`` from raw data
(``data/01_raw``) using ``scripts/00_export_snapshot.py``.

Four public sources (``allen``, ``bigsol_v2_clean``, ``mixture_sol_db``,
``etc``) are built from raw data.

Each source has a builder that produces a source-native frame. The shared
:func:`clean_source` applies the configured filters, and :func:`build_snapshot`
merges, deduplicates, and returns the 18-column snapshot.

The shipped snapshot is **not** byte-reproducible from the current upstream data
(the raw datasets have drifted since it was generated); verification is
structural + ballpark, not exact-match.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Collection
from dataclasses import dataclass, field, replace
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from msol.constants import (
    CONCENTRATION_COLUMN,
    CONCENTRATION_RANGE_G_PER_LITRE,
    DEDUP_COLUMNS,
    EXCLUDE_SOLUTES,
    MIN_CURVE_POINTS,
    MIXTURE_SOL_DB_EXCLUDE_DOIS,
    MOLE_FRACTION_COLUMNS_3,
    RAW_DATA_DIR,
    SHAPE_TEMPERATURE_RANGE_K,
    SNAPSHOT_COLUMNS,
    SOLUTE_COLUMN,
    SOLVATION_COLUMNS,
    SOLVENT_SMILES_COLUMNS_3,
    SOLVENT_SYSTEM_COLUMN,
    SOURCE_SPECS,
    SOURCES,
    TEMPERATURE_COLUMN,
)
from msol.jouyban_acree import (
    fit_ja_per_system,
    tag_binary_curves_by_reversal,
    tag_binary_curves_by_shape,
    temperature_bin,
)
from msol.pipeline import load_pure_endpoints
from msol.utils import canonicalize_smiles, get_density, get_mw, get_solvent_systems

logger = logging.getLogger(__name__)

# Concentration-in-g/L column name (intermediate; used only by the g/L range filter).
_CONCENTRATION_G_L_COLUMN = "concentration (g/L solvent)"
_FULLY_DISSOLVED_COLUMN = "fully_dissolved"


@dataclass
class SourceSpec:
    """Per-source cleaning configuration.

    Structural fields (column names) are tied to a source's builder output; the
    threshold fields are overridden per source from ``constants.SOURCE_SPECS``.
    """

    name: str
    solvent_smiles_columns: list[str]
    mole_fraction_columns: list[str]
    concentration_column: str
    solute_smiles_column: str = "solute_smiles"
    temperature_column: str = "temperature (degC)"
    fully_dissolved_column: str | None = None
    exclude_systems: list[list] | None = None
    canonicalize_solute_smiles: bool = True
    canonicalize_solvent_smiles: bool = True
    exclude_solute_mixtures: bool = True
    remove_charged_species: bool = True
    make_fully_dissolved_float: bool = False
    fully_dissolved_cutoff: float = 100.0
    max_fully_dissolved_fraction: float | None = None
    dropna_concentration: bool = True
    min_data_per_solute: int = 40
    min_solvent_systems_per_solute: int = 8
    min_binary_system_samples: int = 3
    concentration_range_g_per_liter: tuple[float | None, float | None] | None = field(
        default_factory=lambda: CONCENTRATION_RANGE_G_PER_LITRE
    )
    concentration_range_mol_per_liter: tuple[float | None, float | None] | None = None


def _temperature_monotonicity_filter(
    df: pd.DataFrame,
    system: pd.Series,
    conc_col: str,
    temp_col: str,
) -> pd.DataFrame:
    """Drop systems whose solubility is not monotone-increasing in temperature.

    A system (as keyed by ``system``, a
    Series positionally aligned to ``df``) is kept iff it has a single point, OR a
    single temperature with multiple concentrations, OR more than one point across
    more than one temperature with a monotonically-increasing solubility-vs-temp
    ordering.
    """
    df = df.copy()
    df["_system"] = system.to_numpy()
    keep = []
    for name, group in df.groupby("_system"):
        n_temps = group[temp_col].unique().size
        if (
            (
                len(group) > 1
                and n_temps > 1
                and group.sort_values(temp_col)[conc_col].is_monotonic_increasing
            )
            or len(group) == 1
            or (n_temps == 1 and group[conc_col].unique().size > 1)
        ):
            keep.append(name)
    return df[df["_system"].isin(keep)].drop(columns="_system")


def build_allen(raw_dir: Path) -> pd.DataFrame:
    """Convert the Allen dataset into a binary-mixture frame.

    Drops lab measurements, joins drug/solvent SMILES, fills weight/mole fractions
    via solvent MWs, computes a weight-fraction-averaged mixture density, and
    converts ``Solubility (mol/mol)`` to mol/L solvent.
    """
    solub = pd.read_csv(raw_dir / "allen_dataset_raw_solubility.csv")
    drugs = pd.read_csv(raw_dir / "allen_dataset_raw_drugs.csv")
    solvents = pd.read_csv(raw_dir / "allen_dataset_raw_solvents.csv")

    df = solub[solub["DOI"] != "Lab"]
    df = (
        df.merge(drugs[["Drug", "SMILES"]], on="Drug", how="left")
        .rename(columns={"SMILES": "solute_smiles"})
        .merge(
            solvents[["Solvent", "SMILES"]],
            left_on="Solvent_1",
            right_on="Solvent",
            how="left",
        )
        .drop("Solvent", axis=1)
        .rename(columns={"SMILES": "solvent_smiles_1"})
        .merge(
            solvents[["Solvent", "SMILES"]],
            left_on="Solvent_2",
            right_on="Solvent",
            how="left",
        )
        .drop("Solvent", axis=1)
        .rename(columns={"SMILES": "solvent_smiles_2"})
        .dropna(subset="Solubility (mol/mol)")
    )
    for col in ["solute_smiles", "solvent_smiles_1", "solvent_smiles_2"]:
        df[col] = df[col].apply(canonicalize_smiles)
    df = df.dropna(subset="solute_smiles")

    df["solvent_mw"] = df["solvent_smiles_1"].apply(get_mw)
    df["solvent2_mw"] = df["solvent_smiles_2"].apply(get_mw)

    weight_fracs = (df["Solvent_1_mol_fraction"] * df["solvent_mw"]) / (
        (df["Solvent_1_mol_fraction"] * df["solvent_mw"])
        + ((1 - df["Solvent_1_mol_fraction"]) * df["solvent2_mw"])
    )
    df["Solvent_1_weight_fraction"] = df["Solvent_1_weight_fraction"].fillna(
        weight_fracs
    )
    mole_fracs = (df["Solvent_1_weight_fraction"] / df["solvent_mw"]) / (
        (df["Solvent_1_weight_fraction"] / df["solvent_mw"])
        + ((1 - df["Solvent_1_weight_fraction"]) / df["solvent2_mw"])
    )
    df["Solvent_1_mol_fraction"] = df["Solvent_1_mol_fraction"].fillna(mole_fracs)
    df["Solvent_2_mol_fraction"] = 1.0 - df["Solvent_1_mol_fraction"]

    # Density uses the raw Kelvin temperature column ("Temperature (K)").
    df["solvent_density_g_cm3"] = df.apply(
        get_density,
        axis=1,
        solvent_col="solvent_smiles_1",
        mw_column="solvent_mw",
        temperature_column="Temperature (K)",
    )
    df["solvent2_density_g_cm3"] = df.apply(
        get_density,
        axis=1,
        solvent_col="solvent_smiles_2",
        mw_column="solvent2_mw",
        temperature_column="Temperature (K)",
    )
    df["mixture_density_g_cm3"] = df["solvent_density_g_cm3"] * df[
        "Solvent_1_weight_fraction"
    ] + df["solvent2_density_g_cm3"] * (1 - df["Solvent_1_weight_fraction"])

    x1 = df["Solvent_1_mol_fraction"]
    x2 = 1.0 - x1
    df["solubility_mol_per_litre"] = (
        df["Solubility (mol/mol)"]
        / (x1 * df["solvent_mw"] + x2 * df["solvent2_mw"])
        * df["mixture_density_g_cm3"]
        * 1000
    )
    df["temperature (degC)"] = df["Temperature (K)"] - 273.15

    cols = [
        "solute_smiles",
        "solvent_smiles_1",
        "solvent_smiles_2",
        "Solvent_1_mol_fraction",
        "Solvent_2_mol_fraction",
        "temperature (degC)",
        "solubility_mol_per_litre",
    ]
    return df.dropna(subset="solubility_mol_per_litre")[cols]


def build_bigsol(raw_dir: Path) -> pd.DataFrame:
    """Convert BigSolDB 2.0 into a pure-solvent source frame.

    Converts ``Solubility(mole_fraction)`` to mol/L solvent via solvent MW +
    density, tags ``mole_fraction_1 = 1.0`` (single-solvent), then applies the
    temperature-monotonicity filter keyed on ``solute.solvent``.
    """
    df = pd.read_csv(raw_dir / "BigSolDBv2.0.csv")
    df = df.rename(
        columns={
            "SMILES_Solute": "solute_smiles",
            "SMILES_Solvent": "solvent_smiles",
            "Temperature_K": "temperature_K",
        }
    ).dropna(subset="Solubility(mol/L)")
    df["solute_smiles"] = df["solute_smiles"].apply(canonicalize_smiles)
    df["solvent_smiles"] = df["solvent_smiles"].apply(canonicalize_smiles)
    df["solvent_mw"] = df["solvent_smiles"].apply(get_mw)
    # get_density prefers DIPPR over CSV interpolation when both are available.
    df["density_g_cm3"] = df.apply(
        get_density,
        axis=1,
        solvent_col="solvent_smiles",
        mw_column="solvent_mw",
        temperature_column="temperature_K",
    )
    df["solubility_mol_per_litre"] = (
        df["Solubility(mole_fraction)"] / df["solvent_mw"] * df["density_g_cm3"] * 1000
    )
    df["mole_fraction_1"] = 1.0
    df["temperature (degC)"] = df["temperature_K"] - 273.15

    system = df["solute_smiles"] + "." + df["solvent_smiles"]
    df = _temperature_monotonicity_filter(
        df, system, "solubility_mol_per_litre", "temperature_K"
    )
    cols = [
        "solute_smiles",
        "solvent_smiles",
        "mole_fraction_1",
        "temperature (degC)",
        "solubility_mol_per_litre",
    ]
    return df[cols]


def build_mixture_sol_db(raw_dir: Path) -> pd.DataFrame:
    """Convert MixtureSolDB into a binary-mixture source frame.

    Normalizes composition to mole fraction (mass-fraction rows converted via
    solvent MWs), computes an ideal-mixing mixture density, converts
    ``Solubility(mole_fraction)`` to mol/L solvent, then applies the
    temperature-monotonicity filter keyed on ``solute.solv1.solv2@round(mf1, 3)``.
    Rows with the native ``-`` unknown-solvent marker are excluded before any
    chemical conversion; the vendored raw file is left unchanged.
    """
    mdf = pd.read_csv(raw_dir / "MixtureSolDB.csv")
    # Drop excluded literature sources (matched on the raw ``Source`` DOI column)
    # before any conversion.
    if "Source" in mdf.columns and MIXTURE_SOL_DB_EXCLUDE_DOIS:
        mdf = mdf[~mdf["Source"].isin(MIXTURE_SOL_DB_EXCLUDE_DOIS)]
    unknown_solvent = mdf[["SMILES_Solvent1", "SMILES_Solvent2"]].eq("-").any(axis=1)
    logger.info(
        "MixtureSolDB: excluding %d rows with '-' solvent SMILES.",
        int(unknown_solvent.sum()),
    )
    mdf = mdf.loc[~unknown_solvent].copy()
    mdf = mdf.rename(
        columns={
            "SMILES_Solute": "solute_smiles",
            "SMILES_Solvent1": "solvent_smiles_1",
            "SMILES_Solvent2": "solvent_smiles_2",
            "Temperature_K": "temperature_K",
        }
    )
    for col in ["solute_smiles", "solvent_smiles_1", "solvent_smiles_2"]:
        mdf[col] = mdf[col].apply(canonicalize_smiles)

    mdf["solvent_1_mw"] = mdf["solvent_smiles_1"].apply(get_mw)
    mdf["solvent_2_mw"] = mdf["solvent_smiles_2"].apply(get_mw)

    f1 = mdf["Fraction_Solvent1"].astype(float)
    is_mass = mdf["Fraction_Type"] == "mass"
    n1_mass = f1 / mdf["solvent_1_mw"]
    n2_mass = (1.0 - f1) / mdf["solvent_2_mw"]
    mf1_from_mass = n1_mass / (n1_mass + n2_mass)
    mdf["mole_fraction_1"] = np.where(is_mass, mf1_from_mass, f1)
    mdf["mole_fraction_2"] = 1.0 - mdf["mole_fraction_1"]

    mdf["rho1"] = mdf.apply(
        get_density,
        axis=1,
        solvent_col="solvent_smiles_1",
        mw_column="solvent_1_mw",
        temperature_column="temperature_K",
    )
    mdf["rho2"] = mdf.apply(
        get_density,
        axis=1,
        solvent_col="solvent_smiles_2",
        mw_column="solvent_2_mw",
        temperature_column="temperature_K",
    )

    mf1, mf2 = mdf["mole_fraction_1"], mdf["mole_fraction_2"]
    mw1, mw2 = mdf["solvent_1_mw"], mdf["solvent_2_mw"]
    # Zero-fraction components are dropped from the sums so a missing MW on an
    # absent solvent does not poison pure-solvent rows.
    term1 = np.where(mf1 > 0, mf1 * mw1, 0.0)
    term2 = np.where(mf2 > 0, mf2 * mw2, 0.0)
    mbar = term1 + term2
    w1 = term1 / mbar
    w2 = term2 / mbar
    inv_rho = np.where(mf1 > 0, w1 / mdf["rho1"], 0.0) + np.where(
        mf2 > 0, w2 / mdf["rho2"], 0.0
    )
    rho_mix = 1.0 / inv_rho

    mdf["concentration (mol/L solvent)"] = (
        mdf["Solubility(mole_fraction)"] * rho_mix * 1000.0 / mbar
    )
    mdf["temperature (degC)"] = mdf["temperature_K"] - 273.15

    mdf = mdf[
        np.isfinite(mdf["concentration (mol/L solvent)"])
        & (mdf["concentration (mol/L solvent)"] > 0)
    ]
    system = (
        mdf["solute_smiles"]
        + "."
        + mdf["solvent_smiles_1"]
        + "."
        + mdf["solvent_smiles_2"]
        + "@"
        + mdf["mole_fraction_1"].round(3).astype(str)
    )
    mdf = _temperature_monotonicity_filter(
        mdf, system, "concentration (mol/L solvent)", "temperature_K"
    )
    cols = [
        "solute_smiles",
        "solvent_smiles_1",
        "solvent_smiles_2",
        "mole_fraction_1",
        "mole_fraction_2",
        "temperature (degC)",
        "concentration (mol/L solvent)",
    ]
    return mdf[cols]


def build_etc(raw_dir: Path) -> pd.DataFrame:
    """Convert the Lovette/ETC dataset into a source frame.

    Reads the pre-existing intermediate ``extracted_data_lovette.csv`` +
    ``lovette_compounds.json``, maps ``compound_id`` to SMILES, converts g/L to
    mol/L via solute MW, maps solvent ids to SMILES, and converts vol% to mole
    fraction via solvent densities + MWs.
    """
    df = pd.read_csv(raw_dir / "extracted_data_lovette.csv")
    with open(raw_dir / "lovette_compounds.json") as f:
        compounds = json.load(f)
    id_to_smiles = {
        c["id"]: (c["smiles"][0] if c["smiles"] else None) for c in compounds
    }
    df["solute_smiles"] = df["compound_id"].map(id_to_smiles)
    df["mw"] = df["solute_smiles"].apply(lambda x: get_mw(x) if pd.notna(x) else None)
    df["concentration (mol/L solvent)"] = df["concentration (g/L solvent)"] / df["mw"]

    # The vendored raw solvent_data.csv carries the ``id`` column build_etc needs.
    solvent_df = pd.read_csv(raw_dir / "solvent_data.csv")
    for original_col, new_col in [
        ("solvent_id", "solvent_smiles_1"),
        ("solvent2_id", "solvent_smiles_2"),
    ]:
        df[new_col] = df[original_col].map(solvent_df.set_index("id")["smiles"])

    df["volume_fraction_1"] = df["vol% solvent1"] / 100.0
    df["volume_fraction_2"] = 1.0 - df["volume_fraction_1"]
    df["temperature_K"] = (
        pd.to_numeric(df["temperature (degC)"], errors="coerce") + 273.15
    ).astype(float)
    for col in ["solvent_smiles_1", "solvent_smiles_2"]:
        df[col + "_mw"] = df[col].apply(get_mw)
        df[col + "_density"] = df.apply(
            get_density,
            axis=1,
            solvent_col=col,
            mw_column=col + "_mw",
            temperature_column="temperature_K",
        )
    df["mole_fraction_1"] = (
        df["volume_fraction_1"]
        * df["solvent_smiles_2_density"]
        * df["solvent_smiles_2_mw"]
    ) / (
        df["volume_fraction_1"]
        * df["solvent_smiles_2_density"]
        * df["solvent_smiles_2_mw"]
        + df["volume_fraction_2"]
        * df["solvent_smiles_1_density"]
        * df["solvent_smiles_1_mw"]
    )
    df["mole_fraction_2"] = 1.0 - df["mole_fraction_1"]

    cols = [
        "solute_smiles",
        "solvent_smiles_1",
        "solvent_smiles_2",
        "mole_fraction_1",
        "mole_fraction_2",
        "temperature (degC)",
        "concentration (mol/L solvent)",
    ]
    return df[cols]


# Standard (benchmark) column names the cleaned frame emits.
_STD_SOLVENT_COLUMNS = list(SOLVENT_SMILES_COLUMNS_3)
_STD_MOLE_FRACTION_COLUMNS = list(MOLE_FRACTION_COLUMNS_3)


def clean_source(
    df: pd.DataFrame,
    spec: SourceSpec,
    exclude_solutes: list[str] | None = None,
    trace: list[tuple[str, int]] | None = None,
) -> pd.DataFrame:
    """Apply configured cleaning to one source-native frame.

    Faithful port of ``load_data`` (minus the Hydra/config wiring): tags the
    source, canonicalizes solute + solvent SMILES, excludes solutes / solute
    mixtures / charged species, converts temperature to K, computes g/L, aligns
    solvent columns, drops rows whose mole fractions do not sum to 1, applies
    ``exclude_systems`` / ``fully_dissolved`` handling / the concentration-range
    filters, and enforces the per-solute count thresholds. Emits the standard
    benchmark columns (``source``, ``solute_smiles``, solvent SMILES,
    ``solvent_system``, mole fractions, ``temperature_K``, ``fully_dissolved``,
    concentration, solvation columns).

    When ``trace`` is provided, ``(stage_label, len(df))`` is appended after every
    filtering stage (including no-op stages, which carry the count through
    unchanged) so callers can build a per-stage survival waterfall. When ``trace``
    is ``None`` (the default) this is a pure no-op and behavior is byte-identical.
    """
    df = df.copy()
    df["source"] = spec.name
    for col in SOLVATION_COLUMNS:
        df[col] = np.nan

    def _rec(label: str) -> None:
        if trace is not None:
            trace.append((label, len(df)))

    _rec("input")

    # --- Solute SMILES ---
    df["solute_smiles"] = df[spec.solute_smiles_column]
    if spec.canonicalize_solute_smiles:
        df["solute_smiles"] = df["solute_smiles"].apply(canonicalize_smiles)
    df = df[df["solute_smiles"].notna() & (df["solute_smiles"] != "")]
    _rec("canonicalize_solute_smiles")

    excl = exclude_solutes if exclude_solutes is not None else []
    if spec.canonicalize_solute_smiles:
        excl = [canonicalize_smiles(s) for s in excl]
    df = df[~df["solute_smiles"].isin(excl)]
    _rec("exclude_solutes")

    if spec.exclude_solute_mixtures:
        df = df[df["solute_smiles"].str.split(".").apply(lambda x: len(x) == 1)]
    _rec("exclude_solute_mixtures")

    # --- Temperature -> K ---
    df["temperature_K"] = df[spec.temperature_column] + 273.15

    # --- g/L column (needed for the g/L range filter) ---
    if spec.concentration_range_g_per_liter is not None:
        mw = df["solute_smiles"].map(get_mw)
        df[_CONCENTRATION_G_L_COLUMN] = df[spec.concentration_column] * mw

    # --- Solvent SMILES: canonicalize + rename onto standard columns ---
    for orig_solvent, new_solvent, orig_mf, new_mf in zip(
        spec.solvent_smiles_columns,
        _STD_SOLVENT_COLUMNS,
        spec.mole_fraction_columns,
        _STD_MOLE_FRACTION_COLUMNS,
    ):
        if spec.canonicalize_solvent_smiles:
            df[orig_solvent] = df[orig_solvent].apply(canonicalize_smiles)
        df = df.rename(columns={orig_solvent: new_solvent, orig_mf: new_mf})

    mole_fraction_cols = [c for c in _STD_MOLE_FRACTION_COLUMNS if c in df.columns]
    solvent_smiles_cols = [c for c in _STD_SOLVENT_COLUMNS if c in df.columns]

    # Align solvent columns: 0-fraction <-> NaN-SMILES round-trip.
    if len(solvent_smiles_cols) > 1:
        for i, solvent_col in enumerate(solvent_smiles_cols):
            nan_mask = df[solvent_col].isna()
            df.loc[nan_mask, solvent_col] = None
            df.loc[nan_mask, mole_fraction_cols[i]] = 0.0
            zero_mask = df[mole_fraction_cols[i]] == 0.0
            df.loc[zero_mask, solvent_col] = None

    # Drop rows whose mole fractions do not sum to 1.
    fraction_sum = df[mole_fraction_cols].sum(axis=1)
    df = df[(fraction_sum - 1.0).abs() < 1e-2]
    _rec("mole_fraction_sum")
    # Promote solvent_2 into slot 1 when slot 1 was zeroed by the alignment above.
    if len(solvent_smiles_cols) >= 2:
        promote = df[solvent_smiles_cols[0]].isna() & df[solvent_smiles_cols[1]].notna()
        df.loc[promote, solvent_smiles_cols[0]] = df.loc[
            promote, solvent_smiles_cols[1]
        ]
        df.loc[promote, mole_fraction_cols[0]] = df.loc[promote, mole_fraction_cols[1]]
        df.loc[promote, solvent_smiles_cols[1]] = None
        df.loc[promote, mole_fraction_cols[1]] = 0.0
    df = df[df[solvent_smiles_cols[0]].notna()]
    _rec("drop_null_first_solvent")

    # Remove charged species (solute + solvents).
    if spec.remove_charged_species:
        for col in ["solute_smiles", *solvent_smiles_cols]:
            # Formal SMILES charges occur inside bracket atoms (for example,
            # ``[N+]`` or ``[O-]``). A bare ``-`` is also valid bond syntax,
            # such as ``c(-n1...)``; treating it as a charge incorrectly
            # Excluding neutral compounds would change the benchmark.
            df = df[~df[col].str.contains(r"\[[^\]]*[+-][^\]]*\]", na=False)]
    _rec("remove_charged_species")

    # Exclude explicit (solute, solvent-system) systems.
    if spec.exclude_systems is not None:
        for exclude_system in spec.exclude_systems:
            if len(exclude_system) == 2:
                solute_smiles, solvent_system = exclude_system
                temperature_k = None
            elif len(exclude_system) == 3:
                solute_smiles, solvent_system, temperature_k = exclude_system
            else:
                continue
            if spec.canonicalize_solute_smiles:
                solute_smiles = canonicalize_smiles(solute_smiles)

            if "." in solvent_system:
                solv1, solv2 = solvent_system.split(".")
                if spec.canonicalize_solvent_smiles:
                    solv1 = canonicalize_smiles(solv1)
                    solv2 = canonicalize_smiles(solv2)
                solv1, solv2 = sorted([solv1, solv2])
                mask = (df["solute_smiles"] == solute_smiles) & (
                    (
                        (df[solvent_smiles_cols[0]] == solv1)
                        & (df[solvent_smiles_cols[1]] == solv2)
                    )
                    | (
                        (df[solvent_smiles_cols[0]] == solv2)
                        & (df[solvent_smiles_cols[1]] == solv1)
                    )
                )
            else:
                solvent_smiles = solvent_system
                if spec.canonicalize_solvent_smiles:
                    solvent_smiles = canonicalize_smiles(solvent_smiles)
                mask = (df["solute_smiles"] == solute_smiles) & (
                    (
                        (df[solvent_smiles_cols[0]] == solvent_smiles)
                        & (
                            df[solvent_smiles_cols[1]].isna()
                            | (df[solvent_smiles_cols[1]] == "nan")
                        )
                    )
                    | (
                        (df[solvent_smiles_cols[1]] == solvent_smiles)
                        & (
                            df[solvent_smiles_cols[0]].isna()
                            | (df[solvent_smiles_cols[0]] == "nan")
                        )
                    )
                )
            if temperature_k is not None:
                mask = mask & ((df["temperature_K"] - temperature_k).abs() < 1e-6)
            df = df[~mask]
    _rec("exclude_systems")

    # Concentration / fully-dissolved handling.
    conc_col = spec.concentration_column
    if spec.fully_dissolved_column is not None:
        df[_FULLY_DISSOLVED_COLUMN] = df[spec.fully_dissolved_column]
    else:
        df[_FULLY_DISSOLVED_COLUMN] = False
    if spec.make_fully_dissolved_float:
        sat = df[conc_col] == f">{spec.fully_dissolved_cutoff}"
        df.loc[sat, _FULLY_DISSOLVED_COLUMN] = True
        df.loc[sat, conc_col] = spec.fully_dissolved_cutoff
    df[conc_col] = pd.to_numeric(df[conc_col], errors="coerce")
    if spec.dropna_concentration:
        df = df[df[conc_col].notna()]
    if conc_col != CONCENTRATION_COLUMN:
        df[CONCENTRATION_COLUMN] = df[conc_col]
    _rec("dropna_concentration")

    # mol/L range filter (fully-dissolved rows exempt).
    if spec.concentration_range_mol_per_liter is not None:
        lo, hi = spec.concentration_range_mol_per_liter
        mask = pd.Series(True, index=df.index)
        if lo is not None:
            mask &= (df[CONCENTRATION_COLUMN] >= lo) | df[_FULLY_DISSOLVED_COLUMN]
        if hi is not None:
            mask &= (df[CONCENTRATION_COLUMN] <= hi) | df[_FULLY_DISSOLVED_COLUMN]
        df = df[mask]
    _rec("conc_range_mol_per_l")

    # g/L range filter (fully-dissolved rows exempt).
    if spec.concentration_range_g_per_liter is not None:
        lo, hi = spec.concentration_range_g_per_liter
        mask = pd.Series(True, index=df.index)
        if lo is not None:
            mask &= (df[_CONCENTRATION_G_L_COLUMN] >= lo) | df[_FULLY_DISSOLVED_COLUMN]
        if hi is not None:
            mask &= (df[_CONCENTRATION_G_L_COLUMN] <= hi) | df[_FULLY_DISSOLVED_COLUMN]
        df = df[mask]
    _rec("conc_range_g_per_l")

    # Per-solute minimum data points.
    solute_size = df.groupby("solute_smiles").size()
    keep = solute_size[solute_size >= spec.min_data_per_solute].index
    df = df[df["solute_smiles"].isin(keep)]
    _rec("min_data_per_solute")

    # Solvent systems (sorted tuples).
    df[SOLVENT_SYSTEM_COLUMN] = get_solvent_systems(df, solvent_smiles_cols)

    # Drop binary systems below min_binary_system_samples (per solute).
    kept = []
    for _, solute_df in df.groupby("solute_smiles"):
        sizes = solute_df.groupby(SOLVENT_SYSTEM_COLUMN).size()
        small = sizes[sizes < spec.min_binary_system_samples].index.tolist()
        small = [s for s in small if len(s) > 1]
        filtered = solute_df[~solute_df[SOLVENT_SYSTEM_COLUMN].isin(small)]
        if len(filtered) > 0:
            kept.append(filtered)
    df = pd.concat(kept, ignore_index=True) if kept else df.iloc[0:0].copy()
    _rec("min_binary_system_samples")

    # Minimum unique solvent systems per solute.
    n_systems = df.groupby("solute_smiles")[SOLVENT_SYSTEM_COLUMN].nunique()
    df = df[
        df["solute_smiles"].isin(
            n_systems[n_systems >= spec.min_solvent_systems_per_solute].index
        )
    ]
    _rec("min_solvent_systems_per_solute")

    # Cap the fully-dissolved fraction per solute.
    if spec.max_fully_dissolved_fraction is not None:
        counts = df.groupby("solute_smiles")[_FULLY_DISSOLVED_COLUMN].agg(
            ["sum", "count"]
        )
        counts["fraction"] = counts["sum"] / counts["count"]
        remove = counts[
            counts["fraction"] >= spec.max_fully_dissolved_fraction
        ].index.tolist()
        if remove:
            df = df[~df["solute_smiles"].isin(remove)]
    _rec("cap_fully_dissolved_fraction")

    return df[
        [
            "source",
            "solute_smiles",
            *solvent_smiles_cols,
            SOLVENT_SYSTEM_COLUMN,
            *mole_fraction_cols,
            "temperature_K",
            _FULLY_DISSOLVED_COLUMN,
            CONCENTRATION_COLUMN,
            *SOLVATION_COLUMNS,
        ]
    ]


# --- Source registry ----------------------------------------------------------
# Structural per-source config (column names tied to each builder's output). The
# threshold overrides live in constants.SOURCE_SPECS and are merged in below.
_SOURCE_STRUCTURE = {
    "allen": dict(
        solvent_smiles_columns=["solvent_smiles_1", "solvent_smiles_2"],
        mole_fraction_columns=["Solvent_1_mol_fraction", "Solvent_2_mol_fraction"],
        concentration_column="solubility_mol_per_litre",
    ),
    "bigsol_v2_clean": dict(
        solvent_smiles_columns=["solvent_smiles"],
        mole_fraction_columns=["mole_fraction_1"],
        concentration_column="solubility_mol_per_litre",
    ),
    "mixture_sol_db": dict(
        solvent_smiles_columns=["solvent_smiles_1", "solvent_smiles_2"],
        mole_fraction_columns=["mole_fraction_1", "mole_fraction_2"],
        concentration_column="concentration (mol/L solvent)",
    ),
    "etc": dict(
        solvent_smiles_columns=["solvent_smiles_1", "solvent_smiles_2"],
        mole_fraction_columns=["mole_fraction_1", "mole_fraction_2"],
        concentration_column="concentration (mol/L solvent)",
    ),
}

# Source-native frame builders.
_PUBLIC_BUILDERS = {
    "allen": build_allen,
    "bigsol_v2_clean": build_bigsol,
    "mixture_sol_db": build_mixture_sol_db,
    "etc": build_etc,
}
PUBLIC_SOURCES = list(_PUBLIC_BUILDERS)


def source_spec(name: str) -> SourceSpec:
    """Build the :class:`SourceSpec` for ``name`` (structure + constant overrides)."""
    return SourceSpec(
        name=name, **_SOURCE_STRUCTURE[name], **SOURCE_SPECS.get(name, {})
    )


def _finalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add the snapshot's extra columns and re-order to ``SNAPSHOT_COLUMNS``.

    Fills absent mole/solvent slots, adds the (vestigial) ``solvent_smiles_3`` /
    ``mole_fraction_3`` / solvation columns, assigns a ``uuid4`` ``row_id``, and
    rewrites ``solvent_system`` as the tuple-repr string ``jouyban_acree`` evals
    (``"('CCO', 'O')"``).
    """
    df = df.copy()
    for col in MOLE_FRACTION_COLUMNS_3:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = df[col].fillna(0.0)
    for col in SOLVENT_SMILES_COLUMNS_3:
        if col not in df.columns:
            df[col] = None
    for col in SOLVATION_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    df[SOLVENT_SYSTEM_COLUMN] = df[SOLVENT_SYSTEM_COLUMN].apply(
        lambda s: repr(tuple(sorted(s))) if isinstance(s, tuple) else s
    )
    df["row_id"] = [str(uuid4()) for _ in range(len(df))]
    df["dset"] = "train"
    df["fold"] = np.nan
    return df[SNAPSHOT_COLUMNS]


# Human-facing stage kinds for the preprocessing waterfall.
_STAGE_KIND_CLEAN = "row_clean"
_STAGE_KIND_JA = "row_ja"


def _n_solvent_components(system: object) -> int:
    """Number of components in a ``solvent_system`` (tuple or its repr string)."""
    if isinstance(system, tuple):
        return len(system)
    try:
        return len(eval(system)) if isinstance(system, str) else 0
    except Exception:
        return 0


def shape_filter_snapshot(snapshot: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop binary curves that dip below their lower pure-solvent endpoint.

    Applies the fit-free shape criterion
    (:func:`msol.jouyban_acree.tag_binary_curves_by_shape` /
    :func:`curve_above_lower_endpoint`) as a real row filter: single-solvent rows
    always pass (nothing to test), and every row of a binary isotherm is kept iff
    that isotherm keeps every interior point at/above its lower endpoint. Returns
    ``(filtered_snapshot, funnel)`` where ``funnel`` records the row counts the
    waterfall needs -- ``single_solvent`` (kept branch), ``binary_total`` (binary
    rows entering the sub-funnel), and ``shape_kept`` (binary rows surviving) --
    computed on the *pre-filter* frame so the figure can show the discard even
    though the exported CSV no longer contains the dropped rows.
    """
    shape = tag_binary_curves_by_shape(snapshot)
    tagged = snapshot.copy()
    tagged["_tbin"] = temperature_bin(tagged[TEMPERATURE_COLUMN])
    shape = shape.rename(columns={TEMPERATURE_COLUMN: "_tbin"})
    tagged = tagged.merge(
        shape[[SOLUTE_COLUMN, SOLVENT_SYSTEM_COLUMN, "_tbin", "shape_kept"]],
        on=[SOLUTE_COLUMN, SOLVENT_SYSTEM_COLUMN, "_tbin"],
        how="left",
    )
    n_components = tagged[SOLVENT_SYSTEM_COLUMN].map(_n_solvent_components)
    is_binary = n_components == 2
    binary_total = int(is_binary.sum())
    single_solvent = int(len(tagged) - binary_total)
    # Keep single-solvent rows unconditionally; keep binary rows only when their
    # curve passed the shape criterion (shape_kept True).
    keep = (~is_binary) | (tagged["shape_kept"] == True)  # noqa: E712
    shape_kept_binary = int((is_binary & (tagged["shape_kept"] == True)).sum())  # noqa: E712
    filtered = (
        tagged.loc[keep].drop(columns=["_tbin", "shape_kept"]).reset_index(drop=True)
    )
    funnel = {
        "single_solvent": single_solvent,
        "binary_total": binary_total,
        "shape_kept": shape_kept_binary,
    }
    return filtered, funnel


def reversal_filter_snapshot(snapshot: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop binary curves whose composition axis is reversed vs their solubilities.

    Applies :func:`msol.jouyban_acree.tag_binary_curves_by_reversal` as a real row
    filter, mirroring :func:`shape_filter_snapshot`: single-solvent rows always pass
    (nothing to test), and every row of a binary isotherm is kept iff that isotherm is
    *not* flagged reversed (its interior solubility trend runs the same way as its
    pure-endpoint gap). Returns ``(filtered_snapshot, funnel)`` where ``funnel`` holds
    the pre-filter row counts the waterfall needs -- ``single_solvent`` (kept branch),
    ``binary_total`` (binary rows entering the sub-funnel), and ``reversal_kept``
    (binary rows surviving) -- computed on the *pre-filter* frame so the figure can
    show the discard even though the exported CSV no longer contains the dropped rows.
    """
    reversal = tag_binary_curves_by_reversal(snapshot)
    tagged = snapshot.copy()
    tagged["_tbin"] = temperature_bin(tagged[TEMPERATURE_COLUMN])
    reversal = reversal.rename(columns={TEMPERATURE_COLUMN: "_tbin"})
    tagged = tagged.merge(
        reversal[[SOLUTE_COLUMN, SOLVENT_SYSTEM_COLUMN, "_tbin", "reversed_curve"]],
        on=[SOLUTE_COLUMN, SOLVENT_SYSTEM_COLUMN, "_tbin"],
        how="left",
    )
    n_components = tagged[SOLVENT_SYSTEM_COLUMN].map(_n_solvent_components)
    is_binary = n_components == 2
    binary_total = int(is_binary.sum())
    single_solvent = int(len(tagged) - binary_total)
    # Keep single-solvent rows unconditionally; drop binary rows only when their curve
    # was flagged reversed (reversed_curve True). A NaN (curve absent from the tag
    # frame) is treated as not-reversed and kept.
    keep = (~is_binary) | (tagged["reversed_curve"] != True)  # noqa: E712
    reversal_kept_binary = int(
        (is_binary & (tagged["reversed_curve"] != True)).sum()  # noqa: E712
    )
    filtered = (
        tagged.loc[keep]
        .drop(columns=["_tbin", "reversed_curve"])
        .reset_index(drop=True)
    )
    funnel = {
        "single_solvent": single_solvent,
        "binary_total": binary_total,
        "reversal_kept": reversal_kept_binary,
    }
    return filtered, funnel


def _union_range(
    ranges: list[tuple[float | None, float | None] | None],
) -> tuple[float | None, float | None] | None:
    """Combine per-source ``(lo, hi)`` bounds into the widest range applied.

    Returns ``None`` when no source specifies a range (every entry is ``None``),
    which signals the range stage is a global no-op and should be dropped from the
    waterfall. Otherwise the loosest bound wins on each side (``min`` of the lows,
    ``max`` of the highs); a ``None`` bound on either side means "unbounded there".
    """
    present = [r for r in ranges if r is not None]
    if not present:
        return None
    los = [r[0] for r in present if r[0] is not None]
    his = [r[1] for r in present if r[1] is not None]
    lo = min(los) if los else None
    hi = max(his) if his else None
    return (lo, hi)


def _format_range(rng: tuple[float | None, float | None], unit: str) -> str:
    """Human label for an applied concentration range, e.g. ``"<= 200 g/L"``."""

    def _num(x: float) -> str:
        return f"{x:g}"

    lo, hi = rng
    if lo is not None and hi is not None:
        return f"{_num(lo)}-{_num(hi)} {unit}"
    if hi is not None:
        return f"<= {_num(hi)} {unit}"
    if lo is not None:
        return f">= {_num(lo)} {unit}"
    return f"{unit} range"


def _counts_to_stages(counts: list[tuple[str, int, str]]) -> list[dict]:
    """Turn an ordered ``(label, kept_count, kind)`` list into waterfall stage dicts.

    Each stage records the rows remaining after it (``kept_count``), the rows lost
    relative to the previous stage (``discarded_count``, clamped at 0), and that
    loss as a percentage of the previous stage's count (``pct``; 0 for the first
    stage and whenever the previous count is 0).
    """
    stages: list[dict] = []
    prev = None
    for label, kept, kind in counts:
        if prev is None:
            discarded, pct = 0, 0.0
        else:
            discarded = max(0, prev - kept)
            pct = (discarded / prev * 100.0) if prev else 0.0
        stages.append(
            {
                "name": label,
                "kept_count": int(kept),
                "discarded_count": int(discarded),
                "pct": float(pct),
                "kind": kind,
            }
        )
        prev = kept
    return stages


def build_snapshot(
    sources: list[str] | None = None,
    raw_dir: Path | str = RAW_DATA_DIR,
    temperature_range: tuple[float | None, float | None] = SHAPE_TEMPERATURE_RANGE_K,
    add_ja: bool = False,
    min_binary_system_samples: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Build the benchmark snapshot and its data-intake cascade counts.

    Builds + :func:`clean_source`-cleans each requested source, deduplicates the
    pooled frames, fills the extra snapshot columns, and filters
    to ``SOURCES`` and a temperature window.

    Returns ``(snapshot, intake)`` where ``snapshot`` is the 18-column snapshot
    frame and ``intake`` is the data-intake cascade trace consumed by
    :func:`build_stages` to render the waterfall: a dict with ``"counts"`` (an
    ordered ``(label, kept_count, kind)`` list -- :func:`clean_source`'s per-stage
    counts summed across sources, then the ``dedup`` / ``temperature_filter`` merge
    stages measured on the pooled frames) and ``"range_labels"`` (applied
    concentration-range display labels). The intake cascade needs the raw build, so
    it is produced here; the binary-curve sub-funnel is derived from ``snapshot``
    alone and lives in :func:`build_stages`.

    ``temperature_range`` (``(lo_K, hi_K)``) is the inclusive snapshot temperature
    window (default the ``0-120 degC`` band, ``SHAPE_TEMPERATURE_RANGE_K``). Either
    bound may be ``None`` to leave that side unbounded; ``(None, None)`` keeps every
    temperature. For a single-``T`` snapshot pass a tight band, e.g. ``(297, 299)``.

    ``add_ja`` optionally merges the JA per-curve fits onto the returned snapshot
    (off by default; the shipped snapshot has no ``ja_*`` columns).

    ``min_binary_system_samples`` optionally replaces only that field in each
    selected source's local spec; registry and fitting defaults remain unchanged.
    Relaxing this gate can also remove solutes: the subsequent dissolved-fraction
    cap sees a changed denominator, so the result need not be a strict superset.
    """
    if min_binary_system_samples is not None and min_binary_system_samples < 1:
        raise ValueError("min_binary_system_samples must be >= 1")
    raw_dir = Path(raw_dir)
    if sources is None:
        sources = list(PUBLIC_SOURCES)

    frames: list[pd.DataFrame] = []
    source_traces: list[list[tuple[str, int]]] = []
    active_specs: list[SourceSpec] = []
    for name in sources:
        logger.info("Building source '%s'...", name)
        native = _PUBLIC_BUILDERS[name](raw_dir)
        trace: list[tuple[str, int]] = []
        spec = source_spec(name)
        if min_binary_system_samples is not None:
            spec = replace(spec, min_binary_system_samples=min_binary_system_samples)
        cleaned = clean_source(native, spec, EXCLUDE_SOLUTES, trace=trace)
        logger.info("  '%s': %d cleaned rows", name, len(cleaned))
        source_traces.append(trace)
        active_specs.append(spec)
        frames.append(cleaned)

    def _pool(frames: list[pd.DataFrame]) -> pd.DataFrame:
        if not frames:
            return pd.DataFrame()
        pool = pd.concat(frames, ignore_index=True)
        dedup_cols = [c for c in DEDUP_COLUMNS if c in pool.columns]
        return pool.drop_duplicates(subset=dedup_cols).reset_index(drop=True)

    combined = _pool(frames)

    snapshot = _finalize_columns(combined)
    snapshot = snapshot[snapshot["source"].isin(SOURCES)]
    lo_k, hi_k = temperature_range
    temperature_filtered = lo_k is not None or hi_k is not None
    if lo_k is not None:
        snapshot = snapshot[snapshot[TEMPERATURE_COLUMN] >= lo_k]
    if hi_k is not None:
        snapshot = snapshot[snapshot[TEMPERATURE_COLUMN] <= hi_k]
    snapshot = snapshot.reset_index(drop=True)
    # Row count after the temperature window but BEFORE the shape sub-funnel -- this
    # is the "temperature_filter" cascade stage (the shape filter branches off it).
    n_after_temperature = len(snapshot)

    # --- Fit-free shape filter on the exported rows: drop binary curves that dip
    # below their lower pure-solvent endpoint (single-solvent rows pass through). The
    # pre-filter funnel counts are captured for the waterfall (the exported CSV no
    # longer holds the dropped rows, so build_stages reads these counts).
    snapshot, shape_funnel = shape_filter_snapshot(snapshot)
    snapshot = snapshot.reset_index(drop=True)
    logger.info(
        "Shape filter: kept %d binary curves' rows of %d (dropped %d rows below "
        "lower endpoint); %d single-solvent rows pass through.",
        shape_funnel["shape_kept"],
        shape_funnel["binary_total"],
        shape_funnel["binary_total"] - shape_funnel["shape_kept"],
        shape_funnel["single_solvent"],
    )

    # --- Composition-reversal filter: drop binary curves whose composition axis runs
    # opposite to their solubility values (interior trend disagrees with the
    # pure-endpoint gap). Single-solvent rows pass through. Pre-filter funnel counts
    # are captured for the waterfall.
    snapshot, reversal_funnel = reversal_filter_snapshot(snapshot)
    snapshot = snapshot.reset_index(drop=True)
    logger.info(
        "Reversal filter: kept %d binary curves' rows of %d (dropped %d rows with "
        "reversed composition axis); %d single-solvent rows pass through.",
        reversal_funnel["reversal_kept"],
        reversal_funnel["binary_total"],
        reversal_funnel["binary_total"] - reversal_funnel["reversal_kept"],
        reversal_funnel["single_solvent"],
    )

    logger.info("Snapshot: %d rows", len(snapshot))
    logger.info("Per-source counts:\n%s", snapshot["source"].value_counts().to_string())

    # Concentration-range stages carry the actual applied range as a label, and are
    # dropped entirely when no active source specifies one (a global no-op).
    mol_range = _union_range(
        [s.concentration_range_mol_per_liter for s in active_specs]
    )
    g_range = _union_range([s.concentration_range_g_per_liter for s in active_specs])
    range_specs = {
        "conc_range_mol_per_l": (mol_range, "mol/L"),
        "conc_range_g_per_l": (g_range, "g/L"),
    }
    range_labels: dict[str, str] = {}

    # --- Row-cascade stages: sum clean_source's per-stage counts across sources.
    counts: list[tuple[str, int, str]] = []
    if source_traces:
        labels = [label for label, _ in source_traces[0]]
        for i, label in enumerate(labels):
            if label in range_specs:
                rng, unit = range_specs[label]
                if rng is None:
                    # No source applies this range: drop the (no-op) bar entirely.
                    continue
                range_labels[label] = _format_range(rng, unit)
            total = sum(trace[i][1] for trace in source_traces)
            counts.append((label, total, _STAGE_KIND_CLEAN))

    # --- Merge stages, measured on the real pooled frames.
    pre_dedup = sum(len(f) for f in frames)
    if counts:
        # Sanity: the last clean-stage aggregate is the pre-dedup pool size.
        assert counts[-1][1] == pre_dedup, (counts[-1][1], pre_dedup)
    counts.append(("dedup", len(combined), _STAGE_KIND_CLEAN))
    # The source whitelist (SOURCES) is applied to the snapshot below, but it is a
    # no-op here (only whitelisted sources are ever built) so it gets no waterfall
    # bar.
    if temperature_filtered:
        counts.append(("temperature_filter", n_after_temperature, _STAGE_KIND_CLEAN))

    if add_ja:
        # Optionally merge the JA per-curve fits onto the returned snapshot (off by
        # default; the shipped snapshot has no ``ja_*`` columns and the pipeline
        # re-fits). Keyed on the binned temperature so multi-T isotherms line up.
        ja = fit_ja_per_system(snapshot, pure_endpoints=load_pure_endpoints(snapshot))
        snapshot = snapshot.copy()
        snapshot["_tbin"] = temperature_bin(snapshot[TEMPERATURE_COLUMN])
        ja = ja.rename(columns={TEMPERATURE_COLUMN: "_tbin"})
        snapshot = snapshot.merge(
            ja, on=[SOLUTE_COLUMN, SOLVENT_SYSTEM_COLUMN, "_tbin"], how="left"
        ).drop(columns="_tbin")

    intake = {
        "counts": counts,
        "range_labels": range_labels,
        "shape_funnel": shape_funnel,
        "reversal_funnel": reversal_funnel,
    }
    return snapshot, intake


def replace_snapshot_sources(
    base: pd.DataFrame, update: pd.DataFrame, sources: Collection[str]
) -> pd.DataFrame:
    """Replace selected source rows while preserving all other snapshot rows."""
    selected = {str(source) for source in sources}
    if not selected:
        raise ValueError("At least one source must be selected for replacement.")
    if list(base.columns) != list(update.columns):
        raise ValueError("Base and update snapshots must have identical columns.")
    required = {"source", "row_id"}
    missing = required - set(base.columns)
    if missing:
        raise ValueError(
            "Snapshots are missing required columns: " + ", ".join(sorted(missing))
        )
    if update.empty:
        raise ValueError("Snapshot source update is empty.")
    update_sources = set(update["source"].dropna().astype(str))
    unexpected = update_sources - selected
    if unexpected or update["source"].isna().any():
        raise ValueError(
            "Snapshot update contains sources outside the requested replacement: "
            + ", ".join(sorted(unexpected or {"<missing>"}))
        )
    for name, frame in (("base", base), ("update", update)):
        if frame["row_id"].isna().any() or frame["row_id"].duplicated().any():
            raise ValueError(
                f"{name} snapshot contains missing or duplicate row_id values."
            )
    preserved = base.loc[~base["source"].astype(str).isin(selected)]
    merged = pd.concat([preserved, update], ignore_index=True)
    if merged["row_id"].duplicated().any():
        raise ValueError("Merged snapshot contains duplicate row_id values.")
    return merged.reset_index(drop=True)


def build_stages(
    snapshot: pd.DataFrame,
    intake: dict,
    curve_filter: str = "shape",
) -> list[dict]:
    """Assemble the preprocessing-waterfall stages from a snapshot + intake trace.

    Takes the ``(snapshot, intake)`` pair from :func:`build_snapshot` (``intake``
    holds the raw-build data-intake cascade counts) and appends the binary-curve
    sub-funnel, which is derived from ``snapshot`` alone. Because the sub-funnel
    needs only the snapshot, this can be re-run to regenerate the figure from a
    persisted ``(snapshot CSV, intake JSON)`` pair without rebuilding from raw.

    ``curve_filter`` selects the sub-funnel:

    - ``"shape"`` (default): a fit-free single inline stage (``shape_kept_rows``)
      that keeps a binary curve when every intermediate point stays at/above the
      lower pure-solvent endpoint
      (:func:`msol.jouyban_acree.tag_binary_curves_by_shape`). No minimum-points
      requirement and no curve fitting.
    - ``"concave"``: the four Jouyban-Acree fit stages (``binary_rows`` /
      ``fittable_curve_rows`` / ``fit_success_rows`` / ``clean_concave_rows``),
      broadcasting the per-curve ``ja_concave`` flag onto rows.
    - ``"none"``: no curve sub-funnel -- the waterfall ends at the intake cascade
      (dedup + optional temperature filter).

    Returns an ordered list of waterfall stage dicts (see :func:`_counts_to_stages`).
    """
    counts = list(intake["counts"])
    range_labels = intake.get("range_labels", {})

    # --- Binary-curve tagging sub-funnel (row units; broadcast per-curve flags).
    binary = None
    if curve_filter == "none":
        # No curve-shape sub-funnel: the waterfall ends at the row cascade (dedup +
        # optional temperature filter). Used for the "data-intake only" figure that
        # excludes the JA-model filtering stages.
        pass
    elif curve_filter == "shape":
        # Single inline stage on the main flow: single-solvent rows are all kept
        # (for the direct model) and binary rows are kept iff they pass the shape
        # criterion, so the bar's count is (all single) + (shape-kept binary) and
        # the only discard is the shape-dropped binary curves.
        funnel = intake.get("shape_funnel")
        if funnel is not None:
            # The snapshot is now shape-filtered at build time, so recomputing on it
            # would show zero drops; use the persisted pre-filter funnel counts.
            kept_rows = int(funnel["single_solvent"]) + int(funnel["shape_kept"])
            counts.append(("shape_kept_rows", kept_rows, _STAGE_KIND_CLEAN))
        else:
            shape = tag_binary_curves_by_shape(snapshot)
            tag_base = snapshot.copy()
            tag_base["_tbin"] = temperature_bin(tag_base[TEMPERATURE_COLUMN])
            shape = shape.rename(columns={TEMPERATURE_COLUMN: "_tbin"})
            tagged = tag_base.merge(
                shape, on=[SOLUTE_COLUMN, SOLVENT_SYSTEM_COLUMN, "_tbin"], how="left"
            )
            n_components = tagged[SOLVENT_SYSTEM_COLUMN].map(_n_solvent_components)
            binary = tagged[n_components == 2]
            shape_dropped = binary[binary["shape_kept"] != True]  # noqa: E712
            counts.append(
                (
                    "shape_kept_rows",
                    len(snapshot) - len(shape_dropped),
                    _STAGE_KIND_CLEAN,
                )
            )
        # Composition-reversal stage, right after the shape stage: kept rows are the
        # single-solvent rows plus the binary curves whose composition axis is not
        # reversed. The reversal funnel is measured on the shape-filtered frame, so
        # (single_solvent + reversal_kept) is the final row count and the waterfall's
        # prev-minus-kept logic shows the reversal drop as this stage's discard.
        reversal_funnel = intake.get("reversal_funnel")
        if reversal_funnel is not None:
            reversal_kept_rows = int(reversal_funnel["single_solvent"]) + int(
                reversal_funnel["reversal_kept"]
            )
            counts.append(("reversal_kept_rows", reversal_kept_rows, _STAGE_KIND_CLEAN))
    else:
        ja = fit_ja_per_system(
            snapshot, log_funnel=False, pure_endpoints=load_pure_endpoints(snapshot)
        )
        tag_base = snapshot.copy()
        tag_base["_tbin"] = temperature_bin(tag_base[TEMPERATURE_COLUMN])
        ja = ja.rename(columns={TEMPERATURE_COLUMN: "_tbin"})
        ja_cols = [
            SOLUTE_COLUMN,
            SOLVENT_SYSTEM_COLUMN,
            "_tbin",
            "ja_fit_success",
            "ja_concave",
            "ja_n_points",
        ]
        tagged = tag_base.merge(
            ja[ja_cols],
            on=[SOLUTE_COLUMN, SOLVENT_SYSTEM_COLUMN, "_tbin"],
            how="left",
        )
        n_components = tagged[SOLVENT_SYSTEM_COLUMN].map(_n_solvent_components)
        binary = tagged[n_components == 2]
        counts.append(("binary_rows", len(binary), _STAGE_KIND_JA))
        fittable = binary[binary["ja_n_points"] >= MIN_CURVE_POINTS]
        counts.append(("fittable_curve_rows", len(fittable), _STAGE_KIND_JA))
        fit_success = fittable[fittable["ja_fit_success"] == True]  # noqa: E712
        counts.append(("fit_success_rows", len(fit_success), _STAGE_KIND_JA))
        clean_concave = fit_success[fit_success["ja_concave"] == True]  # noqa: E712
        counts.append(("clean_concave_rows", len(clean_concave), _STAGE_KIND_JA))

    stages = _counts_to_stages(counts)

    # Surface the applied concentration range as the stage's display label.
    for stage in stages:
        if stage["name"] in range_labels:
            stage["range_label"] = range_labels[stage["name"]]

    # For the shape filter, the terminal step is a clean/dirty split: the kept bar
    # is the clean dataset, the discarded chip is the dirty dataset (binary curves
    # that dip below their lower endpoint).
    if curve_filter == "shape":
        for stage in stages:
            if stage["name"] == "shape_kept_rows":
                stage["discard_label"] = "dirty (below lower endpoint)"
            elif stage["name"] == "reversal_kept_rows":
                stage["discard_label"] = "reversed composition axis"

    # The JA funnel is a *sub-funnel over binary systems only*, not a continuation
    # of the row cascade: single-solvent rows are kept (for the direct model), not
    # discarded. Annotate the funnel's entry stage (binary_rows) with the
    # single-solvent branch count so the plot draws a kept branch rather than a red
    # discard where the main flow meets the sub-funnel.
    if binary is not None:
        single_solvent_rows = len(snapshot) - len(binary)
        for stage in stages:
            if stage["name"] == "binary_rows":
                stage["branch_count"] = int(single_solvent_rows)
                stage["branch_label"] = "single-solvent (kept for direct model)"
                # This transition is a branch, not a loss.
                stage["discarded_count"] = 0
                stage["pct"] = 0.0
                break

    return stages
