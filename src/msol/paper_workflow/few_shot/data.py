"""Measurement-only normalization for held-out mixture-support experiments.

No curve fitting, response-shape selection, or endpoint imputation occurs here.
Original observations, including pure replicates across sources, remain separate.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from numbers import Integral

import numpy as np
import pandas as pd

from msol.constants import CONCENTRATION_COLUMN
from msol.jouyban_acree import canonical_f1, curve_solvents, temperature_bin
from msol.pipeline import load_pure_endpoints
from msol.utils import add_fractions, get_mw, pack_solvent_slots

from .manifest import OBSERVATION_MODES, REVEAL_SEEDS, SUPPORT_SIZES

_OBSERVATION_COLUMNS = [
    "row_id",
    "solute_smiles",
    "solvent_system",
    "solvent_smiles_1",
    "solvent_smiles_2",
    "mole_fraction_1",
    "mole_fraction_2",
    "volume_fraction_1",
    "volume_fraction_2",
    "actual_temperature_K",
    "temperature_K",
    "mf1",
    "f1",
    "composition_group",
    "logS",
    CONCENTRATION_COLUMN,
    "fully_dissolved",
    "source",
    "kind",
    "censoring_origin",
]
_EXCLUSION_COLUMNS = ["row_id", "reason", "solute_smiles", "solvent_system", "source"]
_FRACTION_ATOL = 1e-8


def _number(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _flag(value: object) -> bool | None:
    if isinstance(value, str):
        return {"true": True, "false": False, "1": True, "0": False}.get(
            value.strip().lower()
        )
    if pd.isna(value):
        return None
    if value == 1:
        return True
    if value == 0:
        return False
    return None


def _identity(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def normalize_observations(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return physical pure/binary rows and a row-level exclusion audit.

    Occupied slots require explicit finite physical mole fractions. Only explicit
    zero placeholders can be discarded; a missing second fraction is never
    inferred as ``1-x``. Fractions must sum to one within 1e-8 (roundoff only),
    after which they are normalized by their sum. Actual temperatures determine
    volume fractions before the usual 5 K isotherm grouping.

    Missing or duplicate original row IDs are fatal, since an exclusion audit
    cannot repair ambiguous lineage. Other malformed rows are audited, not fit.
    """
    required = {
        "row_id",
        "solute_smiles",
        "temperature_K",
        CONCENTRATION_COLUMN,
        "fully_dissolved",
        "source",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing observation columns: {sorted(missing)}")
    if frame["row_id"].isna().any():
        raise ValueError("Observation row IDs must be nonmissing")
    row_ids = frame["row_id"].astype(str)
    if row_ids.str.strip().eq("").any() or row_ids.duplicated().any():
        raise ValueError("Observation row IDs must be nonempty and unique as strings")

    data = frame.copy()
    data["row_id"] = row_ids
    data = pack_solvent_slots(data)
    slots = sorted(
        {
            int(match.group(1))
            for column in data.columns
            if (
                match := re.fullmatch(r"(?:solvent_smiles|mole_fraction)_(\d+)", column)
            )
        }
    )
    accepted: list[dict] = []
    exclusions: list[dict] = []

    def exclude(row: dict, reason: str) -> None:
        exclusions.append(
            {
                "row_id": row["row_id"],
                "reason": reason,
                **{key: row.get(key) for key in _EXCLUSION_COLUMNS[2:]},
            }
        )

    for row in data.to_dict("records"):
        if not _identity(row["solute_smiles"]):
            exclude(row, "missing_solute_identity")
            continue
        temperature = _number(row["temperature_K"])
        concentration = _number(row[CONCENTRATION_COLUMN])
        if not np.isfinite(temperature) or temperature <= 0:
            exclude(row, "invalid_temperature")
            continue
        if not np.isfinite(concentration) or concentration <= 0:
            exclude(row, "nonpositive_or_nonfinite_concentration")
            continue
        flag = _flag(row["fully_dissolved"])
        if flag is None:
            exclude(row, "invalid_fully_dissolved_flag")
            continue
        active: list[tuple[str, float]] = []
        reason = None
        for slot in slots:
            solvent = row.get(f"solvent_smiles_{slot}")
            raw_fraction = row.get(f"mole_fraction_{slot}")
            fraction = _number(raw_fraction)
            occupied = _identity(solvent)
            if not occupied:
                if pd.notna(solvent) and solvent != "":
                    reason = "invalid_solvent_identity"
                    break
                if pd.notna(raw_fraction) and (
                    not np.isfinite(fraction) or fraction != 0
                ):
                    reason = "fraction_without_solvent"
                    break
                continue
            if not np.isfinite(fraction):
                reason = "missing_or_nonfinite_occupied_fraction"
                break
            if not 0 <= fraction <= 1:
                reason = "fraction_out_of_range"
                break
            if fraction > 0:
                active.append((solvent, fraction))
        if reason:
            exclude(row, reason)
            continue
        if len(active) > 2:
            exclude(row, "more_than_two_active_solvents")
            continue
        if not active:
            exclude(row, "no_active_solvent")
            continue
        if len({solvent for solvent, _ in active}) != len(active):
            exclude(row, "duplicate_active_solvent")
            continue
        total = sum(fraction for _, fraction in active)
        if not np.isclose(total, 1.0, atol=_FRACTION_ATOL, rtol=0):
            exclude(row, "fractions_do_not_sum_to_one")
            continue
        if any(not np.isfinite(get_mw(solvent)) for solvent, _ in active):
            exclude(row, "invalid_solvent_identity")
            continue
        kind = "pure" if len(active) == 1 else "binary"
        if kind == "pure" and flag:
            exclude(row, "censored_pure_not_exact_support")
            continue
        system = tuple(sorted(solvent for solvent, _ in active))
        if kind == "binary":
            first, second = curve_solvents(system)
            fractions = dict(active)
            x1, x2 = fractions[first] / total, fractions[second] / total
        else:
            first = second = system[0]
            x1, x2 = 1.0, 0.0
        # Keep non-slot raw metadata, but never leave a discarded solvent active.
        for slot in slots:
            if slot > 2:
                row[f"solvent_smiles_{slot}"] = None
                for family in ("mole_fraction", "volume_fraction", "weight_fraction"):
                    row[f"{family}_{slot}"] = 0.0
        row.update(
            {
                "solvent_system": repr(system),
                "solvent_smiles_1": first,
                "solvent_smiles_2": second,
                "mole_fraction_1": x1,
                "mole_fraction_2": x2,
                "actual_temperature_K": temperature,
                "temperature_K": temperature,
                CONCENTRATION_COLUMN: concentration,
                "fully_dissolved": flag,
                "censoring_origin": "natural" if flag else "none",
                "kind": kind,
                "logS": np.log10(concentration),
            }
        )
        accepted.append(row)

    if not accepted:
        return (
            pd.DataFrame(
                columns=list(dict.fromkeys([*frame.columns, *_OBSERVATION_COLUMNS]))
            ),
            pd.DataFrame(exclusions, columns=_EXCLUSION_COLUMNS),
        )
    observations = add_fractions(pd.DataFrame(accepted))
    physical = observations[["volume_fraction_1", "volume_fraction_2"]].to_numpy(float)
    valid = np.isfinite(physical).all(axis=1) & (physical >= 0).all(axis=1)
    valid &= (physical <= 1).all(axis=1)
    valid &= np.isclose(physical.sum(axis=1), 1, atol=_FRACTION_ATOL, rtol=0)
    for row in observations.loc[~valid].to_dict("records"):
        exclude(row, "invalid_derived_volume_fraction")
    observations = observations.loc[valid].copy()
    observations["temperature_K"] = temperature_bin(
        observations["actual_temperature_K"]
    )
    observations["mf1"] = np.nan
    observations["f1"] = np.nan
    for system, group in observations.groupby("solvent_system", sort=False):
        # The system string is constructed above, never evaluated from raw input.
        observations.loc[group.index, "mf1"] = canonical_f1(
            group, system, mole_fraction_columns=("mole_fraction_1", "mole_fraction_2")
        )
        observations.loc[group.index, "f1"] = canonical_f1(
            group, system, fraction_columns=("volume_fraction_1", "volume_fraction_2")
        )
    observations["composition_group"] = observations["mf1"].map(lambda x: f"{x:.12f}")
    return observations.reset_index(drop=True), pd.DataFrame(
        exclusions, columns=_EXCLUSION_COLUMNS
    )


def measured_endpoints(
    observations: pd.DataFrame,
) -> dict[tuple[str, str, float], float]:
    """Median exact pure logS, with original contributors retained in observations.

    Reuse the benchmark extractor on the strictly validated exact-pure frame.
    Remove its legacy detection-floor effect, if present: every finite positive
    observation in this experiment is scored in its original log10 mol/L units.
    Grouping the retained pure rows by the returned keys reconstructs all medians
    and their original row/source lineage without any synthetic endpoint rows.
    """
    pure = observations.loc[
        observations["kind"].eq("pure") & ~observations["fully_dissolved"]
    ].copy()
    if pure.empty:
        return {}
    endpoints = load_pure_endpoints(pure)
    medians = pure.groupby(["solute_smiles", "solvent_smiles_1", "temperature_K"])[
        "logS"
    ].median()
    for key, median in medians.items():
        endpoints[key] = float(median)
    return endpoints


CASE_COLUMNS = [
    "case_id",
    "solute_smiles",
    "temperature_K",
    "owner_seed",
    "owner_fold",
    "reveal_seed",
    "N",
    "n_support_systems",
    "n_query_systems",
    "cohort",
    "status",
    "reason",
]
SPLIT_COLUMNS = ["case_id", "row_id", "role"]
SYSTEM_COLUMNS = [
    "curve_id",
    "solute_smiles",
    "solvent_system",
    "temperature_K",
    "owner_seed",
    "owner_fold",
    "cohort",
    "solvent_smiles_1",
    "solvent_smiles_2",
]
EXCLUSION_COLUMNS = [
    "row_id",
    "solute_smiles",
    "solvent_system",
    "temperature_K",
    "curve_id",
    "reason",
    "detail",
    "source",
]


def _digest(parts):
    return hashlib.sha256(
        json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _owner(owners, solute):
    entry = owners.get(solute)
    if entry is None:
        return None
    if not isinstance(entry, Mapping):
        raise ValueError(f"Invalid pinned owner for {solute!r}: {entry!r}")
    seed, fold = entry.get("seed"), entry.get("fold")
    if (
        isinstance(seed, bool)
        or not isinstance(seed, Integral)
        or seed != 100
        or isinstance(fold, bool)
        or not isinstance(fold, Integral)
        or fold not in range(5)
    ):
        raise ValueError(f"Owner must be seed 100, fold 0..4 for {solute!r}: {entry!r}")
    return int(seed), int(fold)


def _cohorts(observations):
    proprietary = observations.source.astype(str).str.contains(
        "proprietary", case=False
    )
    return {
        solute: "proprietary" if included else "literature"
        for solute, included in proprietary.groupby(
            observations.solute_smiles, sort=False
        )
        .any()
        .items()
    }


def split_pure_plus_n_binary(observations, *, n_binary_systems=None, seed):
    """Sample whole systems in first-occurrence order, retaining every replicate."""
    if (
        isinstance(n_binary_systems, bool)
        or not isinstance(n_binary_systems, Integral)
        or n_binary_systems < 0
    ):
        raise ValueError("n_binary_systems must be a nonnegative integer")
    pure, binary = observations.kind.eq("pure"), observations.kind.eq("binary")
    systems = observations.loc[binary, "solvent_system"].unique()
    selected = np.random.default_rng(seed).choice(
        systems, size=min(n_binary_systems, len(systems)), replace=False
    )
    chosen = observations.solvent_system.isin(selected)
    support = pd.concat([observations.loc[pure], observations.loc[binary & chosen]])
    return support.copy(), observations.loc[binary & ~chosen].copy()


def systems_inventory(observations, owners):
    """Return physical binary curves independently of episodes and modes."""
    records = []
    cohorts = _cohorts(observations)
    for (solute, system, temperature), rows in observations.loc[
        observations.kind.eq("binary")
    ].groupby(["solute_smiles", "solvent_system", "temperature_K"], sort=False):
        owner = _owner(owners, solute)
        if owner is None:
            continue
        records.append(
            dict(
                curve_id=_digest([solute, system, float(temperature)]),
                solute_smiles=solute,
                solvent_system=system,
                temperature_K=float(temperature),
                owner_seed=owner[0],
                owner_fold=owner[1],
                cohort=cohorts[solute],
                solvent_smiles_1=rows.iloc[0].solvent_smiles_1,
                solvent_smiles_2=rows.iloc[0].solvent_smiles_2,
            )
        )
    return pd.DataFrame(records, columns=SYSTEM_COLUMNS)


def build_cases(observations, owners, *, smoke=False):
    """Create whole-system episodes; caller selects whole-solute smoke cohorts."""
    if not isinstance(owners, Mapping):
        raise ValueError("owners must be the accepted manifest's owner mapping")
    if (
        observations.row_id.isna().any()
        or observations.row_id.astype(str).duplicated().any()
    ):
        raise ValueError("Normalized observation row IDs must be unique and nonmissing")
    if not observations.kind.isin(["pure", "binary"]).all():
        raise ValueError("Normalized kind must be pure or binary")
    cases, splits, exclusions = [], [], []
    cohorts = _cohorts(observations)
    for (solute, temperature), rows in observations.groupby(
        ["solute_smiles", "temperature_K"], sort=False
    ):
        owner = _owner(owners, solute)
        reason = "missing_pinned_owner" if owner is None else ""
        if not rows.kind.eq("binary").any():
            reason = "no_binary_systems"
        if reason:
            for row in rows.itertuples():
                exclusions.append(
                    dict(
                        row_id=row.row_id,
                        solute_smiles=solute,
                        solvent_system=row.solvent_system,
                        temperature_K=float(temperature),
                        curve_id="",
                        reason=reason,
                        detail="",
                        source=row.source,
                    )
                )
            continue
        for seed in REVEAL_SEEDS:
            for n in SUPPORT_SIZES:
                support, query = split_pure_plus_n_binary(
                    rows, n_binary_systems=n, seed=seed
                )
                case_id = _digest(
                    [
                        "pure_plus_n_binary",
                        solute,
                        float(temperature),
                        int(seed),
                        int(n),
                    ]
                )
                cases.append(
                    dict(
                        case_id=case_id,
                        solute_smiles=solute,
                        temperature_K=float(temperature),
                        owner_seed=owner[0],
                        owner_fold=owner[1],
                        reveal_seed=seed,
                        N=n,
                        n_support_systems=support.loc[
                            support.kind.eq("binary"), "solvent_system"
                        ].nunique(),
                        n_query_systems=query.solvent_system.nunique(),
                        cohort=cohorts[solute],
                        status="not_applicable" if query.empty else "eligible",
                        reason="no_held_out_binary_systems" if query.empty else "",
                    )
                )
                splits.extend(
                    dict(
                        case_id=case_id,
                        row_id=row.row_id,
                        role="base_pure" if row.kind == "pure" else "binary_support",
                    )
                    for row in support.itertuples()
                )
                splits.extend(
                    dict(case_id=case_id, row_id=row_id, role="query")
                    for row_id in query.row_id
                )
    return (
        pd.DataFrame(cases, columns=CASE_COLUMNS),
        pd.DataFrame(splits, columns=SPLIT_COLUMNS),
        pd.DataFrame(exclusions, columns=EXCLUSION_COLUMNS),
    )


_COORDINATES = [
    "case_id",
    "curve_id",
    "row_id",
    "composition_group",
    "solute_smiles",
    "solvent_system",
    "temperature_K",
    "actual_temperature_K",
    "solvent_smiles_1",
    "solvent_smiles_2",
    "mole_fraction_1",
    "mole_fraction_2",
    "volume_fraction_1",
    "volume_fraction_2",
    "mf1",
    "f1",
    "owner_seed",
    "owner_fold",
    "reveal_seed",
    "N",
    "cohort",
]
_RESPONSES = [
    "kind",
    "source",
    "logS",
    CONCENTRATION_COLUMN,
    "fully_dissolved",
    "censoring_origin",
]


def isolated_views(cases, split, observations):
    """Store pure observations once; isolate responses at each episode boundary."""
    if split.duplicated(["case_id", "row_id"]).any():
        raise ValueError("Duplicate case/original-row role")
    if not set(split.case_id).issubset(set(cases.case_id)):
        raise ValueError("Split references an unknown case")
    if not split.role.isin(["base_pure", "binary_support", "query"]).all():
        raise ValueError("Unknown split role")
    merged = split.merge(
        observations, on="row_id", how="left", validate="many_to_one", indicator=True
    )
    if not merged["_merge"].eq("both").all():
        raise ValueError("Split references a missing original observation")
    merged["curve_id"] = [
        _digest([solute, system, float(temperature)]) if kind == "binary" else ""
        for solute, system, temperature, kind in zip(
            merged.solute_smiles,
            merged.solvent_system,
            merged.temperature_K,
            merged.kind,
        )
    ]
    episode = cases.set_index("case_id")
    if not (
        merged.solute_smiles.eq(merged.case_id.map(episode.solute_smiles))
        & merged.temperature_K.eq(merged.case_id.map(episode.temperature_K))
    ).all():
        raise ValueError("Split crosses a solute/isotherm boundary")
    pure = merged.loc[merged.role.eq("base_pure")]
    binary = merged.loc[merged.role.eq("binary_support")]
    truth = merged.loc[merged.role.eq("query")]
    if not pure.kind.eq("pure").all():
        raise ValueError("Base support must be genuine pure observations")
    if (
        pure.fully_dissolved.any()
        and not pure.loc[pure.fully_dissolved, "censoring_origin"]
        .eq("artificial_100gL")
        .all()
    ):
        raise ValueError(
            "Naturally censored pure rows are excluded by the inherited protocol"
        )
    if not binary.kind.eq("binary").all() or not truth.kind.eq("binary").all():
        raise ValueError("Support and query must be genuine binary observations")
    if (
        merged.loc[merged.kind.eq("binary")]
        .groupby(["case_id", "solvent_system"])
        .role.nunique()
        .gt(1)
        .any()
    ):
        raise ValueError("A binary system cannot both support and query one episode")
    coordinates = [name for name in _COORDINATES if name in merged]
    responses = [name for name in _RESPONSES if name in merged]
    return {
        "visible_pure": pure.drop_duplicates("row_id")[
            [name for name in coordinates if name not in ("case_id", "curve_id")]
            + ["role", *responses]
        ].reset_index(drop=True),
        "binary_support": binary[[*coordinates, "role", *responses]].reset_index(
            drop=True
        ),
        "query_coordinates": truth[coordinates].reset_index(drop=True),
        "query_truth": truth[[*coordinates, "role", *responses]].reset_index(drop=True),
    }


def mask_observations(frame, *, observation_mode="observed", molecular_weights=None):
    """Return allowlisted model-visible rows and evaluator-only original truth.

    Artificial censoring is applied after role/identity selection. Naturally
    censored observations retain their original limits, never their replacement.
    """
    if observation_mode not in OBSERVATION_MODES:
        raise ValueError(f"Unknown observation mode: {observation_mode}")
    required = {
        "row_id",
        "solute_smiles",
        "logS",
        CONCENTRATION_COLUMN,
        "fully_dissolved",
    }
    if not required.issubset(frame):
        raise ValueError(
            f"Missing observation view columns: {sorted(required - set(frame))}"
        )
    allowed = list(
        dict.fromkeys(
            [
                *_COORDINATES,
                "curve_id",
                "role",
                "reveal_order",
                "kind",
                "source",
                "logS",
                CONCENTRATION_COLUMN,
                "fully_dissolved",
            ]
        )
    )
    visible = frame[[name for name in allowed if name in frame]].copy()
    flags = visible.fully_dissolved.map(_flag)
    if flags.isna().any():
        raise ValueError("Invalid censoring flag in observation view")
    visible["fully_dissolved"] = flags.astype(bool)
    values = visible[CONCENTRATION_COLUMN].to_numpy(float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Observation view requires finite positive concentrations")
    if not np.allclose(
        visible.logS.to_numpy(float), np.log10(values), atol=1e-12, rtol=0
    ):
        raise ValueError("Observation response units disagree")
    mw_by_solute = {
        solute: float(
            molecular_weights[solute]
            if molecular_weights is not None
            else get_mw(solute)
        )
        for solute in visible.solute_smiles.unique()
    }
    mw = visible.solute_smiles.map(mw_by_solute).to_numpy(float)
    if not np.isfinite(mw).all() or (mw <= 0).any():
        raise ValueError("Invalid solute molecular weight in observation view")
    artificial = (~visible.fully_dissolved.to_numpy()) & (values * mw > 100.0)
    if observation_mode == "observed":
        artificial[:] = False
    evaluator = visible.copy()
    evaluator = evaluator.rename(
        columns={
            "logS": "original_logS",
            CONCENTRATION_COLUMN: "original_concentration",
            "fully_dissolved": "original_fully_dissolved",
        }
    )
    evaluator["artificially_censored"] = artificial
    visible["censoring_origin"] = np.where(visible.fully_dissolved, "natural", "none")
    visible.loc[artificial, CONCENTRATION_COLUMN] = 100.0 / mw[artificial]
    visible.loc[artificial, "logS"] = np.log10(100.0 / mw[artificial])
    visible.loc[artificial, "fully_dissolved"] = True
    visible.loc[artificial, "censoring_origin"] = "artificial_100gL"
    return visible, evaluator
