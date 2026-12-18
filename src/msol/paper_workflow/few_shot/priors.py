"""Frozen multi-system A/D priors from held-out owners and visible pure support.

Binary responses and reveal budgets never enter prior inference. Exact pure
replicates supply one Gaussian per solvent; artificial bounds remain likelihood
factors for the downstream solver, not calibration observations.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

import numpy as np
import pandas as pd

from msol.jouyban_acree import curve_solvents
from msol.utils import get_mw

PRIOR_COLUMNS = [
    "solute_smiles",
    "temperature_K",
    "observation_mode",
    "owner_seed",
    "owner_fold",
    "series",
    "endpoint_priors",
    "interaction_priors",
    "endpoint_delta",
    "n_visible_pure",
    "endpoint_diagnostics",
    "j_diagnostics",
]


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _pure_medians(case, pure):
    """Fail closed: callers must pass only visible exact pure rows."""
    required = {
        "solute_smiles",
        "temperature_K",
        "kind",
        "fully_dissolved",
        "solvent_smiles_1",
        "solvent_smiles_2",
        "mole_fraction_1",
        "mole_fraction_2",
        "logS",
        "row_id",
    }
    if not required.issubset(pure.columns):
        raise ValueError(
            f"Missing normalized pure columns: {sorted(required - set(pure.columns))}"
        )
    if pure.empty:
        return {}
    valid = pure["solute_smiles"].eq(case["solute_smiles"])
    valid &= pure["temperature_K"].eq(float(case["temperature_K"]))
    valid &= pure["kind"].eq("pure") & pure["fully_dissolved"].isin([False, 0])
    valid &= pure["solvent_smiles_1"].eq(pure["solvent_smiles_2"])
    valid &= pure["mole_fraction_1"].eq(1) & pure["mole_fraction_2"].eq(0)
    valid &= pure["solvent_smiles_1"].map(lambda s: isinstance(s, str) and bool(s))
    valid &= np.isfinite(pure["logS"].to_numpy(float))
    if "role" in pure:
        valid &= pure["role"].eq("base_pure")
    if (
        not valid.all()
        or pure["row_id"].isna().any()
        or pure["row_id"].duplicated().any()
    ):
        raise ValueError(
            "Prior input must contain unique visible exact same-solute/isotherm pure rows only"
        )
    for name in pure.columns:
        if name.startswith(("mole_fraction_", "volume_fraction_", "weight_fraction_")):
            slot = name.rsplit("_", 1)[-1]
            if slot.isdigit() and int(slot) > 2 and not pure[name].eq(0).all():
                raise ValueError("Additional occupied solvent in pure input")
    return {
        s: float(v)
        for s, v in pure.groupby("solvent_smiles_1")["logS"].median().items()
    }


def split_pure_support(case, pure):
    """Validate support once; bounds never become medians, offsets or features."""
    if "fully_dissolved" not in pure:
        raise ValueError("Missing normalized pure censoring flags")
    if not pure.fully_dissolved.isin([False, True, 0, 1]).all():
        raise ValueError("Invalid pure censoring flags")
    censored = pure.fully_dissolved.astype(bool)
    if censored.any() and (
        "censoring_origin" not in pure
        or not pure.loc[censored, "censoring_origin"].eq("artificial_100gL").all()
    ):
        raise ValueError(
            "Natural pure bounds remain excluded by inherited observed protocol"
        )
    # Reuse the exact-input geometry/identity guard, never its aggregate, to
    # validate bounds. There is no Gaussian centered at the replaced flag.
    validation = pure.copy()
    validation["fully_dissolved"] = False
    _pure_medians(case, validation)
    exact = pure.loc[~censored].copy()
    bounds = pure.loc[censored, ["row_id", "solvent_smiles_1", "logS"]].copy()
    return exact, bounds


def _validate_owners(systems, owners):
    if (
        systems.curve_id.duplicated().any()
        or len(systems[["owner_seed", "owner_fold"]].drop_duplicates()) != 1
    ):
        raise ValueError(
            "Prior inference requires unique systems under one pinned owner"
        )
    for row in systems.to_dict("records"):
        owner = owners.get(row["solute_smiles"])
        if (
            not isinstance(owner, Mapping)
            or (owner.get("seed"), owner.get("fold")) != (100, int(row["owner_fold"]))
            or int(row["owner_seed"]) != 100
            or int(row["owner_fold"]) not in range(5)
        ):
            raise ValueError("Missing or incompatible verified held-out owner")
        for key in ("j_train_solutes", "endpoint_train_solutes"):
            if key not in owner or row["solute_smiles"] in owner[key]:
                raise ValueError(
                    f"Target present in {key} or training provenance missing"
                )


def build_priors(
    systems, visible_pure, model, endpoint, *, validated_owners, observation_mode
):
    """Infer the union of pairs once per solute/isotherm and fitting view."""
    if observation_mode not in {"observed", "masked_100gL"}:
        raise ValueError(f"Unknown observation mode: {observation_mode}")
    if systems.empty:
        return pd.DataFrame(columns=PRIOR_COLUMNS)
    _validate_owners(systems, validated_owners)
    allowed = {
        "curve_id",
        "solute_smiles",
        "solvent_system",
        "temperature_K",
        "owner_seed",
        "owner_fold",
        "cohort",
        "solvent_smiles_1",
        "solvent_smiles_2",
    }
    if set(systems) - allowed:
        raise ValueError("System prior input must contain coordinates only")
    unit_keys = ["solute_smiles", "temperature_K"]
    supported_units = set(systems[unit_keys].itertuples(index=False, name=None))
    if not set(visible_pure[unit_keys].itertuples(index=False, name=None)).issubset(
        supported_units
    ):
        raise ValueError("Pure support contains an unknown solute/isotherm unit")
    if getattr(endpoint, "_offsets", None):
        raise ValueError("Prior inference requires unanchored raw endpoint predictions")
    if getattr(model, "_pipeline", None) is None:
        raise ValueError("Persisted J descriptor pipeline missing; refitting forbidden")
    units = []
    requests = {}
    for (solute, temperature), group in systems.groupby(
        ["solute_smiles", "temperature_K"], sort=True
    ):
        case = dict(solute_smiles=solute, temperature_K=float(temperature))
        pure = visible_pure.loc[
            visible_pure.solute_smiles.eq(solute)
            & visible_pure.temperature_K.eq(temperature)
        ].copy()
        exact, bounds = split_pure_support(case, pure)
        measured = _pure_medians(case, exact)
        pairs = sorted(
            {tuple(curve_solvents(system)) for system in group.solvent_system}
        )
        if any(len(pair) != 2 or pair[0] >= pair[1] for pair in pairs):
            raise ValueError("Systems require canonical distinct solvent pairs")
        solvents = sorted(
            set(measured)
            | set(bounds.solvent_smiles_1)
            | {s for pair in pairs for s in pair}
        )
        requests.setdefault(float(temperature), set()).update(
            (solute, s) for s in solvents
        )
        units.append(
            dict(
                case=case,
                pure=pure,
                exact=exact,
                bounds=bounds,
                measured=measured,
                pairs=pairs,
                solvents=solvents,
                owner=group.iloc[0],
            )
        )
    raw_by_temperature = {
        temperature: endpoint.predict_raw_endpoints_with_uncertainty(
            sorted(pairs), temperature
        )
        for temperature, pairs in sorted(requests.items())
    }
    features, feature_keys = [], []
    for index, unit in enumerate(units):
        case, measured = unit["case"], unit["measured"]
        raw = raw_by_temperature[case["temperature_K"]]
        predictions = {}
        for solvent in unit["solvents"]:
            value = np.asarray(raw[(case["solute_smiles"], solvent)], float)
            if value.shape != (2,) or not np.isfinite(value).all() or value[1] < 0:
                raise ValueError("Invalid raw endpoint prediction/member SD")
            predictions[solvent] = value
        delta = (
            float(
                np.median([measured[s] - predictions[s][0] for s in sorted(measured)])
            )
            if measured
            else 0.0
        )
        if len(measured) < 3:
            delta = float(np.clip(delta, -0.6, 0.6))
        mw = float(get_mw(case["solute_smiles"]))
        if not np.isfinite(mw) or mw <= 0:
            raise ValueError("Invalid solute molecular weight")
        cap = float(np.log10(100 / mw))
        a, d = {}, {}
        for solvent, prediction in predictions.items():
            known = solvent in measured
            mean = (
                measured[solvent] if known else min(float(prediction[0] + delta), cap)
            )
            a[solvent] = [mean, 0.2 if known else 1.0]
            d[solvent] = [mean, 0.2 if known else float(np.hypot(0.35, prediction[1]))]
        unit.update(
            a=a,
            d=d,
            delta=delta,
            diagnostics=dict(
                raw_predictions={s: value.tolist() for s, value in predictions.items()},
                visible_pure_medians=measured,
                missing_mean_cap=cap,
                molecular_weight=mw,
                delta_clipped=len(measured) < 3,
                pure_row_ids=sorted(map(str, unit["pure"].row_id)),
                exact_pure_row_ids=sorted(map(str, unit["exact"].row_id)),
                pure_lower_bound_row_ids=sorted(map(str, unit["bounds"].row_id)),
            ),
        )
        for first, second in unit["pairs"]:
            features.append(
                {
                    model.solute_smiles_column: case["solute_smiles"],
                    model.solvent_smiles_columns[0]: first,
                    model.solvent_smiles_columns[1]: second,
                    model.temperature_column: case["temperature_K"],
                    model.endpoint_columns[0]: a[first][0],
                    model.endpoint_columns[1]: a[second][0],
                }
            )
            feature_keys.append((index, (first, second)))
    inferred = {}
    for start in range(0, len(features), 512):
        batch = features[start : start + 512]
        transformed = model.featurize(pd.DataFrame(batch), fit=False)
        values = [
            np.asarray(value, float)
            for value in model.predict_j_with_uncertainty(transformed)
        ]
        if (
            len(values) != 4
            or any(
                value.shape != (len(batch),) or not np.isfinite(value).all()
                for value in values
            )
            or any((value <= 0).any() for value in values[2:])
        ):
            raise ValueError("Invalid frozen pair-specific J predictions/uncertainties")
        for offset, key in enumerate(feature_keys[start : start + 512]):
            inferred[key] = (
                [float(value[offset]) for value in values[:2]],
                [float(value[offset]) for value in values[2:]],
            )
    rows = []
    for index, unit in enumerate(units):
        interactions = [
            {
                "solvents": list(pair),
                "mean": inferred[index, pair][0],
                "sd": inferred[index, pair][1],
            }
            for pair in unit["pairs"]
        ]
        common = dict(
            **unit["case"],
            observation_mode=observation_mode,
            owner_seed=int(unit["owner"].owner_seed),
            owner_fold=int(unit["owner"].owner_fold),
            endpoint_delta=unit["delta"],
            n_visible_pure=len(unit["measured"]),
            endpoint_diagnostics=_json(unit["diagnostics"]),
            j_diagnostics=_json({"pairs": interactions}),
        )
        for series, endpoints, priors in (
            (
                "Scenario A",
                unit["a"],
                [
                    {"solvents": list(pair), "mean": [0.0, 0.0], "sd": [3.0, 1.5]}
                    for pair in unit["pairs"]
                ],
            ),
            ("Scenario D", unit["d"], interactions),
        ):
            rows.append(
                dict(
                    common,
                    series=series,
                    endpoint_priors=_json(endpoints),
                    interaction_priors=_json(priors),
                )
            )
    return pd.DataFrame(rows, columns=PRIOR_COLUMNS)


def decode_prior(record):
    endpoints = json.loads(record["endpoint_priors"])
    interactions = json.loads(record["interaction_priors"])
    pair_map = {}
    for entry in interactions:
        pair = tuple(entry["solvents"])
        if (
            len(pair) != 2
            or any(not isinstance(s, str) or not s for s in pair)
            or pair[0] >= pair[1]
            or pair in pair_map
            or not set(pair).issubset(endpoints)
        ):
            raise ValueError(
                "Duplicate, noncanonical or missing-endpoint interaction prior"
            )
        pair_map[pair] = (entry["mean"], entry["sd"])
    if not endpoints or not pair_map:
        raise ValueError("Empty shared prior inventory")
    for value in endpoints.values():
        array = np.asarray(value, float)
        if array.shape != (2,) or not np.isfinite(array).all() or array[1] <= 0:
            raise ValueError("Invalid shared endpoint Gaussian factor")
    for means, sds in pair_map.values():
        if (
            np.asarray(means).shape != (2,)
            or np.asarray(sds).shape != (2,)
            or not np.isfinite([means, sds]).all()
            or np.any(np.asarray(sds) <= 0)
        ):
            raise ValueError("Invalid pair interaction Gaussian factor")
    return endpoints, pair_map
