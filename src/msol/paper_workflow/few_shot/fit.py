"""Whole-system Figure 3 fits with shared endpoints and explicit point coverage.

Only the current episode's support responses reach a fit. Fitted objects are
reused in memory by actual numerical support/configuration, never persisted.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from msol.paper_workflow.few_shot.native import (
    _diagnostic_value,
    _hash,
    _json,
    _records,
    _training_points,
    figure3_model_config,
    fit_native_support,
    native_fit_identity,
    predict_native_support,
    require_native_scipy,
)
from msol.paper_workflow.few_shot.priors import decode_prior, split_pure_support
from msol.tobit import J0Hierarchy, fit_multi_system_map

from .manifest import validate_interaction_transfer

SERIES = ("Scenario A", "Scenario D", "UNIFAC", "Lovette")
_CASE_FIELDS = [
    "case_id",
    "solute_smiles",
    "temperature_K",
    "owner_seed",
    "owner_fold",
    "reveal_seed",
    "N",
    "cohort",
]
_QUERY_COLUMNS = [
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
PREDICTION_COLUMNS = list(
    dict.fromkeys(
        [
            *_CASE_FIELDS,
            *_QUERY_COLUMNS,
            "observation_mode",
            "series",
            "logS_pred",
            "status",
            "reason",
        ]
    )
)
DIAGNOSTIC_COLUMNS = [
    *_CASE_FIELDS,
    "observation_mode",
    "series",
    "status",
    "reason",
    "n_base_pure_rows",
    "n_binary_support_rows",
    "n_support_systems",
    "n_query_rows",
    "n_query_systems",
    "n_available_query_rows",
    "n_unavailable_query_rows",
    "diagnostics",
]
_MAP_SUPPORT = [
    "row_id",
    "solvent_smiles_1",
    "solvent_smiles_2",
    "f1",
    "logS",
    "fully_dissolved",
]
_MAP_COORDINATES = ["solvent_smiles_1", "solvent_smiles_2", "f1"]


def _predict_map(diagnostic, query):
    endpoints = diagnostic["endpoints"]
    interactions = {
        (row["solvent_smiles_1"], row["solvent_smiles_2"]): (row["J0"], row["J1"])
        for row in diagnostic["interactions"]
    }
    predictions = []
    for row in query.to_dict("records"):
        first, second = row["solvent_smiles_1"], row["solvent_smiles_2"]
        pair = tuple(sorted((first, second)))
        fraction = float(row["f1"]) if first == pair[0] else 1 - float(row["f1"])
        j0, j1 = interactions[pair]
        predictions.append(
            fraction * endpoints[pair[0]]
            + (1 - fraction) * endpoints[pair[1]]
            + fraction * (1 - fraction) * (j0 + (2 * fraction - 1) * j1)
        )
    return np.asarray(predictions, float)


def _validate_inputs(cases, systems, visible_pure, binary_support, query, priors, mode):
    if mode not in {"observed", "masked_100gL"}:
        raise ValueError(f"Unknown observation mode: {mode}")
    if set(query) - set(_QUERY_COLUMNS):
        raise ValueError("Query input must contain coordinates only")
    if cases.case_id.isna().any() or cases.case_id.duplicated().any():
        raise ValueError("Case identities must be unique and nonmissing")
    if systems.curve_id.duplicated().any():
        raise ValueError("System identities must be unique")
    if visible_pure.row_id.duplicated().any():
        raise ValueError("Physical pure support must be stored once")
    if priors.duplicated(
        ["solute_smiles", "temperature_K", "observation_mode", "series"]
    ).any():
        raise ValueError("Duplicate solute/isotherm/view prior")
    case_index = cases.set_index("case_id")
    system_index = systems.set_index("curve_id")
    for frame, role in ((binary_support, "support"), (query, "query")):
        if frame.empty:
            continue
        if frame.duplicated(["case_id", "row_id"]).any():
            raise ValueError(f"Duplicate {role} physical row")
        if (
            not frame.case_id.isin(case_index.index).all()
            or not frame.curve_id.isin(system_index.index).all()
        ):
            raise ValueError(f"Unknown {role} case/system")
        for field in ("solute_smiles", "temperature_K"):
            if not (
                frame[field].eq(frame.case_id.map(case_index[field]))
                & frame[field].eq(frame.curve_id.map(system_index[field]))
            ).all():
                raise ValueError(f"{role} crosses a solute/isotherm boundary")
        if not frame.solvent_system.eq(
            frame.curve_id.map(system_index.solvent_system)
        ).all():
            raise ValueError(f"{role} has inconsistent system identity")
        if not frame.f1.between(0, 1, inclusive="neither").all():
            raise ValueError(f"{role} must contain binary interiors only")
    for case in cases.to_dict("records"):
        support = binary_support.loc[binary_support.case_id.eq(case["case_id"])]
        heldout = query.loc[query.case_id.eq(case["case_id"])]
        if set(support.curve_id) & set(heldout.curve_id):
            raise ValueError("A system cannot both support and query an episode")
        if set(support.row_id) & set(heldout.row_id):
            raise ValueError("A physical row cannot both support and query an episode")
        if (
            int(case["n_support_systems"]) != support.curve_id.nunique()
            or int(case["n_query_systems"]) != heldout.curve_id.nunique()
        ):
            raise ValueError("Episode system counts disagree with prepared membership")
        if heldout.empty and (
            case["status"] != "not_applicable"
            or case["reason"] != "no_held_out_binary_systems"
        ):
            raise ValueError("Missing query rows for an eligible episode")


def validate_transfer_diagnostics(diagnostics, interaction_transfer):
    """Reject outputs from a different estimator before scientific assembly."""
    transfer = validate_interaction_transfer(interaction_transfer)
    for row in diagnostics.to_dict("records"):
        detail = json.loads(row["diagnostics"])
        expected = transfer if row["series"] == "Scenario D" else None
        if detail.get("interaction_transfer") != expected:
            raise ValueError("Fit interaction transfer differs from manifest")
        hierarchy = detail.get("j0_hierarchy")
        if expected is None:
            if hierarchy is not None:
                raise ValueError("Unexpected hierarchical fit diagnostics")
            continue
        if row["status"] == "not_applicable":
            continue
        if (
            not isinstance(hierarchy, dict)
            or hierarchy.get("version") != expected["version"]
            or hierarchy.get("shared_sd") != expected["shared_sd"]
            or hierarchy.get("residual_sd") != expected["residual_sd"]
            or hierarchy.get("normalization") != expected["loading"]
        ):
            raise ValueError("Hierarchy diagnostics differ from frozen configuration")
        pairs = [tuple(pair) for pair in hierarchy["pairs"]]
        priors = detail["prior_means"]
        offset = detail["n_endpoints"]
        reference = J0Hierarchy.from_msol(
            {
                pair: ((priors[offset + 2 * i], 0), (1, 1))
                for i, pair in enumerate(pairs)
            },
            shared_sd=expected["shared_sd"],
            residual_sd=expected["residual_sd"],
        )
        if (
            len(pairs) != detail["n_pairs"]
            or len(set(pairs)) != len(pairs)
            or not np.array_equal(
                hierarchy["loadings"], [reference.loadings[pair] for pair in pairs]
            )
        ):
            raise ValueError("Hierarchy loadings differ from frozen MSol means")


def fit_shard(
    cases,
    systems,
    visible_pure,
    binary_support,
    query_coordinates,
    priors,
    *,
    observation_mode,
    _fit_cache=None,
    interaction_transfer=None,
):
    """Fit each prepared episode and emit every expected row for all four models.

    Diagnostics are episode/model records, including exhausted budgets. Prediction
    rows retain failed points as NaN with a reason; one unavailable native system
    never deletes another system's successful predictions.
    """
    transfer = validate_interaction_transfer(interaction_transfer)
    require_native_scipy()
    _validate_inputs(
        cases,
        systems,
        visible_pure,
        binary_support,
        query_coordinates,
        priors,
        observation_mode,
    )
    predictions, diagnostics = [], []
    cache = {} if _fit_cache is None else _fit_cache
    hierarchy_cache = {}
    for case in cases.to_dict("records"):
        identity = {key: case[key] for key in _CASE_FIELDS}
        pure = visible_pure.loc[
            visible_pure.solute_smiles.eq(case["solute_smiles"])
            & visible_pure.temperature_K.eq(case["temperature_K"])
        ].copy()
        binary = binary_support.loc[binary_support.case_id.eq(case["case_id"])].copy()
        query = query_coordinates.loc[
            query_coordinates.case_id.eq(case["case_id"])
        ].copy()
        exact, bounds = split_pure_support(case, pure)
        for series in SERIES:
            common = dict(identity, observation_mode=observation_mode, series=series)
            counts = dict(
                n_base_pure_rows=len(pure),
                n_binary_support_rows=len(binary),
                n_support_systems=binary.curve_id.nunique(),
                n_query_rows=len(query),
                n_query_systems=query.curve_id.nunique(),
            )
            if query.empty:
                diagnostics.append(
                    dict(
                        common,
                        **counts,
                        status="not_applicable",
                        reason="no_held_out_binary_systems",
                        n_available_query_rows=0,
                        n_unavailable_query_rows=0,
                        diagnostics=_json({"interaction_transfer": transfer})
                        if transfer is not None and series == "Scenario D"
                        else "{}",
                    )
                )
                continue
            fitted = None
            if series in {"Scenario A", "Scenario D"}:
                selected = priors.loc[
                    priors.solute_smiles.eq(case["solute_smiles"])
                    & priors.temperature_K.eq(case["temperature_K"])
                    & priors.observation_mode.eq(observation_mode)
                    & priors.series.eq(series)
                ]
                if len(selected) != 1:
                    raise ValueError(
                        f"Expected exactly one {series} prior for solute/isotherm/view"
                    )
                prior = selected.iloc[0]
                if (int(prior.owner_seed), int(prior.owner_fold)) != (
                    int(case["owner_seed"]),
                    int(case["owner_fold"]),
                ):
                    raise ValueError("Prior owner differs from episode owner")
                endpoints, interactions = decode_prior(prior)
                hierarchy = None
                active_transfer = transfer if series == "Scenario D" else None
                if active_transfer is not None:
                    hierarchy_key = (prior.interaction_priors, _json(active_transfer))
                    if hierarchy_key not in hierarchy_cache:
                        hierarchy_cache[hierarchy_key] = J0Hierarchy.from_msol(
                            interactions,
                            shared_sd=active_transfer["shared_sd"],
                            residual_sd=active_transfer["residual_sd"],
                        )
                    hierarchy = hierarchy_cache[hierarchy_key]
                support = binary[_MAP_SUPPORT].copy()
                numerical_identity = dict(
                    model="multi_system_map",
                    support=_records(support, _MAP_SUPPORT),
                    exact_pure_contributors=exact.row_id.astype(str).tolist(),
                    bounds=_records(bounds, list(bounds)),
                    endpoint_priors=endpoints,
                    interaction_priors=json.loads(prior.interaction_priors),
                    sigma_obs=0.2,
                )
                if hierarchy is not None:
                    numerical_identity["interaction_transfer"] = active_transfer
                    numerical_identity["hierarchy_loadings"] = [
                        [list(pair), value]
                        for pair, value in sorted(hierarchy.loadings.items())
                    ]
                key = _hash(numerical_identity)
                if key not in cache:
                    _, detail = fit_multi_system_map(
                        support,
                        query[_MAP_COORDINATES].iloc[:0],
                        endpoints,
                        interactions,
                        sigma_obs=0.2,
                        pure_lower_bounds=bounds,
                        **(
                            {"j0_hierarchy": hierarchy} if hierarchy is not None else {}
                        ),
                    )
                    if hierarchy is not None:
                        detail["interaction_transfer"] = active_transfer
                        detail["j0_hierarchy"]["normalization"] = active_transfer[
                            "loading"
                        ]
                    cache[key] = (None, detail)
                _, detail = cache[key]
                fit_success = bool(detail.get("success"))
            else:
                train, _ = _training_points(pure, binary, solute=case["solute_smiles"])
                contributor_ids = [
                    str(value) for frame in (pure, binary) for value in frame.row_id
                ]
                config = figure3_model_config(series)
                _, key = native_fit_identity(
                    series, train, model_config=config, support_row_ids=contributor_ids
                )
                if key not in cache:
                    cache[key] = fit_native_support(
                        series,
                        train,
                        model_config=config,
                        support_row_ids=contributor_ids,
                    )
                fitted, detail = cache[key]
                fit_success = fitted is not None
            logs = np.full(len(query), np.nan)
            reasons = np.full(
                len(query),
                detail.get("failure_reason")
                or detail.get("reason")
                or "model_unavailable",
                object,
            )
            if fit_success:
                if fitted is None:
                    logs = _predict_map(detail, query[_MAP_COORDINATES])
                    reasons = np.where(np.isfinite(logs), "", "invalid_prediction")
                else:
                    values, available = predict_native_support(fitted, query)
                    finite = np.isfinite(values) & (values > 0)
                    logs[finite] = np.log10(values[finite])
                    reasons = available.reason.to_numpy()
            valid = np.isfinite(logs)
            status = "success" if valid.all() else "unavailable"
            reason = "" if valid.all() else str(reasons[np.flatnonzero(~valid)[0]])
            detail = {key: value for key, value in detail.items() if key != "identity"}
            detail.update(
                base_pure_row_ids=pure.row_id.astype(str).tolist(),
                support_row_ids=binary.row_id.astype(str).tolist(),
                pure_lower_bound_row_ids=bounds.row_id.astype(str).tolist(),
            )
            diagnostics.append(
                dict(
                    common,
                    **counts,
                    status=status,
                    reason=reason,
                    n_available_query_rows=int(valid.sum()),
                    n_unavailable_query_rows=int((~valid).sum()),
                    diagnostics=_json(_diagnostic_value(detail)),
                )
            )
            for index, point in enumerate(query.to_dict("records")):
                predictions.append(
                    dict(
                        point,
                        **common,
                        logS_pred=float(logs[index]),
                        status="success" if valid[index] else "unavailable",
                        reason="" if valid[index] else str(reasons[index]),
                    )
                )
    return (
        pd.DataFrame(predictions, columns=PREDICTION_COLUMNS),
        pd.DataFrame(diagnostics, columns=DIAGNOSTIC_COLUMNS),
    )
