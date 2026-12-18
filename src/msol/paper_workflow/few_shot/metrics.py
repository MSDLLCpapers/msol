"""Figure 3 whole-system query scoring and whole-solute sufficient statistics.

A common cohort is an episode/system intersection across methods AND fitting
views. It is never intersected across budgets or reveal seeds. Failed points
remain in the scientific inventory, but only complete systems enter scores.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from msol.constants import PURE_ENDPOINT_TOLERANCE, SYNERGY_TOLERANCE
from msol.paper_workflow.few_shot.manifest import REVEAL_SEEDS

SERIES = ("Scenario A", "Scenario D", "Lovette", "UNIFAC")
AD_SERIES = SERIES[:2]
KEY_COLUMNS = ["comparison", "stratum", "series", "N"]
SUM_COLUMNS = [
    "squared_error_sum",
    "exact_weight",
    "deficit_sum",
    "censored_weight",
    "tp",
    "tn",
    "fp",
    "fn",
]
COUNT_COLUMNS = [
    "n_original_curves",
    "n_exact_observations",
    "n_censored_observations",
    "n_labelable_curves",
    "n_positive_curves",
    "n_negative_curves",
    "n_query_observations",
    "n_cases",
    "n_fits",
    "n_support_system_selections",
]
STATISTIC_COLUMNS = KEY_COLUMNS + ["solute_smiles"] + SUM_COLUMNS + COUNT_COLUMNS
COVERAGE_COLUMNS = KEY_COLUMNS + [
    "case_id",
    "curve_id",
    "solute_smiles",
    "reveal_seed",
    "status",
    "reason",
    "n_expected_rows",
    "n_available_rows",
    "n_unavailable_rows",
    "n_support_systems",
    "n_query_systems",
]
STRATA = ("all", "literature", "proprietary")
FIT_KEYS = ["case_id", "series"]
QUERY_KEYS = ["case_id", "curve_id", "row_id"]


def shortfall_pct(logS_pred, log_bound):
    """Model-visible lower-bound concentration deficit, in percent."""
    prediction, bound = np.broadcast_arrays(
        np.asarray(logS_pred, float), np.asarray(log_bound, float)
    )
    if not np.isfinite(prediction).all() or not np.isfinite(bound).all():
        raise ValueError("Shortfall requires finite log10 predictions and bounds")
    with np.errstate(over="ignore"):
        return -100 * np.expm1(np.minimum(0, np.log(10) * (prediction - bound)))


def metrics_from_statistics(statistics):
    totals = (
        statistics[SUM_COLUMNS].sum()
        if isinstance(statistics, pd.DataFrame)
        else statistics
    )
    positive, negative = totals["tp"] + totals["fn"], totals["tn"] + totals["fp"]
    return {
        "rmse_log": float(np.sqrt(totals["squared_error_sum"] / totals["exact_weight"]))
        if totals["exact_weight"] > 0
        else np.nan,
        "synergy_balanced_accuracy": float(
            0.5 * (totals["tp"] / positive + totals["tn"] / negative)
        )
        if positive > 0 and negative > 0
        else np.nan,
        "shortfall_pct": float(totals["deficit_sum"] / totals["censored_weight"])
        if totals["censored_weight"] > 0
        else np.nan,
    }


def _require(frame, columns, name):
    missing = set(columns) - set(frame)
    if missing:
        raise ValueError(f"Missing {name} columns: {sorted(missing)}")
    if frame[list(columns)].isna().any().any():
        raise ValueError(f"Missing values in {name}")


def _same_metadata(frame, reference, keys, columns, name):
    columns = [
        column
        for column in columns
        if column in frame and column in reference and column not in keys
    ]
    joined = frame[keys + columns].merge(
        reference[keys + columns],
        on=keys,
        how="left",
        validate="many_to_one",
        suffixes=("", "_reference"),
        indicator=True,
    )
    if not joined._merge.eq("both").all():
        raise ValueError(f"Unknown identity in {name}")
    for column in columns:
        left, right = joined[column], joined[f"{column}_reference"]
        if pd.api.types.is_numeric_dtype(right) and not pd.api.types.is_bool_dtype(
            right
        ):
            same = np.isclose(
                pd.to_numeric(left, errors="coerce"),
                right,
                rtol=0,
                atol=1e-12,
                equal_nan=True,
            )
        else:
            same = left.fillna("").astype(str).eq(right.fillna("").astype(str))
        if not np.all(same):
            raise ValueError(f"Conflicting {name} metadata: {column}")


def validate_query_accounting(
    predictions, cases, query_truth, diagnostics, *, series=SERIES
):
    """Require every episode/model and every expected physical query cell.

    NaN is permitted only for an explicitly unavailable point. An episode can
    have partial native availability; this does not delete its other systems.
    Empty-query episodes instead require not_applicable fit diagnostics.
    """
    _require(
        cases,
        [
            "case_id",
            "solute_smiles",
            "temperature_K",
            "owner_seed",
            "owner_fold",
            "reveal_seed",
            "N",
            "cohort",
            "n_support_systems",
            "n_query_systems",
            "status",
        ],
        "case",
    )
    if (
        cases.case_id.duplicated().any()
        or cases.duplicated(
            ["solute_smiles", "temperature_K", "reveal_seed", "N"]
        ).any()
    ):
        raise ValueError("Duplicate episode identity")
    if not cases.owner_seed.eq(100).all() or not cases.owner_fold.isin(range(5)).all():
        raise ValueError("Scoring requires pinned seed-100 held-out owners")
    if (
        cases.groupby("solute_smiles")[["owner_fold", "cohort"]]
        .nunique()
        .gt(1)
        .any()
        .any()
    ):
        raise ValueError("A solute cannot have multiple owners or publication cohorts")
    if (
        not cases.cohort.isin(STRATA[1:]).all()
        or not cases.N.isin(range(4)).all()
        or not cases.reveal_seed.isin(REVEAL_SEEDS).all()
    ):
        raise ValueError("Unknown episode cohort, support budget, or reveal seed")
    _require(
        query_truth,
        QUERY_KEYS
        + [
            "solute_smiles",
            "solvent_system",
            "temperature_K",
            "f1",
            "mf1",
            "logS",
            "fully_dissolved",
        ],
        "query truth",
    )
    if query_truth.duplicated(["case_id", "row_id"]).any():
        raise ValueError("Duplicate query observation identity")
    if "role" in query_truth and not query_truth.role.eq("query").all():
        raise ValueError("Only genuine query-role observations can be scored")
    if "kind" in query_truth and not query_truth.kind.eq("binary").all():
        raise ValueError("Only binary query observations can be scored")
    if not query_truth.fully_dissolved.map(
        lambda value: isinstance(value, (bool, np.bool_))
    ).all():
        raise ValueError("Query censoring flags must be booleans")
    if (
        not np.isfinite(
            query_truth[["temperature_K", "f1", "mf1", "logS"]].to_numpy(float)
        ).all()
        or not query_truth[["f1", "mf1"]].gt(0).all().all()
        or not query_truth[["f1", "mf1"]].lt(1).all().all()
    ):
        raise ValueError("Queries require finite binary-interior coordinates and truth")
    _same_metadata(query_truth, cases, ["case_id"], list(cases), "query case")
    immutable = [
        name
        for name in (
            "curve_id",
            "solute_smiles",
            "solvent_system",
            "temperature_K",
            "f1",
            "mf1",
            "logS",
            "fully_dissolved",
            "source",
        )
        if name in query_truth
    ]
    if query_truth.groupby("row_id")[immutable].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Conflicting original query observation truth")
    counts = query_truth.groupby("case_id").size()
    systems = query_truth.groupby("case_id").curve_id.nunique()
    if not cases.n_query_systems.eq(cases.case_id.map(systems).fillna(0)).all():
        raise ValueError("Episode query-system counts disagree with membership")
    empty = cases.n_query_systems.eq(0)
    if (
        not cases.loc[empty, "status"].eq("not_applicable").all()
        or not cases.loc[~empty, "status"].eq("eligible").all()
    ):
        raise ValueError("Invalid empty/nonempty query episode status")
    if empty.any() and (
        "reason" not in cases
        or not cases.loc[empty, "reason"].eq("no_held_out_binary_systems").all()
    ):
        raise ValueError("Empty queries require no_held_out_binary_systems accounting")
    _require(diagnostics, FIT_KEYS + ["status", "n_query_rows"], "fit diagnostics")
    if diagnostics.duplicated(FIT_KEYS).any():
        raise ValueError("Duplicate fit diagnostic identity")
    expected_fits = pd.MultiIndex.from_product([cases.case_id, series], names=FIT_KEYS)
    actual_fits = pd.MultiIndex.from_frame(diagnostics[FIT_KEYS])
    if (
        len(actual_fits) != len(expected_fits)
        or not actual_fits.isin(expected_fits).all()
    ):
        raise ValueError("Incomplete or unexpected episode/model fit inventory")
    _same_metadata(
        diagnostics,
        cases,
        ["case_id"],
        list(cases.drop(columns=["status", "reason"], errors="ignore")),
        "fit case",
    )
    if not diagnostics.n_query_rows.eq(diagnostics.case_id.map(counts).fillna(0)).all():
        raise ValueError("Fit diagnostics contradict query row counts")
    _require(predictions, QUERY_KEYS + ["series", "status"], "prediction")
    if (
        "logS_pred" not in predictions
        or predictions.duplicated(QUERY_KEYS + ["series"]).any()
    ):
        raise ValueError("Missing values or Duplicate prediction identity")
    expected = query_truth[QUERY_KEYS].merge(
        pd.DataFrame({"series": series}), how="cross"
    )
    actual_keys = pd.MultiIndex.from_frame(predictions[QUERY_KEYS + ["series"]])
    expected_keys = pd.MultiIndex.from_frame(expected)
    if (
        len(actual_keys) != len(expected_keys)
        or not actual_keys.isin(expected_keys).all()
    ):
        raise ValueError("Incomplete expected query accounting")
    _same_metadata(
        predictions,
        query_truth,
        QUERY_KEYS,
        list(query_truth.drop(columns=["status", "reason"], errors="ignore")),
        "prediction query",
    )
    _same_metadata(
        predictions,
        cases,
        ["case_id"],
        list(cases.drop(columns=["status", "reason"], errors="ignore")),
        "prediction case",
    )
    finite = np.isfinite(predictions.logS_pred.to_numpy(float))
    if not predictions.status.isin(
        ["success", "unavailable"]
    ).all() or not np.array_equal(finite, predictions.status.eq("success")):
        raise ValueError("Finite predictions and point availability disagree")
    if (~finite).any() and (
        "reason" not in predictions
        or predictions.loc[~finite, "reason"].fillna("").eq("").any()
    ):
        raise ValueError("Unavailable points require explicit reasons")
    fit_rows = predictions.groupby(FIT_KEYS, sort=False).indices
    for record in diagnostics.to_dict("records"):
        positions = fit_rows.get((record["case_id"], record["series"]))
        total = 0 if positions is None else len(positions)
        valid = 0 if positions is None else int(finite[positions].sum())
        status = (
            "not_applicable"
            if total == 0
            else "success"
            if valid == total
            else "unavailable"
        )
        if record["status"] != status:
            raise ValueError("Fit status contradicts point availability")
        if status != "success" and not str(record.get("reason", "") or "").strip():
            raise ValueError("Unavailable/empty fits require explicit reasons")
        for field, value in (
            ("n_available_query_rows", valid),
            ("n_unavailable_query_rows", total - valid),
        ):
            if field in record and record[field] != value:
                raise ValueError(f"Contradictory diagnostic {field}")


def _complete_systems(predictions):
    complete = set()
    success = predictions.status.eq("success").to_numpy()
    values = None
    groups = predictions.groupby(["case_id", "curve_id", "series"], sort=False).indices
    for key, positions in groups.items():
        if success[positions].all():
            if values is None:
                values = predictions.logS_pred.to_numpy()
            if np.isfinite(np.asarray(values[positions], float)).all():
                complete.add(tuple(key))
    return complete


def _paired_complete_systems(predictions, paired_predictions):
    views = (
        list(paired_predictions.values())
        if paired_predictions is not None
        else [predictions]
    )
    expected = pd.MultiIndex.from_frame(predictions[QUERY_KEYS + ["series"]])
    for view in views:
        _require(view, QUERY_KEYS + ["series", "status"], "paired prediction")
        actual = pd.MultiIndex.from_frame(view[QUERY_KEYS + ["series"]])
        if (
            actual.has_duplicates
            or len(actual) != len(expected)
            or not actual.isin(expected).all()
        ):
            raise ValueError(
                "Paired fitting views have different physical query inventories"
            )
        _same_metadata(
            view,
            predictions,
            QUERY_KEYS + ["series"],
            [
                "solute_smiles",
                "solvent_system",
                "temperature_K",
                "f1",
                "mf1",
                "N",
                "reveal_seed",
                "owner_seed",
                "owner_fold",
            ],
            "paired query coordinate",
        )
    return {id(view): _complete_systems(view) for view in views}


def _members_from_complete(pairs, complete, methods):
    return {
        pair
        for pair in pairs
        if all((*pair, method) in members for members in complete for method in methods)
    }


def system_membership(predictions, *, paired_predictions=None, methods=SERIES):
    """Episode/system membership complete for all methods in every supplied view."""
    complete = _paired_complete_systems(predictions, paired_predictions)
    pairs = set(
        map(tuple, predictions[["case_id", "curve_id"]].drop_duplicates().to_numpy())
    )
    return _members_from_complete(pairs, complete.values(), methods)


def physical_membership(
    cases, query_truth, predictions, *, paired_predictions=None, methods=SERIES
):
    members = system_membership(
        predictions, paired_predictions=paired_predictions, methods=methods
    )
    selected = [
        tuple(key) in members for key in query_truth[["case_id", "curve_id"]].to_numpy()
    ]
    columns = [
        name
        for name in (
            "case_id",
            "curve_id",
            "row_id",
            "solute_smiles",
            "solvent_system",
            "temperature_K",
            "f1",
            "mf1",
        )
        if name in query_truth
    ]
    return (
        query_truth.loc[selected, columns]
        .sort_values(QUERY_KEYS)
        .reset_index(drop=True)
    )


def _curve_labels(rows):
    keys = ["case_id", "curve_id"]
    coordinate = "composition_group" if "composition_group" in rows else "mf1"
    censored = rows.groupby(keys, sort=False).fully_dissolved.any()
    sampled = rows.groupby(keys + [coordinate], sort=False).agg(
        f1=("f1", "median"),
        truth=("logS", "median"),
        prediction=("logS_pred", "median"),
    )
    fractions = sampled.f1.to_numpy(float)
    values = sampled[["truth", "prediction"]].to_numpy(float)
    for key, positions in sampled.groupby(level=keys, sort=False).indices.items():
        if censored.at[key]:
            continue
        f1, medians = fractions[positions], values[positions]
        if len(f1) < 3 or np.ptp(f1) < 0.3 or not np.isfinite(medians).all():
            continue
        extremes = (f1 <= f1.min() + PURE_ENDPOINT_TOLERANCE) | (
            f1 >= f1.max() - PURE_ENDPOINT_TOLERANCE
        )
        if extremes.all():
            continue
        labels = medians[~extremes].max(axis=0) > (
            medians[extremes].max(axis=0) + SYNERGY_TOLERANCE
        )
        yield key[1], int(labels[0]), int(labels[1])


def _statistics(rows, cases):
    exact = rows.loc[~rows.fully_dissolved]
    bound = rows.loc[rows.fully_dissolved]
    weight = 1 / len(REVEAL_SEEDS)
    sums = dict.fromkeys(SUM_COLUMNS, 0.0)
    sums.update(
        squared_error_sum=float(np.square(exact.logS_pred - exact.logS).sum() * weight),
        exact_weight=len(exact) * weight,
        deficit_sum=float(shortfall_pct(bound.logS_pred, bound.logS).sum() * weight),
        censored_weight=len(bound) * weight,
    )
    labels = []
    for curve_id, truth, prediction in _curve_labels(rows):
        sums[
            {(1, 1): "tp", (0, 0): "tn", (0, 1): "fp", (1, 0): "fn"}[
                (truth, prediction)
            ]
        ] += weight
        labels.append((curve_id, truth))
    selected_cases = cases.loc[cases.case_id.isin(rows.case_id)]
    counts = dict(
        n_original_curves=rows.curve_id.nunique(),
        n_exact_observations=exact.row_id.nunique(),
        n_censored_observations=bound.row_id.nunique(),
        n_labelable_curves=len({curve for curve, _ in labels}),
        n_positive_curves=len({curve for curve, label in labels if label == 1}),
        n_negative_curves=len({curve for curve, label in labels if label == 0}),
        n_query_observations=rows.row_id.nunique(),
        n_cases=rows.case_id.nunique(),
        n_fits=rows.case_id.nunique(),
        n_support_system_selections=int(selected_cases.n_support_systems.sum()),
    )
    return {**sums, **counts}


def build_cluster_statistics(
    predictions,
    cases,
    query_truth,
    diagnostics,
    *,
    paired_predictions=None,
    series=SERIES,
    ad_series=AD_SERIES,
):
    """Return sufficient statistics and explicit per-episode/system availability.

    ``paired_predictions`` maps observation modes to their complete prediction
    inventories. Supply both modes to obtain Figure 3's paired common cohorts.
    The four positional frames describe just the scoring view being evaluated.
    """
    if cases.empty and not len(cases.columns):
        return pd.DataFrame(columns=STATISTIC_COLUMNS), pd.DataFrame(
            columns=COVERAGE_COLUMNS
        )
    validate_query_accounting(
        predictions, cases, query_truth, diagnostics, series=series
    )
    paired_complete = _paired_complete_systems(predictions, paired_predictions)
    pairs = set(
        map(tuple, predictions[["case_id", "curve_id"]].drop_duplicates().to_numpy())
    )
    common = _members_from_complete(pairs, paired_complete.values(), series)
    ad = _members_from_complete(pairs, paired_complete.values(), ad_series)
    complete = paired_complete.get(id(predictions))
    if complete is None:
        complete = _complete_systems(predictions)
    joined = predictions.drop(
        columns=[
            column
            for column in query_truth
            if column not in QUERY_KEYS
            and column in predictions
            and column not in ["series", "status", "reason", "logS_pred"]
        ]
    ).merge(query_truth, on=QUERY_KEYS, validate="many_to_one")
    joined = joined.drop(
        columns=[
            column for column in ("N", "cohort", "reveal_seed") if column in joined
        ]
    ).merge(
        cases[["case_id", "N", "cohort", "reveal_seed"]],
        on="case_id",
        validate="many_to_one",
    )
    case_records = cases.to_dict("records")
    case_clusters = cases.groupby(["N", "solute_smiles"], sort=False).indices
    model_positions = joined.groupby("series", sort=False).indices
    availability = {}
    records, coverage = [], []
    for comparison, members, methods in (
        ("four_model_common", common, series),
        ("ad_common", ad, ad_series),
        ("available", None, series),
    ):
        for series in methods:
            positions = model_positions.get(series, [])
            model = joined.iloc[positions]
            if series not in availability:
                by_case = {}
                success = model.status.eq("success").to_numpy()
                system_rows = model.groupby(["case_id", "curve_id"], sort=False).indices
                for (case_id, curve_id), indices in sorted(
                    system_rows.items(), key=lambda item: item[1][0]
                ):
                    by_case.setdefault(case_id, []).append(
                        (curve_id, indices, int(success[indices].sum()))
                    )
                availability[series] = (by_case, {})
            by_case, failure_reasons = availability[series]
            included = [
                (
                    (case_id, curve_id, series) in complete
                    if members is None
                    else (case_id, curve_id) in members
                )
                for case_id, curve_id in model[["case_id", "curve_id"]].to_numpy()
            ]
            selected = model.loc[included]
            cluster_records = []
            for (budget, solute), rows in selected.groupby(
                ["N", "solute_smiles"], sort=True
            ):
                # Source strata partition whole solutes, so their statistics are
                # identical to the corresponding all-source cluster, including
                # floating-point accumulation and replicate/synergy ordering.
                cluster_records.append(
                    (
                        rows.cohort.iloc[0],
                        dict(
                            comparison=comparison,
                            series=series,
                            N=budget,
                            solute_smiles=solute,
                            **_statistics(
                                rows, cases.iloc[case_clusters[(budget, solute)]]
                            ),
                        ),
                    )
                )
            for stratum in STRATA:
                records.extend(
                    dict(record, stratum=stratum)
                    for cohort, record in cluster_records
                    if stratum == "all" or cohort == stratum
                )
            for case in case_records:
                groups = by_case.get(case["case_id"], [("", (), 0)])
                for curve_id, indices, available in groups:
                    total = len(indices)
                    kept = (
                        (case["case_id"], curve_id, series) in complete
                        if members is None
                        else (case["case_id"], curve_id) in members
                    )
                    status = (
                        "not_applicable"
                        if not total
                        else "included"
                        if kept
                        else "unavailable"
                        if available < total
                        else "excluded_common"
                    )
                    if not total:
                        reason = "no_held_out_binary_systems"
                    elif kept:
                        reason = ""
                    else:
                        key = (case["case_id"], curve_id)
                        if key not in failure_reasons:
                            rows = model.iloc[indices]
                            failure_reasons[key] = (
                                ";".join(
                                    sorted(
                                        set(
                                            rows.loc[
                                                rows.status.eq("unavailable"), "reason"
                                            ]
                                            .dropna()
                                            .astype(str)
                                        )
                                    )
                                )
                                or "incomplete_paired_method_system"
                            )
                        reason = failure_reasons[key]
                    for stratum in ("all", case["cohort"]):
                        coverage.append(
                            dict(
                                comparison=comparison,
                                stratum=stratum,
                                series=series,
                                N=case["N"],
                                case_id=case["case_id"],
                                curve_id=curve_id,
                                solute_smiles=case["solute_smiles"],
                                reveal_seed=case["reveal_seed"],
                                status=status,
                                reason=reason,
                                n_expected_rows=total,
                                n_available_rows=available,
                                n_unavailable_rows=total - available,
                                n_support_systems=case["n_support_systems"],
                                n_query_systems=case["n_query_systems"],
                            )
                        )
    return pd.DataFrame(records, columns=STATISTIC_COLUMNS), pd.DataFrame(
        coverage, columns=COVERAGE_COLUMNS
    )


def evaluation_views(query_truth, evaluator_truth):
    """Restore originally exact artificial bounds, never natural unknown values."""
    required = ["row_id", "original_logS", "original_fully_dissolved"]
    _require(evaluator_truth, required, "evaluator truth")
    original = evaluator_truth[required].drop_duplicates()
    if original.row_id.duplicated().any():
        raise ValueError("Conflicting original evaluator truth")
    coordinates = [
        name
        for name in (
            "solute_smiles",
            "solvent_system",
            "temperature_K",
            "actual_temperature_K",
            "solvent_smiles_1",
            "solvent_smiles_2",
            "f1",
            "mf1",
            "source",
            "kind",
        )
        if name in evaluator_truth and name in query_truth
    ]
    physical = evaluator_truth[["row_id", *coordinates]].drop_duplicates()
    if physical.row_id.duplicated().any():
        raise ValueError("Conflicting evaluator physical coordinates")
    _same_metadata(
        query_truth, physical, ["row_id"], coordinates, "evaluator physical coordinate"
    )
    if not original.original_fully_dissolved.map(
        lambda value: isinstance(value, (bool, np.bool_))
    ).all():
        raise ValueError("Original censoring flags must be booleans")
    merged = query_truth.merge(
        original, on="row_id", how="left", validate="many_to_one"
    )
    if (
        merged[required[1:]].isna().any().any()
        or not np.isfinite(merged.original_logS.to_numpy(float)).all()
    ):
        raise ValueError("Missing or nonfinite original query truth")
    natural = merged.original_fully_dissolved.to_numpy(bool)
    if not query_truth.fully_dissolved.to_numpy(bool)[natural].all() or not np.allclose(
        query_truth.logS.to_numpy(float)[natural],
        merged.original_logS.to_numpy(float)[natural],
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("Natural bound flag or magnitude changed")
    artificial = ~natural & query_truth.fully_dissolved.to_numpy(bool)
    if (
        "censoring_origin" in query_truth
        and not query_truth.loc[artificial, "censoring_origin"]
        .eq("artificial_100gL")
        .all()
    ):
        raise ValueError("Only artificial bounds can restore exact evaluator truth")
    if "artificially_censored" in evaluator_truth:
        flags = evaluator_truth[["row_id", "artificially_censored"]].drop_duplicates()
        if flags.row_id.duplicated().any():
            raise ValueError("Conflicting artificial-bound provenance")
        declared = (
            query_truth[["row_id"]]
            .merge(flags, on="row_id", how="left", validate="many_to_one")
            .artificially_censored
        )
        if declared.isna().any() or not np.array_equal(declared.to_numpy(), artificial):
            raise ValueError(
                "Artificial-bound evaluator provenance differs from visible flags"
            )
    exact = ~natural & ~artificial
    if not np.allclose(
        query_truth.logS.to_numpy(float)[exact],
        merged.original_logS.to_numpy(float)[exact],
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("An exact query response changed without an artificial bound")
    if (
        query_truth.logS.to_numpy(float)[artificial]
        > merged.original_logS.to_numpy(float)[artificial] + 1e-12
    ).any():
        raise ValueError("Artificial lower bound exceeds original exact response")
    truth = query_truth.copy()
    truth["logS"] = merged.original_logS.to_numpy()
    truth["fully_dissolved"] = natural
    return {"truth_reports": truth, "bound_reports": query_truth.copy()}
