"""Figure 3 episode reports, reconstructible from ordinary numerical CSVs.

Bootstrap units are whole solutes. Each N has its own query universe; source
strata and both fitting views reuse that N's parent-cohort bootstrap draws.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from msol.paper_workflow.few_shot.metrics import (
    AD_SERIES,
    COUNT_COLUMNS,
    KEY_COLUMNS,
    QUERY_KEYS,
    SERIES,
    STATISTIC_COLUMNS,
    STRATA,
    SUM_COLUMNS,
    _require,
    _same_metadata,
    build_cluster_statistics,
    evaluation_views,
    physical_membership,
    validate_query_accounting,
)

COMPARISONS = ("four_model_common", "ad_common", "available")
METRICS = ("rmse_log", "synergy_balanced_accuracy", "shortfall_pct")
MODES = ("observed", "masked_100gL")
REPORT_FILES = (
    "summary.csv",
    "ad_common_summary.csv",
    "stratified_summary.csv",
    "available_summary.csv",
    "cluster_statistics.csv",
    "coverage.csv",
)


def _validated_statistics(statistics, *, series=SERIES):
    if statistics.empty and not len(statistics.columns):
        return pd.DataFrame(columns=STATISTIC_COLUMNS)
    _require(statistics, STATISTIC_COLUMNS, "cluster-statistics")
    frame = statistics.copy()
    if frame.duplicated(KEY_COLUMNS + ["solute_smiles"]).any():
        raise ValueError("Duplicate solute/episode-summary cluster-statistics keys")
    for column, choices in (
        ("comparison", COMPARISONS),
        ("stratum", STRATA),
        ("series", series),
        ("N", range(4)),
    ):
        if not frame[column].isin(choices).all():
            raise ValueError(f"Invalid cluster-statistics {column}")
    for column in SUM_COLUMNS + COUNT_COLUMNS:
        values = pd.to_numeric(frame[column], errors="raise").to_numpy(float)
        if (
            not np.isfinite(values).all()
            or (values < 0).any()
            or (column in COUNT_COLUMNS and (values != np.floor(values)).any())
        ):
            raise ValueError(f"Invalid numeric cluster statistic: {column}")
        frame[column] = values
    for numerator, denominator in (
        ("squared_error_sum", "exact_weight"),
        ("deficit_sum", "censored_weight"),
    ):
        if ((frame[denominator] == 0) & (frame[numerator] != 0)).any():
            raise ValueError(f"Nonzero {numerator} without {denominator}")
    for weight, count in (
        ("exact_weight", "n_exact_observations"),
        ("censored_weight", "n_censored_observations"),
        ("tp", "n_positive_curves"),
        ("tn", "n_negative_curves"),
    ):
        if (frame[weight] > frame[count] + 1e-9).any():
            raise ValueError(f"Contradictory weighted/unique denominators: {weight}")
    if (frame.deficit_sum > 100 * frame.censored_weight + 1e-8).any():
        raise ValueError("Concentration shortfall exceeds 100 percent")
    if not frame.n_query_observations.eq(
        frame.n_exact_observations + frame.n_censored_observations
    ).all():
        raise ValueError("Query counts disagree with exact/bound counts")
    if (
        (frame.n_labelable_curves > frame.n_original_curves)
        | (frame.n_positive_curves > frame.n_labelable_curves)
        | (frame.n_negative_curves > frame.n_labelable_curves)
        | (
            frame.n_positive_curves + frame.n_negative_curves
            != frame.n_labelable_curves
        )
    ).any():
        raise ValueError("Contradictory unique synergy class counts")
    for weighted, count in (
        (frame.tp + frame.fn, frame.n_positive_curves),
        (frame.tn + frame.fp, frame.n_negative_curves),
    ):
        if ((weighted > count + 1e-9) | ((weighted == 0) != (count == 0))).any():
            raise ValueError("Contradictory synergy confusion/class denominators")
    return frame.sort_values(KEY_COLUMNS + ["solute_smiles"]).reset_index(drop=True)


def _metric_values(totals):
    values = np.full(totals.shape[:-1] + (3,), np.nan)
    sse, exact, deficit, censored, tp, tn, fp, fn = np.moveaxis(totals[..., :8], -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        values[..., 0] = np.where(exact > 0, np.sqrt(sse / exact), np.nan)
        values[..., 1] = np.where(
            ((tp + fn) > 0) & ((tn + fp) > 0),
            0.5 * (tp / (tp + fn) + tn / (tn + fp)),
            np.nan,
        )
        values[..., 2] = np.where(censored > 0, deficit / censored, np.nan)
    return values


def report_frames(
    statistics,
    coverage,
    *,
    bootstrap_draws=2000,
    seed=2026,
    series=SERIES,
    ad_series=AD_SERIES,
):
    """Reconstruct all six numerical reports without filesystem mutations."""
    if (
        isinstance(bootstrap_draws, bool)
        or not isinstance(bootstrap_draws, (int, np.integer))
        or bootstrap_draws < 0
    ):
        raise ValueError("bootstrap_draws must be a nonnegative integer")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    checked = _validated_statistics(statistics, series=series)
    all_series = series
    records = []
    numeric = SUM_COLUMNS + COUNT_COLUMNS
    for comparison in COMPARISONS:
        methods = ad_series if comparison == "ad_common" else all_series
        for budget in range(4):
            parent = checked.loc[
                checked.comparison.eq(comparison) & checked.N.eq(budget)
            ]
            solutes = sorted(
                parent.loc[parent.stratum.eq("all"), "solute_smiles"].unique()
            )
            # The same sorted parent universe and seed give identical mode/stratum
            # draws. N deliberately has a separate, potentially changing universe.
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), budget]))
            draws = (
                rng.multinomial(
                    len(solutes),
                    np.full(len(solutes), 1 / len(solutes)),
                    size=bootstrap_draws,
                )
                if solutes
                else np.zeros((bootstrap_draws, 0), int)
            )
            for stratum in STRATA:
                selected = parent.loc[parent.stratum.eq(stratum)]
                if not set(selected.solute_smiles).issubset(solutes):
                    raise ValueError(
                        "Source stratum has no parent solute draw universe"
                    )
                for series in methods:
                    panel = selected.loc[selected.series.eq(series)]
                    matrix = (
                        panel.set_index("solute_smiles")[numeric]
                        .reindex(solutes, fill_value=0)
                        .to_numpy(float)
                    )
                    totals = matrix.sum(axis=0)
                    estimate = _metric_values(totals)
                    bootstrapped = _metric_values(draws @ matrix[:, : len(SUM_COLUMNS)])
                    denominators = dict(zip(numeric, totals, strict=True))
                    denominators.update(
                        {name: int(denominators[name]) for name in COUNT_COLUMNS}
                    )
                    denominators.update(
                        n_solutes=int((matrix[:, len(SUM_COLUMNS)] > 0).sum()),
                        n_bootstrap_solutes=len(solutes),
                        positive_weight=float(totals[4] + totals[7]),
                        negative_weight=float(totals[5] + totals[6]),
                        labelable_weight=float(totals[4:8].sum()),
                    )
                    for index, metric in enumerate(METRICS):
                        finite = bootstrapped[:, index][
                            np.isfinite(bootstrapped[:, index])
                        ]
                        low, high = (
                            np.percentile(finite, [2.5, 97.5])
                            if len(finite) and np.isfinite(estimate[index])
                            else (np.nan, np.nan)
                        )
                        records.append(
                            dict(
                                comparison=comparison,
                                stratum=stratum,
                                series=series,
                                N=budget,
                                metric=metric,
                                estimate=float(estimate[index]),
                                ci_low=float(low),
                                ci_high=float(high),
                                n_valid_bootstrap=len(finite),
                                bootstrap_draws=int(bootstrap_draws),
                                bootstrap_seed=int(seed),
                                **denominators,
                            )
                        )
    summary = pd.DataFrame(records)
    return {
        "summary.csv": summary.loc[
            summary.comparison.eq("four_model_common") & summary.stratum.eq("all")
        ].reset_index(drop=True),
        "ad_common_summary.csv": summary.loc[
            summary.comparison.eq("ad_common") & summary.stratum.eq("all")
        ].reset_index(drop=True),
        "stratified_summary.csv": summary.loc[~summary.stratum.eq("all")].reset_index(
            drop=True
        ),
        "available_summary.csv": summary.loc[
            summary.comparison.eq("available") & summary.stratum.eq("all")
        ].reset_index(drop=True),
        "cluster_statistics.csv": checked,
        "coverage.csv": coverage.copy(),
    }


def write_reports(
    statistics, coverage, reporting_dir, *, bootstrap_draws=2000, seed=2026
):
    reports = report_frames(
        statistics, coverage, bootstrap_draws=bootstrap_draws, seed=seed
    )
    destination = Path(reporting_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for filename, frame in reports.items():
        frame.to_csv(destination / filename, index=False)
    return reports


def validate_prediction_geometry(predictions, diagnostics):
    """Reconstruct finite A/D predictions from saved shared-endpoint MAP results."""
    records = diagnostics.loc[diagnostics.series.isin(AD_SERIES)]
    if records.empty:
        return
    fit_rows = predictions.groupby(["case_id", "series"], sort=False).indices
    for record in records.to_dict("records"):
        positions = fit_rows.get((record["case_id"], record["series"]))
        if positions is None:
            continue
        points = predictions.iloc[positions]
        points = points.loc[points.status.eq("success")]
        if points.empty:
            continue
        try:
            detail = json.loads(record["diagnostics"])
            endpoints = detail["endpoints"]
            interactions = {
                (row["solvent_smiles_1"], row["solvent_smiles_2"]): (
                    row["J0"],
                    row["J1"],
                )
                for row in detail["interactions"]
            }
            values = []
            for point in points.to_dict("records"):
                pair = tuple(
                    sorted((point["solvent_smiles_1"], point["solvent_smiles_2"]))
                )
                fraction = (
                    float(point["f1"])
                    if point["solvent_smiles_1"] == pair[0]
                    else 1 - float(point["f1"])
                )
                j0, j1 = interactions[pair]
                values.append(
                    fraction * endpoints[pair[0]]
                    + (1 - fraction) * endpoints[pair[1]]
                    + fraction * (1 - fraction) * (j0 + (2 * fraction - 1) * j1)
                )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Missing or invalid A/D prediction geometry evidence"
            ) from exc
        if not np.allclose(
            values, points.logS_pred.to_numpy(float), rtol=1e-8, atol=1e-8
        ):
            raise ValueError("Predictions contradict fitted A/D geometry")


def _validate_membership(cases, systems, query_coordinates, split_manifest):
    _require(
        systems,
        ["curve_id", "solute_smiles", "solvent_system", "temperature_K"],
        "systems",
    )
    if systems.curve_id.duplicated().any():
        raise ValueError("Duplicate physical system inventory")
    if query_coordinates.duplicated(["case_id", "row_id"]).any():
        raise ValueError("Duplicate query coordinates")
    _same_metadata(
        query_coordinates, systems, ["curve_id"], list(systems), "query system"
    )
    _same_metadata(
        query_coordinates,
        cases,
        ["case_id"],
        [
            "solute_smiles",
            "temperature_K",
            "N",
            "reveal_seed",
            "owner_seed",
            "owner_fold",
        ],
        "query episode",
    )
    if split_manifest is None:
        return
    _require(split_manifest, ["case_id", "row_id", "role"], "split")
    if (
        split_manifest.duplicated(["case_id", "row_id"]).any()
        or not split_manifest.role.isin(["base_pure", "binary_support", "query"]).all()
        or not split_manifest.case_id.isin(cases.case_id).all()
    ):
        raise ValueError("Invalid physical support/query role inventory")
    expected = pd.MultiIndex.from_frame(query_coordinates[["case_id", "row_id"]])
    actual = pd.MultiIndex.from_frame(
        split_manifest.loc[split_manifest.role.eq("query"), ["case_id", "row_id"]]
    )
    if len(expected) != len(actual) or not expected.isin(actual).all():
        raise ValueError("Split/query physical membership differs")
    # Physical binary rows must remain wholly in support or wholly in query in
    # each episode, even when their role changes in another seed/budget.
    physical = query_coordinates.drop_duplicates("row_id").set_index("row_id").curve_id
    binary = split_manifest.loc[~split_manifest.role.eq("base_pure")].copy()
    binary["curve_id"] = binary.row_id.map(physical)
    known = binary.dropna(subset=["curve_id"])
    if known.groupby(["case_id", "curve_id"]).role.nunique().gt(1).any():
        raise ValueError("A held-out system also appears in binary support")


def validate_support_evidence(
    cases, split_manifest, diagnostics, *, visible_pure=None, binary_support=None
):
    """Bind fitted contributors and censored pure factors to prepared roles."""
    if split_manifest is None:
        return
    if visible_pure is not None:
        _require(visible_pure, ["row_id", "fully_dissolved"], "pure support")
        if visible_pure.row_id.duplicated().any():
            raise ValueError("Physical pure support must be stored once")
        expected_pure = set(
            split_manifest.loc[split_manifest.role.eq("base_pure"), "row_id"].astype(
                str
            )
        )
        if set(visible_pure.row_id.astype(str)) != expected_pure:
            raise ValueError(
                "Pure-support physical membership differs from prepared roles"
            )
    if binary_support is not None:
        expected = pd.MultiIndex.from_frame(
            split_manifest.loc[
                split_manifest.role.eq("binary_support"), ["case_id", "row_id"]
            ]
        )
        actual = pd.MultiIndex.from_frame(binary_support[["case_id", "row_id"]])
        if (
            actual.has_duplicates
            or len(actual) != len(expected)
            or not actual.isin(expected).all()
        ):
            raise ValueError(
                "Binary-support physical membership differs from prepared roles"
            )
        counts = binary_support.groupby("case_id").curve_id.nunique()
        if not cases.n_support_systems.eq(cases.case_id.map(counts).fillna(0)).all():
            raise ValueError(
                "Selected support-system counts differ from physical membership"
            )
    active = diagnostics.loc[~diagnostics.status.eq("not_applicable")]
    if active.empty:
        return
    support = split_manifest.loc[
        split_manifest.role.isin(["base_pure", "binary_support"]),
        ["case_id", "role", "row_id"],
    ]
    row_ids = support.row_id.astype(str).to_numpy()
    contributors = {
        key: set(row_ids[positions])
        for key, positions in support.groupby(
            ["case_id", "role"], sort=False
        ).indices.items()
    }
    pure_bounds = (
        set(visible_pure.loc[visible_pure.fully_dissolved, "row_id"].astype(str))
        if visible_pure is not None
        else set()
    )
    for record in active.to_dict("records"):
        detail = json.loads(record["diagnostics"])
        for role, field, count in (
            ("base_pure", "base_pure_row_ids", "n_base_pure_rows"),
            ("binary_support", "support_row_ids", "n_binary_support_rows"),
        ):
            expected_ids = contributors.get((record["case_id"], role), set())
            actual_ids = detail.get(field)
            if (
                not isinstance(actual_ids, list)
                or len(actual_ids) != len(set(actual_ids))
                or set(actual_ids) != expected_ids
                or record[count] != len(expected_ids)
            ):
                raise ValueError(f"Fit lost or added physical {role} contributors")
        if visible_pure is not None:
            expected_bounds = pure_bounds.intersection(detail["base_pure_row_ids"])
            supplied_bounds = detail.get("pure_lower_bound_row_ids")
            if (
                not isinstance(supplied_bounds, list)
                or len(supplied_bounds) != len(set(supplied_bounds))
                or set(supplied_bounds) != expected_bounds
            ):
                raise ValueError("Fit lost or added a censored pure factor")


def assemble_figure3(
    cases,
    systems,
    query_coordinates,
    visible_truth_by_mode,
    evaluator_by_mode,
    predictions_by_mode,
    diagnostics_by_mode,
    output_dir,
    *,
    split_manifest=None,
    visible_pure_by_mode=None,
    binary_support_by_mode=None,
):
    """Validate and export Figure 3 evidence and three reconstructible views.

    Returns ``{relative_csv_path: Path}`` below output_dir. The caller owns the
    sole publication-manifest directory registration and its file signatures.
    There is no analysis manifest, signature sidecar, network I/O, or fitting.
    """
    for mapping in (
        visible_truth_by_mode,
        evaluator_by_mode,
        predictions_by_mode,
        diagnostics_by_mode,
    ):
        if set(mapping) != set(MODES):
            raise ValueError(
                "Figure 3 requires observed and masked_100gL scientific inventories"
            )
    _validate_membership(cases, systems, query_coordinates, split_manifest)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    outputs = {}

    def save(relative, frame):
        path = destination / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        outputs[relative] = path

    save("cases.csv", cases)
    save("systems.csv", systems)
    save("query_coordinates.csv", query_coordinates)
    if split_manifest is not None:
        save("support_query_membership.csv", split_manifest)
    if visible_pure_by_mode is not None and set(visible_pure_by_mode) != set(MODES):
        raise ValueError("Both pure-support fitting views are required")
    if binary_support_by_mode is not None and set(binary_support_by_mode) != set(MODES):
        raise ValueError("Both binary-support fitting views are required")
    original_reference = None
    for mode in MODES:
        visible, evaluator = visible_truth_by_mode[mode], evaluator_by_mode[mode]
        predictions, diagnostics = predictions_by_mode[mode], diagnostics_by_mode[mode]
        if (
            "observation_mode" not in predictions
            or not predictions.observation_mode.eq(mode).all()
            or "observation_mode" not in diagnostics
            or not diagnostics.observation_mode.eq(mode).all()
        ):
            raise ValueError(
                "Scientific fitting-view identity differs from report view"
            )
        expected = pd.MultiIndex.from_frame(query_coordinates[QUERY_KEYS])
        actual = pd.MultiIndex.from_frame(visible[QUERY_KEYS])
        if len(expected) != len(actual) or not actual.isin(expected).all():
            raise ValueError("Observed/masked physical query membership differs")
        _same_metadata(
            visible,
            query_coordinates,
            QUERY_KEYS,
            list(query_coordinates),
            "scoring coordinate",
        )
        validate_query_accounting(predictions, cases, visible, diagnostics)
        validate_prediction_geometry(predictions, diagnostics)
        validate_support_evidence(
            cases,
            split_manifest,
            diagnostics,
            visible_pure=None
            if visible_pure_by_mode is None
            else visible_pure_by_mode[mode],
            binary_support=None
            if binary_support_by_mode is None
            else binary_support_by_mode[mode],
        )
        views = evaluation_views(visible, evaluator)
        truth = views["truth_reports"]
        original = (
            truth[QUERY_KEYS + ["logS", "fully_dissolved"]]
            .sort_values(QUERY_KEYS)
            .reset_index(drop=True)
        )
        if original_reference is None:
            original_reference = original
        else:
            pd.testing.assert_frame_equal(
                original, original_reference, check_dtype=False, rtol=0, atol=1e-12
            )
        save(f"{mode}/predictions.csv", predictions)
        save(f"{mode}/diagnostics.csv", diagnostics)
        save(f"{mode}/visible_query_truth.csv", visible)
        save(f"{mode}/evaluator_truth.csv", evaluator)
        if visible_pure_by_mode is not None:
            save(f"{mode}/visible_pure.csv", visible_pure_by_mode[mode])
        if binary_support_by_mode is not None:
            save(f"{mode}/binary_support.csv", binary_support_by_mode[mode])
        for name, methods in (
            ("common_membership", SERIES),
            ("ad_common_membership", AD_SERIES),
        ):
            save(
                f"{mode}/{name}.csv",
                physical_membership(
                    cases,
                    visible,
                    predictions,
                    paired_predictions=predictions_by_mode,
                    methods=methods,
                ),
            )
        scoring = {"reports": truth} if mode == "observed" else views
        for view, query_truth in scoring.items():
            stats, coverage = build_cluster_statistics(
                predictions,
                cases,
                query_truth,
                diagnostics,
                paired_predictions=predictions_by_mode,
            )
            frames = write_reports(stats, coverage, destination / mode / view)
            for filename in frames:
                outputs[f"{mode}/{view}/{filename}"] = (
                    destination / mode / view / filename
                )
            save(f"{mode}/{view}/query_truth.csv", query_truth)
            save(f"{mode}/{view}/query_membership.csv", query_coordinates)
    return outputs
