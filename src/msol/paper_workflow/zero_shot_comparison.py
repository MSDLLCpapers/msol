"""Signed whole-solute comparison of archived and refitted MSol CV observations."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from msol.metrics import synergy_label
from msol.paper_workflow.assembly import _reference_observation_keys
from msol.paper_workflow.baseline_preparation import resolve_signed_file
from msol.paper_workflow.evaluation import (
    COUNT_KEYS,
    METRICS,
    PHYSICAL_KEY,
    _validated,
    align_prediction_points,
    common_prediction_points,
    load_publication_manifest,
    publication_cohorts,
    zero_shot_fold_metrics,
)
from msol.paper_workflow.provenance import csv_signature, sha256_file
from msol.paper_workflow.stages import baseline_config
from msol.pipeline import load_binary_fold_with_endpoints

ARMS = ("on", "off")
COHORTS = ("all", "literature", "proprietary")
CELLS = {(seed, fold) for seed in (100, 200, 300, 400, 500) for fold in range(5)}
SUM_COLUMNS = ["sse", "n_points", "tp", "tn", "fp", "fn"]
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 2026


def signed_predictions(manifest):
    entry = manifest["artifacts"].get("msol_predictions", {})
    if (
        entry.get("state") != "complete"
        or not entry.get("sha256")
        or "rows" not in entry
    ):
        raise ValueError("MSol predictions must be complete and signed")
    with tempfile.TemporaryDirectory(prefix="msol-zero-shot-reference-") as temporary:
        path = resolve_signed_file(
            manifest, "msol_predictions", entry, cache_dir=temporary, download=True
        )
        signature = csv_signature(path)
        if signature["sha256"] != entry["sha256"] or signature["rows"] != entry["rows"]:
            raise ValueError("MSol prediction digest/row count mismatch")
        frame = pd.read_csv(path, low_memory=False)
    if (
        not {"seed", "fold"}.issubset(frame)
        or set(map(tuple, frame[["seed", "fold"]].drop_duplicates().to_numpy()))
        != CELLS
    ):
        raise ValueError("MSol predictions require all 25 fixed CV cells")
    if "series" in frame and not frame.series.eq("MSol").all():
        raise ValueError("MSol artifact contains another estimator")
    return frame, {**signature, "path": entry.get("path", str(path))}


def _archived_query_points(frame, reference):
    """Validate physical truth globally, but never move a prediction to another cell."""
    data = _validated(frame, "on", True)
    ref = _validated(reference, "reference", True)
    if "logS_pred" not in data or not np.isfinite(data.logS_pred.to_numpy(float)).all():
        raise ValueError("on: missing/nonfinite predictions")
    physical = ref.drop_duplicates(PHYSICAL_KEY).reset_index(drop=True)
    match_columns = PHYSICAL_KEY[:3]
    left = data[PHYSICAL_KEY].assign(_prediction_index=np.arange(len(data)))
    right = physical[PHYSICAL_KEY].assign(_physical_index=np.arange(len(physical)))
    left = left.sort_values("f1", kind="stable")
    right = right.sort_values("f1", kind="stable")
    backward = pd.merge_asof(
        left, right, on="f1", by=match_columns, direction="backward", tolerance=1e-8
    )
    forward = pd.merge_asof(
        left, right, on="f1", by=match_columns, direction="forward", tolerance=1e-8
    )
    before = backward._physical_index.to_numpy(float)
    after = forward._physical_index.to_numpy(float)
    has_before, has_after = np.isfinite(before), np.isfinite(after)
    if np.any(has_before & has_after & (before != after)):
        raise ValueError("on: ambiguous matching composition")
    chosen = np.where(has_before, before, after)
    present = np.isfinite(chosen)
    prediction_index = left._prediction_index.to_numpy()[present]
    physical_index = chosen[present].astype(np.int64)
    if not np.allclose(
        data.mf1.to_numpy(float)[prediction_index],
        physical.mf1.to_numpy(float)[physical_index],
        atol=1e-8,
        rtol=0,
    ):
        raise ValueError("on: inconsistent mf1 at canonical physical point")
    same_truth = np.zeros(len(data), dtype=bool)
    same_truth[prediction_index] = np.isclose(
        data.logS_true.to_numpy(float)[prediction_index],
        physical.logS_true.to_numpy(float)[physical_index],
        atol=1e-8,
        rtol=0,
    )
    # Normalize tolerance-equivalent physical coordinates, retaining original
    # seed/fold ownership and actual archived predictions.
    for column in PHYSICAL_KEY:
        data.loc[prediction_index, column] = physical[column].to_numpy()[physical_index]
    globally_present = np.zeros(len(data), dtype=bool)
    globally_present[prediction_index] = True
    cell_keys = ["seed", "fold", *PHYSICAL_KEY]
    in_query_cell = pd.MultiIndex.from_frame(data[cell_keys]).isin(
        pd.MultiIndex.from_frame(ref[cell_keys])
    )
    comparable = in_query_cell & same_truth
    excluded = data.loc[~comparable].copy()
    excluded["exclusion_reason"] = np.select(
        [~globally_present[~comparable], ~same_truth[~comparable]],
        ["unavailable_canonical_physical_point", "changed_canonical_truth"],
        default="different_query_cell",
    )
    return data.loc[comparable].copy(), excluded


def archived_query_coverage(predictions, reference):
    """Audit recomputed query coverage without reassigning archived predictions.

    Changed archived truths and points absent from the new physical inventory
    are explicit coverage exclusions, not rewritten or imputable observations.
    All coverage values returned are integer counts.
    """
    aligned, excluded = _archived_query_points(predictions, reference)
    curve_keys = ["seed", "fold", *PHYSICAL_KEY[:3]]
    return aligned, {
        "n_expected_points": len(reference),
        "n_available_points": len(aligned),
        "n_missing_points": len(reference) - len(aligned),
        "n_matched_points": len(aligned),
        "n_unexpected_points": len(excluded),
        "n_changed_truth_points": int(
            excluded.exclusion_reason.eq("changed_canonical_truth").sum()
        ),
        "n_different_query_cell_points": int(
            excluded.exclusion_reason.eq("different_query_cell").sum()
        ),
        "n_unavailable_canonical_physical_points": int(
            excluded.exclusion_reason.eq("unavailable_canonical_physical_point").sum()
        ),
        "n_unexpected_isotherms": len(excluded[curve_keys].drop_duplicates()),
        "n_unavailable_canonical_solutes": int(
            excluded.loc[
                ~excluded.solute_smiles.isin(reference.solute_smiles),
                "solute_smiles",
            ].nunique()
        ),
    }


def _comparison_points(frames, reference, membership_policy):
    if membership_policy not in ("matched", "recomputed"):
        raise ValueError("Membership policy must be matched or recomputed")
    selected = dict(frames)
    excluded = frames["on"].iloc[:0].copy()
    excluded["exclusion_reason"] = pd.Series(dtype=str)
    if membership_policy == "recomputed":
        selected["on"], excluded = _archived_query_points(frames["on"], reference)
    aligned, _ = align_prediction_points(
        {**selected, "canonical": reference.assign(logS_pred=reference.logS_true)},
        reference,
    )
    complete = common_prediction_points(aligned)
    aligned.pop("canonical")
    return aligned, {arm: complete[arm] for arm in ARMS}, excluded


def matched_points(frames, reference, *, membership_policy="matched"):
    """Find complete canonical curves with real predictions in the same query cell."""
    aligned, complete, _ = _comparison_points(frames, reference, membership_policy)
    return aligned, complete


def _interpretation(membership_policy, audit):
    text = (
        "Fresh AutoGluon/model-selection realizations differ from archived fits: "
        "not a same-regressor causal classifier ablation. "
    )
    if membership_policy == "recomputed":
        pure_only = audit.get("pure_only_proprietary_training_solutes", [])
        text += (
            "Training/test groups are recomputed, not matched to archived folds; "
            "identical seed/fold labels identify query cells, not paired training groups. "
            "Pure-only proprietary-source overlap in train splits before shape selection: "
            f"{len(pure_only)} solutes in "
            f"{audit.get('n_pure_only_proprietary_training_cells', 0)} cells. "
            "Actual shape-selected source memberships are recorded per cell/family "
            "in the membership audit. "
            "Archived predictions retain their original ownership; unavailable and "
            "different-cell queries are excluded, never reassigned. "
            "Changed archived measurement truths exclude affected complete curves; "
            "stored truths and predictions are never rewritten. "
            "Whole-solute paired-observation bootstrap scores are descriptive and "
            "noncausal, not matched-fold inference. "
        )
    else:
        text += "Intervals quantify the paired observed comparison, not independent CV replicates. "
    return text + "Crossing zero does not establish equivalence."


def cluster_statistics(frames):
    """Sum repeated cells within solute, never resample CV cells as replicates."""
    records = []
    for arm in ARMS:
        frame = frames[arm]
        for solute, group in frame.groupby("solute_smiles", sort=True):
            row = dict(
                arm=arm,
                solute_smiles=solute,
                sse=float(np.square(group.logS_pred - group.logS_true).sum()),
                n_points=len(group),
                tp=0,
                tn=0,
                fp=0,
                fn=0,
                n_unlabelable=0,
            )
            for _, curve in group.groupby(
                ["seed", "fold", *PHYSICAL_KEY[1:3]], sort=False
            ):
                truth = synergy_label(
                    curve.f1.to_numpy(float), curve.logS_true.to_numpy(float)
                )
                prediction = synergy_label(
                    curve.f1.to_numpy(float), curve.logS_pred.to_numpy(float)
                )
                if truth is None or prediction is None:
                    row["n_unlabelable"] += 1
                else:
                    row[
                        {(1, 1): "tp", (0, 0): "tn", (0, 1): "fp", (1, 0): "fn"}[
                            (truth, prediction)
                        ]
                    ] += 1
            records.append(row)
    return pd.DataFrame(
        records, columns=["arm", "solute_smiles", *SUM_COLUMNS, "n_unlabelable"]
    )


def _pooled_values(sums):
    sums = np.asarray(sums, dtype=float)
    sse, count, tp, tn, fp, fn = np.moveaxis(sums, -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rmse = np.sqrt(sse / count)
        accuracy = 0.5 * (tp / (tp + fn) + tn / (tn + fp))
    return np.stack([rmse, accuracy], axis=-1)


def paired_deltas(
    statistics, *, cohort="all", bootstrap_draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED
):
    solutes = sorted(statistics.solute_smiles.unique())
    matrices = [
        statistics.loc[statistics.arm.eq(arm)]
        .set_index("solute_smiles")[SUM_COLUMNS]
        .reindex(solutes, fill_value=0)
        .to_numpy(float)
        for arm in ARMS
    ]
    rng = np.random.default_rng(seed)
    weights = (
        rng.multinomial(
            len(solutes), np.full(len(solutes), 1 / len(solutes)), size=bootstrap_draws
        )
        if solutes
        else np.zeros((bootstrap_draws, 0), int)
    )
    values = [_pooled_values(matrix.sum(axis=0)) for matrix in matrices]
    estimate = values[1] - values[0]
    draws = _pooled_values(weights @ matrices[1]) - _pooled_values(
        weights @ matrices[0]
    )
    rows = []
    for index, metric in enumerate(("rmse_log", "synergy_balanced_accuracy")):
        finite = draws[:, index][np.isfinite(draws[:, index])]
        low, high = (
            np.percentile(finite, [2.5, 97.5])
            if len(finite) and np.isfinite(estimate[index])
            else (np.nan, np.nan)
        )
        totals = [matrix.sum(axis=0) for matrix in matrices]
        rows.append(
            dict(
                cohort=cohort,
                metric=metric,
                on=float(values[0][index]),
                off=float(values[1][index]),
                estimate=float(estimate[index]),
                ci_low=float(low),
                ci_high=float(high),
                relative_change_percent=float(100 * estimate[index] / values[0][index])
                if metric == "rmse_log" and values[0][index] > 0
                else np.nan,
                change_percentage_points=float(100 * estimate[index])
                if metric == "synergy_balanced_accuracy"
                else np.nan,
                direction="lower_is_better"
                if metric == "rmse_log"
                else "higher_is_better",
                contrast="off_minus_on",
                n_solutes=len(solutes),
                n_points=int(totals[0][1]),
                on_positive_truth=int(totals[0][2] + totals[0][5]),
                on_negative_truth=int(totals[0][3] + totals[0][4]),
                off_positive_truth=int(totals[1][2] + totals[1][5]),
                off_negative_truth=int(totals[1][3] + totals[1][4]),
                n_valid_bootstrap=len(finite),
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=seed,
                resampling_unit="whole_solute",
                repeated_cells="pooled_within_solute",
            )
        )
    return pd.DataFrame(rows)


def report_frames(
    frames,
    reference,
    cohorts,
    *,
    bootstrap_draws=BOOTSTRAP_DRAWS,
    membership_policy="matched",
    membership_audit=None,
):
    """Score shared complete binary curves; pure endpoints remain descriptive."""
    reference = _validated(reference, "reference", True)
    aligned, complete, excluded = _comparison_points(
        frames, reference, membership_policy
    )
    audit = membership_audit or {}
    interpretation = _interpretation(membership_policy, audit)
    context = {
        "membership_policy": membership_policy,
        "paired_training_groups": audit.get(
            "matched_comparison", membership_policy == "matched"
        ),
        "training_memberships_match": audit.get(
            "training_memberships_match", membership_policy == "matched"
        ),
        "split_memberships_match": audit.get(
            "split_memberships_match", membership_policy == "matched"
        ),
        "n_pure_only_proprietary_training_solutes": len(
            audit.get("pure_only_proprietary_training_solutes", [])
        ),
        "n_pure_only_proprietary_training_cells": audit.get(
            "n_pure_only_proprietary_training_cells", 0
        ),
        "interpretation": interpretation,
    }
    fold_rows, coverage_rows, paired_rows, statistics_rows = [], [], [], []
    curve_keys = ["seed", "fold", *PHYSICAL_KEY[:3]]
    exclusion_rows = []
    cell_keys = ["seed", "fold", *PHYSICAL_KEY]
    for arm in ARMS:
        missing = reference.loc[
            ~pd.MultiIndex.from_frame(reference[cell_keys]).isin(
                pd.MultiIndex.from_frame(aligned[arm][cell_keys])
            )
        ].copy()
        missing["exclusion_reason"] = "missing_prediction_in_canonical_cell"
        unscored = pd.concat([missing, excluded if arm == "on" else excluded.iloc[:0]])
        for keys, rows in unscored.groupby(
            ["seed", "fold", "solute_smiles", "measurement_type", "exclusion_reason"],
            sort=True,
        ):
            exclusion_rows.append(
                dict(
                    arm=arm,
                    **dict(
                        zip(
                            [
                                "seed",
                                "fold",
                                "solute_smiles",
                                "measurement_type",
                                "exclusion_reason",
                            ],
                            keys,
                            strict=True,
                        )
                    ),
                    n_points=len(rows),
                    n_isotherms=len(rows[curve_keys].drop_duplicates()),
                )
            )
    for cohort in COHORTS:
        solutes = cohorts[cohort]
        cohort_ref = reference.loc[reference.solute_smiles.isin(solutes)]
        binary_frames = {
            arm: complete[arm].loc[
                complete[arm].solute_smiles.isin(solutes)
                & complete[arm].measurement_type.eq("binary")
            ]
            for arm in ARMS
        }
        statistics = cluster_statistics(binary_frames)
        statistics_rows.append(statistics.assign(cohort=cohort))
        paired_rows.append(
            paired_deltas(
                statistics, cohort=cohort, bootstrap_draws=bootstrap_draws
            ).assign(
                **context,
                pairing_scope="same_query_cell_observations_not_training_groups"
                if membership_policy == "recomputed"
                else "matched_query_cells",
            )
        )
        for seed, fold in sorted(CELLS):
            for measurement in ("binary", "pure"):
                expected = cohort_ref.loc[
                    cohort_ref.seed.eq(seed)
                    & cohort_ref.fold.eq(fold)
                    & cohort_ref.measurement_type.eq(measurement)
                ]
                for arm in ARMS:
                    available = aligned[arm].loc[
                        aligned[arm].solute_smiles.isin(solutes)
                        & aligned[arm].seed.eq(seed)
                        & aligned[arm].fold.eq(fold)
                        & aligned[arm].measurement_type.eq(measurement)
                    ]
                    common = complete[arm].loc[
                        complete[arm].solute_smiles.isin(solutes)
                        & complete[arm].seed.eq(seed)
                        & complete[arm].fold.eq(fold)
                        & complete[arm].measurement_type.eq(measurement)
                    ]
                    unexpected = (
                        excluded.loc[
                            (
                                True
                                if cohort == "all"
                                else excluded.solute_smiles.isin(solutes)
                            )
                            & excluded.seed.eq(seed)
                            & excluded.fold.eq(fold)
                            & excluded.measurement_type.eq(measurement)
                        ]
                        if arm == "on"
                        else excluded.iloc[:0]
                    )
                    scored = common if measurement == "binary" else available
                    fold_rows.append(
                        dict(
                            cohort=cohort,
                            arm=arm,
                            seed=seed,
                            fold=fold,
                            measurement_type=measurement,
                            **zero_shot_fold_metrics(scored, mt_filter=measurement),
                        )
                    )
                    n_expected = len(expected[curve_keys].drop_duplicates())
                    n_common = len(common[curve_keys].drop_duplicates())
                    coverage_rows.append(
                        dict(
                            cohort=cohort,
                            arm=arm,
                            seed=seed,
                            fold=fold,
                            measurement_type=measurement,
                            n_expected_points=len(expected),
                            n_available_points=len(available),
                            n_missing_points=len(expected) - len(available),
                            n_registered_points=len(available) + len(unexpected),
                            n_unexpected_points=len(unexpected),
                            n_changed_truth_points=int(
                                unexpected.exclusion_reason.eq(
                                    "changed_canonical_truth"
                                ).sum()
                            ),
                            n_different_query_cell_points=int(
                                unexpected.exclusion_reason.eq(
                                    "different_query_cell"
                                ).sum()
                            ),
                            n_unavailable_canonical_physical_points=int(
                                unexpected.exclusion_reason.eq(
                                    "unavailable_canonical_physical_point"
                                ).sum()
                            ),
                            n_unexpected_isotherms=len(
                                unexpected[curve_keys].drop_duplicates()
                            ),
                            n_unavailable_canonical_solutes=unexpected.loc[
                                ~unexpected.solute_smiles.isin(reference.solute_smiles),
                                "solute_smiles",
                            ].nunique(),
                            n_common_points=len(common),
                            n_expected_isotherms=n_expected,
                            n_available_isotherms=len(
                                available[curve_keys].drop_duplicates()
                            ),
                            n_common_complete_isotherms=n_common,
                            n_excluded_isotherms=n_expected - n_common,
                            membership_policy=membership_policy,
                            paired_training_groups=context["paired_training_groups"],
                            scoring_scope="common_complete_binary_isotherms"
                            if measurement == "binary"
                            else "descriptive_available_endpoints",
                        )
                    )
    metrics = pd.DataFrame(fold_rows)
    summary_rows = []
    for (cohort, measurement), group in metrics.groupby(
        ["cohort", "measurement_type"], sort=False
    ):
        for metric in METRICS + COUNT_KEYS:
            values = {arm: group.loc[group.arm.eq(arm), metric].mean() for arm in ARMS}
            delta = values["off"] - values["on"]
            summary_rows.append(
                dict(
                    cohort=cohort,
                    measurement_type=measurement,
                    metric=metric,
                    on_mean=values["on"],
                    off_mean=values["off"],
                    off_minus_on=delta,
                    relative_change_percent=100 * delta / values["on"]
                    if metric == "rmse_log" and values["on"] > 0
                    else np.nan,
                    change_percentage_points=100 * delta
                    if metric == "synergy_balanced_accuracy"
                    else np.nan,
                    n_cells=25,
                    aggregation="descriptive_cell_mean_not_independent_replicates",
                    on_metric_cells=int(
                        group.loc[group.arm.eq("on"), metric].notna().sum()
                    ),
                    off_metric_cells=int(
                        group.loc[group.arm.eq("off"), metric].notna().sum()
                    ),
                    **context,
                )
            )
    return {
        "per_fold_metrics.csv": metrics,
        "summary.csv": pd.DataFrame(summary_rows),
        "paired_deltas.csv": pd.concat(paired_rows, ignore_index=True),
        "coverage.csv": pd.DataFrame(coverage_rows),
        "per_solute_statistics.csv": pd.concat(statistics_rows, ignore_index=True),
        "coverage_exclusions.csv": pd.DataFrame(
            exclusion_rows,
            columns=[
                "arm",
                "seed",
                "fold",
                "solute_smiles",
                "measurement_type",
                "exclusion_reason",
                "n_points",
                "n_isotherms",
            ],
        ),
    }


def compare(reference_manifest, ablation_manifest, output_dir) -> Path:
    from msol.paper_workflow.baseline_preparation import validate_baseline_reference

    destination = Path(output_dir)
    if destination.exists() and (
        not destination.is_dir() or any(destination.iterdir())
    ):
        raise FileExistsError("Choose a fresh/empty zero-shot comparison directory")
    reference = load_publication_manifest(reference_manifest)
    ablation = load_publication_manifest(ablation_manifest)
    audit = validate_baseline_reference(ablation, reference_manifest)
    membership_policy = baseline_config(ablation).get("membership_policy", "matched")
    for manifest, boost in ((reference, 1.8), (ablation, 1.0)):
        if any(
            fold["training_settings"]["msol"].get("synergy_boost") != boost
            for fold in manifest["folds"]
        ):
            raise ValueError(f"Comparison requires boost {boost} in every fold")
    if (
        ablation["artifacts"].get("stages", {}).get("baseline", {}).get("state")
        != "complete"
    ):
        raise ValueError("Ablation baseline assembly is incomplete")
    frames, signatures = {}, {}
    for arm, manifest in zip(ARMS, (reference, ablation), strict=True):
        frames[arm], signatures[arm] = signed_predictions(manifest)
    entry = ablation["snapshot"]["inputs"]["reference_points"]
    canonical_path = Path(entry["path"])
    if sha256_file(canonical_path) != entry["sha256"]:
        raise ValueError("Canonical reference point digest mismatch")
    canonical = _reference_observation_keys(
        pd.read_csv(canonical_path, low_memory=False)
    )
    binary, _ = load_binary_fold_with_endpoints(
        snapshot_path=ablation["snapshot"]["path"]
    )
    cohorts = publication_cohorts(binary)
    reports = report_frames(
        frames,
        canonical,
        cohorts,
        membership_policy=membership_policy,
        membership_audit=audit,
    )
    destination.mkdir(parents=True, exist_ok=True)
    for name, frame in reports.items():
        frame.to_csv(destination / name, index=False, lineterminator="\n")
    receipt = dict(
        reference_manifest={
            "path": str(Path(reference_manifest).resolve()),
            "sha256": sha256_file(reference_manifest),
        },
        ablation_manifest={
            "path": str(Path(ablation_manifest).resolve()),
            "sha256": sha256_file(ablation_manifest),
        },
        predictions=signatures,
        canonical_reference={
            "path": str(canonical_path),
            "sha256": entry["sha256"],
            "rows": len(canonical),
        },
        snapshot_sha256=ablation["snapshot"]["sha256"],
        membership_audit=audit,
        membership_policy=membership_policy,
        paired_training_groups=audit.get(
            "matched_comparison", membership_policy == "matched"
        ),
        coverage_totals=reports["coverage.csv"]
        .groupby(
            ["cohort", "arm", "measurement_type"],
            as_index=False,
        )[
            [
                "n_expected_points",
                "n_available_points",
                "n_missing_points",
                "n_unexpected_points",
                "n_changed_truth_points",
                "n_different_query_cell_points",
                "n_unavailable_canonical_physical_points",
                "n_common_points",
                "n_expected_isotherms",
                "n_common_complete_isotherms",
                "n_excluded_isotherms",
            ]
        ]
        .sum()
        .to_dict("records"),
        reports={name: csv_signature(destination / name) for name in reports},
        bootstrap={
            "draws": BOOTSTRAP_DRAWS,
            "seed": BOOTSTRAP_SEED,
            "unit": "whole_solute",
            "weights": "paired_multinomial",
            "cohorts": list(COHORTS),
            "pairing": "same_seed_fold_physical_query_observations",
            "inference": "descriptive_noncausal_not_matched_fold_inference"
            if membership_policy == "recomputed"
            else "paired_observed_comparison",
        },
        interpretation=_interpretation(membership_policy, audit),
    )
    (destination / "comparison_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-manifest", type=Path, required=True)
    parser.add_argument("--ablation-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    print(compare(args.reference_manifest, args.ablation_manifest, args.output_dir))


if __name__ == "__main__":
    main()
