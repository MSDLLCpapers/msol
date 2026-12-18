"""Compare two signed Figure 3 runs on matched episode/system cohorts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from msol.paper_workflow.evaluation import load_publication_manifest, publication_path
from msol.paper_workflow.provenance import object_hash, sha256_file

from .fit import validate_transfer_diagnostics
from .manifest import interaction_transfer_config
from .metrics import (
    SUM_COLUMNS,
    build_cluster_statistics,
    evaluation_views,
    physical_membership,
)
from .pipeline import _csv
from .reporting import (
    METRICS,
    MODES,
    _metric_values,
    report_frames,
    validate_prediction_geometry,
)

INDEPENDENT = "MSol independent"
HIERARCHICAL = "MSol hierarchical"
SERIES = (INDEPENDENT, HIERARCHICAL, "Scenario A", "Lovette", "UNIFAC")
AD_SERIES = SERIES[:3]


def signed_reports(path):
    manifest = load_publication_manifest(path)
    entry = manifest["artifacts"].get("mixture_learning_reports", {})
    files = entry.get("files", {})
    if (
        entry.get("state") != "complete"
        or not files
        or object_hash(files) != entry.get("sha256")
    ):
        raise ValueError("Figure 3 report directory is not complete and signed")
    root = publication_path(manifest, "mixture_learning_reports").resolve()
    for name, digest in files.items():
        relative = Path(name)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative.suffix != ".csv"
        ):
            raise ValueError(f"Unsafe signed report name: {name}")
        if sha256_file(root / relative) != digest:
            raise ValueError(f"Figure 3 report hash mismatch: {name}")
    return manifest, root, files


def _same_frame(first, second, label, keys=None):
    if keys:
        first = first.sort_values(keys).reset_index(drop=True)
        second = second.sort_values(keys).reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(
            first,
            second,
            check_dtype=False,
            atol=1e-9,
            rtol=1e-8,
        )
    except AssertionError as exc:
        raise ValueError(f"Comparison {label} differs between runs") from exc


def combine_predictions(independent, hierarchical):
    """Keep unchanged baselines only after proving values and availability agree."""
    for series in ("Scenario A", "Lovette", "UNIFAC"):
        columns = [
            "case_id",
            "curve_id",
            "row_id",
            "series",
            "logS_pred",
            "status",
            "reason",
        ]
        _same_frame(
            independent.loc[independent.series.eq(series), columns],
            hierarchical.loc[hierarchical.series.eq(series), columns],
            f"{series} baseline",
            keys=["case_id", "curve_id", "row_id"],
        )
    return pd.concat(
        [
            independent.assign(
                series=independent.series.replace({"Scenario D": INDEPENDENT})
            ),
            hierarchical.loc[hierarchical.series.eq("Scenario D")].assign(
                series=HIERARCHICAL
            ),
        ],
        ignore_index=True,
    )


def combine_diagnostics(independent, hierarchical):
    return pd.concat(
        [
            independent.assign(
                series=independent.series.replace({"Scenario D": INDEPENDENT})
            ),
            hierarchical.loc[hierarchical.series.eq("Scenario D")].assign(
                series=HIERARCHICAL
            ),
        ],
        ignore_index=True,
    )


def paired_deltas(statistics, *, bootstrap_draws=2000, seed=2026):
    rows = []
    common = statistics.loc[
        statistics.comparison.eq("four_model_common") & statistics.stratum.eq("all")
    ]
    for budget in range(4):
        frame = common.loc[common.N.eq(budget)]
        solutes = sorted(frame.solute_smiles.unique())
        rng = np.random.default_rng(np.random.SeedSequence([seed, budget]))
        draws = (
            rng.multinomial(
                len(solutes),
                np.full(len(solutes), 1 / len(solutes)),
                size=bootstrap_draws,
            )
            if solutes
            else np.zeros((bootstrap_draws, 0), int)
        )
        matrices = [
            frame.loc[frame.series.eq(series)]
            .set_index("solute_smiles")[SUM_COLUMNS]
            .reindex(solutes, fill_value=0)
            .to_numpy(float)
            for series in (INDEPENDENT, HIERARCHICAL)
        ]
        estimate = _metric_values(matrices[1].sum(axis=0)) - _metric_values(
            matrices[0].sum(axis=0)
        )
        delta = _metric_values(draws @ matrices[1]) - _metric_values(
            draws @ matrices[0]
        )
        for i, metric in enumerate(METRICS):
            finite = delta[:, i][np.isfinite(delta[:, i])]
            low, high = (
                np.percentile(finite, [2.5, 97.5])
                if len(finite) and np.isfinite(estimate[i])
                else (np.nan, np.nan)
            )
            rows.append(
                dict(
                    N=budget,
                    metric=metric,
                    estimate=float(estimate[i]),
                    ci_low=float(low),
                    ci_high=float(high),
                    direction="higher_is_better"
                    if metric == "synergy_balanced_accuracy"
                    else "lower_is_better",
                    contrast="hierarchical_minus_independent",
                    n_solutes=len(solutes),
                    n_valid_bootstrap=len(finite),
                    bootstrap_draws=bootstrap_draws,
                    bootstrap_seed=seed,
                )
            )
    return pd.DataFrame(rows)


def compare(independent_path, hierarchical_path, output_dir, *, bootstrap_draws=2000):
    independent, first_root, first_files = signed_reports(independent_path)
    hierarchical, second_root, second_files = signed_reports(hierarchical_path)
    a = independent["settings"]["mixture_learning"]
    b = hierarchical["settings"]["mixture_learning"]
    if a.get("interaction_transfer") is not None:
        raise ValueError("Independent reference must use independent interactions")
    expected = interaction_transfer_config(
        "hierarchical-j0", shared_sd=1, residual_sd=0.5
    )
    if b.get("interaction_transfer") != expected:
        raise ValueError(
            "Hierarchical run must use the fixed tau=1, rho=0.5 configuration"
        )
    for key in ("snapshot", "owners"):
        if object_hash(independent[key]) != object_hash(hierarchical[key]):
            raise ValueError(f"Comparison {key} bindings differ")
    for key in (
        "source_sha256",
        "figures",
        "smoke",
        "binary_support",
        "binary_support_sizes",
        "reveal_seeds",
        "observation_modes",
        "selected_solutes",
    ):
        if a.get(key) != b.get(key):
            raise ValueError(f"Comparison setting differs: {key}")
    if a.get("figures") != "figure3":
        raise ValueError("This experimental comparison requires Figure-3-only runs")
    if set(a["tables"]) != set(b["tables"]) or any(
        entry["sha256"] != b["tables"][key]["sha256"]
        for key, entry in a["tables"].items()
    ):
        raise ValueError("Comparison prepared physical inputs differ")
    destination = Path(output_dir)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Choose a fresh comparison directory")
    # Verify common physical identities before scoring or writing any comparison.
    for name in (
        "cases.csv",
        "systems.csv",
        "query_coordinates.csv",
        "support_query_membership.csv",
    ):
        _same_frame(_csv(first_root / name), _csv(second_root / name), name)
    cases = _csv(first_root / "cases.csv")
    combined, diagnostics, truth = {}, {}, {}
    for mode in MODES:
        for filename in (
            "visible_query_truth.csv",
            "evaluator_truth.csv",
            "visible_pure.csv",
            "binary_support.csv",
        ):
            _same_frame(
                _csv(first_root / mode / filename),
                _csv(second_root / mode / filename),
                f"{mode}/{filename}",
            )
        predictions = [
            _csv(root / mode / "predictions.csv") for root in (first_root, second_root)
        ]
        detail = [
            _csv(root / mode / "diagnostics.csv") for root in (first_root, second_root)
        ]
        for prediction, diagnostic, config in zip(
            predictions, detail, (None, expected), strict=True
        ):
            validate_transfer_diagnostics(diagnostic, config)
            validate_prediction_geometry(prediction, diagnostic)
        combined[mode] = combine_predictions(*predictions)
        diagnostics[mode] = combine_diagnostics(*detail)
        truth[mode] = evaluation_views(
            _csv(first_root / mode / "visible_query_truth.csv"),
            _csv(first_root / mode / "evaluator_truth.csv"),
        )
    destination.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        visible = _csv(first_root / mode / "visible_query_truth.csv")
        membership = physical_membership(
            cases, visible, combined[mode], paired_predictions=combined, methods=SERIES
        )
        directory = destination / mode
        directory.mkdir()
        membership.to_csv(directory / "common_membership.csv", index=False)
        combined[mode].to_csv(directory / "predictions.csv", index=False)
        for view in (
            ("reports",) if mode == "observed" else ("truth_reports", "bound_reports")
        ):
            query_truth = truth[mode]["truth_reports" if view == "reports" else view]
            statistics, coverage = build_cluster_statistics(
                combined[mode],
                cases,
                query_truth,
                diagnostics[mode],
                paired_predictions=combined,
                series=SERIES,
                ad_series=AD_SERIES,
            )
            frames = report_frames(
                statistics,
                coverage,
                bootstrap_draws=bootstrap_draws,
                series=SERIES,
                ad_series=AD_SERIES,
            )
            target = directory / view
            target.mkdir()
            for name, frame in frames.items():
                frame = frame.replace(
                    {"comparison": {"four_model_common": "all_models_common"}}
                )
                frame.to_csv(target / name, index=False)
            paired_deltas(statistics, bootstrap_draws=bootstrap_draws).to_csv(
                target / "paired_deltas.csv", index=False
            )
    receipt = {
        "status": "SUCCESS",
        "series": list(SERIES),
        "hierarchy": expected,
        "bootstrap_draws": bootstrap_draws,
        "bootstrap_seed": 2026,
        "inputs": {
            "independent_manifest": {
                "path": str(independent_path),
                "sha256": sha256_file(independent_path),
                "reports": object_hash(first_files),
            },
            "hierarchical_manifest": {
                "path": str(hierarchical_path),
                "sha256": sha256_file(hierarchical_path),
                "reports": object_hash(second_files),
            },
        },
        "comparison_source_sha256": sha256_file(Path(__file__)),
        "outputs": {
            p.relative_to(destination).as_posix(): sha256_file(p)
            for p in sorted(destination.rglob("*.csv"))
        },
    }
    (destination / "receipt.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--independent-manifest", type=Path, required=True)
    parser.add_argument("--hierarchical-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    print(
        compare(args.independent_manifest, args.hierarchical_manifest, args.output_dir)
    )


if __name__ == "__main__":
    main()
