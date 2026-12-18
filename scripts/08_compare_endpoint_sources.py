"""Compare five zero-shot endpoint variants on complete common publication coverage."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from msol.metrics import mean_ci
from msol.paper_workflow.evaluation import (
    align_prediction_points,
    common_prediction_points,
    load_publication_manifest,
    publication_path,
    zero_shot_fold_metrics,
)

VARIANTS = {
    "MSol": "msol_predictions",
    "MSol (FC endpoints)": "msol_fc_endpoint_predictions",
    "MSol (JA-fitted training endpoints)": "fitted_train_predictions",
    "AutoGluon-Direct": "direct_predictions",
    "Fusion Cycle": "fusion_cycle_predictions",
}
METRICS = ["spearman", "spearman_per_solute", "rmse_log", "synergy_balanced_accuracy"]


def run_publication(manifest_path, output_dir, input_paths=None):
    manifest = load_publication_manifest(manifest_path)
    input_paths = input_paths or {}
    frames = {
        name: pd.read_csv(input_paths.get(key) or publication_path(manifest, key))
        for name, key in VARIANTS.items()
    }
    frames = {
        name: frame.loc[
            frame.get("measurement_type", pd.Series("binary", index=frame.index)).eq(
                "binary"
            )
        ].copy()
        for name, frame in frames.items()
    }
    reference = frames["MSol"]
    cells = set(map(tuple, reference[["seed", "fold"]].drop_duplicates().to_numpy()))
    seeds = manifest["settings"].get("cv_seeds", [100, 200, 300, 400, 500])
    n_folds = manifest["settings"].get(
        "cv_n_folds", manifest["settings"].get("n_folds", 5)
    )
    expected_cells = {(seed, fold) for seed in seeds for fold in range(n_folds)}
    if cells != expected_cells:
        raise ValueError(
            f"Publication baseline missing/extra CV cells: {cells ^ expected_cells}"
        )
    aligned, available = align_prediction_points(frames, reference)
    common = common_prediction_points(aligned)
    rows, coverage = [], []
    for name, frame in common.items():
        for (seed, fold), group in frame.groupby(["seed", "fold"], sort=True):
            rows.append(
                {
                    "model": name,
                    "seed": seed,
                    "fold": fold,
                    **zero_shot_fold_metrics(group),
                }
            )
        coverage.append(
            {
                "model": name,
                "n_common_points": len(frame),
                "n_common_unique_points": len(
                    frame.drop_duplicates(
                        ["solute_smiles", "solvent_system", "temperature_K", "f1"]
                    )
                ),
                "n_common_isotherms": len(
                    frame[
                        ["solute_smiles", "solvent_system", "temperature_K"]
                    ].drop_duplicates()
                ),
                "n_solutes": frame.solute_smiles.nunique(),
            }
        )
        if (
            set(map(tuple, frame[["seed", "fold"]].drop_duplicates().to_numpy()))
            != expected_cells
        ):
            raise ValueError(
                f"No common binary coverage for one or more {name} CV cells"
            )
    per_cell = pd.DataFrame(rows)
    summary = []
    for name in VARIANTS:
        group = per_cell.loc[per_cell.model.eq(name)]
        for metric in METRICS:
            values = group[metric].to_numpy(float)
            mean, half = mean_ci(values)
            summary.append(
                {
                    "model": name,
                    "metric": metric,
                    "mean": mean,
                    "ci_half_width": half,
                    "formatted": f"{mean:.3f} ± {half:.3f}",
                    "n_valid_units": int(np.isfinite(values).sum()),
                    "aggregation_unit": "cv_cell",
                }
            )
    paired = per_cell.loc[per_cell.model.eq("MSol")].merge(
        per_cell.loc[per_cell.model.eq("MSol (JA-fitted training endpoints)")],
        on=["seed", "fold"],
        validate="one_to_one",
        suffixes=("_baseline", "_fitted_train"),
    )
    deltas = paired[["seed", "fold"]].copy()
    comparisons = []
    for metric in METRICS:
        delta = paired[metric + "_fitted_train"] - paired[metric + "_baseline"]
        deltas[metric + "_delta"] = delta
        finite = delta[np.isfinite(delta)]
        p = (
            1.0
            if len(finite) and np.all(finite == 0)
            else float(wilcoxon(finite).pvalue)
            if len(finite)
            else np.nan
        )
        mean, half = mean_ci(finite.to_numpy(float))
        comparisons.append(
            {
                "metric": metric,
                "mean_delta": mean,
                "ci_half_width": half,
                "wilcoxon_p": p,
                "n_paired_cells": len(finite),
            }
        )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    per_cell.to_csv(output / "per_cell_metrics.csv", index=False)
    pd.DataFrame(summary).to_csv(output / "table1_summary.csv", index=False)
    available.merge(pd.DataFrame(coverage), on="model", validate="one_to_one").to_csv(
        output / "coverage.csv", index=False
    )
    deltas.to_csv(output / "paired_deltas.csv", index=False)
    pd.DataFrame(comparisons).to_csv(
        output / "fitted_train_vs_baseline.csv", index=False
    )
    return pd.DataFrame(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publication-manifest", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/08_reporting/paper_readiness/endpoint_ablation"),
    )
    parser.add_argument(
        "--fitted-test-path",
        type=Path,
        help="Optional oracle diagnostics, excluded from publication Table 1",
    )
    for key in VARIANTS.values():
        parser.add_argument("--" + key.replace("_", "-") + "-path", type=Path)
    args = parser.parse_args()
    paths = {key: getattr(args, key + "_path") for key in VARIANTS.values()}
    print(
        run_publication(args.publication_manifest, args.output_dir, paths).to_string(
            index=False
        )
    )
    if args.fitted_test_path:
        frame = pd.read_csv(args.fitted_test_path)
        rows = [
            {
                "model": "MSol (JA-fitted test endpoints, oracle)",
                "seed": seed,
                "fold": fold,
                **zero_shot_fold_metrics(group),
            }
            for (seed, fold), group in frame.groupby(["seed", "fold"], sort=True)
        ]
        diagnostics = pd.DataFrame(rows)
        diagnostics.to_csv(args.output_dir / "oracle_per_cell_metrics.csv", index=False)
        summaries = []
        for metric in METRICS:
            values = diagnostics[metric].to_numpy(float)
            mean, half = mean_ci(values)
            summaries.append(
                {
                    "metric": metric,
                    "mean": mean,
                    "ci_half_width": half,
                    "n_valid_units": int(np.isfinite(values).sum()),
                }
            )
        pd.DataFrame(summaries).to_csv(
            args.output_dir / "oracle_summary.csv", index=False
        )


if __name__ == "__main__":
    main()
