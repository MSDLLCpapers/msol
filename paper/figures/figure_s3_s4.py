"""Figures S3 and S4: render source-stratified SI comparisons from completed publication artifacts."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from msol.metrics import tukey_multiple_comparison
from msol.paper_workflow.evaluation import (
    align_prediction_points,
    companion_path,
    load_publication_manifest,
    publication_cohorts,
    publication_path,
    query_rows,
    source_metric_reports,
)
from msol.pipeline import load_fold_frame
from msol.plots import COLORS, setup_plotting_style

MODELS = {
    "MSol": "msol_predictions",
    "AutoGluon-Direct": "direct_predictions",
    "Fusion Cycle": "fusion_cycle_predictions",
}
METRICS = ["spearman_per_solute", "rmse_log", "synergy_balanced_accuracy"]
LABELS = ["Per-solute Spearman", r"$\log_{10}$ RMSE", "Balanced synergy accuracy"]
FEW_SHOT_MODELS = ("MSol-FS", "UNIFAC", "Lovette", "Fusion Cycle Ref-Ens", "Log-Linear")
FEW_SHOT_COLORS = {
    "MSol-FS": COLORS["primary"],
    "Fusion Cycle Ref-Ens": COLORS["tertiary_1"],
    "UNIFAC": COLORS["tertiary_4"],
    "Lovette": COLORS["secondary"],
    "Log-Linear": COLORS["axes"],
}


def load_figure2_frames(path):
    """Read exact-query primary/companion artifacts from one publication manifest."""
    manifest = load_publication_manifest(path)
    paths = {
        "few_shot_predictions": publication_path(manifest, "few_shot_predictions"),
        "few_shot_coverage": companion_path(
            manifest, "few_shot_predictions", "few_shot_coverage"
        ),
    }
    predictions = query_rows(pd.read_csv(paths["few_shot_predictions"]))
    coverage = pd.read_csv(paths["few_shot_coverage"])
    if not set(FEW_SHOT_MODELS) <= set(coverage.series):
        raise ValueError("Figure2 coverage must account for all five few-shot models")
    if set(predictions.series) - set(FEW_SHOT_MODELS):
        raise ValueError("Unexpected Figure2 few-shot model")
    finite = np.isfinite(predictions[["logS_true", "logS_pred"]].to_numpy(float)).all(
        axis=1
    )
    predictions = predictions.loc[finite].copy()
    frames = {}
    for model in FEW_SHOT_MODELS:
        frame = predictions.loc[predictions.series.eq(model)].copy()
        declared = coverage.loc[coverage.series.eq(model), "n_query_points"].sum()
        if declared != len(frame):
            raise ValueError(
                f"Figure2 query availability disagrees with coverage: {model}"
            )
        frames[model] = frame
    return frames


def render(units, track, output_dir, coverage):
    setup_plotting_style()
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), squeeze=False)
    units = units.reindex(
        columns=["cohort", "coverage_basis", "model", "spearman", *METRICS]
    )
    metrics = ["spearman", *METRICS[1:]] if track == "few_shot" else METRICS
    for row, cohort in enumerate(("literature", "proprietary")):
        selected = units.loc[
            units.cohort.eq(cohort) & units.coverage_basis.eq("available")
        ]
        counts = coverage.loc[
            coverage.cohort.eq(cohort) & coverage.coverage_basis.eq("available")
        ].set_index("model")
        models = list(counts.index)
        for col, (metric, label) in enumerate(zip(metrics, LABELS)):
            ax = axes[row, col]
            ax.grid(False, which="both", axis="both")
            samples = {
                model: selected.loc[selected.model.eq(model), metric].to_numpy(float)
                for model in models
            }
            finite = {
                model: values[np.isfinite(values)] for model, values in samples.items()
            }
            nonempty = {
                model: values for model, values in finite.items() if len(values)
            }
            mc = (
                tukey_multiple_comparison(
                    nonempty, higher_is_better=not metric.startswith("rmse")
                )
                if len(nonempty) >= 2
                else pd.DataFrame()
            )
            for i, model in enumerate(models):
                values = finite[model]
                if not len(values):
                    ax.text(
                        i,
                        0.02,
                        "unavailable"
                        if counts.loc[model, "n_query_points"] == 0
                        else "unlabelable",
                        rotation=90,
                        va="bottom",
                        fontsize=8,
                        transform=ax.get_xaxis_transform(),
                    )
                    continue
                mean = float(np.mean(values))
                half, letters = np.nan, ""
                if not mc.empty:
                    result = mc.loc[mc.model.eq(model)].iloc[0]
                    half, letters = result.simultaneous_half_width, result.letters
                color = {"color": FEW_SHOT_COLORS[model]} if track == "few_shot" else {}
                ax.bar(
                    i,
                    mean,
                    yerr=half if np.isfinite(half) else None,
                    capsize=3,
                    **color,
                )
                ax.annotate(
                    letters,
                    (i, mean + (half if np.isfinite(half) else 0)),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                )
            ax.set_xticks(
                range(len(models)), models, rotation=25, ha="right", fontsize=8
            )
            ax.set_ylabel(label)
            ax.set_title(
                "Literature-only identities"
                if cohort == "literature"
                else "proprietary held-out identities"
            )
    fig.text(
        0.5,
        0.01,
        "Available-model coverage; Tukey simultaneous intervals and comparison letters. Numerical CSVs use ordinary 95% CIs.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"{track}_source_comparison.{suffix}", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publication-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = load_publication_manifest(args.publication_manifest)
    # Reporting membership includes genuine pure measurements and lower bounds;
    # scoring below remains restricted to the validated binary query exports.
    cohorts = publication_cohorts(
        load_fold_frame(
            snapshot_path=manifest["snapshot"]["local_path"],
            keep_fully_dissolved=True,
        )
    )
    zs = {
        model: pd.read_csv(publication_path(manifest, key))
        for model, key in MODELS.items()
    }
    zs = {
        name: frame.loc[
            frame.get("measurement_type", pd.Series("binary", index=frame.index)).eq(
                "binary"
            )
        ].copy()
        for name, frame in zs.items()
    }
    zs, _ = align_prediction_points(zs, zs["MSol"])
    fs = load_figure2_frames(args.publication_manifest)
    frames = {"zero_shot": zs, "few_shot": fs}
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    numbers, coverage = [], []
    for track, model_frames in frames.items():
        units, summary, counts = source_metric_reports(model_frames, cohorts, track)
        units.to_csv(output / f"{track}_source_metrics.csv", index=False)
        numbers.append(summary)
        coverage.append(counts)
        render(units, track, output, counts)
    pd.concat(numbers, ignore_index=True).to_csv(
        output / "performance_numbers.csv", index=False
    )
    pd.concat(coverage, ignore_index=True).to_csv(output / "coverage.csv", index=False)


if __name__ == "__main__":
    main()
