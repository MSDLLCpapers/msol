"""Render completed endpoint-learning artifacts; old producer flags are retired."""

import argparse
from pathlib import Path

import pandas as pd

from msol.paper_workflow.evaluation import load_publication_manifest, publication_path
from msol.paper_workflow.provenance import sha256_file

from .manifest import FIGURE2_SUPPORT_SIZES

ZERO_SHOT_N, FULL_REVEAL_N = FIGURE2_SUPPORT_SIZES[0], FIGURE2_SUPPORT_SIZES[-1]
SERIES = "MSol-FS-AnchoredAG"
METRIC_KEYS = ("rmse_log", "synergy_balanced_accuracy", "spearman")
METRIC_LABELS = ("log RMSE", "Balanced synergy accuracy", "Spearman rho")


def read_summary(manifest_path):
    manifest = load_publication_manifest(manifest_path)
    entry = manifest["artifacts"].get("learning_curve_summary", {})
    if entry.get("state") != "complete":
        raise ValueError("Endpoint-learning summary is not complete; assemble first")
    path = publication_path(manifest, "learning_curve_summary")
    if sha256_file(path) != entry.get("sha256"):
        raise ValueError("Completed endpoint-learning summary hash changed")
    summary = pd.read_csv(path)
    required = {
        "series",
        "n_requested",
        *(f"{key}_{suffix}" for key in METRIC_KEYS for suffix in ("mean", "ci")),
    }
    if required - set(summary):
        raise ValueError(
            f"Incomplete learning summary: {sorted(required - set(summary))}"
        )
    if not summary.empty and (
        set(summary.series) != {SERIES}
        or summary.n_requested.duplicated().any()
        or set(summary.n_requested) != set(FIGURE2_SUPPORT_SIZES)
    ):
        raise ValueError(
            "Summary does not match the canonical endpoint-reveal protocol"
        )
    return summary


def plot_learning_curve(summary, output_path):
    import matplotlib.pyplot as plt

    from msol.plots import COLORS, setup_plotting_style

    setup_plotting_style()
    fig, axes = plt.subplots(1, len(METRIC_KEYS), figsize=(9.5, 4.2))
    boundary = summary[summary.n_requested.isin([ZERO_SHOT_N, FULL_REVEAL_N])]
    interp = summary[~summary.n_requested.isin([ZERO_SHOT_N, FULL_REVEAL_N])]
    for ax, key, label in zip(axes, METRIC_KEYS, METRIC_LABELS, strict=True):
        group = interp.sort_values("n_requested")
        ax.errorbar(
            group.n_requested,
            group[f"{key}_mean"],
            yerr=group[f"{key}_ci"],
            marker="o",
            label=SERIES,
            color=COLORS["primary"],
            ecolor=COLORS["primary"],
            capsize=3,
        )
        for requested, color, name in (
            (ZERO_SHOT_N, COLORS["axes"], "Zero-shot"),
            (FULL_REVEAL_N, COLORS["secondary"], "MSol-FS (full reveal)"),
        ):
            row = boundary.loc[boundary.n_requested.eq(requested)]
            if not row.empty:
                ax.axhline(
                    row.iloc[0][f"{key}_mean"],
                    linestyle="--",
                    color=color,
                    linewidth=1.2,
                    label=name,
                )
        if summary.empty:
            ax.text(
                0.5,
                0.5,
                "No eligible query cohort",
                transform=ax.transAxes,
                ha="center",
            )
        ax.set_xlabel("Number of revealed single-solvent points")
        ax.set_ylabel(label)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--publication-manifest", "--manifest", type=Path, required=True
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = read_summary(args.publication_manifest)
    plot_learning_curve(summary, args.output_dir / "learning_curve.png")
