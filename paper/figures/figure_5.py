"""Figure 5: native, equal-axes 2×2 analytical synergy figure; no PDF/image compositing."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figure_5_analytical import load_analysis, summarize
from figure_5_analytical_panels import draw_extent, draw_pairs, draw_prevalence

from msol.paper_workflow.provenance import sha256_file
from msol.plots import setup_plotting_style

OUTPUT = Path("paper/figures/output")
DEFAULT_SNAPSHOT = Path(
    "data/07_model_output/paper_readiness/figure4_observed/benchmark_snapshot.csv"
)
DEFAULT_SIMILARITY = Path(
    "data/08_reporting/paper_readiness/figure4_five_panel_20261114"
)
DEFAULT_DELIVERY = Path("data/08_reporting/paper_readiness/figure4_native_20261116")
COSINE_EDGES = [-1.0, -0.25, 0.25, 0.75, 1.0]
COSINE_LABELS = ["[−1, −0.25]", "(−0.25, 0.25]", "(0.25, 0.75]", "(0.75, 1]"]


def summarize_cosine(cohort):
    """Pool original observations, not D-cell percentages, into fixed buckets."""
    buckets = pd.cut(
        cohort["signed_cosine"], COSINE_EDGES, labels=COSINE_LABELS, include_lowest=True
    )
    if buckets.isna().any():
        raise ValueError("Missing or out-of-range solvent cosine similarity")
    summary = (
        cohort.assign(cosine_bucket=buckets)
        .groupby(
            "cosine_bucket",
            observed=False,
        )
        .agg(
            n_isotherms=("positive", "size"),
            n_positive=("positive", "sum"),
            n_pairs=("pair_id", "nunique"),
            n_solutes=("SMILES_Solute", "nunique"),
        )
    )
    summary["prevalence_percent"] = 100 * summary.n_positive / summary.n_isotherms
    return summary.reset_index()


def draw_cosine_bars(axis, summary):
    """Native observed prevalence bars; all D values pooled, one isotherm per vote."""
    x = np.arange(len(summary))
    heights = summary["prevalence_percent"].to_numpy(float)
    axis.bar(x, heights, width=0.65, color="#1f5fa8", zorder=3)
    for position, row in enumerate(summary.itertuples()):
        text = (
            f"{row.prevalence_percent:.2f}%\n$n$={row.n_isotherms:,}"
            if row.n_isotherms
            else "$n$=0"
        )
        axis.text(
            position,
            (row.prevalence_percent if row.n_isotherms else 0) + 1,
            text,
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axis.set_xticks(x, summary["cosine_bucket"].astype(str))
    axis.set_xlabel("Signed descriptor cosine similarity")
    axis.set_ylabel(r"Observed synergy prevalence, $R>1.2$ (%)")
    axis.set_ylim(
        0, max(30, np.nanmax(heights) + 8) if np.isfinite(heights).any() else 30
    )
    axis.set_axisbelow(True)
    axis.grid(axis="x", visible=False)


def load_similarity(directory):
    evidence = json.loads((directory / "similarity_analysis.json").read_text())
    record = evidence["outputs"]["similarity_cohort.csv"]
    path = directory / "similarity_cohort.csv"
    if sha256_file(path) != record["sha256"]:
        raise ValueError("Similarity cohort differs from its registered bytes")
    return summarize_cosine(pd.read_csv(path)), evidence


def build_figure(prevalence, heatmap, pairs, cosine_summary):
    """Draw four equal data axes; colorbars never steal space from a panel."""
    setup_plotting_style()
    plt.rcParams.update({"font.size": 9, "legend.fontsize": 8})
    figure = plt.figure(figsize=(11.8, 10.8))
    axes = []
    for left, bottom in ((0.09, 0.62), (0.59, 0.62), (0.09, 0.15), (0.59, 0.15)):
        axes.append(figure.add_axes([left, bottom, 0.335, 0.31]))
    cax_b = figure.add_axes([0.935, 0.62, 0.012, 0.31])
    draw_prevalence(axes[0], prevalence)
    draw_pairs(axes[1], cax_b, heatmap)
    draw_extent(axes[2], pairs)
    draw_cosine_bars(axes[3], cosine_summary)
    for color_axis in (cax_b,):
        color_axis.tick_params(labelsize=8)
        color_axis.yaxis.label.set_size(9)
    for letter, axis in zip("abcd", axes):
        axis.set_aspect("auto")
        axis.text(
            -0.15,
            1.06,
            letter,
            transform=axis.transAxes,
            fontsize=13,
            fontweight="bold",
            color="black",
        )
        axis.tick_params(labelsize=8)
        axis.xaxis.label.set_size(9)
        axis.yaxis.label.set_size(9)
        axis.xaxis.label.set_color("black")
        axis.yaxis.label.set_color("black")
        for text in axis.texts:
            if text.get_text() not in "abcd":
                text.set_fontsize(7)
    return figure, axes


def main():
    # Local imports avoid a cycle with the standalone comparison renderer.
    from experimental_cosine_logp import load_inputs
    from figure_5_charge_rates import draw_rates, rate_table

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--similarity-dir", type=Path, default=DEFAULT_SIMILARITY)
    parser.add_argument("--delivery-dir", type=Path, default=DEFAULT_DELIVERY)
    args = parser.parse_args()
    args.delivery_dir.mkdir(parents=True, exist_ok=True)
    cache = args.cache or args.delivery_dir / "original_analysis_fit_cache.csv"
    systems, evidence = load_analysis(args.snapshot, cache)
    prevalence, heatmap, pairs = summarize(systems)
    cosine_summary, similarity = load_similarity(args.similarity_dir)
    systems.to_csv(args.delivery_dir / "analytical_systems.csv", index=False)
    prevalence.to_csv(args.delivery_dir / "prevalence.csv", index=False)
    pairs.to_csv(args.delivery_dir / "pairs.csv", index=False)
    cosine_summary.to_csv(args.delivery_dir / "cosine_buckets.csv", index=False)
    figure, axes = build_figure(prevalence, heatmap, pairs, cosine_summary)
    rate_systems, _, rate_metadata, rate_inputs = load_inputs()
    rate_systems, rate_summary, grouping = rate_table(
        rate_systems.assign(S=rate_systems.synergy_magnitude), "MaxPartialCharge"
    )
    axes[3].clear()
    draw_rates(axes[3], rate_systems, rate_summary, grouping, compact=True)
    intervals = rate_metadata["MolLogP_bins"]["intervals"]
    axes[3].set_xticks(
        np.arange(1, len(intervals) + 1),
        [f"Q{i + 1}\n{lo:.2f}–{hi:.2f}" for i, (lo, hi) in enumerate(intervals)],
        fontsize=7,
    )
    axes[3].text(
        -0.15,
        1.06,
        "d",
        transform=axes[3].transAxes,
        fontsize=13,
        fontweight="bold",
        color="black",
    )
    rate_summary.to_csv(args.delivery_dir / "panel_d_charge_rates.csv", index=False)
    figure.canvas.draw()
    bounds = [list(axis.get_position().bounds) for axis in axes]
    np.testing.assert_allclose(
        np.array(bounds)[:, 2:], np.tile(bounds[0][2:], (4, 1)), atol=1e-12
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    outputs = [
        OUTPUT / f"synergy_drivers_compact.{suffix}" for suffix in ("png", "pdf")
    ]
    for path in outputs:
        figure.savefig(path, dpi=300, bbox_inches=None)
    plt.close(figure)
    evidence.update(
        {
            "axes_bounds": bounds,
            "n_systems": len(systems),
            "n_pairs": len(pairs),
            "outputs": {str(path): sha256_file(path) for path in outputs},
            "similarity_cohort_sha256": sha256_file(
                args.similarity_dir / "similarity_cohort.csv"
            ),
            "cosine_bucket_edges": COSINE_EDGES,
            "panel_d": {
                "descriptor": "MaxPartialCharge",
                "split": "negative versus nonnegative at 50:50 volume fraction",
                "positive_rule": "temperature-median observed S > log10(1.2)",
                "n_systems": len(rate_systems),
                "n_solutes": int(rate_systems.solute_smiles.nunique()),
                "n_positive": int(rate_systems.synergy_label.sum()),
                "MolLogP_bins": rate_metadata["MolLogP_bins"],
                "inputs": rate_inputs,
                "bootstrap": {
                    "draws": 2000,
                    "seed": 2026,
                    "unit": "whole solute",
                    "interval": "pointwise 95% percentile",
                },
            },
        }
    )
    (args.delivery_dir / "native_analysis.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"Native four-panel figure: {len(systems)} systems, {len(pairs)} supported pairs"
    )


if __name__ == "__main__":
    main()
