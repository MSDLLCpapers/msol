"""Render Figure 4 from the publication manifest's numerical report directory.

The remaining whole-system query cohort changes with support N and reveal seed.
RMSE/synergy use original exact truth; shortfall uses visible lower bounds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _tobit_schematic import draw_tobit_schematic, style_plot_axes

from msol.paper_workflow.evaluation import load_publication_manifest, publication_path
from msol.paper_workflow.few_shot.metrics import (
    AD_SERIES,
    QUERY_KEYS,
    SERIES,
    _same_metadata,
    build_cluster_statistics,
    evaluation_views,
    physical_membership,
    validate_query_accounting,
)
from msol.paper_workflow.few_shot.reporting import (
    MODES,
    REPORT_FILES,
    _validate_membership,
    report_frames,
    validate_prediction_geometry,
    validate_support_evidence,
)
from msol.paper_workflow.provenance import object_hash, sha256_file
from msol.plots import COLORS, setup_plotting_style

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
BUDGETS = (0, 1, 2, 3)
METRICS = ("rmse_log", "synergy_balanced_accuracy", "shortfall_pct")
STYLES = {
    "Scenario A": (COLORS["axes"], "o", "MSol Tobit (no J prior)"),
    "Scenario D": (COLORS["primary"], "o", "MSol Tobit (J prior)"),
    "Lovette": (COLORS["secondary"], "s", "Lovette"),
    "UNIFAC": (COLORS["tertiary_4"], "^", "UNIFAC"),
}


def _same_frame(actual, expected, context):
    actual, expected = actual.copy(), expected.copy()
    for name in set(actual) & set(expected):
        if pd.api.types.is_object_dtype(actual[name]) or pd.api.types.is_object_dtype(
            expected[name]
        ):
            actual[name] = actual[name].fillna("")
            expected[name] = expected[name].fillna("")
    try:
        pd.testing.assert_frame_equal(
            actual.reset_index(drop=True),
            expected.reset_index(drop=True),
            check_dtype=False,
            rtol=1e-8,
            atol=1e-9,
        )
    except AssertionError as exc:
        raise ValueError(f"Contradictory {context}") from exc


def _directory(publication_manifest):
    manifest = (
        load_publication_manifest(publication_manifest)
        if not isinstance(publication_manifest, dict)
        else publication_manifest
    )
    key = "mixture_learning_reports"
    entry = manifest.get("artifacts", {}).get(key, {})
    if (
        entry.get("state") != "complete"
        or not isinstance(entry.get("files"), dict)
        or not entry["files"]
    ):
        raise ValueError(
            "Publication dependency not completed: mixture_learning_reports"
        )
    root = publication_path(manifest, key)
    files = entry["files"]
    if object_hash(files) != entry.get("sha256"):
        raise ValueError("Contradictory Figure 3 directory signature")
    for relative, digest in files.items():
        path = Path(relative)
        if (
            path.is_absolute()
            or ".." in path.parts
            or path.suffix != ".csv"
            or not path.parts
        ):
            raise ValueError("Invalid Figure 3 numerical artifact path")
        resolved = (root / path).resolve()
        if (
            not resolved.is_relative_to(root.resolve())
            or not resolved.is_file()
            or sha256_file(resolved) != digest
        ):
            raise ValueError(f"Figure 3 artifact signature mismatch: {relative}")
    return root, files


def load_reports(publication_manifest, *, observation_mode="observed"):
    """Verify directory signatures and reconstruct all metric/coverage tables.

    This is an offline manifest reader, never a model-fitting or fetch path.
    An empty four-model common cohort remains 48 explicitly undefined rows; it
    is not substituted with A/D or model-available estimates.
    """
    if observation_mode not in MODES:
        raise ValueError(f"Unknown observation mode: {observation_mode}")
    root, files = _directory(publication_manifest)

    def read(relative):
        if relative not in files:
            raise ValueError(
                f"Unsigned or missing Figure 3 numerical table: {relative}"
            )
        return pd.read_csv(root / relative)

    cases, systems, coordinates = (
        read(name) for name in ("cases.csv", "systems.csv", "query_coordinates.csv")
    )
    split = (
        read("support_query_membership.csv")
        if "support_query_membership.csv" in files
        else None
    )
    _validate_membership(cases, systems, coordinates, split)
    predictions = {mode: read(f"{mode}/predictions.csv") for mode in MODES}
    original_reference = None
    selected = {}
    for mode in MODES:
        visible = read(f"{mode}/visible_query_truth.csv")
        evaluator = read(f"{mode}/evaluator_truth.csv")
        diagnostics = read(f"{mode}/diagnostics.csv")
        if (
            not predictions[mode].observation_mode.eq(mode).all()
            or not diagnostics.observation_mode.eq(mode).all()
        ):
            raise ValueError("Contradictory fitting-view identity")
        expected = pd.MultiIndex.from_frame(coordinates[QUERY_KEYS])
        actual = pd.MultiIndex.from_frame(visible[QUERY_KEYS])
        if len(expected) != len(actual) or not actual.isin(expected).all():
            raise ValueError("Observed/masked physical query membership differs")
        _same_metadata(
            visible, coordinates, QUERY_KEYS, list(coordinates), "query coordinates"
        )
        validate_query_accounting(predictions[mode], cases, visible, diagnostics)
        validate_prediction_geometry(predictions[mode], diagnostics)
        validate_support_evidence(
            cases,
            split,
            diagnostics,
            visible_pure=read(f"{mode}/visible_pure.csv")
            if f"{mode}/visible_pure.csv" in files
            else None,
            binary_support=read(f"{mode}/binary_support.csv")
            if f"{mode}/binary_support.csv" in files
            else None,
        )
        views = evaluation_views(visible, evaluator)
        truth = (
            views["truth_reports"][QUERY_KEYS + ["logS", "fully_dissolved"]]
            .sort_values(QUERY_KEYS)
            .reset_index(drop=True)
        )
        if original_reference is None:
            original_reference = truth
        else:
            _same_frame(truth, original_reference, "original-truth fitting views")
        for name, methods in (
            ("common_membership", SERIES),
            ("ad_common_membership", AD_SERIES),
        ):
            expected_membership = physical_membership(
                cases,
                visible,
                predictions[mode],
                paired_predictions=predictions,
                methods=methods,
            )
            _same_frame(
                read(f"{mode}/{name}.csv"),
                expected_membership,
                "paired system membership",
            )
        scoring = {"reports": views["truth_reports"]} if mode == "observed" else views
        for view, query_truth in scoring.items():
            prefix = f"{mode}/{view}"
            _same_frame(read(f"{prefix}/query_truth.csv"), query_truth, "scoring truth")
            _same_frame(
                read(f"{prefix}/query_membership.csv"),
                coordinates,
                "physical query membership",
            )
            stats, coverage = build_cluster_statistics(
                predictions[mode],
                cases,
                query_truth,
                diagnostics,
                paired_predictions=predictions,
            )
            summary = read(f"{prefix}/summary.csv")
            if (
                len(summary) != 48
                or summary.duplicated(["series", "N", "metric"]).any()
                or set(map(tuple, summary[["series", "N", "metric"]].to_numpy()))
                != {
                    (series, n, metric)
                    for series in SERIES
                    for n in BUDGETS
                    for metric in METRICS
                }
            ):
                raise ValueError("Figure 3 requires 48 whole-system summary rows")
            if (
                not summary.bootstrap_draws.eq(2000).all()
                or not summary.bootstrap_seed.eq(2026).all()
            ):
                raise ValueError("Figure 3 requires the fixed whole-solute bootstrap")
            reconstructed = report_frames(stats, coverage)
            for filename in REPORT_FILES:
                _same_frame(
                    read(f"{prefix}/{filename}"),
                    reconstructed[filename],
                    f"{prefix}/{filename}",
                )
            if mode == observation_mode:
                selected[view] = summary
    if observation_mode == "observed":
        summary = selected["reports"].copy()
    else:
        truth, bounds = selected["truth_reports"], selected["bound_reports"]
        summary = pd.concat(
            [
                truth.loc[~truth.metric.eq("shortfall_pct")],
                bounds.loc[bounds.metric.eq("shortfall_pct")],
            ],
            ignore_index=True,
        )
    summary.attrs["observation_mode"] = observation_mode
    summary.attrs["query_counts_by_N"] = (
        coordinates.merge(
            cases[["case_id", "N"]], on="case_id", suffixes=("_coordinate", "")
        )
        .groupby("N")
        .agg(
            n_query_systems=("curve_id", "nunique"), n_query_rows=("row_id", "nunique")
        )
        .to_dict("index")
    )
    return summary


def load_plot_summary(publication_manifest, *, observation_mode="observed"):
    """Read hash-verified plot values only, not an independent numerical audit."""
    if observation_mode not in MODES:
        raise ValueError(f"Unknown observation mode: {observation_mode}")
    root, files = _directory(publication_manifest)

    def read(view):
        relative = f"{observation_mode}/{view}/summary.csv"
        if relative not in files:
            raise ValueError(
                f"Unsigned or missing Figure 3 numerical table: {relative}"
            )
        frame = pd.read_csv(root / relative)
        expected = {
            (series, n, metric)
            for series in SERIES
            for n in BUDGETS
            for metric in METRICS
        }
        if (
            len(frame) != 48
            or set(frame[["series", "N", "metric"]].itertuples(index=False, name=None))
            != expected
        ):
            raise ValueError("Figure 3 requires 48 whole-system summary rows")
        return frame

    if observation_mode == "observed":
        return read("reports")
    truth, bounds = read("truth_reports"), read("bound_reports")
    return pd.concat(
        [
            truth.loc[~truth.metric.eq("shortfall_pct")],
            bounds.loc[bounds.metric.eq("shortfall_pct")],
        ],
        ignore_index=True,
    )


def render(
    publication_manifest,
    *,
    observation_mode="observed",
    output_dir=OUTPUT_DIR,
    output_stem=None,
    render_only=False,
):
    reader = load_plot_summary if render_only else load_reports
    summary = reader(publication_manifest, observation_mode=observation_mode)
    setup_plotting_style()
    plt.rcParams.update(
        {
            "mathtext.fontset": "custom",
            "mathtext.rm": "Invention",
            "mathtext.it": "Invention:italic",
            "mathtext.bf": "Invention:bold",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(11, 7.0))
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.134, top=0.44, wspace=0.42)
    schematic = fig.add_axes((0.0, 0.585, 1.0, 0.405))
    draw_tobit_schematic(
        schematic,
        columns=[(axis.get_position().x0, axis.get_position().width) for axis in axes],
    )
    fig.text(
        0.005,
        0.99,
        "a",
        fontsize=13,
        fontweight="bold",
        color=COLORS["title"],
        ha="left",
        va="top",
    )
    labels = {
        "rmse_log": r"$\log_{10}$ RMSE [mol/L]",
        "synergy_balanced_accuracy": "Balanced synergy accuracy",
        "shortfall_pct": ">100 g/L concentration deficit",
    }
    for letter, axis, metric in zip("bcd", axes, METRICS, strict=True):
        zoom = None
        if (
            metric == "rmse_log"
            and np.isfinite(
                summary.loc[
                    summary.metric.eq(metric) & summary.series.isin(AD_SERIES),
                    "estimate",
                ]
            ).any()
        ):
            zoom = axis.inset_axes((0.48, 0.54, 0.49, 0.39))
            style_plot_axes(zoom)
            zoom.set_title("MSol zoom", fontsize=9, fontweight="normal", pad=4)
            zoom.set_xticks(BUDGETS)
            zoom.tick_params(which="major", labelsize=8, pad=2)
        for series in SERIES:
            rows = (
                summary.loc[summary.series.eq(series) & summary.metric.eq(metric)]
                .set_index("N")
                .reindex(BUDGETS)
            )
            color, marker, label = STYLES[series]
            values = rows.estimate.to_numpy(float)
            targets = (
                (axis, zoom) if zoom is not None and series in AD_SERIES else (axis,)
            )
            for target in targets:
                target.plot(
                    BUDGETS,
                    values,
                    color=color,
                    marker=marker,
                    label=label,
                    linewidth=1.8,
                    linestyle=":" if series == "Scenario A" else "-",
                    markersize=4
                    if target is zoom
                    else plt.rcParams["lines.markersize"],
                )
                target.fill_between(
                    BUDGETS,
                    rows.ci_low.to_numpy(float),
                    rows.ci_high.to_numpy(float),
                    color=color,
                    alpha=0.10,
                )
        if metric == "rmse_log":
            axis.set_ylim(bottom=0)
        axis.set_xticks(BUDGETS)
        axis.set_ylabel(labels[metric], fontsize=12)
        style_plot_axes(axis)
        axis.annotate(
            letter,
            xy=(0, 1.05),
            xycoords="axes fraction",
            fontsize=13,
            fontweight="bold",
            color=COLORS["title"],
            ha="left",
            va="bottom",
            annotation_clip=False,
        )
        if metric == "synergy_balanced_accuracy":
            axis.set_ylim(-0.02, 1.02)
        if not np.isfinite(summary.loc[summary.metric.eq(metric), "estimate"]).any():
            axis.text(
                0.5,
                0.5,
                "Undefined: no eligible common denominator",
                transform=axis.transAxes,
                ha="center",
                va="center",
                wrap=True,
                fontsize=9,
            )
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.535, 0.557),
        fontsize=12,
    )
    fig.supxlabel(
        "Number of binary solvent systems in support",
        y=0.045,
        fontsize=12,
        color=COLORS["text"],
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    stem = output_stem or f"mixture_learning_curve_{observation_mode}"
    paths = tuple(destination / f"{stem}.{extension}" for extension in ("png", "pdf"))
    for path in paths:
        fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publication-manifest", required=True)
    parser.add_argument("--observation-mode", choices=MODES, default="observed")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--output-stem")
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Redraw signed summaries without reconstructing statistics or bootstraps.",
    )
    args = parser.parse_args()
    for path in render(
        args.publication_manifest,
        observation_mode=args.observation_mode,
        output_dir=args.output_dir,
        output_stem=args.output_stem,
        render_only=args.render_only,
    ):
        print(path)


if __name__ == "__main__":
    main()
