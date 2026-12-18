"""Render exact Figure 3 reports from one derived publication manifest.

Panel (a) shows the supplied architecture. Panel (b) shows five-model available-
coverage pure-support/binary-query metrics; common-coverage SI tables retain
complete matched isotherms. Panel (c) draws six bound examples with MSol/MSol-FS
and Fusion Cycle/its pure-support reference ensemble. Accepted proprietary grids and downstream literature point-lines
both use stored predictions, never plotting-only fits. Missing lines are
explicitly annotated, and unavailable interior grid points break lines.
The endpoint-reveal panel (d) remains MSol-only and validates its full-reveal RMSE
and balanced synergy accuracy against the corresponding full-support cohort.

This consumer performs no fitting, inference, staging, or deployment. Prepare
and assemble inputs through scripts/05_few_shot_comparison.py, then run with
--publication-manifest RUN/publication_manifest.json and optional --output-dir
to inspect candidates without overwriting publication output. --no-suptitle
retains the title-free manuscript PNG/PDF convention. --no-compound-names
omits proprietary solute identities from panel (c), retaining public
MixtureSolDB names, and writes a separate anonymized version.
Measurements are exact; the fixed-J endpoint adaptation does not impose a
synthetic concentration ceiling.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

from msol.paper_workflow.evaluation import active_to_mole_fractions
from msol.plots import (
    COLORS,
    SOURCE_LABELS,
    draw_better_arrows,
    draw_metric_bar_panels,
    plot_binary_predictions,
    setup_plotting_style,
)
from msol.utils import solvent_name_map

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).parent / "output"
SYNERGY_DATA_DIR = REPO_ROOT / "data" / "08_reporting" / "synergy_descriptors"
EXAMPLE_CURVES_PATH = SYNERGY_DATA_DIR / "example_curves.csv"
EXAMPLE_POINTS_PATH = SYNERGY_DATA_DIR / "example_curves_points.csv"
EXAMPLE_PREDICTIONS_PATH = SYNERGY_DATA_DIR / "example_curves_predictions.csv"

# --- Configuration -----------------------------------------------------------
# Taller canvas accommodates the supplied architecture above the comparison.
FIGSIZE = (11, 14.5)
ARCHITECTURE_PATH = Path(__file__).parent / "msol_autogluon_architecture_fs.png"
GS_LEFT, GS_RIGHT = 0.07, 0.99
ROW_A_TOP = 0.75
# The bar axes stop higher than the row's nominal bottom, leaving room below
# for the x-axis label + "better" arrow + caption without changing row (a)'s
# footprint.
AXES_A_BOTTOM = 0.61
ROW_BC_TOP, ROW_BC_BOTTOM = 0.135, 0.025
# Panel (b)'s legend strip sits just above its grid of curve axes, with a
# gap on both sides so it doesn't collide with the learning-curve x-axis
# labels above or the curve-grid subplot titles below.
ROW_D_LEGEND_TOP, ROW_D_LEGEND_BOTTOM = 0.525, 0.5
ROW_D_TOP, ROW_D_BOTTOM = 0.445, 0.21
N_EXAMPLE_CURVES_SHOWN = 6
EXAMPLE_DISPLAY_ORDER = [0, 1, 5, 3, 2, 4]


PREDICTION_SERIES_COLORS = {
    "MSol": COLORS["primary"],
    "MSol-FS": COLORS["primary"],
    "Fusion Cycle": COLORS["tertiary_1"],
    "Fusion Cycle Ref-Ens": COLORS["tertiary_4"],
}
PREDICTION_SERIES_LINESTYLES = {
    "MSol": ":",
    "MSol-FS": "-",
    "Fusion Cycle": "--",
    "Fusion Cycle Ref-Ens": "-",
}
# Display-only labels for the zero-/few-shot example curves.
PREDICTION_SERIES_DISPLAY_NAMES = {
    "MSol": "MSol ZS",
    "MSol-FS": "MSol FS",
    "Fusion Cycle": "Fusion Cycle ZS",
    "Fusion Cycle Ref-Ens": "Fusion Cycle FS",
}

# Panel (b): models shown, in top-to-bottom bar order (OHE linear model dropped
# per feedback -- not implemented). Log-Linear (the trivial no-fit JA baseline,
# J0=J1=0) included per feedback for a "does fitting J help at all" reference.
MODELS = ["MSol-FS", "Fusion Cycle Ref-Ens", "UNIFAC", "Lovette", "Log-Linear"]
# Display-only renames (legends/y-tick labels) -- underlying data ("series"/
# "model" column values in the canonical few-shot reports) are
# unchanged; only how they're shown in this figure differs.
DISPLAY_NAMES = {
    "MSol-FS": "MSol FS",
    "Fusion Cycle Ref-Ens": "Fusion Cycle FS",
}
MODELS_DISPLAY = [DISPLAY_NAMES.get(m, m) for m in MODELS]
METRIC_KEYS = ["synergy_balanced_accuracy", "rmse_log", "spearman"]
METRIC_LABELS = ["Balanced synergy accuracy", "log RMSE", r"Spearman $\rho$"]
# rmse_log: lower is better; spearman/synergy accuracy: higher is better.
METRIC_HIGHER_IS_BETTER = {
    "rmse_log": False,
    "spearman": True,
    "synergy_balanced_accuracy": True,
}
PALETTE = [
    COLORS["primary"],
    COLORS["tertiary_1"],
    COLORS["tertiary_4"],
    COLORS["secondary"],
    COLORS["axes"],
]

# Endpoint-reveal panel data from the completed canonical learning summary.
LEARNING_CURVE_SUMMARY_PATH = (
    REPO_ROOT
    / "data"
    / "08_reporting"
    / "few_shot_learning_curve"
    / "learning_curve_summary.csv"
)


def _load_panel_a_data(
    predictions_path, coverage_path=None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (summary, per_seed, multi_comparison) restricted to ``MODELS``,
    from the canonical predictions CSV, with the
    ``model`` column relabeled to ``MODELS_DISPLAY`` (``DISPLAY_NAMES``) for
    this figure's legends/y-tick labels."""
    from msol.paper_workflow.few_shot import comparison

    predictions_path = Path(predictions_path)
    if not predictions_path.exists():
        raise FileNotFoundError(
            f"{predictions_path} not found. Run "
            "scripts/05_few_shot_comparison.py assemble first."
        )
    pred = pd.read_csv(predictions_path)
    missing = set(MODELS) - set(pred["series"])
    if missing:
        coverage = pd.read_csv(coverage_path) if coverage_path else pd.DataFrame()
        if "series" not in coverage or not missing <= set(coverage.series):
            raise ValueError(f"Missing model coverage accounting: {sorted(missing)}")
    pred = pred[pred["series"].isin(MODELS)]
    if "is_endpoint" in pred.columns:
        pred = pred[~pred["is_endpoint"]]
    per_seed = comparison.build_per_seed_metrics(pred)
    if per_seed.empty:
        per_seed = pd.DataFrame(columns=["model", "seed", *METRIC_KEYS])
    per_seed = per_seed[per_seed["model"].isin(MODELS)]
    summary = comparison.summarize(per_seed)
    if summary.empty:
        summary = pd.DataFrame(columns=["model", "metric", "mean", "ci_half_width"])
    missing = set(MODELS) - set(per_seed.model)
    multi_comparison = comparison.multi_comparison_frame(per_seed, MODELS)
    for model in missing:
        summary = pd.concat(
            [
                summary,
                pd.DataFrame(
                    [
                        {
                            "model": model,
                            "metric": metric,
                            "mean": np.nan,
                            "ci_half_width": np.nan,
                        }
                        for metric in METRIC_KEYS
                    ]
                ),
            ],
            ignore_index=True,
        )
    for df in (per_seed, summary, multi_comparison):
        df["model"] = df["model"].map(lambda m: DISPLAY_NAMES.get(m, m))
    return summary, per_seed, multi_comparison


def _draw_panel_a(
    fig: plt.Figure, gs_cell, summary, multi_comparison
) -> list[plt.Axes]:
    gs_a = GridSpecFromSubplotSpec(
        1, len(METRIC_KEYS), subplot_spec=gs_cell, wspace=0.35
    )
    axes = [fig.add_subplot(gs_a[0, j]) for j in range(len(METRIC_KEYS))]
    draw_metric_bar_panels(
        axes,
        summary,
        MODELS_DISPLAY,
        METRIC_KEYS,
        METRIC_LABELS,
        palette=PALETTE,
        multi_comparison=multi_comparison,
        xlabel_fontsize=12,
        bar_height=0.85,
        outside_value_threshold=0.18,
    )
    for ax, metric in zip(axes, METRIC_KEYS):
        for index, model in enumerate(MODELS_DISPLAY):
            values = summary.loc[
                summary.model.eq(model) & summary.metric.eq(metric), "mean"
            ]
            if values.empty or not np.isfinite(values.iloc[0]):
                ax.text(
                    0.02,
                    len(MODELS_DISPLAY) - 1 - index,
                    "Unavailable",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    fontsize=8,
                    color=COLORS["text"],
                )
    for ax in axes[1:]:
        ax.sharey(axes[0])
        ax.tick_params(axis="y", left=False, labelleft=False)
    axes[0].annotate(
        "b",
        xy=(GS_LEFT, 1.055),
        xycoords=("figure fraction", "axes fraction"),
        fontsize=13,
        fontweight="bold",
        ha="left",
        va="bottom",
        annotation_clip=False,
    )
    return axes


def _draw_learning_curve_panel(
    ax: plt.Axes,
    summary: pd.DataFrame,
    mean_col: str,
    ci_col: str,
    ylabel: str,
    zero_shot_n: int,
    full_reveal_n: int,
) -> None:
    """One panel: the MSol-FS-AnchoredAG interpolating curve (hybrid endpoints --
    revealed solvents use the true measured value, unrevealed solvents use the
    anchored zero-shot AutoGluon prediction) between two dashed horizontal
    reference lines -- "Zero-shot" (``n_requested == zero_shot_n``, no support
    revealed at all: pure zero-shot AutoGluon endpoints) and "MSol FS (full
    reveal)" (``n_requested == full_reveal_n``: every needed endpoint is a true
    measured value, i.e. MSol FS's own ceiling) -- so the panel reads as a single
    zero-shot -> few-shot spectrum.
    """
    if summary.empty:
        ax.text(
            0.5,
            0.5,
            "No eligible exact-endpoint query cohort",
            ha="center",
            va="center",
            transform=ax.transAxes,
            wrap=True,
        )
        ax.set_xlabel("Number of revealed single-solvent points")
        ax.set_ylabel(ylabel)
        return
    boundary_mask = summary["n_requested"].isin([zero_shot_n, full_reveal_n])
    interp = summary[~boundary_mask].sort_values("n_requested").copy()
    full_reveal_row = summary[summary["n_requested"] == full_reveal_n]
    full_x = float(interp.n_requested.max()) + 3.0 if len(interp) else 21.0
    if not full_reveal_row.empty:
        full_point = full_reveal_row.copy()
        full_point["n_requested"] = full_x
        interp = pd.concat([interp, full_point], ignore_index=True)
    ax.fill_between(
        interp["n_requested"],
        interp[mean_col] - interp[ci_col],
        interp[mean_col] + interp[ci_col],
        color=COLORS["primary"],
        alpha=0.2,
        linewidth=0,
    )
    ax.plot(
        interp["n_requested"],
        interp[mean_col],
        marker="o",
        label="MSol FS AnchoredAG",
        color=COLORS["primary"],
        linewidth=1.8,
    )
    zero_shot_row = summary[summary["n_requested"] == zero_shot_n]
    full_reveal_row = summary[summary["n_requested"] == full_reveal_n]
    if not zero_shot_row.empty:
        ax.axhline(
            zero_shot_row.iloc[0][mean_col],
            linestyle="--",
            linewidth=1.4,
            color=COLORS["axes"],
            label="Zero-shot",
        )
    if not full_reveal_row.empty:
        ax.axhline(
            full_reveal_row.iloc[0][mean_col],
            linestyle="--",
            linewidth=1.4,
            color=COLORS["primary"],
            label="MSol FS (full reveal)",
        )
    ax.set_xlabel("Number of revealed single-solvent points")
    ax.set_ylabel(ylabel)
    ticks = [1, 3, 5, 8, 12, 18, full_x]
    ax.set_xticks(ticks, ["1", "3", "5", "8", "12", "18", "All"])


def _draw_panel_bc(
    fig: plt.Figure,
    gs_cell,
    summary_path=LEARNING_CURVE_SUMMARY_PATH,
    predictions_path=None,
    coverage_path=None,
    reference_predictions_path=None,
) -> list[plt.Axes]:
    gs_bc = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_cell, wspace=0.28)
    ax_b = fig.add_subplot(gs_bc[0, 0])
    ax_c = fig.add_subplot(gs_bc[0, 1])

    if not summary_path.exists():
        raise FileNotFoundError(
            f"{summary_path} not found. Assemble the exact Figure2 reports with "
            "scripts/05_few_shot_comparison.py assemble first."
        )
    summary = pd.read_csv(summary_path)
    if len(summary) and (
        "series" not in summary or set(summary.series) != {"MSol-FS-AnchoredAG"}
    ):
        raise ValueError("Figure2 endpoint-reveal panel is MSol-only")
    from msol.paper_workflow.few_shot.endpoint_reader import FULL_REVEAL_N, ZERO_SHOT_N

    if not summary.empty:
        panel_a, _, _ = _load_panel_a_data(
            reference_predictions_path or predictions_path, coverage_path
        )
        full_rows = summary[summary.n_requested.eq(FULL_REVEAL_N)]
        if len(full_rows) != 1:
            raise ValueError("Learning summary needs exactly one full-reveal row")
        full = full_rows.iloc[0]
        for key in ("rmse_log", "synergy_balanced_accuracy"):
            candidates = panel_a.loc[
                panel_a.model.eq("MSol FS") & panel_a.metric.eq(key), "mean"
            ]
            if len(candidates) != 1 or not np.isclose(
                full[f"{key}_mean"],
                candidates.iloc[0],
                atol=1e-5,
                rtol=0,
                equal_nan=True,
            ):
                raise ValueError(
                    f"Full reveal differs from the fixed MSol-FS cohort: {key}"
                )

    _draw_learning_curve_panel(
        ax_b,
        summary,
        "rmse_log_mean",
        "rmse_log_ci",
        r"$\log_{10}$ RMSE",
        ZERO_SHOT_N,
        FULL_REVEAL_N,
    )
    _draw_learning_curve_panel(
        ax_c,
        summary,
        "synergy_balanced_accuracy_mean",
        "synergy_balanced_accuracy_ci",
        "Balanced synergy\naccuracy",
        ZERO_SHOT_N,
        FULL_REVEAL_N,
    )
    for ax in (ax_b, ax_c):
        ax.xaxis.label.set_fontsize(12)
        ax.yaxis.label.set_fontsize(12)
        ax.tick_params(axis="both", labelsize=10)
    ax_b.legend(
        frameon=True,
        facecolor="white",
        edgecolor="0.8",
        framealpha=1,
        fontsize=8,
        loc="upper right",
        bbox_to_anchor=(1, 0.86),
    )

    ax_b.annotate(
        "d",
        xy=(GS_LEFT, 1.04),
        xycoords=("figure fraction", "axes fraction"),
        fontsize=13,
        fontweight="bold",
        ha="left",
        va="bottom",
        annotation_clip=False,
    )
    return [ax_b, ax_c]


# =============================================================================
# (b) Example synergy curves: MSol, MSol-FS, Fusion Cycle, Fusion Cycle Ref-Ens
# =============================================================================
def _short_solute_label(smiles: str, max_len: int = 26) -> str:
    """Truncate a SMILES string for use as a compact solute identifier.

    A truncated SMILES provides a compact identifier for arbitrary solutes.
    """
    if len(smiles) <= max_len:
        return smiles
    return smiles[: max_len - 1] + "\u2026"


def _draw_panel_d_legend(fig: plt.Figure, gs_cell) -> None:
    """A single shared legend across the whole panel-(b) row, drawn as its
    own thin axes strip just above the curve grid (instead of one legend per
    subplot)."""
    ax = fig.add_subplot(gs_cell)
    ax.axis("off")
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            color=COLORS["text"],
            markersize=6,
            label="Binary query",
        ),
    ]
    handles.append(
        plt.Line2D(
            [0],
            [0],
            marker="D",
            linestyle="None",
            markerfacecolor="none",
            color=COLORS["text"],
            markersize=6,
            label="Pure support",
        )
    )
    for series in PREDICTION_SERIES_COLORS:
        handles.append(
            plt.Line2D(
                [0],
                [0],
                color=PREDICTION_SERIES_COLORS[series],
                linestyle=PREDICTION_SERIES_LINESTYLES[series],
                linewidth=2,
                label=PREDICTION_SERIES_DISPLAY_NAMES.get(series, series),
            )
        )
    # Panel (c)'s letter is drawn here (rather than above the curve grid
    # below) so it sits at the same y value as the shared legend row.
    ax.annotate(
        "c",
        xy=(GS_LEFT, 0.5),
        xycoords=("figure fraction", "axes fraction"),
        fontsize=13,
        fontweight="bold",
        ha="left",
        va="center",
        annotation_clip=False,
    )
    ax.legend(
        handles=handles,
        loc="center",
        ncol=3,
        frameon=False,
        fontsize=10,
    )


def _mole_display_frame(
    frame: pd.DataFrame, curve: pd.Series, temperature: float
) -> pd.DataFrame:
    """Copy active-volume coordinates to the curve's physical mole-fraction axis."""
    coordinates = frame.copy()
    for column in ("solvent_smiles_1", "solvent_smiles_2"):
        if column not in coordinates:
            coordinates[column] = curve[column]
    if "temperature_K" not in coordinates:
        coordinates["temperature_K"] = temperature
    if "mf1" not in coordinates:
        coordinates = active_to_mole_fractions(coordinates, "volume")
    first, second = curve["solvent_smiles_1"], curve["solvent_smiles_2"]
    forward = coordinates["solvent_smiles_1"].eq(first) & coordinates[
        "solvent_smiles_2"
    ].eq(second)
    reverse = coordinates["solvent_smiles_1"].eq(second) & coordinates[
        "solvent_smiles_2"
    ].eq(first)
    if not (forward | reverse).all():
        raise ValueError("Example coordinates do not match the displayed solvent pair")
    coordinates["f1"] = np.where(reverse, 1.0 - coordinates["mf1"], coordinates["mf1"])
    return coordinates


def _anonymous_compound_letters(curves: pd.DataFrame) -> dict[str, str]:
    """Assign A, B, ... to solutes in display order; shared solutes share a letter."""
    letters: dict[str, str] = {}
    for smiles in curves["solute_smiles"]:
        if smiles not in letters:
            letters[smiles] = chr(ord("A") + len(letters))
    return letters


def _example_curve_title(
    row: pd.Series,
    names: dict[str, str],
    show_compound_names: bool,
    compound_letter: str | None = None,
) -> str:
    s1, s2 = row["solvent_smiles_1"], row["solvent_smiles_2"]
    pair_label = f"{names.get(s1, s1)} / {names.get(s2, s2)}"
    temp = row.get("raw_temperature_K", row.get("temperature_K"))
    temp_label = f", T = {temp:g} K" if pd.notna(temp) else ""
    source_label = SOURCE_LABELS.get(row.get("source"), row.get("source"))
    if show_compound_names or row.get("source") == "mixture_sol_db":
        compound_name = row.get("compound_name")
        solute_label = (
            compound_name
            if isinstance(compound_name, str) and compound_name
            else _short_solute_label(row["solute_smiles"])
        )
        solute_label = solute_label.replace("Α", r"$\alpha$")
        identity_label = f"{solute_label} ({source_label})"
    elif compound_letter:
        identity_label = f"{source_label} {compound_letter}"
    else:
        identity_label = str(source_label)
    return f"{identity_label}\n{pair_label}{temp_label}"


def _draw_panel_d(
    fig: plt.Figure,
    gs_cell,
    curves_path=EXAMPLE_CURVES_PATH,
    points_path=EXAMPLE_POINTS_PATH,
    predictions_path=EXAMPLE_PREDICTIONS_PATH,
    unavailable_path=None,
    show_compound_names: bool = True,
) -> list[plt.Axes]:
    if (
        not curves_path.exists()
        or not points_path.exists()
        or not predictions_path.exists()
    ):
        raise FileNotFoundError(
            "Figure2 requires refreshed example curves, points and predictions."
        )
    curves = pd.read_csv(curves_path)
    if len(curves) != N_EXAMPLE_CURVES_SHOWN:
        raise ValueError("Figure2 requires the six pinned examples")
    if "curve_index" in curves:
        curves = curves.set_index("curve_index", drop=False)
    curves = curves.iloc[EXAMPLE_DISPLAY_ORDER]
    points = pd.read_csv(points_path)
    predictions = pd.read_csv(predictions_path)
    predictions = predictions.loc[predictions.model.isin(PREDICTION_SERIES_COLORS)]
    unavailable = (
        pd.read_csv(unavailable_path)
        if unavailable_path
        else pd.DataFrame(columns=["curve_index", "model", "reason"])
    )
    unavailable = unavailable.loc[unavailable.model.isin(PREDICTION_SERIES_COLORS)]
    names = solvent_name_map()
    compound_letters = _anonymous_compound_letters(curves)

    n = len(curves)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    gs_d = GridSpecFromSubplotSpec(
        nrows, ncols, subplot_spec=gs_cell, wspace=0.35, hspace=0.75
    )
    axes = []
    for i, (curve_index, row) in enumerate(curves.iterrows()):
        ax = fig.add_subplot(gs_d[i // ncols, i % ncols])
        axes.append(ax)
        # Replicates use their actual observation temperature; model grids retain
        # their evaluation temperature (typically the rounded 300 K bin). Only
        # plotting copies change f1, including their pure-support boundaries.
        observation_temperature = row.get("raw_temperature_K", np.nan)
        if pd.isna(observation_temperature):
            observation_temperature = row["temperature_K"]
        curve_points = _mole_display_frame(
            points[points["curve_index"] == curve_index],
            row,
            observation_temperature,
        )
        curve_predictions = _mole_display_frame(
            predictions[predictions["curve_index"] == curve_index],
            row,
            row["temperature_K"],
        )
        absent = set(PREDICTION_SERIES_COLORS) - set(curve_predictions["model"])
        unavailable_lines = unavailable.loc[unavailable.curve_index.eq(curve_index)]
        if absent - set(unavailable_lines.model):
            raise ValueError(
                f"Unaccounted model lines for pinned example {curve_index}: {sorted(absent - set(unavailable_lines.model))}"
            )
        if not np.isfinite(
            curve_predictions[["f1", "logS_pred"]].to_numpy(dtype=float)
        ).all():
            raise ValueError(f"Nonfinite example predictions for {curve_index}")
        prediction_series = {
            model_name: sub.rename(columns={"logS_pred": "logS"})[["f1", "logS"]]
            for model_name, sub in curve_predictions.groupby("model")
            if not sub.empty
        }
        for model, line in prediction_series.items():
            gaps = unavailable_lines.loc[unavailable_lines.model.eq(model)]
            if len(gaps) and "f1" in gaps:
                gaps = _mole_display_frame(gaps, row, row["temperature_K"])
                prediction_series[model] = pd.concat(
                    [line, gaps[["f1"]].assign(logS=np.nan)], ignore_index=True
                ).sort_values("f1")

        if (
            curve_points.get(
                "fully_dissolved", pd.Series(False, index=curve_points.index)
            )
            .astype(bool)
            .any()
        ):
            raise ValueError("Figure2 example points must be exact observations")
        exact_points = curve_points
        endpoint_mask = np.isclose(exact_points.f1, 0) | np.isclose(exact_points.f1, 1)
        plot_binary_predictions(
            exact_points.loc[~endpoint_mask],
            prediction_series,
            row["solvent_smiles_1"],
            row["solvent_smiles_2"],
            ax=ax,
            show_title=False,
            series_colors=PREDICTION_SERIES_COLORS,
            series_linestyles=PREDICTION_SERIES_LINESTYLES,
            label_fontsize=12,
            tick_fontsize=9,
            line_width=1.4,
        )
        from msol.metrics import mean_ci

        for fraction, pure in exact_points.loc[endpoint_mask].groupby("f1", sort=True):
            mean, half_width = mean_ci(pure.logS.to_numpy(float))
            ax.errorbar(
                [fraction],
                [mean],
                yerr=[half_width] if np.isfinite(half_width) else None,
                marker="D",
                markerfacecolor="none",
                linestyle="none",
                color=COLORS["text"],
                markersize=4,
                capsize=2,
                zorder=4,
            )
        # Legends are drawn once for the whole panel by
        # _draw_panel_d_legend -- remove the per-subplot legend
        # plot_binary_predictions always adds.
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
        unavailable_models = absent | set(unavailable_lines.model)
        if unavailable_models:
            labels = []
            for model in sorted(unavailable_models):
                reasons = sorted(
                    set(
                        unavailable_lines.loc[
                            unavailable_lines.model.eq(model), "reason"
                        ].astype(str)
                    )
                )
                status = "unavailable" if model in absent else "partially unavailable"
                labels.append(f"{model} {status}: {', '.join(reasons)}")
            ax.text(
                0.02,
                0.02,
                "; ".join(labels),
                transform=ax.transAxes,
                fontsize=5.5,
                va="bottom",
                wrap=True,
            )
        ax.set_xlabel("")
        ax.set_ylabel("")

        ax.set_title(
            _example_curve_title(
                row,
                names,
                show_compound_names,
                compound_letters[row["solute_smiles"]],
            ),
            fontsize=9.5,
            linespacing=1.3,
            color=COLORS["subtitle"],
            fontweight="normal",
        )
        ax.tick_params(axis="both", labelsize=9)
        ax.tick_params(axis="x", labelbottom=i >= ncols)

    left = min(ax.get_position().x0 for ax in axes)
    right = max(ax.get_position().x1 for ax in axes)
    bottom = min(ax.get_position().y0 for ax in axes)
    top = max(ax.get_position().y1 for ax in axes)
    fig.text(
        (left + right) / 2,
        bottom - 0.025,
        r"Mole fraction, $x_1$",
        ha="center",
        va="top",
        fontsize=14,
        color=COLORS["text"],
    )
    fig.text(
        left - 0.065,
        (bottom + top) / 2,
        r"$\log_{10} S$ [mol/L]",
        ha="center",
        va="center",
        rotation=90,
        fontsize=14,
        color=COLORS["text"],
    )
    return axes


def build_figure(
    show_suptitle: bool = True,
    publication_manifest: Path | None = None,
    show_compound_names: bool = True,
) -> plt.Figure:
    setup_plotting_style()
    if publication_manifest is None:
        raise ValueError(
            "Figure2 requires --publication-manifest; no historical fallback"
        )
    from msol.paper_workflow.evaluation import (
        companion_path,
        load_publication_manifest,
        publication_path,
    )

    manifest = load_publication_manifest(publication_manifest)
    paths = {
        key: publication_path(manifest, key)
        for key in (
            "few_shot_predictions",
            "learning_curve_summary",
            "example_curves",
            "example_points",
            "example_predictions",
        )
    }
    paths["few_shot_coverage"] = companion_path(
        manifest, "few_shot_predictions", "few_shot_coverage"
    )
    paths["example_unavailable"] = companion_path(
        manifest, "example_predictions", "example_unavailable"
    )
    summary, per_seed, multi_comparison = _load_panel_a_data(
        paths["few_shot_predictions"], paths["few_shot_coverage"]
    )

    fig = plt.figure(figsize=FIGSIZE)
    architecture = fig.add_axes([GS_LEFT, 0.78, GS_RIGHT - GS_LEFT, 0.19])
    architecture.imshow(plt.imread(ARCHITECTURE_PATH))
    architecture.set_axis_off()
    architecture.annotate(
        "a",
        xy=(GS_LEFT, 1.02),
        xycoords=("figure fraction", "axes fraction"),
        fontsize=13,
        fontweight="bold",
        ha="left",
        va="bottom",
        annotation_clip=False,
    )
    gs_a = GridSpec(
        1,
        1,
        figure=fig,
        top=ROW_A_TOP,
        bottom=AXES_A_BOTTOM,
        left=GS_LEFT,
        right=GS_RIGHT,
    )
    gs_bc = GridSpec(
        1,
        1,
        figure=fig,
        top=ROW_BC_TOP,
        bottom=ROW_BC_BOTTOM,
        left=GS_LEFT,
        right=GS_RIGHT,
    )
    gs_d_legend = GridSpec(
        1,
        1,
        figure=fig,
        top=ROW_D_LEGEND_TOP,
        bottom=ROW_D_LEGEND_BOTTOM,
        left=GS_LEFT,
        right=GS_RIGHT,
    )
    gs_d = GridSpec(
        1,
        1,
        figure=fig,
        top=ROW_D_TOP,
        bottom=ROW_D_BOTTOM,
        left=GS_LEFT,
        right=GS_RIGHT,
    )

    axes_a = _draw_panel_a(fig, gs_a[0, 0], summary, multi_comparison)
    _draw_panel_bc(
        fig,
        gs_bc[0, 0],
        paths.get("learning_curve_summary", LEARNING_CURVE_SUMMARY_PATH),
        paths.get("few_shot_predictions"),
        paths["few_shot_coverage"],
    )
    _draw_panel_d_legend(fig, gs_d_legend[0, 0])
    _draw_panel_d(
        fig,
        gs_d[0, 0],
        paths.get("example_curves", EXAMPLE_CURVES_PATH),
        paths.get("example_points", EXAMPLE_POINTS_PATH),
        paths.get("example_predictions", EXAMPLE_PREDICTIONS_PATH),
        paths["example_unavailable"],
        show_compound_names=show_compound_names,
    )

    if show_suptitle:
        fig.suptitle(
            "Exact single-solvent support with fixed-J endpoint adaptation.",
            fontsize=15,
            x=GS_LEFT,
            ha="left",
            y=0.995,
        )

    higher_is_better = [METRIC_HIGHER_IS_BETTER[k] for k in METRIC_KEYS]
    draw_better_arrows(
        fig,
        axes_a,
        higher_is_better,
        xlabel_fontsize=12,
        arrow_gap=0.01,
        label_gap=0.006,
        relative_to="xlabel",
    )

    return fig


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-suptitle",
        action="store_true",
        help=(
            "Omit the baked-in 'Figure 2: ...' suptitle strip (used for the "
            "LaTeX manuscript, whose caption already carries the title) and "
            "write output to few_shot_solubility.png/.pdf instead."
        ),
    )
    parser.add_argument(
        "--no-compound-names",
        action="store_true",
        help=(
            "Omit proprietary names (retain public MixtureSolDB names) and write "
            "few_shot_solubility_no_compound_names.png/.pdf version."
        ),
    )
    parser.add_argument("--publication-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig = build_figure(
        show_suptitle=not args.no_suptitle,
        publication_manifest=args.publication_manifest,
        show_compound_names=not args.no_compound_names,
    )
    suffix = "_no_compound_names" if args.no_compound_names else ""
    if not args.no_suptitle:
        suffix += "_with_title"
    png_path = args.output_dir / f"few_shot_solubility{suffix}.png"
    pdf_path = args.output_dir / f"few_shot_solubility{suffix}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", png_path)
    logger.info("Saved %s", pdf_path)


if __name__ == "__main__":
    main()
