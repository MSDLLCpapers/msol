"""Native-composition layout for Figure 2: Zero-shot solubility benchmark.

Four-panel figure:
    (a) zero-shot CV comparison bars (balanced synergy accuracy, log-RMSE, Spearman per-solute;
        MSol vs Fusion Cycle, Tukey HSD annotated).
    (b) example synergy binary overlay (experimental + MSol + Fusion Cycle).
    (c) MSol/Fusion-Cycle parity pair.
    (d) MSol architecture diagram.

Panels (a)/(b)/(c) are drawn as native matplotlib subplots inside one shared Figure/GridSpec.

Prerequisites:
    uv run python scripts/01_train_msol.py
    uv run python scripts/03_predict_fusion_cycle.py

Run:
    uv run python paper/figures/figure_2.py [--no-suptitle]

Output: paper/figures/output/zero_shot_solubility.png (+ .pdf).
"""

import importlib.util
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from PIL import Image, ImageChops

from msol.constants import (
    MODEL_OUTPUT_DIR,
    SOLUTE_COLUMN,
)
from msol.jouyban_acree import curve_solvents
from msol.paper_workflow.evaluation import (
    active_to_mole_fractions,
    align_prediction_points,
    common_prediction_points,
    zero_shot_fold_metrics,
)
from msol.pipeline import (
    binary_replicate_points,
    load_binary_fold,
    load_fold_frame,
    pure_replicate_points,
)
from msol.plots import (
    COLORS,
    create_parity_plot,
    draw_better_arrows,
    draw_metric_bar_panels,
    render_binary_overlay_panel,
    setup_plotting_style,
)
from msol.utils import solvent_name_map

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# --- Load scripts/04_compare_models.py's data-prep functions at runtime ------
# (its filename is digit-prefixed, so it can't be `import`ed normally).
_SPEC = importlib.util.spec_from_file_location(
    "compare_models_04", Path(__file__).parents[2] / "scripts" / "04_compare_models.py"
)
compare_models = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(compare_models)

# --- Configuration -----------------------------------------------------------
FIGSIZE = (11, 10.23)
GS_LEFT, GS_RIGHT = 0.07, 0.99
GS_WSPACE = 0.16  # spacing between panels (b) and (c)
# Independent top/bottom (figure-fraction) per row instead of one GridSpec's
# uniform ``hspace`` -- row (a) needs a large gap below it (x-axis labels +
# "better" arrows + arrow captions), but rows (b,c)/(d) can sit close
# together, so a single shared hspace either overlaps row (a)'s footer or
# leaves a big empty gap before row (d). Row (a) is deliberately shorter than
# rows (b,c)/(d) and the inter-row gaps are half of the original tuning.
ROW_A_TOP, ROW_A_BOTTOM = 0.939, 0.764
# The bar axes themselves stop higher than ROW_A_BOTTOM, leaving extra blank
# margin below the axes (between AXES_A_BOTTOM and ROW_A_BOTTOM) for the
# x-axis label + "better" arrow + caption to spread out without overlapping,
# while the row's total footprint (ROW_A_TOP - ROW_A_BOTTOM) is unchanged.
AXES_A_BOTTOM = 0.80
ROW_BC_TOP, ROW_BC_BOTTOM = 0.651, 0.436
ROW_D_TOP, ROW_D_BOTTOM = 0.345, 0.037
MID_ROW_FONT_SCALE = 0.6  # panels (b)/(c) text sized down 40% vs. the default theme

PANEL_D_PATH = Path(__file__).parent / "msol_autogluon_architecture.png"


MODELS = ["MSol", "Fusion Cycle"]
MSOL_PREDICTIONS_PATH = MODEL_OUTPUT_DIR / "msol_cv_predictions.csv"
MSOL_GRID_PATH = MODEL_OUTPUT_DIR / "msol_cv_grid.csv"


def _require(path: Path, producer: str = "") -> None:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run {producer} first.")


def _autocrop(image_path: Path, pad: int = 4) -> np.ndarray:
    img = Image.open(image_path)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        flattened = Image.new("RGB", rgba.size, (255, 255, 255))
        flattened.paste(rgba, mask=rgba.split()[3])
        img = flattened
    else:
        img = img.convert("RGB")
    bg = Image.new("RGB", img.size, (255, 255, 255))
    bbox = ImageChops.difference(img, bg).getbbox()
    if bbox is not None:
        left, upper, right, lower = bbox
        left = max(left - pad, 0)
        upper = max(upper - pad, 0)
        right = min(right + pad, img.width)
        lower = min(lower + pad, img.height)
        img = img.crop((left, upper, right, lower))
    return np.asarray(img)


METRIC_KEYS = ["synergy_balanced_accuracy", "rmse_log", "spearman_per_solute"]
_METRIC_LABEL_OVERRIDES = {"spearman_per_solute": r"Spearman $\rho$"}
METRIC_LABELS = [
    _METRIC_LABEL_OVERRIDES.get(
        k, compare_models.METRIC_LABELS[compare_models.METRIC_KEYS.index(k)]
    )
    for k in METRIC_KEYS
]
PALETTE = [COLORS["primary"], COLORS["tertiary_1"]]

# Panel (b)/(c) display labels + colors:
SERIES_LABELS = {
    "MSol": "MSol",
    "fusion_cycle": "Fusion Cycle",
}
SERIES_COLORS = {
    SERIES_LABELS["MSol"]: COLORS["primary"],
    SERIES_LABELS["fusion_cycle"]: COLORS["tertiary_1"],
}

OUTPUT_DIR = Path(__file__).parent / "output"
PANEL_B_OUTPUT_DIR = OUTPUT_DIR / "panel_b_synergy_example_native"
FUSION_CYCLE_PREDICTIONS_PATH = (
    Path(__file__).parents[2]
    / "data"
    / "07_model_output"
    / "fusion_cycle_cv_predictions.csv"
)
FUSION_CYCLE_ENDPOINTS_PATH = (
    Path(__file__).parents[2]
    / "data"
    / "07_model_output"
    / "fusion_cycle_predictions.csv"
)


def _load_panel_a_data(msol_predictions_path, fusion_cycle_predictions_path):
    frames = {
        "MSol": pd.read_csv(msol_predictions_path),
        "Fusion Cycle": pd.read_csv(fusion_cycle_predictions_path),
    }
    frames = {
        model: frame[frame["measurement_type"].eq("binary")].copy()
        for model, frame in frames.items()
    }
    aligned, diagnostics = align_prediction_points(frames, frames["MSol"])
    aligned = common_prediction_points(aligned)
    if any(frame.empty for frame in aligned.values()):
        raise ValueError("Figure1 requires complete two-method common binary isotherms")
    records = []
    for model, frame in aligned.items():
        for (seed, fold), rows in frame.groupby(["seed", "fold"]):
            records.append(
                {
                    "seed": seed,
                    "fold": fold,
                    "model": model,
                    "measurement_type": "binary",
                    **zero_shot_fold_metrics(rows, mt_filter="binary"),
                }
            )
    per_fold = pd.DataFrame(records)
    summary = compare_models.summarize(per_fold)
    summary = summary[summary["model"].isin(MODELS)].copy()
    multi_comparison = compare_models._multi_comparison_frame(
        per_fold, MODELS, METRIC_KEYS, "binary"
    )
    return summary, multi_comparison, aligned["MSol"], aligned["Fusion Cycle"]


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
        MODELS,
        METRIC_KEYS,
        METRIC_LABELS,
        palette=PALETTE,
        multi_comparison=multi_comparison,
        xlabel_fontsize=12,
        bar_height=0.85,
    )
    axes[0].set_yticklabels(MODELS)
    for ax in axes[1:]:
        ax.sharey(axes[0])
        ax.tick_params(axis="y", left=False, labelleft=False)
    axes[0].annotate(
        "a",
        xy=(0, 1.04),
        xycoords="axes fraction",
        fontsize=13,
        fontweight="bold",
        ha="left",
        va="bottom",
        annotation_clip=False,
    )
    return axes


def _draw_panel_b(
    fig: plt.Figure,
    gs_cell,
    msol_predictions_path: Path,
    msol_grid_path: Path,
    fusion_cycle_predictions_path: Path,
    fusion_cycle_endpoints_path: Path,
    selection_path: Path,
    snapshot_path: Path,
) -> tuple[plt.Axes, str]:
    ax = fig.add_subplot(gs_cell)
    preds = pd.read_csv(msol_predictions_path)
    msol_grid = pd.read_csv(msol_grid_path)
    example = _select_panel_b_example(msol_grid, selection_path)
    grid = msol_grid.copy()

    # Fusion Cycle is evaluated at the measured compositions rather than MSol's
    # dense composition grid. Append its available point predictions as a line.
    fusion_cycle = pd.read_csv(fusion_cycle_predictions_path)
    fusion_cycle = fusion_cycle[
        (fusion_cycle["solute_smiles"] == example["solute"])
        & (fusion_cycle["solvent_system"] == example["system"])
        & (fusion_cycle["temperature_K"] == example["temperature"])
        & (fusion_cycle["measurement_type"] == "binary")
    ].copy()
    if {"seed", "fold"} <= set(fusion_cycle.columns):
        fusion_cycle = fusion_cycle[
            fusion_cycle["seed"].eq(example["seed"])
            & fusion_cycle["fold"].eq(example["fold"])
        ].copy()
    if fusion_cycle.empty:
        raise RuntimeError(
            "Fusion Cycle predictions are missing for the Figure 1(b) example."
        )
    fusion_cycle["series"] = "fusion_cycle"
    # Fold-independent exports receive the selected cell after expanded exports
    # have been restricted to it; never duplicate physical line points.
    fusion_cycle["seed"] = example["seed"]
    fusion_cycle["fold"] = example["fold"]
    fusion_cycle = fusion_cycle.rename(columns={"logS_pred": "logS"})
    first_solvent, second_solvent = curve_solvents(example["system"])
    fusion_cycle["solvent_smiles_1"] = first_solvent
    fusion_cycle["solvent_smiles_2"] = second_solvent
    endpoint_cache = pd.read_csv(fusion_cycle_endpoints_path)
    endpoint_rows = endpoint_cache[
        (endpoint_cache["solute_smiles"] == example["solute"])
        & (endpoint_cache["solvent_smiles_1"].isin([first_solvent, second_solvent]))
        & (endpoint_cache["solvent_smiles_2"].isna())
        & (endpoint_cache["mole_fraction_1"] == 1.0)
        & (endpoint_cache["temperature_K"] == example["temperature"])
    ].copy()
    if len(endpoint_rows) != 2 or set(endpoint_rows["solvent_smiles_1"]) != {
        first_solvent,
        second_solvent,
    }:
        raise RuntimeError(
            "Fusion Cycle pure endpoints are missing for the Figure 1(b) example."
        )
    endpoint_rows["f1"] = (
        endpoint_rows["solvent_smiles_1"].eq(first_solvent).astype(float)
    )
    endpoint_rows["logS"] = np.log10(
        endpoint_rows["concentration_mol_per_L"].to_numpy(dtype=float)
    )
    endpoint_rows["series"] = "fusion_cycle"
    endpoint_rows["solvent_system"] = example["system"]
    endpoint_rows["seed"] = example["seed"]
    endpoint_rows["fold"] = example["fold"]
    fusion_cycle = pd.concat([fusion_cycle, endpoint_rows], ignore_index=True)
    if (
        not np.isfinite(fusion_cycle[["f1", "logS"]].to_numpy(dtype=float)).all()
        or fusion_cycle.duplicated(["series", "f1"]).any()
    ):
        raise ValueError(
            "Selected FC line requires finite unique compositions and two unique endpoints"
        )
    for column in grid.columns:
        if column not in fusion_cycle:
            fusion_cycle[column] = pd.NA
    grid = pd.concat([grid, fusion_cycle[grid.columns]], ignore_index=True)

    seed, fold = example["seed"], example["fold"]
    fold_mask = (preds["seed"] == seed) & (preds["fold"] == fold)
    experimental = preds[fold_mask]
    grid = grid[(grid["seed"] == seed) & (grid["fold"] == fold)]
    selected_grid = grid[
        grid["solute_smiles"].eq(example["solute"])
        & grid["solvent_system"].eq(example["system"])
        & grid["temperature_K"].eq(example["temperature"])
    ]
    if (
        not np.isfinite(selected_grid[["f1", "logS"]].to_numpy(dtype=float)).all()
        or selected_grid.duplicated(["series", "f1"]).any()
    ):
        raise ValueError(
            "Selected model lines require finite unique compositions per series"
        )
    # Stored predictions stay in the model's volume coordinate; only the plotted
    # copies use physical mole fractions at the prediction isotherm temperature.
    grid = active_to_mole_fractions(
        selected_grid.assign(
            solvent_smiles_1=first_solvent, solvent_smiles_2=second_solvent
        ),
        "volume",
    )
    grid["f1"] = grid["mf1"]
    experimental = experimental[
        experimental["solute_smiles"].eq(example["solute"])
        & experimental["solvent_system"].eq(example["system"])
        & experimental["temperature_K"].eq(example["temperature"])
    ].copy()
    experimental = active_to_mole_fractions(
        experimental.assign(
            solvent_smiles_1=first_solvent, solvent_smiles_2=second_solvent
        ),
        "volume",
    )
    experimental["f1"] = experimental["mf1"]
    has_temp = "temperature_K" in grid.columns

    names = solvent_name_map()
    fold_frame = load_fold_frame(snapshot_path=snapshot_path)
    exact_frame = fold_frame[fold_frame["temperature_K"].eq(example["raw_temperature"])]
    binary_fold = load_binary_fold(snapshot_path=snapshot_path)
    binary_fold = binary_fold[
        binary_fold["temperature_K"].eq(example["raw_temperature"])
    ]
    mixture_points = binary_replicate_points(
        binary_fold,
        by_temperature=True,
        fraction_columns=("mole_fraction_1", "mole_fraction_2"),
    )
    mixture_points_flat = {}
    pure_points = pure_replicate_points(exact_frame, by_temperature=True)
    pure_points_flat = {}
    solute_sources = (
        binary_fold.groupby(SOLUTE_COLUMN)["source"]
        .apply(lambda s: sorted(set(s)))
        .to_dict()
    )

    PANEL_B_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    s = MID_ROW_FONT_SCALE
    render_binary_overlay_panel(
        example["solute"],
        example["system"],
        grid=grid,
        experimental=experimental,
        mixture_points=mixture_points,
        mixture_points_flat=mixture_points_flat,
        pure_points=pure_points,
        pure_points_flat=pure_points_flat,
        names=names,
        output_dir=PANEL_B_OUTPUT_DIR,
        include_models=["MSol", "fusion_cycle"],
        series_labels=SERIES_LABELS,
        series_colors=SERIES_COLORS,
        solute_sources=solute_sources,
        carded_dirs=set(),
        temperature=example["temperature"] if has_temp else None,
        show_title=False,
        ax=ax,
        save=False,
        label_fontsize=16 * s,
        tick_fontsize=12 * s,
        legend_fontsize=13 * s,
        line_width=1.6,
    )
    ax.set_xlabel(
        f"Mole fraction of {names.get(first_solvent, first_solvent)}", fontsize=16 * s
    )

    first_solvent, second_solvent = curve_solvents(example["system"])
    solvent_pair = (
        f"{names.get(first_solvent, first_solvent)} / "
        f"{names.get(second_solvent, second_solvent)}"
    )
    solvent_pair = solvent_pair.replace("H2O", r"$\mathrm{H}_{2}\mathrm{O}$")
    subtitle = (
        f"{example['solute_name']}, {solvent_pair}, T = {example['temperature']:.0f} K"
    )
    return ax, subtitle


def _select_panel_b_example(msol_grid, selection_path):
    """Resolve one pinned physical example, without outcome-based selection."""
    selection = pd.read_csv(selection_path)
    if len(selection) != 1:
        raise ValueError("Figure1 requires exactly one pinned selection")
    row = selection.iloc[0]
    selected = msol_grid
    for key in ("seed", "fold", "solute_smiles", "solvent_system", "temperature_K"):
        selected = selected[selected[key].eq(row[key])]
    selected = selected[selected.series.eq("MSol")]
    if (
        len(selected) < 5
        or not np.isfinite(selected[["f1", "logS"]].to_numpy(dtype=float)).all()
        or selected["f1"].duplicated().any()
        or not selected["f1"].between(0.0, 1.0).all()
        or selected["f1"].min() != 0.0
        or selected["f1"].max() != 1.0
    ):
        raise ValueError(
            "Pinned MSol example requires finite unique predictions with both pure "
            "endpoints and at least three interior compositions"
        )
    return {
        "seed": row.seed,
        "fold": row.fold,
        "solute": row.solute_smiles,
        "system": row.solvent_system,
        "temperature": row.temperature_K,
        "raw_temperature": row.raw_temperature_K,
        "solute_name": row.solute_name,
    }


def _draw_panel_c(
    fig: plt.Figure,
    gs_cell,
    msol: pd.DataFrame,
    fusion_cycle: pd.DataFrame,
) -> list[plt.Axes]:
    gs_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_cell, wspace=0.08)
    axes = [fig.add_subplot(gs_c[0, 0]), fig.add_subplot(gs_c[0, 1], sharex=None)]
    s = MID_ROW_FONT_SCALE
    display_min = -5.0

    series = []
    for df, name, color in (
        (msol, "MSol", COLORS["primary"]),
        (fusion_cycle, "Fusion Cycle", COLORS["tertiary_1"]),
    ):
        rows = (
            df[df["measurement_type"] == "binary"] if "measurement_type" in df else df
        )
        rows = rows[rows["logS_true"] >= display_min]
        if rows.empty:
            raise RuntimeError(
                f"No panel (c) {name} points remain after logS_true filtering."
            )
        series.append(
            {
                "y_true": rows["logS_true"].to_numpy(dtype=float),
                "y_pred": rows["logS_pred"].to_numpy(dtype=float),
                "color": color,
                "title": name,
            }
        )

    maxs = []
    for entry in series:
        maxs += [entry["y_true"].max(), entry["y_pred"].max()]
    lim = (display_min, max(maxs))

    for i, (ax, entry) in enumerate(zip(axes, series)):
        create_parity_plot(
            entry["y_true"],
            entry["y_pred"],
            title=entry["title"],
            ax=ax,
            alpha=0.01,
            color=entry["color"],
            label=r"$\log_{10} S$ [mol/L]",
            equal_aspect=False,
            show_metrics=False,
        )
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        n_below = int(np.count_nonzero(entry["y_pred"] < display_min))
        if n_below:
            ax.text(
                0.02,
                0.98,
                f"{n_below:,} predictions < {display_min:g}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=12 * s,
                color=entry["color"],
                bbox={
                    "facecolor": ax.get_facecolor(),
                    "edgecolor": "none",
                    "alpha": 0.85,
                },
            )
        # Ensure the 45-degree parity dashed line spans the full shared plot limits
        for line in ax.get_lines():
            if line.get_linestyle() == "--":
                line.set_data(lim, lim)
        ax.set_title(entry["title"], fontsize=18 * s, color=entry["color"], y=1.0)
        ax.set_xlabel("")
        ax.tick_params(axis="both", labelsize=12 * s)
        if i == 0:
            y_label = ax.get_ylabel()
            ax.set_ylabel(y_label, fontsize=16 * s)
        else:
            ax.set_ylabel("")
            ax.tick_params(axis="y", labelleft=False)

    return axes


def _add_mid_row_labels(
    fig: plt.Figure, ax_b: plt.Axes, subtitle: str, axes_c: list[plt.Axes]
) -> None:
    """Draw the "b"/"c" panel labels (and panel (b)'s subtitle) at one shared
    figure-fraction height, computed from panel (c)'s tallest content (the
    "MSol"/"Fusion Cycle" titles sitting above its axes at ``y=1.05`` axes
    fraction) since that sits higher than panel (b)'s own top edge -- placing
    both labels at a hand-picked axes-fraction value independently (as a
    first draft did) drifts out of sync whenever either panel's relative
    height changes.
    """
    s = MID_ROW_FONT_SCALE
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    title_bbox = axes_c[0].title.get_window_extent(renderer)
    title_top_fig_y = fig.transFigure.inverted().transform((0, title_bbox.y1))[1]
    label_y = title_top_fig_y + 0.006

    ax_b_x0 = ax_b.get_position().x0
    ax_c_x0 = axes_c[0].get_position().x0
    fig.text(
        ax_b_x0,
        label_y,
        "b",
        fontsize=13,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    fig.text(
        ax_b_x0 + 0.025,
        label_y,
        subtitle,
        fontsize=10.5 * s / 0.6,
        color=COLORS["subtitle"],
        ha="left",
        va="bottom",
    )
    fig.text(
        ax_c_x0 - 0.028,
        label_y,
        "c",
        fontsize=13,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def _add_panel_c_xlabel(
    fig: plt.Figure, ax_b: plt.Axes, axes_c: list[plt.Axes]
) -> None:
    """Place panel (c)'s shared x-axis label at the same distance below its
    axes as panel (b)'s own x-label sits below its axes, measured from the
    actual rendered text (rather than a hand-picked offset), so the two
    panels' x-labels line up visually despite (c) needing one label shared
    across two subplots instead of each axes' own ``set_xlabel``.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    label_bbox = ax_b.xaxis.label.get_window_extent(renderer)
    label_center_fig_y = fig.transFigure.inverted().transform(
        (0, (label_bbox.y0 + label_bbox.y1) / 2)
    )[1]
    gap = ax_b.get_position().y0 - label_center_fig_y
    s = MID_ROW_FONT_SCALE
    fig.text(
        (axes_c[0].get_position().x0 + axes_c[1].get_position().x1) / 2,
        axes_c[0].get_position().y0 - gap,
        r"Actual $\log_{10} S$ [mol/L]",
        ha="center",
        va="center",
        fontsize=16 * s,
        color=COLORS["text"],
    )


def _draw_panel_d(fig: plt.Figure, gs_cell) -> plt.Axes:
    ax = fig.add_subplot(gs_cell)
    _require(
        PANEL_D_PATH,
        "paper/figures/msol_autogluon_architecture.png (add it manually)",
    )
    arr = _autocrop(PANEL_D_PATH)
    ax.imshow(arr)
    ax.set_anchor("NW")
    ax.axis("off")
    ax.annotate(
        "d",
        xy=(0, -0.02 * arr.shape[0]),
        xycoords="data",
        fontsize=13,
        fontweight="bold",
        ha="left",
        va="bottom",
        annotation_clip=False,
    )
    return ax


def build_figure(
    show_suptitle: bool = True,
    msol_predictions_path: Path = MSOL_PREDICTIONS_PATH,
    msol_grid_path: Path = MSOL_GRID_PATH,
    fusion_cycle_predictions_path: Path = FUSION_CYCLE_PREDICTIONS_PATH,
    fusion_cycle_endpoints_path: Path = FUSION_CYCLE_ENDPOINTS_PATH,
    publication_manifest: Path | None = None,
    selection_path: Path | None = None,
) -> plt.Figure:
    setup_plotting_style()
    if publication_manifest is None:
        raise ValueError(
            "Figure1 requires --publication-manifest; no historical fallback"
        )
    manifest = json.loads(publication_manifest.read_text())
    paths = manifest["local_paths"]
    msol_predictions_path = Path(paths["msol_predictions"])
    fusion_cycle_predictions_path = Path(paths["fusion_cycle_predictions"])
    fusion_cycle_endpoints_path = Path(paths["fusion_cycle_cache"])
    msol_grid_path = Path(paths["figure1b_msol_grid"])
    selection_path = selection_path or Path(paths["figure1b_selection"])
    snapshot_path = Path(manifest["snapshot"]["local_path"])
    summary, multi_comparison, msol, fusion_cycle = _load_panel_a_data(
        msol_predictions_path, fusion_cycle_predictions_path
    )

    fig = plt.figure(figsize=FIGSIZE)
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
    gs_d = GridSpec(
        1,
        1,
        figure=fig,
        top=ROW_D_TOP,
        bottom=ROW_D_BOTTOM,
        left=GS_LEFT,
        right=GS_RIGHT,
    )

    _draw_panel_a(fig, gs_a[0, 0], summary, multi_comparison)

    gs_mid = GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_bc[0, 0], wspace=GS_WSPACE, width_ratios=[1, 1]
    )
    ax_b, panel_b_subtitle = _draw_panel_b(
        fig,
        gs_mid[0, 0],
        msol_predictions_path,
        msol_grid_path,
        fusion_cycle_predictions_path,
        fusion_cycle_endpoints_path,
        selection_path,
        snapshot_path,
    )
    axes_c = _draw_panel_c(fig, gs_mid[0, 1], msol, fusion_cycle)
    _add_panel_c_xlabel(fig, ax_b, axes_c)
    _add_mid_row_labels(fig, ax_b, panel_b_subtitle, axes_c)

    _draw_panel_d(fig, gs_d[0, 0])

    if show_suptitle:
        fig.suptitle(
            "Figure 1 (native composition test): MSol is a state-of-the-art "
            "zero-shot solubility model",
            fontsize=15,
            x=GS_LEFT,
            ha="left",
            y=0.995,
        )

    # The bar panels' "better" arrows depend on each axis's *final* position,
    # which the row-0 GridSpec subplots already have once added (no separate
    # tight_layout() pass here since the shared figure spans heterogeneous
    # panel types -- bars, scatters, and a raw image -- that don't compose
    # well under one automatic layout call).
    higher_is_better = [compare_models.METRIC_HIGHER_IS_BETTER[k] for k in METRIC_KEYS]
    draw_better_arrows(
        fig,
        fig.axes[: len(METRIC_KEYS)],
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
            "Omit the baked-in 'Figure 1 (native composition test): ...' "
            "suptitle strip (used for the LaTeX manuscript, whose caption "
            "already carries the title) and write output to "
            "zero_shot_solubility.png/.pdf instead."
        ),
    )
    parser.add_argument(
        "--msol-predictions-path", type=Path, default=MSOL_PREDICTIONS_PATH
    )
    parser.add_argument("--msol-grid-path", type=Path, default=MSOL_GRID_PATH)
    parser.add_argument(
        "--fusion-cycle-predictions-path",
        type=Path,
        default=FUSION_CYCLE_PREDICTIONS_PATH,
    )
    parser.add_argument(
        "--fusion-cycle-endpoints-path",
        type=Path,
        default=FUSION_CYCLE_ENDPOINTS_PATH,
    )
    parser.add_argument("--publication-manifest", type=Path, required=True)
    parser.add_argument("--selection-path", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig = build_figure(
        show_suptitle=not args.no_suptitle,
        msol_predictions_path=args.msol_predictions_path,
        msol_grid_path=args.msol_grid_path,
        fusion_cycle_predictions_path=args.fusion_cycle_predictions_path,
        fusion_cycle_endpoints_path=args.fusion_cycle_endpoints_path,
        publication_manifest=args.publication_manifest,
        selection_path=args.selection_path,
    )
    suffix = "_with_title" if not args.no_suptitle else ""
    png_path = args.output_dir / f"zero_shot_solubility{suffix}.png"
    pdf_path = args.output_dir / f"zero_shot_solubility{suffix}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", png_path)
    logger.info("Saved %s", pdf_path)


if __name__ == "__main__":
    main()
