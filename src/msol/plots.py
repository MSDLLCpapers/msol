"""Core plotting + matplotlib theme for the Jouyban-Acree experiments.

    - ``create_parity_plot`` / ``plot_train_test_parity`` -- predicted-vs-actual
      parity plots using :func:`msol.metrics.parity_metrics`.
    - ``plot_binary_predictions`` -- overlay experimental binary-solubility scatter
      with one or more named model prediction lines, one axis per solvent system.
      ``render_binary_overlay_panel`` wraps it with the full data-assembly (mixture
      + pure-endpoint replicate lookup, solute structure card) for one
      ``(solute, system[, temperature])`` panel for paper figure readers.

The organizational-branding matplotlib theme (``COLORS`` palette,
``setup_plotting_style``) lives here too; it is applied automatically on import.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cycler import cycler
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Patch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath

from msol.constants import LOG_CONCENTRATION_CUTOFF
from msol.metrics import parity_metrics

logger = logging.getLogger(__name__)

# --- Matplotlib theme ---------------------------------------------------------
# Color palette (colorblind-safe blue and orange).
COLORS = {
    "primary": "#1f5fa8",
    "secondary": "#8fb8e0",
    "tertiary_1": "#e08a1e",
    "tertiary_2": "#bfed33",
    "tertiary_3": "#69b8f7",
    "tertiary_4": "#688ce8",
    "tertiary_5": "#c05a0d",
    "text": "#8C8C8C",
    "axes": "#777777",
    "grid": "#d4d4d4",
    "title": "#000000",
    "subtitle": "#8C8C8C",
}

# Color cycle for multiple lines/series.
COLOR_CYCLE = [
    COLORS["primary"],
    COLORS["tertiary_1"],
    COLORS["secondary"],
    COLORS["tertiary_2"],
    COLORS["tertiary_3"],
    COLORS["tertiary_4"],
]


def setup_plotting_style():
    """Configure matplotlib with the custom (Invention-font) theme."""
    for font in (Path.home() / "Library" / "Fonts").glob("Invention_*.ttf"):
        if str(font) not in {entry.fname for entry in font_manager.fontManager.ttflist}:
            font_manager.fontManager.addfont(font)
    plt.rcParams["figure.figsize"] = (10, 6)
    plt.rcParams["figure.dpi"] = 100
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["savefig.bbox"] = "tight"

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Invention", "Arial", "Helvetica", "DejaVu Sans"]
    plt.rcParams["font.size"] = 10

    plt.rcParams["axes.titlesize"] = 16
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.titlecolor"] = COLORS["title"]
    plt.rcParams["axes.titlelocation"] = "left"
    plt.rcParams["axes.titlepad"] = 10

    plt.rcParams["axes.labelsize"] = 16
    plt.rcParams["axes.labelcolor"] = COLORS["text"]
    plt.rcParams["axes.labelpad"] = 8

    plt.rcParams["xtick.labelsize"] = 12
    plt.rcParams["ytick.labelsize"] = 12
    plt.rcParams["xtick.color"] = COLORS["axes"]
    plt.rcParams["ytick.color"] = COLORS["axes"]
    plt.rcParams["xtick.direction"] = "out"
    plt.rcParams["ytick.direction"] = "out"

    plt.rcParams["axes.edgecolor"] = COLORS["axes"]
    plt.rcParams["axes.linewidth"] = 1.0
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    plt.rcParams["axes.grid"] = True
    plt.rcParams["axes.grid.axis"] = "both"
    plt.rcParams["grid.color"] = COLORS["grid"]
    plt.rcParams["grid.linestyle"] = "-"
    plt.rcParams["grid.linewidth"] = 0.8
    plt.rcParams["grid.alpha"] = 0.5

    plt.rcParams["legend.fontsize"] = 13
    plt.rcParams["legend.frameon"] = True
    plt.rcParams["legend.framealpha"] = 0.9
    plt.rcParams["legend.fancybox"] = True
    plt.rcParams["legend.edgecolor"] = COLORS["axes"]

    plt.rcParams["lines.linewidth"] = 2.0
    plt.rcParams["lines.markersize"] = 6

    plt.rcParams["axes.prop_cycle"] = cycler(color=COLOR_CYCLE)

    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"


# Apply the theme on import (scripts can re-call setup_plotting_style() if needed).
setup_plotting_style()

# Distinct styles cycled for model prediction lines in plot_binary_predictions.
_LINE_STYLES = [
    {"color": COLORS["primary"], "linestyle": "-"},
    {"color": COLORS["tertiary_1"], "linestyle": "--"},
    {"color": COLORS["secondary"], "linestyle": "-."},
    {"color": COLORS["tertiary_3"], "linestyle": ":"},
]


def create_parity_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Parity Plot",
    ax: plt.Axes | None = None,
    alpha: float = 0.6,
    color: str = "blue",
    log_scale: bool = False,
    label: str = "Concentration (mol/L)",
    series_label: str | None = None,
    overlay: dict | None = None,
    equal_aspect: bool = True,
    figsize: tuple[float, float] = (8, 6),
    show_metrics: bool = True,
) -> plt.Axes:
    """Parity plot of predicted vs actual values with an R2/RMSE/Spearman box.

    ``overlay`` optionally draws a second scatter series on the same axes (keys:
    ``y_true``, ``y_pred``, and optional ``label`` / ``color`` / ``marker``); the
    metrics box always reflects the primary (``y_true`` / ``y_pred``) series. When
    either series carries a label, a legend is shown. ``equal_aspect=False`` skips
    the 1:1 unit aspect ratio (e.g. to let a caller fit the panel into an
    arbitrary figure layout); ``title=""``/``None`` omits the title entirely.
    ``show_metrics=False`` omits the R2/Spearman/RMSE text box -- e.g. when the
    panel sits next to a separate summary chart computed over a different
    aggregation (pooled scatter vs. mean-of-folds), where showing both risks
    reading as two conflicting numbers for "the same" metric.

    Parameters
    ----------
    y_true, y_pred : np.ndarray
        True and predicted values.
    log_scale : bool
        If True, both values are clipped to ``LOG_CONCENTRATION_CUTOFF`` and shown
        in log10 space (inputs are then interpreted as linear mol/L).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if log_scale:
        y_true_plot = np.log10(np.clip(y_true, LOG_CONCENTRATION_CUTOFF, None))
        y_pred_plot = np.log10(np.clip(y_pred, LOG_CONCENTRATION_CUTOFF, None))
    else:
        y_true_plot = y_true
        y_pred_plot = y_pred

    mask = np.isfinite(y_true_plot) & np.isfinite(y_pred_plot)
    if mask.sum() == 0:
        logger.warning("No valid data points to plot.")
        return ax
    y_true_plot = y_true_plot[mask]
    y_pred_plot = y_pred_plot[mask]

    metrics = parity_metrics(y_true_plot, y_pred_plot)

    ax.scatter(
        y_true_plot, y_pred_plot, alpha=alpha, color=color, s=20, label=series_label
    )

    mins = [np.nanmin(y_true_plot), np.nanmin(y_pred_plot)]
    maxs = [np.nanmax(y_true_plot), np.nanmax(y_pred_plot)]

    # Optional second series (e.g. extra points overlaid on the held-out CV panel).
    if overlay is not None:
        o_true = np.asarray(overlay["y_true"], dtype=float)
        o_pred = np.asarray(overlay["y_pred"], dtype=float)
        if log_scale:
            o_true = np.log10(np.clip(o_true, LOG_CONCENTRATION_CUTOFF, None))
            o_pred = np.log10(np.clip(o_pred, LOG_CONCENTRATION_CUTOFF, None))
        o_mask = np.isfinite(o_true) & np.isfinite(o_pred)
        o_true, o_pred = o_true[o_mask], o_pred[o_mask]
        if o_true.size:
            ax.scatter(
                o_true,
                o_pred,
                alpha=alpha,
                color=overlay.get("color", COLORS["tertiary_1"]),
                marker=overlay.get("marker", "^"),
                s=20,
                label=overlay.get("label"),
            )
            mins += [np.nanmin(o_true), np.nanmin(o_pred)]
            maxs += [np.nanmax(o_true), np.nanmax(o_pred)]

    # 45-degree parity line.
    min_val = min(mins)
    max_val = max(maxs)
    ax.plot(
        [min_val, max_val],
        [min_val, max_val],
        "k--",
        alpha=0.8,
        linewidth=2,
        label="Parity line",
    )

    if not log_scale and equal_aspect:
        ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"Actual {label}", fontsize=16)
    ax.set_ylabel(f"Predicted {label}", fontsize=16)
    if title:
        ax.set_title(title, fontsize=18)

    if show_metrics:
        legend_text = (
            f"R$^2$: {metrics['r2']:.3f}\n"
            f"Spearman: {metrics['spearman']:.3f}\n"
            f"RMSE: {metrics['rmse']:.3f}"
        )
        ax.text(
            0.05,
            0.95,
            legend_text,
            transform=ax.transAxes,
            fontdict={"size": 16},
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )
    if series_label is not None or overlay is not None:
        ax.legend(loc="lower right", fontsize=12)
    ax.grid(False)
    ax.grid(True, axis="y", alpha=0.3)
    return ax


def create_parity_comparison_plot(
    series: list[dict],
    label: str = "Concentration (mol/L)",
    log_scale: bool = False,
    show_metrics: bool = True,
    figsize: tuple[float, float] = (10, 5),
    label_fontsize: float = 16,
    title_fontsize: float = 18,
    tick_fontsize: float = 12,
) -> plt.Figure:
    """Side-by-side parity plots (one axes per series) sharing x/y axes.

    ``series`` is a list of ``{"y_true", "y_pred", "color", "title"}`` dicts,
    one per panel, drawn left-to-right with a shared x/y range (``sharex``/
    ``sharey``) so the two scatters are directly visually comparable. Only
    the leftmost panel carries a y-axis label, and a single ``fig.supxlabel``
    replaces each panel's own x-axis label -- a single combined image in
    place of two separately-saved parity PNGs (e.g. for a paper figure panel
    where the two need to sit together with one shared x/y axis label,
    rather than each repeating its own). Each panel's title is colored to
    match its series' scatter color, consistent with how every other panel
    in the paper figure color-codes a model.

    ``figsize`` should match the *height* (in inches) of whatever sibling
    panel this is composited next to (e.g. a binary overlay panel) when both
    are later scaled to the same rendered height in a layout script -- eg
    ``paper/figures/figure1.py`` imshows this alongside a panel (b) plot at a
    shared row height, so equal source heights + equal ``label_fontsize`` /
    rcParams keep the two panels' axis-label text visually the same size in
    the composited figure (imshow scales a raster image uniformly, so a
    taller source figure's text ends up looking comparatively smaller once
    both are scaled to the same final height). The defaults here
    (``label_fontsize=16``, ``tick_fontsize=12``) intentionally match
    ``setup_plotting_style``'s rcParams (``axes.labelsize``/``xtick.labelsize``/
    ``ytick.labelsize``), so a ``figsize`` height equal to a sibling panel's
    source height (e.g. panel (a)'s bar chart) yields identically-sized text
    once both are scaled to the same row height.
    """
    fig, axes = plt.subplots(1, len(series), figsize=figsize, sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    x_label = None
    for i, (ax, entry) in enumerate(zip(axes, series)):
        create_parity_plot(
            entry["y_true"],
            entry["y_pred"],
            title=entry.get("title", ""),
            ax=ax,
            color=entry.get("color", "blue"),
            log_scale=log_scale,
            label=label,
            equal_aspect=False,
            show_metrics=show_metrics,
        )
        x_label = ax.get_xlabel()
        ax.set_xlabel("")
        ax.tick_params(axis="both", labelsize=tick_fontsize)
        if i == 0:
            # "Pred." (not "Predicted") keeps the y-label compact next to the
            # combined x-label spanning both panels.
            y_label = ax.get_ylabel().replace("Predicted", "Pred.")
            ax.set_ylabel(y_label, fontsize=label_fontsize)
        else:
            ax.set_ylabel("")
            ax.tick_params(axis="y", labelleft=False)
        if entry.get("title"):
            ax.set_title(
                entry["title"], fontsize=title_fontsize, color=entry.get("color")
            )
    fig.supxlabel(x_label, fontsize=label_fontsize, color=COLORS["text"])
    fig.tight_layout()
    return fig


def plot_train_test_parity(
    y_train_true: np.ndarray,
    y_train_pred: np.ndarray,
    y_test_true: np.ndarray,
    y_test_pred: np.ndarray,
    figsize: tuple[int, int] = (15, 6),
    save_path: str | Path | None = None,
    log_scale: bool = False,
    label: str = "Concentration (mol/L)",
    train_title: str = "Training Data Parity Plot",
    test_title: str = "Test Data Parity Plot",
    test_series_label: str | None = None,
    test_overlay: dict | None = None,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """Side-by-side train/test parity plots.

    ``test_overlay`` (see :func:`create_parity_plot`) overlays a second series on the
    held-out (right) panel -- used to show extra points on top of the pooled CV test
    scatter. The test panel's metrics box reflects the primary test series.
    """
    setup_plotting_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    create_parity_plot(
        y_train_true,
        y_train_pred,
        title=train_title,
        ax=ax1,
        color=COLORS["tertiary_1"],
        log_scale=log_scale,
        label=label,
    )
    create_parity_plot(
        y_test_true,
        y_test_pred,
        title=test_title,
        ax=ax2,
        color=COLORS["primary"],
        log_scale=log_scale,
        label=label,
        series_label=test_series_label,
        overlay=test_overlay,
    )
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, (ax1, ax2)


def _aggregate_replicates(
    f1: np.ndarray, logS: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse replicate log-solubility per composition into mean + 95% CI.

    Operates in log10 space (the ``logS`` arrays are already log10 mol/L). Returns
    sorted ``(f1_unique, mean, ci_halfwidth)``.
    """
    df = pd.DataFrame(
        {"f1": np.asarray(f1, dtype=float), "logS": np.asarray(logS, dtype=float)}
    )
    rows = []
    for mf, grp in df.groupby("f1", sort=True):
        vals = grp["logS"].to_numpy()
        rows.append((mf, float(np.mean(vals)), float(1.96 * np.std(vals))))
    arr = np.array(rows)
    return arr[:, 0], arr[:, 1], arr[:, 2]


def plot_binary_predictions(
    experimental: pd.DataFrame,
    prediction_series: dict[str, pd.DataFrame],
    first_solvent: str,
    second_solvent: str,
    title: str | None = None,
    ax: plt.Axes | None = None,
    save_path: str | Path | None = None,
    first_solvent_label: str | None = None,
    second_solvent_label: str | None = None,
    show_title: bool = True,
    figsize: tuple[float, float] = (8, 5),
    series_colors: dict[str, str] | None = None,
    series_linestyles: dict[str, str] | None = None,
    label_fontsize: float | None = None,
    tick_fontsize: float | None = None,
    legend_fontsize: float | None = None,
    line_width: float = 2.0,
) -> plt.Axes:
    """Experimental scatter + named model lines for one binary solvent system.

    Parameters
    ----------
    experimental : pd.DataFrame
        Experimental points with columns ``f1`` and ``logS`` (log10 mol/L).
    prediction_series : dict[str, pd.DataFrame]
        Mapping ``series_name -> frame`` where each frame has columns ``f1`` and
        ``logS`` (a dense grid line). Drawn in insertion order with cycled styles.
    first_solvent, second_solvent : str
        Solvent SMILES for the f1 axis (``f1`` is the fraction of ``first_solvent``);
        used for the title/x-axis when no display label is supplied.
    first_solvent_label, second_solvent_label : str, optional
        Human-readable solvent names for the title / x-axis (fall back to the SMILES
        when omitted).
    show_title : bool
        Set False to omit the title entirely (e.g. when a caller supplies its own
        panel label/caption elsewhere, as in ``paper/figures/figure1.py``).
    series_colors : dict[str, str], optional
        Per-series color override keyed by the ``prediction_series`` name (e.g.
        ``{"Jouyban-Acree fit": COLORS["axes"]}``), for series that should stand
        out from the cycled default colors regardless of insertion order. The
        line style (dash pattern) still comes from the cycle unless overridden
        via ``series_linestyles``.
    series_linestyles : dict[str, str], optional
        Per-series matplotlib linestyle override keyed by the
        ``prediction_series`` name (e.g. ``{"MSol-FS": ":"}``), for series that
        should share a color with another series (via ``series_colors``) but
        remain visually distinguishable by dash pattern.
    label_fontsize, tick_fontsize, legend_fontsize : float, optional
        Override the axis-label / tick-label / legend font sizes (default:
        ``None``, falling back to rcParams ``axes.labelsize`` / ``xtick.labelsize``
        + ``ytick.labelsize`` / ``legend.fontsize``). Used by
        ``paper/figures/figure1.py`` to shrink this panel's text to match a
        sibling panel composited at a different size.
    line_width : float
        Width of the model-prediction lines (default 2.0; the experimental
        errorbar markers are unaffected).
    """
    created = ax is None
    if created:
        setup_plotting_style()
        _, ax = plt.subplots(figsize=figsize)

    first_label = first_solvent_label or first_solvent
    second_label = second_solvent_label or second_solvent
    series_colors = series_colors or {}
    series_linestyles = series_linestyles or {}

    f1_u, mean, half = _aggregate_replicates(
        experimental["f1"].to_numpy(), experimental["logS"].to_numpy()
    )
    ax.errorbar(
        f1_u,
        mean,
        yerr=half,
        marker="o",
        linestyle="none",
        color=COLORS["text"],
        markersize=6,
        capsize=3,
        zorder=3,
        label="Experimental",
    )

    for i, (name, frame) in enumerate(prediction_series.items()):
        frame = frame.sort_values("f1")
        style = _LINE_STYLES[i % len(_LINE_STYLES)]
        if name in series_colors:
            style = {**style, "color": series_colors[name]}
        if name in series_linestyles:
            style = {**style, "linestyle": series_linestyles[name]}
        ax.plot(
            frame["f1"].to_numpy(),
            frame["logS"].to_numpy(),
            linewidth=line_width,
            label=name,
            **style,
        )

    label_kwargs = {"fontsize": label_fontsize} if label_fontsize is not None else {}
    ax.set_xlabel(f"Mole fraction of {first_label}", **label_kwargs)
    ax.set_ylabel(r"$\log_{10} S$ [mol/L]", **label_kwargs)
    if show_title:
        ax.set_title(title or f"{first_label} / {second_label}")
    ax.set_xlim(-0.02, 1.02)
    if tick_fontsize is not None:
        ax.tick_params(axis="both", labelsize=tick_fontsize)
    legend_kwargs = {"fontsize": legend_fontsize} if legend_fontsize is not None else {}
    ax.legend(**legend_kwargs)
    ax.grid(True, alpha=0.3)

    if save_path is not None and created:
        ax.figure.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(ax.figure)
        logger.info("Saved %s", save_path)
    return ax


def solute_slug(solute_smiles: str) -> str:
    """A collision-safe subdir name for a solute (short sha1 of its SMILES)."""
    import hashlib

    digest = hashlib.sha1(str(solute_smiles).encode("utf-8")).hexdigest()[:8]
    return f"solute_{digest}"


# Friendly display names for the raw snapshot `source` codes (constants.SOURCES),
# used by write_solute_card's default sources line.
SOURCE_LABELS = {
    "allen": "Allen",
    "bigsol_v2_clean": "BigSolDB v2",
    "etc": "ETC (Lovette)",
    "mixture_sol_db": "MixtureSolDB",
    "proprietary_hte": "Proprietary HTE",
}


def write_solute_card(
    solute_smiles: str,
    sources: list[str],
    save_path: str | Path,
    source_labels: dict[str, str] | None = None,
) -> None:
    """Render a `solute.png` card: the solute's 2D structure + its data sources.

    ``sources`` is the list of raw snapshot `source` codes the solute's binary
    measurements came from (mapped to ``source_labels``, defaulting to
    :data:`SOURCE_LABELS`, friendly names). rdkit is imported lazily so this
    module's import stays light for callers that never render solute cards.
    """
    from rdkit import Chem
    from rdkit.Chem.Draw import MolToImage

    source_labels = source_labels if source_labels is not None else SOURCE_LABELS
    mol = Chem.MolFromSmiles(str(solute_smiles))
    fig, ax = plt.subplots(figsize=(4.0, 4.4))
    if mol is not None:
        ax.imshow(MolToImage(mol, size=(800, 640)))
    else:
        ax.text(0.5, 0.5, "(structure unavailable)", ha="center", va="center")
    ax.axis("off")

    labels = [source_labels.get(s, s) for s in sources]
    source_line = "Sources: " + (", ".join(labels) if labels else "(unknown)")
    ax.set_title(str(solute_smiles), fontsize=9, family="monospace")
    fig.text(0.5, 0.04, source_line, ha="center", va="bottom", fontsize=10, wrap=True)
    fig.subplots_adjust(bottom=0.12, top=0.9)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def render_binary_overlay_panel(
    solute: str,
    system: str,
    grid: pd.DataFrame,
    experimental: pd.DataFrame,
    mixture_points: dict,
    mixture_points_flat: dict,
    pure_points: dict,
    pure_points_flat: dict,
    names: dict,
    output_dir: Path,
    include_models: list[str],
    series_labels: dict[str, str],
    solute_sources: dict,
    carded_dirs: set,
    temperature: float | None = None,
    show_title: bool = True,
    figsize: tuple[float, float] = (8, 5),
    series_colors: dict[str, str] | None = None,
    label_fontsize: float | None = None,
    tick_fontsize: float | None = None,
    legend_fontsize: float | None = None,
    line_width: float = 2.0,
    ax: plt.Axes | None = None,
    save: bool = True,
) -> Path | plt.Axes:
    """Render one (solute, system[, temperature]) binary overlay panel.

    Figure readers use this to assemble data and call
    :func:`plot_binary_predictions` without duplicating the rendering path.
    ``temperature`` is ``None`` for fold/grid CSVs without an
    isotherm column (older snapshots); the panel then falls back to the
    (solute, system)-only replicate maps. ``carded_dirs`` is a caller-owned
    mutable set used to write each solute's structure+sources card at most
    once across repeated calls. ``series_colors`` overrides the cycled
    default color for named series (e.g. a fixed gray for a reference fit
    line), passed straight through to :func:`plot_binary_predictions`.
    ``label_fontsize``/``tick_fontsize``/``legend_fontsize`` are also passed
    straight through (see :func:`plot_binary_predictions`).
    ``ax``, if supplied, draws directly into that axes instead of creating a
    standalone figure (for native multi-panel composition); the solute card
    is still written as a side effect, but no PNG is saved for the panel
    itself unless ``save`` is also True. Returns the axes when ``ax`` is
    supplied (or ``save`` is False), otherwise the saved PNG path.
    """
    from msol.jouyban_acree import curve_solvents

    has_temp = temperature is not None

    # Experimental scatter with every replicate (snapshot), for this isotherm.
    # Fall back to the (solute, system)-only map, then to the pre-pooled CV points.
    if has_temp:
        exp_points = mixture_points.get((solute, system, temperature))
        if exp_points is None or exp_points.empty:
            exp_points = mixture_points_flat.get((solute, system))
    else:
        exp_points = mixture_points.get((solute, system))
    if exp_points is None or exp_points.empty:
        exp = experimental[
            (experimental["solute_smiles"] == solute)
            & (experimental["solvent_system"] == system)
        ]
        exp_points = pd.DataFrame(
            {"f1": exp["f1"].to_numpy(), "logS": exp["logS_true"].to_numpy()}
        )

    # Append the pure single-solvent measurements at this panel's endpoints:
    # pure first solvent -> f1=1, pure second solvent -> f1=0. curve_solvents gives
    # the canonical (alphabetically-first, second) ordering matching the f1 axis.
    first_solvent, second_solvent = curve_solvents(system)
    endpoint_rows = []
    for solvent, f1_val in ((first_solvent, 1.0), (second_solvent, 0.0)):
        if has_temp:
            vals = pure_points.get((solute, solvent, temperature))
            if not vals:
                vals = pure_points_flat.get((solute, solvent))
        else:
            vals = pure_points.get((solute, solvent))
        for logs in vals or []:
            endpoint_rows.append({"f1": f1_val, "logS": logs})
    if endpoint_rows:
        exp_points = pd.concat(
            [exp_points, pd.DataFrame(endpoint_rows)], ignore_index=True
        ).sort_values("f1")

    prediction_series: dict[str, pd.DataFrame] = {}
    for series in include_models:
        mask = (
            (grid["series"] == series)
            & (grid["solute_smiles"] == solute)
            & (grid["solvent_system"] == system)
        )
        if has_temp:
            mask &= grid["temperature_K"] == temperature
        line = grid[mask]
        if line.empty:
            continue
        label = series_labels.get(series, series)
        prediction_series[label] = line[["f1", "logS"]].reset_index(drop=True)

    output_dir = Path(output_dir)
    solute_dir = output_dir / solute_slug(solute)
    solute_dir.mkdir(parents=True, exist_ok=True)
    # One structure+sources card per solute directory (written on first visit).
    if solute_dir not in carded_dirs:
        write_solute_card(
            solute,
            solute_sources.get(solute, []),
            solute_dir / "solute.png",
        )
        carded_dirs.add(solute_dir)
    # SMILES case is chemically meaningful (aromatic vs aliphatic), but the
    # filesystem may be case-insensitive (APFS/HFS+), so e.g. cyclohexane
    # (CC1CCCCC1) and toluene (Cc1ccccc1) would collide and silently overwrite.
    # Append a short case-sensitive hash of the system to keep names distinct.
    import hashlib

    sys_hash = hashlib.sha1(str(system).encode("utf-8")).hexdigest()[:6]
    fname = f"{first_solvent}__{second_solvent}".replace("/", "_")[:80]
    fname += f"__{sys_hash}"
    if has_temp:
        fname += f"__{float(temperature):.0f}K"
    fname += ".png"
    # Title: solvent pair (friendly names) plus the isotherm temperature, e.g.
    # "MeOH / H2O, T = 300 K".
    first_label = names.get(first_solvent, first_solvent)
    second_label = names.get(second_solvent, second_solvent)
    title = f"{first_label} / {second_label}"
    if has_temp:
        title += f", T = {float(temperature):.0f} K"
    save_path = solute_dir / fname
    result_ax = plot_binary_predictions(
        exp_points,
        prediction_series,
        first_solvent=first_solvent,
        second_solvent=second_solvent,
        first_solvent_label=first_label,
        second_solvent_label=second_label,
        title=title,
        ax=ax,
        save_path=save_path if save else None,
        show_title=show_title,
        figsize=figsize,
        series_colors=series_colors,
        label_fontsize=label_fontsize,
        tick_fontsize=tick_fontsize,
        legend_fontsize=legend_fontsize,
        line_width=line_width,
    )
    if ax is not None or not save:
        return result_ax
    return save_path


# Discard color for the preprocessing waterfall (a red not in the branding palette).
_SANKEY_DISCARD_RED = "#d1495b"


def _abbrev_count(n: int) -> str:
    """Abbreviate a row count with a thousands/millions suffix (e.g. 187432 -> 187k)."""
    n = int(n)
    if abs(n) >= 1_000_000:
        return f"{n / 1_000_000:.1f}M".replace(".0M", "M")
    if abs(n) >= 1_000:
        return f"{n / 1_000:.0f}k"
    return str(n)


def _sankey_ribbon(
    x0: float,
    y0: float,
    x1: float,
    y1_top: float,
    y1_bot: float,
) -> MplPath:
    """A ribbon peeling from a kept bar's bottom-right ``(x0, y0)`` to a discard chip.

    The chip's left edge spans ``[y1_bot, y1_top]`` at ``x1``. The ribbon is a
    closed patch built from two horizontal cubic Beziers (top edge from the bar
    down to the chip top, bottom edge back), giving it real thickness so it reads
    as a peeling flow rather than a line.
    """
    cx = 0.5 * (x0 + x1)  # control-point x: pull horizontally out of the bar
    verts = [
        (x0, y0),  # start at bar bottom-right
        (cx, y0),
        (cx, y1_top),
        (x1, y1_top),  # -> chip top-left
        (x1, y1_bot),  # down the chip's left edge
        (cx, y1_bot),
        (cx, y0),
        (x0, y0),  # back to the bar
        (x0, y0),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    return MplPath(verts, codes)


def plot_preprocessing_sankey(
    stages: list[dict],
    save_path=None,
    ax: plt.Axes | None = None,
    title: str | None = "Preprocessing waterfall",
    label_map: dict[str, str] | None = None,
) -> plt.Axes:
    """Horizontal "kept vs discarded" waterfall of the preprocessing pipeline.

    Each stage draws a green *kept* bar (height proportional to the rows remaining
    after that stage), a red ribbon peeling off downward to a small *discarded*
    chip, and a ``-X%`` label. The first (raw input) and any Jouyban-Acree tagging
    stages are drawn in an accent color. ``stages`` is the list produced by
    :func:`msol.preprocess.build_snapshot` -- dicts with ``name``,
    ``kept_count``, ``discarded_count``, ``pct``, and ``kind`` -- and this function
    is a pure consumer of that contract (independently testable with a hand-made
    list).

    Parameters
    ----------
    stages : list[dict]
        Ordered waterfall stages. Stage 0 is the raw input (``discarded_count=0``).
    save_path : str or Path, optional
        If given (and this call created the figure), save a 300-dpi PNG and close.
    ax : plt.Axes, optional
        Draw onto an existing axes instead of creating a figure.
    title : str, optional
        Axes title.
    label_map : dict[str, str], optional
        Maps stage ``name`` -> human label shown under each bar.
    """
    if not stages:
        raise ValueError("plot_preprocessing_sankey requires at least one stage")

    created = ax is None
    if created:
        setup_plotting_style()
        _, ax = plt.subplots(figsize=(16, 8))

    label_map = label_map or {}

    # Split into the main row cascade (kept flow) and the JA curve-fitting funnel,
    # which is a sub-funnel over binary systems only and is drawn on its own lower
    # baseline at its own scale.
    main = [s for s in stages if s.get("kind") != "row_ja"]
    ja = [s for s in stages if s.get("kind") == "row_ja"]

    n0 = main[0]["kept_count"] or 1 if main else 1
    final_main = main[-1]["kept_count"] if main else 0

    bar_width = 0.5
    slot = 1.0
    min_h = 0.01  # floor so tiny counts stay visible

    def _draw_group(group, x0, y_top, denom, blue_last=True):
        """Draw one row of bars + red discard ribbons/chips.

        ``x0`` is the left edge of the first bar (data coords), ``y_top`` the shared
        top the bars hang from, and ``denom`` the count that maps to full bar height
        (the group's own max, so each group is legible at its own scale).
        ``blue_last`` accents the final bar (the snapshot endpoint); set False when
        the last bar is itself a filtering step and should read as "rows kept".
        """

        def h(count: int) -> float:
            return max(min_h, count / (denom or 1))

        for i, stage in enumerate(group):
            x_left = x0 + i * slot
            kept = stage["kept_count"]
            bar_h = h(kept)
            y_bot = y_top - bar_h

            is_endpoint = i == 0 or (blue_last and i == len(group) - 1)
            is_ja = stage.get("kind") == "row_ja"
            bar_color = (
                COLORS["tertiary_1"] if (is_endpoint or is_ja) else COLORS["secondary"]
            )

            ax.add_patch(
                Rectangle(
                    (x_left, y_bot),
                    bar_width,
                    bar_h,
                    facecolor=bar_color,
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=3,
                )
            )

            # Abbreviated kept-count label above the bar.
            ax.text(
                x_left + bar_width / 2,
                y_top + 0.02,
                _abbrev_count(kept),
                ha="center",
                va="bottom",
                fontsize=9,
                color=COLORS["title"],
            )

            # Stage name, rotated vertical: inside the bar (white) when it fits,
            # else just below (gray) so short bars don't overflow. A range stage
            # shows its applied numeric range instead of the generic label.
            label = stage.get("range_label") or label_map.get(
                stage["name"], stage["name"]
            )
            if bar_h > 0.28:
                ax.text(
                    x_left + bar_width / 2,
                    (y_top + y_bot) / 2,
                    label,
                    ha="center",
                    va="center",
                    rotation=90,
                    fontsize=8.5,
                    color="white",
                    fontweight="medium",
                    zorder=4,
                )
            else:
                ax.text(
                    x_left + bar_width / 2,
                    y_bot - 0.03,
                    label,
                    ha="center",
                    va="top",
                    rotation=90,
                    fontsize=8.5,
                    color=COLORS["text"],
                    zorder=4,
                )

            # Red discard ribbon + chip for genuine losses.
            discarded = stage["discarded_count"]
            if discarded > 0:
                chip_h = h(discarded)
                chip_x = x_left + bar_width + 0.32 * slot
                chip_top = y_bot - 0.06
                chip_bot = chip_top - chip_h
                ribbon = _sankey_ribbon(
                    x_left + bar_width, y_bot, chip_x, chip_top, chip_bot
                )
                ax.add_patch(
                    PathPatch(
                        ribbon,
                        facecolor=_SANKEY_DISCARD_RED,
                        edgecolor="none",
                        alpha=0.55,
                        zorder=1,
                    )
                )
                chip_w = 0.12
                ax.add_patch(
                    Rectangle(
                        (chip_x, chip_bot),
                        chip_w,
                        chip_h,
                        facecolor=_SANKEY_DISCARD_RED,
                        edgecolor="white",
                        linewidth=0.5,
                        zorder=2,
                    )
                )
                discard_label = stage.get("discard_label")
                chip_text = _abbrev_count(discarded)
                if discard_label:
                    chip_text = f"{chip_text}\n{discard_label}"
                ax.text(
                    chip_x + chip_w / 2,
                    chip_bot - 0.02,
                    chip_text,
                    ha="center",
                    va="top",
                    fontsize=8,
                    color=_SANKEY_DISCARD_RED,
                )

    # --- Main flow (all rows, single + binary) at the top ---------------------
    # With a JA sub-funnel the last main bar is the snapshot endpoint (accent it);
    # without one, the last main bar is the shape filter and should read as kept.
    y_top_main = 1.0
    _draw_group(main, 0.0, y_top_main, n0, blue_last=bool(ja))

    # --- JA curve-fitting sub-funnel (binary systems only), lower baseline ----
    y_top_ja = -0.55
    if ja:
        ja_denom = ja[0]["kept_count"] or 1  # binary_rows = funnel entry
        # Tuck the funnel under the tail of the main flow (a few slots left of the
        # final bar) so it isn't crammed against the right edge; the kept branch
        # then sweeps down from the final main bar into it.
        ja_x0 = max(0.0, (len(main) - len(ja) - 2)) * slot
        _draw_group(ja, ja_x0, y_top_ja, ja_denom)

        # Kept branch: single-solvent rows peel off the last main bar down to the
        # funnel entry (accent color, NOT red) — they are kept for the direct model.
        entry = ja[0]
        branch_count = entry.get("branch_count", 0)
        last_main_x = (len(main) - 1) * slot + bar_width
        last_main_ybot = y_top_main - max(min_h, final_main / n0)
        entry_top = y_top_ja
        entry_bot = y_top_ja - max(min_h, entry["kept_count"] / (ja_denom or 1))
        branch = _sankey_ribbon(
            last_main_x, last_main_ybot, ja_x0, entry_top, entry_bot
        )
        ax.add_patch(
            PathPatch(
                branch,
                facecolor=COLORS["tertiary_1"],
                edgecolor="none",
                alpha=0.35,
                zorder=1,
            )
        )
        if branch_count:
            ax.text(
                (last_main_x + ja_x0) / 2,
                (last_main_ybot + entry_top) / 2 + 0.03,
                f"{_abbrev_count(branch_count)} "
                f"{entry.get('branch_label', 'single-solvent (kept)')}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=COLORS["tertiary_1"],
            )

        # Sub-funnel caption + divider. The funnel is either the JA concave-fit
        # cascade or the fit-free "above lower endpoint" shape filter.
        is_shape = any(s["name"] == "shape_kept_rows" for s in ja)
        caption = (
            "Shape filter: intermediate solubility >= lower endpoint (binary only)"
            if is_shape
            else "JA curve-fitting funnel (binary systems only)"
        )
        ax.text(
            ja_x0,
            y_top_ja + 0.14,
            caption,
            ha="left",
            va="bottom",
            fontsize=9,
            color=COLORS["subtitle"],
        )

    # Pad the right edge so the final bar's label isn't clipped; when there is no
    # JA sub-funnel the layout is a single row, so tighten the vertical extent.
    ax.set_xlim(-0.3, len(stages) * slot + 0.5)
    ax.set_ylim(-1.6 if ja else -0.15, 1.18)
    ax.axis("off")
    if title:
        # Fold the raw->final summary into the title (avoids overlapping the
        # kept-count labels sitting just above the first bar).
        if ja:
            snapshot_n = main[-1]["kept_count"]
            tail = f"{_abbrev_count(ja[-1]['kept_count'])} clean-curve rows"
        else:
            # The last main bar is itself the curve filter, so the snapshot count
            # is the stage just before it.
            snapshot_n = main[-2]["kept_count"] if len(main) > 1 else final_main
            tail = f"{_abbrev_count(final_main)} kept rows"
        ax.set_title(
            f"{title}  ({_abbrev_count(n0)} raw rows -> "
            f"{_abbrev_count(snapshot_n)} snapshot rows -> {tail})",
            loc="left",
        )

    legend_handles = [
        Patch(facecolor=COLORS["secondary"], label="rows kept"),
        Patch(facecolor=_SANKEY_DISCARD_RED, alpha=0.55, label="rows discarded"),
        Patch(
            facecolor=COLORS["tertiary_1"],
            label="start / JA funnel" if ja else "start",
        ),
    ]
    if ja:
        legend_handles.append(
            Patch(
                facecolor=COLORS["tertiary_1"],
                alpha=0.35,
                label="single-solvent (kept)",
            )
        )
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=len(legend_handles),
        frameon=True,
    )

    if save_path is not None and created:
        ax.figure.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(ax.figure)
        logger.info("Saved %s", save_path)
    return ax


def draw_metric_bar_panels(
    axes: list[plt.Axes],
    summary: pd.DataFrame,
    models: list[str],
    metric_keys: list[str],
    metric_labels: list[str],
    palette: list[str] | None = None,
    multi_comparison: pd.DataFrame | None = None,
    value_fmt: str = "{:.3f}",
    xlabel_fontsize: float | None = None,
    bar_height: float = 0.65,
    outside_value_threshold: float = 0.0,
) -> None:
    """Draw one horizontal-bar metric panel per axis (one bar per model).

    The per-axis body of :func:`plot_grouped_metric_panels`, factored out so
    a caller that already owns a shared figure/``GridSpec`` (e.g. a native
    multi-panel paper figure composing every panel as real subplots instead
    of pre-rendered/imshow-ed PNGs) can draw these bar panels directly onto
    its own axes, with full control over row alignment/spacing. See
    :func:`plot_grouped_metric_panels` for parameter docs (identical here,
    minus the figure-level concerns -- title, footnote, "better" arrows,
    ``tight_layout``, saving -- which callers handle themselves; see
    ``bar_height`` (default 0.65, matching bars 1 unit apart) sets each bar's
    thickness relative to that 1-unit spacing -- raise it (e.g. 0.85) to
    tighten the whitespace gap between adjacent bars.
    :func:`draw_better_arrows` for the arrows).
    """
    if palette is None:
        palette = COLOR_CYCLE
    color_by_model = {m: palette[i % len(palette)] for i, m in enumerate(models)}
    lookup = {(r["model"], r["metric"]): r for _, r in summary.iterrows()}

    n_models = len(models)
    # Reverse so `models[0]` renders at the top of the shared y-axis.
    y = np.arange(n_models)[::-1]

    for j, (metric, label) in enumerate(zip(metric_keys, metric_labels)):
        ax = axes[j]
        mc_metric = (
            multi_comparison[multi_comparison["metric"] == metric]
            if multi_comparison is not None
            else None
        )
        mc_lookup = (
            {r["model"]: r for _, r in mc_metric.iterrows()}
            if mc_metric is not None
            else {}
        )

        means, errs, letters = [], [], []
        for model in models:
            row = lookup.get((model, metric))
            mean = row["mean"] if row is not None else float("nan")
            mc_row = mc_lookup.get(model)
            if mc_row is not None and np.isfinite(mc_row["simultaneous_half_width"]):
                err = mc_row["simultaneous_half_width"]
            elif row is not None and np.isfinite(row["ci_half_width"]):
                err = row["ci_half_width"]
            else:
                err = 0.0
            means.append(mean)
            errs.append(err)
            letters.append(mc_row["letters"] if mc_row is not None else "")

        ax.barh(
            y,
            means,
            xerr=errs,
            height=bar_height,
            capsize=3,
            color=[color_by_model[m] for m in models],
            edgecolor=COLORS["axes"],
            linewidth=0.5,
        )

        finite_means = [m for m in means if np.isfinite(m)]
        x_max = max(finite_means, default=1.0)
        x_min = min([0.0, *[m for m in finite_means if m < 0]])
        span = max(x_max - x_min, 1e-6)
        for yi, mean, err in zip(y, means, errs):
            if not np.isfinite(mean):
                continue
            outside = abs(mean) < outside_value_threshold * span
            bar_end = mean + (err if np.isfinite(err) else 0.0)
            ax.text(
                bar_end + 0.02 * span if outside else mean / 2,
                yi,
                value_fmt.format(mean),
                ha="left" if outside else "center",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="black" if outside else "white",
            )

        x_lim_right = x_max + 0.06 * span
        if any(letters):
            for yi, mean, err, letter in zip(y, means, errs, letters):
                if not letter or not np.isfinite(mean):
                    continue
                bar_end = mean + (err if np.isfinite(err) else 0.0)
                outside = abs(mean) < outside_value_threshold * span
                ax.text(
                    bar_end + (0.20 if outside else 0.02) * span,
                    yi,
                    letter,
                    ha="left",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    color=COLORS["subtitle"],
                )
            x_lim_right = x_max + 0.16 * span

        ax.set_xlim(x_min - 0.05 * span, x_lim_right)
        ax.set_xlabel(label, fontsize=xlabel_fontsize, labelpad=14)
        ax.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if j == 0:
            ax.set_yticks(y)
            ax.set_yticklabels(models)
            ax.tick_params(axis="y", length=0)
        else:
            ax.tick_params(axis="y", left=False)


def draw_better_arrows(
    fig: plt.Figure,
    axes: list[plt.Axes],
    higher_is_better: list[bool],
    xlabel_fontsize: float | None = None,
    arrow_gap: float = 0.26,
    label_gap: float = 0.03,
    relative_to: str = "axes",
) -> None:
    """Draw a small "better" direction arrow + label below each axis's x-label.

    Must be called *after* ``fig.tight_layout()`` (or any other layout pass
    that finalizes each axis's position) -- these arrows are drawn as
    figure-level artists in figure-fraction coordinates derived from each
    axis's final ``get_position()``, since drawing them in axes-fraction
    coordinates before layout confuses ``tight_layout``'s bbox calculation
    and collapses the subplot spacing (overlapping the arrow with the
    x-label above it). See :func:`plot_grouped_metric_panels`. ``arrow_gap``
    is the vertical offset below the reference point (in figure-fraction
    units; default tuned for a standalone bar-chart figure whose row-0 panel
    occupies the whole figure height; a caller embedding this panel as one
    row of a taller multi-row figure -- e.g. a native multi-panel paper
    figure -- should pass a smaller value scaled to that row's actual
    figure-fraction height so the arrow sits just below the x-label instead
    of overlapping the next row). ``label_gap`` is the vertical offset
    between the arrow itself and its "higher/lower is better" caption below
    it (also figure-fraction units, independent of ``arrow_gap`` so the two
    can be tuned separately -- e.g. a small ``label_gap`` keeps the arrow and
    its caption tightly stacked even when ``arrow_gap`` is large). By default
    (``relative_to="axes"``) the reference point is each axis's bottom edge
    (``pos.y0``); pass ``relative_to="xlabel"`` to instead measure each
    axis's actual rendered x-label bottom edge (requires ``fig.canvas.draw()``
    first) so the arrow always clears the label text regardless of how far
    the label sits below the axis (e.g. when the axis itself has been
    shrunk to make room for a footer, moving the label's absolute position
    without changing its distance from the axis).
    """
    arrow_fontsize = (xlabel_fontsize or 12) * 0.7
    if relative_to == "xlabel":
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        # Different label strings can have different descenders (e.g.
        # "accuracy"'s "y" vs "RMSE"'s flat baseline), which shifts each
        # label's own bbox.y0 independently and would otherwise misalign the
        # arrow row across panels; use one shared reference (the lowest of
        # the per-axis label bottoms) so every arrow sits on the same line.
        ref_ys = [
            fig.transFigure.inverted().transform(
                (0, ax.xaxis.label.get_window_extent(renderer).y0)
            )[1]
            for ax in axes
        ]
        shared_ref_y = min(ref_ys)
    for j, ax in enumerate(axes):
        hib = higher_is_better[j]
        pos = ax.get_position()
        xc = (pos.x0 + pos.x1) / 2
        dx = 0.06 * (pos.x1 - pos.x0)
        xl, xr = (xc - dx, xc + dx) if hib else (xc + dx, xc - dx)
        ref_y = shared_ref_y if relative_to == "xlabel" else pos.y0
        arrow_y = ref_y - arrow_gap
        fig.add_artist(
            FancyArrowPatch(
                (xl, arrow_y),
                (xr, arrow_y),
                transform=fig.transFigure,
                arrowstyle="-|>",
                color=COLORS["axes"],
                linewidth=1.1,
                mutation_scale=10,
            )
        )
        fig.text(
            xc,
            arrow_y - label_gap,
            "higher is better" if hib else "lower is better",
            ha="center",
            va="top",
            fontsize=arrow_fontsize,
            color=COLORS["text"],
            fontweight="light",
        )


def plot_grouped_metric_panels(
    summary: pd.DataFrame,
    models: list[str],
    metric_keys: list[str],
    metric_labels: list[str],
    output_path,
    palette: list[str] | None = None,
    title: str | None = None,
    multi_comparison: pd.DataFrame | None = None,
    value_fmt: str = "{:.3f}",
    show_footnote: bool = True,
    xlabel_fontsize: float | None = None,
    higher_is_better: list[bool] | None = None,
    panel_width: float = 3.4,
) -> None:
    """Multi-panel horizontal bar chart: one panel per metric, one bar per model.

    Mirrors the common "one row per model x one column per metric" comparison
    figure (models share a y-axis across panels; each panel's x-axis is a
    single metric, with a 95% CI errorbar and an inline value label per bar),
    as opposed to the previous single grouped vertical-bar chart.

    ``summary`` is a long frame with columns ``model``, ``metric``, ``mean``,
    ``ci_half_width`` (as produced by each comparison script's own
    ``summarize``). ``multi_comparison`` is an optional long frame with
    columns ``metric``, ``model``, ``simultaneous_half_width``, ``letters``
    (as produced by :func:`msol.metrics.tukey_multiple_comparison`, run once
    per metric across *all* models jointly rather than one test per adjacent
    pair): when given, it overrides each bar's errorbar with Tukey's
    family-wise-corrected simultaneous CI half-width and annotates a compact
    letter display (models sharing a letter are not significantly different)
    to the right of each bar. ``show_footnote=False`` omits the "Tukey HSD
    multiple comparison..." caption text (e.g. when a caller states this in
    its own figure caption instead, as in ``paper/figures/figure1.py``).
    ``xlabel_fontsize`` overrides each panel's x-axis label font size
    (defaults to ``None``, which falls back to rcParams ``axes.labelsize``);
    useful for shrinking labels to match a sibling panel composited at a
    different width, as in ``paper/figures/figure1.py``.
    ``higher_is_better`` is an optional list (one bool per entry in
    ``metric_keys``) that draws a small "Better" arrow below each panel's
    x-axis label, pointing right when that metric's higher values are better
    and left when lower is better (e.g. log RMSE); omitted (``None``, the
    default) draws no arrow.
    ``panel_width`` scales each metric panel's width (default 3.4in per
    metric, matching the previous hardcoded figure width); widen it to make
    the whole chart's aspect ratio match a wider composited row (e.g. to fill
    a GridSpec row's full width without stretching/distorting the rendered
    PNG, as in ``paper/figures/figure1.py``).

    This is a thin wrapper around :func:`draw_metric_bar_panels` (the per-axis
    drawing) + :func:`draw_better_arrows` (the "better" arrows) that also
    owns the figure itself (creation, title/footnote, ``tight_layout``,
    saving); a caller that wants these bar panels as real subplots inside its
    own shared figure/``GridSpec`` (e.g. a native multi-panel paper figure)
    should call those two functions directly instead.
    """
    setup_plotting_style()
    n_models = len(models)
    n_metrics = len(metric_keys)
    fig, axes = plt.subplots(
        1,
        n_metrics,
        figsize=(panel_width * n_metrics, 0.55 * n_models + 1.8),
        sharey=True,
    )
    axes = np.atleast_1d(axes)

    draw_metric_bar_panels(
        axes,
        summary,
        models,
        metric_keys,
        metric_labels,
        palette=palette,
        multi_comparison=multi_comparison,
        value_fmt=value_fmt,
        xlabel_fontsize=xlabel_fontsize,
    )

    if title:
        fig.suptitle(title, y=1.02)
    if multi_comparison is not None and show_footnote:
        fig.text(
            0.5,
            -0.02,
            "Tukey HSD multiple comparison (family-wise \u03b1=0.05); "
            "models sharing a letter are not significantly different.",
            ha="center",
            va="top",
            fontsize=9,
            color=COLORS["subtitle"],
        )
    fig.tight_layout()

    if higher_is_better is not None:
        draw_better_arrows(fig, axes, higher_is_better, xlabel_fontsize=xlabel_fontsize)

    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", output_path)
