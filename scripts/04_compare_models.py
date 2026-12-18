"""Compare mixture-solubility models over the zero-shot 5x5 cross-validation.

Pure reader: no model is trained or queried here. The per-fold predictions were
already written by the upstream producers and this script only loads their CSVs,
recomputes per-fold metrics, and renders the comparison figure.

Four models are compared on the *same* held-out test solutes of each fold:

1. **MSol** -- AutoGluon regresses the Jouyban-Acree interaction parameters and
   reconstructs the curve (per-fold predictions from ``01``'s
   ``msol_cv_predictions.csv``), using its tuned ``"autogluon"`` endpoint source.
2. **MSol (FC endpoints)** -- the *same* per-fold MSol J-models (no retraining),
   but reconstructed from Fusion-Cycle's pure-solvent endpoint predictions
   instead of AutoGluon's (``13``'s ``msol_fc_endpoint_cv_predictions.csv``) --
   an endpoint-source ablation.
3. **AutoGluon-Direct** -- AutoGluon regresses ``log10(mol/L)`` directly
   (``02``'s ``direct_cv_predictions.csv``, same 25 folds / test solutes).
4. **Fusion Cycle** -- the external Fusion-Cycle thermodynamic MPNN
   (``03``'s ``fusion_cycle_cv_predictions.csv``). Fold-independent: it carries no
   ``seed`` / ``fold`` columns, so its per-fold test set is reconstructed by
   selecting the solutes present in each fold's MSol rows.

For each of the 25 ``(seed, fold)`` CV partitions and each model, all test points
are pooled and per-isotherm synergy labels are built by
``msol.paper_workflow.evaluation.zero_shot_fold_metrics``. Both tracks use sampled
composition extremes and the same strict 0.06-log10 threshold. Numerical
exports retain labelable-isotherm and point counts.

The bar chart shows, per metric panel, one horizontal bar per model = the
mean across the (up to 25) fold values. Error bars and significance are a
single joint **Tukey HSD multiple-comparison test per metric** across all
models at once (:func:`msol.metrics.tukey_multiple_comparison`) rather than a
battery of pairwise tests: the errorbar is Tukey's family-wise-corrected
simultaneous CI half-width, and a compact letter display is annotated next to
each bar (models sharing a letter are not significantly different at
``alpha=0.05``).

Outputs (under data/08_reporting/ja_model_comparison/):
    - ``metrics.csv`` -- one CSV with ``view`` and ``cohort`` columns:
    ``view="per_fold"`` rows carry ``(model, seed, fold, spearman, rmse_log,
    rmse_g_l, synergy_balanced_accuracy)`` and ``view="summary"`` rows carry, per
      (model, metric), the mean and CI half-width in ``mean`` / ``ci_half_width``
      columns. ``cohort="all"`` covers every test solute; ``cohort="proprietary_hte"``
      re-scores the same 25 folds restricted to just the ``proprietary_hte``
      solutes (forced test-only every fold, so it's a like-for-like slice of the
      same CV run, not a separate split).
    - ``comparison_bars_{binary,pure,all}.png``.
    - ``parity_msol.png`` / ``parity_fusion_cycle.png`` -- pooled zero-shot
      CV-test parity plots (true vs. predicted log10 solubility, binary curves
      only), one per model, for side-by-side model-vs-model comparison (as
      opposed to ``01``'s ``parity.png``, which compares training curves to
      CV-test curves for MSol alone).

``--models`` restricts which models are PLOTTED in the bar charts (subset of
MODEL_ORDER, e.g. ``--models MSol AutoGluon-Direct "Fusion Cycle"`` to drop the
"MSol (FC endpoints)" ablation); the CSV always keeps all four and the Tukey
HSD test is re-run over just the selected subset. ``--output-suffix`` (e.g.
``_figure1``) inserts a suffix before ``.png`` in the comparison_bars_*
filenames so a ``--models``/``--metrics`` subset doesn't overwrite the
canonical full chart. ``--no-titles`` omits the composed titles from the bar
chart and parity PNGs and lets the parity panels use a non-1:1 aspect ratio,
for regenerating panels consumed by ``paper/figures/figure1.py`` (which draws
its own (a)/(c) labels).

Run from the repo root (after scripts 01, 02, 03, 13):
    uv run python scripts/04_compare_models.py
"""

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from dotenv import load_dotenv

from msol.constants import (
    MODEL_OUTPUT_DIR,
    REPORTING_DIR,
    SNAPSHOT_PATH,
    SOLUTE_COLUMN,
    TEST_ONLY_SOURCE,
)
from msol.metrics import (
    mean_ci,
    tukey_multiple_comparison,
)
from msol.paper_workflow.evaluation import (
    COUNT_KEYS,
    align_prediction_points,
    load_publication_manifest,
    publication_cohorts,
    publication_path,
    source_metric_reports,
    zero_shot_fold_metrics,
)
from msol.pipeline import load_binary_fold, test_only_solute_set
from msol.plots import (
    COLORS,
    create_parity_comparison_plot,
    create_parity_plot,
    plot_grouped_metric_panels,
)

load_dotenv()
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# --- Configuration -----------------------------------------------------------
MODEL_ORDER = ["MSol", "MSol (FC endpoints)", "Fusion Cycle", "AutoGluon-Direct"]
METRIC_KEYS = [
    "spearman",
    "spearman_per_solute",
    "pearson_per_solute",
    "rmse_log",
    "rmse_g_l",
    "synergy_balanced_accuracy",
]
METRIC_LABELS = [
    "Spearman rho (pooled)",
    "Spearman rho (per-solute)",
    "Pearson r (per-solute)",
    r"$\log_{10}$ RMSE",
    "RMSE (g/L)",
    "Balanced synergy accuracy",
]
# Whether a higher value is better, per metric -- drives both the Tukey letter
# ranking (best model = 'a') and the bar ordering within each panel (best on
# top) in plot_grouped_metric_panels/plot_comparison_bars. Only rmse_log is
# "lower is better"; every other metric here is "higher is better".
METRIC_HIGHER_IS_BETTER = {
    "spearman": True,
    "spearman_per_solute": True,
    "pearson_per_solute": True,
    "rmse_log": False,
    "rmse_g_l": False,
    "synergy_balanced_accuracy": True,
}

MSOL_PATH = MODEL_OUTPUT_DIR / "msol_cv_predictions.csv"
MSOL_FC_PATH = MODEL_OUTPUT_DIR / "msol_fc_endpoint_cv_predictions.csv"
DIRECT_PATH = MODEL_OUTPUT_DIR / "direct_cv_predictions.csv"
FUSION_CYCLE_PATH = MODEL_OUTPUT_DIR / "fusion_cycle_cv_predictions.csv"

OUTPUT_DIR = REPORTING_DIR / "ja_model_comparison"


def _load_predictions(
    msol_path=MSOL_PATH,
    msol_fc_path=MSOL_FC_PATH,
    direct_path=DIRECT_PATH,
    fusion_cycle_path=FUSION_CYCLE_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the four CV prediction CSVs; raise if any producer output is missing."""
    for path, producer in (
        (msol_path, "scripts/01_train_msol.py"),
        (msol_fc_path, "scripts/03_predict_fusion_cycle.py"),
        (direct_path, "scripts/02_train_direct.py"),
        (fusion_cycle_path, "scripts/03_predict_fusion_cycle.py"),
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run {producer} first to generate the CV "
                "predictions this comparison reads."
            )
    return (
        pd.read_csv(msol_path),
        pd.read_csv(msol_fc_path),
        pd.read_csv(direct_path),
        pd.read_csv(fusion_cycle_path),
    )


def _proprietary_hte_solutes() -> set:
    """Solute SMILES for the ``proprietary_hte`` source.

    These solutes are forced test-only in every CV fold (see ``01``'s
    ``test_only_solute_set``), so they appear as held-out test rows in all 25
    folds and can be sliced out of the CV prediction CSVs for their own cohort
    view without re-running anything.
    """
    binary = load_binary_fold()
    solutes = test_only_solute_set(binary, source=TEST_ONLY_SOURCE)
    logger.info("Found %d %s solutes.", len(solutes), TEST_ONLY_SOURCE)
    return solutes


def build_per_fold_metrics(msol, msol_fc, direct, fusion_cycle) -> pd.DataFrame:
    """Score validated physical points; FC expands onto exact held-out cells."""
    frames = {
        "MSol": msol,
        "MSol (FC endpoints)": msol_fc,
        "AutoGluon-Direct": direct,
        "Fusion Cycle": fusion_cycle,
    }
    frames = {
        name: frame
        for name, frame in frames.items()
        if frame is not None and not frame.empty
    }
    if not frames or msol.empty:
        return pd.DataFrame(
            columns=["model", "measurement_type", "seed", "fold"]
            + METRIC_KEYS
            + COUNT_KEYS
        )
    if all("mf1" in frame for frame in frames.values()):
        frames, _ = align_prediction_points(frames, msol)
    else:
        # Legacy exports lack physical provenance; exact active keys still
        # prevent membership-only expansion of FC into unrelated temperatures.
        keys = ["solute_smiles", "solvent_system", "temperature_K", "f1"]
        fc = frames.get("Fusion Cycle")
        if fc is not None and not {"seed", "fold"}.issubset(fc):
            frames["Fusion Cycle"] = msol[["seed", "fold"] + keys].merge(
                fc, on=keys, validate="many_to_one"
            )
    rows = []
    for model, frame in frames.items():
        for (seed, fold), group in frame.groupby(["seed", "fold"], sort=False):
            for mt in ("binary", "pure", "all"):
                metric = zero_shot_fold_metrics(group, mt)
                if metric["n_points"]:
                    rows.append(
                        {
                            "model": model,
                            "measurement_type": mt,
                            "seed": int(seed),
                            "fold": int(fold),
                            **metric,
                        }
                    )
    return pd.DataFrame(rows)


def _fold_series(
    per_fold: pd.DataFrame, model: str, metric: str, mt: str = "binary"
) -> pd.Series:
    """Metric values for one model + measurement_type, indexed by ``(seed, fold)``."""
    sub = per_fold[(per_fold["model"] == model) & (per_fold["measurement_type"] == mt)]
    return sub.set_index(["seed", "fold"])[metric]


def summarize(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Per (model, measurement_type, metric) mean and 95% CI half-width."""
    rows = []
    for mt in per_fold["measurement_type"].unique():
        pf = per_fold[per_fold["measurement_type"] == mt]
        for model in MODEL_ORDER:
            for metric in METRIC_KEYS:
                values = _fold_series(pf, model, metric, mt).to_numpy(dtype=float)
                mean, half = mean_ci(values)
                rows.append(
                    {
                        "model": model,
                        "measurement_type": mt,
                        "metric": metric,
                        "mean": mean,
                        "ci_half_width": half,
                    }
                )
    return pd.DataFrame(rows)


def _multi_comparison_frame(
    per_fold: pd.DataFrame, models: list[str], metric_keys: list[str], mt_filter: str
) -> pd.DataFrame:
    """Per-metric Tukey HSD multiple comparison across all ``models`` at once."""
    rows = []
    for metric in metric_keys:
        values_by_model = {
            model: _fold_series(per_fold, model, metric, mt_filter).to_numpy(
                dtype=float
            )
            for model in models
        }
        mc = tukey_multiple_comparison(
            values_by_model, higher_is_better=METRIC_HIGHER_IS_BETTER[metric]
        )
        for _, row in mc.iterrows():
            logger.info(
                "Tukey HSD [%s] %-20s half_width=%.4g letters=%s",
                metric,
                row["model"],
                row["simultaneous_half_width"],
                row["letters"],
            )
        mc = mc.copy()
        mc.insert(0, "metric", metric)
        if not mc.empty:
            rows.append(mc)
    return (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(
            columns=["metric", "model", "simultaneous_half_width", "letters"]
        )
    )


def plot_comparison_bars(
    summary: pd.DataFrame,
    per_fold: pd.DataFrame,
    output_path,
    metric_keys=None,
    mt_filter: str = "binary",
    title_prefix: str = "Zero-shot 5x5 CV",
    models: list[str] | None = None,
    show_title: bool = True,
    show_footnote: bool = True,
    xlabel_fontsize: float | None = None,
    panel_width: float = 3.4,
) -> None:
    """Multi-panel horizontal bar chart: one panel per metric, one bar per model.

    ``metric_keys`` selects which metrics to plot (subset of ``METRIC_KEYS``);
    defaults to all of them. ``mt_filter`` controls which measurement_type rows
    are used (``"binary"``, ``"pure"``, or ``"all"``). ``title_prefix`` lets
    callers distinguish cohort-restricted charts (e.g. ``proprietary_hte``)
    from the full-CV chart. ``models`` selects which models to plot (subset of
    ``MODEL_ORDER``, in that order); defaults to every model present in the
    summary. The Tukey HSD multiple-comparison test is re-run over just this
    subset, so restricting ``models`` changes the family-wise correction too.
    ``show_title=False`` omits the composed suptitle (e.g. for a caller that
    supplies its own panel label/caption, as in ``paper/figures/figure1.py``).
    ``show_footnote=False`` omits the "Tukey HSD multiple comparison..."
    caption text (e.g. when the caller states this in its own figure caption).
    ``xlabel_fontsize`` overrides each panel's x-axis label font size (see
    ``plot_grouped_metric_panels``). Each panel also draws a small "better"
    arrow below its x-axis label, direction sourced from
    ``METRIC_HIGHER_IS_BETTER`` for the plotted ``metric_keys``.
    ``panel_width`` scales each metric panel's width (see
    ``plot_grouped_metric_panels``).
    """
    if metric_keys is None:
        metric_keys = METRIC_KEYS
    label_by_key = dict(zip(METRIC_KEYS, METRIC_LABELS))
    metric_labels = [label_by_key[k] for k in metric_keys]
    mt_summary = summary[summary["measurement_type"] == mt_filter]
    model_order = models if models is not None else MODEL_ORDER
    models = [m for m in model_order if m in mt_summary["model"].unique()]
    palette = [
        COLORS["primary"],
        COLORS["tertiary_4"],
        COLORS["tertiary_1"],
        COLORS["tertiary_3"],
    ]
    multi_comparison = _multi_comparison_frame(per_fold, models, metric_keys, mt_filter)
    higher_is_better = [METRIC_HIGHER_IS_BETTER[k] for k in metric_keys]
    title_suffix = {
        "binary": "binary curves",
        "pure": "pure solvents",
        "all": "binary + pure",
    }.get(mt_filter, "")
    plot_grouped_metric_panels(
        mt_summary,
        models,
        metric_keys,
        metric_labels,
        output_path,
        palette=palette,
        title=(
            f"{title_prefix}: {' vs '.join(models)} ({title_suffix})"
            if show_title
            else None
        ),
        multi_comparison=multi_comparison,
        show_footnote=show_footnote,
        xlabel_fontsize=xlabel_fontsize,
        higher_is_better=higher_is_better,
        panel_width=panel_width,
    )


def _emit_model_parity(
    msol: pd.DataFrame,
    fusion_cycle: pd.DataFrame,
    show_title: bool = True,
    equal_aspect: bool = True,
    show_metrics: bool = True,
    output_suffix: str = "",
    combined_figsize: tuple[float, float] | None = None,
    parity_fontsize_scale: float = 1.0,
) -> None:
    """Pooled zero-shot CV-test parity plots (true vs. predicted) for MSol and Fusion Cycle.

    Unlike the train-vs-test parity in ``01`` (which compares training curves to
    held-out CV-test curves), this is a model-vs-model comparison: both panels
    plot the *same* metric (true vs. predicted log10 solubility) over the pooled
    binary CV-test points, one for MSol and one for Fusion Cycle, so the two can
    be placed side by side. Written as ``parity_msol{output_suffix}.png`` /
    ``parity_fusion_cycle{output_suffix}.png``. ``show_title=False``/
    ``equal_aspect=False`` are used by the paper figure layout script, which
    supplies its own panel label and needs the panel to fit an arbitrary
    (non-1:1) box. ``show_metrics=False`` omits the R2/Spearman/RMSE text box --
    used by the paper figure layout script since these are pooled-scatter
    metrics (all 25 folds' points combined) sitting next to panel (a)'s
    mean-of-25-folds bar chart; showing both risks reading as two conflicting
    numbers for "the same" metric. When ``combined_figsize`` is given, also
    writes a single combined ``parity_comparison{output_suffix}.png`` with both
    models side by side sharing one x/y axis range (see
    :func:`msol.plots.create_parity_comparison_plot`) -- used by the paper
    figure layout script in place of the two separate PNGs, so panel (c) reads
    as one directly-comparable pair rather than two independent plots.
    ``parity_fontsize_scale`` scales the combined plot's label/title/tick font
    sizes (multiplies :func:`msol.plots.create_parity_comparison_plot`'s
    defaults of 16/18/12) -- used by paper/figures/figure1.py to shrink panel
    (c)'s text to match the rest of the middle row.
    """
    combined_series = []
    for df, name, color, fname in (
        (msol, "MSol", COLORS["primary"], f"parity_msol{output_suffix}.png"),
        (
            fusion_cycle,
            "Fusion Cycle",
            COLORS["tertiary_1"],
            f"parity_fusion_cycle{output_suffix}.png",
        ),
    ):
        rows = (
            df[df["measurement_type"] == "binary"] if "measurement_type" in df else df
        )
        if rows.empty:
            logger.warning("No binary rows for %s; skipping parity plot.", name)
            continue
        y_true = rows["logS_true"].to_numpy(dtype=float)
        y_pred = rows["logS_pred"].to_numpy(dtype=float)
        ax = create_parity_plot(
            y_true,
            y_pred,
            title=f"{name} zero-shot CV-test parity ({len(rows)} points)"
            if show_title
            else "",
            color=color,
            label=r"$\log_{10}$ solubility (mol/L)",
            equal_aspect=equal_aspect,
            show_metrics=show_metrics,
        )
        save_path = OUTPUT_DIR / fname
        ax.figure.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(ax.figure)
        logger.info("Saved %s", save_path)
        combined_series.append(
            {
                "y_true": y_true,
                "y_pred": y_pred,
                "color": color,
                # Always a short model-name title on the combined panel (even
                # when show_title=False suppresses the verbose per-model
                # title above), since with two side-by-side scatters in one
                # image, color alone is a weaker cue than in the standalone
                # single-model PNGs.
                "title": name,
            }
        )

    if combined_figsize is not None and combined_series:
        fig = create_parity_comparison_plot(
            combined_series,
            label=r"$\log_{10}$ solubility (mol/L)",
            show_metrics=show_metrics,
            figsize=combined_figsize,
            label_fontsize=16 * parity_fontsize_scale,
            title_fontsize=18 * parity_fontsize_scale,
            tick_fontsize=12 * parity_fontsize_scale,
        )
        combined_path = OUTPUT_DIR / f"parity_comparison{output_suffix}.png"
        fig.savefig(combined_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved %s", combined_path)


def _cohort_comparison(frames, snapshot, output, args, selected):
    """Score held-out binary points by source cohort, as in the paper's reports."""
    frames = {
        name: frame.loc[
            frame.get("measurement_type", pd.Series("binary", index=frame.index)).eq(
                "binary"
            )
        ].copy()
        for name, frame in frames.items()
    }
    if "MSol" not in frames:
        raise ValueError(
            "Publication comparison requires MSol as the held-out point reference."
        )
    aligned, coverage = align_prediction_points(frames, frames["MSol"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cohorts = publication_cohorts(load_binary_fold(snapshot_path=snapshot))
    units, numbers, counts = source_metric_reports(aligned, cohorts, "zero_shot")
    units.to_csv(output / "per_cell_source_metrics.csv", index=False)
    numbers.to_csv(output / "performance_numbers.csv", index=False)
    counts.to_csv(output / "coverage.csv", index=False)
    coverage.to_csv(output / "point_matching_coverage.csv", index=False)
    per_fold = build_per_fold_metrics(
        aligned["MSol"],
        aligned.get("MSol (FC endpoints)"),
        aligned.get("AutoGluon-Direct"),
        aligned.get("Fusion Cycle"),
    )
    summary = summarize(per_fold)
    summary.to_csv(output / "metrics.csv", index=False)
    for mt in per_fold.measurement_type.unique():
        plot_comparison_bars(
            summary,
            per_fold,
            output / f"comparison_bars_{mt}{args.output_suffix}.png",
            metric_keys=args.metrics,
            mt_filter=mt,
            models=selected,
            show_title=not args.no_titles,
            show_footnote=not args.no_tukey_footnote,
            xlabel_fontsize=args.xlabel_fontsize,
            panel_width=args.panel_width,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publication-manifest", type=Path)
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=None,
        help="Without a manifest, run the source-cohort comparison on "
        "{msol,direct,fusion_cycle}_cv_predictions.csv in this directory.",
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=SNAPSHOT_PATH,
        help="Snapshot defining source cohorts for --predictions-dir.",
    )
    parser.add_argument(
        "--cohort-output-dir",
        type=Path,
        default=REPORTING_DIR / "zero_shot_cohorts",
        help="Output directory for --predictions-dir reports.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=METRIC_KEYS,
        default=None,
        help="Subset of metrics to PLOT (CSV always keeps all). Default: all six. "
        "e.g. --metrics spearman_per_solute rmse_log rmse_g_l synergy_balanced_accuracy",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_ORDER,
        default=None,
        help="Subset of models to PLOT (CSV always keeps all four). Default: all "
        "four, in MODEL_ORDER. e.g. --models MSol AutoGluon-Direct 'Fusion Cycle'",
    )
    parser.add_argument(
        "--output-suffix",
        default="",
        help="Suffix inserted before '.png' in the comparison_bars_* filenames "
        "(e.g. '_figure2' -> comparison_bars_binary_figure2.png), so a --models/"
        "--metrics subset doesn't overwrite the canonical full chart. metrics.csv "
        "and the parity PNGs are unaffected (always all models/all metrics).",
    )
    parser.add_argument(
        "--no-titles",
        action="store_true",
        help="Omit the composed suptitle/title from the bar-chart and parity "
        "PNGs, and let the parity panels fill an arbitrary (non-1:1) box "
        "instead of a strict unit aspect ratio. Used to regenerate panels for "
        "paper/figures/figure1.py, which supplies its own (a)/(c) labels.",
    )
    parser.add_argument(
        "--no-parity-metrics",
        action="store_true",
        help="Omit the R2/Spearman/RMSE text box from the parity PNGs (written "
        "to parity_msol{--output-suffix}.png / parity_fusion_cycle{--output-"
        "suffix}.png, so the canonical unsuffixed parity PNGs are untouched "
        "unless --output-suffix is also omitted). Used by paper/figures/"
        "figure1.py, whose panel (a) already shows the mean-of-25-folds "
        "metrics next to panel (c)'s pooled-scatter parity plots -- showing "
        "both risks reading as two conflicting numbers for the same metric.",
    )
    parser.add_argument(
        "--no-tukey-footnote",
        action="store_true",
        help="Omit the 'Tukey HSD multiple comparison...' caption text from "
        "the bar-chart PNGs (the letters above each bar are unaffected). Used "
        "by paper/figures/figure1.py, which states this in its own figure "
        "caption instead.",
    )
    parser.add_argument(
        "--combined-parity-figsize",
        nargs=2,
        type=float,
        default=None,
        metavar=("WIDTH", "HEIGHT"),
        help="Also write a single combined parity_comparison{--output-suffix}"
        ".png with MSol + Fusion Cycle side by side sharing one x/y axis "
        "range, at this (width, height) in inches. Used by paper/figures/"
        "figure1.py with height matched to panel (b)'s so the two panels' "
        "axis-label text renders at the same apparent size once both are "
        "imshow-scaled to the same row height.",
    )
    parser.add_argument(
        "--xlabel-fontsize",
        type=float,
        default=None,
        help="Override the x-axis label font size on the bar-chart panels "
        "(default: rcParams axes.labelsize). Used by paper/figures/figure1.py "
        "to shrink panel (a)'s x-axis labels to match the rest of the figure.",
    )
    parser.add_argument(
        "--panel-width",
        type=float,
        default=3.4,
        help="Width (inches) per metric panel in the bar chart (default: 3.4). "
        "Used by paper/figures/figure1.py to widen panel (a) so its native "
        "aspect ratio fills the composited row's full width without "
        "stretching/distorting the rendered PNG.",
    )
    parser.add_argument(
        "--parity-fontsize-scale",
        type=float,
        default=1.0,
        help="Scale factor applied to the combined parity plot's label/title/"
        "tick font sizes (default: 1.0, i.e. the 16/18/12pt defaults). Used by "
        "paper/figures/figure1.py to shrink panel (c)'s text to match panel "
        "(b)'s in the middle row.",
    )
    args = parser.parse_args()
    if args.publication_manifest:
        manifest = load_publication_manifest(args.publication_manifest)
        keys = {
            "MSol": "msol_predictions",
            "MSol (FC endpoints)": "msol_fc_endpoint_predictions",
            "AutoGluon-Direct": "direct_predictions",
            "Fusion Cycle": "fusion_cycle_predictions",
        }
        selected = args.models or MODEL_ORDER
        frames = {
            model: pd.read_csv(publication_path(manifest, keys[model]))
            for model in selected
        }
        snapshot = manifest["snapshot"].get("local_path")
        if not snapshot:
            raise ValueError(
                "Manifest snapshot.local_path is required for source cohorts."
            )
        _cohort_comparison(
            frames,
            snapshot,
            "data/08_reporting/paper_readiness/zero_shot",
            args,
            selected,
        )
        return
    if args.predictions_dir:
        files = {
            "MSol": "msol_cv_predictions.csv",
            "MSol (FC endpoints)": "msol_fc_endpoint_cv_predictions.csv",
            "AutoGluon-Direct": "direct_cv_predictions.csv",
            "Fusion Cycle": "fusion_cycle_cv_predictions.csv",
        }
        selected = [
            model
            for model in (args.models or MODEL_ORDER)
            if (args.predictions_dir / files[model]).is_file()
        ]
        frames = {
            model: pd.read_csv(args.predictions_dir / files[model], low_memory=False)
            for model in selected
        }
        _cohort_comparison(
            frames, args.snapshot, args.cohort_output_dir, args, selected
        )
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    msol, msol_fc, direct, fusion_cycle = _load_predictions()
    per_fold = build_per_fold_metrics(msol, msol_fc, direct, fusion_cycle)
    summary = summarize(per_fold)

    # proprietary_hte cohort: same 25 folds, restricted to the solutes forced
    # test-only every fold, so it's a like-for-like slice of the same CV run.
    # The public snapshot has no proprietary_hte rows, so this is empty -- write
    # empty-but-correctly-shaped rows rather than erroring.
    proprietary_solutes = _proprietary_hte_solutes()
    if proprietary_solutes:
        msol_hte = msol[msol[SOLUTE_COLUMN].isin(proprietary_solutes)]
        msol_fc_hte = msol_fc[msol_fc[SOLUTE_COLUMN].isin(proprietary_solutes)]
        direct_hte = direct[direct[SOLUTE_COLUMN].isin(proprietary_solutes)]
        fusion_cycle_hte = fusion_cycle[
            fusion_cycle[SOLUTE_COLUMN].isin(proprietary_solutes)
        ]
        per_fold_hte = build_per_fold_metrics(
            msol_hte, msol_fc_hte, direct_hte, fusion_cycle_hte
        )
        summary_hte = summarize(per_fold_hte)
    else:
        logger.warning(
            "No %s solutes found in the CV predictions; the %s cohort view "
            "in metrics.csv will be empty.",
            TEST_ONLY_SOURCE,
            TEST_ONLY_SOURCE,
        )
        per_fold_hte = per_fold.iloc[0:0].copy()
        summary_hte = summary.iloc[0:0].copy()

    # Single metrics.csv with `view`, `cohort`, and `measurement_type` columns.
    per_fold_out = per_fold.copy()
    per_fold_out.insert(0, "view", "per_fold")
    per_fold_out.insert(1, "cohort", "all")
    summary_out = summary.copy()
    summary_out.insert(0, "view", "summary")
    summary_out.insert(1, "cohort", "all")
    per_fold_hte_out = per_fold_hte.copy()
    per_fold_hte_out.insert(0, "view", "per_fold")
    per_fold_hte_out.insert(1, "cohort", TEST_ONLY_SOURCE)
    summary_hte_out = summary_hte.copy()
    summary_hte_out.insert(0, "view", "summary")
    summary_hte_out.insert(1, "cohort", TEST_ONLY_SOURCE)
    combined = pd.concat(
        [per_fold_out, summary_out, per_fold_hte_out, summary_hte_out],
        ignore_index=True,
    )
    combined.to_csv(OUTPUT_DIR / "metrics.csv", index=False)
    logger.info("Saved %s", OUTPUT_DIR / "metrics.csv")

    for mt, suffix in (("binary", "binary"), ("pure", "pure"), ("all", "all")):
        plot_comparison_bars(
            summary,
            per_fold,
            OUTPUT_DIR / f"comparison_bars_{suffix}{args.output_suffix}.png",
            metric_keys=args.metrics,
            mt_filter=mt,
            models=args.models,
            show_title=not args.no_titles,
            show_footnote=not args.no_tukey_footnote,
            xlabel_fontsize=args.xlabel_fontsize,
            panel_width=args.panel_width,
        )

    _emit_model_parity(
        msol,
        fusion_cycle,
        show_title=not args.no_titles,
        equal_aspect=not args.no_titles,
        show_metrics=not args.no_parity_metrics,
        output_suffix=args.output_suffix,
        combined_figsize=tuple(args.combined_parity_figsize)
        if args.combined_parity_figsize
        else None,
        parity_fontsize_scale=args.parity_fontsize_scale,
    )

    if not per_fold_hte.empty:
        for mt, suffix in (("binary", "binary"), ("pure", "pure"), ("all", "all")):
            plot_comparison_bars(
                summary_hte,
                per_fold_hte,
                OUTPUT_DIR
                / f"comparison_bars_{suffix}_{TEST_ONLY_SOURCE}{args.output_suffix}.png",
                metric_keys=args.metrics,
                mt_filter=mt,
                title_prefix=f"Zero-shot 5x5 CV ({TEST_ONLY_SOURCE} cohort)",
                models=args.models,
                show_footnote=not args.no_tukey_footnote,
            )
    else:
        logger.warning(
            "Skipping %s-only comparison charts: no %s solutes in the CV predictions.",
            TEST_ONLY_SOURCE,
            TEST_ONLY_SOURCE,
        )


if __name__ == "__main__":
    main()
