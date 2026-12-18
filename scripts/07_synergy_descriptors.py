"""Synergy descriptors: descriptor impact on synergy (inputs for Figure 5).

Produces the underlying CSVs for the six synergy-descriptor panels:

    (a) Solvent-pair synergy rate, stacked by dataset source (top-N most-sampled
        pairs by curve count) -- ``pair_synergy.csv``.
    (b) Synergy confusion matrices (predicted vs. true synergy label) for MSol
        and Fusion Cycle over the shared zero-shot CV test curves -- reads the
        existing ``01``/``03`` prediction CSVs, no refit -- ``synergy_confusion.csv``.
    (c)/(d) Synergy magnitude (peak interior log-solubility above the stronger
        pure endpoint) vs. the fitted Jouyban-Acree ``J0`` (c) / ``J1`` (d) --
        both read the same ``synergy_magnitude_vs_j.csv``.
    (e) AutoGluon permutation feature importance for predicting ``J0`` from the
        production MSol feature set (a single lightweight full-dataset fit, not
        a CV sweep) -- ``j0_feature_importance.csv``.
    (f) 2D partial dependence of predicted J0 on solute ``MolLogP`` x solvent-
        mixture ``MaxPartialCharge``, reusing panel (e)'s fitted regressor (no
        extra AutoGluon fit) -- ``j0_partial_dependence.csv``. Cached to disk
        so the figure can be re-rendered without rerunning the (slow) fit or
        the (vectorized but nontrivial) prediction sweep.

The bottom-row example-curves grid this script also used to feed (previously
panel (e) here) now lives in Figure 3 instead (``figure_3.py``'s panel
(d)) -- this script still produces its data (``example_curves*.csv``,
including the added ``Fusion Cycle Ref-Ens`` series).

All panels key off the same per-curve Jouyban-Acree fit (``fit_curve_table``),
labelled with ``msol.metrics.synergy_label``/``synergy_magnitude`` -- this
replaces the old ``07_synergy_analysis.py`` (deleted; it was not consumed by any
figure and only covered a subset of panel (a), with no per-source breakdown).

Run from the repo root with the working env:
    uv run python scripts/07_synergy_descriptors.py
    uv run python scripts/07_synergy_descriptors.py --limit-curves 500 --importance-time-limit 30  # fast smoke test
    uv run python scripts/07_synergy_descriptors.py --skip-importance --skip-confusion  # panel (a)/(c)/(d) only
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from msol.constants import (
    ENDPOINT_COLUMNS_SRC,
    FRACTION_TYPE,
    FUSION_CYCLE_CACHE,
    FUSION_CYCLE_URL,
    MODEL_OUTPUT_DIR,
    MOLE_FRACTION_COLUMNS,
    REPORTING_DIR,
    SOLUTE_COLUMN,
    SOLVENT_SMILES_COLUMNS,
    SOLVENT_SYSTEM_COLUMN,
    SOURCES,
    TEMPERATURE_COLUMN,
)
from msol.jouyban_acree import curve_solvents, ja_logS
from msol.metrics import synergy_label, synergy_magnitude
from msol.models import AutoGluonEndpoint, FusionCycle, MSol, production_msol
from msol.pipeline import (
    binary_replicate_points,
    filter_by_A,
    fit_curve_table,
    load_binary_fold_with_endpoints,
    load_fold_frame,
    pooled_records,
    populate_endpoints,
    pure_replicate_points,
)
from msol.utils import (
    add_fractions,
    canonicalize_smiles,
    solute_name_map,
    solvent_name_map,
)

load_dotenv()
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# --- Configuration -----------------------------------------------------------
TOP_N_PAIRS = 15
MIN_CURVES_PER_PAIR = 3
TOP_K_FEATURES = 15
N_EXAMPLE_CURVES = 6
IMPORTANCE_TIME_LIMIT = (
    120  # seconds; a single J0-only fit, not the 300s/target CV setting
)
IMPORTANCE_PRESETS = "medium_quality"

MSOL_PREDICTIONS_PATH = MODEL_OUTPUT_DIR / "msol_cv_predictions.csv"
FUSION_CYCLE_PREDICTIONS_PATH = MODEL_OUTPUT_DIR / "fusion_cycle_cv_predictions.csv"
FEW_SHOT_PREDICTIONS_PATH = MODEL_OUTPUT_DIR / "few_shot_predictions.csv"
FIGURE2_ZERO_SHOT_MODELS_DIR = MODEL_OUTPUT_DIR / "msol_cv_models"

OUTPUT_DIR = REPORTING_DIR / "synergy_descriptors"
FIGURE2_FUSION_CYCLE_BATCH_PATH = OUTPUT_DIR / "example_fusion_cycle_batch.csv"


# =============================================================================
# Shared per-curve table (source, J0/J1, synergy label + magnitude)
# =============================================================================
def build_labeled_curve_table(
    limit_curves: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    """One row per fitted binary curve: source, J0/J1, synergy label + magnitude.

    Also returns the ``measured`` pure-solvent-endpoint map (``(solute,
    solvent, tbin) -> logS``, from :func:`load_binary_fold_with_endpoints`) so
    callers needing the *raw measurement* (not the JA-fit's anchored-but-still
    least-squares-optimized ``logS1_fit``/``logS2_fit``) don't have to re-read
    the snapshot.
    """
    binary, measured = load_binary_fold_with_endpoints(sources=SOURCES)
    table = fit_curve_table(binary, pure_endpoints=measured)
    logger.info("Fitted %d binary curves.", len(table))

    # ``source`` doesn't vary within a (solute, solvent_system) pair in practice, so
    # a representative-row join (mirroring build_curve_table's own solvent-SMILES
    # join) attaches it without re-deriving per-isotherm keys.
    rep_source = (
        binary.groupby([SOLUTE_COLUMN, SOLVENT_SYSTEM_COLUMN], sort=False)["source"]
        .first()
        .reset_index()
    )
    table = table.merge(
        rep_source, on=[SOLUTE_COLUMN, SOLVENT_SYSTEM_COLUMN], how="left"
    )

    if limit_curves is not None:
        table = table.sample(
            n=min(limit_curves, len(table)), random_state=0
        ).reset_index(drop=True)

    labels, magnitudes = [], []
    for f1, logS in zip(table["f1"], table["logS"]):
        f1 = np.asarray(f1, dtype=float)
        logS = np.asarray(logS, dtype=float)
        labels.append(synergy_label(f1, logS))
        magnitudes.append(synergy_magnitude(f1, logS))
    table["synergy_label"] = labels
    table["synergy_magnitude"] = magnitudes
    observed_synergy = []
    observed_endpoint_gap = []
    for _, row in table.iterrows():
        log_s1_exp = measured.get(
            (row[SOLUTE_COLUMN], row["solvent_smiles_1"], row[TEMPERATURE_COLUMN])
        )
        log_s2_exp = measured.get(
            (row[SOLUTE_COLUMN], row["solvent_smiles_2"], row[TEMPERATURE_COLUMN])
        )
        if log_s1_exp is None or log_s2_exp is None:
            observed_synergy.append(np.nan)
            observed_endpoint_gap.append(np.nan)
            continue
        observed_endpoint_gap.append(abs(float(log_s1_exp) - float(log_s2_exp)))
        f1 = np.asarray(row["f1"], dtype=float)
        log_s = np.asarray(row["logS"], dtype=float)
        observed_synergy.append(
            synergy_magnitude(
                np.concatenate(([0.0], f1, [1.0])),
                np.concatenate(([float(log_s2_exp)], log_s, [float(log_s1_exp)])),
            )
        )
    table["synergy_experimental"] = observed_synergy
    table["experimental_max_to_endpoint_ratio"] = np.power(
        10.0, table["synergy_experimental"].clip(lower=0.0)
    )
    table["endpoint_gap_experimental"] = observed_endpoint_gap
    f_grid = np.linspace(0.0, 1.0, 2001)
    table["synergy_fit"] = [
        float(np.max(ja_logS(f_grid, log_s1, log_s2, j0, j1)) - max(log_s1, log_s2))
        for log_s1, log_s2, j0, j1 in zip(
            table["logS1_fit"], table["logS2_fit"], table["J0"], table["J1"]
        )
    ]
    n_labeled = sum(lbl is not None for lbl in labels)
    logger.info("Labeled %d/%d curves (rest unlabelable).", n_labeled, len(table))
    return table, measured


# =============================================================================
# (a) Solvent-pair synergy rate, stacked by source
# =============================================================================
def compute_pair_synergy(table: pd.DataFrame, top_n: int = TOP_N_PAIRS) -> pd.DataFrame:
    """Per (solvent pair, source): curve count + synergy rate.

    Solvent pairs are canonicalized via :func:`curve_solvents` so both orderings
    collapse to one pair. Restricted to the ``top_n`` pairs by *total* curve count
    (summed across sources) so a rare source can't inflate a rare pair into the top
    list; pairs below :data:`MIN_CURVES_PER_PAIR` total curves are dropped first.
    """
    names = solvent_name_map()
    labeled = table[table["synergy_label"].notna()].copy()
    pairs = [curve_solvents(s) for s in labeled[SOLVENT_SYSTEM_COLUMN]]
    labeled["solvent_smiles_1"], labeled["solvent_smiles_2"] = zip(*pairs)

    grouped = (
        labeled.groupby(["solvent_smiles_1", "solvent_smiles_2", "source"])
        .agg(
            n_curves=("synergy_label", "size"),
            n_synergistic=("synergy_label", "sum"),
        )
        .reset_index()
    )
    grouped["pct_synergy"] = 100.0 * grouped["n_synergistic"] / grouped["n_curves"]
    grouped["pair_label"] = [
        f"{names.get(a, a)} / {names.get(b, b)}"
        for a, b in zip(grouped["solvent_smiles_1"], grouped["solvent_smiles_2"])
    ]

    totals = grouped.groupby("pair_label")["n_curves"].sum()
    eligible = totals[totals >= MIN_CURVES_PER_PAIR]
    top_pairs = eligible.nlargest(top_n).index
    result = grouped[grouped["pair_label"].isin(top_pairs)].reset_index(drop=True)
    logger.info(
        "%d distinct solvent pairs; top %d (>=%d curves) kept for panel (a).",
        grouped["pair_label"].nunique(),
        len(top_pairs),
        MIN_CURVES_PER_PAIR,
    )
    return result


# =============================================================================
# (b) Synergy confusion matrices: MSol vs Fusion Cycle
# =============================================================================
def _curve_synergy_labels(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """True/predicted synergy label per curve, grouping the tidy long-form predictions."""
    records = []
    for key, group in df.groupby(group_cols, sort=False):
        f1 = group["f1"].to_numpy(dtype=float)
        true_label = synergy_label(f1, group["logS_true"].to_numpy(dtype=float))
        pred_label = synergy_label(f1, group["logS_pred"].to_numpy(dtype=float))
        key = key if isinstance(key, tuple) else (key,)
        records.append(
            dict(zip(group_cols, key), true_label=true_label, pred_label=pred_label)
        )
    return pd.DataFrame.from_records(records)


def compute_synergy_confusion(
    msol_predictions_path=MSOL_PREDICTIONS_PATH,
    fusion_cycle_predictions_path=FUSION_CYCLE_PREDICTIONS_PATH,
) -> pd.DataFrame:
    """Long-form confusion-matrix counts for MSol and Fusion Cycle.

    Restricted to isotherms ``(solute_smiles, solvent_system, temperature_K)``
    both models scored, so the two confusion matrices are computed over an
    identical curve set (a fair side-by-side) rather than each model's own full
    test pool.
    """
    msol = pd.read_csv(msol_predictions_path)
    msol = msol[msol["measurement_type"] == "binary"]
    fusion_cycle = pd.read_csv(fusion_cycle_predictions_path)
    fusion_cycle = fusion_cycle[fusion_cycle["measurement_type"] == "binary"]

    msol_curve_key = [
        SOLUTE_COLUMN,
        SOLVENT_SYSTEM_COLUMN,
        TEMPERATURE_COLUMN,
        "seed",
        "fold",
    ]
    msol_labels = _curve_synergy_labels(msol, msol_curve_key)
    fc_curve_key = [SOLUTE_COLUMN, SOLVENT_SYSTEM_COLUMN, TEMPERATURE_COLUMN]
    fc_labels = _curve_synergy_labels(fusion_cycle, fc_curve_key)

    # Fusion Cycle predictions are fold-independent; restrict both to the shared
    # isotherms so the two matrices score the same curves.
    shared = set(
        zip(
            msol_labels[SOLUTE_COLUMN],
            msol_labels[SOLVENT_SYSTEM_COLUMN],
            msol_labels[TEMPERATURE_COLUMN],
        )
    ) & set(
        zip(
            fc_labels[SOLUTE_COLUMN],
            fc_labels[SOLVENT_SYSTEM_COLUMN],
            fc_labels[TEMPERATURE_COLUMN],
        )
    )
    msol_labels = msol_labels[
        msol_labels.apply(
            lambda r: (
                (
                    r[SOLUTE_COLUMN],
                    r[SOLVENT_SYSTEM_COLUMN],
                    r[TEMPERATURE_COLUMN],
                )
                in shared
            ),
            axis=1,
        )
    ]
    fc_labels = fc_labels[
        fc_labels.apply(
            lambda r: (
                (
                    r[SOLUTE_COLUMN],
                    r[SOLVENT_SYSTEM_COLUMN],
                    r[TEMPERATURE_COLUMN],
                )
                in shared
            ),
            axis=1,
        )
    ]
    logger.info(
        "Synergy confusion: %d curves shared between MSol and Fusion Cycle.",
        len(shared),
    )

    records = []
    for model_name, labels in (("MSol", msol_labels), ("Fusion Cycle", fc_labels)):
        labeled = labels.dropna(subset=["true_label", "pred_label"])
        counts = (
            labeled.groupby(["true_label", "pred_label"])
            .size()
            .reset_index(name="count")
        )
        counts["model"] = model_name
        records.append(counts)
    return pd.concat(records, ignore_index=True)


# =============================================================================
# (d) AutoGluon permutation feature importance for J0
# =============================================================================
def _compute_feature_frame(table: pd.DataFrame) -> tuple[pd.DataFrame, MSol]:
    """Featurize ``table`` with production MSol inputs and readable names.

    Shared by :func:`compute_j0_feature_importance` (full fit) and the
    ``--skip-importance`` fallback path in ``main`` (reuse a cached top-feature
    name without refitting AutoGluon) so both get the same row-aligned,
    human-readable feature matrix.
    """
    model = production_msol()
    X = model.featurize(table, fit=True)
    descriptor_names = list(
        model._pipeline.named_steps["descriptors"].get_feature_names_out()
    )
    descriptor_columns = [
        column
        for column in X.columns
        if isinstance(column, str) and column.startswith("f") and column[1:].isdigit()
    ]
    name_map = dict(zip(descriptor_columns, descriptor_names, strict=True))
    kept_columns = model._select_columns(
        X, table["J0"].to_numpy(), table["J1"].to_numpy(), None
    )
    feature_frame = X[kept_columns].rename(columns=name_map).reset_index(drop=True)
    return feature_frame, model


def _top_molecular_descriptor(importance: pd.DataFrame) -> str | None:
    """Return the highest-ranked RDKit descriptor from an importance table."""
    descriptor_rows = importance[
        importance["feature_name"].str.contains("_descriptors__", na=False)
    ]
    return descriptor_rows.iloc[0]["feature_name"] if len(descriptor_rows) else None


def compute_j0_feature_importance(
    table: pd.DataFrame, time_limit: int, presets: str, top_k: int
) -> tuple[pd.DataFrame, str | None, pd.DataFrame, object]:
    """Fit a single lightweight J0 regressor and return its top-``k`` importances.

    Returns ``(importance_df, top_feature_name, feature_frame, predictor)`` --
    ``top_feature_name`` is the human-readable descriptor name AutoGluon ranked
    most important (excluding ``temperature_K``, see below), consumed by panel
    (e) to pick which descriptor to overlay on the example curves.
    ``feature_frame`` is the full feature matrix with human-readable column
    names, row-aligned to ``table`` (same order, one row per curve), so callers
    can pull the actual per-curve descriptor value for ``top_feature_name``.
    ``predictor`` is the fitted ``TabularPredictor`` itself, returned (not
    discarded) so :func:`compute_j0_partial_dependence_2d` can reuse this
    exact fit for panel (f)'s partial-dependence grid without an extra
    AutoGluon fit. The feature matrix follows :func:`production_msol`, including
    source-populated endpoints, curated solute features, and descriptor pruning.
    This is a standalone full-dataset fit for interpretability, distinct from
    MSol's own zero-shot CV J-models (no CV sweep, no held-out split).
    """
    feature_frame, model = _compute_feature_frame(table)
    train_df = feature_frame.copy()
    train_df["J0"] = table["J0"].to_numpy()

    from autogluon.tabular import TabularPredictor

    predictor = TabularPredictor(label="J0", problem_type="regression").fit(
        train_df,
        time_limit=time_limit,
        presets=presets,
        verbosity=1,
        keep_only_best=True,
    )
    importance = predictor.feature_importance(train_df).reset_index()
    importance = importance.rename(columns={"index": "feature"})
    importance["feature_name"] = importance["feature"]
    importance = importance.sort_values("importance", ascending=False).head(top_k)

    # temperature_K routinely dominates (it confounds with source/curve composition
    # in this dataset) but isn't an RDKit descriptor -- overlaying one fixed value
    # per curve/panel on the example plots in (e) is uninformative, so pick the top
    # *molecular* descriptor for that panel while still reporting temperature_K in
    # (d)'s full importance ranking (a genuine, worth-reporting finding).
    top_feature = _top_molecular_descriptor(importance)
    logger.info(
        "Top J0 feature overall: %s; top descriptor (excl. temperature) for panel "
        "(e): %s",
        importance.iloc[0]["feature_name"] if len(importance) else None,
        top_feature,
    )
    return importance.reset_index(drop=True), top_feature, feature_frame, predictor


# =============================================================================
# (f) 2D partial dependence of predicted J0 on MolLogP (solute) x
#     MaxPartialCharge (solvent mixture)
# =============================================================================
PDP_X_FEATURE = "solute_descriptors__smilescachetransformer__MolLogP"
PDP_Y_FEATURE = "solvent_descriptors__mixture__MaxPartialCharge"
PDP_GRID_SIZE = 20
PDP_BACKGROUND_SAMPLE = 300
CLOSED_FORM_D_VALUES = (0.0, 1.0, 2.0, 3.0)


def compute_j0_and_synergy_partial_dependence_2d(
    predictor,
    feature_frame: pd.DataFrame,
    x_col: str = PDP_X_FEATURE,
    y_col: str = PDP_Y_FEATURE,
    n_grid: int = PDP_GRID_SIZE,
    background_sample: int = PDP_BACKGROUND_SAMPLE,
    random_state: int = 0,
    d_values: tuple[float, ...] = CLOSED_FORM_D_VALUES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return J0 and closed-form synergy PDP grids from one prediction pass.

    Closed-form synergy is evaluated for every background-row prediction before
    averaging because ``S(D, J0)`` is nonlinear in ``J0``.
    """
    frame = feature_frame
    if x_col not in frame.columns or y_col not in frame.columns:
        raise KeyError(
            f"Expected columns {x_col!r}/{y_col!r} not found in feature_frame "
            f"(columns: {list(frame.columns)[:10]}...)."
        )
    if len(frame) > background_sample:
        frame = frame.sample(n=background_sample, random_state=random_state)
    frame = frame.reset_index(drop=True)

    x_vals = frame[x_col].to_numpy(dtype=float)
    y_vals = frame[y_col].to_numpy(dtype=float)
    x_grid = np.linspace(
        np.nanpercentile(x_vals, 5), np.nanpercentile(x_vals, 95), n_grid
    )
    y_grid = np.linspace(
        np.nanpercentile(y_vals, 5), np.nanpercentile(y_vals, 95), n_grid
    )
    xx, yy = np.meshgrid(x_grid, y_grid)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])

    n_bg = len(frame)
    n_cells = len(grid_points)
    tiled = pd.concat([frame] * n_cells, ignore_index=True)
    tiled[x_col] = np.repeat(grid_points[:, 0], n_bg)
    tiled[y_col] = np.repeat(grid_points[:, 1], n_bg)
    predictions = predictor.predict(tiled).to_numpy(dtype=float).reshape(n_cells, n_bg)

    j0_grid = pd.DataFrame(
        {
            "mollogp": grid_points[:, 0],
            "maxpartialcharge": grid_points[:, 1],
            "pdp_j0": predictions.mean(axis=1),
        }
    )

    synergy_grids = []
    for d_value in d_values:
        synergy = np.zeros_like(predictions)
        mask = predictions > d_value
        synergy[mask] = (predictions[mask] - d_value) ** 2 / (4.0 * predictions[mask])
        grid = j0_grid[["mollogp", "maxpartialcharge"]].copy()
        grid["D"] = d_value
        grid["pdp_S"] = synergy.mean(axis=1)
        synergy_grids.append(grid)

    return j0_grid, pd.concat(synergy_grids, ignore_index=True)


def compute_j0_partial_dependence_2d(
    predictor,
    feature_frame: pd.DataFrame,
    x_col: str = PDP_X_FEATURE,
    y_col: str = PDP_Y_FEATURE,
    n_grid: int = PDP_GRID_SIZE,
    background_sample: int = PDP_BACKGROUND_SAMPLE,
    random_state: int = 0,
) -> pd.DataFrame:
    """2-way partial dependence of predicted J0 on two descriptor features.

    Follows the standard 2-way PDP recipe (Molnar, "Interpretable Machine
    Learning", https://christophm.github.io/interpretable-ml-book/pdp.html):
    grid both target features over their 5th-95th percentile range in a
    background sample of curves, and for every grid cell override *every*
    background row's value for those two features, predict, and average --
    marginalizing out every other feature over the observed data
    distribution. Reuses the already-fitted J0 ``predictor`` from
    :func:`compute_j0_feature_importance` (inference only, no new fit).

    Vectorized as a single ``predictor.predict()`` call over the full
    ``n_grid**2 * background_sample``-row cross product (rather than one
    call per grid cell) -- much faster than looping, at the cost of a
    larger one-shot DataFrame.
    """
    j0_grid, _ = compute_j0_and_synergy_partial_dependence_2d(
        predictor,
        feature_frame,
        x_col=x_col,
        y_col=y_col,
        n_grid=n_grid,
        background_sample=background_sample,
        random_state=random_state,
    )
    return j0_grid


# =============================================================================
# (e) Example synergy curves annotated with the top descriptor
# =============================================================================
def eligible_pairs_with_predictions() -> set[tuple[str, str]] | None:
    """(solute, solvent_system) pairs with MSol, Fusion Cycle, MSol-FS, *and*
    Fusion Cycle Ref-Ens predictions.

    Restricts panel (e)'s candidate examples (now shown in Figure 2's panel
    (d)) to curves we can also overlay with all four models' predictions
    (reusing ``01``'s/``03``'s zero-shot CV prediction CSVs plus ``05``'s
    few-shot ``MSol-FS``/``Fusion Cycle Ref-Ens`` series -- no new model
    runs), mirroring the shared-curve restriction already used by
    :func:`compute_synergy_confusion`. Returns ``None`` (no restriction) if any
    of the prediction CSVs is missing.
    """
    if not (
        MSOL_PREDICTIONS_PATH.exists()
        and FUSION_CYCLE_PREDICTIONS_PATH.exists()
        and FEW_SHOT_PREDICTIONS_PATH.exists()
    ):
        return None
    msol = pd.read_csv(MSOL_PREDICTIONS_PATH)
    msol = msol[msol["measurement_type"] == "binary"]
    fusion_cycle = pd.read_csv(FUSION_CYCLE_PREDICTIONS_PATH)
    fusion_cycle = fusion_cycle[fusion_cycle["measurement_type"] == "binary"]
    few_shot = pd.read_csv(FEW_SHOT_PREDICTIONS_PATH)
    msol_fs = few_shot[few_shot["series"] == "MSol-FS"]
    fc_refens = few_shot[few_shot["series"] == "Fusion Cycle Ref-Ens"]
    return (
        set(zip(msol[SOLUTE_COLUMN], msol[SOLVENT_SYSTEM_COLUMN]))
        & set(zip(fusion_cycle[SOLUTE_COLUMN], fusion_cycle[SOLVENT_SYSTEM_COLUMN]))
        & set(zip(msol_fs[SOLUTE_COLUMN], msol_fs[SOLVENT_SYSTEM_COLUMN]))
        & set(zip(fc_refens[SOLUTE_COLUMN], fc_refens[SOLVENT_SYSTEM_COLUMN]))
    )


def select_example_curves(
    table: pd.DataFrame,
    n: int = N_EXAMPLE_CURVES,
    eligible_pairs: set[tuple[str, str]] | None = None,
    allowed_solutes: set[str] | None = None,
    allowed_solute_order: list[str] | None = None,
    require_concave: bool = True,
    preferred_solvent_pairs: set[tuple[str, str]] | None = None,
    exact_curve_specs: list[tuple[str, tuple[str, str], float]] | None = None,
) -> pd.DataFrame:
    """The ``n`` most strongly synergistic curves, one per distinct solute + pair.

    Keeping only each solute's single strongest-synergy curve (rather than the
    raw top-``n`` rows) avoids the panel being dominated by one solute's
    near-duplicate isotherms at several temperatures; deduplicating by solvent
    pair too avoids the panel being dominated by one especially-synergistic
    pair across several different solutes. If ``eligible_pairs`` is given,
    candidates are restricted to curves with MSol, Fusion Cycle, *and* MSol-FS
    predictions available (see :func:`eligible_pairs_with_predictions`), so the
    figure can overlay all three models' predicted curves alongside the
    measured points. Also restricted to solutes measured at only a single
    temperature in this (solute, solvent_system) -- multi-isotherm curves share
    the exact same prediction-CSV keys across temperatures, which would
    otherwise blend different isotherms' predicted points into one jagged,
    ambiguous line. Finally restricted to the "clean" JA fits (``ja_concave``)
    -- the physically-sensible concave-down gate applied here excludes curves
    whose own JA fit was rejected as unphysical. Among the remaining
    candidates, curves whose solute resolves to a real compound name (see
    :func:`msol.utils.solute_name_map`) are preferred over unnamed ones (a
    soft sort, not a hard filter -- so the panel still fills to ``n`` if too
    few named candidates survive the other filters).
    """
    mask = (
        pd.Series(True, index=table.index)
        if preferred_solvent_pairs is not None or exact_curve_specs is not None
        else table["synergy_label"] == 1
    )
    if require_concave:
        mask &= table["ja_concave"]
    synergistic = table[mask].copy()
    if allowed_solutes is not None:
        synergistic = synergistic[synergistic[SOLUTE_COLUMN].isin(allowed_solutes)]
    if eligible_pairs is not None:
        keys = list(zip(synergistic[SOLUTE_COLUMN], synergistic[SOLVENT_SYSTEM_COLUMN]))
        synergistic = synergistic[[k in eligible_pairs for k in keys]]
    if preferred_solvent_pairs is None and exact_curve_specs is None:
        n_temps = table.groupby([SOLUTE_COLUMN, SOLVENT_SYSTEM_COLUMN])[
            "temperature_K"
        ].transform("nunique")
        synergistic = synergistic[n_temps.reindex(synergistic.index) == 1]
    if exact_curve_specs is not None:
        selected = []
        for (
            requested_solute,
            requested_pair,
            requested_temperature,
        ) in exact_curve_specs:
            pair_mask = synergistic[["solvent_smiles_1", "solvent_smiles_2"]].apply(
                lambda pair: frozenset(pair) == frozenset(requested_pair), axis=1
            )
            match = synergistic[
                synergistic[SOLUTE_COLUMN].eq(requested_solute)
                & pair_mask
                & synergistic["temperature_K"].eq(requested_temperature)
            ]
            if len(match) != 1:
                raise ValueError(
                    f"Expected one fitted curve for ({requested_solute}, "
                    f"{requested_pair}, {requested_temperature}); found {len(match)}."
                )
            selected.append(match.iloc[[0]])
        return pd.concat(selected, ignore_index=True)
    if allowed_solute_order is not None:
        if not allowed_solute_order or n % len(allowed_solute_order):
            raise ValueError(
                "Example count must divide the number of explicitly ordered solutes."
            )
        per_solute = n // len(allowed_solute_order)
        selected = []
        per_solute = n // len(allowed_solute_order)
        selected = []
        for solute in allowed_solute_order:
            candidates = synergistic[synergistic[SOLUTE_COLUMN].eq(solute)]
            if (
                preferred_solvent_pairs is not None
                and solute == allowed_solute_order[-1]
            ):
                wanted = {str(tuple(pair)) for pair in preferred_solvent_pairs} | {
                    str(tuple(reversed(pair))) for pair in preferred_solvent_pairs
                }
                candidates = candidates[
                    candidates[SOLVENT_SYSTEM_COLUMN].astype(str).isin(wanted)
                ]
            candidates = candidates.sort_values("synergy_magnitude", ascending=False)
            candidates = candidates.drop_duplicates(
                subset=[SOLUTE_COLUMN, SOLVENT_SYSTEM_COLUMN], keep="first"
            )
            if (
                preferred_solvent_pairs is not None
                and solute == allowed_solute_order[-1]
            ):
                selected_pairs = []
                for pair in preferred_solvent_pairs:
                    match = candidates[
                        candidates[["solvent_smiles_1", "solvent_smiles_2"]].apply(
                            lambda row: frozenset(row) == frozenset(pair), axis=1
                        )
                    ]
                    if match.empty:
                        raise ValueError(
                            f"No fitted curve for requested solvent pair {pair} "
                            f"and solute {solute}."
                        )
                    selected_pairs.append(match.iloc[[0]])
                selected.append(pd.concat(selected_pairs, ignore_index=True))
            else:
                if len(candidates) < per_solute:
                    raise ValueError(
                        f"Fewer than {per_solute} eligible synergistic curves for {solute}."
                    )
                selected.append(candidates.head(per_solute))
        return pd.concat(selected, ignore_index=True)
    names = solute_name_map()
    has_name = synergistic[SOLUTE_COLUMN].map(lambda s: s in names)
    synergistic = synergistic.assign(_has_name=has_name).sort_values(
        ["_has_name", "synergy_magnitude"], ascending=[False, False]
    )
    synergistic = synergistic.drop_duplicates(subset=[SOLUTE_COLUMN], keep="first")
    synergistic = synergistic.drop_duplicates(
        subset=[SOLVENT_SYSTEM_COLUMN], keep="first"
    )
    synergistic = synergistic.drop(columns=["_has_name"])
    return synergistic.head(n).reset_index(drop=True)


def compute_example_predictions(
    examples: pd.DataFrame,
    models_dir: Path | None = None,
    fusion_cycle_predictions_path: Path = FUSION_CYCLE_PREDICTIONS_PATH,
    fusion_cycle_backend: str = "http",
    local_fusion_cycle_predictions_path: Path | None = None,
) -> pd.DataFrame:
    """Return model predictions restricted to each selected curve isotherm."""
    if not (MSOL_PREDICTIONS_PATH.exists() and fusion_cycle_predictions_path.exists()):
        return pd.DataFrame(columns=["curve_index", "model", "f1", "logS_pred"])
    msol_all = pd.read_csv(MSOL_PREDICTIONS_PATH)
    msol = msol_all[msol_all["measurement_type"] == "binary"]
    msol_pure = msol_all[msol_all["measurement_type"] == "pure"]
    fc_all = pd.read_csv(fusion_cycle_predictions_path)
    fusion_cycle = fc_all[fc_all["measurement_type"] == "binary"].copy()
    if (
        not fusion_cycle.empty
        and FRACTION_TYPE == "volume"
        and "volume_fraction_1" not in fusion_cycle.columns
    ):
        s1s, s2s = zip(
            *[curve_solvents(s) for s in fusion_cycle[SOLVENT_SYSTEM_COLUMN]]
        )
        fusion_cycle[SOLVENT_SMILES_COLUMNS[0]] = list(s1s)
        fusion_cycle[SOLVENT_SMILES_COLUMNS[1]] = list(s2s)
        fusion_cycle[MOLE_FRACTION_COLUMNS[0]] = fusion_cycle["f1"]
        fusion_cycle[MOLE_FRACTION_COLUMNS[1]] = 1.0 - fusion_cycle["f1"]
        fusion_cycle = add_fractions(fusion_cycle)
        fusion_cycle["f1"] = fusion_cycle["volume_fraction_1"]
    fc_pure = fc_all[fc_all["measurement_type"] == "pure"]
    msol_fs = fc_refens = None
    if FEW_SHOT_PREDICTIONS_PATH.exists():
        few_shot = pd.read_csv(FEW_SHOT_PREDICTIONS_PATH)
        msol_fs = few_shot[few_shot["series"] == "MSol-FS"]
        fc_refens = few_shot[few_shot["series"] == "Fusion Cycle Ref-Ens"]
    local_fusion_cycle = (
        pd.read_csv(
            local_fusion_cycle_predictions_path or FIGURE2_FUSION_CYCLE_BATCH_PATH
        )
        if local_fusion_cycle_predictions_path is not None
        or FIGURE2_FUSION_CYCLE_BATCH_PATH.exists()
        else None
    )
    if local_fusion_cycle is not None:
        for i in examples.index:
            for model in ("Fusion Cycle", "Fusion Cycle Ref-Ens"):
                selected = local_fusion_cycle[
                    local_fusion_cycle.curve_index.eq(i)
                    & local_fusion_cycle.model.eq(model)
                ]
                if (
                    selected.empty
                    or not np.isfinite(selected.logS_pred).all()
                    or not {0.0, 1.0}.issubset(set(selected.f1))
                ):
                    raise ValueError(
                        f"Incomplete batch {model} curve {i}: finite binary predictions and both pure endpoints are required."
                    )

    def _pure_logS_pred(pure_df, solute, solvent, temperature, seed=None, fold=None):
        if pure_df is None:
            return None
        candidates = pure_df[
            pure_df[SOLUTE_COLUMN].eq(solute)
            & pure_df[SOLVENT_SYSTEM_COLUMN].eq(solvent)
        ]
        if (
            seed is not None
            and fold is not None
            and {"seed", "fold"}.issubset(candidates.columns)
        ):
            candidates = candidates[
                candidates["seed"].eq(seed) & candidates["fold"].eq(fold)
            ]
        if pd.notna(temperature) and "temperature_K" in candidates.columns:
            candidates = candidates[candidates["temperature_K"].eq(temperature)]
        return float(candidates["logS_pred"].iloc[0]) if not candidates.empty else None

    def _binary_for_curve(frame, row):
        if frame is None or frame.empty:
            return frame.iloc[0:0] if frame is not None else pd.DataFrame()
        selected = frame[frame[SOLUTE_COLUMN].eq(row[SOLUTE_COLUMN])].copy()
        if selected.empty:
            return selected
        pair = (row["solvent_smiles_1"], row["solvent_smiles_2"])
        if {"solvent_smiles_1", "solvent_smiles_2"}.issubset(selected.columns):
            selected = selected[
                selected[["solvent_smiles_1", "solvent_smiles_2"]].apply(
                    lambda values: frozenset(values) == frozenset(pair), axis=1
                )
            ]
        else:
            selected = selected[
                selected[SOLVENT_SYSTEM_COLUMN].eq(row[SOLVENT_SYSTEM_COLUMN])
            ]
        temperature = row.get("temperature_K")
        if pd.notna(temperature) and "temperature_K" in selected.columns:
            selected = selected[selected["temperature_K"].eq(temperature)]
        if selected.empty:
            return selected
        if "raw_temperature_K" in row and pd.notna(row["raw_temperature_K"]):
            target_f1 = np.asarray(row["f1"], dtype=float)
            return selected[
                selected["f1"].apply(
                    lambda val: any(np.isclose(val, target_f1, atol=1e-3))
                )
            ].sort_values("f1")
        if {"f1", "logS_true"}.issubset(selected.columns):
            target_f1 = np.asarray(row["f1"], dtype=float)
            return selected[
                selected["f1"].apply(
                    lambda val: any(np.isclose(val, target_f1, atol=1e-3))
                )
            ].sort_values("f1")
        return selected.sort_values("f1")

    def _append_binary(records, curve_index, model, frame, row):
        selected = _binary_for_curve(frame, row)
        existing_f1 = {
            r["f1"]
            for r in records
            if r["curve_index"] == curve_index and r["model"] == model
        }
        for f1, group in selected.groupby("f1", sort=True):
            f1_val = float(f1)
            if any(np.isclose(f1_val, ef, atol=1e-4) for ef in existing_f1):
                continue
            if group["logS_pred"].nunique(dropna=False) > 1:
                raise ValueError(
                    f"Conflicting duplicate {model} predictions for curve {curve_index}, f1={f1}."
                )
            records.append(
                dict(
                    curve_index=curve_index,
                    model=model,
                    f1=f1_val,
                    logS_pred=float(group["logS_pred"].iloc[0]),
                )
            )

    def _append_preselected(records, curve_index, model, frame):
        """Append an already curve-indexed Figure 2 prediction frame."""
        for f1, group in frame.groupby("f1", sort=True):
            if group["logS_pred"].nunique(dropna=False) > 1:
                raise ValueError(
                    f"Conflicting duplicate {model} predictions for curve "
                    f"{curve_index}, f1={f1}."
                )
            records.append(
                {
                    "curve_index": curve_index,
                    "model": model,
                    "f1": float(f1),
                    "logS_pred": float(group["logS_pred"].iloc[0]),
                }
            )

    def _append_missing(records, curve_index, model, existing, fallback):
        """Append only fallback points absent from an existing cached curve."""
        existing_f1 = {
            r["f1"]
            for r in records
            if r["curve_index"] == curve_index and r["model"] == model
        }
        fallback_frame = pd.DataFrame.from_records(fallback)
        if fallback_frame.empty:
            return
        for f1, group in fallback_frame.groupby("f1", sort=True):
            f1_val = float(f1)
            if any(np.isclose(f1_val, ef, atol=1e-4) for ef in existing_f1):
                continue
            if group["logS_pred"].nunique(dropna=False) > 1:
                raise ValueError(
                    f"Conflicting fallback {model} predictions for curve "
                    f"{curve_index}, f1={f1}."
                )
            records.append(
                {
                    "curve_index": curve_index,
                    "model": model,
                    "f1": f1_val,
                    "logS_pred": float(group["logS_pred"].iloc[0]),
                }
            )

    def _append_few_shot_endpoints(records, curve_index, model, frame, row):
        """Append injected pure endpoints without the raw-isotherm point filter.

        MSol-FS includes its measured endpoint reconstruction rows with
        ``is_endpoint=True``. The explicit Figure 2 examples filter interior
        predictions to the exact raw temperature's compositions, so endpoints
        must be selected separately to extend that line to both pure solvents.
        """
        if frame is None or frame.empty or "is_endpoint" not in frame.columns:
            return
        existing_f1 = {
            r["f1"]
            for r in records
            if r["curve_index"] == curve_index and r["model"] == model
        }
        selected = frame[
            frame[SOLUTE_COLUMN].eq(row[SOLUTE_COLUMN])
            & frame[SOLVENT_SYSTEM_COLUMN].eq(row[SOLVENT_SYSTEM_COLUMN])
            & frame["temperature_K"].eq(row["temperature_K"])
            & frame["is_endpoint"]
        ]
        for f1, group in selected.groupby("f1", sort=True):
            f1_val = float(f1)
            if any(np.isclose(f1_val, ef, atol=1e-4) for ef in existing_f1):
                continue
            if group["logS_pred"].nunique(dropna=False) > 1:
                raise ValueError(
                    f"Conflicting endpoint {model} predictions for curve "
                    f"{curve_index}, f1={f1}."
                )
            records.append(
                dict(
                    curve_index=curve_index,
                    model=model,
                    f1=f1_val,
                    logS_pred=float(group["logS_pred"].iloc[0]),
                )
            )

    fallback_model = fallback_endpoint = fallback_fc = None
    fallback_measured = None

    def _fallback_msol(row):
        nonlocal fallback_model, fallback_endpoint
        if models_dir is None:
            return []
        if fallback_model is None:
            fold_dir = models_dir / "seed100_fold0"
            fallback_model = MSol.load(fold_dir)
            fallback_endpoint = AutoGluonEndpoint.load(fold_dir / "endpoint_autogluon")
        query = row.to_frame().T.copy()
        query = populate_endpoints(
            query,
            "autogluon",
            fc=fallback_endpoint,
            endpoint_columns=ENDPOINT_COLUMNS_SRC,
        )
        X = fallback_model.featurize(query, fit=False)
        j0, j1 = fallback_model.predict_j(X)
        return pooled_records(
            query, j0, j1, "test", fallback_model, J2=fallback_model.predict_j2(X)
        )

    def _fallback_msol_endpoints(row):
        """Zero-shot endpoint predictions for a visual-only MSol fallback curve."""
        if models_dir is None:
            return []
        if fallback_endpoint is None:
            _fallback_msol(row)
        temperature = float(row[TEMPERATURE_COLUMN])
        solute = row[SOLUTE_COLUMN]
        first, second = curve_solvents(row[SOLVENT_SYSTEM_COLUMN])
        predictions = fallback_endpoint.predict_endpoints(
            [(solute, first), (solute, second)], temperature
        )
        return [
            {"f1": 1.0, "logS_pred": predictions[(solute, first)]},
            {"f1": 0.0, "logS_pred": predictions[(solute, second)]},
        ]

    def _fallback_fusion_cycle(row, fractions=None):
        nonlocal fallback_fc
        if models_dir is None:
            return []
        if fallback_fc is None:
            fallback_fc = FusionCycle(
                backend=fusion_cycle_backend,
                url=FUSION_CYCLE_URL if fusion_cycle_backend == "http" else None,
                mixture_strategy="mixture",
                cache_path=FUSION_CYCLE_CACHE
                if fusion_cycle_backend == "http"
                else None,
            )
        first, second = curve_solvents(row[SOLVENT_SYSTEM_COLUMN])
        if fractions is None:
            fractions = np.asarray(row["f1"], dtype=float)
        else:
            fractions = np.asarray(fractions, dtype=float)
        points = pd.DataFrame(
            {
                SOLUTE_COLUMN: [row[SOLUTE_COLUMN]] * len(fractions),
                "solvent_smiles_1": [first] * len(fractions),
                "solvent_smiles_2": [second] * len(fractions),
                "mole_fraction_1": fractions,
                "mole_fraction_2": 1.0 - fractions,
                TEMPERATURE_COLUMN: [float(row[TEMPERATURE_COLUMN])] * len(fractions),
            }
        )
        return [
            {"f1": f1, "logS_pred": np.log10(max(value, 1e-30))}
            for f1, value in zip(points["mole_fraction_1"], fallback_fc.predict(points))
        ]

    def _fallback_fusion_cycle_endpoints(row):
        """Dedicated Fusion-Cycle pure-solvent predictions for curve endpoints."""
        nonlocal fallback_fc
        if models_dir is None or fusion_cycle_backend != "local":
            return []
        if fallback_fc is None:
            _fallback_fusion_cycle(row, fractions=[])
        solute = row[SOLUTE_COLUMN]
        first, second = curve_solvents(row[SOLVENT_SYSTEM_COLUMN])
        endpoints = fallback_fc.predict_endpoints(
            [(solute, first), (solute, second)], float(row[TEMPERATURE_COLUMN])
        )
        return [
            {"f1": 1.0, "logS_pred": endpoints[(solute, first)]},
            {"f1": 0.0, "logS_pred": endpoints[(solute, second)]},
        ]

    def _fallback_fusion_cycle_ref_ens(row, fractions=None):
        """Local Fusion Cycle mixture predictions anchored to pure support.

        This is the local counterpart of ``Fusion Cycle Ref-Ens``: calculate
        zero-shot pure endpoints for the solute's measured support, estimate its
        median log-space offset, then apply that offset to the local mixture
        predictions. It is used only when the cache-backed few-shot export lacks
        an editorial Figure 2 curve.
        """
        nonlocal fallback_measured
        if models_dir is None or fusion_cycle_backend != "local":
            return []
        if fallback_measured is None:
            _, fallback_measured = load_binary_fold_with_endpoints()
        if fallback_fc is None:
            _fallback_fusion_cycle(row)
        temperature = float(row[TEMPERATURE_COLUMN])
        solute = row[SOLUTE_COLUMN]
        support = [
            (solvent, value)
            for (support_solute, solvent, tbin), value in fallback_measured.items()
            if support_solute == solute and tbin == temperature and np.isfinite(value)
        ]
        if not support:
            return []
        endpoint_predictions = fallback_fc.predict_endpoints(
            [(solute, solvent) for solvent, _ in support], temperature
        )
        offsets = [
            value - endpoint_predictions[(solute, solvent)]
            for solvent, value in support
            if (solute, solvent) in endpoint_predictions
        ]
        if not offsets:
            return []
        offset = float(np.median(offsets))
        mixture = _fallback_fusion_cycle(row, fractions=fractions)
        return [
            {"f1": prediction["f1"], "logS_pred": prediction["logS_pred"] + offset}
            for prediction in mixture
        ]

    def _fallback_fusion_cycle_ref_ens_endpoints(row):
        """Reference-ensemble pure endpoints for the local Figure 2 fallback."""
        nonlocal fallback_measured
        if models_dir is None or fusion_cycle_backend != "local":
            return []
        if fallback_measured is None:
            _, fallback_measured = load_binary_fold_with_endpoints()
        if fallback_fc is None:
            _fallback_fusion_cycle(row, fractions=[])
        temperature = float(row[TEMPERATURE_COLUMN])
        solute = row[SOLUTE_COLUMN]
        first, second = curve_solvents(row[SOLVENT_SYSTEM_COLUMN])
        support = [
            (solvent, value)
            for (support_solute, solvent, tbin), value in fallback_measured.items()
            if support_solute == solute and tbin == temperature and np.isfinite(value)
        ]
        return [
            {
                "f1": 1.0,
                "logS_pred": fallback_fc.predict_reference_ensemble(
                    solute,
                    first,
                    [(s, v) for s, v in support if s != first],
                    temperature,
                ),
            },
            {
                "f1": 0.0,
                "logS_pred": fallback_fc.predict_reference_ensemble(
                    solute,
                    second,
                    [(s, v) for s, v in support if s != second],
                    temperature,
                ),
            },
        ]

    records = []
    for i, row in examples.iterrows():
        solute, s1, s2, temp = (
            row[SOLUTE_COLUMN],
            row["solvent_smiles_1"],
            row["solvent_smiles_2"],
            row.get("temperature_K"),
        )
        m = _binary_for_curve(msol, row)
        seed = fold = None
        if not m.empty and {"seed", "fold"}.issubset(m.columns):
            seed, fold = m[["seed", "fold"]].iloc[0]
            m = m[m["seed"].eq(seed) & m["fold"].eq(fold)]
        _append_binary(records, i, "MSol", m, row)
        if m.empty:
            _append_missing(records, i, "MSol", m, _fallback_msol(row))
            _append_missing(records, i, "MSol", m, _fallback_msol_endpoints(row))
        if not m.empty:
            existing_f1 = {
                r["f1"]
                for r in records
                if r["curve_index"] == i and r["model"] == "MSol"
            }
            for solvent, f1 in ((s1, 1.0), (s2, 0.0)):
                if not any(np.isclose(f1, ef, atol=1e-4) for ef in existing_f1):
                    value = _pure_logS_pred(
                        msol_pure, solute, solvent, temp, seed, fold
                    )
                    if value is not None:
                        records.append(
                            dict(curve_index=i, model="MSol", f1=f1, logS_pred=value)
                        )
        f = _binary_for_curve(fusion_cycle, row)
        if local_fusion_cycle is not None:
            f = local_fusion_cycle[
                local_fusion_cycle["curve_index"].eq(i)
                & local_fusion_cycle["model"].eq("Fusion Cycle")
            ]
            _append_preselected(records, i, "Fusion Cycle", f)
        else:
            _append_binary(records, i, "Fusion Cycle", f, row)
        if f.empty:
            _append_missing(records, i, "Fusion Cycle", f, _fallback_fusion_cycle(row))
        if not f.empty and fusion_cycle_backend != "local":
            existing_f1 = {
                r["f1"]
                for r in records
                if r["curve_index"] == i and r["model"] == "Fusion Cycle"
            }
            for solvent, f1 in ((s1, 1.0), (s2, 0.0)):
                if not any(np.isclose(f1, ef, atol=1e-4) for ef in existing_f1):
                    value = _pure_logS_pred(fc_pure, solute, solvent, temp)
                    if value is not None:
                        records.append(
                            dict(
                                curve_index=i,
                                model="Fusion Cycle",
                                f1=f1,
                                logS_pred=value,
                            )
                        )
        # The global Fusion-Cycle CSV can contain mixture predictions without the
        # matching pure-endpoint cache rows. Fill those endpoints locally even when
        # the interior curve was already available from the CSV.
        if fusion_cycle_backend == "local":
            _append_missing(
                records,
                i,
                "Fusion Cycle",
                f,
                _fallback_fusion_cycle_endpoints(row),
            )
        _append_binary(records, i, "MSol-FS", msol_fs, row)
        _append_few_shot_endpoints(records, i, "MSol-FS", msol_fs, row)
        ref_ens = _binary_for_curve(fc_refens, row)
        if local_fusion_cycle is not None:
            ref_ens = local_fusion_cycle[
                local_fusion_cycle["curve_index"].eq(i)
                & local_fusion_cycle["model"].eq("Fusion Cycle Ref-Ens")
            ]
            _append_preselected(records, i, "Fusion Cycle Ref-Ens", ref_ens)
        else:
            _append_binary(records, i, "Fusion Cycle Ref-Ens", ref_ens, row)
            if fusion_cycle_backend != "local":
                _append_few_shot_endpoints(
                    records, i, "Fusion Cycle Ref-Ens", fc_refens, row
                )
        if local_fusion_cycle is None and (
            ref_ens.empty
            or len(ref_ens["f1"].unique()) < len(np.unique(np.asarray(row["f1"])))
        ):
            _append_missing(
                records,
                i,
                "Fusion Cycle Ref-Ens",
                ref_ens,
                _fallback_fusion_cycle_ref_ens(row),
            )
        if fusion_cycle_backend == "local":
            _append_missing(
                records,
                i,
                "Fusion Cycle Ref-Ens",
                ref_ens,
                _fallback_fusion_cycle_ref_ens_endpoints(row),
            )
    result = pd.DataFrame.from_records(
        records, columns=["curve_index", "model", "f1", "logS_pred"]
    )
    if result.duplicated(["curve_index", "model", "f1"]).any():
        duplicates = result[
            result.duplicated(["curve_index", "model", "f1"], keep=False)
        ][["curve_index", "model", "f1"]]
        raise ValueError(
            "Duplicate example predictions remain after isotherm filtering: "
            f"{duplicates.to_dict('records')}."
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-n-pairs", type=int, default=TOP_N_PAIRS)
    parser.add_argument("--top-k-features", type=int, default=TOP_K_FEATURES)
    parser.add_argument("--n-example-curves", type=int, default=N_EXAMPLE_CURVES)
    parser.add_argument(
        "--local-fusion-cycle-predictions-path",
        type=Path,
        default=None,
        help=(
            "Direct local Fusion Cycle Figure 2b predictions, overriding cached "
            "Fusion Cycle overlays while leaving aggregate scores unchanged."
        ),
    )
    parser.add_argument(
        "--figure2-fusion-cycle-backend",
        choices=("http", "local"),
        default="http",
        help=(
            "Backend used only when an editorial Figure 2 zero-shot Fusion Cycle "
            "curve is absent from the anchored CV output."
        ),
    )
    parser.add_argument(
        "--figure2-fusion-cycle-predictions-path",
        type=Path,
        default=FUSION_CYCLE_PREDICTIONS_PATH,
        help=(
            "Fusion Cycle prediction CSV used for Figure 2 overlays. This may be "
            "an unanchored visual-coverage export while the CV metrics remain anchored."
        ),
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help=(
            "Saved seed-100 MSol fold models used only to fill missing zero-shot "
            "Figure 2 example overlays that the CV anchoring filter excluded."
        ),
    )
    parser.add_argument(
        "--importance-time-limit", type=int, default=IMPORTANCE_TIME_LIMIT
    )
    parser.add_argument("--importance-presets", type=str, default=IMPORTANCE_PRESETS)
    parser.add_argument(
        "--limit-curves",
        type=int,
        default=None,
        help="Subsample curves before fitting (fast smoke test).",
    )
    parser.add_argument(
        "--filter-a",
        type=float,
        default=None,
        help=(
            "Retain only Jouyban-Acree curves satisfying |J0| >= A * |J1| before "
            "computing descriptor analyses and curated examples."
        ),
    )
    parser.add_argument(
        "--msol-predictions-path",
        type=Path,
        default=MSOL_PREDICTIONS_PATH,
        help="MSol CV predictions used for the synergy confusion matrix.",
    )
    parser.add_argument(
        "--fusion-cycle-predictions-path",
        type=Path,
        default=FUSION_CYCLE_PREDICTIONS_PATH,
        help="Fusion-Cycle predictions used for the synergy confusion matrix.",
    )
    parser.add_argument(
        "--reuse-importance-path",
        type=Path,
        default=None,
        help="Reuse a cached J0 feature-importance CSV when skipping its refit.",
    )
    parser.add_argument(
        "--reuse-pdp-path",
        type=Path,
        default=None,
        help="Reuse a cached J0 partial-dependence CSV when skipping its refit.",
    )
    parser.add_argument(
        "--skip-confusion",
        action="store_true",
        help="Skip panel (b) (needs 01/03 CSVs).",
    )
    parser.add_argument(
        "--skip-importance",
        action="store_true",
        help="Skip panel (d)/(e)'s AutoGluon fit (slowest step).",
    )
    parser.add_argument(
        "--skip-pdp",
        action="store_true",
        help=(
            "Skip panel (f)'s 2D partial-dependence grid (reuses the "
            "panel (e) AutoGluon fit -- no extra fit, but adds a vectorized "
            "inference pass over --pdp-grid-size**2 * --pdp-background-sample "
            "rows). No effect if --skip-importance is also set."
        ),
    )
    parser.add_argument(
        "--skip-examples",
        action="store_true",
        help=(
            "Skip Figure 2 example-curve selection and prediction export. Useful when "
            "refreshing Figure 3's full-dataset analysis independently of optional "
            "four-series Figure 2 overlay coverage."
        ),
    )
    parser.add_argument(
        "--pdp-grid-size",
        type=int,
        default=PDP_GRID_SIZE,
        help="Grid points per axis for panel (f)'s 2D partial dependence.",
    )
    parser.add_argument(
        "--pdp-background-sample",
        type=int,
        default=PDP_BACKGROUND_SAMPLE,
        help="Background curves averaged over per grid cell for panel (f).",
    )
    parser.add_argument(
        "--example-solute-smiles",
        nargs="+",
        default=None,
        help="Select examples for exactly these solutes (SMILES).",
    )
    args = parser.parse_args()

    if not args.skip_examples and not args.example_solute_smiles:
        parser.error("Provide --example-solute-smiles or pass --skip-examples.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for source, name in (
        (args.reuse_importance_path, "j0_feature_importance.csv"),
        (args.reuse_pdp_path, "j0_partial_dependence.csv"),
    ):
        if source is not None:
            if not source.exists():
                raise FileNotFoundError(f"Cached reporting input not found: {source}")
            pd.read_csv(source).to_csv(OUTPUT_DIR / name, index=False)
            logger.info("Reused cached reporting input %s.", source)

    table, measured = build_labeled_curve_table(limit_curves=args.limit_curves)
    table = populate_endpoints(
        table,
        "experimental",
        measured=measured,
        endpoint_columns=ENDPOINT_COLUMNS_SRC,
    )
    example_table = table.copy()
    if args.filter_a is not None:
        before = len(table)
        table = filter_by_A(table, args.filter_a).reset_index(drop=True)
        logger.info(
            "Applied clean filter A=%.1f: retained %d/%d fitted curves.",
            args.filter_a,
            len(table),
            before,
        )
    allowed_solutes = None
    allowed_solute_order = None
    if args.example_solute_smiles:
        allowed_solute_order = [
            canonicalize_smiles(smiles, errors="error")
            for smiles in args.example_solute_smiles
        ]
        if len(set(allowed_solute_order)) != len(allowed_solute_order):
            raise ValueError("Example solutes must be distinct.")
        allowed_solutes = set(allowed_solute_order)
        missing = allowed_solutes - set(table[SOLUTE_COLUMN])
        if missing:
            raise ValueError(
                "Requested example solutes are absent: " + ", ".join(sorted(missing))
            )

    pair_df = compute_pair_synergy(table, top_n=args.top_n_pairs)
    pair_df.to_csv(OUTPUT_DIR / "pair_synergy.csv", index=False)
    logger.info("Saved %s", OUTPUT_DIR / "pair_synergy.csv")

    magnitude_df = table[
        [
            SOLUTE_COLUMN,
            SOLVENT_SYSTEM_COLUMN,
            "source",
            "J0",
            "J1",
            "logS1_fit",
            "logS2_fit",
            "synergy_fit",
            "synergy_experimental",
            "experimental_max_to_endpoint_ratio",
            "endpoint_gap_experimental",
            "synergy_label",
            "synergy_magnitude",
        ]
    ].dropna(subset=["synergy_label"])
    magnitude_df.to_csv(OUTPUT_DIR / "synergy_magnitude_vs_j.csv", index=False)
    logger.info("Saved %s", OUTPUT_DIR / "synergy_magnitude_vs_j.csv")

    if not args.skip_confusion:
        if (
            args.msol_predictions_path.exists()
            and args.fusion_cycle_predictions_path.exists()
        ):
            confusion_df = compute_synergy_confusion(
                args.msol_predictions_path, args.fusion_cycle_predictions_path
            )
            confusion_df.to_csv(OUTPUT_DIR / "synergy_confusion.csv", index=False)
            logger.info("Saved %s", OUTPUT_DIR / "synergy_confusion.csv")
        else:
            logger.warning(
                "Missing %s or %s; skipping panel (b) (run scripts/01 and "
                "scripts/03 first).",
                args.msol_predictions_path,
                args.fusion_cycle_predictions_path,
            )

    top_feature = None
    if not args.skip_importance:
        importance_df, top_feature, feature_frame, j0_predictor = (
            compute_j0_feature_importance(
                table,
                time_limit=args.importance_time_limit,
                presets=args.importance_presets,
                top_k=args.top_k_features,
            )
        )
        importance_df.to_csv(OUTPUT_DIR / "j0_feature_importance.csv", index=False)
        logger.info("Saved %s", OUTPUT_DIR / "j0_feature_importance.csv")
        if top_feature is not None:
            # feature_frame is row-aligned to table (same order); attach the
            # per-curve descriptor value under a fixed column name so panel (e)
            # can overlay it without needing to know which descriptor "won".
            table = table.reset_index(drop=True)
            table["top_descriptor_value"] = feature_frame[top_feature].to_numpy()
        if not args.skip_pdp:
            pdp_df, synergy_pdp_df = compute_j0_and_synergy_partial_dependence_2d(
                j0_predictor,
                feature_frame,
                n_grid=args.pdp_grid_size,
                background_sample=args.pdp_background_sample,
            )
            pdp_df.to_csv(OUTPUT_DIR / "j0_partial_dependence.csv", index=False)
            logger.info("Saved %s", OUTPUT_DIR / "j0_partial_dependence.csv")
            synergy_pdp_df.to_csv(
                OUTPUT_DIR / "closed_form_synergy_partial_dependence.csv", index=False
            )
            logger.info(
                "Saved %s",
                OUTPUT_DIR / "closed_form_synergy_partial_dependence.csv",
            )
    elif (OUTPUT_DIR / "j0_feature_importance.csv").exists():
        # Reuse a previously computed importance ranking (e.g. from an AIR run)
        # instead of refitting AutoGluon just to regenerate example curves --
        # featurizing is deterministic and cheap (no model fit). Panel (f)'s PDP
        # grid needs the fitted predictor itself (not just the cached importance
        # ranking), so it's skipped in this branch.
        cached_importance = pd.read_csv(OUTPUT_DIR / "j0_feature_importance.csv")
        top_feature = _top_molecular_descriptor(cached_importance)
        if top_feature is not None:
            feature_frame, _ = _compute_feature_frame(table)
            table = table.reset_index(drop=True)
            if top_feature in feature_frame.columns:
                table["top_descriptor_value"] = feature_frame[top_feature].to_numpy()
            else:
                logger.warning(
                    "Top feature %s not in featurized columns; skipping value assignment.",
                    top_feature,
                )
        logger.info(
            "Reused cached top descriptor for panel (e); panel (f)'s PDP grid "
            "needs a fitted predictor, run without --skip-importance to "
            "refresh it: %s",
            top_feature,
        )

    if args.skip_examples:
        logger.info("Skipping Figure 2 example-curve export (--skip-examples).")
        return

    examples = select_example_curves(
        example_table,
        n=args.n_example_curves,
        eligible_pairs=eligible_pairs_with_predictions(),
        allowed_solutes=allowed_solutes,
        allowed_solute_order=allowed_solute_order,
        require_concave=allowed_solute_order is None,
    )
    if allowed_solute_order is not None:
        expected = args.n_example_curves // len(allowed_solute_order)
        counts = examples[SOLUTE_COLUMN].value_counts().to_dict()
        if any(counts.get(solute, 0) != expected for solute in allowed_solute_order):
            raise ValueError(
                "Could not select the requested number of eligible synergistic curves "
                "for each requested solute."
            )
    if top_feature is not None:
        examples["top_descriptor_name"] = top_feature
    names = solute_name_map()
    examples["compound_name"] = examples[SOLUTE_COLUMN].map(names.get)
    full_frame = load_fold_frame()
    full_frame = add_fractions(full_frame)
    points = []
    for i, row in examples.iterrows():
        solute, system, tbin = (
            row[SOLUTE_COLUMN],
            row[SOLVENT_SYSTEM_COLUMN],
            row["temperature_K"],
        )
        raw_temperature = row.get("raw_temperature_K", tbin)
        exact_frame = full_frame[
            np.isclose(full_frame[TEMPERATURE_COLUMN], raw_temperature)
        ]
        binary_points = binary_replicate_points(
            exact_frame[exact_frame["solvent_smiles_2"].notna()]
        )
        pure_points = pure_replicate_points(exact_frame)
        s1, s2 = curve_solvents(system)
        raw_binary = binary_points.get((solute, system))
        if raw_binary is None or raw_binary.empty:
            raise ValueError(
                f"No raw binary replicate points for selected curve {solute}, {system}."
            )
        pure_s1 = pure_points.get((solute, s1), [])
        pure_s2 = pure_points.get((solute, s2), [])
        if not pure_s1 or not pure_s2:
            raise ValueError(
                f"No raw pure-endpoint replicates for selected curve {solute}, {system}."
            )
        for logS in pure_s2:
            points.append({"curve_index": i, "f1": 0.0, "logS": logS})
        for _, point in raw_binary.iterrows():
            points.append({"curve_index": i, "f1": point["f1"], "logS": point["logS"]})
        for logS in pure_s1:
            points.append({"curve_index": i, "f1": 1.0, "logS": logS})
        examples.at[i, "f1"] = raw_binary["f1"].to_numpy(dtype=float)
        examples.at[i, "logS"] = raw_binary["logS"].to_numpy(dtype=float)
    examples_out = examples.drop(columns=["f1", "logS"])
    examples_out.to_csv(OUTPUT_DIR / "example_curves.csv", index=False)
    pd.DataFrame(points).to_csv(OUTPUT_DIR / "example_curves_points.csv", index=False)
    logger.info("Saved %s", OUTPUT_DIR / "example_curves_points.csv")
    predictions_df = compute_example_predictions(
        examples,
        models_dir=args.models_dir,
        fusion_cycle_predictions_path=args.figure2_fusion_cycle_predictions_path,
        fusion_cycle_backend=args.figure2_fusion_cycle_backend,
        local_fusion_cycle_predictions_path=args.local_fusion_cycle_predictions_path,
    )
    predictions_df.to_csv(OUTPUT_DIR / "example_curves_predictions.csv", index=False)
    logger.info("Saved %s", OUTPUT_DIR / "example_curves_predictions.csv")
    logger.info("Saved %s", OUTPUT_DIR / "example_curves.csv")


if __name__ == "__main__":
    main()
