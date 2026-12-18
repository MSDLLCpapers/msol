"""Zero-shot 5x5 cross-validation writer for the ``MSol`` Jouyban-Acree model.

The canonical entry point: runs the zero-shot solute-grouped cross-validation for
:class:`msol.models.MSol` (regresses J0/J1; the curve is reconstructed from
single-solvent endpoints) and writes pooled test predictions plus overlay-fold
grid lines. AutoGluon is the default estimator. A complete four-flag ``--rf-*``
profile selects standalone sklearn random forests for both J and endpoint fits;
it requires classifier-off ``--synergy-boost 1.0`` and skips final parity fits.
The shared loaders live in :mod:`msol.pipeline`.

Cross-validation:
    :func:`msol.pipeline.zero_shot_cv_folds` yields ``(seed, fold, train_idx,
    test_idx)`` for a shuffled GroupKFold over solutes -- whole solutes are held out,
    so every test curve is genuinely zero-shot. Iterating ``CV_SEEDS`` x
    ``CV_N_FOLDS`` gives the 25 test partitions that drive the model comparison. The
    TRAIN side is concave-filtered with ``TRAIN_FILTER_A``; each side gets its
    endpoints populated independently.

Endpoint sources (train vs. test):
    - ``TRAIN_ENDPOINT_SOURCE`` -- endpoints used to reconstruct/fit the training
      curves (measured ``"experimental"`` pure-solvent endpoints by default).
    - ``TEST_ENDPOINT_SOURCE`` -- endpoints used at prediction time on the held-out
      solutes (zero-shot ``"autogluon"`` endpoints by default: an AutoGluon regressor
      refit per fold on the train solutes' pure-solvent measurements).
    Both accept any :func:`msol.pipeline.populate_endpoints` source: ``fitted`` /
    ``experimental`` / ``fusion_cycle`` / ``fc_reference_ensemble`` / ``autogluon``.
    ``autogluon`` fits a per-fold :class:`msol.models.AutoGluonEndpoint` (server-free,
    no bias offset); ``fusion_cycle`` uses the HTTP backend (torch runs server-side,
    CSV-cached, with a leakage-safe bias offset); ``fc_reference_ensemble`` uses the
    local Fusion-Cycle library backend.
    For standalone RF, ``autogluon`` remains the internal endpoint-source selector
    and ``MSol`` the prediction-series family identity. The signed
    ``estimator_backend='random_forest'`` records the actual implementation; no
    AutoGluon estimator is fitted or imported in that mode. Endpoints are still
    fitted exclusively on this fold's selected training solutes' pure rows.

Test-only cohort:
    If the snapshot contains ``proprietary_hte`` rows (not released with the
    paper), :data:`msol.constants.TEST_ONLY_SOURCE` forces every one of its
    solutes to be test-only in every one of the 25 CV folds -- so this cohort is scored
    zero-shot as part of the normal CV loop, with no separate held-out fit needed.
    A single extra MSol fit on the full fittable pool (train endpoints,
    ``TRAIN_FILTER_A``) produces the train-side series for the parity plot.

Outputs:
    data/07_model_output/msol_cv_predictions.csv  (pooled per-point test rows, 25 folds)
    data/07_model_output/msol_cv_grid.csv         (overlay-fold MSol + FC grid lines)
    data/08_reporting/train_msol/parity.png       (train vs. CV-test parity)

Run from the repo root with the working env:
    uv run python scripts/01_train_msol.py
"""

import argparse
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from msol.constants import (
    ANCHOR_FILTER,
    ANCHOR_HI,
    ANCHOR_LO,
    CV_N_FOLDS,
    CV_SEEDS,
    ENDPOINT_COLUMNS_SRC,
    FRACTION_COLUMNS,
    FUSION_CYCLE_CACHE,
    FUSION_CYCLE_URL,
    GRID_STEP,
    MODEL_OUTPUT_DIR,
    MOLE_FRACTION_COLUMNS,
    MSOL_CV_MODELS_DIR,
    OVERLAY_FOLD,
    OVERLAY_SEED,
    REPORTING_DIR,
    SHAPE_FILTER_TOLERANCE,
    SOLUTE_COLUMN,
    SYNERGY_BOOST,
    TEST_ENDPOINT_CALIBRATION,
    TEST_ENDPOINT_SOURCE,
    TEST_ONLY_SOURCE,
    TRAIN_ENDPOINT_SOURCE,
    TRAIN_FILTER_A,
    USE_ENDPOINTS_AS_FEATURES,
    USE_J2,
    VOLUME_FRACTION_COLUMNS,
    WEIGHT_FRACTION_COLUMNS,
)
from msol.jouyban_acree import curve_solvents
from msol.metrics import parity_metrics, synergy_label
from msol.models import (
    AutoGluonEndpoint,
    FusionCycle,
    MSol,
    production_msol,
)
from msol.paper_workflow.provenance import (
    load_manifest,
    verify_model_provenance,
    write_model_provenance,
)
from msol.paper_workflow.stages import (
    add_training_profile_arguments,
    autogluon_fit_kwargs,
    profile_training_settings,
    training_profile_from_flags,
    validate_signed_training_profile,
    validate_training_profile,
)
from msol.paper_workflow.staging import stage_publication_inputs
from msol.pipeline import (
    apply_endpoint_calibration,
    filter_above_pure,
    filter_anchored,
    fit_curve_table,
    fit_endpoint_offset,
    fusion_cycle_grid_records,
    grid_records,
    load_binary_fold_with_endpoints,
    load_fold_frame,
    pooled_records,
    populate_endpoints,
    pure_endpoint_frame,
    temperature_bin,
    test_only_solute_set,
    zero_shot_cv_folds,
)
from msol.plots import (
    COLORS,
    create_parity_plot,
    plot_train_test_parity,
    setup_plotting_style,
)
from msol.random_forest import (
    add_rf_training_arguments,
    rf_training_from_flags,
    rf_training_settings,
    validate_rf_training,
)

load_dotenv()
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# --- Experiment knobs ---------------------------------------------------------
# The tuned MSol pipeline (endpoint sources, calibration, filter strength, J
# shrinkage/dead-zone, descriptor prune, solute features) lives in msol.constants
# so scripts 01 and 06 reconstruct curves identically; the CLI below overrides the
# ones worth sweeping per-run.
# Export the Fusion-Cycle overlay line (needs the server or the shipped cache).
EXPORT_FUSION_CYCLE_GRID = True

ENDPOINT_SOURCES = [
    "fitted",
    "experimental",
    "fusion_cycle",
    "fc_reference_ensemble",
    "autogluon",
]
# Endpoint sources needing the leakage-safe FC bias offset (FC over-predicts pure
# solubility). The AutoGluon source is trained on measured data in the right units,
# so it runs uncalibrated.
FC_CALIBRATED_SOURCES = {"fusion_cycle", "fc_reference_ensemble"}

REPORT_DIR = REPORTING_DIR / "train_msol"


def _clear_autogluon_models(path: str = "AutogluonModels") -> None:
    """Remove AutoGluon's on-disk fit dirs (predictors are used in-process only)."""
    shutil.rmtree(path, ignore_errors=True)


def _http_fusion_cycle() -> FusionCycle:
    """The HTTP Fusion-Cycle model (torch runs server-side, CSV-cached)."""
    return FusionCycle(
        backend="http",
        url=FUSION_CYCLE_URL,
        mixture_strategy="mixture",
        cache_path=FUSION_CYCLE_CACHE,
    )


def _fc_for_source(source: str, http_fc, local_fc):
    """Pick the FusionCycle instance a given endpoint source needs (or None).

    The ``"autogluon"`` source has no pre-built model here -- it is fit per fold on
    the fold's train solutes (see :func:`_fit_autogluon_endpoint`), so this returns
    None for it and the caller supplies the per-fold model.
    """
    if source == "fusion_cycle":
        return http_fc
    if source == "fc_reference_ensemble":
        return local_fc
    return None


def _fit_autogluon_endpoint(
    endpoint_frame: pd.DataFrame, solutes, *, rf_training=None, **fit_kwargs
) -> AutoGluonEndpoint:
    """Fit the selected endpoint estimator on the pure rows of ``solutes`` only.

    Restricting the training frame to the fold's train solutes keeps the held-out
    endpoints genuinely zero-shot.
    """
    sub = endpoint_frame[endpoint_frame[SOLUTE_COLUMN].isin(set(solutes))].reset_index(
        drop=True
    )
    if sub.empty:
        raise ValueError("No pure-solvent rows for required endpoint fit")
    logger.info(
        "Fitting %s endpoint model on %d pure rows over %d train solutes.",
        "random_forest" if rf_training is not None else "autogluon",
        len(sub),
        sub[SOLUTE_COLUMN].nunique(),
    )
    return AutoGluonEndpoint(rf_training=rf_training).fit(sub, **fit_kwargs)


def _pure_ag_records(
    test_table: pd.DataFrame,
    measured: dict,
    ag_ep: AutoGluonEndpoint,
    seed: int,
    fold: int,
    required: bool = False,
) -> list[dict]:
    """Pure-solvent prediction rows for test solutes using the per-fold AG endpoint."""
    test_solutes = set(test_table[SOLUTE_COLUMN].unique())
    by_tbin: dict[float, list[tuple[str, str]]] = {}
    truth: dict[tuple[str, str, float], float] = {}
    for (solute, solvent, tbin), logS in measured.items():
        if solute not in test_solutes:
            continue
        by_tbin.setdefault(tbin, []).append((solute, solvent))
        truth[(solute, solvent, tbin)] = logS
    records = []
    for tbin, pairs in by_tbin.items():
        preds = ag_ep.predict_endpoints(pairs, tbin)
        for solute, solvent in pairs:
            logS_pred = preds.get((solute, solvent))
            logS_true = truth[(solute, solvent, tbin)]
            if logS_pred is None or not np.isfinite(logS_pred):
                if required:
                    raise RuntimeError(
                        f"Missing/nonfinite AG endpoint in seed={seed} fold={fold}: {solute}, {solvent}, {tbin}."
                    )
                continue
            records.append(
                {
                    "seed": seed,
                    "fold": fold,
                    "dataset": "test",
                    "compound_id": np.nan,
                    "solute_smiles": solute,
                    "solvent_system": solvent,
                    "temperature_K": float(tbin),
                    "f1": 1.0,
                    "mf1": 1.0,
                    "logS_true": float(logS_true),
                    "logS_pred": float(logS_pred),
                    "measurement_type": "pure",
                    "series": "MSol",
                }
            )
    return records


def _j_parity_rows(
    test_table: pd.DataFrame,
    J0_pred: np.ndarray,
    J1_pred: np.ndarray,
    J2_pred: np.ndarray | None,
    seed: int,
    fold: int,
    use_j2: bool,
    J0_pred_raw: np.ndarray | None = None,
    J1_pred_raw: np.ndarray | None = None,
    J2_pred_raw: np.ndarray | None = None,
) -> list[dict]:
    """Per-curve predicted-vs-fitted J records (J0, J1, and J2 when enabled).

    The truth is each curve's own least-squares JA fit (``J0``/``J1``/``J2`` columns
    on the curve table); ``*_pred`` is the model's regressed + *shrunk* J (what
    production uses). ``*_pred_raw`` is the same regressor output *before* the
    shrinkage/dead-zone flattening, so the parity CSV can separate the deliberate
    shrinkage artifact from the true (unshrunk) learnable signal.
    """
    rows = []
    for i, (_, row) in enumerate(test_table.iterrows()):
        rec = {
            "seed": seed,
            "fold": fold,
            "solute_smiles": row[SOLUTE_COLUMN],
            "J0_true": float(row["J0"]),
            "J0_pred": float(J0_pred[i]),
            "J1_true": float(row["J1"]),
            "J1_pred": float(J1_pred[i]),
        }
        if J0_pred_raw is not None:
            rec["J0_pred_raw"] = float(J0_pred_raw[i])
        if J1_pred_raw is not None:
            rec["J1_pred_raw"] = float(J1_pred_raw[i])
        if use_j2 and J2_pred is not None and "J2" in test_table.columns:
            rec["J2_true"] = float(row["J2"])
            rec["J2_pred"] = float(J2_pred[i])
            if J2_pred_raw is not None:
                rec["J2_pred_raw"] = float(J2_pred_raw[i])
        rows.append(rec)
    return rows


def _endpoint_parity_rows(
    test_table: pd.DataFrame,
    measured: dict,
    seed: int,
    fold: int,
) -> list[dict]:
    """Per-endpoint predicted-vs-measured single-solvent records for a test fold.

    The predicted endpoints are the source-populated ``ENDPOINT_COLUMNS_SRC`` values
    (e.g. the per-fold AutoGluon endpoints); the truth is the measured pure-solvent
    solubility keyed by ``(solute, solvent, tbin)``. Endpoints without a measurement
    are skipped (nothing to score against).
    """
    e1_col, e2_col = ENDPOINT_COLUMNS_SRC
    has_temp = "temperature_K" in test_table.columns
    rows = []
    for _, row in test_table.iterrows():
        first, second = curve_solvents(row["solvent_system"])
        tval = row["temperature_K"] if has_temp else None
        tbin = float(temperature_bin(np.array([tval]))[0]) if tval is not None else None
        for solvent, pred in ((first, row[e1_col]), (second, row[e2_col])):
            truth = measured.get((row[SOLUTE_COLUMN], solvent, tbin))
            if truth is None or not np.isfinite(pred):
                continue
            rows.append(
                {
                    "seed": seed,
                    "fold": fold,
                    "solute_smiles": row[SOLUTE_COLUMN],
                    "solvent_smiles": solvent,
                    "logS_true": float(truth),
                    "logS_pred": float(pred),
                }
            )
    return rows


def _emit_j_parity(
    j_df: pd.DataFrame, use_j2: bool, report_dir: Path = REPORT_DIR
) -> None:
    """Write per-J parity PNGs + a metrics CSV over all CV test curves.

    For each param we score two variants against the same unshrunk fitted truth:
    ``shrunk`` (the ``*_pred`` columns — what production emits, so R^2/RMSE carry the
    deliberate shrinkage penalty) and ``raw`` (the ``*_pred_raw`` columns — the bare
    regressor output). Spearman is identical across variants (shrinkage is monotone),
    so the ``raw`` rows reveal the true learnable signal and the shrunk-vs-raw gap
    isolates the shrinkage artifact.
    """
    if j_df.empty:
        logger.warning("No J parity rows collected; skipping J parity outputs.")
        return
    import matplotlib.pyplot as plt

    params = ["J0", "J1"] + (["J2"] if use_j2 and "J2_true" in j_df.columns else [])
    variants = [("shrunk", "", "primary"), ("raw", "_raw", "secondary")]
    metrics_rows = []
    for p in params:
        yt = j_df[f"{p}_true"].to_numpy(dtype=float)
        for variant, suffix, color in variants:
            pred_col = f"{p}_pred{suffix}"
            if pred_col not in j_df.columns:
                continue
            yp = j_df[pred_col].to_numpy(dtype=float)
            m = parity_metrics(yt, yp)
            metrics_rows.append({"param": p, "variant": variant, **m})
            setup_plotting_style()
            ax = create_parity_plot(
                yt,
                yp,
                title=f"{p} parity — {variant} (CV test, {len(yt)} curves)",
                color=COLORS[color],
                log_scale=False,
                label=p,
            )
            png = report_dir / f"parity_{p}{suffix}.png"
            ax.figure.savefig(png, dpi=300, bbox_inches="tight")
            plt.close(ax.figure)
            logger.info("Saved %s", png)
    pd.DataFrame(metrics_rows).to_csv(report_dir / "j_parity_metrics.csv", index=False)
    logger.info("Saved %s", report_dir / "j_parity_metrics.csv")


def _emit_endpoint_parity(ep_df: pd.DataFrame, report_dir: Path = REPORT_DIR) -> None:
    """Write the single-solvent endpoint parity PNG + a metrics CSV (log RMSE, bias)."""
    if ep_df.empty:
        logger.warning("No endpoint parity rows collected; skipping endpoint parity.")
        return
    yt = ep_df["logS_true"].to_numpy(dtype=float)
    yp = ep_df["logS_pred"].to_numpy(dtype=float)
    m = parity_metrics(yt, yp)
    bias = float(np.mean(yp - yt))
    rmse_log = float(np.sqrt(np.mean((yp - yt) ** 2)))
    setup_plotting_style()
    ax = create_parity_plot(
        yt,
        yp,
        title=f"Single-solvent endpoint parity ({len(yt)} endpoints)",
        color=COLORS["secondary"],
        log_scale=False,
        label="log10(mol/L)",
    )
    ax.figure.savefig(report_dir / "parity_endpoints.png", dpi=300, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(ax.figure)
    logger.info("Saved %s", report_dir / "parity_endpoints.png")
    pd.DataFrame(
        [{**m, "rmse_log": rmse_log, "bias": bias, "n_endpoints": len(yt)}]
    ).to_csv(report_dir / "endpoint_parity_metrics.csv", index=False)
    logger.info("Saved %s", report_dir / "endpoint_parity_metrics.csv")


def fit_msol_fold(
    train_table: pd.DataFrame,
    use_endpoints_as_features: bool,
    use_j2: bool,
    fraction_columns: tuple[str, str] = FRACTION_COLUMNS,
    *,
    synergy_boost: float = SYNERGY_BOOST,
    rf_training=None,
    **fit_kwargs,
):
    """Featurize + fit one MSol on a fold's train curves. Returns ``(model, X_train)``.

    Factored out of the CV loop so the fitted model can be both used for the fold's
    zero-shot test predictions and saved to disk (the few-shot track in script 05
    reloads these per-fold J-models rather than refitting).
    """
    model = production_msol(
        use_endpoints_as_features=use_endpoints_as_features,
        use_j2=use_j2,
        fraction_columns=fraction_columns,
        synergy_boost=synergy_boost,
        rf_training=rf_training,
    )
    X_train = model.featurize(train_table, fit=True)
    required_heads = 2 + int(use_j2)
    if synergy_boost != 1.0:
        labels = {
            synergy_label(np.asarray(f1, float), np.asarray(logS, float))
            for f1, logS in zip(train_table["f1"], train_table["logS"])
        }
        required_heads += int(
            1 in labels and any(label not in (None, 1) for label in labels)
        )
    model.fit(train_table, X_train=X_train, **fit_kwargs)
    targets = {"J0", "J1", "J2"} if use_j2 else {"J0", "J1"}
    if (
        set(model._predictors) != targets
        or any(predictor is None for predictor in model._predictors.values())
        or (required_heads > len(targets) and model._synergy_clf is None)
    ):
        raise RuntimeError("Fold completed with required MSol fits missing")
    return model, X_train


def main(
    seeds: list[int] = CV_SEEDS,
    folds: list[int] | None = None,
    n_folds: int = CV_N_FOLDS,
    train_endpoint_source: str = TRAIN_ENDPOINT_SOURCE,
    test_endpoint_source: str = TEST_ENDPOINT_SOURCE,
    test_endpoint_calibration: str = TEST_ENDPOINT_CALIBRATION,
    train_filter_a: float = TRAIN_FILTER_A,
    fraction_type: str = "volume",
    filter_tolerance: float = SHAPE_FILTER_TOLERANCE,
    use_endpoints_as_features: bool = USE_ENDPOINTS_AS_FEATURES,
    export_fusion_cycle_grid: bool = EXPORT_FUSION_CYCLE_GRID,
    anchor_filter: bool = ANCHOR_FILTER,
    anchor_lo: float = ANCHOR_LO,
    anchor_hi: float = ANCHOR_HI,
    limit: int | None = None,
    use_j2: bool = USE_J2,
    save_models: bool = True,
    skip_final_parity: bool = False,
    output_dir: Path = MODEL_OUTPUT_DIR,
    models_dir: Path = MSOL_CV_MODELS_DIR,
    report_dir: Path = REPORT_DIR,
    endpoint_models_dir: Path | None = None,
    publication_manifest: Path | None = None,
    synergy_boost: float = SYNERGY_BOOST,
    ag_training=None,
    rf_training=None,
    saved_models_dir: Path | None = None,
) -> None:
    ag_training = validate_training_profile(ag_training)
    rf_training = validate_rf_training(rf_training)
    if saved_models_dir is not None and (
        publication_manifest is not None
        or endpoint_models_dir is not None
        or ag_training is not None
        or rf_training is not None
        or save_models
        or not skip_final_parity
        or export_fusion_cycle_grid
    ):
        raise ValueError(
            "--evaluate-saved-models only scores existing folds; combine it with "
            "--no-save-models --skip-final-parity --no-fusion-cycle-grid and no "
            "training or publication options"
        )
    if ag_training is not None and rf_training is not None:
        raise ValueError("ag_training and rf_training are mutually exclusive")
    if rf_training is not None and (
        synergy_boost != 1.0
        or train_endpoint_source != "experimental"
        or test_endpoint_source != "autogluon"
        or endpoint_models_dir is not None
    ):
        raise ValueError(
            "RF MSol requires classifier-off experimental training endpoints and train-only RF test endpoints"
        )
    if ag_training is not None or rf_training is not None:
        if (
            len(seeds) != 1
            or folds is None
            or len(folds) != 1
            or not 0 <= folds[0] < n_folds
        ):
            raise ValueError(
                "Explicit training profile requires exactly one valid seed/fold cell"
            )
        if not skip_final_parity or export_fusion_cycle_grid:
            raise ValueError(
                "Profiled fold training requires --skip-final-parity and --no-fusion-cycle-grid"
            )
    manifest = None
    if publication_manifest is not None:
        stage_publication_inputs(publication_manifest)
        manifest = load_manifest(publication_manifest)
        validate_signed_training_profile(manifest, ag_training)
        signed_rf_training = validate_rf_training(
            manifest.get("settings", {}).get("baseline", {}).get("rf_training")
        )
        if rf_training != signed_rf_training:
            raise ValueError(
                "RF invocation profile differs from signed publication profile"
            )
        if train_endpoint_source == "fitted" and endpoint_models_dir is None:
            raise ValueError(
                "Publication fitted-train ablation requires saved baseline endpoint reuse."
            )
        if not (
            fraction_type == "volume"
            and filter_tolerance == 0.05
            and train_filter_a > 0
            and test_endpoint_source == "autogluon"
            and train_endpoint_source in {"experimental", "fitted"}
            and use_endpoints_as_features
            and not use_j2
            and not anchor_filter
            and save_models
            and limit is None
            and skip_final_parity
            and not export_fusion_cycle_grid
        ):
            raise ValueError(
                "Publication MSol requires the pinned volume/shape-gated, unanchored saved-fold configuration without final fits or FC grids."
            )
        expected_settings = profile_training_settings(
            {
                "fraction_type": fraction_type,
                "shape_filter_tolerance": filter_tolerance,
                "train_endpoint_source": "experimental",
                "test_endpoint_source": test_endpoint_source,
                "use_endpoints_as_features": use_endpoints_as_features,
                "use_j2": use_j2,
                "anchor_filter": anchor_filter,
                "degree": 1,
                "synergy_boost": synergy_boost,
            },
            ag_training,
        )
        expected_settings = rf_training_settings(expected_settings, rf_training)
        resolved_rf_settings = None
        if rf_training is not None:
            from msol.paper_workflow.preflight import training_settings

            resolved_rf_settings = training_settings(
                {"synergy_boost": synergy_boost}, ag_training, rf_training
            )["msol"]
        for entry in manifest["folds"]:
            pinned_settings = entry["training_settings"]["msol"]
            if (
                resolved_rf_settings is not None
                and pinned_settings != resolved_rf_settings
            ):
                raise ValueError(
                    "MSol scientific settings differ from resolved RF publication settings"
                )
            if (
                rf_training_settings(
                    profile_training_settings(pinned_settings, ag_training), rf_training
                )
                != pinned_settings
            ):
                raise ValueError(
                    "MSol signed profile settings differ from resolved training controls"
                )
            if any(
                pinned_settings.get(key) != value
                for key, value in expected_settings.items()
            ):
                raise ValueError(
                    "MSol invocation differs from publication baseline training settings."
                )
    if endpoint_models_dir is not None and manifest is None:
        raise ValueError("Endpoint reuse requires --publication-manifest provenance.")
    output_dir = Path(output_dir)
    models_dir = Path(models_dir)
    report_dir = Path(report_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    if fraction_type == "weight":
        fraction_columns = WEIGHT_FRACTION_COLUMNS
    elif fraction_type == "mole":
        fraction_columns = MOLE_FRACTION_COLUMNS
    else:
        fraction_columns = VOLUME_FRACTION_COLUMNS

    seeds = list(seeds)
    fold_filter = None if folds is None else set(folds)
    logger.info(
        "CV subset: seeds=%s folds=%s (of %d).",
        seeds,
        "all" if fold_filter is None else sorted(fold_filter),
        n_folds,
    )
    logger.info(
        "Endpoint sources: train=%s, held-out test=%s, fraction_type=%s.",
        train_endpoint_source,
        test_endpoint_source,
        fraction_type,
    )

    # --- Fittable binary curves + measured endpoints. The CV pool is every
    # fittable curve (NOT concave-filtered), so held-out test curves are unfiltered
    # by shape; the shape filter (no dipping below pure solubilities) is applied
    # to the TRAIN side only. Endpoints come from the full snapshot frame
    # (load_binary_fold strips the pure-solvent rows they live in); the same
    # measured endpoints anchor the JA fit's logS1/logS2 (see fit_curve_table's
    # pure_endpoints param) so J0/J1/ja_concave are computed against real
    # pure-solvent values wherever available, not a curve-fit extrapolation.
    # When the J2 experiment is on, fit the JA curves at degree 2 so a true ``J2``
    # target column is available for the third regressor; otherwise the default
    # 4-param fit (J2 identically 0) keeps the baseline byte-for-byte unchanged.
    ja_degree = 2 if use_j2 else 1
    binary, measured = load_binary_fold_with_endpoints()
    clean = fit_curve_table(
        binary,
        degree=ja_degree,
        pure_endpoints=measured,
        fraction_columns=fraction_columns,
        shape_tolerance=filter_tolerance,
    )
    if len(clean) < 10:
        raise RuntimeError(f"Only {len(clean)} fittable curves; not enough to train.")
    # proprietary_hte solutes are forced test-only in every fold (target distribution,
    # never trained on). Computed from `binary` (still has `source`; fit_curve_table drops it).
    test_only_solutes = test_only_solute_set(binary)
    logger.info(
        "Forcing %d %s solutes test-only across all folds.",
        len(test_only_solutes),
        TEST_ONLY_SOURCE,
    )

    # --- Fusion-Cycle models: one HTTP fc if either source is fusion_cycle, one
    # local fc if either source is fc_reference_ensemble.
    sources = {train_endpoint_source, test_endpoint_source}
    http_fc = _http_fusion_cycle() if "fusion_cycle" in sources else None
    local_fc = (
        FusionCycle(backend="local") if "fc_reference_ensemble" in sources else None
    )
    train_fc = _fc_for_source(train_endpoint_source, http_fc, local_fc)
    test_fc = _fc_for_source(test_endpoint_source, http_fc, local_fc)

    # --- AutoGluon endpoint source: measured pure-solvent training frame (from the
    # full snapshot, since load_binary_fold drops pure rows). Always built — the
    # per-fold AG endpoint is used for pure-solvent predictions regardless of
    # test_endpoint_source.
    endpoint_frame = pure_endpoint_frame(load_fold_frame())

    # Optional cap on the CV pool (curve-for-curve aligned with 02/03's --limit) for
    # fast fractional runs; head() keeps the same first-N curves across producers.
    if limit is not None:
        clean = clean.head(limit).reset_index(drop=True)
        logger.info("Limited CV pool to the first %d curves.", len(clean))

    grid = np.arange(0.0, 1.0 + GRID_STEP / 2, GRID_STEP)
    pooled: list[dict] = []
    gridrec: list[dict] = []
    if save_models:
        models_dir.mkdir(parents=True, exist_ok=True)
    # Per-curve J parity (predicted vs the curve's fitted J) and per-endpoint
    # single-solvent parity (predicted endpoint vs measured), accumulated over folds.
    j_parity: list[dict] = []
    endpoint_parity: list[dict] = []

    requested = {
        (seed, fold)
        for seed in seeds
        for fold in (range(n_folds) if folds is None else folds)
    }
    completed = set()
    # --- Zero-shot 5x5 cross-validation over solutes.
    for seed, fold, train_idx, test_idx in zero_shot_cv_folds(
        clean, seeds, n_folds, test_only_solutes=test_only_solutes
    ):
        if fold_filter is not None and fold not in fold_filter:
            continue
        train_table = clean.iloc[train_idx].reset_index(drop=True)
        test_table = clean.iloc[test_idx].reset_index(drop=True)
        if manifest is not None:
            pinned_folds = [
                entry
                for entry in manifest["folds"]
                if entry["seed"] == seed and entry["fold"] == fold
            ]
            if len(pinned_folds) != 1:
                raise ValueError(
                    f"Publication requires one requested fold seed={seed} fold={fold}."
                )
            pinned_fold = pinned_folds[0]
            for side, table in (("train", train_table), ("test", test_table)):
                actual = set(table[SOLUTE_COLUMN])
                expected = set(pinned_fold[f"{side}_solutes"])
                if actual != expected:
                    raise ValueError(
                        f"Publication {side} identities differ in seed={seed} fold={fold}: "
                        f"missing={sorted(expected - actual)} extra={sorted(actual - expected)}."
                    )
            if set(train_table[SOLUTE_COLUMN]) & (
                set(test_table[SOLUTE_COLUMN]) | test_only_solutes
            ):
                raise ValueError(
                    f"Publication training overlaps held-out/proprietary solutes in seed={seed} fold={fold}."
                )
        if train_filter_a > 0:
            train_table = filter_above_pure(train_table, tolerance=filter_tolerance)
        if manifest is not None:
            actual = set(train_table[SOLUTE_COLUMN])
            expected = set(pinned_fold["training_solutes"]["msol"])
            if actual != expected:
                raise ValueError(
                    f"Publication MSol training identities differ in seed={seed} fold={fold}: "
                    f"missing={sorted(expected - actual)} extra={sorted(actual - expected)}."
                )
        if anchor_filter:
            test_table = filter_anchored(test_table, anchor_lo, anchor_hi)

        if (ag_training is not None or rf_training is not None) and len(
            train_table
        ) < 5:
            raise RuntimeError(
                f"Required profile fold seed={seed} fold={fold} has fewer than five train curves."
            )
        # Reuse the strict baseline endpoint artifact when supplied; otherwise fit
        # only on this fold's selected training solutes. The same endpoint also
        # supplies raw pure-solvent predictions independent of the curve source.
        saved_fold_dir = (
            None
            if saved_models_dir is None
            else Path(saved_models_dir) / f"seed{seed}_fold{fold}"
        )
        if saved_fold_dir is not None:
            fold_ag_ep = AutoGluonEndpoint.load(saved_fold_dir / "endpoint_autogluon")
        elif endpoint_models_dir is not None:
            endpoint_fold_dir = Path(endpoint_models_dir) / f"seed{seed}_fold{fold}"
            verify_model_provenance(manifest, "msol", seed, fold, endpoint_fold_dir)
            fold_ag_ep = AutoGluonEndpoint.load(
                endpoint_fold_dir / "endpoint_autogluon"
            )
            if getattr(fold_ag_ep, "_offsets", None):
                raise ValueError(
                    "Endpoint reuse requires unanchored baseline AG endpoints."
                )
        else:
            endpoint_fit_kwargs = (
                {} if rf_training is not None else autogluon_fit_kwargs(ag_training)
            )
            fold_ag_ep = _fit_autogluon_endpoint(
                endpoint_frame,
                set(train_table[SOLUTE_COLUMN]),
                rf_training=rf_training,
                **endpoint_fit_kwargs,
            )
            if (
                ag_training is not None or rf_training is not None
            ) and fold_ag_ep._predictor is None:
                raise RuntimeError("Required endpoint fit is missing")
        fold_test_fc = fold_ag_ep if test_endpoint_source == "autogluon" else test_fc
        fold_train_fc = fold_ag_ep if train_endpoint_source == "autogluon" else train_fc

        train_table = populate_endpoints(
            train_table,
            train_endpoint_source,
            measured=measured,
            fc=fold_train_fc,
            endpoint_columns=ENDPOINT_COLUMNS_SRC,
        )
        test_table = populate_endpoints(
            test_table,
            test_endpoint_source,
            measured=measured,
            fc=fold_test_fc,
            endpoint_columns=ENDPOINT_COLUMNS_SRC,
        )
        train_endpoints = train_table[list(ENDPOINT_COLUMNS_SRC)].to_numpy(dtype=float)
        if manifest is not None and (
            np.isinf(train_endpoints).any()
            or (
                train_endpoint_source != "experimental"
                and not np.isfinite(train_endpoints).all()
            )
        ):
            raise RuntimeError(
                f"Nonfinite required train endpoint prediction in seed={seed} fold={fold}."
            )
        if (
            manifest is not None
            and not np.isfinite(
                test_table[list(ENDPOINT_COLUMNS_SRC)].to_numpy(dtype=float)
            ).all()
        ):
            raise RuntimeError(
                f"Missing/nonfinite required test endpoint in seed={seed} fold={fold}."
            )
        if (
            test_endpoint_calibration != "none"
            and fold_test_fc is not None
            and test_endpoint_source in FC_CALIBRATED_SOURCES
        ):
            offset = fit_endpoint_offset(train_table, fold_test_fc, measured)
            logger.info(
                "seed=%d fold=%d: FC endpoint bias offset = %+.3f (%s calibration).",
                seed,
                fold,
                offset,
                test_endpoint_calibration,
            )
            test_table = apply_endpoint_calibration(
                test_table, test_endpoint_calibration, offset
            )

        if len(train_table) < 5:
            if (
                manifest is not None
                or ag_training is not None
                or rf_training is not None
            ):
                raise RuntimeError(
                    f"Required publication fold seed={seed} fold={fold} has fewer than five train curves."
                )
            logger.warning(
                "seed=%d fold=%d: only %d train curves after filter/endpoints; "
                "skipping fold.",
                seed,
                fold,
                len(train_table),
            )
            continue

        logger.info(
            "seed=%d fold=%d: train %d curves (A=%.1f), test %d curves.",
            seed,
            fold,
            len(train_table),
            train_filter_a,
            len(test_table),
        )

        if saved_fold_dir is not None:
            model = MSol.load(saved_fold_dir)
        else:
            model, X_train = fit_msol_fold(
                train_table,
                use_endpoints_as_features=use_endpoints_as_features,
                use_j2=use_j2,
                fraction_columns=fraction_columns,
                synergy_boost=synergy_boost,
                rf_training=rf_training,
                **(
                    {} if rf_training is not None else autogluon_fit_kwargs(ag_training)
                ),
            )

        # Persist the fold's fitted J-model so the few-shot track (script 05) can
        # reload it and score this fold's held-out solutes without any J refit.
        if save_models:
            fold_model_dir = models_dir / f"seed{seed}_fold{fold}"
            model.save(fold_model_dir)
            if test_endpoint_source not in FC_CALIBRATED_SOURCES:
                fold_ag_ep.save(fold_model_dir / "endpoint_autogluon")
            if manifest is not None:
                write_model_provenance(
                    manifest,
                    "msol",
                    seed,
                    fold,
                    fold_model_dir,
                    variant="fitted_train"
                    if train_endpoint_source == "fitted"
                    else None,
                )

        X_test = model.featurize(test_table, fit=False)
        J0, J1 = model.predict_j(X_test)
        J2 = model.predict_j2(X_test)
        if manifest is not None and not all(
            np.isfinite(values).all() for values in (J0, J1, J2) if values is not None
        ):
            raise RuntimeError(
                f"Nonfinite J prediction in required fold seed={seed} fold={fold}."
            )
        # Raw (pre-shrinkage/dead-zone) J for the diagnostic parity variant.
        J0_raw, J1_raw = model.predict_j(X_test, raw=True)
        J2_raw = model.predict_j2(X_test, raw=True)
        rows = pooled_records(test_table, J0, J1, "test", model, J2=J2)
        if manifest is not None and any(not np.isfinite(r["logS_pred"]) for r in rows):
            raise RuntimeError(
                f"Nonfinite prediction in required fold seed={seed} fold={fold}."
            )
        for r in rows:
            r["seed"] = seed
            r["fold"] = fold
        pooled += rows
        pooled += _pure_ag_records(
            test_table, measured, fold_ag_ep, seed, fold, required=manifest is not None
        )

        # J parity: predicted vs the curve's own fitted J (per test curve), both the
        # shrunk (production) and raw (pre-shrinkage) predictions.
        j_parity += _j_parity_rows(
            test_table,
            J0,
            J1,
            J2,
            seed,
            fold,
            use_j2,
            J0_pred_raw=J0_raw,
            J1_pred_raw=J1_raw,
            J2_pred_raw=J2_raw,
        )
        # Single-solvent parity: predicted endpoints vs measured (per test curve's
        # two pure solvents), from the same source-populated endpoint columns.
        endpoint_parity += _endpoint_parity_rows(test_table, measured, seed, fold)

        # Overlay fold only: dense MSol + Fusion-Cycle grid lines.
        if seed == OVERLAY_SEED and fold == OVERLAY_FOLD:
            msol_lines = grid_records(test_table, J0, J1, model, grid, J2=J2)
            for r in msol_lines:
                r["seed"] = seed
                r["fold"] = fold
            gridrec += msol_lines
            if export_fusion_cycle_grid:
                try:
                    fc_lines = fusion_cycle_grid_records(test_table, grid)
                    for r in fc_lines:
                        r["seed"] = seed
                        r["fold"] = fold
                    gridrec += fc_lines
                except Exception as exc:
                    logger.warning(
                        "Fusion-Cycle grid unavailable (%s); overlay will lack its "
                        "line. Is the server running or the cache present?",
                        exc,
                    )

        # Only AutoGluon creates temporary fit directories; RF has no AG runtime
        # artifacts and must not remove unrelated AutoGluon experiments.
        if rf_training is None and saved_fold_dir is None:
            _clear_autogluon_models()
        completed.add((seed, fold))

    if (
        manifest is not None or ag_training is not None or rf_training is not None
    ) and completed != requested:
        raise RuntimeError(
            f"Missing required MSol folds: {sorted(requested - completed)}"
        )
    pred_df = pd.DataFrame(pooled)
    pred_df.to_csv(output_dir / "msol_cv_predictions.csv", index=False)
    logger.info("Saved %s", output_dir / "msol_cv_predictions.csv")
    pd.DataFrame(gridrec).to_csv(output_dir / "msol_cv_grid.csv", index=False)
    logger.info("Saved %s", output_dir / "msol_cv_grid.csv")
    if save_models:
        logger.info("Saved per-fold MSol models under %s", models_dir)

    # --- J parity + single-solvent endpoint parity (predicted vs true), over all
    # zero-shot CV test curves. Reuses create_parity_plot + parity_metrics.
    _emit_j_parity(pd.DataFrame(j_parity), use_j2, report_dir)
    _emit_endpoint_parity(pd.DataFrame(endpoint_parity), report_dir)

    if skip_final_parity:
        logger.info("Skipping final full-pool parity fit (--skip-final-parity).")
        return

    # --- Train-vs-CV-test parity plot (log10 space; parity plot takes linear
    # mol/L). Fit one MSol on the full fittable pool (filter_by_A applies the
    # concave train filter) purely as an in-distribution sanity panel; the test
    # panel is the pooled zero-shot CV test points across all 25 folds. The
    # proprietary_hte solutes are forced test-only in every fold (see above), so
    # they're already fully represented there -- no separate held-out eval needed.
    if train_filter_a > 0:
        train_full = filter_above_pure(clean, tolerance=filter_tolerance)
    else:
        train_full = clean
    train_full = populate_endpoints(
        train_full,
        train_endpoint_source,
        measured=measured,
        fc=train_fc,
        endpoint_columns=ENDPOINT_COLUMNS_SRC,
    )
    model = production_msol(
        use_endpoints_as_features=use_endpoints_as_features,
        use_j2=use_j2,
        fraction_columns=fraction_columns,
        synergy_boost=synergy_boost,
        rf_training=rf_training,
    )
    X_train = model.featurize(train_full, fit=True)
    model.fit(train_full, X_train=X_train)
    J0_tr, J1_tr = model.predict_j(X_train)
    train_df = pd.DataFrame(
        pooled_records(
            train_full, J0_tr, J1_tr, "train", model, J2=model.predict_j2(X_train)
        )
    )
    _clear_autogluon_models()

    plot_train_test_parity(
        np.power(10.0, train_df["logS_true"].to_numpy()),
        np.power(10.0, train_df["logS_pred"].to_numpy()),
        np.power(10.0, pred_df["logS_true"].to_numpy()),
        np.power(10.0, pred_df["logS_pred"].to_numpy()),
        save_path=report_dir / "parity.png",
        log_scale=True,
        test_title="Held-out Parity Plot (CV test)",
        test_series_label=f"CV test ({pred_df['solute_smiles'].nunique()} solutes)",
    )
    logger.info("Saved %s", report_dir / "parity.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output-dir", type=Path, default=MODEL_OUTPUT_DIR)
    parser.add_argument("--models-dir", type=Path, default=MSOL_CV_MODELS_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--endpoint-models-dir", type=Path, default=None)
    parser.add_argument("--publication-manifest", type=Path, default=None)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=CV_SEEDS,
        help="CV seeds to run.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=None,
        help="Fold indices to run within each seed (default: all).",
    )
    parser.add_argument(
        "--n-folds",
        type=int,
        default=CV_N_FOLDS,
        help="Number of GroupKFold folds (the KFold denominator).",
    )
    parser.add_argument(
        "--train-endpoint-source",
        choices=ENDPOINT_SOURCES,
        default=TRAIN_ENDPOINT_SOURCE,
        help="Endpoint source for the training curves.",
    )
    parser.add_argument(
        "--test-endpoint-source",
        choices=ENDPOINT_SOURCES,
        default=TEST_ENDPOINT_SOURCE,
        help="Endpoint source for the held-out (zero-shot) test curves.",
    )
    parser.add_argument(
        "--test-endpoint-calibration",
        choices=["none", "constant"],
        default=TEST_ENDPOINT_CALIBRATION,
        help="Leakage-safe bias correction for FC test endpoints (train-only fit).",
    )
    parser.add_argument(
        "--train-filter-a",
        type=float,
        default=TRAIN_FILTER_A,
        help="Training filter switch: >0 enables shape filter (keep binary solubility >= pure solubilities), <=0 disables.",
    )
    parser.add_argument(
        "--fraction-type",
        choices=["volume", "weight", "mole"],
        default="volume",
        help="Composition scale for JA fitting and MSol prediction (volume, weight, or mole fraction; default: volume).",
    )
    parser.add_argument(
        "--filter-tolerance",
        type=float,
        default=SHAPE_FILTER_TOLERANCE,
        help="Slack below lower pure solubility (log10 units) for shape filter (default: 0.05).",
    )
    parser.add_argument(
        "--use-endpoints-as-features",
        action="store_true",
        default=USE_ENDPOINTS_AS_FEATURES,
        help="Also feed the pure-solvent endpoints to the J regressors.",
    )
    parser.add_argument(
        "--no-fusion-cycle-grid",
        dest="export_fusion_cycle_grid",
        action="store_false",
        default=EXPORT_FUSION_CYCLE_GRID,
        help="Skip the Fusion-Cycle overlay grid line for the overlay fold.",
    )
    parser.add_argument(
        "--anchor-filter",
        dest="anchor_filter",
        action="store_true",
        default=ANCHOR_FILTER,
        help="Drop held-out curves not anchored near both pure solvents.",
    )
    parser.add_argument(
        "--no-anchor-filter",
        dest="anchor_filter",
        action="store_false",
        help="Keep all held-out curves regardless of composition span.",
    )
    parser.add_argument(
        "--anchor-lo",
        type=float,
        default=ANCHOR_LO,
        help="Anchoring filter: require min f1 <= this near pure solvent 2.",
    )
    parser.add_argument(
        "--anchor-hi",
        type=float,
        default=ANCHOR_HI,
        help="Anchoring filter: require max f1 >= this near pure solvent 1.",
    )
    parser.add_argument(
        "--use-j2",
        action="store_true",
        default=USE_J2,
        help="Experiment: fit JA curves at degree 2 and also regress the J2 term.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap the CV pool to the first N curves (fast fractional runs; "
        "curve-for-curve aligned with 02/03 --limit).",
    )
    parser.add_argument(
        "--no-save-models",
        dest="save_models",
        action="store_false",
        help="Do not persist each CV fold's fitted MSol J-model under "
        "msol_cv_models/ (saved by default so the few-shot track in script 05 can "
        "reload them instead of refitting the J regressors).",
    )
    parser.add_argument(
        "--skip-final-parity",
        action="store_true",
        help="Skip the final full-pool train parity fit; useful for per-fold recovery runs.",
    )
    parser.add_argument("--synergy-boost", type=float, default=SYNERGY_BOOST)
    parser.add_argument(
        "--evaluate-saved-models",
        dest="saved_models_dir",
        type=Path,
        default=None,
        help="Score held-out folds with existing seed{seed}_fold{fold}/ models "
        "under this directory instead of training.",
    )
    add_training_profile_arguments(parser)
    add_rf_training_arguments(parser)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(
        seeds=args.seeds,
        folds=args.folds,
        n_folds=args.n_folds,
        train_endpoint_source=args.train_endpoint_source,
        test_endpoint_source=args.test_endpoint_source,
        test_endpoint_calibration=args.test_endpoint_calibration,
        train_filter_a=args.train_filter_a,
        fraction_type=args.fraction_type,
        filter_tolerance=args.filter_tolerance,
        use_endpoints_as_features=args.use_endpoints_as_features,
        export_fusion_cycle_grid=args.export_fusion_cycle_grid,
        anchor_filter=args.anchor_filter,
        anchor_lo=args.anchor_lo,
        anchor_hi=args.anchor_hi,
        limit=args.limit,
        use_j2=args.use_j2,
        save_models=args.save_models,
        skip_final_parity=args.skip_final_parity,
        output_dir=args.output_dir,
        models_dir=args.models_dir,
        report_dir=args.report_dir,
        endpoint_models_dir=args.endpoint_models_dir,
        publication_manifest=args.publication_manifest,
        synergy_boost=args.synergy_boost,
        ag_training=training_profile_from_flags(
            args.ag_model_types,
            args.ag_dynamic_stacking,
            args.ag_num_cpus,
            ag_time_limit=args.ag_time_limit,
        ),
        rf_training=rf_training_from_flags(args),
        saved_models_dir=args.saved_models_dir,
    )
