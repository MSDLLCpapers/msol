"""Zero-shot 5x5 CV writer for the Direct mixture-solubility model.

Direct regresses ``log10(mol/L)`` solubility *directly* from solute +
solvent RDKit descriptors featurized at each experimental composition point (no
Jouyban-Acree parameter regression and no curve reconstruction). This script runs
the same zero-shot 5x5 cross-validation as ``scripts/01_train_msol.py`` -- the same
fittable curve pool and the same :func:`msol.pipeline.zero_shot_cv_folds` fold
definitions (``proprietary_hte`` solutes forced test-only in every fold) -- so
the two writers' folds line up exactly and their per-point predictions can be
compared curve-for-curve downstream.

For each of the 25 (seed, fold) partitions the held-out solutes' curves are the
zero-shot test set. Each curve is exploded into one row per composition point, a
descriptor pipeline is fit on the train points, the test points are transformed
through it, and the selected estimator regresses ``logS`` on the train points.
AutoGluon is the default; a complete four-flag ``--rf-*`` profile instead fits a
standalone sklearn random forest with train-fitted numeric preprocessing, without
importing AutoGluon. The test points are then predicted.
Predictions are mapped back to each test curve via per-curve index slices. Each fold's fitted predictor is persisted
under ``direct_cv_models/seed{seed}_fold{fold}/`` (mirroring ``msol_cv_models/``
from script 01) so later additions to the snapshot can be scored without
refitting Direct; pass ``--no-save-models`` to skip persistence.

The historical ``AutoGluon-Direct`` series is retained solely as an internal
scientific family key for strict assembly. The signed
``estimator_backend='random_forest'`` identifies RF execution, not that series
name. RF artifacts store the real sklearn pipeline in ``random_forest.pkl`` and
the descriptor transform in ``descriptor_pipeline.pkl`` in the same fold root;
both are covered by the existing model-provenance state hash.

Outputs (under data/07_model_output/):
    direct_cv_predictions.csv  -- long-format per-point test predictions across all
        25 folds: seed, fold, solute_smiles, solvent_system, f1, logS_true,
        logS_pred, series="AutoGluon-Direct".
    direct_cv_grid.csv         -- dense reconstructed overlay lines for the single
        overlay fold (seed == OVERLAY_SEED and fold == OVERLAY_FOLD): seed, fold,
        solute_smiles, solvent_system, f1, logS, series="AutoGluon-Direct". Its own
        file (not appended to msol_cv_grid.csv); the overlay reader reads both.
    direct_cv_models/          -- per-fold estimator + descriptor pipeline artifacts.

Run from the repo root with the working env (AutoGluon fits are slow):
    uv run python scripts/02_train_direct.py
"""

import argparse
import logging
import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from msol.constants import (
    AG_NUM_GPUS,
    AG_PRESETS,
    AG_TIME_LIMIT,
    AG_VERBOSITY,
    ANCHOR_FILTER,
    ANCHOR_HI,
    ANCHOR_LO,
    CONCENTRATION_COLUMN,
    CV_N_FOLDS,
    CV_SEEDS,
    DIRECT_CV_MODELS_DIR,
    MODEL_OUTPUT_DIR,
    OVERLAY_FOLD,
    OVERLAY_SEED,
    REPORTING_DIR,
    SOLUTE_COLUMN,
    SOLVENT_COLUMNS,
    TEST_ONLY_SOURCE,
)
from msol.direct_evaluation import (
    direct_grid_records,
    direct_prediction_records,
    format_direct_pure_points,
    make_direct_descriptor_pipeline,
    transform_direct_points,
)
from msol.paper_workflow.provenance import write_model_provenance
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
    explode_curve_points,
    filter_anchored,
    fit_curve_table,
    load_binary_fold_with_endpoints,
    load_fold_frame,
    pure_endpoint_frame,
    test_only_solute_set,
    zero_shot_cv_folds,
)
from msol.random_forest import (
    add_rf_training_arguments,
    fit_random_forest,
    rf_training_from_flags,
    rf_training_settings,
    validate_rf_training,
)

load_dotenv()
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# --- Configuration -----------------------------------------------------------
# Skip a fold with fewer than this many train curves (too little to fit).
MIN_TRAIN_CURVES = 5


def _load_saved_direct(fold_dir: Path):
    """Return the saved ``(predictor, descriptor_pipeline)`` for one fold."""
    with open(fold_dir / "descriptor_pipeline.pkl", "rb") as handle:
        pipeline = pickle.load(handle)
    forest = fold_dir / "random_forest.pkl"
    if forest.is_file():
        with open(forest, "rb") as handle:
            return pickle.load(handle), pipeline
    from autogluon.tabular import TabularPredictor

    return TabularPredictor.load(
        str(fold_dir), require_py_version_match=False
    ), pipeline


def main(
    seeds: list[int] = CV_SEEDS,
    folds: list[int] | None = None,
    n_folds: int = CV_N_FOLDS,
    min_train_curves: int = MIN_TRAIN_CURVES,
    anchor_filter: bool = ANCHOR_FILTER,
    anchor_lo: float = ANCHOR_LO,
    anchor_hi: float = ANCHOR_HI,
    limit: int | None = None,
    save_models: bool = True,
    output_dir: Path = MODEL_OUTPUT_DIR,
    models_dir: Path = DIRECT_CV_MODELS_DIR,
    report_dir: Path = REPORTING_DIR,
    publication_manifest: Path | None = None,
    ag_training=None,
    rf_training=None,
    saved_models_dir: Path | None = None,
) -> None:
    ag_training = validate_training_profile(ag_training)
    rf_training = validate_rf_training(rf_training)
    if saved_models_dir is not None and (
        publication_manifest is not None
        or ag_training is not None
        or rf_training is not None
        or save_models
    ):
        raise ValueError(
            "--evaluate-saved-models only scores existing folds; combine it with "
            "--no-save-models and no training or publication options"
        )
    if ag_training is not None and rf_training is not None:
        raise ValueError("ag_training and rf_training are mutually exclusive")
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
    manifest = (
        stage_publication_inputs(publication_manifest) if publication_manifest else None
    )
    if manifest is not None:
        validate_signed_training_profile(manifest, ag_training)
        signed_rf_training = validate_rf_training(
            manifest.get("settings", {}).get("baseline", {}).get("rf_training")
        )
        if rf_training != signed_rf_training:
            raise ValueError(
                "RF invocation profile differs from signed publication profile"
            )
    if manifest is not None and (limit is not None or not save_models):
        raise ValueError("Publication Direct requires full inputs and saved models")
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    if save_models:
        models_dir.mkdir(parents=True, exist_ok=True)
    if manifest is not None:
        if anchor_filter or min_train_curves != MIN_TRAIN_CURVES:
            raise ValueError(
                "Publication Direct requires no anchor filter and default minimum training curves"
            )
        settings = profile_training_settings(
            {
                "fraction_type": "volume",
                "temperature_bin_K": 5,
                "anchor_filter": False,
                "shape_filter": False,
                "dynamic_stacking": False,
                "ag_presets": AG_PRESETS,
                "ag_time_limit": AG_TIME_LIMIT,
                "ag_num_gpus": AG_NUM_GPUS,
                "feature_names": "f0..fN+temperature_K",
                "pure_training": True,
                "replicate_coordinate_decimals": 12,
            },
            ag_training,
        )
        settings = rf_training_settings(settings, rf_training)
        for entry in manifest["folds"]:
            if entry["training_settings"]["direct"] != settings:
                raise ValueError(
                    "Direct training settings differ from publication manifest"
                )

    seeds = list(seeds)
    fold_filter = None if folds is None else set(folds)

    # --- Fittable curve pool -- identical to 01_train_msol's CV setup (all
    # fittable curves, NOT concave-filtered, so the folds line up curve-for-curve).
    # Endpoints anchor the JA fit's logS1/logS2 to the real measured pure-solvent
    # values wherever available (see fit_curve_table's pure_endpoints param).
    binary, measured = load_binary_fold_with_endpoints()
    clean = fit_curve_table(binary, pure_endpoints=measured)
    if len(clean) < 10:
        raise RuntimeError(f"Only {len(clean)} fittable curves; not enough to train.")
    # proprietary_hte solutes forced test-only in every fold (mirrors 01).
    test_only_solutes = test_only_solute_set(binary)
    logger.info(
        "Forcing %d %s solutes test-only across all folds.",
        len(test_only_solutes),
        TEST_ONLY_SOURCE,
    )

    # Pure-solvent rows from the full snapshot; added to training each fold and
    # used to evaluate Direct's single-solvent predictions on held-out solutes.
    full_frame = load_fold_frame()
    pure_snap = pure_endpoint_frame(full_frame).rename(
        columns={"solvent": SOLVENT_COLUMNS[0]}
    )
    pure_snap[CONCENTRATION_COLUMN] = np.power(10.0, pure_snap["logS"])

    # Optional cap for fast fractional runs (curve-for-curve aligned with 01/03).
    if limit is not None:
        clean = clean.head(limit).reset_index(drop=True)
        logger.info("Limited CV pool to the first %d curves.", len(clean))

    logger.info(
        "CV pool: %d clean curves over %d solutes; seeds=%s folds=%s (of %d).",
        len(clean),
        clean[SOLUTE_COLUMN].nunique(),
        seeds,
        "all" if fold_filter is None else sorted(fold_filter),
        n_folds,
    )

    pooled: list[dict] = []
    gridrec: list[dict] = []

    requested = {
        (seed, fold)
        for seed in seeds
        for fold in (range(n_folds) if folds is None else folds)
    }
    completed = set()
    for seed, fold, train_idx, test_idx in zero_shot_cv_folds(
        clean, seeds, n_folds, test_only_solutes=test_only_solutes
    ):
        if fold_filter is not None and fold not in fold_filter:
            continue
        train_table = clean.iloc[train_idx].reset_index(drop=True)
        test_table = clean.iloc[test_idx].reset_index(drop=True)
        if anchor_filter:
            test_table = filter_anchored(test_table, anchor_lo, anchor_hi)
        if manifest is not None:
            entry = next(
                item
                for item in manifest["folds"]
                if item["seed"] == seed and item["fold"] == fold
            )
            if set(train_table[SOLUTE_COLUMN]) != set(entry["train_solutes"]) or set(
                clean.iloc[test_idx][SOLUTE_COLUMN]
            ) != set(entry["test_solutes"]):
                raise ValueError(
                    f"Direct fold {seed}/{fold} differs from publication manifest"
                )

        if len(train_table) < min_train_curves:
            if (
                manifest is not None
                or ag_training is not None
                or rf_training is not None
            ):
                raise ValueError(
                    f"Publication fold {seed}/{fold} has insufficient training curves"
                )
            logger.warning(
                "seed=%d fold=%d: only %d train curves (<%d); skipping.",
                seed,
                fold,
                len(train_table),
                min_train_curves,
            )
            continue

        logger.info(
            "seed=%d fold=%d: %d train curves, %d test curves.",
            seed,
            fold,
            len(train_table),
            len(test_table),
        )

        fold_model_dir = models_dir / f"seed{seed}_fold{fold}"
        if saved_models_dir is not None:
            predictor, pipeline = _load_saved_direct(
                Path(saved_models_dir) / f"seed{seed}_fold{fold}"
            )
        else:
            train_points, _ = explode_curve_points(train_table)
            # Include measured pure-solvent rows for train solutes.
            train_pure = format_direct_pure_points(
                pure_snap[
                    pure_snap[SOLUTE_COLUMN].isin(set(train_table[SOLUTE_COLUMN]))
                ]
            )
            if not train_pure.empty:
                train_points = pd.concat([train_points, train_pure], ignore_index=True)
            pipeline = make_direct_descriptor_pipeline()
            pipeline.fit(train_points)
            X_train = transform_direct_points(train_points, pipeline)
            if not np.isfinite(train_points["logS"].to_numpy(dtype=float)).all():
                raise ValueError("Nonfinite Direct training observations")

            if rf_training is not None:
                predictor = fit_random_forest(
                    X_train, train_points["logS"].to_numpy(), rf_training
                )
                if save_models:
                    fold_model_dir.mkdir(parents=True, exist_ok=True)
                    with open(fold_model_dir / "random_forest.pkl", "wb") as handle:
                        pickle.dump(predictor, handle)
            else:
                from autogluon.tabular import TabularPredictor

                train_df = X_train.copy()
                train_df["logS"] = train_points["logS"].to_numpy()
                fit_options = dict(
                    time_limit=AG_TIME_LIMIT,
                    num_gpus=AG_NUM_GPUS,
                    ag_args_fit={"num_gpus": AG_NUM_GPUS},
                    dynamic_stacking=False,
                )
                fit_options.update(autogluon_fit_kwargs(ag_training, AG_NUM_GPUS))
                predictor = TabularPredictor(
                    label="logS",
                    problem_type="regression",
                    path=str(fold_model_dir) if save_models else None,
                ).fit(
                    train_df,
                    presets=AG_PRESETS,
                    verbosity=AG_VERBOSITY,
                    keep_only_best=True,
                    save_space=True,
                    **fit_options,
                )
            if (
                ag_training is not None or rf_training is not None
            ) and predictor is None:
                raise RuntimeError("Required Direct fit is missing")
        pooled += direct_prediction_records(test_table, pipeline, predictor, seed, fold)
        test_pure = format_direct_pure_points(
            pure_snap[pure_snap[SOLUTE_COLUMN].isin(set(test_table[SOLUTE_COLUMN]))]
        )
        pooled += direct_prediction_records(test_pure, pipeline, predictor, seed, fold)

        # Dense overlay lines for the single overlay fold, using the fitted pipeline.
        if seed == OVERLAY_SEED and fold == OVERLAY_FOLD:
            gridrec += direct_grid_records(test_table, pipeline, predictor, seed, fold)
            logger.info(
                "seed=%d fold=%d: wrote overlay grid for %d test curves.",
                seed,
                fold,
                len(test_table),
            )

        # Persisted predictors live under DIRECT_CV_MODELS_DIR (kept for reuse by
        # future runs); when not persisting, drop the in-process predictor's
        # default on-disk dir to bound peak disk use across the 25 folds.
        if save_models:
            with open(
                fold_model_dir / "descriptor_pipeline.pkl",
                "wb",
            ) as handle:
                pickle.dump(pipeline, handle)
            if manifest is not None:
                write_model_provenance(manifest, "direct", seed, fold, fold_model_dir)
            logger.info("Saved fold predictor to %s", fold_model_dir)
        elif rf_training is None and saved_models_dir is None:
            shutil.rmtree(predictor.path, ignore_errors=True)
        completed.add((seed, fold))

    if (
        manifest is not None or ag_training is not None or rf_training is not None
    ) and completed != requested:
        raise ValueError(
            f"Missing publication Direct folds: {sorted(requested - completed)}"
        )
    pred_path = output_dir / "direct_cv_predictions.csv"
    pd.DataFrame(pooled).to_csv(pred_path, index=False)
    logger.info("Saved %s (%d rows).", pred_path, len(pooled))

    grid_path = output_dir / "direct_cv_grid.csv"
    pd.DataFrame(gridrec).to_csv(grid_path, index=False)
    logger.info("Saved %s (%d rows).", grid_path, len(gridrec))
    if save_models:
        logger.info("Saved per-fold Direct predictors under %s", models_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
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
        "--min-train-curves",
        type=int,
        default=MIN_TRAIN_CURVES,
        help="Skip a fold with fewer than this many train curves.",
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
        "--limit",
        type=int,
        default=None,
        help="Cap the CV pool to the first N curves (curve-for-curve aligned with "
        "01/03 --limit).",
    )
    parser.add_argument(
        "--no-save-models",
        dest="save_models",
        action="store_false",
        help="Do not persist each CV fold's fitted Direct predictor under "
        "direct_cv_models/ (saved by default so future snapshot additions can be "
        "scored without refitting Direct).",
    )
    parser.add_argument("--output-dir", type=Path, default=MODEL_OUTPUT_DIR)
    parser.add_argument("--models-dir", type=Path, default=DIRECT_CV_MODELS_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORTING_DIR)
    parser.add_argument("--publication-manifest", type=Path)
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
        min_train_curves=args.min_train_curves,
        anchor_filter=args.anchor_filter,
        anchor_lo=args.anchor_lo,
        anchor_hi=args.anchor_hi,
        limit=args.limit,
        save_models=args.save_models,
        output_dir=args.output_dir,
        models_dir=args.models_dir,
        report_dir=args.report_dir,
        publication_manifest=args.publication_manifest,
        ag_training=training_profile_from_flags(
            args.ag_model_types,
            args.ag_dynamic_stacking,
            args.ag_num_cpus,
            ag_time_limit=args.ag_time_limit,
        ),
        rf_training=rf_training_from_flags(args),
        saved_models_dir=args.saved_models_dir,
    )
