"""JA and pure-endpoint models with AutoGluon or standalone sklearn RF heads.

- :class:`MSol` -- the Jouyban-Acree J-parameter model. The selected estimator
  regresses interaction parameters ``J0`` / ``J1`` (optionally ``J2``) from RDKit
  descriptors; the curve is reconstructed via :func:`msol.jouyban_acree.ja_logS`
  from those parameters plus a pair of single-solvent endpoint values supplied as
  input columns. :func:`production_msol` is the single tuned constructor shared by
  the experiment scripts.
- :class:`AutoGluonEndpoint` -- a "Direct, but pure-solvent-only" AutoGluon
  regressor of single-solvent log10(mol/L); it exposes the same
  ``predict_endpoints`` interface as :class:`FusionCycle` and serves as MSol's
  server-free ``"autogluon"`` endpoint source.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from msol.constants import (
    AG_NUM_CPUS,
    AG_NUM_GPUS,
    AG_PRESETS,
    AG_TIME_LIMIT,
    AG_VERBOSITY,
    ANCHORED_AG_MIN_SUPPORT_OBS,
    DESCRIPTOR_CORR_THRESHOLD,
    ENDPOINT_COLUMNS_FIT,
    ENDPOINT_COLUMNS_SRC,
    FRACTION_COLUMNS,
    J1_SHRINKAGE,
    J2_SHRINKAGE,
    J_DEADZONE,
    J_SHRINKAGE,
    SOLUTE_FEATURE_COLUMNS,
    SOLUTE_FEATURE_PATH,
    SYNERGY_BOOST,
    TEMPERATURE,
    USE_ENDPOINTS_AS_FEATURES,
    USE_J2,
)
from msol.descriptors import make_mixture_descriptor_transformer
from msol.jouyban_acree import curve_solvents, ja_logS
from msol.metrics import synergy_label
from msol.models.base import SolubilityModel, _load_solute_features
from msol.random_forest import fit_random_forest, validate_rf_training
from msol.utils import canonicalize_smiles

logger = logging.getLogger(__name__)


def _tabular_predictor_class():
    from autogluon.tabular import TabularPredictor

    return TabularPredictor


def _inf_to_nan(x):
    """Replace +/-inf with NaN (module-level so the descriptor pipeline pickles)."""
    return np.where(np.isinf(x), np.nan, x)


def _drop_unused_solute_features(model) -> None:
    """Skip the solute-feature table when the fitted heads use none of its columns.

    Unused tables are never needed for prediction, so loaded models do not
    depend on that file being present.
    """
    kept = model._kept_columns
    if kept is not None and not any(str(c).startswith("solute_") for c in kept):
        model.solute_feature_path = None


# =============================================================================
# MSol -- Jouyban-Acree J-parameter model
# =============================================================================
@dataclass
class MSol(SolubilityModel):
    """JA model: AutoGluon or standalone RF predicts J; endpoints reconstruct.

    Parameters
    ----------
    ag_time_limit:
        AutoGluon time budget (seconds) per J target.
    ag_presets:
        AutoGluon preset quality.
    ag_num_gpus:
        GPUs per AutoGluon ``.fit()`` call (``ag_args_fit={"num_gpus": ...}``), so GPU
        neural-net backends (NN_TORCH/FASTAI) train on GPU. 0 (default) = CPU-only.
    use_endpoints_as_features:
        When True, the two endpoint values (``endpoint_columns``) are appended as
        features to the J0/J1 regressors, in addition to always being used for
        reconstruction.
    endpoint_columns:
        Column names on the curve table carrying the pure-solvent log-solubility
        endpoints (logS1, logS2). Default is the JA-fitted endpoints.
    rf_training:
        Optional canonical standalone RF profile. Numeric preprocessing is fitted
        only on the supplied training features and persisted inside each sklearn
        Pipeline. Requires ``synergy_boost=1.0``; no classifier/search/stacking is
        trained. None retains the original AutoGluon behavior.
    """

    ag_time_limit: int = AG_TIME_LIMIT
    ag_presets: str = AG_PRESETS
    use_endpoints_as_features: bool = False
    endpoint_columns: tuple[str, str] = ENDPOINT_COLUMNS_FIT
    ag_verbosity: int = AG_VERBOSITY
    ag_num_gpus: int = AG_NUM_GPUS
    # Optional path to a per-solute predicted-feature CSV (keyed by ``smiles``);
    # joined onto the J0/J1 feature matrix. ``solute_feature_columns`` restricts
    # to a curated subset (None = all columns).
    solute_feature_path: str | None = None
    solute_feature_columns: tuple[str, ...] | None = None
    # When set (>0), drop RDKit descriptor columns whose |Spearman| against both
    # J0 and J1 falls below this threshold on the training curves. Solute/endpoint
    # features are always kept. 0 disables pruning (use all descriptors).
    descriptor_corr_threshold: float = 0.0
    # Multiplicative shrinkage on predicted J0/J1 toward 0 (log-linear mixing).
    # 1.0 = no shrinkage; <1 pulls curves toward the ideal-mixing straight line.
    j_shrinkage: float = 1.0
    # Extra shrinkage applied to J1 only (on top of j_shrinkage). J1 is the noisy
    # asymmetry term; <1 damps it further.
    j1_shrinkage: float = 1.0
    # Experiment: also fit + predict the higher-order J2 term (coefficient of
    # f1*f2*(f1-f2)^2). When False (default) J2 is never trained and reconstruction
    # uses J2=0, i.e. the standard 4-parameter model.
    use_j2: bool = False
    # Extra shrinkage applied to J2 only (on top of j_shrinkage), like j1_shrinkage.
    j2_shrinkage: float = 1.0
    # Soft-threshold ("dead-zone") on predicted J0/J1: shrink each toward 0 by this
    # amount and clip at 0, so borderline-small interaction terms collapse to a clean
    # log-linear curve (kills false-positive synergy calls). 0 disables it.
    j_deadzone: float = 0.0
    # Synergy classifier head. When synergy_boost > 1, fit a separate AutoGluon binary
    # classifier on the true per-curve synergy labels (computed from each training
    # curve's f1/logS) and, at predict time, scale each positive J0 by
    # ``1 + (synergy_boost - 1) * p_synergy`` -- de-shrinking the curvature only for the
    # curves the classifier is confident are synergistic (targets class separation rather
    # than the blanket positive-J0 gain, which just slides the recall/spec trade-off).
    # 1.0 = off (no classifier trained).
    synergy_boost: float = 1.0
    # None preserves AutoGluon; a canonical profile selects one sklearn RF per J.
    rf_training: dict | None = None
    _pipeline: Pipeline | None = field(default=None, repr=False, compare=False)
    _predictors: dict = field(default_factory=dict, repr=False, compare=False)
    _synergy_clf: object | None = field(default=None, repr=False, compare=False)
    _solute_features: pd.DataFrame | None = field(
        default=None, repr=False, compare=False
    )
    _kept_columns: list | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        super().__post_init__()
        self.rf_training = validate_rf_training(self.rf_training)
        if self.rf_training is not None and self.synergy_boost != 1.0:
            raise ValueError(
                "Standalone RF MSol requires synergy_boost=1.0 (classifier off)"
            )

    # -- optional per-solute feature join ---------------------------------------
    def _solute_feature_frame(self, solutes: pd.Series) -> pd.DataFrame | None:
        """Predicted per-solute features aligned to ``solutes`` (canonical key)."""
        if self.solute_feature_path is None:
            return None
        if self._solute_features is None:
            self._solute_features = _load_solute_features(
                self.solute_feature_path, self.solute_feature_columns
            )
        keys = solutes.map(canonicalize_smiles)
        feats = self._solute_features.reindex(keys)
        feats.columns = [f"solute_{c}" for c in feats.columns]
        return feats.reset_index(drop=True)

    # -- featurization ----------------------------------------------------------
    def _make_descriptor_pipeline(self) -> Pipeline:
        descriptor_transformer = make_mixture_descriptor_transformer(
            solvent_smiles_columns=self.solvent_smiles_columns,
            volume_fraction_columns=self.fraction_columns,
            required_solvent_columns=self.required_solvent_columns,
            solute_smiles_column=self.solute_smiles_column,
            n_jobs=-1,
            cache_results=True,
        )
        return Pipeline(
            [
                ("descriptors", descriptor_transformer),
                ("clean_inf", FunctionTransformer(_inf_to_nan)),
                ("impute", SimpleImputer(strategy="median")),
            ]
        )

    def _representative_rows(self, table: pd.DataFrame) -> pd.DataFrame:
        """One 50/50-mixture row per curve for descriptor featurization."""
        rows = table[[self.solute_smiles_column, *self.solvent_smiles_columns]].copy()
        rows[self.fraction_columns[0]] = 0.5
        rows[self.fraction_columns[1]] = 0.5
        return rows

    def featurize(self, table: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Descriptor features for each curve's representative row.

        When ``fit`` is True the descriptor pipeline is fit on ``table`` and
        cached on the instance; otherwise the cached pipeline is reused (its
        per-instance SMILES cache is shared). When ``use_endpoints_as_features``
        is set, the two endpoint columns are appended to the feature matrix.
        """
        rep = self._representative_rows(table)
        if fit or self._pipeline is None:
            self._pipeline = self._make_descriptor_pipeline()
            features = self._pipeline.fit_transform(rep)
        else:
            features = self._pipeline.transform(rep)
        X = pd.DataFrame(features, columns=[f"f{i}" for i in range(features.shape[1])])
        if self.use_endpoints_as_features:
            e1, e2 = self.endpoint_columns
            v1 = table[e1].to_numpy(dtype=float)
            v2 = table[e2].to_numpy(dtype=float)
            X["endpoint_1"] = v1
            X["endpoint_2"] = v2
            X["endpoint_mean"] = (v1 + v2) / 2.0
            X["endpoint_diff"] = v1 - v2
        # Per-curve isotherm temperature as a regressor feature (multi-temperature
        # training). Kept automatically by _select_columns (not an ``f<digit>``
        # descriptor). Falls back to the reference temperature when absent.
        if self.temperature_column in table.columns:
            X[self.temperature_column] = table[self.temperature_column].to_numpy(
                dtype=float
            )
        else:
            X[self.temperature_column] = float(TEMPERATURE)
        sf = self._solute_feature_frame(table[self.solute_smiles_column])
        if sf is not None:
            X = pd.concat([X, sf], axis=1)
        return X

    # -- training ---------------------------------------------------------------
    def fit(
        self,
        train_table: pd.DataFrame,
        X_train: pd.DataFrame | None = None,
        **fit_kwargs,
    ) -> "MSol":
        """Train the J0 and J1 regressors on ``train_table``.

        ``X_train`` may supply precomputed training features; otherwise they are
        computed here via :meth:`featurize`. Descriptor imputation and column
        pruning must be fitted on training rows only. AutoGluon ``fit_kwargs``
        override AG defaults for every head; RF uses only its explicit profile.
        """
        self.rf_training = validate_rf_training(self.rf_training)
        if self.rf_training is not None:
            if fit_kwargs:
                raise ValueError(
                    "AutoGluon fit options are not supported with rf_training"
                )
            if self.synergy_boost != 1.0:
                raise ValueError(
                    "Standalone RF MSol requires synergy_boost=1.0 (classifier off)"
                )
        fit_options = {
            "time_limit": self.ag_time_limit,
            "presets": self.ag_presets,
            "verbosity": self.ag_verbosity,
            "keep_only_best": True,
            "save_space": True,
            "num_gpus": self.ag_num_gpus,
            "ag_args_fit": {"num_gpus": self.ag_num_gpus},
        }
        fit_options.update(fit_kwargs)
        if X_train is None:
            X_train = self.featurize(train_table, fit=True)
        J2_train = (
            train_table["J2"].to_numpy()
            if self.use_j2 and "J2" in train_table.columns
            else None
        )
        self._kept_columns = self._select_columns(
            X_train,
            train_table["J0"].to_numpy(),
            train_table["J1"].to_numpy(),
            J2_train,
        )
        X_train = X_train[self._kept_columns]
        self._predictors = {}
        targets = ("J0", "J1", "J2") if self.use_j2 else ("J0", "J1")
        for target in targets:
            if self.rf_training is not None:
                self._predictors[target] = fit_random_forest(
                    X_train, train_table[target].to_numpy(), self.rf_training
                )
                continue
            train_df = X_train.copy()
            train_df[target] = train_table[target].to_numpy()
            self._predictors[target] = _tabular_predictor_class()(
                label=target, problem_type="regression"
            ).fit(train_df, **fit_options)
        # Optional synergy classifier head (see synergy_boost). Trained on the same
        # feature matrix / kept columns against each training curve's true synergy label.
        self._synergy_clf = None
        if self.synergy_boost != 1.0:
            labels = [
                synergy_label(np.asarray(f1, float), np.asarray(logS, float))
                for f1, logS in zip(train_table["f1"], train_table["logS"])
            ]
            clf_df = X_train.copy()
            clf_df["_is_synergy"] = [1 if lbl == 1 else 0 for lbl in labels]
            # Drop curves that are unlabelable (synergy_label -> None) from the classifier.
            keep = [lbl is not None for lbl in labels]
            clf_df = clf_df.loc[keep]
            if clf_df["_is_synergy"].nunique() >= 2:
                self._synergy_clf = _tabular_predictor_class()(
                    label="_is_synergy",
                    problem_type="binary",
                    eval_metric="roc_auc",
                ).fit(clf_df, **fit_options)
        return self

    # -- persistence ------------------------------------------------------------
    # Dataclass fields that are NOT plain pickled config: the AutoGluon predictors
    # (each saved as its own on-disk directory) and the lazy solute-feature cache
    # (reloaded from ``solute_feature_path`` on demand).
    _NON_PICKLED_FIELDS = ("_predictors", "_solute_features", "_synergy_clf")

    def save(self, path) -> "MSol":
        """Persist the fitted model to ``path`` for later :meth:`load`.

        AutoGluon heads are space-trimmed and cloned into ``predictor_<target>/``
        and ``predictor_synergy/`` as before. Standalone RF heads (including their
        train-fitted numeric transforms) are pickled directly in ``msol_state.pkl``
        beside the config, descriptor pipeline and retained columns.
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if self.rf_training is None:
            for target, predictor in self._predictors.items():
                predictor.save_space()
                predictor.clone(
                    path=str(path / f"predictor_{target}"), dirs_exist_ok=True
                )
            if self._synergy_clf is not None:
                self._synergy_clf.save_space()
                self._synergy_clf.clone(
                    path=str(path / "predictor_synergy"), dirs_exist_ok=True
                )
        state = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name not in self._NON_PICKLED_FIELDS
        }
        state["_predictor_targets"] = list(self._predictors)
        state["_has_synergy_classifier"] = self._synergy_clf is not None
        if self.rf_training is not None:
            state["_rf_predictors"] = self._predictors
        with open(path / "msol_state.pkl", "wb") as fh:
            pickle.dump(state, fh)
        logger.info("Saved MSol to %s (%d J predictors).", path, len(self._predictors))
        return self

    @classmethod
    def load(cls, path) -> "MSol":
        """Reload a model saved by :meth:`save`; ready to predict / few-shot adapt.

        Restore AutoGluon directories or the persisted sklearn Pipelines according
        to the saved training profile; legacy artifacts remain AutoGluon-backed.
        Descriptor transforms and fitted heads are reused without any refitting.
        """
        path = Path(path)
        with open(path / "msol_state.pkl", "rb") as fh:
            state = pickle.load(fh)
        targets = state.pop("_predictor_targets")
        has_synergy_classifier = state.pop("_has_synergy_classifier", None)
        rf_predictors = state.pop("_rf_predictors", None)
        model = cls(**{k: v for k, v in state.items() if not k.startswith("_")})
        for k, v in state.items():
            if k.startswith("_"):
                setattr(model, k, v)
        _drop_unused_solute_features(model)
        if model.rf_training is not None:
            if not isinstance(rf_predictors, dict) or set(rf_predictors) != set(
                targets
            ):
                raise ValueError(
                    f"Persisted MSol RF heads are missing or inconsistent at {path}"
                )
            if has_synergy_classifier:
                raise ValueError(
                    "Standalone RF artifacts cannot contain a synergy classifier"
                )
            model._predictors = rf_predictors
        else:
            model._predictors = {
                target: _tabular_predictor_class().load(
                    str(path / f"predictor_{target}")
                )
                for target in targets
            }
        if has_synergy_classifier:
            if not (path / "predictor_synergy").is_dir():
                raise FileNotFoundError(
                    f"Persisted MSol synergy classifier not found at {path}; "
                    "expected predictor_synergy/."
                )
            model._synergy_clf = _tabular_predictor_class().load(
                str(path / "predictor_synergy")
            )
        elif has_synergy_classifier is None and model.synergy_boost != 1.0:
            logger.warning(
                "Legacy MSol artifact at %s has no saved synergy classifier; "
                "classifier-dependent prediction adjustments are unavailable. "
                "Retrain to restore the head.",
                path,
            )
        logger.info("Loaded MSol from %s (%d J predictors).", path, len(targets))
        return model

    def _select_columns(
        self,
        X: pd.DataFrame,
        J0: np.ndarray,
        J1: np.ndarray,
        J2: np.ndarray | None = None,
    ) -> list:
        """Columns to keep: supervised correlation-prune the RDKit descriptors.

        Descriptor columns (``f0..fN``) survive when their |Spearman| against J0,
        J1 (or J2 when the experiment is on) clears ``descriptor_corr_threshold``;
        solute/endpoint features are always kept. Returns all columns when the
        threshold is 0.
        """
        if not self.descriptor_corr_threshold:
            return list(X.columns)
        from scipy.stats import spearmanr

        targets = [J0, J1] if J2 is None else [J0, J1, J2]
        kept = []
        for c in X.columns:
            if not (isinstance(c, str) and c.startswith("f") and c[1:].isdigit()):
                kept.append(c)  # always keep solute_/endpoint_ features
                continue
            x = X[c].to_numpy(dtype=float)
            if np.nanstd(x) == 0:
                continue
            r = 0.0
            for target in targets:
                rt, _ = spearmanr(x, target)
                if np.isfinite(rt):
                    r = max(r, abs(rt))
            if r >= self.descriptor_corr_threshold:
                kept.append(c)
        return kept

    def predict_j(
        self, X_test: pd.DataFrame, raw: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predicted (J0, J1) arrays for the featurized test rows.

        J2 is not returned here (kept a 2-tuple so existing callers are unaffected);
        use :meth:`predict_j2` for the higher-order term when ``use_j2`` is set.

        With ``raw=True`` the AutoGluon regressor outputs are returned directly,
        *before* the ``j_shrinkage``/``j1_shrinkage`` multipliers and the
        ``j_deadzone`` soft-threshold. This is diagnostic-only (parity against the
        unshrunk fitted J truth); production callers leave ``raw=False`` and are
        unaffected.
        """
        if self._kept_columns is not None:
            X_test = X_test[self._kept_columns]
        if not self._predictors:
            raise RuntimeError("MSol.fit must be called before predict_j.")
        J0 = np.asarray(self._predictors["J0"].predict(X_test))
        J1 = np.asarray(self._predictors["J1"].predict(X_test))
        if raw:
            return J0, J1
        J0 = J0 * self.j_shrinkage
        J1 = J1 * self.j_shrinkage * self.j1_shrinkage
        p = None
        if self._synergy_clf is not None and self.synergy_boost != 1.0:
            proba = self._synergy_clf.predict_proba(X_test)
            # Positive-class probability (AutoGluon returns a DataFrame keyed by class).
            p = (
                proba[1].to_numpy()
                if 1 in proba.columns
                else proba.iloc[:, -1].to_numpy()
            )
        if self.j_deadzone:
            # J0 deadzone is p-adaptive when the classifier is present: curves the
            # classifier doubts (low p) get up to 2x the deadzone -- clipping weak
            # positive J0 bulges (the false-positive drag) -- while confident-synergy
            # curves (p->1) get ~0 deadzone so genuine curvature survives. Falls back
            # to the flat deadzone when there is no classifier.
            j0_dz = (
                self.j_deadzone * (2.0 * (1.0 - p))
                if p is not None
                else self.j_deadzone
            )
            J0 = np.sign(J0) * np.clip(np.abs(J0) - j0_dz, 0.0, None)
            J1 = np.sign(J1) * np.clip(np.abs(J1) - self.j_deadzone, 0.0, None)
        if p is not None:
            gain = 1.0 + (self.synergy_boost - 1.0) * p
            J0 = np.where(J0 > 0, J0 * gain, J0)
        return J0, J1

    def _predict_target_uncertainty(
        self, target: str, X_test: pd.DataFrame
    ) -> np.ndarray:
        """Estimate calibrated prediction uncertainty sigma(x) for a target (J0 or J1).

        Combines the predictor's cross-validation RMSE with the instance-specific ensemble
        standard deviation across its constituent base models:

            sigma(x) = sqrt(val_rmse^2 + s_ens^2(x))
        """
        if self._kept_columns is not None:
            X_test = X_test[self._kept_columns]
        if target not in self._predictors:
            return np.full(len(X_test), 1.0)
        p = self._predictors[target]
        if self.rf_training is not None:
            raise NotImplementedError(
                "Standalone RF has no cross-validated calibrated J uncertainty"
            )

        val_rmse = 0.8
        if hasattr(p, "_trainer") and p._trainer is not None:
            try:
                score = p._trainer.get_model_attribute(p.model_best, "val_score")
                if score is not None:
                    val_rmse = abs(float(score))
            except Exception:
                pass

        base_models = [
            m for m in p.model_names() if not m.startswith("WeightedEnsemble")
        ]
        if len(base_models) > 1:
            try:
                preds = np.column_stack(
                    [np.asarray(p.predict(X_test, model=m)) for m in base_models]
                )
                s_ens = np.std(preds, axis=1, ddof=1)
            except Exception:
                s_ens = np.zeros(len(X_test))
        else:
            s_ens = np.zeros(len(X_test))

        return np.sqrt(val_rmse**2 + s_ens**2)

    def predict_j_with_uncertainty(
        self, X_test: pd.DataFrame, raw: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Predicted (J0, J1) alongside calibrated prediction uncertainties (sigma_J0, sigma_J1).

        Returns
        -------
        J0, J1, sigma_J0, sigma_J1 : np.ndarray
            Predicted parameter values and corresponding standard deviation uncertainties.
        """
        J0, J1 = self.predict_j(X_test, raw=raw)
        sigma_j0 = self._predict_target_uncertainty("J0", X_test)
        sigma_j1 = self._predict_target_uncertainty("J1", X_test)
        return J0, J1, sigma_j0, sigma_j1

    def predict_j2(self, X_test: pd.DataFrame, raw: bool = False) -> np.ndarray | None:
        """Predicted J2 array (shrunk + dead-zoned) or None when ``use_j2`` is off.

        With ``raw=True`` the AutoGluon J2 output is returned before shrinkage /
        dead-zone (diagnostic-only, mirrors :meth:`predict_j`).
        """
        if not self.use_j2 or "J2" not in self._predictors:
            return None
        if self._kept_columns is not None:
            X_test = X_test[self._kept_columns]
        J2 = np.asarray(self._predictors["J2"].predict(X_test))
        if raw:
            return J2
        J2 = J2 * self.j_shrinkage * self.j2_shrinkage
        if self.j_deadzone:
            J2 = np.sign(J2) * np.clip(np.abs(J2) - self.j_deadzone, 0.0, None)
        return J2

    # -- reconstruction ---------------------------------------------------------
    def reconstruct(
        self,
        test_table: pd.DataFrame,
        J0_pred: np.ndarray,
        J1_pred: np.ndarray,
        J2_pred: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[int | None], list[int | None]]:
        """Reconstruct test curves from predicted J + endpoint columns.

        Reads each curve's endpoints from ``endpoint_columns`` and its aligned
        experimental ``f1``/``logS`` arrays, evaluates :func:`ja_logS`, and returns
        pooled (logS_true, logS_pred) plus per-curve true/pred synergy labels.
        Curves whose endpoints are not finite are skipped. ``J2_pred`` (the
        higher-order term) defaults to 0 when omitted.
        """
        e1_col, e2_col = self.endpoint_columns
        logS_true_all, logS_pred_all = [], []
        true_labels, pred_labels = [], []
        for i, (_, row) in enumerate(test_table.iterrows()):
            logS1 = float(row[e1_col])
            logS2 = float(row[e2_col])
            if not (np.isfinite(logS1) and np.isfinite(logS2)):
                continue
            f1 = row["f1"]
            logS_exp = row["logS"]
            j2 = 0.0 if J2_pred is None else J2_pred[i]
            logS_pred = ja_logS(f1, logS1, logS2, J0_pred[i], J1_pred[i], j2)
            logS_true_all.extend(logS_exp)
            logS_pred_all.extend(logS_pred)
            true_labels.append(synergy_label(f1, logS_exp))
            pred_labels.append(synergy_label(f1, logS_pred))
        return (
            np.array(logS_true_all),
            np.array(logS_pred_all),
            true_labels,
            pred_labels,
        )

    def reconstruct_grid(
        self,
        test_table: pd.DataFrame,
        J0_pred: np.ndarray,
        J1_pred: np.ndarray,
        grid: np.ndarray,
        J2_pred: np.ndarray | None = None,
    ) -> dict[int, np.ndarray]:
        """Reconstructed log-solubility on a dense ``grid`` per test-table row.

        Keyed by the test_table row index. Used for smooth overlay lines.
        ``J2_pred`` defaults to 0 when omitted.
        """
        e1_col, e2_col = self.endpoint_columns
        lines: dict[int, np.ndarray] = {}
        for i, (idx, row) in enumerate(test_table.iterrows()):
            logS1 = float(row[e1_col])
            logS2 = float(row[e2_col])
            if not (np.isfinite(logS1) and np.isfinite(logS2)):
                continue
            j2 = 0.0 if J2_pred is None else J2_pred[i]
            lines[idx] = ja_logS(grid, logS1, logS2, J0_pred[i], J1_pred[i], j2)
        return lines

    # -- per-row prediction -----------------------------------------------------
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict linear mol/L solubility for per-measurement-row frames.

        Each row must carry the solute, a ``solvent_system`` (tuple-repr), the
        canonical ``f1`` fraction of the alphabetically-first solvent, and the two
        endpoint columns. Featurizes each row (reusing the fitted pipeline),
        predicts J, and evaluates :func:`ja_logS`. Mirrors
        :meth:`FusionCycle.predict` so plotting code can treat MSol and
        Fusion-Cycle interchangeably.
        """
        e1_col, e2_col = self.endpoint_columns
        X = X.copy()
        # J0/J1 is a per-curve constant regressed from a 50/50 representative row,
        # so featurize each row at 50/50 (composition-independent), with
        # solvent_smiles_1 = the alphabetically-first solvent.
        first, second = zip(*[curve_solvents(s) for s in X["solvent_system"]])
        rep = pd.DataFrame(
            {
                self.solute_smiles_column: X[self.solute_smiles_column].to_numpy(),
                self.solvent_smiles_columns[0]: list(first),
                self.solvent_smiles_columns[1]: list(second),
                self.fraction_columns[0]: 0.5,
                self.fraction_columns[1]: 0.5,
            }
        )
        features = self._pipeline.transform(rep)
        feat = pd.DataFrame(
            features, columns=[f"f{i}" for i in range(features.shape[1])]
        )
        if self.use_endpoints_as_features:
            v1 = X[e1_col].to_numpy(dtype=float)
            v2 = X[e2_col].to_numpy(dtype=float)
            feat["endpoint_1"] = v1
            feat["endpoint_2"] = v2
            feat["endpoint_mean"] = (v1 + v2) / 2.0
            feat["endpoint_diff"] = v1 - v2
        if self.temperature_column in X.columns:
            feat[self.temperature_column] = X[self.temperature_column].to_numpy(
                dtype=float
            )
        else:
            feat[self.temperature_column] = float(TEMPERATURE)
        sf = self._solute_feature_frame(X[self.solute_smiles_column])
        if sf is not None:
            feat = pd.concat([feat, sf], axis=1)
        J0, J1 = self.predict_j(feat)
        J2 = self.predict_j2(feat)

        if "f1" in X.columns:
            f1 = X["f1"].to_numpy(dtype=float)
        elif self.fraction_columns[0] in X.columns:
            f1 = X[self.fraction_columns[0]].to_numpy(dtype=float)
        else:
            f1 = X[self.mole_fraction_columns[0]].to_numpy(dtype=float)
        logS1 = X[e1_col].to_numpy(dtype=float)
        logS2 = X[e2_col].to_numpy(dtype=float)
        J2 = 0.0 if J2 is None else J2
        logS = ja_logS(f1, logS1, logS2, J0, J1, J2)
        return np.power(10.0, logS)


def production_msol(**overrides) -> MSol:
    """The tuned MSol used across the experiments (scripts 01 and 06).

    Single constructor so every entry point builds the identical model: the
    source-populated endpoint columns, endpoints-as-features, the curated solute
    features, descriptor prune, and the J shrinkage / dead-zone flattening -- all
    from :mod:`msol.constants`. Keyword ``overrides`` replace any field (e.g.
    ``endpoint_columns`` for the fitted-endpoint ablation).
    """
    kwargs = dict(
        use_endpoints_as_features=USE_ENDPOINTS_AS_FEATURES,
        endpoint_columns=ENDPOINT_COLUMNS_SRC,
        fraction_columns=FRACTION_COLUMNS,
        solute_feature_path=SOLUTE_FEATURE_PATH,
        solute_feature_columns=SOLUTE_FEATURE_COLUMNS,
        descriptor_corr_threshold=DESCRIPTOR_CORR_THRESHOLD,
        j_shrinkage=J_SHRINKAGE,
        j1_shrinkage=J1_SHRINKAGE,
        j_deadzone=J_DEADZONE,
        synergy_boost=SYNERGY_BOOST,
        use_j2=USE_J2,
        j2_shrinkage=J2_SHRINKAGE,
    )
    kwargs.update(overrides)
    return MSol(**kwargs)


# =============================================================================
# AutoGluon single-solvent endpoint model
# =============================================================================
@dataclass
class AutoGluonEndpoint(SolubilityModel):
    """Pure-solvent log10(mol/L) regressor with AG or standalone RF heads.

    A "Direct, but pure-solvent-only" model: it regresses single-solvent
    log-solubility from solute + solvent mixture descriptors (a pure row reduces to
    that solvent's descriptors) plus temperature. It exposes the same
    :meth:`predict_endpoints` ``(pairs, temperature) -> {(solute, solvent): logS}``
    interface as :class:`FusionCycle`, so it drops straight into
    :func:`msol.pipeline.fc_endpoints_by_triple` / ``populate_endpoints`` as the
    ``"autogluon"`` endpoint source -- a better-calibrated, server-free replacement
    for the Fusion-Cycle test endpoints.

    Trained per fold on the fold's train-solute pure rows only (zero-shot); no
    ``backend`` attribute, so ``fc_endpoints_by_triple`` takes the non-HTTP path.

    **Optional per-solute anchoring (few-shot).** The zero-shot regressor tends to
    rank a solute's solvents correctly but get the absolute level wrong (a per-solute
    bias). :meth:`set_support` attaches a held-out solute's *measured* pure-solvent
    endpoints and estimates a constant offset ``delta_i = median_k(measured_ik -
    AG(...))``; :meth:`predict_endpoints` then returns ``AG(...) + delta_i``. Solutes
    with fewer than ``min_support_obs`` support observations (or unseen at predict
    time) get ``delta = 0`` -- i.e. the raw zero-shot endpoint -- so it degrades
    gracefully with sparse support. Until :meth:`set_support` is called ``_offsets`` is
    empty and the model is purely zero-shot (the default in scripts ``01``/``06``).

    ``ag_num_cpus`` caps the CPU cores AutoGluon's ``.fit()`` uses (``None`` =
    AutoGluon's own ``"auto"`` default, all available cores); set it when fitting
    locally alongside other work to avoid saturating the machine.

    ``rf_training`` selects a real sklearn Pipeline with train-fitted numeric
    preprocessing and one RandomForestRegressor; None keeps AutoGluon. The legacy
    endpoint-source name ``"autogluon"`` remains a scientific routing identity,
    not a claim that RF imports or invokes AutoGluon.
    """

    ag_time_limit: int = AG_TIME_LIMIT
    ag_presets: str = AG_PRESETS
    ag_verbosity: int = AG_VERBOSITY
    ag_num_gpus: int = AG_NUM_GPUS
    # CPU cores per AutoGluon .fit() call; None = AutoGluon's own default (all
    # available cores). Cap this on a shared/local machine to avoid saturating it.
    ag_num_cpus: int | None = AG_NUM_CPUS
    # Min support observations before a per-solute anchoring offset is applied.
    min_support_obs: int = ANCHORED_AG_MIN_SUPPORT_OBS
    rf_training: dict | None = None
    _pipeline: Pipeline | None = field(default=None, repr=False, compare=False)
    _predictor: object | None = field(default=None, repr=False, compare=False)
    # {solute: delta_i} -- per-solute median (measured - AutoGluon) support residual.
    # Empty until set_support() is called (then the model anchors); empty => zero-shot.
    _offsets: dict = field(default_factory=dict, repr=False, compare=False)

    # The predictor owns an AutoGluon model directory; the descriptor pipeline and
    # optional few-shot offsets are regular pickleable model state.
    _NON_PICKLED_FIELDS = ("_predictor",)

    def __post_init__(self):
        super().__post_init__()
        self.rf_training = validate_rf_training(self.rf_training)

    def _make_descriptor_pipeline(self) -> Pipeline:
        """Descriptor featurizer + inf-clean + median-impute (matches Direct)."""
        descriptor_transformer = make_mixture_descriptor_transformer(
            solvent_smiles_columns=self.solvent_smiles_columns,
            volume_fraction_columns=self.mole_fraction_columns,
            required_solvent_columns=self.required_solvent_columns,
            solute_smiles_column=self.solute_smiles_column,
            n_jobs=-1,
            cache_results=True,
        )
        return Pipeline(
            [
                ("descriptors", descriptor_transformer),
                ("clean_inf", FunctionTransformer(_inf_to_nan)),
                ("impute", SimpleImputer(strategy="median")),
            ]
        )

    def _pure_rows(self, solutes, solvents, temperatures) -> pd.DataFrame:
        """Build pure-solvent rows: solvent in slot 1 at fraction 1.0, slot 2 empty."""
        n = len(solutes)
        return pd.DataFrame(
            {
                self.solute_smiles_column: list(solutes),
                self.solvent_smiles_columns[0]: list(solvents),
                self.solvent_smiles_columns[1]: [np.nan] * n,
                self.mole_fraction_columns[0]: [1.0] * n,
                self.mole_fraction_columns[1]: [0.0] * n,
                self.temperature_column: [float(t) for t in temperatures],
            }
        )

    def _transform(self, rows: pd.DataFrame, fit: bool) -> pd.DataFrame:
        """Descriptor features + temperature column for pure rows."""
        if fit:
            self._pipeline = self._make_descriptor_pipeline()
            features = self._pipeline.fit_transform(rows)
        else:
            features = self._pipeline.transform(rows)
        X = pd.DataFrame(features, columns=[f"f{i}" for i in range(features.shape[1])])
        X[self.temperature_column] = rows[self.temperature_column].to_numpy(dtype=float)
        return X

    def fit(self, frame: pd.DataFrame, **fit_kwargs) -> "AutoGluonEndpoint":
        """Train one regressor on the tidy pure-endpoint frame.

        ``frame`` is :func:`msol.pipeline.pure_endpoint_frame` output: columns
        ``solute_smiles`` / ``solvent_smiles_1`` / ``temperature_K`` / ``logS``.
        Ordinary AutoGluon ``fit_kwargs`` override this model's training defaults.
        """
        self.rf_training = validate_rf_training(self.rf_training)
        if self.rf_training is not None and fit_kwargs:
            raise ValueError("AutoGluon fit options are not supported with rf_training")
        rows = self._pure_rows(
            frame[self.solute_smiles_column],
            frame[self.solvent_smiles_columns[0]],
            frame[self.temperature_column],
        )
        X = self._transform(rows, fit=True)
        if self.rf_training is not None:
            self._predictor = fit_random_forest(
                X, frame["logS"].to_numpy(dtype=float), self.rf_training
            )
            return self
        X["logS"] = frame["logS"].to_numpy(dtype=float)
        logger.info(
            "Fitting AutoGluonEndpoint on %d pure-solvent rows over %d solutes.",
            len(X),
            frame[self.solute_smiles_column].nunique(),
        )
        num_cpus = self.ag_num_cpus if self.ag_num_cpus is not None else "auto"
        ag_args_fit = {"num_gpus": self.ag_num_gpus}
        if self.ag_num_cpus is not None:
            ag_args_fit["num_cpus"] = self.ag_num_cpus
        fit_options = dict(
            time_limit=self.ag_time_limit,
            presets=self.ag_presets,
            verbosity=self.ag_verbosity,
            keep_only_best=True,
            save_space=True,
            num_gpus=self.ag_num_gpus,
            num_cpus=num_cpus,
            ag_args_fit=ag_args_fit,
        )
        fit_options.update(fit_kwargs)
        self._predictor = _tabular_predictor_class()(
            label="logS", problem_type="regression"
        ).fit(X, **fit_options)
        return self

    # -- persistence ------------------------------------------------------------
    def save(self, path) -> "AutoGluonEndpoint":
        """Persist a fitted endpoint model to ``path`` for later :meth:`load`.

        AutoGluon heads are cloned to ``predictor/``. Standalone RF heads and their
        fitted numeric transform are pickled directly with the configuration,
        descriptor pipeline and anchoring offsets in ``endpoint_state.pkl``.
        """
        if self._predictor is None:
            raise RuntimeError("AutoGluonEndpoint.fit must be called before save.")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if self.rf_training is None:
            self._predictor.save_space()
            self._predictor.clone(path=str(path / "predictor"), dirs_exist_ok=True)
        state = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name not in self._NON_PICKLED_FIELDS
        }
        if self.rf_training is not None:
            state["_rf_predictor"] = self._predictor
        with open(path / "endpoint_state.pkl", "wb") as fh:
            pickle.dump(state, fh)
        logger.info("Saved AutoGluonEndpoint to %s.", path)
        return self

    @classmethod
    def load(cls, path) -> "AutoGluonEndpoint":
        """Reload an endpoint model saved by :meth:`save`, ready to predict."""
        path = Path(path)
        state_path = path / "endpoint_state.pkl"
        predictor_path = path / "predictor"
        if not state_path.is_file():
            raise FileNotFoundError(
                f"Persisted AutoGluonEndpoint not found at {path}; expected "
                "endpoint_state.pkl and predictor/."
            )
        with open(state_path, "rb") as fh:
            state = pickle.load(fh)
        rf_predictor = state.pop("_rf_predictor", None)
        model = cls(**{k: v for k, v in state.items() if not k.startswith("_")})
        for k, v in state.items():
            if k.startswith("_"):
                setattr(model, k, v)
        if model.rf_training is not None:
            if not isinstance(rf_predictor, Pipeline):
                raise ValueError(
                    f"Persisted RF endpoint predictor is missing at {path}"
                )
            model._predictor = rf_predictor
        else:
            if not predictor_path.is_dir():
                raise FileNotFoundError(
                    f"Persisted AutoGluonEndpoint not found at {path}; expected "
                    "endpoint_state.pkl and predictor/."
                )
            model._predictor = _tabular_predictor_class().load(str(predictor_path))
        logger.info("Loaded AutoGluonEndpoint from %s.", path)
        return model

    def _predict_raw(
        self, pairs: list[tuple[str, str]], temperature: float
    ) -> dict[tuple[str, str], float]:
        """Raw (un-anchored) zero-shot endpoint per (solute, solvent) at ``temperature``.

        The bare AutoGluon regression, before any per-solute :meth:`set_support`
        offset is applied. Used by :meth:`set_support` to estimate offsets against the
        un-offset prediction and by :meth:`predict_endpoints` as its base.
        """
        if self._predictor is None:
            raise RuntimeError("AutoGluonEndpoint.fit must be called before predict.")
        unique_pairs = list(dict.fromkeys(pairs))
        rows = self._pure_rows(
            [s for s, _ in unique_pairs],
            [v for _, v in unique_pairs],
            [float(temperature)] * len(unique_pairs),
        )
        X = self._transform(rows, fit=False)
        logS = np.asarray(self._predictor.predict(X), dtype=float)
        return {pair: float(v) for pair, v in zip(unique_pairs, logS)}

    def set_support(self, measurements: dict) -> "AutoGluonEndpoint":
        """Attach a solute's measured support endpoints and estimate its offset.

        Enables few-shot per-solute anchoring on this fitted endpoint. ``measurements``
        maps ``(solute, solvent, tbin) -> logS`` (the held-out solute's own measured
        pure-solvent solubilities, e.g. a filtered
        :func:`msol.pipeline.load_measured_endpoints`). For each solute, the raw
        (un-anchored) endpoint is queried at those exact ``(solvent, tbin)`` support
        points and ``delta_i = median(measured - AG)`` over the finite residuals;
        solutes with ``< min_support_obs`` usable points are omitted (offset 0). Fully
        recomputes ``_offsets`` each call, so the same fitted endpoint can be re-pointed
        at a different solute's support without a refit.
        """
        # Group support points by isotherm so the model is queried per temperature.
        by_temp: dict[float, list[tuple[str, str]]] = {}
        measured_by_triple: dict[tuple[str, str, float], float] = {}
        for (sol, solv, tbin), val in measurements.items():
            if not np.isfinite(val):
                continue
            tb = float(tbin)
            by_temp.setdefault(tb, []).append((sol, solv))
            measured_by_triple[(sol, solv, tb)] = float(val)

        residuals: dict[str, list[float]] = {}
        for tb, pairs in by_temp.items():
            preds = self._predict_raw(pairs, tb)
            for sol, solv in pairs:
                ag = preds.get((sol, solv))
                meas = measured_by_triple.get((sol, solv, tb))
                if ag is None or meas is None or not np.isfinite(ag):
                    continue
                residuals.setdefault(sol, []).append(meas - ag)

        self._offsets = {
            sol: float(np.median(res))
            for sol, res in residuals.items()
            if len(res) >= self.min_support_obs
        }
        logger.info(
            "AutoGluonEndpoint: fitted anchoring offsets for %d/%d support solutes "
            "(>= %d obs).",
            len(self._offsets),
            len(residuals),
            self.min_support_obs,
        )
        return self

    def predict_endpoints(
        self, pairs: list[tuple[str, str]], temperature: float
    ) -> dict[tuple[str, str], float]:
        """Predicted log10(mol/L) per (solute, solvent) at ``temperature``.

        The raw zero-shot prediction plus any per-solute anchoring offset from
        :meth:`set_support` (0 for unseen / sparse-support solutes, and 0 for every
        solute until ``set_support`` is called). Same signature/return as
        :meth:`FusionCycle.predict_endpoints`, so
        :func:`msol.pipeline.fc_endpoints_by_triple` treats them interchangeably.
        """
        raw = self._predict_raw(pairs, temperature)
        if not self._offsets:
            return raw
        return {
            (sol, solv): val + self._offsets.get(sol, 0.0)
            for (sol, solv), val in raw.items()
        }

    def predict_raw_endpoints(
        self, pairs: list[tuple[str, str]], temperature: float
    ) -> dict[tuple[str, str], float]:
        """Return zero-shot endpoints without applying mutable support offsets."""
        return self._predict_raw(pairs, temperature)

    def predict_raw_endpoints_with_uncertainty(
        self, pairs: list[tuple[str, str]], temperature: float
    ) -> dict[tuple[str, str], tuple[float, float]]:
        """Return raw log10(mol/L) and named-member sample SD, without offsets.

        Each non-WeightedEnsemble predictor contributes its aggregate prediction
        once (including bagged predictors, not their internal fold children).
        The mean remains the predictor's default prediction, not the member mean.
        Disagreement is not a calibrated prediction interval: callers must add
        any error floor separately. Missing or invalid member inference raises
        rather than silently reporting zero uncertainty.
        A standalone RF is one named estimator, so its member disagreement is
        zero; this does not assert zero predictive uncertainty.
        """
        if not pairs:
            return {}
        if self._predictor is None:
            raise RuntimeError("AutoGluonEndpoint.fit must be called before predict.")
        members = (
            [None]
            if self.rf_training is not None
            else [
                name
                for name in self._predictor.model_names()
                if not name.startswith("WeightedEnsemble")
            ]
        )
        if not members:
            raise RuntimeError(
                "Endpoint predictor has no non-WeightedEnsemble members."
            )
        unique_pairs = list(dict.fromkeys(pairs))
        rows = self._pure_rows(
            [solute for solute, _ in unique_pairs],
            [solvent for _, solvent in unique_pairs],
            [float(temperature)] * len(unique_pairs),
        )
        X = self._transform(rows, fit=False)

        def predict(model=None):
            values = np.asarray(
                self._predictor.predict(X, **({"model": model} if model else {})),
                dtype=float,
            )
            if values.shape != (len(unique_pairs),) or not np.isfinite(values).all():
                raise ValueError(
                    f"Invalid endpoint predictions from {model or 'default'}: "
                    f"expected {len(unique_pairs)} finite scalar predictions."
                )
            return values

        raw = predict()
        predictions = np.stack([predict(member) for member in members])
        sd = (
            np.std(predictions, axis=0, ddof=1)
            if len(members) > 1
            else np.zeros(len(unique_pairs))
        )
        if not np.isfinite(sd).all():
            raise ValueError("Nonfinite endpoint ensemble standard deviation.")
        return {
            pair: (float(value), float(uncertainty))
            for pair, value, uncertainty in zip(unique_pairs, raw, sd)
        }
