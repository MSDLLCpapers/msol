"""Standalone sklearn random forests and train-fitted numeric preprocessing.

The numeric transform follows the applicable default AutoGluon 1.5 feature path:
``PipelineFeatureGenerator``/``AsTypeFeatureGenerator`` remove constants, enforce
training dtypes and encode two-valued numeric columns; ``DropDuplicates`` removes
train-observed duplicates; ``RFModel._preprocess`` fills NaNs with zero and casts
to float32. Duplicate candidates use the same seeded 1000/5000-row sampling.

This is deliberately not a replacement for AutoGluon's general feature generator:
only ordinary NumPy integer/float DataFrame columns with unique string names are
supported, not categorical/text/datetime/bool/nullable-extension inputs. Existing
scientific descriptor cleaning, median imputation and supervised pruning happen
upstream and remain unchanged. All decisions here are fitted on training rows
only, unlike an AutoGluon run that may fit its feature generator on extra unlabeled
rows. No equivalence to AutoGluon search, bagging, stacking or fitted forests is
claimed. A real sklearn Pipeline persists both this transform and its estimator.
"""

from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

_RF_KEYS = ("n_estimators", "max_leaf_nodes", "num_cpus", "random_state")
_AG_ONLY_KEYS = frozenset(
    {
        "dynamic_stacking",
        "hyperparameters",
        "num_bag_folds",
        "num_stack_levels",
        "fit_weighted_ensemble",
        "auto_stack",
    }
)


def validate_rf_training(value) -> dict | None:
    """Return the canonical four-integer RF profile, or None for the AG path."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != set(_RF_KEYS):
        raise ValueError(f"rf_training must contain exactly {', '.join(_RF_KEYS)}")
    profile = {}
    for key in _RF_KEYS:
        setting = value[key]
        if isinstance(setting, bool) or not isinstance(setting, Integral):
            raise ValueError(f"rf_training.{key} must be an integer")
        setting = int(setting)
        minimum = 0 if key == "random_state" else 2 if key == "max_leaf_nodes" else 1
        if setting < minimum or (key == "random_state" and setting > 2**32 - 1):
            raise ValueError(f"Invalid rf_training.{key}: {setting}")
        profile[key] = setting
    return profile


def add_rf_training_arguments(parser):
    """Add opt-in RF flags without altering the default AutoGluon invocation."""
    for key in _RF_KEYS:
        parser.add_argument(
            f"--rf-{key.replace('_', '-')}",
            type=int,
            default=None,
            help=f"Standalone RF {key}; requires all four --rf-* settings",
        )


def rf_training_from_flags(args) -> dict | None:
    """Resolve all four RF flags together; reject a partially specified profile."""
    values = {key: getattr(args, f"rf_{key}", None) for key in _RF_KEYS}
    if all(value is None for value in values.values()):
        return None
    return validate_rf_training(values)


def rf_training_settings(settings, profile) -> dict:
    """Sign RF estimator settings, retaining non-estimator scientific settings."""
    profile = validate_rf_training(profile)
    if profile is None:
        return dict(settings)
    resolved = {
        key: value
        for key, value in settings.items()
        if not key.startswith("ag_") and key not in _AG_ONLY_KEYS
    }
    resolved.update(estimator_backend="random_forest", rf_training=profile)
    return resolved


class NumericFeaturePreprocessor(TransformerMixin, BaseEstimator):
    """Train-only constant/type/two-value/duplicate selection, then RF float32.

    Two-value encoding maps the larger nonmissing training value to 1; unseen
    values and NaN map to 0. For nonbinary columns, inference reuses the original
    NumPy dtype (integer NaNs become zero before casting). Train constants and
    later duplicate columns stay discarded even if held-out values differ. When
    nothing survives, the same zero-valued dummy feature is used for every row.
    """

    @staticmethod
    def _frame(X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("RF numeric preprocessing requires a pandas DataFrame")
        if not X.columns.is_unique or not all(isinstance(c, str) for c in X.columns):
            raise ValueError("RF feature names must be unique strings")
        return X

    @staticmethod
    def _duplicate_columns(X, keep):
        # Numeric values are compared across original int/float dtypes, with NaN
        # positions significant, as in AG's numeric duplicate fingerprints.
        return list(X.columns[X.T.duplicated(keep=keep)])

    def fit(self, X, y=None):
        X = self._frame(X)
        if not len(X):
            raise ValueError("RF preprocessing requires nonempty training rows")
        unsupported = [
            name
            for name, dtype in X.dtypes.items()
            if not isinstance(dtype, np.dtype) or dtype.kind not in "iuf"
        ]
        if unsupported:
            raise ValueError(f"RF requires NumPy integer/float features: {unsupported}")
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.dtypes_ = {name: X[name].dtype for name in X if len(X[name].unique()) > 1}
        self.binary_values_ = {}
        for name in self.dtypes_:
            values = X[name].unique()
            if len(values) == 2:
                values.sort()
                self.binary_values_[name] = (
                    values[0] if pd.isna(values[1]) else values[1]
                )
        transformed = self._typed_frame(X)
        if len(X) > 1000:
            initial = transformed.sample(1000, random_state=0, replace=True)
            candidates = self._duplicate_columns(initial, keep=False)
            final = transformed[candidates]
        else:
            final = transformed
        if len(final) > 5000:
            final = final.sample(5000, random_state=0, replace=True)
        duplicates = set(self._duplicate_columns(final, keep="first"))
        self.columns_ = [name for name in self.dtypes_ if name not in duplicates]
        return self

    def _typed_frame(self, X, columns=None):
        transformed = {}
        for name in self.dtypes_ if columns is None else columns:
            dtype = self.dtypes_[name]
            values = X[name]
            if name in self.binary_values_:
                values = (values == self.binary_values_[name]).astype(np.int8)
            else:
                if dtype.kind in "iu":
                    values = values.fillna(0)
                values = values.astype(dtype, copy=False)
            transformed[name] = values
        return pd.DataFrame(transformed, index=X.index)

    def transform(self, X):
        check_is_fitted(self, "columns_")
        X = self._frame(X)
        if not self.columns_:
            return np.zeros((len(X), 1), dtype=np.float32)
        # Dropped training features are intentionally not required at inference.
        missing = [name for name in self.columns_ if name not in X]
        if missing:
            raise ValueError(f"Missing fitted RF features: {missing}")
        return self._typed_frame(X, self.columns_).fillna(0).to_numpy(dtype=np.float32)


def fit_random_forest(X, y, profile) -> Pipeline:
    """Fit exactly one sklearn RandomForestRegressor on all supplied train rows."""
    profile = validate_rf_training(profile)
    if profile is None:
        raise ValueError("fit_random_forest requires rf_training")
    predictor = Pipeline(
        [
            ("numeric", NumericFeaturePreprocessor()),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=profile["n_estimators"],
                    max_leaf_nodes=profile["max_leaf_nodes"],
                    n_jobs=profile["num_cpus"],
                    random_state=profile["random_state"],
                    bootstrap=True,
                ),
            ),
        ]
    )
    return predictor.fit(X, np.asarray(y, dtype=float))
