import logging
import threading
from copy import copy

import numpy as np
import pandas as pd
from scikit_mol.conversions import SmilesToMolTransformer
from scikit_mol.descriptors import MolecularDescriptorTransformer
from sklearn.base import TransformerMixin, check_is_fitted, clone
from sklearn.compose import make_column_transformer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.utils._indexing import _safe_indexing
from sklearn.utils.metaestimators import _BaseComposition

from msol.utils import canonicalize_smiles as _canon_smiles

logger = logging.getLogger(__name__)

# Persisted model pipelines share mutable descriptor caches across serving threads.
# Keep the lock outside transformer instances so model pickles remain compatible.
_SMILES_CACHE_LOCK = threading.RLock()


class LinearMixtureTransformer(TransformerMixin, _BaseComposition):
    """Applies a transform to a several columns of an array and combines the results using a weighted sum.

    This estimator is designed to create weighted combinations of multiple columns.
    The transformer will be applied to each column individually and the results will be

    Parameters
    ----------
    transformer : object
        The transformer to use. This should be a scikit-learn transformer that implements
        the ``fit`` and ``transform`` methods.
    columns : list of tuples
        A list of tuples, where each tuple contains the name of the column to transform
        and the name of the column containing the weights for that transformation.
        The transformer will be applied to each column individually and the results
        will be combined using the weights from the corresponding weight column.
    required_columns : list of str, optional
        A list of columns that are required. Columns that are not required
        will not be transformed when they have NaN values. Default is that all columns
        are required.

    Attributes
    ----------
    transformers_ : dict
        A dictionary mapping the names of the columns to the transformers used for
        each

    """

    def __init__(
        self,
        transformer,
        columns: list[tuple[str, str]],
        required_columns: list[str] | None = None,
    ):
        self.transformer: TransformerMixin = transformer
        self.columns = columns
        if len(self.columns) == 0:
            raise ValueError(
                "At least one column must be specified for LinearMixtureTransfomer."
            )
        if required_columns is None:
            required_columns = [col[0] for col in columns]
        self.required_columns = required_columns

    def fit(self, X, y=None, **params):
        """Fit all transformers to the data.

        Parameters
        ----------
        X : {array-like, dataframe} of shape (n_samples, n_features)
            Input data, of which specified subsets are used to fit the
            transformers.

        y : array-like of shape (n_samples,), default=None
            Targets for supervised learning.

        **params : dict, default=None
            Parameters to be passed to the underlying transformers' ``fit`` method.

            You can only pass this if metadata routing is enabled, which you
            can enable using ``sklearn.set_config(enable_metadata_routing=True)``.

        Returns
        -------
        self : object
            Fitted transformer.
        """
        self.fit_transform(X, y, **params)
        return self

    def fit_transform(self, X: pd.DataFrame, y=None, **params):
        """Fit all transformers, transform the data and concatenate results.

        Parameters
        ----------
        X : dataframe of shape (n_samples, n_features)
            Input data, of which specified subsets are used to fit the
            transformers.

        y : array-like of shape (n_samples,), default=None
            Targets. Ignored.

        **params : dict, default=None
            Parameters to be passed to the underlying transformers' ``fit`` and
            ``transform`` methods.

            You can only pass this if metadata routing is enabled, which you
            can enable using ``sklearn.set_config(enable_metadata_routing=True)``.

        Returns
        -------
        X_t : {array-like, sparse matrix} of \
                shape (n_samples, sum_n_components)
            Transformed data. The output is a weighted sum of the
            transformed columns, where the weights are taken from the
            corresponding weight columns.
        """
        self.transformers_: dict[str, TransformerMixin] = {}
        self.features_out_: list = []
        Xts = []
        for column, weight_column in self.columns:
            # Mask for rows
            if column in self.required_columns:
                mask = np.ones(X.shape[0], dtype=bool)
            else:
                mask = X[column].notna()

            # Clone transformer
            transformer: TransformerMixin = clone(self.transformer)

            # Select data
            X_view = _safe_indexing(X, mask, axis=0)
            X_view = _safe_indexing(X_view, [column], axis=1)

            # Transform
            if len(X_view) > 0:
                Xt = transformer.fit_transform(X_view, y=None, **params)
            elif len(self.features_out_) > 0:
                Xt = np.zeros((X.shape[0], len(self.features_out_)))
            else:
                raise ValueError(f"{column} must have at least one non-null row.")
            self.transformers_[column] = transformer
            if hasattr(transformer, "get_feature_names_out"):
                features = transformer.get_feature_names_out()
                if len(self.features_out_) == 0:
                    self.features_out_ = list(features)
                elif all(self.features_out_) != all(features):
                    raise ValueError(
                        "The transformer in LinearMixtureTransformer must return the same features consistently."
                    )

            # Set non-selected values to zero
            Xt_final = np.zeros((X.shape[0], Xt.shape[1]))
            if mask.sum() > 0:
                Xt_final[mask, :] = Xt

            # Weighting
            w: pd.Series = _safe_indexing(X, [weight_column], axis=1)
            w = w.to_numpy()
            Xts.append(w * Xt_final)
        return np.sum(Xts, axis=0)

    def transform(self, X):
        """Transform the data using the fitted transformers.

        Parameters
        ----------
        X : {array-like, dataframe} of shape (n_samples, n_features)
            Input data, of which specified subsets are used to fit the
            transformers.

        Returns
        -------
        X_t : {array-like, sparse matrix} of shape (n_samples, sum_n_components)
            Transformed data. The output is a weighted sum of the
            transformed columns, where the weights are taken from the
            corresponding weight columns.

        """
        check_is_fitted(self, "transformers_")
        Xts = []
        for column, weight_column in self.columns:
            # Mask for rows
            if column in self.required_columns:
                mask = np.ones(X.shape[0], dtype=bool)
            else:
                mask = X[column].notna()

            # Get transformer
            transformer = self.transformers_[column]

            # Select data
            X_view = _safe_indexing(X, mask, axis=0)
            X_view = _safe_indexing(X_view, [column], axis=1)

            # Transform (only run if not all masked-out)
            if len(X_view) > 0:
                Xt = transformer.transform(X_view)
            else:
                Xt = np.zeros((X.shape[0], len(self.features_out_)))

            # Set non-selected values to zero
            if Xt.shape[1] != len(self.features_out_):
                raise ValueError(
                    f"Expected {len(self.features_out_)} features, but got {Xt.shape[1]}"
                )
            Xt_final = np.zeros((X.shape[0], Xt.shape[1]))
            if mask.sum() > 0:
                Xt_final[mask] = Xt

            # Weighting
            w: pd.Series = _safe_indexing(X, [weight_column], axis=1)
            w = w.to_numpy()
            Xts.append(w * Xt_final)
        return np.sum(Xts, axis=0)

    def get_feature_names_out(self, input_features=None) -> list:
        check_is_fitted(self, "transformers_")
        return [f"mixture__{col}" for col in self.features_out_]


class SmilesCacheTransformer(TransformerMixin, _BaseComposition):
    """Caches the results of computations done on SMILES strings using the canonical SMILES as the key.

    This transformer is useful for avoiding redundant computations when the same SMILES strings
    appear multiple times in the dataset.

    Parameters
    ----------
    transformer : object
        The transformer to use. This should be a scikit-learn transformer that implements
        the ``fit`` and ``transform`` methods.

    Attributes
    ----------
    cache_ : dict
        A dictionary that maps canonical SMILES strings to their transformed results.
    """

    def __init__(
        self,
        transformer,
        canonicalize_smiles: bool = True,
        overwrite_cache_on_fit: bool = False,
    ):
        self.transformer = transformer
        self.canonicalize_smiles = canonicalize_smiles
        self.overwrite_cache_on_fit = overwrite_cache_on_fit

    def fit(self, X, y=None, **fit_params):
        """Fit the transformer to the unique SMILES strings.

        Parameters
        ----------
        X : array-like of shape (n_samples,)
            Input SMILES strings.

        y : array-like of shape (n_samples,), default=None
            Targets for supervised learning.

        **fit_params : dict
            Additional fit parameters.

        Returns
        -------
        self : object
            Fitted transformer.
        """

        with _SMILES_CACHE_LOCK:
            has_cache = getattr(self, "cache_", None) is not None
            if not has_cache or (has_cache and self.overwrite_cache_on_fit):
                self.smiles_to_idx_ = {}
                self.cache_ = None
                min_idx = 0
            else:
                min_idx = max(self.smiles_to_idx_.values()) + 1
            if isinstance(X, list) or X.ndim == 1:
                unique_smiles = pd.Series(X).unique()
            else:
                unique_smiles = pd.Series(_safe_indexing(X, 0, axis=1)).unique()

            if self.canonicalize_smiles:
                unique_smiles = list(
                    set([_canon_smiles(smiles) for smiles in unique_smiles])
                )
            idx = min_idx
            transform_smiles = []
            for smiles in unique_smiles:
                if smiles not in self.smiles_to_idx_:
                    self.smiles_to_idx_[smiles] = idx
                    transform_smiles.append(smiles)
                    idx += 1
            if len(transform_smiles) == 0:
                return self
            Xt = self.transformer.fit_transform(transform_smiles, y, **fit_params)
            if self.cache_ is None:
                self.cache_ = Xt
            else:
                self.cache_ = np.concatenate((self.cache_, Xt), axis=0)
        return self

    def transform(self, X):
        """Transform the SMILES strings using the cache.

        Parameters
        ----------
        X : array-like of shape (n_samples,)
            Input SMILES strings.

        Returns
        -------
        X_t : array-like of shape (n_samples, n_features)
            Transformed data.
        """
        with _SMILES_CACHE_LOCK:
            self.fit(X)
            if not isinstance(X, list) and X.ndim > 1:
                X = pd.Series(_safe_indexing(X, 0, axis=1)).to_list()
            if self.canonicalize_smiles:
                X = [_canon_smiles(smiles) for smiles in X]
            idxs = []
            for smiles in X:
                if smiles not in self.smiles_to_idx_:
                    raise ValueError(
                        f"SMILES {smiles} not found in cache. Please fit the transformer first."
                    )
                idx = self.smiles_to_idx_[smiles]
                if idx >= len(self.cache_):
                    raise ValueError(
                        f"Index {idx} is out of bounds for cache with size {len(self.cache_)}: {smiles}"
                    )
                idxs.append(idx)
            return self.cache_[idxs]

    def get_feature_names_out(self, input_features=None) -> list:
        return self.transformer.get_feature_names_out(input_features=input_features)


class IdentityTransformer(TransformerMixin):
    """A transformer that returns the input data unchanged."""

    def __init__(self, *args, **kwargs):
        super().__init__()

    def fit(self, X, y=None):
        """Fit the transformer. This is a no-op for IdentityTransformer.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input data.

        y : array-like of shape (n_samples,), default=None
            Targets for supervised learning.

        Returns
        -------
        self : object
            Fitted transformer.
        """
        return self

    def transform(self, X):
        """Transform the data by returning it unchanged.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input data.

        Returns
        -------
        X_t : array-like of shape (n_samples, n_features)
            Transformed data (same as input).
        """
        return X


def make_mixture_descriptor_transformer(
    solvent_smiles_columns: list[str],
    volume_fraction_columns: list[str],
    required_solvent_columns: list[str] | None = None,
    solvent_desc_list: str | list[str] = "all",
    solute_smiles_column: str | None = None,
    solute_desc_list: str | list[str] = "all",
    safe_inference_mode: bool = False,
    n_jobs: int = 1,
    cache_results: bool = True,
):
    """Creates a transformer that calculates solvent and (optionally) solute descriptors.

    Solvent descriptors are calculated as a weighted sum of the descriptors of each solvent,
    where the weights are given by the volume fractions of each solvent.

    Parameters
    ----------
    solvent_smiles_columns : list of str
        The names of the columns containing solvent SMILES strings.
    volume_fraction_columns : list of str
        The names of the columns containing volume fractions for each solvent
    required_solvent_columns : list of str, optional
        The names of the columns containing solvent SMILES strings that are required,
        by default None.
    solvent_desc_list : str or list of str
        Solvent descriptors to calculate. Can either be "all" for all descriptors,
        "reduced" for a smaller list, a specific list of descriptor names,
        by default "all".
    solute_smiles_column : str, optional
        The name of the column containing solute SMILES strings, by default None.
    solute_desc_list : str or list of str
        Solute descriptors to calculate. Can either be "all" for all descriptors,
        "reduced" for a smaller list, a specific list of descriptor names,
        by default "all".
    safe_inference_mode : bool, optional
        Whether to use safe inference mode for the transformers, by default False.
    n_jobs : int, optional
        The number of jobs to use for the transformers. Set to -1 to use all available cores.
        by default 1.
    cache_results : bool, optional
        Whether to cache the results of the transformations. Use this if the same molecule is repeated
        multiple times to prevent recalculating the descriptors., by default False.

    Returns
    -------
    FeatureUnion
        A scikit-learn FeatureUnion that combines solute and solvent fingerprint transformations.
    """
    tr_list = MolecularDescriptorTransformer().desc_list
    # Drop RDKit's Ipc (information content) descriptor: it grows combinatorially with
    # molecule size, producing values up to ~1e14 for large solutes that dominate the
    # feature scale and drive severe out-of-distribution extrapolation (a single big
    # saponin gave an 8-log solubility overshoot). Excluding it here covers every caller
    # ("all" and "reduced" branches, solute and solvent) including MSol's default.
    tr_list = [dsc for dsc in tr_list if dsc != "Ipc"]
    if solute_desc_list == "all":
        solute_desc_list = copy(tr_list)
    if solute_desc_list == "reduced":
        solute_desc_list = [dsc for dsc in tr_list if "fr_" not in dsc]
    if solvent_desc_list == "all":
        solvent_desc_list = copy(tr_list)
    if solvent_desc_list == "reduced":
        solvent_desc_list = [dsc for dsc in tr_list if "fr_" not in dsc]

    CacheTransform = (
        # FunctionTransformer is the identity when no func is passed
        SmilesCacheTransformer if cache_results else IdentityTransformer
    )

    solvent_fp_transformer = (
        "solvent_descriptors",
        LinearMixtureTransformer(
            transformer=CacheTransform(
                make_pipeline(
                    SmilesToMolTransformer(
                        safe_inference_mode=safe_inference_mode, n_jobs=n_jobs
                    ),
                    MolecularDescriptorTransformer(
                        desc_list=solvent_desc_list,
                        safe_inference_mode=safe_inference_mode,
                        n_jobs=n_jobs,
                    ),
                )
            ),
            columns=[
                (
                    solvent_column,
                    volume_fraction_column,
                )
                for solvent_column, volume_fraction_column in zip(
                    solvent_smiles_columns,
                    volume_fraction_columns,
                )
            ],
            required_columns=required_solvent_columns,
        ),
    )
    if solute_smiles_column is not None:
        solute_fp_transformer = (
            "solute_descriptors",
            make_column_transformer(
                (
                    CacheTransform(
                        make_pipeline(
                            SmilesToMolTransformer(
                                safe_inference_mode=safe_inference_mode,
                                n_jobs=n_jobs,
                            ),
                            MolecularDescriptorTransformer(
                                desc_list=solute_desc_list,
                                safe_inference_mode=safe_inference_mode,
                                n_jobs=n_jobs,
                            ),
                        ),
                    ),
                    solute_smiles_column,
                ),
            ),
        )
        return FeatureUnion([solute_fp_transformer, solvent_fp_transformer])
    else:
        return FeatureUnion([solvent_fp_transformer])
