"""Lovette Hansen-parameter per-solute solubility model.

Implements :class:`msol.models.SolubilityModel` for the few-shot comparison track
(``scripts/05_few_shot_comparison.py``): four per-solute coefficients ``x1``-``x4``
are fit from a solute's own support measurements, then the held-out (query) curves
are predicted.

The model regresses solubility (g/L) through a Hansen-solubility-parameter
sigmoid::

    Y = (x4 / (2.7613 T)) * (x1 + x2 + x3
        + vm^(1/3) f Jerg (dd^2 + b dp^2 + a dh^2)
        - 2 sqrt(x1) sqrt(f vm^(1/3) Jerg dd^2)
        - 2 sqrt(x2) sqrt(b f vm^(1/3) Jerg dp^2)
        - 2 sqrt(x3) sqrt(a f vm^(1/3) Jerg dh^2))
    solubility_g_per_L = 1230 * sigmoid(-Y)

where ``vm/dd/dp/dh/f/a/b`` are per-solvent Hansen parameters read from the
vendored ``solvent_parameters.csv`` (mapped by canonical SMILES) and mixed by
volume fraction. Per solute the four coefficients are fit with ``lmfit`` across
``leastsq``, ``nelder``, ``shgo`` and ``basinhopping``; the best successful
``chisqr`` wins. The default ensemble retains eight KFold members. Parameter-free
Hansen terms are prepared once per fit group, not recomputed by each residual.
The equation fits g/L: molar observations are multiplied by molecular weight,
and :meth:`Lovette.predict` divides g/L predictions by molecular weight for mol/L.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from functools import lru_cache
from math import sqrt
from typing import Literal

import numpy as np
import pandas as pd
from lmfit import Parameters, minimize
from lmfit.minimizer import MinimizerResult
from sklearn.base import BaseEstimator, RegressorMixin, check_is_fitted
from sklearn.model_selection import KFold

from msol.constants import LOVETTE_SOLVENT_PARAMS_PATH
from msol.models.base import SolubilityModel
from msol.utils import canonicalize_smiles as _canonicalize_smiles
from msol.utils import get_mw

logger = logging.getLogger(__name__)

# Physical constants (CGS-ish; matches the reference equation's unit choices).
kb = 1.380649 * 10**-23
N0 = 6.022 * 10**23
J_to_erg = 10000000

# Vendored Hansen-parameter table (packaged sibling data), mapped by SMILES.
SOLVENT_PARAMETERS_PATH = LOVETTE_SOLVENT_PARAMS_PATH
SOLVENT_PARAMETERS_ID_COL = "db_id"
SOLVENT_PARAMETERS_SMILES_COL = "smiles"


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


@lru_cache(maxsize=None)
def _solvent_table(path):
    """Read immutable asset records once; fitted models own their DataFrames."""
    table = pd.read_csv(path)
    return tuple(table.columns), tuple(table.itertuples(index=False, name=None))


def _solvent_frame():
    columns, rows = _solvent_table(str(SOLVENT_PARAMETERS_PATH))
    return pd.DataFrame.from_records(rows, columns=columns)


@lru_cache(maxsize=None)
def _solvent_ids(path, canonicalize):
    columns, rows = _solvent_table(path)
    smiles_index = columns.index(SOLVENT_PARAMETERS_SMILES_COL)
    id_index = columns.index(SOLVENT_PARAMETERS_ID_COL)
    return tuple(
        (
            _canonicalize_smiles(row[smiles_index], "error")
            if canonicalize
            else row[smiles_index],
            row[id_index],
        )
        for row in rows
    )


@dataclass(frozen=True)
class _PreparedLovette:
    """Parameter-independent arrays, retaining the original operation order."""

    denominator: np.ndarray
    solvent_energy: np.ndarray
    dispersion_root: np.ndarray
    polar_root: np.ndarray
    hydrogen_root: np.ndarray

    def evaluate(self, x1, x2, x3, x4):
        # The output array is also the transient workspace; cached terms stay immutable.
        Y = x1 + x2 + x3 + self.solvent_energy
        Y -= 2 * sqrt(x1) * self.dispersion_root
        Y -= 2 * sqrt(x2) * self.polar_root
        Y -= 2 * sqrt(x3) * self.hydrogen_root
        Y *= x4 / self.denominator
        # Same 1230 * sigmoid(-Y), with identical arithmetic and overflow behavior.
        np.exp(Y, out=Y)
        Y += 1
        np.divide(1.0, Y, out=Y)
        Y *= 1230
        return Y


class LovetteTransformer(BaseEstimator):
    """Map solute / solvent SMILES to the integer ids ``LovetteModel`` expects.

    Solutes are factorized to a per-fit id (0 reserved for unknown); solvents are
    mapped to their ``db_id`` in the vendored Hansen table (0 when unknown / not in
    the table). Ported verbatim from the reference transformer.
    """

    def __init__(
        self,
        solute_smiles_column: str,
        solvent_smiles_columns: list[str],
        solubility_column: str = "concentration (mol/L solvent)",
        handle_unknown_solutes: Literal["error", "ignore", "warn"] = "error",
        required_solvent_columns: list[str] | None = None,
        handle_unknown_solvents: Literal["error", "ignore", "warn"] = "error",
        remainder: Literal["drop", "passthrough"] = "passthrough",
        canonicalize_smiles: bool = True,
        handle_canonicalizer_errors: Literal["error", "ignore", "warn"] = "error",
        fully_dissolved_column: str | None = None,
        clear_parameters_on_fit: bool = False,
    ):
        self.solute_smiles_column = solute_smiles_column
        self.solvent_smiles_columns = solvent_smiles_columns
        self.solubility_column = solubility_column
        self.handle_unknown_solutes = handle_unknown_solutes
        self.required_solvent_columns = required_solvent_columns or []
        self.handle_unknown_solvents = handle_unknown_solvents
        self.remainder = remainder
        self.canonicalize_smiles = canonicalize_smiles
        self.handle_canonicalizer_errors = handle_canonicalizer_errors
        self.clear_parameters_on_fit = clear_parameters_on_fit
        self.fully_dissolved_column = fully_dissolved_column

    def fit(self, X: pd.DataFrame, y=None) -> "LovetteTransformer":
        self.fit_transform(X)
        return self

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        return self._register_and_transform(X, clear=self.clear_parameters_on_fit)

    def register_query(self, X: pd.DataFrame) -> pd.DataFrame:
        """Extend query-only IDs without a fit or resetting existing registrations."""
        return self._register_and_transform(X, clear=False)

    def _register_and_transform(self, X, *, clear):
        X = X.copy()

        self._check_input(X)

        # Canonicalize solute smiles
        if self.canonicalize_smiles:
            X[self.solute_smiles_column] = X[self.solute_smiles_column].apply(
                _canonicalize_smiles,
                args=(self.handle_canonicalizer_errors,),
            )
            X[self.solute_smiles_column] = (
                X[self.solute_smiles_column].astype(str).replace("nan", None)
            )

        # Generate solute to id map
        has_parameter = hasattr(self, "solute_smiles_to_id_")
        if not has_parameter or clear:
            self.solute_smiles_to_id_ = {}
            # Nans will be encoded as id 0
            ids, unique = pd.factorize(
                X[self.solute_smiles_column], use_na_sentinel=True
            )
            X["solute_id"] = ids + 1
            self.solute_smiles_to_id_.update(
                {name: idx + 1 for idx, name in enumerate(unique)}
            )
        else:
            for solute in X[self.solute_smiles_column].unique():
                if solute not in self.solute_smiles_to_id_:
                    self.solute_smiles_to_id_[solute] = (
                        len(self.solute_smiles_to_id_) + 1
                    )
            X["solute_id"] = X[self.solute_smiles_column].map(self.solute_smiles_to_id_)

        # Canonicalize solvent smiles
        if self.canonicalize_smiles:
            for col in self.solvent_smiles_columns:
                X[col] = X[col].apply(
                    _canonicalize_smiles,
                    args=(self.handle_canonicalizer_errors,),
                )
                X[col] = X[col].fillna(value=pd.NA)

        # The immutable table lookup is shared; registrations remain per transformer.
        solvent_parameters = dict(
            _solvent_ids(str(SOLVENT_PARAMETERS_PATH), self.canonicalize_smiles)
        )
        if SOLVENT_PARAMETERS_ID_COL in X.columns:
            raise ValueError(f"{SOLVENT_PARAMETERS_ID_COL} is a reserved column name")
        has_parameter = hasattr(self, "solvent_smiles_to_id_")
        if not has_parameter or clear:
            self.solvent_smiles_to_id_ = {}
        for i, solvent_smiles_column in enumerate(self.solvent_smiles_columns):
            solvent_ids = X[solvent_smiles_column].map(solvent_parameters)
            # Check for unmapped solvents
            if solvent_smiles_column in self.required_solvent_columns:
                no_match = X[solvent_ids.isna()]
            else:
                no_match = X[X[solvent_smiles_column].notna() & solvent_ids.isna()]
            if no_match.shape[0] > 0:
                message = (
                    f"Unknown solvent smiles found in {solvent_smiles_column} during fit:"
                    f"{no_match[solvent_smiles_column].unique()}"
                )
                if self.handle_unknown_solvents == "error":
                    raise ValueError(message)
                elif self.handle_unknown_solvents == "warn" or (
                    self.handle_unknown_solvents == "drop"
                    and solvent_smiles_column not in self.required_solvent_columns
                ):
                    warnings.warn(message)
                elif self.handle_unknown_solvents == "ignore":
                    warnings.warn(
                        f"Ignoring {(len(no_match))} rows with unknown solvents found in {solvent_smiles_column} during fit:"
                        f"{no_match[solvent_smiles_column].unique()}"
                    )
                    unmatched = no_match[solvent_smiles_column].unique()
                    solvent_ids.loc[X[solvent_smiles_column].isin(unmatched)] = 0
                else:
                    raise ValueError(
                        f"Unknown handle_unknown value: {self.handle_unknown_solvents}"
                    )

            # Update mapping dictionary
            self.solvent_smiles_to_id_.update(
                dict(zip(X[solvent_smiles_column], solvent_ids))
            )

            # Map
            X[f"__solvent_{i + 1}_id"] = X[solvent_smiles_column].map(
                self.solvent_smiles_to_id_
            )

        # Set solubility
        if self.solubility_column in X.columns:
            X["__solubility"] = X[self.solubility_column]

        # Create saturated column
        if (
            self.fully_dissolved_column is not None
            and self.fully_dissolved_column in X.columns
        ):
            X["__saturated"] = X[self.fully_dissolved_column]
        else:
            X["__saturated"] = False

        return X

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        self._check_input(X)

        # Canonicalize solute smiles
        if self.canonicalize_smiles:
            X[self.solute_smiles_column] = X[self.solute_smiles_column].apply(
                _canonicalize_smiles,
                args=(self.handle_canonicalizer_errors,),
            )
            X[self.solute_smiles_column] = (
                X[self.solute_smiles_column].astype(str).replace("nan", None)
            )

        # Map solutes
        X["solute_id"] = X[self.solute_smiles_column].map(self.solute_smiles_to_id_)
        no_solute_match = X[X["solute_id"].isna()]
        if no_solute_match.shape[0] > 0:
            message = (
                f"Unknown solute found in {self.solute_smiles_column} during transform:"
                f"{no_solute_match[self.solute_smiles_column].unique()}"
            )
            if self.handle_unknown_solutes == "error":
                raise ValueError(message)
            elif self.handle_unknown_solutes == "warn":
                warnings.warn(message)
            elif self.handle_unknown_solutes == "ignore":
                warnings.warn(
                    f"Ignoring rows with unknown solutes found in {self.solute_smiles_column} during transform:"
                    f"{no_solute_match[self.solute_smiles_column].unique()}"
                )
            else:
                raise ValueError(
                    f"Unknown handle_unknown_solutes value: {self.handle_unknown_solutes}"
                )
            unmatched = no_solute_match[self.solute_smiles_column].unique()
            X.loc[X[self.solute_smiles_column].isin(unmatched), "solute_id"] = 0

        # Canonicalize solvent smiles
        if self.canonicalize_smiles:
            for col in self.solvent_smiles_columns:
                X[col] = X[col].apply(
                    _canonicalize_smiles,
                    args=(self.handle_canonicalizer_errors,),
                )
                X[col] = X[col].astype(str).replace("nan", None)

        # Map solvents
        for i, solvent_smiles_column in enumerate(self.solvent_smiles_columns):
            X[f"__solvent_{i + 1}_id"] = X[solvent_smiles_column].map(
                self.solvent_smiles_to_id_
            )
            if solvent_smiles_column in self.required_solvent_columns:
                no_solvent_match = X[X[f"__solvent_{i + 1}_id"].isna()]
            else:
                no_solvent_match = X[
                    (X[solvent_smiles_column].notna())
                    & (X[f"__solvent_{i + 1}_id"].isna())
                ]

            if no_solvent_match.shape[0] > 0:
                message = (
                    f"Unknown solvent(s) found in {solvent_smiles_column} during transform:"
                    f"{no_solvent_match[solvent_smiles_column].unique()}"
                )
                if self.handle_unknown_solvents == "error":
                    raise ValueError(message)
                elif self.handle_unknown_solvents == "warn":
                    warnings.warn(message)
                elif self.handle_unknown_solvents == "ignore" and (
                    solvent_smiles_column in self.required_solvent_columns
                ):
                    unmatched = no_solvent_match[solvent_smiles_column].unique()
                    X.loc[
                        X[solvent_smiles_column].isin(unmatched),
                        f"__solvent_{i + 1}_id",
                    ] = 0
                elif self.handle_unknown_solvents == "ignore":
                    continue
                else:
                    raise ValueError(
                        f"Unknown handle_unknown value: {self.handle_unknown_solvents}"
                    )
        # Create saturated column
        if (
            self.fully_dissolved_column is not None
            and self.fully_dissolved_column in X.columns
        ):
            X["__saturated"] = X[self.fully_dissolved_column]
        else:
            X["__saturated"] = False

        features = self.get_feature_names_out(input_features=X.columns)

        return X[features]

    def _check_input(self, X: pd.DataFrame):
        input_columns = [
            self.solute_smiles_column,
            *self.solvent_smiles_columns,
        ]

        for input_column in input_columns:
            if input_column not in X.columns:
                raise ValueError(f"Input column {input_column} not found in X")

    def get_feature_names_out(self, input_features=None):
        output_features = [
            "solute_id",
            *[
                f"__solvent_{i + 1}_id"
                for i, _ in enumerate(self.solvent_smiles_columns)
            ],
            "__saturated",
        ]
        if self.remainder == "passthrough" and input_features is not None:
            passthrough_columns = set(input_features) - set(
                [
                    self.solute_smiles_column,
                    *self.solvent_smiles_columns,
                    *output_features,
                ]
            )
            output_features = list(input_features) + list(passthrough_columns)
            output_features = list(set(output_features))
        return output_features


class LovetteModel(RegressorMixin, BaseEstimator):
    r"""Per-solute Lovette-equation regressor over Hansen solvent parameters.

    Fits the four coefficients ``x1``-``x4`` per solute id from that solute's rows;
    the solvent parameters are read from the vendored Hansen CSV and blended by
    volume fraction. Ported verbatim from the reference model (the temperature-bin
    fitting branch is retained but off by default).
    """

    solvent_parameter_columns = set(["vm", "dd", "dp", "dh", "f", "a", "b"])

    def __init__(
        self,
        solute_id_column: str = "solute_id",
        n_solvents: int | None = 1,
        solvent_id_columns: list[str] | None = None,
        required_solvent_columns: list[str] | None = None,
        volume_fraction_columns: list[str] | None = None,
        temperature_column: str = "temperature",
        fit_solute_parameters: bool = True,
        fit_solvent_parameters: bool = False,
        clear_parameters_on_fit: bool = False,
        mask_fully_dissolved: bool = False,
        fit_per_temperature: bool = False,
        temperature_bin_width: float = 5.0,
        min_samples_per_temp_bin: int = 3,
    ):
        self.solute_id_column = solute_id_column
        self.n_solvents = n_solvents
        self.solvent_id_columns = solvent_id_columns
        if self.solvent_id_columns is None and n_solvents:
            self.solvent_id_columns = [
                f"__solvent_{i + 1}_id" for i in range(n_solvents)
            ]
        elif self.solvent_id_columns is None:
            raise ValueError(
                "Either n_solvents or solvent_id_columns must be specified"
            )
        elif len(self.solvent_id_columns) == 0:
            raise ValueError("solvent_id_columns must not be empty")
        self.required_solvent_columns = required_solvent_columns or [
            self.solvent_id_columns[0]
        ]
        self.volume_fraction_columns: list[str] = volume_fraction_columns or []
        if len(self.solvent_id_columns) == 1 and self.volume_fraction_columns:
            raise ValueError(
                "Volume fraction columns shuould not be passed when there is one solvent."
            )
        if len(self.solvent_id_columns) > 1 and (
            len(self.volume_fraction_columns) != len(self.solvent_id_columns)
        ):
            raise ValueError(
                f"Number of volume_fraction_columns must match number of solvents ({len(self.solvent_id_columns)})"
            )
        self.temperature_column = temperature_column
        self.fit_solute_parameters = fit_solute_parameters
        self.fit_solvent_parameters = fit_solvent_parameters
        self.clear_parameters_on_fit = clear_parameters_on_fit
        self.mask_saturated = mask_fully_dissolved
        self.fit_per_temperature = fit_per_temperature
        self.temperature_bin_width = temperature_bin_width
        self.min_samples_per_temp_bin = min_samples_per_temp_bin
        self._check_input_columns()

    def fit(self, X: pd.DataFrame, y=None):
        self._check_input(X)
        has_parameters = hasattr(self, "solute_parameters_")
        if (has_parameters and self.clear_parameters_on_fit) or not has_parameters:
            self.solute_parameters_ = {}
            self.fit_diagnostics_ = {}
        if not hasattr(self, "fit_diagnostics_"):
            self.fit_diagnostics_ = {}
        if self.fit_solvent_parameters:
            raise NotImplementedError("Fitting solvent parameters is not implemented")
        else:
            self.solvent_parameters_ = _solvent_frame()
            id_column = SOLVENT_PARAMETERS_ID_COL
            self.solvent_parameters_[id_column] = self.solvent_parameters_[
                id_column
            ].astype(int)
            self.solvent_parameters_.set_index(SOLVENT_PARAMETERS_ID_COL, inplace=True)
        self._check_solvent_parameters()

        if not self.fit_solute_parameters and not self.fit_solvent_parameters:
            raise ValueError(
                "At least one of fit_solute_parameters or fit_solvent_parameters must be True."
            )

        if self.fit_solute_parameters:
            self._fit_solutes(X)

        if self.fit_solvent_parameters:
            raise NotImplementedError("Fitting solvent parameters is not implemented")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, attributes=["solute_parameters_", "solvent_parameters_"])
        self._check_input(X)
        yhat = np.full(len(X), np.nan)
        solvent_parameters = self._get_solvent_parameters(X)
        temperatures = X[self.temperature_column].to_numpy()
        groups = X.groupby(self.solute_id_column, sort=False, dropna=False).indices
        for solute_id, positions in groups.items():
            if solute_id == 0:
                continue
            if self.fit_per_temperature:
                bins = self._get_temperature_bin(temperatures[positions])
                subgroups = [
                    positions[bins == temp_bin] for temp_bin in pd.unique(bins)
                ]
            else:
                subgroups = [positions]
            for selected in subgroups:
                if self.fit_per_temperature:
                    parameters = self._get_solute_parameters_for_temp(
                        solute_id, temperatures[selected[0]]
                    )
                else:
                    if solute_id not in self.solute_parameters_:
                        raise ValueError(
                            f"Solute ID {solute_id} not found in fitted solute parameters."
                        )
                    parameters = self.solute_parameters_[solute_id]
                valid = ~solvent_parameters.iloc[selected].isna().any(axis=1).to_numpy()
                selected = selected[valid]
                if not len(selected):
                    continue
                prepared = self._prepare_equation(
                    temperatures[selected], solvent_parameters.iloc[selected]
                )
                yhat[selected] = prepared.evaluate(**parameters)
        return yhat

    def _fit_solutes(self, X: pd.DataFrame, y=None):
        self._check_input(X)

        # Decide grouping strategy based on configuration
        if self.fit_per_temperature:
            X = X.copy()
            X["__temp_bin"] = self._get_temperature_bin(X[self.temperature_column])
            grouper = X.groupby([self.solute_id_column, "__temp_bin"])
        else:
            grouper = X.groupby(self.solute_id_column)

        # Fit each group separately
        for group_key, group_df in grouper:
            if self.fit_per_temperature:
                solute_id, temp_bin = group_key

                if len(group_df) < self.min_samples_per_temp_bin:
                    logger.warning(
                        f"Skipping solute {solute_id} at temp bin {temp_bin} "
                        f"(~{temp_bin * self.temperature_bin_width}K): "
                        f"only {len(group_df)} samples (minimum: {self.min_samples_per_temp_bin})"
                    )
                    continue

                storage_key = (solute_id, temp_bin)
            else:
                solute_id = group_key
                storage_key = solute_id

            # Solute parameters
            params = Parameters()
            params.add("x1", value=20, min=0, max=1000)
            params.add("x2", value=20, min=0, max=200)
            params.add("x3", value=20, min=0, max=200)
            params.add("x4", value=100, min=0, max=1000)

            # Args
            y_solute = group_df["__solubility"].values
            saturated = group_df["__saturated"].values
            solvent_parameters = self._get_solvent_parameters(group_df)
            temperature = group_df[self.temperature_column].values
            prepared = self._prepare_equation(temperature, solvent_parameters)

            # Optimize
            all_params = []
            chisqrs = []
            attempts = []
            successful_methods = []
            for method in ["leastsq", "nelder", "shgo", "basinhopping"]:
                result: MinimizerResult = minimize(
                    self._minimize_func_solute,
                    params,
                    args=(prepared, y_solute, saturated),
                    method=method,
                )
                attempts.append(
                    {
                        "method": method,
                        "success": bool(result.success),
                        "chisqr": float(result.chisqr),
                        "nfev": int(result.nfev),
                    }
                )
                if result.success:
                    all_params.append(result.params.valuesdict())
                    chisqrs.append(result.chisqr)
                    successful_methods.append(method)

            if len(all_params) == 0:
                raise ValueError(f"Minimization failed: {result.message}")

            # Select the best result
            best_idx = np.argmin(chisqrs)

            # Save parameters with appropriate key
            self.solute_parameters_[storage_key] = all_params[best_idx]
            self.fit_diagnostics_[storage_key] = {
                "attempts": attempts,
                "selected_method": successful_methods[best_idx],
                "chisqr": float(chisqrs[best_idx]),
            }

    def _minimize_func_solute(
        self,
        params: Parameters,
        prepared: _PreparedLovette,
        y: np.ndarray,
        saturated: np.ndarray,
    ):
        """Minimize MSE by changing solute parameters for Lovette equation"""
        x1 = params["x1"].value
        x2 = params["x2"].value
        x3 = params["x3"].value
        x4 = params["x4"].value

        yhat = prepared.evaluate(x1, x2, x3, x4)
        residual = y - yhat
        if self.mask_saturated:
            residual[(yhat >= y) & saturated] = 0.0
        return residual

    @staticmethod
    def _prepare_equation(temperature, solvent_parameters):
        f = solvent_parameters["f"].to_numpy()
        a = solvent_parameters["a"].to_numpy()
        b = solvent_parameters["b"].to_numpy()
        vm = solvent_parameters["vm"].to_numpy() / N0
        dd = solvent_parameters["dd"].to_numpy()
        dp = solvent_parameters["dp"].to_numpy()
        dh = solvent_parameters["dh"].to_numpy()
        vm_root = vm ** (1 / 3)
        return _PreparedLovette(
            denominator=2.7613 * temperature,
            solvent_energy=vm_root * f * J_to_erg * (dd**2 + b * dp**2 + a * dh**2),
            dispersion_root=np.sqrt(f * vm_root * J_to_erg * dd**2),
            polar_root=np.sqrt(b * f * vm_root * J_to_erg * dp**2),
            hydrogen_root=np.sqrt(a * f * vm_root * J_to_erg * dh**2),
        )

    @staticmethod
    def _lovette_equation(x1, x2, x3, x4, f, a, b, vm, dd, dp, dh, T) -> np.ndarray:
        """Lovette equation (returns solubility in g/L)."""
        vm = vm / N0
        Y = (x4 / ((2.7613) * T)) * (
            x1
            + x2
            + x3
            + (vm ** (1 / 3)) * f * J_to_erg * (dd**2 + b * dp**2 + a * dh**2)
            - (2 * np.sqrt(x1) * np.sqrt(f * (vm ** (1 / 3)) * J_to_erg * dd**2))
            - (2 * np.sqrt(x2) * np.sqrt(b * f * (vm ** (1 / 3)) * J_to_erg * dp**2))
            - (2 * np.sqrt(x3) * np.sqrt(a * f * (vm ** (1 / 3)) * J_to_erg * dh**2))
        )
        return 1230 * sigmoid(-Y)

    def _get_temperature_bin(self, temperature):
        if isinstance(temperature, pd.Series):
            return (temperature / self.temperature_bin_width).round().astype(int)
        elif isinstance(temperature, np.ndarray):
            return np.round(temperature / self.temperature_bin_width).astype(int)
        else:
            return int(round(temperature / self.temperature_bin_width))

    def _get_solute_parameters_for_temp(self, solute_id, temperature):
        temp_bin = self._get_temperature_bin(temperature)

        # Try exact match first
        if (solute_id, temp_bin) in self.solute_parameters_:
            return self.solute_parameters_[(solute_id, temp_bin)]

        # Fallback: find nearest temperature bin for this solute
        available = [
            (sid, tbin)
            for (sid, tbin) in self.solute_parameters_.keys()
            if sid == solute_id
        ]

        if not available:
            message = f"Solute ID {solute_id} not found in fitted solute parameters."
            raise ValueError(message)

        nearest = min(available, key=lambda x: abs(x[1] - temp_bin))
        message = (
            f"Solute {solute_id}: Using nearest temp bin {nearest[1]} "
            f"(~{nearest[1] * self.temperature_bin_width}K) for requested bin {temp_bin} "
            f"(~{temp_bin * self.temperature_bin_width}K)"
        )
        logger.warning(message)
        warnings.warn(message, UserWarning)
        return self.solute_parameters_[nearest]

    def _check_solvent_parameters(self):
        cols = set(self.solvent_parameters_.columns)
        if not self.solvent_parameter_columns.issubset(cols):
            raise ValueError(
                f"Solvent parameters is missing columns: {self.solvent_parameter_columns - cols}"
            )

    def _check_input_columns(self):
        if self.solute_id_column in self.solvent_parameter_columns:
            raise ValueError(
                f"solute_id_column ({self.solute_id_column}) cannot be the same"
                f"as one of the reserved solvent parameter columns ({self.solvent_parameter_columns})"
            )
        if self.temperature_column in self.solvent_parameter_columns:
            raise ValueError(
                f"temperature_column ({self.temperature_column}) cannot be the same"
                f"as one of the reserved solvent parameter columns ({self.solvent_parameter_columns})"
            )
        for solvent_id_column in self.solvent_id_columns:
            if solvent_id_column in self.solvent_parameter_columns:
                raise ValueError(
                    f"solvent_id_column ({solvent_id_column}) cannot be the same"
                    f"as one of the reserved solvent parameter columns ({self.solvent_parameter_columns})"
                )
        for volume_fraction_column in self.volume_fraction_columns:
            if volume_fraction_column in self.solvent_parameter_columns:
                raise ValueError(
                    f"volume_fraction_column ({volume_fraction_column}) cannot be the same"
                    f"as one of the reserved solvent parameter columns ({self.solvent_parameter_columns})"
                )

    def _check_input(self, X: pd.DataFrame):
        input_columns = [
            self.solute_id_column,
            self.temperature_column,
            *self.solvent_id_columns,
            *self.volume_fraction_columns,
        ]
        for input_column in input_columns:
            if input_column not in X.columns:
                raise ValueError(f"Input column {input_column} not found in X")

        if self.volume_fraction_columns:
            for volume_fraction_column in self.volume_fraction_columns:
                if (
                    X[
                        (X[volume_fraction_column] < 0)
                        | (X[volume_fraction_column] > 1)
                    ].shape[0]
                    > 0
                ):
                    raise ValueError(
                        f"Volume fraction column '{volume_fraction_column}' is outside range [0, 1]"
                    )

    def _get_solvent_parameters(self, X: pd.DataFrame) -> pd.DataFrame:
        """Gather each solvent slot, retaining ID-zero and optional-slot semantics."""
        columns = list(self.solvent_parameter_columns)
        table = self.solvent_parameters_[columns].to_numpy(dtype=float)
        total = np.zeros((len(X), len(columns)))
        fractions = self.volume_fraction_columns or [None] * len(
            self.solvent_id_columns
        )
        for solvent_id_column, fraction_column in zip(
            self.solvent_id_columns, fractions
        ):
            solvent_ids = X[solvent_id_column].to_numpy()
            positions = self.solvent_parameters_.index.get_indexer(solvent_ids)
            null = solvent_ids == 0
            missing = (positions < 0) & ~null
            if missing.any() and solvent_id_column in self.required_solvent_columns:
                solvent_id = solvent_ids[np.flatnonzero(missing)[0]]
                raise ValueError(
                    f"Unknown solvent ID found in {solvent_id_column} during prediction: {solvent_id}"
                )
            parameters = np.zeros_like(total)
            known = (positions >= 0) & ~null
            parameters[known] = table[positions[known]]
            parameters[null] = np.nan
            if fraction_column:
                parameters *= X[fraction_column].to_numpy()[:, np.newaxis]
            total += parameters
        return pd.DataFrame(total, columns=columns)


class LovetteEnsembleModel(LovetteModel):
    """Bagged :class:`LovetteModel`: fit on ``n_estimators`` KFold subsets, average.

    Ported verbatim from the reference ensemble model.
    """

    def __init__(
        self,
        solute_id_column: str = "solute_id",
        n_solvents: int | None = 1,
        solvent_id_columns: list[str] | None = None,
        required_solvent_columns: list[str] | None = None,
        volume_fraction_columns: list[str] | None = None,
        temperature_column: str = "temperature",
        fit_solute_parameters: bool = True,
        fit_solvent_parameters: bool = False,
        n_estimators: int = 8,
        clear_parameters_on_fit: bool = False,
        mask_fully_dissolved: bool = False,
    ):
        super().__init__(
            solute_id_column=solute_id_column,
            n_solvents=n_solvents,
            solvent_id_columns=solvent_id_columns,
            required_solvent_columns=required_solvent_columns,
            volume_fraction_columns=volume_fraction_columns,
            temperature_column=temperature_column,
            fit_solute_parameters=fit_solute_parameters,
            fit_solvent_parameters=fit_solvent_parameters,
            clear_parameters_on_fit=clear_parameters_on_fit,
            mask_fully_dissolved=mask_fully_dissolved,
        )
        self.n_estimators = n_estimators

    def fit(self, X: pd.DataFrame, y=None):
        self.estimators_: list[LovetteModel] = []
        kfold = KFold(n_splits=self.n_estimators, shuffle=True)
        for train_idx, _ in kfold.split(X):
            estimator = LovetteModel(
                solute_id_column=self.solute_id_column,
                n_solvents=self.n_solvents,
                solvent_id_columns=self.solvent_id_columns,
                required_solvent_columns=self.required_solvent_columns,
                volume_fraction_columns=self.volume_fraction_columns,
                temperature_column=self.temperature_column,
                fit_solute_parameters=self.fit_solute_parameters,
                fit_solvent_parameters=self.fit_solvent_parameters,
                clear_parameters_on_fit=self.clear_parameters_on_fit,
                mask_fully_dissolved=self.mask_saturated,
            )
            estimator.fit(X.iloc[train_idx])
            self.estimators_.append(estimator)
        return self

    def predict(self, X):
        check_is_fitted(self, attributes=["estimators_"])
        yhat = []
        for estimator in self.estimators_:
            yhat.append(estimator.predict(X))
        return np.mean(yhat, axis=0)


@dataclass
class Lovette(SolubilityModel):
    """Lovette Hansen-parameter per-solute solubility model (lean base).

    Wraps :class:`LovetteEnsembleModel` (or :class:`LovetteModel`) with the msol
    column conventions: SMILES are mapped to ids by :class:`LovetteTransformer`,
    the model works internally in g/L, and :meth:`predict` returns linear mol/L.
    Solutes / solvents unseen at fit time (or absent from the Hansen table) predict
    ``NaN``. No meta layer, no save/load.

    Parameters
    ----------
    handle_unknown_solutes, handle_unknown_solvents : {"error", "warn", "ignore"}
        Behaviour for solutes / solvents unseen at fit time. Solvents default to
        ``"ignore"`` (mapped to id 0 -> NaN prediction).
    canonicalize_smiles : bool
        Canonicalize SMILES before id mapping.
    solubility_in_mols : bool
        The input / output solubility unit is mol/L (converted to/from the
        equation's g/L via the solute molecular weight).
    max_solubility : float | None
        Upper clip (g/L) applied before converting predictions back to mol/L.
    ensemble : bool
        Use the bagged :class:`LovetteEnsembleModel` (``n_estimators`` KFold fits).
    n_estimators : int
        Number of bagged estimators when ``ensemble`` is True.
    fully_dissolved_column : str | None
        Optional saturation-flag column (enables masking of fully-dissolved points).
    mask_fully_dissolved : bool
        Whether to zero the residual on saturated over-predictions during the fit.
    """

    handle_unknown_solutes: Literal["error", "warn", "ignore"] = "warn"
    handle_unknown_solvents: Literal["error", "warn", "ignore"] = "ignore"
    canonicalize_smiles: bool = True
    handle_canonicalizer_errors: Literal["error", "warn", "ignore"] = "warn"
    solubility_in_mols: bool = True
    mask_fully_dissolved: bool = False
    max_solubility: float | None = 100.0  # g/L
    ensemble: bool = True
    n_estimators: int = 8
    fully_dissolved_column: str | None = None

    def __post_init__(self):
        super().__post_init__()
        self._should_predict = False

    def fit(self, train: pd.DataFrame) -> "Lovette":
        """Fit per-solute Lovette coefficients from ``train`` (returns ``self``)."""
        # Filter to data with non-NaN solubility
        mask = train[self.solubility_column].notna()
        train = train[mask].reset_index(drop=True).copy()

        if self.solubility_in_mols:
            train[self.solubility_column] = self._convert_mol_to_gram(
                train, train[self.solubility_column].values
            )

        # Transform
        self.transformer = LovetteTransformer(
            solute_smiles_column=self.solute_smiles_column,
            solvent_smiles_columns=self.solvent_smiles_columns,
            solubility_column=self.solubility_column,
            handle_unknown_solutes=self.handle_unknown_solutes,
            required_solvent_columns=list(self.required_solvent_columns),
            handle_unknown_solvents=self.handle_unknown_solvents,
            remainder="passthrough",
            canonicalize_smiles=self.canonicalize_smiles,
            handle_canonicalizer_errors=self.handle_canonicalizer_errors,
            clear_parameters_on_fit=False,
            fully_dissolved_column=self.fully_dissolved_column,
        )

        # Map the required solvent-smiles columns to their transformed id columns.
        new_required_solvent_columns = None
        if self.required_solvent_columns is not None:
            required_solvent_columns_idx = [
                self.solvent_smiles_columns.index(col)
                for col in self.required_solvent_columns
            ]
            new_required_solvent_columns = [
                f"__solvent_{i + 1}_id" for i in required_solvent_columns_idx
            ]

        # A binary system only carries mole/volume fractions when there are >= 2
        # solvent slots; a single-solvent model must not receive fraction columns.
        volume_fraction_columns = (
            list(self.mole_fraction_columns)
            if len(self.solvent_smiles_columns) > 1
            else None
        )

        if self.ensemble:
            self.model = LovetteEnsembleModel(
                n_solvents=len(self.solvent_smiles_columns),
                volume_fraction_columns=volume_fraction_columns,
                temperature_column=self.temperature_column,
                required_solvent_columns=new_required_solvent_columns,
                clear_parameters_on_fit=False,
                n_estimators=self.n_estimators,
                mask_fully_dissolved=self.mask_fully_dissolved,
            )
        else:
            self.model = LovetteModel(
                n_solvents=len(self.solvent_smiles_columns),
                volume_fraction_columns=volume_fraction_columns,
                temperature_column=self.temperature_column,
                required_solvent_columns=new_required_solvent_columns,
                clear_parameters_on_fit=False,
                mask_fully_dissolved=self.mask_fully_dissolved,
            )

        # Transform
        train_tr = self.transformer.fit_transform(train)

        # Filter out solvents with no parameters (i.e, solvent_id=0)
        for col in self.model.solvent_id_columns:
            train_tr = train_tr[train_tr[col] != 0].reset_index(drop=True)
        if train_tr.shape[0] == 0:
            logger.warning(
                "No training data left after filtering out solvents with no parameters."
            )
            self._should_predict = False
            return self

        # Check if enough samples remain for the ensemble model
        if self.ensemble and train_tr.shape[0] < self.n_estimators:
            logger.warning(
                f"Insufficient training data after filtering: {train_tr.shape[0]} samples "
                f"but n_estimators={self.n_estimators}. Skipping model fitting."
            )
            self._should_predict = False
            return self

        # Fit model
        self.model.fit(train_tr)
        self._should_predict = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict linear mol/L solubility for the per-measurement rows in ``X``."""
        if not self._should_predict:
            return np.nan * np.ones(X.shape[0])

        # Query-only solvent/solute IDs are registered as in the original model;
        # fitted coefficients and transformer fit state are never re-estimated.
        X_tr = self.transformer.register_query(X)

        # Make predictions (g/L)
        preds = self.model.predict(X_tr)

        # Clip predictions to max solubility (g/L)
        if self.max_solubility is not None:
            preds = np.clip(preds, 0, self.max_solubility)

        # Convert g/L -> mol/L
        if self.solubility_in_mols:
            preds = self._convert_gram_to_mol(X, preds)
        return preds

    def _convert_mol_to_gram(self, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        mw = X[self.solute_smiles_column].map(get_mw)
        return y * mw  # mol/L to g/L

    def _convert_gram_to_mol(self, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        mw = X[self.solute_smiles_column].map(get_mw)
        return y / mw  # g/L to mol/L
