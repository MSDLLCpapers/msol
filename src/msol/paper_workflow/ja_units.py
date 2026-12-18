"""In-sample JA coordinate diagnostics for a frozen benchmark snapshot.

Compare mole and volume coordinates with measured or fitted endpoints, using
OLS, censored Tobit, and hinge losses. Endpoints are reconciled within each
source/solute/solvent/5-K isotherm; interior replicates retain their weights.
Only explicit fully-dissolved flags denote lower bounds. Mass concentrations
use actual solute molecular weights, and volume conversion uses solvent density
at the observation temperature (isotherm temperature for the common grid).

Uncensored metrics require exact binary observations. Each solver's own grid
defines overshoot, and failed/nonfinite fits are excluded explicitly rather
than replaced by zero interactions. This diagnostic is not held-out model CV.
Structured methods and source provenance are exported by the producer; the
recorded redistribution restriction remains applicable.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult, minimize, minimize_scalar
from scipy.special import log_ndtr
from scipy.stats import norm, wilcoxon

from msol.constants import CONCENTRATION_COLUMN
from msol.jouyban_acree import ja_logS, temperature_bin
from msol.tobit import fit_ja_j0_tobit_map, fit_ja_joint_tobit_map
from msol.utils import get_density, get_mw

ADAPTER_DIFFERENCES = [
    "Frozen benchmark CSV, all configured sources and temperatures; no external database or historical cases.",
    "Endpoint reconciliation is source/solute/solvent/5-K-isotherm specific; interior replicates retain their weights.",
    "Only fully_dissolved flags censoring; exact values above 100 g/L remain exact and each bound retains its value.",
    "Observed mol/L is multiplied by actual solute molecular weight; physical volumes require valid solvent densities.",
    "Observation volume conversion uses actual temperature; the common physical grid uses isotherm-bin temperature.",
    "Fixed hinge and compliance use each observation's lower bound rather than a universal 100 g/L threshold.",
    "No exact binary observations means uncensored metrics are NaN with n=0, not an all-point fallback.",
    "Each solver's own grid determines overshoot relative to reconciled measured endpoints.",
    "Failed/nonfinite optimizers are explicit exclusions from paired finite-success summaries, never zero-J substitutes.",
]
SOLVER_SETTINGS = {
    "sigma_obs": 0.2,
    "endpoint_prior_sd": 0.5,
    "j_prior_mean": [0.0, 0.0],
    "j_prior_sd": [3.0, 1.5],
    "fixed_tobit": {"j_bound": 20.0, "max_iter": 30, "tol": 1e-6},
    "fitted_tobit": {"method": "L-BFGS-B", "bounds": None},
    "hinge": {
        "objective_log_clip": [-10.0, 10.0],
        "j0_bounds": [-25.0, 25.0],
        "fitted_endpoint_bounds": [-10.0, 10.0],
    },
    "ols": "unrestricted; numpy.linalg.lstsq(rcond=None); fixed scalar analytic",
    "grid": {"coordinate": "volume", "n_points": 100, "min": 0.01, "max": 0.99},
    "minimum_interior_observations": 3,
    "endpoint_mixed_bound_tolerance": 1.1,
    "temperature_bin_K": 5.0,
}
IDENTITY_COLUMNS = [
    "system_id",
    "source",
    "solute_smiles",
    "solvent_system",
    "temperature_K",
]
FIT_KEY = IDENTITY_COLUMNS + ["fraction_type", "endpoint_mode", "loss", "n_j"]
OBSERVATION_COLUMNS = IDENTITY_COLUMNS + [
    "row_id",
    "solvent_smiles_1",
    "solvent_smiles_2",
    "raw_temperature_K",
    "solute_mw",
    "mf1",
    "vf1",
    "vm1",
    "vm2",
    "vm1_bin",
    "vm2_bin",
    "observed_mol_per_L",
    "observed_gpl",
    "observed_log10_gpl",
    "is_cens",
    "is_endpoint",
]
ENDPOINT_COLUMNS = [
    "source",
    "solute_smiles",
    "solvent_smiles",
    "temperature_K",
    "pure_gpl",
    "log10_gpl",
    "is_cens",
    "n_observations",
    "n_exact",
    "n_bounds",
    "row_ids",
]
EXCLUSION_COLUMNS = [
    "row_id",
    "source",
    "solute_smiles",
    "solvent_system",
    "temperature_K",
    "system_id",
    "reason",
    "detail",
]
FIT_COLUMNS = FIT_KEY + [
    "solvent_smiles_1",
    "solvent_smiles_2",
    "solute_mw",
    "vm_ratio",
    "is_water",
    "has_cens",
    "p1_measured_gpl",
    "p2_measured_gpl",
    "p1_is_cens",
    "p2_is_cens",
    "logS1_gpl",
    "logS2_gpl",
    "J0",
    "J1",
    "n_observations",
    "n_exact",
    "n_bounds",
    "n_endpoint_observations",
    "n_endpoint_bounds",
    "n_distinct_compositions",
    "design_rank",
    "n_parameters",
    "solver_success",
    "solver_status",
    "solver_message",
    "solver_objective",
]
PREDICTION_COLUMNS = FIT_KEY + [
    "row_id",
    "is_endpoint",
    "is_grid",
    "mf1",
    "vf1",
    "observed_log10_gpl",
    "predicted_log10_gpl",
    "is_cens",
    "flag",
    "predicted_mol_per_L",
    "predicted_gpl",
    "solver_success",
]
METRIC_COLUMNS = FIT_KEY + [
    "scoring_subset",
    "n_scored",
    "rmse_log",
    "mrd_percent",
    "overshoot",
    "censored_hits",
    "censored_total",
    "solver_success",
]
VARIANTS = (("ols", 1), ("ols", 2), ("tobit", 1), ("tobit", 2), ("hinge", 1))
SUMMARY_SELECTIONS = (
    ("ols", 1, "all_binary"),
    ("tobit", 1, "uncensored_binary"),
    ("ols", 2, "uncensored_binary"),
    ("tobit", 2, "all_binary"),
    ("tobit", 2, "uncensored_binary"),
    ("hinge", 1, "uncensored_binary"),
)


def _table(records, columns):
    table = pd.DataFrame(records, columns=columns)
    for column in (
        "is_cens",
        "is_endpoint",
        "is_grid",
        "solver_success",
        "is_water",
        "has_cens",
        "p1_is_cens",
        "p2_is_cens",
    ):
        if column in table:
            table[column] = table[column].astype(bool)
    if table.empty:
        text_columns = {
            "system_id",
            "source",
            "solute_smiles",
            "solvent_system",
            "row_id",
            "solvent_smiles_1",
            "solvent_smiles_2",
            "fraction_type",
            "endpoint_mode",
            "loss",
            "flag",
            "scoring_subset",
            "solver_status",
            "solver_message",
        }
        for column in table:
            if column not in text_columns and table[column].dtype != bool:
                table[column] = table[column].astype(float)
    return table


def _system_id(source: str, solute: str, system: str, temp: float) -> str:
    payload = json.dumps([source, solute, system, float(temp)], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


@lru_cache(maxsize=None)
def _molar_volume(solvent: str, temperature: float) -> float:
    mw = float(get_mw(solvent))
    if not np.isfinite(mw) or mw <= 0:
        raise ValueError(f"invalid solvent molecular weight: {solvent}")
    row = pd.Series({"solvent": solvent, "mw": mw, "temperature_K": temperature})
    density = float(get_density(row, "solvent", "mw", "temperature_K"))
    if not np.isfinite(density) or density <= 0:
        raise ValueError(f"invalid solvent density: {solvent} at {temperature} K")
    return mw / density


def _volume_fraction(mf1: np.ndarray | float, vm1: float, vm2: float):
    return mf1 * vm1 / (mf1 * vm1 + (1.0 - mf1) * vm2)


def _mole_fraction(vf1: np.ndarray | float, vm1: float, vm2: float):
    return (vf1 / vm1) / (vf1 / vm1 + (1.0 - vf1) / vm2)


def reconcile_ja_endpoint(rows: pd.DataFrame) -> tuple[float, bool] | None:
    """Mean exact replicates or strongest all-censored bound; never average bounds."""
    if rows.empty:
        return None
    values = rows["pure_gpl"].to_numpy(dtype=float)
    cens = rows["is_cens"].to_numpy(dtype=bool)
    if not np.isfinite(values).all() or (values <= 0).any():
        return None
    exact, bounds = values[~cens], values[cens]
    if len(exact):
        value = float(np.mean(exact))
        if len(bounds) and float(np.max(bounds)) > 1.1 * value:
            return None
        return value, False
    return float(np.max(bounds)), True


def prepare_ja_units_snapshot(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Validate physical observations and reconcile source/isotherm pure endpoints.

    Returned observations include valid pure rows as provenance, and every valid
    strictly interior binary replicate. Missing/incompatible endpoints and fewer
    than three interior observations exclude the entire binary system explicitly.
    No production shape gate, concentration clipping, rank gate, or mass fallback.
    """
    required = {
        "source",
        "solute_smiles",
        "temperature_K",
        "fully_dissolved",
        CONCENTRATION_COLUMN,
        "solvent_smiles_1",
        "mole_fraction_1",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"snapshot missing columns: {sorted(missing)}")
    records, excluded = [], []
    for ordinal, (_, row) in enumerate(frame.iterrows()):
        row_id = (
            str(row.get("row_id"))
            if pd.notna(row.get("row_id"))
            else f"snapshot:{ordinal}"
        )
        base = {
            "row_id": row_id,
            "source": row["source"],
            "solute_smiles": row["solute_smiles"],
            "solvent_system": row.get("solvent_system", ""),
            "temperature_K": row["temperature_K"],
            "system_id": "",
        }
        try:
            if pd.isna(base["source"]) or pd.isna(base["solute_smiles"]):
                raise ValueError("missing source or solute identity")
            source, solute = str(base["source"]), str(base["solute_smiles"])
            temp, concentration = (
                float(row["temperature_K"]),
                float(row[CONCENTRATION_COLUMN]),
            )
            mw = float(get_mw(solute))
            if (
                not np.isfinite([temp, concentration, mw]).all()
                or min(temp, concentration, mw) <= 0
            ):
                raise ValueError(
                    "invalid response, temperature or solute molecular weight"
                )
            if not np.isfinite(concentration * mw) or concentration * mw <= 0:
                raise ValueError("invalid mol/L to g/L response conversion")
            amounts = {}
            for side in (1, 2, 3):
                solvent, fraction = (
                    row.get(f"solvent_smiles_{side}"),
                    row.get(f"mole_fraction_{side}"),
                )
                absent = pd.isna(solvent) or not str(solvent).strip()
                if pd.isna(fraction):
                    if absent:
                        fraction = 0.0
                    else:
                        raise ValueError(
                            f"missing physical mole fraction on side {side}"
                        )
                fraction = float(fraction)
                if not np.isfinite(fraction) or not 0 <= fraction <= 1:
                    raise ValueError("invalid physical mole fraction")
                if absent and fraction > 0:
                    raise ValueError("positive fraction without solvent identity")
                if fraction > 0:
                    solvent = str(solvent)
                    amounts[solvent] = amounts.get(solvent, 0.0) + fraction
            if not amounts or not np.isclose(
                sum(amounts.values()), 1.0, atol=1e-8, rtol=0
            ):
                raise ValueError("physical mole fractions do not sum to one")
            if len(amounts) > 2:
                raise ValueError("ternary or higher mixture")
            solvents = sorted(amounts)
            s1, s2 = solvents[0], solvents[-1]
            tbin = float(temperature_bin(np.array([temp]))[0])
            if tbin <= 0:
                raise ValueError("invalid isotherm-bin temperature")
            vm1, vm2 = _molar_volume(s1, temp), _molar_volume(s2, temp)
            vm1_bin, vm2_bin = _molar_volume(s1, tbin), _molar_volume(s2, tbin)
            pure = len(solvents) == 1
            mf1 = 1.0 if pure else amounts[s1]
            vf1 = float(_volume_fraction(mf1, vm1, vm2))
            if not pure and not (0.0 < mf1 < 1.0 and 0.0 < vf1 < 1.0):
                raise ValueError("binary observation is not strictly interior")
            system = s1 if pure else ".".join(solvents)
            cens_value = row["fully_dissolved"]
            if isinstance(cens_value, str):
                normalized = cens_value.strip().lower()
                if normalized not in {"true", "false", "1", "0"}:
                    raise ValueError("invalid fully_dissolved flag")
                cens = normalized in {"true", "1"}
            else:
                if pd.notna(cens_value) and cens_value not in (0, 1, False, True):
                    raise ValueError("invalid fully_dissolved flag")
                cens = False if pd.isna(cens_value) else bool(cens_value)
            records.append(
                {
                    "system_id": _system_id(source, solute, system, tbin),
                    "source": source,
                    "solute_smiles": solute,
                    "solvent_system": system,
                    "temperature_K": tbin,
                    "row_id": row_id,
                    "solvent_smiles_1": s1,
                    "solvent_smiles_2": s2,
                    "raw_temperature_K": temp,
                    "solute_mw": mw,
                    "mf1": mf1,
                    "vf1": vf1,
                    "vm1": vm1,
                    "vm2": vm2,
                    "vm1_bin": vm1_bin,
                    "vm2_bin": vm2_bin,
                    "observed_mol_per_L": concentration,
                    "observed_gpl": concentration * mw,
                    "observed_log10_gpl": np.log10(concentration * mw),
                    "is_cens": cens,
                    "is_endpoint": pure,
                }
            )
        except (ValueError, TypeError, OverflowError, KeyError) as exc:
            excluded.append(
                {**base, "reason": "invalid_observation", "detail": str(exc)}
            )
    observations = _table(records, OBSERVATION_COLUMNS)
    if observations["row_id"].duplicated().any():
        raise ValueError("snapshot row_id must uniquely identify each replicate")
    endpoints = []
    pure_rows = observations.loc[observations["is_endpoint"]]
    for key, rows in pure_rows.groupby(
        ["source", "solute_smiles", "solvent_smiles_1", "temperature_K"], sort=True
    ):
        info = reconcile_ja_endpoint(rows.rename(columns={"observed_gpl": "pure_gpl"}))
        if info is None:
            for record in rows.to_dict("records"):
                excluded.append(
                    {
                        **{k: record[k] for k in EXCLUSION_COLUMNS if k in record},
                        "reason": "incompatible_endpoint",
                        "detail": "strongest lower bound exceeds 1.1 times exact mean",
                    }
                )
            continue
        value, cens = info
        endpoints.append(
            dict(zip(ENDPOINT_COLUMNS[:4], key))
            | {
                "pure_gpl": value,
                "log10_gpl": np.log10(value),
                "is_cens": cens,
                "n_observations": len(rows),
                "n_exact": int((~rows["is_cens"]).sum()),
                "n_bounds": int(rows["is_cens"].sum()),
                "row_ids": json.dumps(rows["row_id"].tolist()),
            }
        )
    endpoints = pd.DataFrame(endpoints, columns=ENDPOINT_COLUMNS)
    endpoint_keys = set(
        endpoints[ENDPOINT_COLUMNS[:4]].itertuples(index=False, name=None)
    )
    keep = observations["is_endpoint"].copy()
    for _, rows in observations.loc[~observations["is_endpoint"]].groupby(
        "system_id", sort=True
    ):
        first = rows.iloc[0]
        reason = ""
        if len(rows) < 3:
            reason = "fewer_than_three_interior_observations"
        elif any(
            (first["source"], first["solute_smiles"], first[s], first["temperature_K"])
            not in endpoint_keys
            for s in ("solvent_smiles_1", "solvent_smiles_2")
        ):
            reason = "missing_or_incompatible_source_isotherm_endpoint"
        if reason:
            for record in rows.to_dict("records"):
                excluded.append(
                    {
                        **{k: record[k] for k in EXCLUSION_COLUMNS if k in record},
                        "reason": reason,
                        "detail": "",
                    }
                )
        else:
            keep.loc[rows.index] = True
    return (
        observations.loc[keep].reset_index(drop=True),
        endpoints,
        pd.DataFrame(excluded, columns=EXCLUSION_COLUMNS),
    )


def _tobit_objective(params, X, log_y, cens, prior_mean, prior_sd, sigma_obs):
    mu = X @ params
    exact = ~cens
    value = float(np.sum(0.5 * ((log_y[exact] - mu[exact]) / sigma_obs) ** 2))
    value -= float(np.sum(norm.logcdf((mu[cens] - log_y[cens]) / sigma_obs)))
    return value + float(np.sum(0.5 * ((params - prior_mean) / prior_sd) ** 2))


def _fit_tobit_fitp_result(X, log_y, cens, p1_obs, p2_obs, n_j=1, sigma_obs=0.2):
    X, y, flags = (
        np.asarray(X, dtype=float),
        np.asarray(log_y, dtype=float),
        np.asarray(cens, dtype=bool),
    )
    if n_j not in (1, 2) or X.shape != (len(y), n_j + 2) or flags.shape != y.shape:
        raise ValueError(
            "fitted Tobit design/response/censoring shapes are inconsistent"
        )
    if (
        not np.isfinite(X).all()
        or not np.isfinite(y).all()
        or not np.isfinite([p1_obs, p2_obs, sigma_obs]).all()
        or min(p1_obs, p2_obs, sigma_obs) <= 0
    ):
        raise ValueError(
            "fitted Tobit inputs must be finite, with positive endpoints and sigma"
        )
    prior_mean = np.array([np.log10(p1_obs), np.log10(p2_obs)] + [0.0] * n_j)
    prior_sd = np.array([0.5, 0.5, 3.0] + ([1.5] if n_j == 2 else []))
    return minimize(
        _tobit_objective,
        prior_mean,
        args=(X, y, flags, prior_mean, prior_sd, sigma_obs),
        method="L-BFGS-B",
    )


def fit_tobit_fitp(
    X: np.ndarray,
    log_y: np.ndarray,
    cens: np.ndarray,
    p1_obs: float,
    p2_obs: float,
    n_j: int = 1,
    sigma_obs: float = 0.2,
) -> np.ndarray:
    """Original unbounded fitted-endpoint MAP; raise rather than return a failed fit."""
    result = _fit_tobit_fitp_result(X, log_y, cens, p1_obs, p2_obs, n_j, sigma_obs)
    if (
        not result.success
        or not np.isfinite(result.x).all()
        or not np.isfinite(result.fun)
    ):
        raise RuntimeError(f"fitted Tobit failed ({result.status}): {result.message}")
    return result.x


def _design(f, n_j, fitted):
    w = f * (1.0 - f)
    columns = ([f, 1.0 - f] if fitted else []) + [w]
    if n_j == 2:
        columns.append(w * (2.0 * f - 1.0))
    return np.column_stack(columns)


def _hinge_objective(log_prediction, concentration, cens):
    prediction = 10.0 ** np.clip(log_prediction, -10.0, 10.0)
    exact_residual = concentration[~cens] - prediction[~cens]
    bound_shortfall = np.maximum(0.0, concentration[cens] - prediction[cens])
    return float(
        np.sum(exact_residual**2 / concentration[~cens])
        + np.sum(bound_shortfall**2 / concentration[cens])
    )


def _fixed_tobit_result(f, y, cens, p1, p2, n_j):
    kwargs = {"sigma_obs": 0.2, "j_bound": 20.0, "max_iter": 30, "tol": 1e-6}
    if n_j == 1:
        j = np.array(
            [
                fit_ja_j0_tobit_map(
                    f, y, cens, p1, p2, j0_prior=0.0, sigma_prior=3.0, **kwargs
                )
            ]
        )
    else:
        j = fit_ja_joint_tobit_map(
            f,
            y,
            cens,
            p1,
            p2,
            j_prior=np.zeros(2),
            sigma_prior=np.array([3.0, 1.5]),
            **kwargs,
        )
    X = _design(f, n_j, False)
    base = f * p1 + (1.0 - f) * p2
    sd = np.array([3.0, 1.5])[:n_j]
    objective = _tobit_objective(j, X, y - base, cens, np.zeros(n_j), sd, 0.2)
    success = np.isfinite(j).all() and np.isfinite(objective)
    status = "closed_form_ridge"
    if cens.any() and success:
        # The production fixed solvers return coefficients only. Recover their
        # projected Newton stopping criterion, without refitting or changing them.
        z = (base + X @ j - y) / 0.2
        zc = z[cens]
        mills = np.empty_like(zc)
        asym = zc < -30.0
        mills[asym] = -zc[asym] - 1.0 / zc[asym]
        mills[~asym] = np.exp(
            -0.5 * np.log(2 * np.pi) - 0.5 * zc[~asym] ** 2 - log_ndtr(zc[~asym])
        )
        gradient = (
            j / sd**2
            - X[~cens].T @ (y[~cens] - base[~cens] - X[~cens] @ j) / 0.2**2
            - X[cens].T @ mills / 0.2
        )
        information = np.diag(1 / sd**2) + X[~cens].T @ X[~cens] / 0.2**2
        weights = mills * (mills + zc) / 0.2**2
        information += X[cens].T @ (weights[:, None] * X[cens])
        step = np.linalg.solve(information, gradient)
        success = bool(np.max(np.abs(np.clip(j - step, -20.0, 20.0) - j)) < 1e-6)
        status = "converged_newton" if success else "failed_max_iter"
    return OptimizeResult(
        x=j, fun=objective, success=success, status=status, message=status
    )


def fit_ja_units_system(
    observations: pd.DataFrame, endpoints: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit all twenty coordinate/endpoint/loss variants for every eligible system.

    Failed variants keep their fit key and NaN prediction rows. Endpoint rows are
    the one-per-side reconciled anchors appended by the original fitted solvers;
    original pure replicates remain separately in observations/endpoints exports.
    """
    fit_records, prediction_records = [], []
    endpoint_map = {
        key: rows.iloc[0]
        for key, rows in endpoints.groupby(ENDPOINT_COLUMNS[:4], sort=False)
    }
    if endpoints.duplicated(ENDPOINT_COLUMNS[:4]).any():
        raise ValueError("endpoint keys must be unique")
    binary = observations.loc[~observations["is_endpoint"]]
    for _, rows in binary.groupby("system_id", sort=True):
        rows = rows.sort_values("row_id", kind="stable")
        first = rows.iloc[0]
        if len(rows) < 3:
            raise ValueError(
                "fit requires at least three interior replicate observations"
            )
        identity = {key: first[key] for key in IDENTITY_COLUMNS}
        endpoint_rows = [
            endpoint_map[
                (
                    first["source"],
                    first["solute_smiles"],
                    first[s],
                    first["temperature_K"],
                )
            ]
            for s in ("solvent_smiles_1", "solvent_smiles_2")
        ]
        p = np.array([r["pure_gpl"] for r in endpoint_rows], dtype=float)
        p_flags = np.array([r["is_cens"] for r in endpoint_rows], dtype=bool)
        y = rows["observed_log10_gpl"].to_numpy(dtype=float)
        cens = rows["is_cens"].to_numpy(dtype=bool)
        gpl = rows["observed_gpl"].to_numpy(dtype=float)
        grid_vf = np.linspace(0.01, 0.99, 100)
        grid_mf = _mole_fraction(grid_vf, first["vm1_bin"], first["vm2_bin"])
        for coordinate in ("volume", "mole"):
            f = rows["vf1" if coordinate == "volume" else "mf1"].to_numpy(dtype=float)
            if not np.isfinite(f).all() or ((f <= 0) | (f >= 1)).any():
                raise ValueError(
                    "fit requires finite strictly interior physical coordinates"
                )
            base = f * np.log10(p[0]) + (1 - f) * np.log10(p[1])
            for mode in ("fixed", "fitted"):
                all_f = np.concatenate(([1.0], f, [0.0])) if mode == "fitted" else f
                all_y = (
                    np.concatenate(([np.log10(p[0])], y, [np.log10(p[1])]))
                    if mode == "fitted"
                    else y
                )
                all_cens = (
                    np.concatenate(([p_flags[0]], cens, [p_flags[1]]))
                    if mode == "fitted"
                    else cens
                )
                all_gpl = (
                    np.concatenate(([p[0]], gpl, [p[1]])) if mode == "fitted" else gpl
                )
                for loss, n_j in VARIANTS:
                    key = identity | {
                        "fraction_type": coordinate,
                        "endpoint_mode": mode,
                        "loss": loss,
                        "n_j": n_j,
                    }
                    X = _design(all_f, n_j, mode == "fitted")
                    rank = int(np.linalg.matrix_rank(X))
                    try:
                        if loss == "ols":
                            target = all_y if mode == "fitted" else y - base
                            if mode == "fixed" and n_j == 1:
                                coefficient = np.array(
                                    [np.sum(X[:, 0] * target) / np.sum(X[:, 0] ** 2)]
                                )
                            else:
                                coefficient = np.linalg.lstsq(X, target, rcond=None)[0]
                            result = OptimizeResult(
                                x=coefficient,
                                success=True,
                                status="least_norm_rank_deficient"
                                if rank < X.shape[1]
                                else "analytic_ols",
                                message="unrestricted OLS",
                                fun=float(np.sum((X @ coefficient - target) ** 2)),
                            )
                        elif loss == "tobit":
                            result = (
                                _fit_tobit_fitp_result(
                                    X, all_y, all_cens, p[0], p[1], n_j
                                )
                                if mode == "fitted"
                                else _fixed_tobit_result(
                                    f, y, cens, np.log10(p[0]), np.log10(p[1]), n_j
                                )
                            )
                        elif mode == "fixed":
                            result = minimize_scalar(
                                lambda j: _hinge_objective(
                                    base + X[:, 0] * j, all_gpl, all_cens
                                ),
                                bounds=(-25.0, 25.0),
                                method="bounded",
                            )
                            result.x = np.array([result.x])
                        else:
                            result = minimize(
                                lambda theta: _hinge_objective(
                                    X @ theta, all_gpl, all_cens
                                ),
                                [np.log10(p[0]), np.log10(p[1]), 0.0],
                                method="L-BFGS-B",
                                bounds=[(-10.0, 10.0), (-10.0, 10.0), (-25.0, 25.0)],
                            )
                        success = bool(
                            result.success
                            and np.isfinite(result.x).all()
                            and np.isfinite(result.fun)
                        )
                        if result.success and not success:
                            result.status, result.message = (
                                "nonfinite_solver_output",
                                "nonfinite coefficient or objective",
                            )
                        theta = (
                            np.asarray(result.x, dtype=float)
                            if success
                            else np.full(X.shape[1], np.nan)
                        )
                        params = (
                            theta
                            if mode == "fitted"
                            else np.concatenate((np.log10(p), theta))
                        )
                        log_p1, log_p2, j0 = params[:3]
                        j1 = params[3] if n_j == 2 else 0.0
                        full_mf = np.concatenate(
                            ([1.0], rows["mf1"].to_numpy(), [0.0], grid_mf)
                        )
                        full_vf = np.concatenate(
                            ([1.0], rows["vf1"].to_numpy(), [0.0], grid_vf)
                        )
                        predicted_log = ja_logS(
                            full_vf if coordinate == "volume" else full_mf,
                            log_p1,
                            log_p2,
                            j0,
                            j1,
                        )
                        with np.errstate(
                            over="ignore", under="ignore", invalid="ignore"
                        ):
                            predicted_gpl = 10.0**predicted_log
                        if success and (
                            not np.isfinite(predicted_log).all()
                            or not np.isfinite(predicted_gpl).all()
                            or (predicted_gpl <= 0).any()
                        ):
                            success = False
                            result.status, result.message = (
                                "nonfinite_prediction",
                                "prediction overflow, underflow or nonfinite result",
                            )
                        if not success:
                            log_p1 = log_p2 = j0 = j1 = np.nan
                            predicted_log[:] = np.nan
                            predicted_gpl[:] = np.nan
                    except (
                        ValueError,
                        RuntimeError,
                        FloatingPointError,
                        np.linalg.LinAlgError,
                    ) as exc:
                        result = OptimizeResult(
                            success=False,
                            status="solver_exception",
                            message=str(exc),
                            fun=np.nan,
                        )
                        success = False
                        log_p1 = log_p2 = j0 = j1 = np.nan
                        full_mf = np.concatenate(
                            ([1.0], rows["mf1"].to_numpy(), [0.0], grid_mf)
                        )
                        full_vf = np.concatenate(
                            ([1.0], rows["vf1"].to_numpy(), [0.0], grid_vf)
                        )
                        predicted_log = np.full(len(full_mf), np.nan)
                        predicted_gpl = np.full(len(full_mf), np.nan)
                    fit_records.append(
                        key
                        | {
                            "solvent_smiles_1": first["solvent_smiles_1"],
                            "solvent_smiles_2": first["solvent_smiles_2"],
                            "solute_mw": first["solute_mw"],
                            "vm_ratio": max(first["vm1_bin"], first["vm2_bin"])
                            / min(first["vm1_bin"], first["vm2_bin"]),
                            "is_water": "O"
                            in (first["solvent_smiles_1"], first["solvent_smiles_2"]),
                            "has_cens": bool(cens.any() or p_flags.any()),
                            "p1_measured_gpl": p[0],
                            "p2_measured_gpl": p[1],
                            "p1_is_cens": p_flags[0],
                            "p2_is_cens": p_flags[1],
                            "logS1_gpl": log_p1,
                            "logS2_gpl": log_p2,
                            "J0": j0,
                            "J1": j1,
                            "n_observations": len(rows),
                            "n_exact": int((~cens).sum()),
                            "n_bounds": int(cens.sum()),
                            "n_endpoint_observations": sum(
                                r["n_observations"] for r in endpoint_rows
                            ),
                            "n_endpoint_bounds": int(p_flags.sum()),
                            "n_distinct_compositions": len(np.unique(f)),
                            "design_rank": rank,
                            "n_parameters": X.shape[1],
                            "solver_success": success,
                            "solver_status": str(result.status),
                            "solver_message": str(result.message),
                            "solver_objective": float(result.fun),
                        }
                    )
                    full_observed = np.concatenate(
                        ([np.log10(p[0])], y, [np.log10(p[1])], np.full(100, np.nan))
                    )
                    full_flags = np.concatenate(
                        ([p_flags[0]], cens, [p_flags[1]], np.zeros(100, dtype=bool))
                    )
                    row_ids = (
                        [f"{first['system_id']}:endpoint1"]
                        + rows["row_id"].tolist()
                        + [f"{first['system_id']}:endpoint2"]
                        + [f"{first['system_id']}:grid{i}" for i in range(100)]
                    )
                    endpoint_mask = np.zeros(len(row_ids), dtype=bool)
                    endpoint_mask[[0, len(rows) + 1]] = True
                    for i, row_id in enumerate(row_ids):
                        grid = i >= len(rows) + 2
                        prediction_records.append(
                            key
                            | {
                                "row_id": row_id,
                                "is_endpoint": bool(endpoint_mask[i]),
                                "is_grid": grid,
                                "mf1": full_mf[i],
                                "vf1": full_vf[i],
                                "observed_log10_gpl": full_observed[i],
                                "predicted_log10_gpl": predicted_log[i],
                                "is_cens": bool(full_flags[i]),
                                "flag": "grid"
                                if grid
                                else ("lower_bound" if full_flags[i] else "exact"),
                                "predicted_mol_per_L": predicted_gpl[i]
                                / first["solute_mw"],
                                "predicted_gpl": predicted_gpl[i],
                                "solver_success": success,
                            }
                        )
    return _table(fit_records, FIT_COLUMNS), _table(
        prediction_records, PREDICTION_COLUMNS
    )


def ja_units_system_metrics(
    fits: pd.DataFrame, predictions: pd.DataFrame
) -> pd.DataFrame:
    """Observed binary errors, solver-specific grid overshoot and actual-bound hits."""
    records = []
    grouped = {key: rows for key, rows in predictions.groupby(FIT_KEY, sort=False)}
    for fit in fits.to_dict("records"):
        key = {column: fit[column] for column in FIT_KEY}
        rows = grouped[tuple(key.values())]
        binary = rows.loc[~rows["is_endpoint"] & ~rows["is_grid"]]
        grid = rows.loc[rows["is_grid"]]
        bounds = binary.loc[binary["is_cens"]]
        success = bool(fit["solver_success"])
        overshoot = (
            float(
                grid["predicted_gpl"].max()
                / max(fit["p1_measured_gpl"], fit["p2_measured_gpl"])
            )
            if success
            else np.nan
        )
        hits = (
            int((bounds["predicted_log10_gpl"] >= bounds["observed_log10_gpl"]).sum())
            if success
            else 0
        )
        for subset in ("all_binary", "uncensored_binary"):
            selected = (
                binary if subset == "all_binary" else binary.loc[~binary["is_cens"]]
            )
            n = len(selected) if success else 0
            if n:
                residual = (
                    selected["predicted_log10_gpl"].to_numpy()
                    - selected["observed_log10_gpl"].to_numpy()
                )
                rmse = float(np.sqrt(np.mean(residual**2)))
                with np.errstate(over="ignore", invalid="ignore"):
                    mrd = float(np.mean(np.abs(10.0**residual - 1.0)) * 100.0)
            else:
                rmse = mrd = np.nan
            records.append(
                key
                | {
                    "scoring_subset": subset,
                    "n_scored": n,
                    "rmse_log": rmse,
                    "mrd_percent": mrd,
                    "overshoot": overshoot,
                    "censored_hits": hits,
                    "censored_total": len(bounds),
                    "solver_success": success,
                }
            )
    return _table(records, METRIC_COLUMNS)


def _cohorts(fits):
    systems = fits.drop_duplicates("system_id")
    return {
        "All": set(systems["system_id"]),
        "Water": set(systems.loc[systems["is_water"], "system_id"]),
        "Censored": set(systems.loc[systems["has_cens"], "system_id"]),
        "High-Vm-Ratio>=2": set(systems.loc[systems["vm_ratio"] >= 2.0, "system_id"]),
    }


def _paired_p(volume, mole):
    delta = np.asarray(volume) - np.asarray(mole)
    if not len(delta):
        return np.nan
    return 1.0 if np.all(delta == 0.0) else float(wilcoxon(delta).pvalue)


def summarize_ja_units(
    fits: pd.DataFrame,
    predictions: pd.DataFrame | None = None,
    *,
    metrics: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Original 48 summary selections, paired finite-success systems and endpoint drift.

    Streaming assembly may supply independently validated/recomputed compact
    system metrics instead of materializing the full point prediction export.
    """
    if metrics is None:
        if predictions is None:
            raise ValueError("predictions or validated system metrics are required")
        metrics = ja_units_system_metrics(fits, predictions)
    records, drift_records = [], []
    for cohort, ids in _cohorts(fits).items():
        for mode in ("fixed", "fitted"):
            for loss, n_j, subset in SUMMARY_SELECTIONS:
                selected = metrics.loc[
                    metrics["system_id"].isin(ids)
                    & (metrics["endpoint_mode"] == mode)
                    & (metrics["loss"] == loss)
                    & (metrics["n_j"] == n_j)
                    & (metrics["scoring_subset"] == subset)
                ]
                volume = selected.loc[selected["fraction_type"] == "volume"].set_index(
                    "system_id"
                )
                mole = selected.loc[selected["fraction_type"] == "mole"].set_index(
                    "system_id"
                )
                if not volume.index.equals(mole.index):
                    mole = mole.reindex(volume.index)
                solver_pair = volume["solver_success"].to_numpy(dtype=bool) & mole[
                    "solver_success"
                ].fillna(False).to_numpy(dtype=bool)
                finite = (
                    solver_pair
                    & np.isfinite(volume["rmse_log"])
                    & np.isfinite(mole["rmse_log"])
                    & np.isfinite(volume["mrd_percent"])
                    & np.isfinite(mole["mrd_percent"])
                )
                v, m = volume.loc[finite], mole.loc[finite]
                diff = v["rmse_log"].to_numpy() - m["rmse_log"].to_numpy()
                record = {
                    "cohort": cohort,
                    "endpoint_mode": mode,
                    "loss": loss,
                    "n_j": n_j,
                    "scoring_subset": subset,
                    "n_eligible_systems": len(ids),
                    "n_paired_success_systems": int(solver_pair.sum()),
                    "n_paired_scored_systems": len(v),
                    "n_failed_volume": int((~volume["solver_success"]).sum()),
                    "n_failed_mole": int((~mole["solver_success"].fillna(False)).sum()),
                    "n_mole_wins": int((diff > 0).sum()),
                    "n_volume_wins": int((diff < 0).sum()),
                    "n_ties": int((diff == 0).sum()),
                    "mole_win_rate": float(np.mean(diff > 0)) if len(diff) else np.nan,
                    "wilcoxon_p": _paired_p(v["rmse_log"], m["rmse_log"]),
                }
                for coordinate, side, successful in (
                    ("volume", v, volume.loc[solver_pair]),
                    ("mole", m, mole.loc[solver_pair]),
                ):
                    total = int(successful["censored_total"].sum())
                    hits = int(successful["censored_hits"].sum())
                    record.update(
                        {
                            f"median_rmse_log_{coordinate}": float(
                                side["rmse_log"].median()
                            ),
                            f"median_mrd_percent_{coordinate}": float(
                                side["mrd_percent"].median()
                            ),
                            f"mean_overshoot_{coordinate}": float(
                                successful["overshoot"].mean()
                            ),
                            f"n_scored_points_{coordinate}": int(
                                side["n_scored"].sum()
                            ),
                            f"censored_hits_{coordinate}": hits,
                            f"censored_total_{coordinate}": total,
                            f"censored_compliance_{coordinate}": hits / total
                            if total
                            else np.nan,
                        }
                    )
                records.append(record)
        selected = fits.loc[
            fits["system_id"].isin(ids)
            & (fits["endpoint_mode"] == "fitted")
            & (fits["loss"] == "ols")
            & (fits["n_j"] == 1)
        ]
        sides = {
            coordinate: selected.loc[selected["fraction_type"] == coordinate].set_index(
                "system_id"
            )
            for coordinate in ("volume", "mole")
        }
        paired_ids = set(
            sides["volume"].loc[sides["volume"]["solver_success"], :].index
        ) & set(sides["mole"].loc[sides["mole"]["solver_success"], :].index)
        for coordinate, rows in sides.items():
            rows = rows.loc[rows.index.isin(paired_ids)]
            for side in (1, 2):
                signed = (
                    10.0 ** rows[f"logS{side}_gpl"] / rows[f"p{side}_measured_gpl"]
                    - 1.0
                ) * 100.0
                drift_records.append(
                    {
                        "cohort": cohort,
                        "fraction_type": coordinate,
                        "endpoint_side": side,
                        "n_eligible_systems": len(ids),
                        "n_paired_systems": len(rows),
                        "median_absolute_drift_percent": float(signed.abs().median()),
                        "mean_absolute_drift_percent": float(signed.abs().mean()),
                        "median_signed_drift_percent": float(signed.median()),
                        "mean_signed_drift_percent": float(signed.mean()),
                    }
                )
    return pd.DataFrame(records), pd.DataFrame(drift_records)
