"""Tobit regression solvers for Jouyban-Acree J-parameter calibration with censored data.

In high-throughput experimentation (HTE), observations where the solute dissolved
completely are lower bounds (right-censored in log space): true logS >= log_cutoff.
This module provides Maximum A Posteriori (MAP) Tobit regression routines to estimate
the interaction terms (J0, or joint J0/J1) while honoring lower bounds and regularizing
towards zero-shot ML priors.

Single-system fits use bounded Newton updates. Whole-system fits share solvent
endpoints across pairs and use a sparse, box-constrained L-BFGS-B objective.
Their distinct convergence and failure contracts are retained.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import log_ndtr

DEFAULT_TOBIT_J_BOUND = 20.0


@dataclass(frozen=True)
class J0Hierarchy:
    """Fixed pair loadings and Gaussian scales, independent of query responses."""

    loadings: Mapping[tuple[str, str], float]
    shared_sd: float
    residual_sd: float

    def __post_init__(self):
        for name, value in (
            ("shared_sd", self.shared_sd),
            ("residual_sd", self.residual_sd),
        ):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"Hierarchy {name} must be finite and positive")
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                precision = 1 / np.square(float(value))
            if not np.isfinite(precision) or precision <= 0:
                raise ValueError(
                    f"Hierarchy {name} must yield finite positive precision"
                )

    @classmethod
    def from_msol(
        cls,
        interaction_priors: Mapping[
            tuple[str, str], tuple[tuple[float, float], tuple[float, float]]
        ],
        *,
        shared_sd: float,
        residual_sd: float,
    ) -> J0Hierarchy:
        """Use signed RMS-normalized means over the entire frozen pair inventory."""
        pairs, means = [], []
        for pair, moments in sorted(interaction_priors.items()):
            pairs.append(pair)
            means.append(float(moments[0][0]))
        values = np.asarray(means, dtype=float)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError("Hierarchy requires finite MSol J0 means for all pairs")
        scale = float(np.max(np.abs(values)))
        loadings = np.zeros_like(values)
        if scale:
            scaled = values / scale
            loadings = scaled / np.sqrt(np.mean(scaled**2))
        return cls(
            dict(zip(pairs, loadings.tolist(), strict=True)), shared_sd, residual_sd
        )


def _mills_ratio(z: np.ndarray) -> np.ndarray:
    """Compute the Mills ratio phi(z) / Phi(z) stably across all ranges of z.

    phi(z) is the standard normal PDF, and Phi(z) is the standard normal CDF.
    """
    z = np.asarray(z, dtype=float)
    out = np.zeros_like(z)

    # For very large negative z, asymptotic expansion: phi(z)/Phi(z) ~ -z - 1/z
    asymptotic_mask = z < -30.0
    if asymptotic_mask.any():
        za = z[asymptotic_mask]
        out[asymptotic_mask] = -za - 1.0 / za

    # For moderate z, evaluate via log-space difference
    standard_mask = ~asymptotic_mask
    if standard_mask.any():
        zs = z[standard_mask]
        log_phi = -0.5 * np.log(2.0 * np.pi) - 0.5 * (zs**2)
        log_Phi = log_ndtr(zs)
        out[standard_mask] = np.exp(log_phi - log_Phi)

    return out


def _newton_derivatives(X, y, pred_y, cens, theta, prior, prior_prec, sigma_obs):
    z = (pred_y - y) / sigma_obs
    grad = prior_prec * (theta - prior)
    if (~cens).any():
        res = y[~cens] - pred_y[~cens]
        grad -= (X[~cens].T @ res) / (sigma_obs**2)
    if cens.any():
        mills = _mills_ratio(z[cens])
        grad -= (X[cens].T @ mills) / sigma_obs

    hessian = np.diag(prior_prec).copy()
    if (~cens).any():
        hessian += (X[~cens].T @ X[~cens]) / (sigma_obs**2)
    if cens.any():
        mills = _mills_ratio(z[cens])
        info_weights = (mills * (mills + z[cens])) / (sigma_obs**2)
        hessian += X[cens].T @ (info_weights[:, None] * X[cens])
    return grad, hessian


def fit_ja_j0_tobit_map(
    fractions: np.ndarray,
    logS_obs: np.ndarray,
    is_censored: np.ndarray,
    logS1: float,
    logS2: float,
    *,
    j1: float = 0.0,
    j2: float = 0.0,
    j0_prior: float = 0.0,
    sigma_prior: float = 1.0,
    sigma_obs: float = 0.2,
    j_bound: float = DEFAULT_TOBIT_J_BOUND,
    max_iter: int = 30,
    tol: float = 1e-6,
) -> float:
    """Fit JA J0 via MAP Tobit regression.

    Parameters
    ----------
    fractions : np.ndarray
        Mole fractions of solvent 1 for interior points (0 < f1 < 1).
    logS_obs : np.ndarray
        Observed log-solubilities for uncensored points, or log-cutoff limits
        for fully dissolved points.
    is_censored : np.ndarray
        Boolean array: True if fully dissolved (S >= cutoff), False if exact.
    logS1, logS2 : float
        Pure-solvent log-solubility endpoints.
    j1, j2 : float, optional
        Pre-predicted or fixed asymmetry parameters.
    j0_prior : float, optional
        Zero-shot predicted J0 from MSol.
    sigma_prior : float, optional
        Standard deviation of the Gaussian prior on J0.
    sigma_obs : float, optional
        Standard deviation of the measurement noise in log10(mol/L).
    j_bound : float, optional
        Symmetric bound cap on J0 ([-j_bound, j_bound]).
    max_iter : int, optional
        Maximum Newton-Raphson iterations.
    tol : float, optional
        Absolute tolerance for convergence.

    Returns
    -------
    float
        The MAP estimate of J0.
    """
    f1 = np.asarray(fractions, dtype=float)
    y = np.asarray(logS_obs, dtype=float)
    cens = np.asarray(is_censored, dtype=bool)

    if f1.shape != y.shape or f1.shape != cens.shape:
        raise ValueError(
            "fractions, logS_obs, and is_censored must have matching shapes"
        )
    if ((f1 <= 0.0) | (f1 >= 1.0)).any():
        raise ValueError(
            "fractions must be interior compositions strictly between 0 and 1"
        )
    if not np.isfinite([logS1, logS2, j1, j2, j0_prior, sigma_prior, sigma_obs]).all():
        raise ValueError("All scalar inputs must be finite")
    if sigma_prior <= 0.0 or sigma_obs <= 0.0:
        raise ValueError("sigma_prior and sigma_obs must be strictly positive")

    w = f1 * (1.0 - f1)
    asym = 2.0 * f1 - 1.0
    base = f1 * logS1 + (1.0 - f1) * logS2 + w * asym * j1 + w * (asym**2) * j2

    # Closed-form ridge regression if no observations are censored
    if not cens.any():
        denom = (1.0 / sigma_prior**2) + np.sum(w**2) / (sigma_obs**2)
        numer = (j0_prior / sigma_prior**2) + np.sum(w * (y - base)) / (sigma_obs**2)
        return float(np.clip(numer / denom, -j_bound, j_bound))

    # 1D Newton-Raphson optimization
    j0 = float(np.clip(j0_prior, -j_bound, j_bound))
    for _ in range(max_iter):
        z = (base + w * j0 - y) / sigma_obs

        # Gradient dL / dJ0
        g = (j0 - j0_prior) / (sigma_prior**2)
        if (~cens).any():
            g -= np.sum(w[~cens] * (y[~cens] - base[~cens] - w[~cens] * j0)) / (
                sigma_obs**2
            )
        if cens.any():
            mills = _mills_ratio(z[cens])
            g -= np.sum(w[cens] * mills) / sigma_obs

        # Hessian d^2L / dJ0^2
        h = 1.0 / (sigma_prior**2)
        if (~cens).any():
            h += np.sum(w[~cens] ** 2) / (sigma_obs**2)
        if cens.any():
            mills = _mills_ratio(z[cens])
            h += np.sum((w[cens] ** 2 / sigma_obs**2) * mills * (mills + z[cens]))

        step = g / max(h, 1e-12)
        j0_new = float(np.clip(j0 - step, -j_bound, j_bound))
        if abs(j0_new - j0) < tol:
            return j0_new
        j0 = j0_new

    return float(j0)


def fit_ja_joint_tobit_map(
    fractions: np.ndarray,
    logS_obs: np.ndarray,
    is_censored: np.ndarray,
    logS1: float,
    logS2: float,
    *,
    j_prior: np.ndarray | None = None,
    sigma_prior: np.ndarray | None = None,
    sigma_obs: float = 0.2,
    j_bound: float = DEFAULT_TOBIT_J_BOUND,
    max_iter: int = 30,
    tol: float = 1e-6,
) -> np.ndarray:
    """Joint 2D MAP Tobit regression for J = [J0, J1]^T.

    Parameters
    ----------
    fractions : np.ndarray
        Mole fractions of solvent 1 for interior points (0 < f1 < 1).
    logS_obs : np.ndarray
        Observed log-solubilities for uncensored points, or log-cutoff limits.
    is_censored : np.ndarray
        Boolean array: True if fully dissolved (S >= cutoff), False if exact.
    logS1, logS2 : float
        Pure-solvent log-solubility endpoints.
    j_prior : np.ndarray, optional
        Prior mean array [j0_prior, j1_prior]. Defaults to [0.0, 0.0].
    sigma_prior : np.ndarray, optional
        Prior standard deviations [sigma_j0, sigma_j1]. Defaults to [1.0, 1.0].
    sigma_obs : float, optional
        Measurement error standard deviation.
    j_bound : float, optional
        Symmetric bound cap on J0 and J1.
    max_iter : int, optional
        Maximum Newton-Raphson iterations.
    tol : float, optional
        Convergence tolerance.

    Returns
    -------
    np.ndarray
        Array of shape (2,) containing [J0, J1].
    """
    f1 = np.asarray(fractions, dtype=float)
    y = np.asarray(logS_obs, dtype=float)
    cens = np.asarray(is_censored, dtype=bool)

    if f1.shape != y.shape or f1.shape != cens.shape:
        raise ValueError(
            "fractions, logS_obs, and is_censored must have matching shapes"
        )
    if ((f1 <= 0.0) | (f1 >= 1.0)).any():
        raise ValueError(
            "fractions must be interior compositions strictly between 0 and 1"
        )

    j_prior_arr = (
        np.array([0.0, 0.0], dtype=float)
        if j_prior is None
        else np.asarray(j_prior, dtype=float)
    )
    sigma_prior_arr = (
        np.array([1.0, 1.0], dtype=float)
        if sigma_prior is None
        else np.asarray(sigma_prior, dtype=float)
    )

    if j_prior_arr.shape != (2,) or sigma_prior_arr.shape != (2,):
        raise ValueError("j_prior and sigma_prior must have shape (2,)")
    if (sigma_prior_arr <= 0.0).any() or sigma_obs <= 0.0:
        raise ValueError("Prior and measurement sigmas must be positive")

    w = f1 * (1.0 - f1)
    asym = 2.0 * f1 - 1.0
    v = w * asym
    X = np.column_stack([w, v])
    base = f1 * logS1 + (1.0 - f1) * logS2

    prior_prec = 1.0 / (sigma_prior_arr**2)

    # Closed form 2D ridge regression if no censored points
    if not cens.any():
        A = np.diag(prior_prec) + (X.T @ X) / (sigma_obs**2)
        b = prior_prec * j_prior_arr + (X.T @ (y - base)) / (sigma_obs**2)
        j_est = np.linalg.solve(A, b)
        return np.clip(j_est, -j_bound, j_bound)

    # 2D Newton-Raphson solver
    j = np.clip(j_prior_arr.copy(), -j_bound, j_bound)
    for _ in range(max_iter):
        pred_y = base + X @ j
        grad, H = _newton_derivatives(
            X, y, pred_y, cens, j, j_prior_arr, prior_prec, sigma_obs
        )

        # Step
        step = np.linalg.solve(H, grad)
        j_new = np.clip(j - step, -j_bound, j_bound)
        if float(np.max(np.abs(j_new - j))) < tol:
            return j_new
        j = j_new

    return j


def fit_ja_curve_tobit_map(
    fractions: np.ndarray,
    logS_obs: np.ndarray,
    is_censored: np.ndarray,
    *,
    beta_prior: np.ndarray,
    sigma_prior: np.ndarray,
    fit_j1: bool = False,
    j1_fixed: float = 0.0,
    sigma_obs: float = 0.2,
    j_bound: float = DEFAULT_TOBIT_J_BOUND,
    max_iter: int = 30,
    tol: float = 1e-6,
) -> np.ndarray:
    """Joint MAP Tobit regression for pure endpoints and interaction parameters.

    Estimates beta = [logS1, logS2, J0] (or [logS1, logS2, J0, J1] if fit_j1=True)
    from arbitrary compositions f1 in [0, 1], allowing pure endpoints (f1=0 or 1)
    and/or binary mixture points (0 < f1 < 1) to be right-censored (fully dissolved).

    Parameters
    ----------
    fractions : np.ndarray
        Mole fractions of solvent 1 for measurements in [0, 1].
    logS_obs : np.ndarray
        Observed log-solubilities for uncensored points, or log-cutoff limits.
    is_censored : np.ndarray
        Boolean array: True if fully dissolved (S >= cutoff), False if exact.
    beta_prior : np.ndarray
        Prior mean vector: shape (3,) for [logS1, logS2, J0], or shape (4,) if fit_j1=True.
    sigma_prior : np.ndarray
        Prior standard deviations: matching shape with beta_prior.
    fit_j1 : bool, optional
        Whether to include J1 as a free parameter (shape 4) or keep it fixed.
    j1_fixed : float, optional
        Fixed value of J1 when fit_j1=False.
    sigma_obs : float, optional
        Measurement error standard deviation.
    j_bound : float, optional
        Symmetric bound cap on J0 and J1.
    max_iter : int, optional
        Maximum Newton-Raphson iterations.
    tol : float, optional
        Convergence tolerance.

    Returns
    -------
    np.ndarray
        Fitted parameter vector beta.
    """
    f1 = np.asarray(fractions, dtype=float)
    y = np.asarray(logS_obs, dtype=float)
    cens = np.asarray(is_censored, dtype=bool)

    if f1.shape != y.shape or f1.shape != cens.shape:
        raise ValueError(
            "fractions, logS_obs, and is_censored must have matching shapes"
        )
    if ((f1 < 0.0) | (f1 > 1.0)).any():
        raise ValueError("fractions must be in the closed interval [0, 1]")

    prior = np.asarray(beta_prior, dtype=float)
    sig_prior = np.asarray(sigma_prior, dtype=float)
    expected_dim = 4 if fit_j1 else 3

    if prior.shape != (expected_dim,) or sig_prior.shape != (expected_dim,):
        raise ValueError(
            f"beta_prior and sigma_prior must have shape ({expected_dim},)"
        )
    if (sig_prior <= 0.0).any() or sigma_obs <= 0.0:
        raise ValueError("Prior and measurement sigmas must be strictly positive")

    f2 = 1.0 - f1
    w = f1 * f2

    if fit_j1:
        asym = 2.0 * f1 - 1.0
        v = w * asym
        X = np.column_stack([f1, f2, w, v])
        offset = np.zeros_like(f1)
    else:
        asym = 2.0 * f1 - 1.0
        X = np.column_stack([f1, f2, w])
        offset = w * asym * j1_fixed

    y_adj = y - offset
    prior_prec = 1.0 / (sig_prior**2)

    # Closed-form ridge regression if no censored points
    if not cens.any():
        A = np.diag(prior_prec) + (X.T @ X) / (sigma_obs**2)
        b = prior_prec * prior + (X.T @ y_adj) / (sigma_obs**2)
        beta_est = np.linalg.solve(A, b)
        # Cap pure endpoints at physically realistic liquid neat solubility limit (~10 mol/L)
        beta_est[:2] = np.minimum(beta_est[:2], 1.0)
        # Clip interaction terms only
        beta_est[2:] = np.clip(beta_est[2:], -j_bound, j_bound)
        return beta_est

    # Newton-Raphson solver
    beta = prior.copy()
    for _ in range(max_iter):
        pred_y = offset + X @ beta
        grad, H = _newton_derivatives(
            X, y, pred_y, cens, beta, prior, prior_prec, sigma_obs
        )

        step = np.linalg.solve(H, grad)
        beta_new = beta - step
        # Cap pure endpoints at physically realistic liquid neat solubility limit (~10 mol/L)
        beta_new[:2] = np.minimum(beta_new[:2], 1.0)
        beta_new[2:] = np.clip(beta_new[2:], -j_bound, j_bound)

        if float(np.max(np.abs(beta_new - beta))) < tol:
            return beta_new
        beta = beta_new

    return beta


_COORDINATES = ("solvent_smiles_1", "solvent_smiles_2", "f1")
_OPTIMIZER_OPTIONS = {
    "maxiter": 2000,
    "maxls": 50,
    "maxcor": 20,
    "ftol": 1e-14,
    "gtol": 1e-7,
}
_STATIONARITY_TOLERANCE = 1e-4


def _solvent(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Solvent identifiers must be nonempty strings")
    return value


def _gaussian(value: object, label: str) -> np.ndarray:
    try:
        factor = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be (finite mean, positive finite SD)") from exc
    if factor.shape != (2,) or not np.isfinite(factor).all() or factor[1] <= 0:
        raise ValueError(f"{label} must be (finite mean, positive finite SD)")
    return factor


def _design(
    frame: pd.DataFrame,
    endpoint_index: dict[str, int],
    pair_index: dict[tuple[str, str], int],
    n_parameters: int,
    *,
    support: bool,
) -> csr_matrix:
    missing = set(_COORDINATES) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing coordinate columns: {sorted(missing)}")
    try:
        fractions = frame["f1"].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("f1 must be finite volume fractions") from exc
    if not np.isfinite(fractions).all() or ((fractions < 0) | (fractions > 1)).any():
        raise ValueError("f1 must be finite volume fractions in [0, 1]")
    if support and ((fractions <= 0) | (fractions >= 1)).any():
        raise ValueError("Support must contain binary interiors only, not pure rows")
    columns = np.empty((len(frame), 4), dtype=np.intp)
    values = np.empty((len(frame), 4), dtype=float)
    identifiers = frame[["solvent_smiles_1", "solvent_smiles_2"]].itertuples(
        index=False, name=None
    )
    for i, (first, second) in enumerate(identifiers):
        first, second = _solvent(first), _solvent(second)
        if first == second:
            raise ValueError("Each binary row must name two distinct solvents")
        pair = tuple(sorted((first, second)))
        if first not in endpoint_index or second not in endpoint_index:
            raise ValueError(f"Missing endpoint prior for row pair {pair}")
        if pair not in pair_index:
            raise ValueError(f"Missing interaction prior for row pair {pair}")
        f = fractions[i] if first == pair[0] else 1.0 - fractions[i]
        w = f * (1.0 - f)
        j_index = pair_index[pair]
        columns[i] = (
            endpoint_index[pair[0]],
            endpoint_index[pair[1]],
            j_index,
            j_index + 1,
        )
        values[i] = f, 1.0 - f, w, w * (2.0 * f - 1.0)
    return csr_matrix(
        (values.ravel(), columns.ravel(), np.arange(len(frame) + 1) * 4),
        shape=(len(frame), n_parameters),
    )


def _pure_bound_design(frame, support, endpoint_index, n_parameters):
    """Build one endpoint coefficient per original censored pure observation."""
    if frame is None or len(frame) == 0:
        return csr_matrix((0, n_parameters)), np.empty(0, dtype=float), []
    required = {"row_id", "solvent_smiles_1", "logS"}
    if not required.issubset(frame.columns):
        raise ValueError("Pure lower bounds require row_id, solvent_smiles_1 and logS")
    identifiers = frame["row_id"].tolist()
    if any(not isinstance(value, str) or not value.strip() for value in identifiers):
        raise ValueError("Pure lower-bound row IDs must be nonempty strings")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Pure lower-bound row IDs must be unique")
    if len(support):
        if "row_id" not in support:
            raise ValueError(
                "Binary support row IDs are required with pure lower bounds"
            )
        if set(identifiers).intersection(support["row_id"]):
            raise ValueError(
                "Pure lower-bound and binary support row IDs must be disjoint"
            )
    try:
        observed = frame["logS"].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Pure lower bounds must be finite") from exc
    if not np.isfinite(observed).all():
        raise ValueError("Pure lower bounds must be finite")
    columns = []
    for solvent in frame["solvent_smiles_1"]:
        solvent = _solvent(solvent)
        if solvent not in endpoint_index:
            raise ValueError(f"Missing endpoint prior for pure lower bound: {solvent}")
        columns.append(endpoint_index[solvent])
    design = csr_matrix(
        (np.ones(len(frame)), columns, np.arange(len(frame) + 1)),
        shape=(len(frame), n_parameters),
    )
    return design, observed, identifiers


def fit_multi_system_map(
    support: pd.DataFrame,
    query: pd.DataFrame,
    endpoint_priors: Mapping[str, tuple[float, float]],
    interaction_priors: Mapping[
        tuple[str, str], tuple[tuple[float, float], tuple[float, float]]
    ],
    *,
    sigma_obs: float = 0.2,
    pure_lower_bounds: pd.DataFrame | None = None,
    j0_hierarchy: J0Hierarchy | None = None,
) -> tuple[np.ndarray | None, dict]:
    """Fit one convex Gaussian/Tobit objective with shared solvent endpoints.

    ``support`` requires solvent_smiles_1/2, volume ``f1``, ``logS`` and
    strictly boolean ``fully_dissolved``. Its rows must be binary interiors.
    ``query`` requires only the three coordinate columns; all other columns are
    ignored. Returned predictions preserve query row order. Endpoint priors are
    ``solvent: (mean, SD)``; interaction priors are ``(s,t): ((J0,J1), (SD0,SD1))``.
    Reversed pair keys are normalized with the physical J1 sign reversal.
    ``pure_lower_bounds`` optionally supplies unique original ``row_id``,
    ``solvent_smiles_1`` and finite lower-bound ``logS`` columns. Each contributes
    one endpoint-only Tobit factor, disjoint from binary support. Exact pure
    measurements remain solely in the Gaussian endpoint priors.

    ``j0_hierarchy`` adds a scalar latent u with its own Gaussian prior and
    residual factors J0_pair - loading_pair*u. Existing interaction factors
    remain the separate MSol prior. With this option even an empty likelihood
    requires optimization of the combined constrained prior.

    Malformed scientific inputs raise ValueError. A finite, feasible optimizer
    result is accepted only with optimizer success and a projected-gradient
    infinity norm <= 1e-4; otherwise return (None, diagnostics). There is one
    L-BFGS-B solve and no retry or fallback. Without likelihood rows the exact
    box-constrained prior mode is used. Bounds are endpoints <=1, J in [-20,20].
    """
    if not np.isscalar(sigma_obs) or not np.isfinite(sigma_obs) or sigma_obs <= 0:
        raise ValueError("sigma_obs must be finite and strictly positive")
    endpoints = {
        _solvent(s): _gaussian(v, f"Endpoint {s}") for s, v in endpoint_priors.items()
    }
    if not endpoints:
        raise ValueError("At least one endpoint factor is required")
    interactions = {}
    for key, value in interaction_priors.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError("Interaction keys must be pairs of distinct solvents")
        first, second = (_solvent(s) for s in key)
        if first == second or first not in endpoints or second not in endpoints:
            raise ValueError("Interaction pairs require two distinct endpoint factors")
        pair = tuple(sorted((first, second)))
        if pair in interactions:
            raise ValueError(f"Duplicate canonical interaction prior: {pair}")
        try:
            moments = np.asarray(value, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Interaction prior must contain two means and two SDs"
            ) from exc
        if (
            moments.shape != (2, 2)
            or not np.isfinite(moments).all()
            or (moments[1] <= 0).any()
        ):
            raise ValueError(
                "Interaction prior must contain finite means and positive SDs"
            )
        moments = moments.copy()
        if first != pair[0]:
            moments[0, 1] *= -1
        interactions[pair] = moments
    solvents, pairs = sorted(endpoints), sorted(interactions)
    endpoint_index = {s: i for i, s in enumerate(solvents)}
    pair_index = {p: len(solvents) + 2 * i for i, p in enumerate(pairs)}
    mean = np.array(
        [endpoints[s][0] for s in solvents]
        + [v for p in pairs for v in interactions[p][0]],
        dtype=float,
    )
    sd = np.array(
        [endpoints[s][1] for s in solvents]
        + [v for p in pairs for v in interactions[p][1]],
        dtype=float,
    )
    hierarchy_loadings = None
    j0_indices = np.array([pair_index[p] for p in pairs], dtype=int)
    if j0_hierarchy is not None:
        if not isinstance(j0_hierarchy, J0Hierarchy):
            raise ValueError("j0_hierarchy must be a J0Hierarchy")
        canonical_loadings = {}
        for key, value in j0_hierarchy.loadings.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise ValueError("Hierarchy loading keys must be solvent pairs")
            first, second = (_solvent(s) for s in key)
            pair = tuple(sorted((first, second)))
            if pair in canonical_loadings or first == second:
                raise ValueError("Hierarchy loading pairs must be distinct and unique")
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Real)
                or not np.isfinite(value)
            ):
                raise ValueError("Hierarchy loadings must be finite")
            canonical_loadings[pair] = float(value)
        if not pairs or set(canonical_loadings) != set(pairs):
            raise ValueError("Hierarchy loadings must cover exactly the prior pairs")
        hierarchy_loadings = np.array([canonical_loadings[p] for p in pairs])
        mean = np.append(mean, 0.0)
        sd = np.append(sd, j0_hierarchy.shared_sd)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        precision = 1.0 / sd**2
    if not np.isfinite(precision).all() or (precision <= 0).any():
        raise ValueError("Prior SDs must yield finite positive numerical precision")
    lower = np.full(len(mean), -20.0)
    lower[: len(solvents)] = -np.inf
    upper = np.full(len(mean), 20.0)
    upper[: len(solvents)] = 1.0
    if j0_hierarchy is not None:
        lower[-1], upper[-1] = -np.inf, np.inf
    design = _design(support, endpoint_index, pair_index, len(mean), support=True)
    query_design = _design(query, endpoint_index, pair_index, len(mean), support=False)
    if not {"logS", "fully_dissolved"}.issubset(support.columns):
        raise ValueError("Support requires logS and fully_dissolved columns")
    try:
        observed = support["logS"].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Support logS must be finite") from exc
    if not np.isfinite(observed).all():
        raise ValueError("Support logS must be finite")
    flags = support["fully_dissolved"].tolist()
    if any(not isinstance(flag, (bool, np.bool_)) for flag in flags):
        raise ValueError(
            "fully_dissolved must contain boolean values, not inferred flags"
        )
    censored = np.asarray(flags, dtype=bool)
    exact = ~censored
    pure_design, pure_observed, pure_ids = _pure_bound_design(
        pure_lower_bounds, support, endpoint_index, len(mean)
    )

    def objective(theta):
        delta = theta - mean
        residual = (design @ theta - observed) / sigma_obs
        loss = 0.5 * np.dot(delta * precision, delta)
        loss += 0.5 * np.dot(residual[exact], residual[exact])
        loss -= log_ndtr(residual[censored]).sum()
        derivative = residual.copy()
        derivative[censored] = -_mills_ratio(residual[censored])
        gradient = precision * delta + design.T @ (derivative / sigma_obs)
        if j0_hierarchy is not None:
            deviation = theta[j0_indices] - hierarchy_loadings * theta[-1]
            weighted = deviation / j0_hierarchy.residual_sd**2
            loss += 0.5 * np.dot(deviation, weighted)
            gradient[j0_indices] += weighted
            gradient[-1] -= np.dot(hierarchy_loadings, weighted)
        if len(pure_ids):
            pure_residual = (pure_design @ theta - pure_observed) / sigma_obs
            loss -= log_ndtr(pure_residual).sum()
            gradient -= pure_design.T @ (_mills_ratio(pure_residual) / sigma_obs)
        return float(loss), np.asarray(gradient)

    theta = np.clip(mean, lower, upper)
    result = None
    if len(support) or len(pure_ids) or j0_hierarchy is not None:
        result = minimize(
            objective,
            theta,
            method="L-BFGS-B",
            jac=True,
            bounds=list(zip(lower, upper, strict=True)),
            options=_OPTIMIZER_OPTIONS.copy(),
        )
        theta = np.asarray(result.x, dtype=float)
    loss, gradient = objective(theta)
    projected = gradient.copy()
    projected[(theta <= lower) & (gradient > 0)] = 0
    projected[(theta >= upper) & (gradient < 0)] = 0
    norm = float(np.max(np.abs(projected)))
    feasible = bool(((theta >= lower) & (theta <= upper)).all())
    finite = bool(
        np.isfinite(theta).all() and np.isfinite(loss) and np.isfinite(gradient).all()
    )
    success = finite and feasible and norm <= _STATIONARITY_TOLERANCE
    success = success and (result is None or bool(result.success))
    reason = None
    if not finite:
        reason = "solver_nonfinite"
    elif not feasible:
        reason = "solver_infeasible"
    elif not success:
        reason = "solver_not_converged"
    parameter_names = [f"endpoint:{s}" for s in solvents]
    parameter_names += [f"{j}:{p[0]}|{p[1]}" for p in pairs for j in ("J0", "J1")]
    if j0_hierarchy is not None:
        parameter_names.append("hierarchy:u")
    diagnostics = {
        "success": bool(success),
        "status": "ok" if success else "unavailable",
        "failure_reason": reason,
        "objective": loss,
        "stationarity_norm": norm,
        "projected_gradient_inf": norm,
        "stationarity_tolerance": _STATIONARITY_TOLERANCE,
        "parameters": theta.tolist(),
        "parameter_names": parameter_names,
        "endpoints": {s: float(theta[endpoint_index[s]]) for s in solvents},
        "interactions": [
            {
                "solvent_smiles_1": p[0],
                "solvent_smiles_2": p[1],
                "J0": float(theta[pair_index[p]]),
                "J1": float(theta[pair_index[p] + 1]),
            }
            for p in pairs
        ],
        "prior_means": mean.tolist(),
        "prior_sds": sd.tolist(),
        "bounds": {
            "endpoint_upper": 1.0,
            "interaction_lower": -20.0,
            "interaction_upper": 20.0,
        },
        "bound_hits": [
            name
            for i, name in enumerate(parameter_names)
            if theta[i] <= lower[i] or theta[i] >= upper[i]
        ],
        "feasible": feasible,
        "finite": finite,
        "n_support": len(support),
        "n_exact": int(exact.sum()),
        "n_censored": int(censored.sum()),
        "n_pure_lower_bounds": len(pure_ids),
        "pure_lower_bound_row_ids": pure_ids,
        "pure_bound_design_nnz": int(pure_design.nnz),
        "n_query": len(query),
        "n_endpoints": len(solvents),
        "n_pairs": len(pairs),
        "n_parameters": len(mean),
        "design_nnz": int(design.nnz),
        "sigma_obs": float(sigma_obs),
        "optimizer": "L-BFGS-B" if result is not None else "constrained_prior_mode",
        "optimizer_options": _OPTIMIZER_OPTIONS.copy(),
        "optimizer_success": True if result is None else bool(result.success),
        "optimizer_status": 0 if result is None else int(result.status),
        "optimizer_message": "No likelihood rows"
        if result is None
        else str(result.message),
        "iterations": 0 if result is None else int(result.nit),
    }
    if j0_hierarchy is not None:
        deviation = theta[j0_indices] - hierarchy_loadings * theta[-1]
        msol_indices = [pair_index[p] + offset for p in pairs for offset in (0, 1)]
        diagnostics["j0_hierarchy"] = {
            "version": 1,
            "shared_sd": float(j0_hierarchy.shared_sd),
            "residual_sd": float(j0_hierarchy.residual_sd),
            "pairs": [list(p) for p in pairs],
            "loadings": hierarchy_loadings.tolist(),
            "zero_loadings": bool(not hierarchy_loadings.any()),
            "u": float(theta[-1]),
            "deviations": deviation.tolist(),
            "hierarchy_penalty": float(
                0.5 * (theta[-1] / j0_hierarchy.shared_sd) ** 2
                + 0.5 * np.sum((deviation / j0_hierarchy.residual_sd) ** 2)
            ),
            "msol_penalty": float(
                0.5
                * np.sum(
                    ((theta[msol_indices] - mean[msol_indices]) / sd[msol_indices]) ** 2
                )
            ),
        }
    if not success:
        return None, diagnostics
    prediction = np.asarray(query_design @ theta)
    if not np.isfinite(prediction).all():
        diagnostics.update(
            success=False, status="unavailable", failure_reason="prediction_nonfinite"
        )
        return None, diagnostics
    return prediction, diagnostics
