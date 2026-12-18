"""Jouyban-Acree (JA) binary-mixture solubility model in mole-fraction / log space.

This module ports the 4-parameter JA parameterization used to fit each
experimental binary-solubility curve and recover per-curve parameters
``(logS1, logS2, J0, J1)``:

    logS(f1) = f1*logS1 + f2*logS2 + f1*f2*J0 + f1*f2*(f1 - f2)*J1

where ``f1`` is the mole fraction of the first solvent (and ``f2 = 1 - f1``),
``logS1`` / ``logS2`` are the pure-solvent log-solubilities, and ``J0`` / ``J1``
are the interaction parameters. Solubility is handled in ``log10(mol/L)`` space.

A curve is considered physically sensible ("concave down" in log space) when
``J0 >= factor * |J1|`` (default ``factor = 3``). This is the filter used to
separate "clean" from "dirty" fitted curves.

This module provides single-temperature utilities for the split-tagging step
and downstream J-parameter experiments.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, curve_fit, lsq_linear

from msol.constants import (  # noqa: F401  (re-exported as this module's public API)
    CONCAVE_FACTOR,
    CONCENTRATION_COLUMN,
    ENDPOINT_FIT_MARGIN,
    FRACTION_COLUMNS,
    J_FIT_BOUND,
    LOG_CONCENTRATION_CUTOFF,
    MIN_CURVE_POINTS,
    MOLE_FRACTION_COLUMNS,
    PURE_ENDPOINT_TOLERANCE,
    REVERSAL_ENDPOINT_GAP_MIN,
    REVERSAL_SLOPE_TOLERANCE,
    SHAPE_ENDPOINT_TOLERANCE,
    SHAPE_FILTER_TOLERANCE,
    SOLUTE_COLUMN,
    SOLVENT_SMILES_COLUMNS,
    SOLVENT_SYSTEM_COLUMN,
    TEMPERATURE_BIN_K,
    TEMPERATURE_COLUMN,
)

logger = logging.getLogger(__name__)


def temperature_bin(
    values: np.ndarray | pd.Series,
    bin_k: float = TEMPERATURE_BIN_K,
) -> np.ndarray:
    """Round measured temperatures (K) to the nearest ``bin_k`` isotherm center.

    Defines the temperature grouping key / per-curve temperature feature for the
    multi-temperature build: measurements within the same ``bin_k``-wide band form
    one isothermal curve, and the bin center is the temperature used downstream.
    """
    arr = np.asarray(values, dtype=float)
    return np.round(arr / bin_k) * bin_k


def ja_logS(
    f1: np.ndarray,
    logS1: float,
    logS2: float,
    J0: float,
    J1: float,
    J2: float = 0.0,
) -> np.ndarray:
    """Jouyban-Acree model in log-solubility space.

    Parameters
    ----------
    f1 : np.ndarray
        Mole fraction of solvent 1 (``f2 = 1 - f1``).
    logS1, logS2 : float
        Pure-solvent log-solubilities (endpoints).
    J0, J1 : float
        Interaction parameters.
    J2 : float, optional
        Third (higher-order) interaction parameter, coefficient of
        ``f1*f2*(f1-f2)**2``. Defaults to 0 so the model reduces to the standard
        4-parameter JA form.

    Returns
    -------
    np.ndarray
        Predicted log-solubility at each ``f1``.
    """
    f1 = np.asarray(f1, dtype=float)
    f2 = 1.0 - f1
    return (
        f1 * logS1
        + f2 * logS2
        + f1 * f2 * J0
        + f1 * f2 * (f1 - f2) * J1
        + f1 * f2 * (f1 - f2) ** 2 * J2
    )


def fit_ja_j0_from_point(
    fraction_1: float,
    logS: float,
    logS1: float,
    logS2: float,
    J1: float = 0.0,
    J2: float = 0.0,
) -> float:
    """Solve the endpoint-fixed JA equation for ``J0`` from one interior point."""
    f1 = float(fraction_1)
    f2 = 1.0 - f1
    if not 0.0 < f1 < 1.0:
        raise ValueError("fraction_1 must be strictly between 0 and 1")
    values = np.asarray([logS, logS1, logS2, J1, J2], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("JA support values must all be finite")
    asymmetry = f1 - f2
    return float(
        (logS - f1 * logS1 - f2 * logS2) / (f1 * f2)
        - asymmetry * J1
        - asymmetry**2 * J2
    )


@dataclass(frozen=True)
class FixedEndpointJAFit:
    """Result of fitting JA interaction terms with measured endpoints fixed."""

    J0: float
    J1: float
    rmse: float
    n_points: int
    rank: int
    condition_number: float


def _solve_constrained_j1(
    design: np.ndarray,
    target: np.ndarray,
    j_bound: float = J_FIT_BOUND,
    max_ratio: float = 1.0,
) -> np.ndarray:
    """Project the JA interaction solve onto the physically sensible cone |J1| <= max_ratio * |J0|."""
    candidates = [np.array([0.0, 0.0])]
    for k in (max_ratio, -max_ratio):
        v = np.array([1.0, k])
        Av = design @ v
        denom = float(np.dot(Av, Av))
        if denom > 1e-12:
            x0 = float(np.dot(Av, target) / denom)
            max_x0 = min(j_bound, j_bound / abs(k)) if abs(k) > 1e-6 else j_bound
            x0 = float(np.clip(x0, -max_x0, max_x0))
            candidates.append(np.array([x0, k * x0]))
    return min(candidates, key=lambda x: float(np.sum(np.square(design @ x - target))))


def fit_ja_fixed_endpoints(
    fractions: np.ndarray,
    logS_values: np.ndarray,
    logS1: float,
    logS2: float,
    *,
    j_bound: float = J_FIT_BOUND,
    max_condition_number: float = 20.0,
    min_singular_value: float = 0.02,
    max_j1_j0_ratio: float | None = 0.5,
) -> FixedEndpointJAFit:
    """Fit ``J0``/``J1`` linearly while holding measured endpoints fixed.

    Replicates at the same composition are collapsed by median in log space. At
    least two distinct interior compositions with a full-rank, well-conditioned
    design are required; otherwise the observations do not identify ``J1``
    reliably and callers should use a model-based fallback.

    When ``max_j1_j0_ratio`` is provided (default 0.5, enforcing ``|J0| >= 2*|J1|``),
    the fit is constrained so that the asymmetry magnitude ``|J1|`` does not exceed
    ``max_j1_j0_ratio * |J0|``, preventing non-physical inflection points, artificial
    dips, and extreme parameter values on sparse or poorly conditioned data.
    """
    fractions = np.asarray(fractions, dtype=float)
    logS_values = np.asarray(logS_values, dtype=float)
    if fractions.shape != logS_values.shape:
        raise ValueError("fractions and logS_values must have the same shape")
    if not np.isfinite([logS1, logS2]).all():
        raise ValueError("endpoints must be finite")

    finite = np.isfinite(fractions) & np.isfinite(logS_values)
    if not finite.all() or ((fractions <= 0) | (fractions >= 1)).any():
        raise ValueError("support points must be finite interior compositions")

    # Density conversion can introduce insignificant floating-point differences
    # between replicate compositions, so group at stable numerical precision.
    rounded_fractions = np.round(fractions, 10)
    if ((rounded_fractions <= 0) | (rounded_fractions >= 1)).any():
        raise ValueError("support points must remain interior after normalization")
    collapsed = (
        pd.DataFrame({"fraction": rounded_fractions, "logS": logS_values})
        .groupby("fraction", as_index=False)["logS"]
        .median()
        .sort_values("fraction")
    )
    if len(collapsed) < 2:
        raise ValueError("at least two distinct interior compositions are required")

    f1 = collapsed["fraction"].to_numpy(float)
    f2 = 1.0 - f1
    scale = f1 * f2
    design = np.column_stack((scale, scale * (f1 - f2)))
    rank = int(np.linalg.matrix_rank(design))
    condition_number = float(np.linalg.cond(design))
    if rank < 2 or not np.isfinite(condition_number):
        raise ValueError("support compositions do not identify J0 and J1")
    if condition_number > max_condition_number:
        raise ValueError(
            "support compositions are too poorly separated to identify J1 "
            f"(condition number {condition_number:.3g})"
        )
    smallest_singular_value = float(np.linalg.svd(design, compute_uv=False)[-1])
    if smallest_singular_value < min_singular_value:
        raise ValueError("support compositions are too close to pure endpoints")

    target = collapsed["logS"].to_numpy(float) - f1 * logS1 - f2 * logS2
    fit = lsq_linear(design, target, bounds=(-j_bound, j_bound))
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError("fixed-endpoint JA fit did not converge")

    fit_x = fit.x
    if max_j1_j0_ratio is not None and abs(fit_x[1]) > max_j1_j0_ratio * abs(fit_x[0]):
        fit_x = _solve_constrained_j1(
            design, target, j_bound=j_bound, max_ratio=max_j1_j0_ratio
        )

    original_f2 = 1.0 - fractions
    original_design = np.column_stack(
        (
            fractions * original_f2,
            fractions * original_f2 * (fractions - original_f2),
        )
    )
    original_target = logS_values - fractions * logS1 - original_f2 * logS2
    rmse = float(np.sqrt(np.mean(np.square(original_target - original_design @ fit_x))))
    return FixedEndpointJAFit(
        J0=float(fit_x[0]),
        J1=float(fit_x[1]),
        rmse=rmse,
        n_points=len(collapsed),
        rank=rank,
        condition_number=condition_number,
    )


def _ja_logS_4param(f1, logS1, logS2, J0, J1):
    """4-parameter JA model (J2 fixed at 0) for ``curve_fit`` when ``degree == 1``.

    ``ja_logS`` now carries a ``J2`` argument (default 0); ``curve_fit`` would try to
    fit all five parameters. This explicit 4-argument wrapper keeps the default fit
    byte-for-byte the original 4-parameter model.
    """
    return ja_logS(f1, logS1, logS2, J0, J1, 0.0)


def fit_ja_curve(
    fractions: np.ndarray,
    logS_values: np.ndarray,
    logS1_prior: float,
    logS2_prior: float,
    maxfev: int = 5000,
    degree: int = 1,
    endpoint_margin: float = ENDPOINT_FIT_MARGIN,
    j_bound: float = J_FIT_BOUND,
) -> tuple[float, float, float, float, float, bool]:
    """Fit the JA model to a single curve.

    Uses the pure-solvent priors as initial guesses for the endpoints and 0 for
    the interaction parameters. Returns the priors (with zero interaction) if the
    fit fails.

    The endpoint parameters ``logS1``/``logS2`` are *bounded* to the curve's own
    measured log-solubility range, widened by ``endpoint_margin`` log10 units. When
    a curve's measured compositions do not reach the pure solvents (``f1`` never
    nears 0 or 1), the endpoints are pure extrapolation and an unbounded
    Levenberg-Marquardt fit can drive them to physically impossible magnitudes
    (observed up to ~1e5 log10 units), which then detonate any downstream endpoint
    transfer / curve reconstruction. Bounding keeps them within a margin of the data
    with no measurable cost to the fit's on-point RMSE (the interaction terms ``J*``
    stay unbounded and absorb the curvature). ``inf`` disables the bound.

    Parameters
    ----------
    fractions : np.ndarray
        Mole fraction of solvent 1 for each measurement.
    logS_values : np.ndarray
        Measured log-solubility for each measurement.
    logS1_prior, logS2_prior : float
        Initial guesses for the pure-solvent endpoints.
    maxfev : int, optional
        Maximum function evaluations for ``curve_fit``.
    degree : int, optional
        ``1`` (default) fits the standard 4-parameter ``(J0, J1)`` model and returns
        ``J2 = 0``; ``2`` additionally fits the higher-order ``J2`` term.
    endpoint_margin : float, optional
        Half-width (log10 units) added beyond the measured ``logS`` range to bound
        the fitted endpoints. ``inf`` reproduces the historical unbounded fit.
    j_bound : float, optional
        Symmetric magnitude cap on the interaction terms (``-j_bound <= J* <=
        j_bound``). Under-determined curves otherwise drive ``J*`` to large,
        unlearnable magnitudes; capping them yields cleaner regression targets.
        ``inf`` (the default) reproduces the historical unbounded interaction fit.

    Returns
    -------
    tuple[float, float, float, float, float, bool]
        ``(logS1, logS2, J0, J1, J2, success)``.
    """
    finite = logS_values[np.isfinite(logS_values)]
    if endpoint_margin < np.inf and finite.size:
        ep_lo = float(finite.min()) - endpoint_margin
        ep_hi = float(finite.max()) + endpoint_margin
    else:
        ep_lo, ep_hi = -np.inf, np.inf
    # Clip the endpoint priors into the allowed box so the initial guess is feasible
    # (curve_fit requires lb <= p0 <= ub for a bounded solve).
    p1 = float(np.clip(logS1_prior, ep_lo, ep_hi))
    p2 = float(np.clip(logS2_prior, ep_lo, ep_hi))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            if degree >= 2:
                p0 = [p1, p2, 0.0, 0.0, 0.0]
                bounds = (
                    [ep_lo, ep_lo, -j_bound, -j_bound, -j_bound],
                    [ep_hi, ep_hi, j_bound, j_bound, j_bound],
                )
                popt, _ = curve_fit(
                    ja_logS, fractions, logS_values, p0=p0, bounds=bounds, maxfev=maxfev
                )
                return (
                    float(popt[0]),
                    float(popt[1]),
                    float(popt[2]),
                    float(popt[3]),
                    float(popt[4]),
                    True,
                )
            p0 = [p1, p2, 0.0, 0.0]
            bounds = (
                [ep_lo, ep_lo, -j_bound, -j_bound],
                [ep_hi, ep_hi, j_bound, j_bound],
            )
            popt, _ = curve_fit(
                _ja_logS_4param,
                fractions,
                logS_values,
                p0=p0,
                bounds=bounds,
                maxfev=maxfev,
            )
        return (
            float(popt[0]),
            float(popt[1]),
            float(popt[2]),
            float(popt[3]),
            0.0,
            True,
        )
    except Exception:
        return p1, p2, 0.0, 0.0, 0.0, False


def is_concave_down(J0: float, J1: float, factor: float = CONCAVE_FACTOR) -> bool:
    """Return True if the fitted curve is "concave down" (``J0 >= factor*|J1|``)."""
    if J0 is None or J1 is None or np.isnan(J0) or np.isnan(J1):
        return False
    return bool(J0 >= factor * abs(J1))


def curve_above_lower_endpoint(
    f1: np.ndarray,
    logS: np.ndarray,
    tolerance: float = SHAPE_ENDPOINT_TOLERANCE,
    pure_tolerance: float = PURE_ENDPOINT_TOLERANCE,
) -> bool:
    """Shape criterion: every intermediate point stays at/above the lower endpoint.

    A fit-free alternative to :func:`is_concave_down`. The endpoints are the
    *true* pure-solvent measurements -- points at ``f1 == 1`` and ``f1 == 0``
    (within ``pure_tolerance``), not merely the extreme available compositions. A
    curve is "kept" when every *interior* composition (every point that is not a
    pure solvent) has ``logS >= min(pure_endpoint_logS) - tolerance``, where the
    minimum is taken over whichever pure endpoints are actually measured. Curves
    with no measured pure solvent have no endpoint anchor and trivially pass (there
    is nothing to compare against); curves with no interior point also trivially
    pass (nothing that could dip below).

    Parameters
    ----------
    f1 : np.ndarray
        Mole fraction of the first (canonical) solvent, one per distinct point.
    logS : np.ndarray
        Measured ``log10(mol/L)`` aligned with ``f1``.
    tolerance : float, optional
        Slack (log10 units) below the lower endpoint an interior point may fall
        and still count as "above" (absorbs measurement noise).
    pure_tolerance : float, optional
        Numeric slack for treating ``f1`` as exactly 0 or 1 (a true pure solvent).

    Returns
    -------
    bool
        True if the curve is kept by the shape criterion.
    """
    f1 = np.asarray(f1, dtype=float)
    logS = np.asarray(logS, dtype=float)
    if f1.size < 2:
        return True
    is_pure1 = np.abs(f1 - 1.0) <= pure_tolerance
    is_pure0 = np.abs(f1 - 0.0) <= pure_tolerance
    endpoint_logS = logS[is_pure1 | is_pure0]
    # No measured pure solvent -> no endpoint anchor; nothing to test against.
    if endpoint_logS.size == 0:
        return True
    lower_endpoint = float(np.min(endpoint_logS))
    interior = ~(is_pure1 | is_pure0)
    if not interior.any():
        return True
    return bool(np.all(logS[interior] >= lower_endpoint - tolerance))


def curve_above_pure_solubilities(
    f1: np.ndarray,
    logS: np.ndarray,
    logS1: float | None = None,
    logS2: float | None = None,
    tolerance: float = SHAPE_FILTER_TOLERANCE,
    pure_tolerance: float = PURE_ENDPOINT_TOLERANCE,
) -> bool:
    """Shape criterion: every intermediate point stays at/above the lower pure solubility.

    Filters out curves where binary intermediate solubility falls below either of the pure
    solubilities (allowing ``tolerance`` log10 units of margin for measurement noise).

    Parameters
    ----------
    f1 : np.ndarray
        Composition fraction of the first (canonical) solvent.
    logS : np.ndarray
        Measured log-solubility (log10 mol/L) aligned with ``f1``.
    logS1, logS2 : float, optional
        Pure-solvent solubilities in solvent 1 and solvent 2 (measured or fitted).
    tolerance : float, optional
        Slack (log10 units) below the lower pure solubility an interior point may fall.
    pure_tolerance : float, optional
        Tolerance for identifying pure endpoints (f1 near 0 or 1).
    """
    f1 = np.asarray(f1, dtype=float)
    logS = np.asarray(logS, dtype=float)
    if f1.size == 0:
        return True

    interior = (f1 > pure_tolerance) & (f1 < 1.0 - pure_tolerance)
    if not interior.any():
        return True

    endpoints = []
    if logS1 is not None and np.isfinite(logS1):
        endpoints.append(float(logS1))
    if logS2 is not None and np.isfinite(logS2):
        endpoints.append(float(logS2))

    if not endpoints:
        is_pure1 = np.abs(f1 - 1.0) <= pure_tolerance
        is_pure0 = np.abs(f1 - 0.0) <= pure_tolerance
        pure_pts = logS[is_pure1 | is_pure0]
        if pure_pts.size > 0:
            endpoints = pure_pts.tolist()

    if not endpoints:
        return True

    lower_endpoint = min(endpoints)
    return bool(np.all(logS[interior] >= lower_endpoint - tolerance))


def curve_composition_reversed(
    f1: np.ndarray,
    logS: np.ndarray,
    endpoint_gap: float | None = None,
    slope_tolerance: float = REVERSAL_SLOPE_TOLERANCE,
    gap_min: float = REVERSAL_ENDPOINT_GAP_MIN,
    pure_tolerance: float = PURE_ENDPOINT_TOLERANCE,
) -> bool:
    """Detect a curve whose composition axis is reversed vs its solubility values.

    A small fraction of source binary curves report mole fractions that run
    *opposite* to the actual composition, so the measured solubility trends the wrong
    way across the mixture (a physically impossible plunge-then-rebound toward the
    poorer solvent). This flags them fit-free by comparing two signs:

    - the **endpoint gap** ``logS(f1==1) - logS(f1==0)`` -- the direction solubility
      *should* move from the ``f1==0`` solvent to the ``f1==1`` solvent, and
    - the **interior slope** -- the sign of a least-squares fit of ``logS`` on ``f1``
      over the interior (non-pure) points.

    A curve is "reversed" when these two disagree in sign *and* both exceed their
    magnitude floors, so near-flat curves (``|slope| < slope_tolerance``) and
    near-equal endpoints (``|gap| < gap_min``) are never flagged -- they cannot be
    meaningfully reversed. By default the endpoint gap is taken from the curve's own
    extreme-composition points; pass ``endpoint_gap`` to use a more reliable external
    anchor (e.g. the solute's measured single-solvent endpoints).

    Parameters
    ----------
    f1 : np.ndarray
        Mole fraction of the first (canonical) solvent, one per distinct point.
    logS : np.ndarray
        Measured ``log10(mol/L)`` aligned with ``f1``.
    endpoint_gap : float, optional
        Pre-computed ``logS(f1==1) - logS(f1==0)``. When ``None`` (default) the gap is
        estimated from the curve's own extreme points.
    slope_tolerance : float, optional
        Minimum ``|interior slope|`` (log10 units per unit f1) required to flag.
    gap_min : float, optional
        Minimum ``|endpoint_gap|`` (log10 units) required to flag.
    pure_tolerance : float, optional
        Numeric slack for treating ``f1`` as exactly 0 or 1 (a true pure solvent).

    Returns
    -------
    bool
        True if the curve's composition axis looks reversed.
    """
    f1 = np.asarray(f1, dtype=float)
    logS = np.asarray(logS, dtype=float)
    if f1.size < 2:
        return False

    is_pure1 = np.abs(f1 - 1.0) <= pure_tolerance
    is_pure0 = np.abs(f1 - 0.0) <= pure_tolerance

    # Endpoint gap: prefer the external anchor, else the curve's own extremes.
    if endpoint_gap is None:
        gap = float(logS[np.argmax(f1)] - logS[np.argmin(f1)])
    else:
        gap = float(endpoint_gap)
    if not np.isfinite(gap) or abs(gap) < gap_min:
        return False

    # Interior slope: least-squares fit over the non-pure points (need >= 2).
    interior = ~(is_pure1 | is_pure0)
    if interior.sum() < 2:
        return False
    fi, li = f1[interior], logS[interior]
    if np.ptp(fi) <= 0:  # no composition spread to define a slope
        return False
    slope = float(np.polyfit(fi, li, 1)[0])
    if not np.isfinite(slope) or abs(slope) < slope_tolerance:
        return False

    # Reversed iff the interior trend runs opposite to the endpoint gap.
    return (slope > 0) != (gap > 0)


def _to_logS(concentration: np.ndarray) -> np.ndarray:
    """Convert mol/L concentration to log10 solubility with a detection floor."""
    return np.log10(
        np.clip(np.asarray(concentration, dtype=float), LOG_CONCENTRATION_CUTOFF, None)
    )


def canonical_f1(
    group: pd.DataFrame,
    solvent_system: object,
    solvent_smiles_columns: tuple[str, str] = SOLVENT_SMILES_COLUMNS,
    fraction_columns: tuple[str, str] = FRACTION_COLUMNS,
    mole_fraction_columns: tuple[str, str] | None = None,
) -> np.ndarray:
    """Fraction of the first (alphabetically-sorted) solvent in the system.

    Remaps the fraction onto a consistent axis so ``f1`` always refers to the
    same solvent for a given ``solvent_system``. Defaults to ``FRACTION_COLUMNS``
    (e.g. volume fraction), falling back to ``mole_fraction_columns`` if needed.
    Canonical coordinates are rounded to 12 decimal places before replicate
    aggregation, removing floating-point orientation/conversion jitter without
    changing the publication match tolerance or merging resolved compositions.
    """
    components = (
        eval(solvent_system) if isinstance(solvent_system, str) else solvent_system
    )
    first_solvent = sorted(components)[0]
    cols = (
        mole_fraction_columns if mole_fraction_columns is not None else fraction_columns
    )
    f1_col = cols[0]
    if f1_col not in group.columns and "mole_fraction_1" in group.columns:
        f1_col = "mole_fraction_1"
    f1_val = group[f1_col].to_numpy(dtype=float)
    return np.round(
        np.where(
            group[solvent_smiles_columns[0]].to_numpy() == first_solvent,
            f1_val,
            1.0 - f1_val,
        ),
        decimals=12,
    )


def curve_solvents(
    solvent_system: object,
) -> tuple[str, str]:
    """The (first_sorted, second) solvent SMILES for a curve's f1 axis.

    ``f1`` (from :func:`canonical_f1`) is the mole fraction of the
    alphabetically-first solvent, so any per-point row rebuilt for a curve must
    place this ``first`` solvent in ``solvent_smiles_1``. Collapses the
    ``sorted(components)[0]`` logic duplicated across the scripts.
    """
    components = (
        eval(solvent_system) if isinstance(solvent_system, str) else solvent_system
    )
    first_solvent = sorted(components)[0]
    second_solvent = [c for c in components if c != first_solvent][0]
    return first_solvent, second_solvent


def extract_binary_curves(
    df: pd.DataFrame,
    solute_column: str = SOLUTE_COLUMN,
    solvent_system_column: str = SOLVENT_SYSTEM_COLUMN,
    solvent_smiles_columns: tuple[str, str] = SOLVENT_SMILES_COLUMNS,
    fraction_columns: tuple[str, str] = FRACTION_COLUMNS,
    mole_fraction_columns: tuple[str, str] | None = None,
    concentration_column: str = CONCENTRATION_COLUMN,
    min_points: int = MIN_CURVE_POINTS,
    temperature_column: str = TEMPERATURE_COLUMN,
    temperature_bin_k: float = TEMPERATURE_BIN_K,
) -> dict[tuple, dict]:
    """Extract canonicalized experimental curves per binary isotherm.

    A curve is one ``(solute, solvent_system, temperature_bin)`` group of binary
    rows -- the JA model is isothermal, so measurements at different temperature
    bins form separate curves. Returns a mapping
    ``(solute, solvent_system, temperature_K) -> {"f1", "logS", "temperature_K"}``
    where ``f1`` is the fraction of the first sorted solvent, ``logS`` the
    measured ``log10(mol/L)`` (duplicate compositions collapsed by median), and
    ``temperature_K`` the bin center. Curves with fewer than ``min_points``
    distinct compositions (within the isotherm) are omitted.
    """
    df = df.copy()
    df["_tbin"] = temperature_bin(df[temperature_column], bin_k=temperature_bin_k)

    curves: dict[tuple, dict] = {}
    grouped = df.groupby([solute_column, solvent_system_column, "_tbin"], sort=False)
    for (solute, system, tbin), group in grouped:
        components = eval(system) if isinstance(system, str) else system
        if not isinstance(components, tuple) or len(components) != 2:
            continue
        f1 = canonical_f1(
            group,
            system,
            solvent_smiles_columns,
            fraction_columns=fraction_columns,
            mole_fraction_columns=mole_fraction_columns,
        )
        mf1 = (
            canonical_f1(
                group,
                system,
                solvent_smiles_columns,
                fraction_columns=MOLE_FRACTION_COLUMNS,
            )
            if "mole_fraction_1" in group.columns
            else f1
        )
        logS = _to_logS(group[concentration_column].to_numpy())
        curve = (
            pd.DataFrame({"f1": f1, "mf1": mf1, "logS": logS})
            .dropna(subset=["logS"])
            .groupby("f1", as_index=False)
            .agg({"logS": "median", "mf1": "median"})
            .sort_values("f1")
        )
        if len(curve) < min_points:
            continue
        curves[(solute, system, float(tbin))] = {
            "f1": curve["f1"].to_numpy(),
            "mf1": curve["mf1"].to_numpy(),
            "logS": curve["logS"].to_numpy(),
            "temperature_K": float(tbin),
        }
    return curves


def fit_ja_per_system(
    df: pd.DataFrame,
    solute_column: str = SOLUTE_COLUMN,
    solvent_system_column: str = SOLVENT_SYSTEM_COLUMN,
    solvent_smiles_columns: tuple[str, str] = SOLVENT_SMILES_COLUMNS,
    fraction_columns: tuple[str, str] = FRACTION_COLUMNS,
    mole_fraction_columns: tuple[str, str] | None = None,
    concentration_column: str = CONCENTRATION_COLUMN,
    min_points: int = MIN_CURVE_POINTS,
    concave_factor: float = CONCAVE_FACTOR,
    shape_tolerance: float = SHAPE_FILTER_TOLERANCE,
    log_funnel: bool = True,
    temperature_column: str = TEMPERATURE_COLUMN,
    temperature_bin_k: float = TEMPERATURE_BIN_K,
    degree: int = 1,
    j_bound: float = J_FIT_BOUND,
    pure_endpoints: dict[tuple[str, str, float], float] | None = None,
) -> pd.DataFrame:
    """Fit the JA model to every binary-solvent isotherm in a benchmark-format frame.

    A curve is a unique ``(solute, solvent_system, temperature_bin)`` group of
    binary-solvent rows -- the JA model is isothermal, so the same system measured
    at different temperature bins is fit as separate curves. The fraction axis
    is canonicalized so ``f1`` is always the fraction of the first
    (alphabetically-sorted) solvent in ``solvent_system``, regardless of which
    ``solvent_smiles_*`` column it landed in.

    Parameters
    ----------
    df : pd.DataFrame
        Benchmark-format frame (see :mod:`msol.preprocess`).
    min_points : int, optional
        Minimum distinct measurements required to fit a curve.
    concave_factor : float, optional
        Legacy ``factor`` for :func:`is_concave_down`.
    shape_tolerance : float, optional
        Tolerance (log10 units) for filtering out curves where binary solubility
        falls below either of the pure-solvent solubilities.
    log_funnel : bool, optional
        Emit a data-preparation funnel summary at INFO level.
    j_bound : float, optional
        Symmetric magnitude cap on the fitted interaction terms, forwarded to
        :func:`fit_ja_curve`. ``inf`` (the default) leaves them unbounded.
    pure_endpoints : dict[tuple[str, str, float], float] | None, optional
        Measured pure-solvent log-solubilities keyed ``(solute, solvent,
        tbin)`` (the :func:`msol.pipeline.load_pure_endpoints`/
        ``load_measured_endpoints`` map). ``df`` only carries binary-mixture
        rows (single-solvent rows have already been dropped upstream, e.g. by
        ``msol.pipeline.load_binary_fold``), so without this the fitted
        ``logS1``/``logS2`` endpoints are pure curve-fit extrapolations from
        the nearest mixture points, not real measurements. When given, each
        curve's own measured endpoint(s) -- ``(f1=1, logS)`` for the first
        (alphabetically-sorted) solvent and ``(f1=0, logS)`` for the second,
        whichever have a matching measurement at this curve's isotherm -- are
        appended to its fit data (and preferred as the ``logS1``/``logS2``
        initial-guess priors) before ``curve_fit`` runs, anchoring the
        endpoints to ground truth wherever available. A missing measurement on
        either side falls back to the prior (unanchored) extrapolating
        behavior for that side only. Does not affect ``ja_n_points``/the
        ``min_points`` gate, which stay based on the binary curve alone, so
        anchors improve already-fittable curves' fits rather than rescuing
        curves that don't have enough binary measurements of their own.

    Returns
    -------
    pd.DataFrame
        One row per fitted binary curve with columns:
        ``[solute_column, solvent_system_column, ja_logS1_fit, ja_logS2_fit,
        ja_J0, ja_J1, ja_fit_success, ja_concave, ja_clean, ja_n_points]``.
        Only curves with enough points are included (fit-failed curves are kept
        with ``ja_fit_success=False`` and ``ja_concave=False``).
    """

    # Binary rows only: solvent_system with exactly two components.
    def _n_components(system: object) -> int:
        if isinstance(system, tuple):
            return len(system)
        # solvent_system is stored as its tuple repr string, e.g. "('A', 'B')".
        try:
            return len(eval(system)) if isinstance(system, str) else 0
        except Exception:
            return 0

    funnel = {
        "total_curves": 0,
        "skipped_too_few_points": 0,
        "skipped_fit_fail": 0,
        "clean": 0,
        "dirty": 0,
    }

    df = df.copy()
    df["_tbin"] = temperature_bin(df[temperature_column], bin_k=temperature_bin_k)

    records = []
    grouped = df.groupby([solute_column, solvent_system_column, "_tbin"], sort=False)
    for (solute, system, tbin), group in grouped:
        if _n_components(system) != 2:
            continue
        funnel["total_curves"] += 1

        # Canonicalize the fraction axis: f1 = fraction of the first sorted solvent.
        components = eval(system) if isinstance(system, str) else system
        first_solvent = sorted(components)[0]
        f1 = canonical_f1(
            group,
            system,
            solvent_smiles_columns,
            fraction_columns=fraction_columns,
            mole_fraction_columns=mole_fraction_columns,
        )
        logS = _to_logS(group[concentration_column].to_numpy())

        # Collapse duplicate compositions by median, dropping missing measurements.
        curve = (
            pd.DataFrame({"f1": f1, "logS": logS})
            .dropna(subset=["logS"])
            .groupby("f1", as_index=False)["logS"]
            .median()
            .sort_values("f1")
        )
        n_points = len(curve)
        if n_points < min_points:
            funnel["skipped_too_few_points"] += 1
            continue

        f1_vals = curve["f1"].to_numpy()
        logS_vals = curve["logS"].to_numpy()

        # Anchor to the real measured pure-solvent endpoints when available
        # (see the ``pure_endpoints`` docstring above): append (f1=1,
        # first_solvent's measurement) / (f1=0, second_solvent's measurement)
        # to the fit data whichever side has one, so curve_fit sees ground
        # truth at the endpoints instead of extrapolating from the nearest
        # mixture points alone. n_points/the min_points gate above is
        # deliberately computed before this, on the binary curve alone.
        second_solvent = [c for c in components if c != first_solvent][0]
        logS1_meas = (
            pure_endpoints.get((solute, first_solvent, tbin))
            if pure_endpoints
            else None
        )
        logS2_meas = (
            pure_endpoints.get((solute, second_solvent, tbin))
            if pure_endpoints
            else None
        )
        if logS1_meas is not None:
            f1_vals = np.append(f1_vals, 1.0)
            logS_vals = np.append(logS_vals, logS1_meas)
        if logS2_meas is not None:
            f1_vals = np.append(f1_vals, 0.0)
            logS_vals = np.append(logS_vals, logS2_meas)

        # Endpoint priors: the real measurement when anchored, else the
        # nearest measured point to f1=1 and f1=0.
        logS1_prior = (
            logS1_meas if logS1_meas is not None else logS_vals[np.argmax(f1_vals)]
        )
        logS2_prior = (
            logS2_meas if logS2_meas is not None else logS_vals[np.argmin(f1_vals)]
        )

        logS1_fit, logS2_fit, J0, J1, J2, success = fit_ja_curve(
            f1_vals, logS_vals, logS1_prior, logS2_prior, degree=degree, j_bound=j_bound
        )
        if not success:
            funnel["skipped_fit_fail"] += 1

        # The clean gate filters out any curve where binary solubility falls below either
        # of the pure solubilities (within tolerance margin for experimental noise).
        logS1_ref = logS1_meas if logS1_meas is not None else logS1_fit
        logS2_ref = logS2_meas if logS2_meas is not None else logS2_fit
        clean = success and curve_above_pure_solubilities(
            curve["f1"].to_numpy(),
            curve["logS"].to_numpy(),
            logS1_ref,
            logS2_ref,
            tolerance=shape_tolerance,
        )
        if clean:
            funnel["clean"] += 1
        elif success:
            funnel["dirty"] += 1

        records.append(
            {
                solute_column: solute,
                solvent_system_column: system,
                temperature_column: float(tbin),
                "ja_logS1_fit": logS1_fit,
                "ja_logS2_fit": logS2_fit,
                "ja_J0": J0,
                "ja_J1": J1,
                "ja_J2": J2,
                "ja_fit_success": success,
                "ja_concave": clean,
                "ja_clean": clean,
                "ja_n_points": n_points,
            }
        )

    if log_funnel:
        logger.info("--- JOUYBAN-ACREE FIT FUNNEL (per binary curve) ---")
        logger.info("  Total binary curves:        %5d", funnel["total_curves"])
        logger.info(
            "  - Skipped (< %d points):     %5d",
            min_points,
            funnel["skipped_too_few_points"],
        )
        logger.info("  - Fit failed:               %5d", funnel["skipped_fit_fail"])
        logger.info("  Clean (>= pure solubilities):%5d", funnel["clean"])
        logger.info("  Dirty (sub-pure) curves:    %5d", funnel["dirty"])

    columns = [
        solute_column,
        solvent_system_column,
        temperature_column,
        "ja_logS1_fit",
        "ja_logS2_fit",
        "ja_J0",
        "ja_J1",
        "ja_J2",
        "ja_fit_success",
        "ja_concave",
        "ja_clean",
        "ja_n_points",
    ]
    if not records:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame.from_records(records)[columns]


def tag_binary_curves_by_shape(
    df: pd.DataFrame,
    solute_column: str = SOLUTE_COLUMN,
    solvent_system_column: str = SOLVENT_SYSTEM_COLUMN,
    solvent_smiles_columns: tuple[str, str] = SOLVENT_SMILES_COLUMNS,
    mole_fraction_columns: tuple[str, str] = MOLE_FRACTION_COLUMNS,
    concentration_column: str = CONCENTRATION_COLUMN,
    tolerance: float = SHAPE_ENDPOINT_TOLERANCE,
    temperature_column: str = TEMPERATURE_COLUMN,
    temperature_bin_k: float = TEMPERATURE_BIN_K,
) -> pd.DataFrame:
    """Tag every binary isotherm with the fit-free shape criterion (no fit, no min-pts).

    A curve is a unique ``(solute, solvent_system, temperature_bin)`` group of
    binary-solvent rows, canonicalized so ``f1`` is the mole fraction of the first
    sorted solvent (as in :func:`fit_ja_per_system`). Unlike the JA fit, this
    applies **no minimum-points requirement** and does no curve fitting: it just
    checks whether every intermediate-composition point stays at/above the lower
    pure-solvent endpoint (:func:`curve_above_lower_endpoint`).

    Returns
    -------
    pd.DataFrame
        One row per binary isotherm: ``[solute_column, solvent_system_column,
        temperature_K, shape_kept, ja_n_points]``.
    """
    mf1_col = mole_fraction_columns[0]
    s1_col = solvent_smiles_columns[0]

    def _n_components(system: object) -> int:
        if isinstance(system, tuple):
            return len(system)
        try:
            return len(eval(system)) if isinstance(system, str) else 0
        except Exception:
            return 0

    df = df.copy()
    df["_tbin"] = temperature_bin(df[temperature_column], bin_k=temperature_bin_k)

    records = []
    grouped = df.groupby([solute_column, solvent_system_column, "_tbin"], sort=False)
    for (solute, system, tbin), group in grouped:
        if _n_components(system) != 2:
            continue
        components = eval(system) if isinstance(system, str) else system
        first_solvent = sorted(components)[0]
        f1 = np.where(
            group[s1_col].to_numpy() == first_solvent,
            group[mf1_col].to_numpy(dtype=float),
            1.0 - group[mf1_col].to_numpy(dtype=float),
        )
        logS = _to_logS(group[concentration_column].to_numpy())
        curve = (
            pd.DataFrame({"f1": f1, "logS": logS})
            .dropna(subset=["logS"])
            .groupby("f1", as_index=False)["logS"]
            .median()
            .sort_values("f1")
        )
        kept = curve_above_lower_endpoint(
            curve["f1"].to_numpy(), curve["logS"].to_numpy(), tolerance=tolerance
        )
        records.append(
            {
                solute_column: solute,
                solvent_system_column: system,
                temperature_column: float(tbin),
                "shape_kept": bool(kept),
                "ja_n_points": len(curve),
            }
        )
    columns = [
        solute_column,
        solvent_system_column,
        temperature_column,
        "shape_kept",
        "ja_n_points",
    ]
    if not records:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame.from_records(records)[columns]


def tag_binary_curves_by_reversal(
    df: pd.DataFrame,
    solute_column: str = SOLUTE_COLUMN,
    solvent_system_column: str = SOLVENT_SYSTEM_COLUMN,
    solvent_smiles_columns: tuple[str, str] = SOLVENT_SMILES_COLUMNS,
    mole_fraction_columns: tuple[str, str] = MOLE_FRACTION_COLUMNS,
    concentration_column: str = CONCENTRATION_COLUMN,
    slope_tolerance: float = REVERSAL_SLOPE_TOLERANCE,
    gap_min: float = REVERSAL_ENDPOINT_GAP_MIN,
    temperature_column: str = TEMPERATURE_COLUMN,
    temperature_bin_k: float = TEMPERATURE_BIN_K,
) -> pd.DataFrame:
    """Tag every binary isotherm with the composition-reversal criterion (fit-free).

    A curve is a unique ``(solute, solvent_system, temperature_bin)`` group of
    binary-solvent rows, canonicalized so ``f1`` is the mole fraction of the first
    sorted solvent (as in :func:`tag_binary_curves_by_shape`). Each curve is checked
    by :func:`curve_composition_reversed`: its interior ``logS``-vs-``f1`` slope must
    run opposite to its pure-endpoint gap.

    The endpoint gap prefers the solute's measured **single-solvent** rows at the same
    temperature bin -- the true pure endpoints for the two component solvents (the same
    cross-source anchors the reversal audit used) -- and falls back to the curve's own
    extreme-composition points when a pure measurement is absent.

    Returns
    -------
    pd.DataFrame
        One row per binary isotherm: ``[solute_column, solvent_system_column,
        temperature_K, reversed_curve, ja_n_points]``.
    """
    mf1_col = mole_fraction_columns[0]
    s1_col = solvent_smiles_columns[0]

    def _n_components(system: object) -> int:
        if isinstance(system, tuple):
            return len(system)
        try:
            return len(eval(system)) if isinstance(system, str) else 0
        except Exception:
            return 0

    df = df.copy()
    df["_tbin"] = temperature_bin(df[temperature_column], bin_k=temperature_bin_k)

    # Pure-solvent endpoint anchors: median logS of every single-solvent measurement,
    # keyed by (solute, tbin, solvent). These are the true pure endpoints used to
    # decide which way solubility should trend across a binary curve.
    pure_lookup: dict[tuple, float] = {}
    pure_mask = df[solvent_system_column].map(_n_components) == 1
    if pure_mask.any():
        pure = df[pure_mask].copy()
        pure["_logS"] = _to_logS(pure[concentration_column].to_numpy())
        pure = pure.dropna(subset=["_logS"])
        grouped_pure = pure.groupby([solute_column, "_tbin", s1_col], sort=False)[
            "_logS"
        ].median()
        pure_lookup = {key: float(val) for key, val in grouped_pure.items()}

    records = []
    grouped = df.groupby([solute_column, solvent_system_column, "_tbin"], sort=False)
    for (solute, system, tbin), group in grouped:
        if _n_components(system) != 2:
            continue
        components = eval(system) if isinstance(system, str) else system
        first_solvent = sorted(components)[0]
        second_solvent = [c for c in components if c != first_solvent][0]
        f1 = np.where(
            group[s1_col].to_numpy() == first_solvent,
            group[mf1_col].to_numpy(dtype=float),
            1.0 - group[mf1_col].to_numpy(dtype=float),
        )
        logS = _to_logS(group[concentration_column].to_numpy())
        curve = (
            pd.DataFrame({"f1": f1, "logS": logS})
            .dropna(subset=["logS"])
            .groupby("f1", as_index=False)["logS"]
            .median()
            .sort_values("f1")
        )

        # Endpoint gap from external pure-solvent anchors (f1==1 side is first_solvent,
        # f1==0 side is second_solvent); None falls back to the curve's own extremes.
        logS_first = pure_lookup.get((solute, tbin, first_solvent))
        logS_second = pure_lookup.get((solute, tbin, second_solvent))
        endpoint_gap = (
            logS_first - logS_second
            if logS_first is not None and logS_second is not None
            else None
        )

        reversed_curve = curve_composition_reversed(
            curve["f1"].to_numpy(),
            curve["logS"].to_numpy(),
            endpoint_gap=endpoint_gap,
            slope_tolerance=slope_tolerance,
            gap_min=gap_min,
        )
        records.append(
            {
                solute_column: solute,
                solvent_system_column: system,
                temperature_column: float(tbin),
                "reversed_curve": bool(reversed_curve),
                "ja_n_points": len(curve),
            }
        )
    columns = [
        solute_column,
        solvent_system_column,
        temperature_column,
        "reversed_curve",
        "ja_n_points",
    ]
    if not records:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame.from_records(records)[columns]


def build_curve_table(
    binary: pd.DataFrame,
    ja_fits: pd.DataFrame,
    solute_column: str = SOLUTE_COLUMN,
    solvent_system_column: str = SOLVENT_SYSTEM_COLUMN,
    solvent_smiles_columns: tuple[str, str] = SOLVENT_SMILES_COLUMNS,
    fraction_columns: tuple[str, str] = FRACTION_COLUMNS,
    mole_fraction_columns: tuple[str, str] | None = None,
    concentration_column: str = CONCENTRATION_COLUMN,
    temperature_column: str = TEMPERATURE_COLUMN,
    temperature_bin_k: float = TEMPERATURE_BIN_K,
) -> pd.DataFrame:
    """One row per fitted binary isotherm: J targets, endpoints, and curve points.

    Merges the per-isotherm JA fits (from :func:`fit_ja_per_system`) with the
    canonicalized experimental curves (from :func:`extract_binary_curves`) into a
    single table used by the J-parameter experiments. A curve is keyed by
    ``(solute, solvent_system, temperature_bin)``; each row carries the fitted
    interaction parameters ``J0``/``J1``, the fitted pure-solvent endpoints
    ``logS1_fit``/``logS2_fit``, the ``ja_concave`` clean flag, the isotherm
    ``temperature_K`` (bin center), a representative pair of solvent SMILES, and the
    aligned experimental ``f1``/``logS`` arrays.
    """
    s1_col, s2_col = solvent_smiles_columns

    curves = extract_binary_curves(
        binary,
        solute_column=solute_column,
        solvent_system_column=solvent_system_column,
        solvent_smiles_columns=solvent_smiles_columns,
        fraction_columns=fraction_columns,
        mole_fraction_columns=mole_fraction_columns,
        concentration_column=concentration_column,
        temperature_column=temperature_column,
        temperature_bin_k=temperature_bin_k,
    )

    # Representative solvent SMILES per (solute, system): take the first row. The
    # SMILES don't vary with temperature, so keying on (solute, system) is enough;
    # the merge broadcasts them across a system's isotherms.
    rep = (
        binary.groupby([solute_column, solvent_system_column], sort=False)[
            list(solvent_smiles_columns)
        ]
        .first()
        .reset_index()
    )

    fits = ja_fits[ja_fits["ja_fit_success"]].merge(
        rep, on=[solute_column, solvent_system_column], how="inner"
    )

    records = []
    for _, row in fits.iterrows():
        tbin = float(row[temperature_column])
        key = (row[solute_column], row[solvent_system_column], tbin)
        if key not in curves:
            continue
        records.append(
            {
                solute_column: row[solute_column],
                solvent_system_column: row[solvent_system_column],
                temperature_column: tbin,
                s1_col: row[s1_col],
                s2_col: row[s2_col],
                "J0": row["ja_J0"],
                "J1": row["ja_J1"],
                "J2": row.get("ja_J2", 0.0),
                "logS1_fit": row["ja_logS1_fit"],
                "logS2_fit": row["ja_logS2_fit"],
                "ja_concave": bool(row["ja_concave"]),
                "f1": curves[key]["f1"],
                "mf1": curves[key].get("mf1", curves[key]["f1"]),
                "logS": curves[key]["logS"],
            }
        )
    table = pd.DataFrame.from_records(records)
    logger.info(
        "Built %d fitted binary curves (%d concave/clean).",
        len(table),
        int(table["ja_concave"].sum()) if len(table) else 0,
    )
    return table
