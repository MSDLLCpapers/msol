"""Scoring helpers shared by the Jouyban-Acree experiments.

Kept in the package (not a script) so ``MSol`` and every driver score curves
identically. ``synergy_label`` flags a curve as synergistic when its interior
composition peaks above the stronger pure-solvent endpoint (by a tolerance);
``compute_metrics`` pools per-point log-solubility predictions into Spearman /
log RMSE / synergy balanced accuracy.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import spearmanr
from sklearn.metrics import (
    balanced_accuracy_score,
    mean_squared_error,
    r2_score,
)

from msol.constants import PURE_ENDPOINT_TOLERANCE, SYNERGY_TOLERANCE


def synergy_label(f1: np.ndarray, logS: np.ndarray) -> int | None:
    """Label a curve synergistic if it peaks above its stronger pure endpoint.

    A curve is synergistic (``1``) when its sampled interior maximum is
    strictly greater than the stronger sampled composition extreme plus
    :data:`SYNERGY_TOLERANCE` (0.06 log10 units). This is not a universal
    claim that the supplied extremes are measured pure-solvent endpoints.
    Points within :data:`PURE_ENDPOINT_TOLERANCE` of ``min(f1)`` or
    ``max(f1)`` define the extremes; all other sampled points are interior.
    Publication scoring supplies held-out observations only, separately
    for each isotherm, rather than substituting dense-grid truth.

    Returns None when unlabelable (too few points, narrow composition range, a flat
    curve, or no interior point between the two endpoints).
    """
    f1 = np.asarray(f1, dtype=float)
    logS = np.asarray(logS, dtype=float)
    if len(f1) < 3 or (f1.max() - f1.min()) < 0.3:
        return None
    if (logS.max() - logS.min()) <= 0:
        return None
    lo, hi = f1.min(), f1.max()
    is_endpoint = (f1 <= lo + PURE_ENDPOINT_TOLERANCE) | (
        f1 >= hi - PURE_ENDPOINT_TOLERANCE
    )
    interior = ~is_endpoint
    # Need an interior point between the two near-pure endpoints to compare.
    if not interior.any():
        return None
    upper_endpoint = float(logS[is_endpoint].max())
    peak_interior = float(logS[interior].max())
    return int(peak_interior > upper_endpoint + SYNERGY_TOLERANCE)


def synergy_magnitude(f1: np.ndarray, logS: np.ndarray) -> float | None:
    """Signed synergy magnitude: peak interior log-solubility minus the better endpoint.

    Same endpoint/interior split and unlabelable conditions as :func:`synergy_label`
    (which is just this quantity thresholded at :data:`SYNERGY_TOLERANCE`), returned
    as a continuous log10 value instead of a 0/1 label -- positive means mixing beat
    the stronger pure solvent by that many log10 units (negative/near-zero means no
    synergy). Returns ``None`` under the same conditions ``synergy_label`` does.
    """
    f1 = np.asarray(f1, dtype=float)
    logS = np.asarray(logS, dtype=float)
    if len(f1) < 3 or (f1.max() - f1.min()) < 0.3:
        return None
    if (logS.max() - logS.min()) <= 0:
        return None
    lo, hi = f1.min(), f1.max()
    is_endpoint = (f1 <= lo + PURE_ENDPOINT_TOLERANCE) | (
        f1 >= hi - PURE_ENDPOINT_TOLERANCE
    )
    interior = ~is_endpoint
    if not interior.any():
        return None
    upper_endpoint = float(logS[is_endpoint].max())
    peak_interior = float(logS[interior].max())
    return peak_interior - upper_endpoint


def per_isotherm_synergy_labels(
    rows: pd.DataFrame,
) -> tuple[list[int | None], list[int | None]]:
    """Label sampled curves independently at each non-null model isotherm.

    Query filtering belongs to the caller; no endpoint substitution, rebinning,
    or deduplication occurs here. Null temperatures retain point scores but do
    not contribute a synergy label.
    """
    required = {
        "solute_smiles",
        "solvent_system",
        "temperature_K",
        "f1",
        "logS_true",
        "logS_pred",
    }
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(f"Missing isotherm columns: {sorted(missing)}")
    truth, prediction = [], []
    for _, group in rows.groupby(
        ["solute_smiles", "solvent_system", "temperature_K"], sort=False, dropna=True
    ):
        group = group.sort_values("f1", kind="stable")
        truth.append(
            synergy_label(group.f1.to_numpy(float), group.logS_true.to_numpy(float))
        )
        prediction.append(
            synergy_label(group.f1.to_numpy(float), group.logS_pred.to_numpy(float))
        )
    return truth, prediction


def compute_metrics(
    logS_true: np.ndarray,
    logS_pred: np.ndarray,
    true_labels: list[int | None],
    pred_labels: list[int | None],
) -> dict:
    """Spearman, log RMSE, and synergy balanced accuracy over pooled points."""
    rho, _ = spearmanr(logS_true, logS_pred)
    rmse_log = float(np.sqrt(mean_squared_error(logS_true, logS_pred)))

    # Synergy accuracy over curves labelable in both truth and prediction.
    paired = [
        (t, p)
        for t, p in zip(true_labels, pred_labels)
        if t is not None and p is not None
    ]
    if paired and len({t for t, _ in paired}) >= 2:
        y_true = [t for t, _ in paired]
        y_pred = [p for _, p in paired]
        synergy_acc = float(balanced_accuracy_score(y_true, y_pred))
    else:
        synergy_acc = np.nan
    return {
        "spearman": float(rho),
        "rmse_log": rmse_log,
        "synergy_balanced_accuracy": synergy_acc,
        "n_points": len(logS_true),
        "n_labeled_curves": len(paired),
    }


def mean_ci(values: np.ndarray, confidence: float = 0.95) -> tuple[float, float]:
    """Return ``(mean, half-width)`` of a Student-t confidence interval.

    NaNs are dropped first; the half-width is NaN when fewer than two values remain.
    Shared by the CV experiments (comparison bar chart, filter sweep) for error bars.
    """
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    n = len(values)
    mean = float(np.mean(values)) if n else float("nan")
    if n < 2:
        return mean, float("nan")
    sem = stats.sem(values)
    half = sem * stats.t.ppf((1 + confidence) / 2.0, n - 1)
    return mean, float(half)


def median_iqr(values: np.ndarray) -> tuple[float, float, float]:
    """Return ``(median, lower_half, upper_half)`` from the 25th/75th percentiles.

    ``lower_half``/``upper_half`` are the (non-negative) distances from the median
    down to Q1 and up to Q3 respectively, ready to feed straight into
    matplotlib's asymmetric ``yerr=[[lower], [upper]]``. NaNs are dropped first;
    both halves are NaN when fewer than two values remain. A robust alternative
    to :func:`mean_ci` when a handful of outlier folds would otherwise dominate a
    mean (e.g. training-pool blow-ups on unfiltered/"dirty" data).
    """
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    n = len(values)
    median = float(np.median(values)) if n else float("nan")
    if n < 2:
        return median, float("nan"), float("nan")
    q1, q3 = np.percentile(values, [25, 75])
    return median, float(median - q1), float(q3 - median)


def tukey_multiple_comparison(
    values_by_model: dict[str, np.ndarray], higher_is_better: bool = True
) -> pd.DataFrame:
    """Tukey HSD multiple-comparison test across >=2 model groups.

    Runs statsmodels' ``pairwise_tukeyhsd`` on the pooled per-fold/per-seed
    metric values (one independent-samples group per model) -- a single
    family-wise-corrected multiple-comparison test in place of a battery of
    uncorrected pairwise tests (e.g. adjacent-model Wilcoxon). Returns a long
    frame with one row per model group:

    - ``simultaneous_half_width`` -- Tukey's *simultaneous* CI half-width
      around that group's mean (uses the studentized range distribution, so
      any two groups whose simultaneous CIs don't overlap are significantly
      different at the family-wise ``alpha``).
    - ``letters`` -- compact letter display: any two groups sharing a letter
      are NOT significantly different from each other. Letters are assigned
      in order of "best first" -- ``higher_is_better=True`` (default) ranks by
      descending mean (highest = 'a'), ``higher_is_better=False`` ranks by
      ascending mean (lowest = 'a'), for metrics like RMSE where smaller is
      better.

    Groups with fewer than two finite values are dropped before the test.
    Returns an empty (correctly-shaped) frame when fewer than two groups have
    enough data, so callers can treat "no significance available" uniformly.
    """
    from statsmodels.stats.multicomp import pairwise_tukeyhsd

    empty = pd.DataFrame(columns=["model", "simultaneous_half_width", "letters"])
    cleaned = {}
    for model, values in values_by_model.items():
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) >= 2:
            cleaned[model] = arr
    if len(cleaned) < 2:
        return empty

    data = np.concatenate(list(cleaned.values()))
    groups = np.concatenate([np.full(len(v), model) for model, v in cleaned.items()])
    try:
        result = pairwise_tukeyhsd(data, groups)
        result._simultaneous_ci()
    except (ValueError, ZeroDivisionError):
        return empty

    group_names = list(result.groupsunique)
    halfwidths = dict(zip(group_names, result.halfwidths))
    means = dict(zip(group_names, result._multicomp.groupstats.groupmean))
    i_idx, j_idx = result._multicomp.pairindices
    reject_pairs = {
        frozenset((group_names[i], group_names[j]))
        for i, j, rejected in zip(i_idx, j_idx, result.reject)
        if rejected
    }
    ordered = sorted(group_names, key=lambda m: means[m], reverse=higher_is_better)
    letters = _compact_letter_display(ordered, reject_pairs)
    return pd.DataFrame(
        {
            "model": group_names,
            "simultaneous_half_width": [halfwidths[m] for m in group_names],
            "letters": [letters[m] for m in group_names],
        }
    )


def _compact_letter_display(
    ordered_models: list[str], reject_pairs: set[frozenset]
) -> dict[str, str]:
    """Greedy compact-letter-display: shared letter == not significantly different.

    Processes groups in ``ordered_models`` order, adding each group to every
    existing letter-cluster it is compatible with (i.e. not significantly
    different, per ``reject_pairs``, from *every* current member of that
    cluster) before opening a new cluster. Not guaranteed minimal in the
    number of letters, but every letter it assigns is a valid "no significant
    difference" grouping.
    """
    import string

    clusters: list[set[str]] = []
    for model in ordered_models:
        placed = False
        for cluster in clusters:
            if all(frozenset((model, other)) not in reject_pairs for other in cluster):
                cluster.add(model)
                placed = True
        if not placed:
            clusters.append({model})

    letters = string.ascii_lowercase
    result = {model: "" for model in ordered_models}
    for idx, cluster in enumerate(clusters):
        letter = letters[idx] if idx < len(letters) else f"L{idx}"
        for model in cluster:
            result[model] += letter
    return {model: "".join(sorted(result[model])) for model in ordered_models}


def parity_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """R^2 / RMSE / Spearman for a parity plot."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rho, _ = spearmanr(y_true, y_pred)
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "spearman": float(rho),
    }
