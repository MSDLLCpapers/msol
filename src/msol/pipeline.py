"""Data loading, endpoint population, and prediction export for the JA experiments.

Shared plumbing lifted out of the scripts so every entry point uses the same fold
loader, curve-table builder, endpoint sources, and prediction-export helpers (and
so the numbered scripts import only from ``msol.*`` rather than each other).

Everything is parameterized by :mod:`msol.constants`; nothing here carries
per-script config.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from msol.constants import (
    CONCENTRATION_COLUMN,
    ENDPOINT_COLUMNS_SRC,
    FRACTION_COLUMNS,
    FUSION_CYCLE_CACHE,
    FUSION_CYCLE_URL,
    J_FIT_BOUND,
    LOG_CONCENTRATION_CUTOFF,
    MOLE_FRACTION_COLUMNS,
    MOLE_FRACTION_COLUMNS_3,
    SHAPE_FILTER_TOLERANCE,
    SNAPSHOT_PATH,
    SOLUTE_COLUMN,
    SOLVENT_COLUMNS,
    SOLVENT_SMILES_COLUMNS,
    SOLVENT_SMILES_COLUMNS_3,
    SOLVENT_SYSTEM_COLUMN,
    SOURCES,
    TEMPERATURE,
    TEMPERATURE_COLUMN,
    TEST_ONLY_SOURCE,
    VOLUME_FRACTION_COLUMNS,
    WEIGHT_FRACTION_COLUMNS,
)
from msol.jouyban_acree import (
    build_curve_table,
    canonical_f1,
    curve_above_pure_solubilities,
    curve_solvents,
    fit_ja_per_system,
    ja_logS,
    temperature_bin,
)
from msol.utils import add_fractions, pack_solvent_slots

logger = logging.getLogger(__name__)


# --- Fold loading -------------------------------------------------------------
def load_fold_frame(
    sources: list[str] | None = None,
    snapshot_path=SNAPSHOT_PATH,
    temperature: float | None = None,
    temperature_range: tuple[float, float] | None = None,
    keep_fully_dissolved: bool = False,
) -> pd.DataFrame:
    """Load the fold snapshot with source + (optional) temperature filtering.

    Keeps every measurement row, including pure-solvent rows needed by
    :func:`load_measured_endpoints`. Occupied solvent slots are stably packed to
    the left with all their fraction families; row IDs and solvent orientation
    are preserved. True ternary rows remain in this full frame, not binary JA.

    Temperature filtering (the snapshot is now the multi-temperature build): when
    ``temperature_range=(lo, hi)`` is given keep ``lo <= T <= hi``; else when
    ``temperature`` is set keep the legacy ``temperature +/- 1 K`` band; when both
    are None (the default) keep every temperature.

    Fully-dissolved measurements (``fully_dissolved == True`` -- HTE points capped
    near their solubility limit, i.e. lower bounds rather than true solubilities)
    are dropped by default so they never reach curve fitting, endpoint extraction,
    or the error metrics. Pass ``keep_fully_dissolved=True`` for diagnostics/plots
    that want the raw rows.
    """
    df = pd.read_csv(snapshot_path, low_memory=False)
    df["fully_dissolved"] = df["fully_dissolved"].fillna(0).astype(bool)
    if not keep_fully_dissolved:
        df = df[~df["fully_dissolved"]]
    keep = SOURCES if sources is None else sources
    if keep is not None:
        df = df[df["source"].isin(keep)]
    if temperature_range is not None:
        lo, hi = temperature_range
        df = df[(df[TEMPERATURE_COLUMN] >= lo) & (df[TEMPERATURE_COLUMN] <= hi)]
    elif temperature is not None:
        df = df[
            (df[TEMPERATURE_COLUMN] >= temperature - 1)
            & (df[TEMPERATURE_COLUMN] <= temperature + 1)
        ]
    return pack_solvent_slots(df)


def load_binary_fold(
    sources: list[str] | None = None,
    snapshot_path=SNAPSHOT_PATH,
    temperature: float | None = None,
    temperature_range: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Load rows with exactly two occupied solvent slots (including endpoints)."""
    df = load_fold_frame(sources, snapshot_path, temperature, temperature_range)
    binary = df[
        df.reindex(columns=SOLVENT_SMILES_COLUMNS_3).notna().sum(axis=1) == 2
    ].copy()
    binary = add_fractions(binary)
    logger.info(
        "Loaded %d binary rows across %d sources.",
        len(binary),
        binary["source"].nunique(),
    )
    return binary


def load_binary_fold_with_endpoints(
    sources: list[str] | None = None,
    snapshot_path=SNAPSHOT_PATH,
    temperature: float | None = None,
    temperature_range: tuple[float, float] | None = None,
) -> tuple[pd.DataFrame, dict[tuple[str, str, float], float]]:
    """``(binary, pure_endpoints)`` from one matched-filter snapshot read.

    The combined counterpart to calling :func:`load_binary_fold` and
    :func:`load_measured_endpoints` separately: both read
    :func:`load_fold_frame` under the hood, so calling them independently
    re-reads/re-filters the snapshot twice and risks the two calls drifting
    out of sync if their ``sources``/``temperature``/``temperature_range``
    ever diverge. This reads the full frame once and derives both from it,
    guaranteeing they see the same rows -- pass ``pure_endpoints`` from here
    straight into :func:`fit_curve_table` so the JA
    fit anchors on the real measured pure-solvent endpoints (see
    :func:`msol.jouyban_acree.fit_ja_per_system`'s ``pure_endpoints`` param).
    """
    full = load_fold_frame(sources, snapshot_path, temperature, temperature_range)
    binary = full[
        full.reindex(columns=SOLVENT_SMILES_COLUMNS_3).notna().sum(axis=1) == 2
    ].copy()
    binary = add_fractions(binary)
    logger.info(
        "Loaded %d binary rows across %d sources.",
        len(binary),
        binary["source"].nunique(),
    )
    pure_endpoints = load_pure_endpoints(full)
    return binary, pure_endpoints


def test_only_solute_set(binary: pd.DataFrame, source: str = TEST_ONLY_SOURCE) -> set:
    """Unique solutes of ``source`` -- forced test-only in every CV fold.

    Computed from the binary frame (which still carries the ``source`` column, unlike
    the JA curve table :func:`fit_curve_table` produces). Passed to
    :func:`zero_shot_cv_folds` as ``test_only_solutes`` so those solutes are never
    trained on and are scored zero-shot in each fold.
    """
    if "source" not in binary.columns:
        return set()
    return set(binary.loc[binary["source"] == source, SOLUTE_COLUMN].unique())


def load_measured_endpoints(
    sources: list[str] | None = None,
    snapshot_path=SNAPSHOT_PATH,
    temperature: float | None = None,
    temperature_range: tuple[float, float] | None = None,
) -> dict[tuple[str, str, float], float]:
    """Measured pure-solvent endpoints from the snapshot (pre binary-filter).

    :func:`load_binary_fold` strips pure-solvent rows, so extracting endpoints
    from its output yields nothing. This reads the full :func:`load_fold_frame`
    (same source/temperature window) so the pure-solvent measurements are seen.
    Returns the :func:`load_pure_endpoints` ``(solute, solvent, tbin) -> logS`` map.
    """
    return load_pure_endpoints(
        load_fold_frame(sources, snapshot_path, temperature, temperature_range)
    )


def fit_curve_table(
    binary: pd.DataFrame,
    degree: int = 1,
    j_bound: float = J_FIT_BOUND,
    pure_endpoints: dict[tuple[str, str, float], float] | None = None,
    fraction_columns: tuple[str, str] = FRACTION_COLUMNS,
    shape_tolerance: float = SHAPE_FILTER_TOLERANCE,
) -> pd.DataFrame:
    """Fit JA per system and build the per-curve table (all fittable curves).

    ``degree=2`` additionally fits the higher-order ``J2`` term (the ``--use-j2``
    experiment); ``degree=1`` (default) is the standard 4-parameter fit with J2=0.
    ``j_bound`` caps the fitted interaction terms' magnitude (``inf`` = unbounded,
    the default; see ``J_FIT_BOUND`` in ``msol.constants`` for the tuning rationale). ``pure_endpoints``
    (from :func:`load_measured_endpoints`/:func:`load_binary_fold_with_endpoints`)
    anchors each curve's fitted ``logS1``/``logS2`` endpoints to the real measured
    pure-solvent values when available -- see
    :func:`msol.jouyban_acree.fit_ja_per_system`'s ``pure_endpoints`` docstring.
    ``fraction_columns`` specifies the composition scale (volume, weight, or mole fraction).
    ``shape_tolerance`` controls the slack below the pure solubilities for the clean filter.
    """
    ja_fits = fit_ja_per_system(
        binary,
        solute_column=SOLUTE_COLUMN,
        solvent_system_column=SOLVENT_SYSTEM_COLUMN,
        solvent_smiles_columns=SOLVENT_SMILES_COLUMNS,
        fraction_columns=fraction_columns,
        concentration_column=CONCENTRATION_COLUMN,
        degree=degree,
        j_bound=j_bound,
        pure_endpoints=pure_endpoints,
        shape_tolerance=shape_tolerance,
    )
    return build_curve_table(
        binary,
        ja_fits,
        solute_column=SOLUTE_COLUMN,
        solvent_system_column=SOLVENT_SYSTEM_COLUMN,
        solvent_smiles_columns=SOLVENT_SMILES_COLUMNS,
        fraction_columns=fraction_columns,
        concentration_column=CONCENTRATION_COLUMN,
    )


def filter_above_pure(
    table: pd.DataFrame,
    tolerance: float = SHAPE_FILTER_TOLERANCE,
) -> pd.DataFrame:
    """Keep curves where binary intermediate solubility does not fall below either pure solubility.

    Filters out curves where any interior composition measurement dips below
    ``min(pure_solubilities) - tolerance``.
    """
    if "ja_concave" in table.columns and tolerance == SHAPE_FILTER_TOLERANCE:
        return table[table["ja_concave"].astype(bool)].reset_index(drop=True)
    keep = []
    for _, row in table.iterrows():
        f1 = np.asarray(row["f1"])
        logS = np.asarray(row["logS"])
        ep1 = row.get("logS1_fit", None)
        ep2 = row.get("logS2_fit", None)
        keep.append(
            curve_above_pure_solubilities(
                f1, logS, logS1=ep1, logS2=ep2, tolerance=tolerance
            )
        )
    return table[np.array(keep, dtype=bool)].reset_index(drop=True)


def filter_by_A(table: pd.DataFrame, A: float) -> pd.DataFrame:
    """Filter curves: when A > 0, filters out curves where binary solubility falls below pure solubilities."""
    if A <= 0.0:
        return table.reset_index(drop=True)
    return filter_above_pure(table)


def filter_anchored(table: pd.DataFrame, lo: float, hi: float) -> pd.DataFrame:
    """Keep only curves whose measured composition reaches both pure solvents.

    A curve is "anchored" when its ``f1`` span covers ``min f1 <= lo`` and
    ``max f1 >= hi``; interior-only curves (no data near f1=0 or f1=1) are dropped
    because their endpoint-anchored reconstruction is pure extrapolation (this
    snapshot has no experimental pure-solvent measurements).
    """
    keep = [
        (np.asarray(f1, dtype=float).min() <= lo)
        and (np.asarray(f1, dtype=float).max() >= hi)
        for f1 in table["f1"]
    ]
    return table[np.array(keep)].reset_index(drop=True)


# --- Zero-shot cross-validation ----------------------------------------------
def zero_shot_cv_folds(
    table: pd.DataFrame,
    seeds: list[int],
    n_folds: int,
    test_only_solutes: set | None = None,
):
    """Yield ``(seed, fold, train_idx, test_idx)`` for shuffled GroupKFold over solutes.

    For each seed the unique solutes are shuffled with ``np.random.default_rng(seed)`` and split
    into ``n_folds`` (nearly) equal groups; each group's solutes are the held-out
    (zero-shot) test set, the remaining solutes are the train set. No solute straddles
    train/test, and across a seed's folds every solute is tested exactly once. ``*_idx``
    are positional indices into ``table`` (0..len-1), so callers can ``table.iloc[idx]``.

    ``test_only_solutes`` (e.g. the ``proprietary_hte`` solutes) are excluded from the
    shuffle/split entirely and appended to *every* fold's test set, so they are always
    held out (never trained on) and scored zero-shot in each fold.
    """
    solutes = table[SOLUTE_COLUMN].to_numpy()
    positions = np.arange(len(table))
    forced = set(test_only_solutes or set())
    forced_mask = np.array([s in forced for s in solutes], dtype=bool)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        # Split only over the non-forced solutes; forced solutes join every test fold.
        unique = np.unique(solutes[~forced_mask])
        rng.shuffle(unique)
        for fold, test_solutes in enumerate(np.array_split(unique, n_folds)):
            test_set = set(test_solutes.tolist())
            test_mask = (
                np.array([s in test_set for s in solutes], dtype=bool) | forced_mask
            )
            yield seed, fold, positions[~test_mask], positions[test_mask]


def few_shot_model_folds(
    table: pd.DataFrame,
    seed: int,
    n_folds: int,
    test_only_solutes: set | None = None,
) -> tuple[dict[str, int], dict[int, set[str]]]:
    """Map each few-shot solute to one leakage-safe zero-shot model fold.

    Ordinary CV solutes use the one fold in which they are held out. Forced
    test-only solutes are held out by every fold, so assign them deterministically
    across folds to avoid evaluating them repeatedly and to balance fold-sharded
    few-shot jobs. Also return each fold's training-solute set for leakage-safe
    endpoint-model fitting.
    """
    forced = set(test_only_solutes or set())
    solute_fold: dict[str, int] = {}
    fold_train_solutes: dict[int, set[str]] = {}
    for _, fold, train_idx, test_idx in zero_shot_cv_folds(
        table, [seed], n_folds, test_only_solutes=forced
    ):
        fold_train_solutes[fold] = set(table.iloc[train_idx][SOLUTE_COLUMN].unique())
        for solute in table.iloc[test_idx][SOLUTE_COLUMN].unique():
            if solute not in forced:
                solute_fold[solute] = fold

    for index, solute in enumerate(sorted(forced & set(table[SOLUTE_COLUMN]))):
        solute_fold[solute] = index % n_folds
    return solute_fold, fold_train_solutes


# --- Few-shot / per-compound split --------------------------------------------
def explode_curve_points(
    table: pd.DataFrame,
) -> tuple[pd.DataFrame, list[tuple[int, int]]]:
    """Explode each curve row into one row per experimental composition point.

    ``f1`` is the mole fraction of the alphabetically-first solvent, so the exploded
    rows place that solvent in ``solvent_smiles_1`` and ``1 - f1`` in
    ``solvent_smiles_2``. Returns the per-point frame (columns ``solute_smiles``,
    ``solvent_system``, ``solvent_smiles_1/2``, ``mole_fraction_1/2``,
    ``temperature_K``, ``f1``, ``logS``) plus per-curve ``(start, end)`` slices into
    it. Shared by the Direct producer and the few-shot comparison so every producer
    explodes curves identically.
    """
    rows = []
    slices = []
    cursor = 0
    for _, row in table.iterrows():
        f1 = row["f1"]
        mf1 = row.get("mf1", f1)
        logS = row["logS"]
        first_solvent, second_solvent = curve_solvents(row[SOLVENT_SYSTEM_COLUMN])
        temperature_k = float(row[TEMPERATURE_COLUMN])
        for frac, m_frac, y in zip(f1, mf1, logS):
            rows.append(
                {
                    SOLUTE_COLUMN: row[SOLUTE_COLUMN],
                    SOLVENT_SYSTEM_COLUMN: row[SOLVENT_SYSTEM_COLUMN],
                    SOLVENT_COLUMNS[0]: first_solvent,
                    SOLVENT_COLUMNS[1]: second_solvent,
                    MOLE_FRACTION_COLUMNS[0]: float(m_frac),
                    MOLE_FRACTION_COLUMNS[1]: 1.0 - float(m_frac),
                    VOLUME_FRACTION_COLUMNS[0]: float(frac),
                    VOLUME_FRACTION_COLUMNS[1]: 1.0 - float(frac),
                    WEIGHT_FRACTION_COLUMNS[0]: float(frac),
                    WEIGHT_FRACTION_COLUMNS[1]: 1.0 - float(frac),
                    TEMPERATURE_COLUMN: temperature_k,
                    "f1": float(frac),
                    "logS": float(y),
                }
            )
        slices.append((cursor, cursor + len(f1)))
        cursor += len(f1)
    return pd.DataFrame(rows), slices


# --- Endpoint sources ---------------------------------------------------------
def _pure_solvent_masks(df: pd.DataFrame, require_unit_fraction: bool = False):
    """Select the only nonzero occupied solvent, including raw sparse-slot frames.

    A missing fraction on an occupied slot is conservatively treated as active,
    so unknown mixture compositions cannot become pure support. Explicit zero
    slots retain the existing endpoint convention. Strict consumers additionally
    require the selected solvent's mole fraction within 0.01 of one.
    """
    solvents = df.reindex(columns=SOLVENT_SMILES_COLUMNS_3)
    fractions = df.reindex(columns=MOLE_FRACTION_COLUMNS_3)
    fractions.columns = solvents.columns
    active = solvents.notna() & fractions.ne(0).fillna(True)
    pure = active.sum(axis=1) == 1
    for column in SOLVENT_SMILES_COLUMNS_3:
        if column not in df.columns:
            continue
        mask = pure & active[column]
        if require_unit_fraction:
            mask &= (fractions[column] - 1.0).abs() < 1e-2
        yield column, mask


def load_pure_endpoints(df: pd.DataFrame) -> dict[tuple[str, str, float], float]:
    """Measured pure-solvent log-solubility per (solute, solvent, tbin) from ``df``.

    Only one occupied solvent may have a nonzero mole fraction, regardless of
    storage slot; other occupied slots must be explicitly zero. Mixtures with
    missing fractions are not pure support. Endpoints are keyed by the actual
    solvent and binned temperature (``temperature_bin``); duplicate measurements
    pool across sources by median in log10 space.
    """

    def _with_logS(frame: pd.DataFrame, solvent_column: str) -> pd.DataFrame:
        out = frame[
            [SOLUTE_COLUMN, solvent_column, CONCENTRATION_COLUMN, TEMPERATURE_COLUMN]
        ].copy()
        out = out.rename(columns={solvent_column: "solvent"})
        out["tbin"] = temperature_bin(out[TEMPERATURE_COLUMN])
        out["logS"] = np.log10(
            np.clip(
                out[CONCENTRATION_COLUMN].to_numpy(dtype=float),
                LOG_CONCENTRATION_CUTOFF,
                None,
            )
        )
        return out.dropna(subset=["logS", "solvent"])

    pure = pd.concat(
        [_with_logS(df[mask], column) for column, mask in _pure_solvent_masks(df)],
        ignore_index=True,
    )
    endpoints = (
        pure.groupby([SOLUTE_COLUMN, "solvent", "tbin"])["logS"].median().to_dict()
    )
    logger.info(
        "Loaded %d measured pure-solvent endpoints from %d rows.",
        len(endpoints),
        len(pure),
    )
    return endpoints


def pure_endpoint_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Tidy pure-solvent training table ``[solute, solvent, tbin, logS]`` from ``df``.

    The frame counterpart to :func:`load_pure_endpoints` (which returns the same
    data as a ``(solute, solvent, tbin) -> logS`` dict): one row per
    ``(solute, solvent, binned temperature)`` with the median log10 solubility. Uses
    the identical pure-row detection + log10/temperature-bin logic. This is the
    training table for :class:`msol.models.AutoGluonEndpoint`; the columns are named
    to match the snapshot conventions (``SOLUTE_COLUMN`` / ``SOLVENT_COLUMNS[0]`` /
    ``TEMPERATURE_COLUMN``) so the model can slot each solvent into ``solvent_smiles_1``
    and reduce to pure-solvent descriptors.
    """

    def _with_logS(frame: pd.DataFrame, solvent_column: str) -> pd.DataFrame:
        out = frame[
            [SOLUTE_COLUMN, solvent_column, CONCENTRATION_COLUMN, TEMPERATURE_COLUMN]
        ].copy()
        out = out.rename(columns={solvent_column: "solvent"})
        out["tbin"] = temperature_bin(out[TEMPERATURE_COLUMN])
        out["logS"] = np.log10(
            np.clip(
                out[CONCENTRATION_COLUMN].to_numpy(dtype=float),
                LOG_CONCENTRATION_CUTOFF,
                None,
            )
        )
        return out.dropna(subset=["logS", "solvent"])

    pure = pd.concat(
        [
            _with_logS(df[mask], column)
            for column, mask in _pure_solvent_masks(df, require_unit_fraction=True)
        ],
        ignore_index=True,
    )
    endpoints = (
        pure.groupby([SOLUTE_COLUMN, "solvent", "tbin"])["logS"]
        .median()
        .reset_index()
        .rename(columns={"solvent": SOLVENT_COLUMNS[0], "tbin": TEMPERATURE_COLUMN})
    )
    logger.info(
        "Built pure-endpoint training frame: %d rows over %d solutes.",
        len(endpoints),
        endpoints[SOLUTE_COLUMN].nunique(),
    )
    return endpoints


def binary_replicate_points(
    binary: pd.DataFrame,
    by_temperature: bool = False,
    fraction_columns: tuple[str, str] = FRACTION_COLUMNS,
) -> dict[tuple, pd.DataFrame]:
    """Per binary curve, every experimental ``(f1, logS)`` point (NO median collapse).

    Unlike :func:`msol.jouyban_acree.extract_binary_curves` (which collapses replicate
    compositions by median for fitting), this keeps every measurement so plots can show
    the true replicate spread. Returns ``(solute, solvent_system) -> DataFrame[f1, logS]``
    with ``f1`` on the canonical (alphabetically-first-solvent) axis.

    With ``by_temperature=True`` the points are split per isotherm and the map is keyed
    by ``(solute, solvent_system, binned temperature_K)`` so overlays draw one panel per
    isotherm (matching the per-isotherm curve definition) instead of stacking multiple
    temperatures onto one plot.
    """
    group_cols = [SOLUTE_COLUMN, SOLVENT_SYSTEM_COLUMN]
    binary = binary
    if by_temperature:
        binary = binary.copy()
        binary["_tbin"] = temperature_bin(binary[TEMPERATURE_COLUMN])
        group_cols = group_cols + ["_tbin"]

    curves: dict[tuple, pd.DataFrame] = {}
    grouped = binary.groupby(group_cols, sort=False)
    for gkey, group in grouped:
        system = gkey[1]
        components = eval(system) if isinstance(system, str) else system
        if not isinstance(components, tuple) or len(components) != 2:
            continue
        f1 = canonical_f1(group, system, SOLVENT_SMILES_COLUMNS, fraction_columns)
        logS = np.log10(
            np.clip(
                group[CONCENTRATION_COLUMN].to_numpy(dtype=float),
                LOG_CONCENTRATION_CUTOFF,
                None,
            )
        )
        curve = pd.DataFrame({"f1": f1, "logS": logS}).dropna(subset=["logS"])
        key = gkey if by_temperature else (gkey[0], gkey[1])
        curves[key] = curve.sort_values("f1").reset_index(drop=True)
    return curves


def pure_replicate_points(
    df: pd.DataFrame, by_temperature: bool = False
) -> dict[tuple, list[float]]:
    """Every measured pure-solvent ``logS`` per (solute, solvent) (NO median collapse).

    The replicate counterpart to :func:`load_pure_endpoints` (which medians them):
    returns ``(solute, solvent) -> [logS, ...]`` so single-solvent points can be shown
    with their spread. Same pure-row detection and log10 transform as that function.

    With ``by_temperature=True`` the map is keyed by ``(solute, solvent, binned
    temperature_K)`` so an overlay panel can show only the endpoints measured at its
    own isotherm (matching :func:`binary_replicate_points`'s per-isotherm keying).
    """

    def _with_logS(frame: pd.DataFrame, solvent_column: str) -> pd.DataFrame:
        out = frame[
            [SOLUTE_COLUMN, solvent_column, CONCENTRATION_COLUMN, TEMPERATURE_COLUMN]
        ].copy()
        out = out.rename(columns={solvent_column: "solvent"})
        out["tbin"] = temperature_bin(out[TEMPERATURE_COLUMN])
        out["logS"] = np.log10(
            np.clip(
                out[CONCENTRATION_COLUMN].to_numpy(dtype=float),
                LOG_CONCENTRATION_CUTOFF,
                None,
            )
        )
        return out.dropna(subset=["logS", "solvent"])

    pure = pd.concat(
        [
            _with_logS(df[mask], column)
            for column, mask in _pure_solvent_masks(df, require_unit_fraction=True)
        ],
        ignore_index=True,
    )
    group_cols = [SOLUTE_COLUMN, "solvent"]
    if by_temperature:
        pure["_tbin"] = temperature_bin(pure[TEMPERATURE_COLUMN])
        group_cols.append("_tbin")
    return {key: grp["logS"].tolist() for key, grp in pure.groupby(group_cols)}


def endpoint_pairs(table: pd.DataFrame) -> list[tuple[str, str, float]]:
    """Every (solute, solvent, tbin) pure endpoint needed to reconstruct the curves.

    The temperature is the curve's binned ``temperature_K`` (the isotherm the
    endpoint must be evaluated at). Curve tables built by :func:`build_curve_table`
    carry ``temperature_K``; when the column is absent the reference ``TEMPERATURE``
    (binned) is used so single-temperature callers keep working.
    """
    has_temp = TEMPERATURE_COLUMN in table.columns
    pairs: set[tuple[str, str, float]] = set()
    for _, row in table.iterrows():
        first, second = curve_solvents(row[SOLVENT_SYSTEM_COLUMN])
        tbin = (
            float(temperature_bin(np.array([row[TEMPERATURE_COLUMN]]))[0])
            if has_temp
            else float(temperature_bin(np.array([TEMPERATURE]))[0])
        )
        pairs.add((row[SOLUTE_COLUMN], first, tbin))
        pairs.add((row[SOLUTE_COLUMN], second, tbin))
    return sorted(pairs)


def fc_endpoints_by_triple(
    fc, triples: list[tuple[str, str, float]]
) -> dict[tuple[str, str, float], float]:
    """FC zero-shot endpoints per (solute, solvent, tbin), queried per temperature.

    Groups the triples by their (binned) temperature and issues one
    ``predict_endpoints_http`` / ``predict_endpoints`` call per distinct temperature
    (each call is CSV-cached and keyed by temperature server-side), then reassembles
    a triple-keyed dict.
    """
    by_temp: dict[float, list[tuple[str, str]]] = {}
    for sol, solv, tbin in triples:
        by_temp.setdefault(float(tbin), []).append((sol, solv))
    use_http = getattr(fc, "backend", None) == "http"
    out: dict[tuple[str, str, float], float] = {}
    for tbin, pairs in by_temp.items():
        zs = (
            fc.predict_endpoints_http(pairs, tbin)
            if use_http
            else fc.predict_endpoints(pairs, tbin)
        )
        for (sol, solv), val in zs.items():
            out[(sol, solv, tbin)] = val
    return out


def fit_endpoint_offset(train_table: pd.DataFrame, fc, measured: dict) -> float:
    """Median (FC - measured) pure-solvent endpoint bias over the TRAIN solutes.

    Leakage-safe: only train-solute (solute, solvent, tbin) triples where both an FC
    endpoint and a measured endpoint exist contribute. FC endpoints are queried at
    each triple's own temperature; the returned offset is a single global median
    (temperature-independent) subtracted from the FC test endpoints. Returns 0.0 if
    nothing pairs up (correction becomes a no-op).
    """
    triples = endpoint_pairs(train_table)
    zs = fc_endpoints_by_triple(fc, triples)
    residuals = [
        zs[t] - measured[t]
        for t in triples
        if t in zs and t in measured and np.isfinite(zs[t]) and np.isfinite(measured[t])
    ]
    if not residuals:
        return 0.0
    return float(np.median(residuals))


def apply_endpoint_calibration(
    test_table: pd.DataFrame, calibration: str, offset: float
) -> pd.DataFrame:
    """Subtract the fitted FC endpoint bias from the held-out endpoint columns."""
    if calibration == "none":
        return test_table
    e1_col, e2_col = ENDPOINT_COLUMNS_SRC
    test_table = test_table.copy()
    test_table[e1_col] = test_table[e1_col].to_numpy(dtype=float) - offset
    test_table[e2_col] = test_table[e2_col].to_numpy(dtype=float) - offset
    return test_table


def populate_endpoints(
    table: pd.DataFrame,
    source: str,
    measured: dict[tuple[str, str, float], float] | None = None,
    fc=None,
    endpoint_columns: tuple[str, str] = ENDPOINT_COLUMNS_SRC,
) -> pd.DataFrame:
    """Fill ``endpoint_columns`` on ``table`` from the chosen endpoint source.

    Sources: ``"fitted"`` (JA-fit endpoints), ``"experimental"`` (measured pure
    solubilities), ``"fusion_cycle"`` (Fusion-Cycle zero-shot), ``"autogluon"`` (a
    fitted :class:`msol.models.AutoGluonEndpoint`, passed as ``fc=``; optionally
    support-anchored via its :meth:`set_support` for few-shot per-solute offsets), or
    ``"fc_reference_ensemble"`` (leave-one-out reference ensembling). Endpoints are
    resolved per isotherm: FC endpoints are queried at each curve's own binned
    temperature and measured endpoints are keyed by ``(solute, solvent, tbin)``.
    Rows whose endpoints can't be resolved get NaN (MSol skips them). Returns a copy.
    """
    table = table.reset_index(drop=True).copy()
    e1_col, e2_col = endpoint_columns

    if source == "fitted":
        table[e1_col] = table["logS1_fit"].to_numpy(dtype=float)
        table[e2_col] = table["logS2_fit"].to_numpy(dtype=float)
        return table

    logS1, logS2 = [], []

    if source in ("fusion_cycle", "autogluon"):
        # Both resolve endpoints through the same per-temperature interface
        # (``predict_endpoints`` / ``predict_endpoints_http``): ``fusion_cycle`` uses a
        # FusionCycle and ``autogluon`` a fitted AutoGluonEndpoint (optionally
        # support-anchored with per-solute offsets via its set_support). Any drops in.
        if fc is None:
            raise ValueError(f"{source} source needs a predictor (fc=).")
        # One call per distinct temperature, keyed by (solute, solvent, tbin).
        zs = fc_endpoints_by_triple(fc, endpoint_pairs(table))

        def lookup(sol, solv, tbin):
            return zs.get((sol, solv, tbin))
    elif source == "experimental":
        if measured is None:
            raise ValueError("experimental source needs a measured endpoint dict.")

        def lookup(sol, solv, tbin):
            return measured.get((sol, solv, tbin))
    elif source == "fc_reference_ensemble":
        if fc is None or measured is None:
            raise ValueError(
                "fc_reference_ensemble source needs fc= and a measured dict."
            )
        # Reference solvents (with measured endpoints) grouped per (solute, tbin).
        by_solute_temp: dict[tuple[str, float], list[tuple[str, float]]] = {}
        for (sol, solv, tbin), val in measured.items():
            by_solute_temp.setdefault((sol, tbin), []).append((solv, val))

        def lookup(sol, solv, tbin, _by=by_solute_temp):
            seen = dict(_by.get((sol, tbin), []))
            if solv in seen:
                return seen[solv]  # measured directly
            refs = [(s, v) for s, v in seen.items() if s != solv]
            if not refs:
                return None
            return fc.predict_reference_ensemble(sol, solv, refs, tbin)
    else:
        raise ValueError(f"Unknown endpoint source: {source!r}")

    has_temp = TEMPERATURE_COLUMN in table.columns
    for _, row in table.iterrows():
        first, second = curve_solvents(row[SOLVENT_SYSTEM_COLUMN])
        tval = row[TEMPERATURE_COLUMN] if has_temp else TEMPERATURE
        tbin = float(temperature_bin(np.array([tval]))[0])
        v1 = lookup(row[SOLUTE_COLUMN], first, tbin)
        v2 = lookup(row[SOLUTE_COLUMN], second, tbin)
        logS1.append(np.nan if v1 is None else float(v1))
        logS2.append(np.nan if v2 is None else float(v2))
    table[e1_col] = logS1
    table[e2_col] = logS2
    return table


# --- Prediction export --------------------------------------------------------
def pooled_records(
    table: pd.DataFrame,
    J0: np.ndarray,
    J1: np.ndarray,
    dataset: str,
    model,
    J2: np.ndarray | None = None,
) -> list[dict]:
    """Per-point (true, pred) records for a curve table (long format).

    ``J2`` (the higher-order JA term) defaults to 0 when omitted.
    """
    e1_col, e2_col = model.endpoint_columns
    has_temp = TEMPERATURE_COLUMN in table.columns
    records = []
    for i, (_, row) in enumerate(table.iterrows()):
        logS1 = float(row[e1_col])
        logS2 = float(row[e2_col])
        if not (np.isfinite(logS1) and np.isfinite(logS2)):
            continue
        f1 = row["f1"]
        j2 = 0.0 if J2 is None else J2[i]
        logS_pred = ja_logS(f1, logS1, logS2, J0[i], J1[i], j2)
        tval = float(row[TEMPERATURE_COLUMN]) if has_temp else float(TEMPERATURE)
        for frac, yt, yp in zip(f1, row["logS"], logS_pred):
            records.append(
                {
                    "dataset": dataset,
                    "compound_id": row.get("compound_id", np.nan),
                    "solute_smiles": row[SOLUTE_COLUMN],
                    "solvent_system": row[SOLVENT_SYSTEM_COLUMN],
                    "temperature_K": tval,
                    "f1": float(frac),
                    "logS_true": float(yt),
                    "logS_pred": float(yp),
                    "measurement_type": "binary",
                    "series": "MSol",
                }
            )
    return records


def grid_records(
    table: pd.DataFrame,
    J0: np.ndarray,
    J1: np.ndarray,
    model,
    grid: np.ndarray,
    J2: np.ndarray | None = None,
) -> list[dict]:
    """Dense per-system reconstructed line records (for smooth overlays)."""
    lines = model.reconstruct_grid(table, J0, J1, grid, J2_pred=J2)
    has_temp = TEMPERATURE_COLUMN in table.columns
    records = []
    for idx, line in lines.items():
        row = table.loc[idx]
        tval = float(row[TEMPERATURE_COLUMN]) if has_temp else float(TEMPERATURE)
        for frac, y in zip(grid, line):
            records.append(
                {
                    "compound_id": row.get("compound_id", np.nan),
                    "solute_smiles": row[SOLUTE_COLUMN],
                    "solvent_system": row[SOLVENT_SYSTEM_COLUMN],
                    "temperature_K": tval,
                    "f1": float(frac),
                    "logS": float(y),
                    "series": "MSol",
                }
            )
    return records


def fusion_cycle_grid_records(
    table: pd.DataFrame,
    grid: np.ndarray,
    url: str = FUSION_CYCLE_URL,
    cache_path: str = FUSION_CYCLE_CACHE,
    temperature: float = TEMPERATURE,
) -> list[dict]:
    """Dense per-system Fusion-Cycle log-solubility line records (server/cache).

    Each curve is queried at its own binned ``temperature_K`` when present; the
    ``temperature`` argument is the fallback for tables without that column.
    """
    from msol.models import FusionCycle

    model = FusionCycle(
        backend="http",
        url=url,
        mixture_strategy="mixture",
        cache_path=cache_path,
    )
    has_temp = TEMPERATURE_COLUMN in table.columns
    rows = []
    slices = {}
    cursor = 0
    for idx, row in table.iterrows():
        first, second = curve_solvents(row[SOLVENT_SYSTEM_COLUMN])
        tval = row[TEMPERATURE_COLUMN] if has_temp else temperature
        tbin = float(temperature_bin(np.array([tval]))[0])
        for frac in grid:
            rows.append(
                {
                    SOLUTE_COLUMN: row[SOLUTE_COLUMN],
                    SOLVENT_COLUMNS[0]: first,
                    SOLVENT_COLUMNS[1]: second,
                    MOLE_FRACTION_COLUMNS[0]: float(frac),
                    MOLE_FRACTION_COLUMNS[1]: 1.0 - float(frac),
                    TEMPERATURE_COLUMN: tbin,
                }
            )
        slices[idx] = (cursor, cursor + len(grid))
        cursor += len(grid)

    conc = model.predict(pd.DataFrame(rows))  # linear mol/L
    logS = np.log10(np.clip(conc, LOG_CONCENTRATION_CUTOFF, None))
    records = []
    for idx, (s, e) in slices.items():
        row = table.loc[idx]
        tval = row[TEMPERATURE_COLUMN] if has_temp else temperature
        tbin = float(temperature_bin(np.array([tval]))[0])
        for frac, y in zip(grid, logS[s:e]):
            records.append(
                {
                    "compound_id": row.get("compound_id", np.nan),
                    "solute_smiles": row[SOLUTE_COLUMN],
                    "solvent_system": row[SOLVENT_SYSTEM_COLUMN],
                    "temperature_K": tbin,
                    "f1": float(frac),
                    "logS": float(y),
                    "series": "fusion_cycle",
                }
            )
    return records
