"""Original fitted-endpoint, J0-only Figure 4 analysis (no rendering).

All curve fits are descriptive in-sample fits, not trained-model predictions.
Calling ``load_analysis`` without a valid cache performs those original fits;
importing this module never reads data or fits a curve.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ORIGINAL_PRODUCER_SHA256 = (
    "80817eb7d18c096a05c065b10d770ad23bca2aae0177d27b42c2f3f92b05f274"
)


def closed_form_S(J0, D):
    """Rectified log10 enhancement above the better fitted endpoint."""
    J0, D = np.broadcast_arrays(np.asarray(J0, dtype=float), np.asarray(D, dtype=float))
    result = np.zeros_like(J0)
    gate = J0 > D
    np.divide((J0 - D) ** 2, 4.0 * J0, out=result, where=gate)
    return np.where(np.isfinite(result), result, np.nan)


COMPOSITION_BASIS = "volume"

EXCLUDED_SYSTEMS = (("Nc1ccc(S(=O)(=O)Nc2ncccn2)cc1", "CN1CCCC1=O", "O"),)

_EXCLUDED_KEYS = {(sol, frozenset((s1, s2))) for sol, s1, s2 in EXCLUDED_SYSTEMS}

CACHE_SCHEMA = 5

REQUIRED_COLUMNS = (
    "SMILES_Solute",
    "SMILES_Solvent1",
    "SMILES_Solvent2",
    "Solvent1_name",
    "Solvent2_name",
    "Temperature_K",
    "logS1",
    "logS2",
    "D",
    "J0_fit",
    "J1_fit",
    "S_fit",
    "synergy_fit_ratio",
    "logS_max_obs",
    "f_at_max_obs",
    "S_obs",
)

MIN_POINTS_PER_CURVE = 3

REQUIRE_COVERAGE = False

ENDPOINT_RANGE_TOL = 1.0

T_CENTER_K = 295.65

T_TOL_K = 3

SYNERGY_THRESHOLDS = (1.05, 1.5, 2.0)

PLOT_THRESHOLD = 1.2

D_BIN_WIDTH = 0.5

D_LAST_BIN_MIN = 3.5

MIN_SOLUTES_PER_CELL = 5


def fit_ja_to_curve(f1, logS):
    """Unbounded least-squares fit of the JA model with J1 = 0.

        logS(f) = f*logS1 + (1-f)*logS2 + f(1-f)*J0

    logS1, logS2 and J0 are ALL free. The model is linear in them, so this is
    an exact linear least-squares solve - no bounds, no starting guess, no
    convergence issues. Pure-solvent points, if measured, are just data
    points; they are not required. With exactly 3 points at 3 distinct
    compositions the fit passes through every point.

    Returns (logS1, logS2, J0, r2, ok). r2 is NaN when there are no
    residual degrees of freedom or no variance.
    """
    f1 = np.asarray(f1, dtype=float)
    logS = np.asarray(logS, dtype=float)
    A = np.column_stack([f1, 1.0 - f1, f1 * (1.0 - f1)])
    coef, _, rank, _ = np.linalg.lstsq(A, logS, rcond=None)
    if rank < 3 or not np.all(np.isfinite(coef)):
        return (np.nan, np.nan, np.nan, np.nan, False)
    logS1, logS2, j0 = (float(c) for c in coef)
    pred = A @ coef
    ss_res = float(np.sum((logS - pred) ** 2))
    ss_tot = float(np.sum((logS - np.mean(logS)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return (logS1, logS2, j0, r2, True)


SOLVENT_NAMES = {
    "O": "water",
    "CCO": "ethanol",
    "CO": "methanol",
    "CC(C)O": "2-propanol",
    "CC#N": "acetonitrile",
    "CCOC(C)=O": "ethyl acetate",
    "CCCO": "1-propanol",
    "CC(C)=O": "acetone",
    "CN(C)C=O": "DMF",
    "CCCCO": "1-butanol",
    "C1CCOC1": "THF",
    "C1COCCO1": "1,4-dioxane",
    "Cc1ccccc1": "toluene",
    "OCCO": "ethylene glycol",
    "CN1CCCC1=O": "NMP",
    "CCCCCC": "n-hexane",
    "CCCCCCC": "n-heptane",
    "CC(O)CO": "propylene glycol",
    "CS(C)=O": "DMSO",
    "C1CCCCC1": "cyclohexane",
    "CC(C)CO": "isobutanol",
    "COC(C)=O": "methyl acetate",
    "CC(=O)O": "acetic acid",
    "CCC(C)=O": "2-butanone",
    "CC(=O)N(C)C": "DMAc",
    "ClCCl": "dichloromethane",
    "CCCCOC(C)=O": "n-butyl acetate",
    "CCC(C)O": "2-butanol",
    "ClC(Cl)Cl": "chloroform",
    "CCCCCO": "1-pentanol",
    "CCCOC(C)=O": "n-propyl acetate",
    "CCCCCCCCO": "1-octanol",
    "CC(=O)OC(C)C": "isopropyl acetate",
    "CCOCCOCCO": "diethylene glycol monoethyl ether",
    "COC(C)(C)C": "MTBE",
    "COCCO": "2-methoxyethanol",
    "CCOCCO": "2-ethoxyethanol",
    "Cc1ccccc1C": "o-xylene",
    "O=C1CCCCC1": "cyclohexanone",
    "CC(C)CCO": "isoamyl alcohol",
    "O=CO": "formic acid",
    "CC1CCCCC1": "methylcyclohexane",
    "ClCCCl": "1,2-dichloroethane",
    "CCOC=O": "ethyl formate",
    "CCC(=O)O": "propionic acid",
    "CC1CCCO1": "2-MeTHF",
    "CC(=O)CC(C)C": "MIBK",
    "CCCCCCCC": "n-octane",
    "CCCCCCO": "1-hexanol",
    "CC(=O)OCC(C)C": "isobutyl acetate",
    "ClC(Cl)(Cl)Cl": "carbon tetrachloride",
    "CCCCCOC(C)=O": "n-pentyl acetate",
    "c1ccccc1": "benzene",
    "CC(C)(C)O": "tert-butanol",
    "COCCOC": "1,2-dimethoxyethane",
    "CCCCCCCO": "1-heptanol",
    "CCCOCCO": "2-propoxyethanol",
    "CCCCOCCO": "2-butoxyethanol",
    "Cc1ccc(C)cc1": "p-xylene",
    "NC=O": "formamide",
    "CCc1ccccc1": "ethylbenzene",
    "Clc1ccccc1": "chlorobenzene",
    "Cc1cccc(C)c1": "m-xylene",
    "CCCCCCCCCO": "1-nonanol",
    "CCOCC": "diethyl ether",
    "O=C1CCCO1": "gamma-butyrolactone",
    "COC(=O)OC": "dimethyl carbonate",
    "COc1ccccc1": "anisole",
    "COC1CCCC1": "CPME",
    "CCCCCCCCCCCC": "n-dodecane",
    "CCC(C)(C)O": "tert-amyl alcohol",
    "CCCCCCCCCCO": "1-decanol",
    "O=C1CCCC1": "cyclopentanone",
    "C1COCO1": "1,3-dioxolane",
    "CCC(C)(C)OC": "TAME",
    "CC(=O)OCCC(C)C": "isoamyl acetate",
    "CCCCC": "n-pentane",
    "CCCC(=O)O": "butyric acid",
    "CCOC(=O)OCC": "diethyl carbonate",
    "CCCC#N": "butyronitrile",
    "OCc1ccccc1": "benzyl alcohol",
    "CC(=O)OC(C)(C)C": "tert-butyl acetate",
}

SOLVENT_MOLAR_VOLUME_ML = {
    "O": 18.07,
    "CCO": 58.68,
    "CO": 40.73,
    "CC(C)O": 76.92,
    "CC#N": 52.86,
    "CCOC(C)=O": 98.5,
    "CCCO": 75.14,
    "CC(C)=O": 74.04,
    "CN(C)C=O": 77.4,
    "CCCCO": 91.97,
    "C1CCOC1": 81.7,
    "C1COCCO1": 85.7,
    "Cc1ccccc1": 106.85,
    "OCCO": 55.9,
    "CN1CCCC1=O": 96.5,
    "CCCCCC": 131.6,
    "CCCCCCC": 147.5,
    "CC(O)CO": 73.7,
    "CS(C)=O": 71.3,
    "C1CCCCC1": 108.7,
    "CC(C)CO": 92.9,
    "COC(C)=O": 79.8,
    "CC(=O)O": 57.5,
    "CCC(C)=O": 90.2,
    "CC(=O)N(C)C": 93.0,
    "ClCCl": 64.5,
    "CCCCOC(C)=O": 132.5,
    "CCC(C)O": 92.4,
    "ClC(Cl)Cl": 80.7,
    "CCCCCO": 108.6,
    "CCCOC(C)=O": 115.7,
    "CCCCCCCCO": 158.4,
    "CC(=O)OC(C)C": 117.6,
    "CCOCCOCCO": 134.3,
    "COC(C)(C)C": 119.0,
    "COCCO": 79.1,
    "CCOCCO": 97.4,
    "Cc1ccccc1C": 121.2,
    "O=C1CCCCC1": 104.2,
    "CC(C)CCO": 108.9,
    "O=CO": 37.9,
    "CC1CCCCC1": 128.3,
    "ClCCCl": 79.4,
    "CCOC=O": 80.9,
    "CCC(=O)O": 74.9,
    "CC1CCCO1": 100.8,
    "CC(=O)CC(C)C": 125.8,
    "CCCCCCCC": 163.5,
    "CCCCCCO": 125.2,
    "CC(=O)OCC(C)C": 133.0,
    "ClC(Cl)(Cl)Cl": 97.1,
    "CCCCCOC(C)=O": 149.0,
    "c1ccccc1": 89.4,
    "CC(C)(C)O": 94.9,
    "COCCOC": 104.6,
    "CCCCCCCO": 141.9,
    "CCCOCCO": 114.1,
    "CCCCOCCO": 131.6,
    "Cc1ccc(C)cc1": 123.9,
    "NC=O": 39.9,
    "CCc1ccccc1": 123.1,
    "Clc1ccccc1": 102.2,
    "Cc1cccc(C)c1": 123.5,
    "CCCCCCCCCO": 175.0,
    "CCOCC": 104.7,
    "O=C1CCCO1": 76.5,
    "COC(=O)OC": 84.2,
    "COc1ccccc1": 108.7,
    "COC1CCCC1": 116.6,
    "CCCCCCCCCCCC": 228.6,
    "CCC(C)(C)O": 109.6,
    "CCCCCCCCCCO": 191.6,
    "O=C1CCCC1": 88.5,
    "C1COCO1": 69.9,
    "CCC(C)(C)OC": 132.7,
    "CC(=O)OCCC(C)C": 149.1,
    "CCCCC": 116.1,
    "CCCC(=O)O": 91.7,
    "CCOC(=O)OCC": 121.3,
    "CCCC#N": 87.9,
    "OCc1ccccc1": 103.6,
    "CC(=O)OC(C)(C)C": 134.1,
}


def _load_benchmark_as_mixture(path: str) -> pd.DataFrame:
    """Convert benchmark_snapshot.csv into the MixtureSolDB-style long format.

    - Keeps only true solubility rows (fully_dissolved == False; True rows are
      lower bounds, not saturation values).
    - Keeps pure-solvent and binary rows; ternary rows (x3 > 0) are dropped.
    - Each binary pair is oriented by sorting the two SMILES, and pure-solvent
      rows of the same solute/T are attached as the f = 0 / f = 1 endpoints.
    - Response is log10(concentration, mol/L solvent). NOTE: this is not
      mole-fraction solubility; J0/J1 and D are therefore on a log-molarity
      scale. The column keeps the name "LogS(mole_fraction)" only so the
      downstream fitting code is unchanged.
    - Replicates (same solute, pair, T, composition) are averaged in log space.
    """
    raw = pd.read_csv(path, low_memory=False)
    conc_col = "concentration (mol/L solvent)"
    raw = raw[raw["fully_dissolved"].eq(False) & (raw[conc_col] > 0)].copy()
    for c in ("mole_fraction_1", "mole_fraction_2", "mole_fraction_3"):
        raw[c] = raw[c].fillna(0.0)
    raw = raw[raw["mole_fraction_3"] <= 1e-09]
    raw["T"] = raw["temperature_K"].round(1)
    raw["logc"] = np.log10(raw[conc_col].astype(float))
    if EXCLUDED_SYSTEMS:
        pair_key = [
            frozenset((str(a), str(b)))
            for a, b in zip(raw["solvent_smiles_1"], raw["solvent_smiles_2"])
        ]
        drop = np.array(
            [
                (sol, pk) in _EXCLUDED_KEYS
                for sol, pk in zip(raw["solute_smiles"], pair_key)
            ]
        )
        if drop.any():
            print(
                f"Excluded {int(drop.sum()):,} rows from {len(EXCLUDED_SYSTEMS)} excluded system(s)"
            )
        raw = raw[~drop]
    s1 = raw["solvent_smiles_1"].astype(str)
    s2 = raw["solvent_smiles_2"].where(raw["solvent_smiles_2"].notna(), None)
    is_pure = s2.isna() | (raw["mole_fraction_2"] <= 1e-09)
    pure = raw[is_pure][["solute_smiles", "T", "logc"]].copy()
    pure["solvent"] = s1[is_pure].values
    pure = pure.groupby(["solute_smiles", "solvent", "T"], as_index=False)[
        "logc"
    ].mean()
    bin_ = raw[~is_pure].copy()
    a = bin_["solvent_smiles_1"].astype(str).values
    b = bin_["solvent_smiles_2"].astype(str).values
    xa = bin_["mole_fraction_1"].values / (
        bin_["mole_fraction_1"].values + bin_["mole_fraction_2"].values
    )
    if COMPOSITION_BASIS == "volume":
        va = pd.Series(a).map(SOLVENT_MOLAR_VOLUME_ML).values.astype(float)
        vb = pd.Series(b).map(SOLVENT_MOLAR_VOLUME_ML).values.astype(float)
        known = np.isfinite(va) & np.isfinite(vb)
        if not known.all():
            unk = sorted(set(a[~np.isfinite(va)]) | set(b[~np.isfinite(vb)]))
            print(
                f"Volume basis: dropping {int((~known).sum()):,} binary rows with no molar volume for solvent(s): {', '.join(unk[:10])}"
                + (" ..." if len(unk) > 10 else "")
            )
        num = xa * va
        xa = num / (num + (1.0 - xa) * vb)
        bin_, a, b, xa = (bin_[known], a[known], b[known], xa[known])
    swap = a > b
    bin_["SMILES_Solvent1"] = np.where(swap, b, a)
    bin_["SMILES_Solvent2"] = np.where(swap, a, b)
    bin_["Solvent1_x"] = np.where(swap, 1.0 - xa, xa)
    bin_ = bin_.rename(columns={"solute_smiles": "SMILES_Solute"})
    keys = ["SMILES_Solute", "SMILES_Solvent1", "SMILES_Solvent2", "T"]
    bin_["Solvent1_x"] = bin_["Solvent1_x"].round(6)
    bin_ = bin_.groupby(keys + ["Solvent1_x"], as_index=False)["logc"].mean()
    curves = bin_[keys].drop_duplicates()
    ends = []
    for col, x in (("SMILES_Solvent1", 1.0), ("SMILES_Solvent2", 0.0)):
        e = curves.merge(
            pure.rename(columns={"solute_smiles": "SMILES_Solute", "solvent": col}),
            on=["SMILES_Solute", col, "T"],
            how="inner",
        )
        e["Solvent1_x"] = x
        ends.append(e[keys + ["Solvent1_x", "logc"]])
    out = pd.concat([bin_] + ends, ignore_index=True)
    out = out.groupby(keys + ["Solvent1_x"], as_index=False)["logc"].mean()
    out = out.rename(columns={"T": "Temperature_K", "logc": "LogS(mole_fraction)"})
    out["Solvent1"] = (
        out["SMILES_Solvent1"].map(SOLVENT_NAMES).fillna(out["SMILES_Solvent1"])
    )
    out["Solvent2"] = (
        out["SMILES_Solvent2"].map(SOLVENT_NAMES).fillna(out["SMILES_Solvent2"])
    )
    print(
        f"Benchmark: {len(out):,} binary-curve points ({len(curves):,} candidate curves) from {path}"
    )
    return out


def build_synergy_table(mixture_path: str) -> pd.DataFrame:
    comp_col = "Solvent1_x"
    req = [
        "SMILES_Solute",
        "SMILES_Solvent1",
        "SMILES_Solvent2",
        "Temperature_K",
        "LogS(mole_fraction)",
    ]
    df = _load_benchmark_as_mixture(mixture_path)
    df = df.dropna(subset=req + [comp_col]).copy()
    if T_TOL_K is not None:
        n_before = len(df)
        df = df[
            (df["Temperature_K"].astype(float) - T_CENTER_K).abs() <= T_TOL_K
        ].copy()
        print(
            f"Temperature filter {T_CENTER_K:g} +/- {T_TOL_K:g} K: kept {len(df):,} of {n_before:,} rows"
        )
    recs = []
    grouped = df.groupby(
        ["SMILES_Solute", "SMILES_Solvent1", "SMILES_Solvent2", "Temperature_K"],
        dropna=False,
    )
    n_total = n_skip_n = n_skip_fit = 0
    n_skip_cov = n_skip_range = 0
    for (solute, s1, s2, temp), g in grouped:
        n_total += 1
        gg = g[[comp_col, "LogS(mole_fraction)"]].dropna().copy()
        gg = gg[(gg[comp_col] >= 0.0) & (gg[comp_col] <= 1.0)]
        if len(gg) < MIN_POINTS_PER_CURVE:
            n_skip_n += 1
            continue
        f = gg[comp_col].astype(float).values
        y = gg["LogS(mole_fraction)"].astype(float).values
        logS1, logS2, J0, r2, ok = fit_ja_to_curve(f, y)
        if not ok:
            n_skip_fit += 1
            continue
        if REQUIRE_COVERAGE:
            has_both_ends = np.any(np.isclose(f, 0.0)) and np.any(np.isclose(f, 1.0))
            thirds = (
                (f <= 1 / 3).any()
                and ((f > 1 / 3) & (f < 2 / 3)).any()
                and (f >= 2 / 3).any()
            )
            if not (has_both_ends or thirds):
                n_skip_cov += 1
                continue
        if ENDPOINT_RANGE_TOL is not None:
            lo, hi = (y.min() - ENDPOINT_RANGE_TOL, y.max() + ENDPOINT_RANGE_TOL)
            if not (lo <= logS1 <= hi and lo <= logS2 <= hi):
                n_skip_range += 1
                continue
        name1 = str(g["Solvent1"].iloc[0])
        name2 = str(g["Solvent2"].iloc[0])
        if logS1 < logS2:
            f_fit = 1.0 - f
            logS1, logS2 = (logS2, logS1)
            s1, s2 = (s2, s1)
            name1, name2 = (name2, name1)
        else:
            f_fit = f
        J1 = 0.0
        D = logS1 - logS2
        S_fit = float(closed_form_S(J0, D))
        i_max = int(np.argmax(y))
        logS_max_obs = float(y[i_max])
        recs.append(
            {
                "SMILES_Solute": str(solute),
                "SMILES_Solvent1": str(s1),
                "SMILES_Solvent2": str(s2),
                "Solvent1_name": name1,
                "Solvent2_name": name2,
                "Temperature_K": float(temp),
                "logS1": logS1,
                "logS2": logS2,
                "D": D,
                "J0_fit": float(J0),
                "J1_fit": float(J1),
                "margin": float(J0 - D),
                "rel_margin": float((J0 - D) / J0) if J0 > 0 else np.nan,
                "r2_fit": float(r2),
                "S_fit": float(S_fit),
                "synergy_fit_ratio": float(10.0**S_fit),
                "logS_max_obs": logS_max_obs,
                "f_at_max_obs": float(f_fit[i_max]),
                "S_obs": float(logS_max_obs - logS1),
                "n_points": int(len(gg)),
            }
        )
    out = pd.DataFrame(recs)
    print("=" * 80)
    print("JA FILTER SUMMARY")
    print("=" * 80)
    print(f"Total grouped systems: {n_total:,}")
    print(f"Skipped (<{MIN_POINTS_PER_CURVE} points): {n_skip_n:,}")
    print(f"Skipped (fit failure / <3 distinct compositions): {n_skip_fit:,}")
    if REQUIRE_COVERAGE:
        print(
            f"Skipped (no measured endpoints and a composition third unsampled): {n_skip_cov:,}"
        )
    if ENDPOINT_RANGE_TOL is not None:
        print(
            f"Skipped (fitted endpoint outside measured range +/- {ENDPOINT_RANGE_TOL:g}): {n_skip_range:,}"
        )
    print(f"Kept systems: {len(out):,}")
    if len(out):
        print(f"Total measurements in kept systems: {int(out['n_points'].sum()):,}")
    return out


def _wilson_ci(k: int, n: int, z: float = 1.96):
    """Wilson score interval, correct near p = 0 and p = 1.

    The normal approximation fails exactly where these tables live: many pairs
    are all-or-nothing, and a naive +/- 1.96*sqrt(p(1-p)/n) gives a zero-width
    interval at p = 0, implying certainty from a handful of observations.
    """
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1.0 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def _prevalence_table_equal_width(
    systems: pd.DataFrame, thresholds: tuple = SYNERGY_THRESHOLDS
) -> pd.DataFrame:
    """Equal-width D-bin prevalence table (same logic used in figure 1b)."""
    D = systems["D"].values.astype(float)
    ratio = systems["synergy_fit_ratio"].values.astype(float)
    ok = np.isfinite(D) & np.isfinite(ratio)
    D, ratio = (D[ok], ratio[ok])
    if len(D) == 0:
        return pd.DataFrame()
    top = min(D_LAST_BIN_MIN, np.ceil(D.max() / D_BIN_WIDTH) * D_BIN_WIDTH)
    edges = np.arange(0.0, top + 1e-09, D_BIN_WIDTH)
    if len(edges) < 2:
        edges = np.array([0.0, D_BIN_WIDTH])
    if D.max() > edges[-1]:
        edges = np.append(edges, np.inf)
    idx = np.clip(np.digitize(D, edges[1:-1], right=False), 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() < 5:
            continue
        rec = {
            "D_lo": float(edges[b]),
            "D_hi": float(edges[b + 1]),
            "D_med": float(np.median(D[m])),
            "N": int(m.sum()),
        }
        for t in thresholds:
            k = int(np.sum(ratio[m] > t))
            lo, hi = _wilson_ci(k, int(m.sum()))
            rec[f"P>{t:g}"] = k / m.sum()
            rec[f"lo>{t:g}"] = lo
            rec[f"hi>{t:g}"] = hi
        rows.append(rec)
    return pd.DataFrame(rows)


def _solvent_labels(df: pd.DataFrame):
    """Readable solvent names, falling back to SMILES where names are missing."""

    def pick(name_col, smi_col):
        out = []
        for nm, smi in zip(
            df.get(name_col, pd.Series([""] * len(df))),
            df.get(smi_col, pd.Series([""] * len(df))),
        ):
            s = str(nm).strip()
            out.append(s if s and s.lower() not in ("", "nan", "none") else str(smi))
        return np.array(out)

    n1 = pick("Solvent1_name", "SMILES_Solvent1")
    n2 = pick("Solvent2_name", "SMILES_Solvent2")
    return (n1, n2)


def analysis_settings():
    """Settings that define this analysis, including the original volume table."""
    return {
        "cache_schema": CACHE_SCHEMA,
        "composition_basis": COMPOSITION_BASIS,
        "excluded_systems": [list(system) for system in EXCLUDED_SYSTEMS],
        "minimum_points": MIN_POINTS_PER_CURVE,
        "require_coverage": REQUIRE_COVERAGE,
        "endpoint_range_tolerance": ENDPOINT_RANGE_TOL,
        "temperature_center_K": T_CENTER_K,
        "temperature_tolerance_K": T_TOL_K,
        "solvent_molar_volumes_mL": dict(SOLVENT_MOLAR_VOLUME_ML),
        "fit": "unbounded linear least squares; fitted logS1, logS2, J0; J1=0",
        "synergy_thresholds": list(SYNERGY_THRESHOLDS),
        "pair_threshold": PLOT_THRESHOLD,
        "D_bin_width": D_BIN_WIDTH,
        "D_last_bin_min": D_LAST_BIN_MIN,
        "pair_minimum_distinct_solutes": MIN_SOLUTES_PER_CELL,
        "pair_top_solvents": 18,
    }


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cache_key(snapshot_sha256):
    payload = {
        "snapshot_sha256": snapshot_sha256,
        "settings": analysis_settings(),
        "original_producer_sha256": ORIGINAL_PRODUCER_SHA256,
    }
    return (
        "native-original|"
        + hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()
    )


def load_analysis(snapshot_path, cache_path=None):
    """Return ``(systems, evidence)`` from a valid cache or original curve fits.

    A missing cache is created if requested. An existing unreadable, incomplete,
    or differently keyed cache raises rather than silently refitting/overwriting.
    Caches bind the snapshot bytes and analysis settings. No accepted scientific
    inputs are edited.
    """
    snapshot_path = Path(snapshot_path)
    snapshot_sha256 = _sha256(snapshot_path)
    key = _cache_key(snapshot_sha256)
    cache = Path(cache_path) if cache_path is not None else None
    cache_identity = None
    if cache is not None and cache.exists():
        cached = pd.read_csv(cache, low_memory=False)
        required = set(REQUIRED_COLUMNS) | {"n_points", "_cache_key"}
        missing = sorted(required - set(cached.columns))
        if missing or cached.empty:
            raise ValueError(
                f"Incomplete original analytical cache: missing={missing}, rows={len(cached)}"
            )
        keys = cached["_cache_key"].astype(str).unique()
        if len(keys) != 1 or keys[0] != key:
            raise ValueError(
                "Original analytical cache settings/source identity mismatch"
            )
        cache_identity = "sha256"
        systems = cached.drop(columns="_cache_key")
    else:
        systems = build_synergy_table(str(snapshot_path))
        if systems.empty:
            raise ValueError("No systems survived the original JA filters")
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            saved = systems.copy()
            saved["_cache_key"] = key
            # Exclusive creation preserves any concurrently supplied evidence.
            with cache.open("x") as stream:
                saved.to_csv(stream, index=False)
    evidence = {
        "snapshot_path": str(snapshot_path),
        "snapshot_sha256": snapshot_sha256,
        "original_producer_sha256": ORIGINAL_PRODUCER_SHA256,
        "settings": analysis_settings(),
        "cache_path": str(cache) if cache is not None else None,
        "cache_sha256": _sha256(cache) if cache is not None else None,
        "cache_loaded": cache_identity is not None,
        "cache_identity": cache_identity,
        "n_systems": len(systems),
        "n_solutes": int(systems["SMILES_Solute"].nunique()),
        "n_points": int(systems["n_points"].sum()),
        "systems_csv_sha256": hashlib.sha256(
            systems.to_csv(index=False).encode()
        ).hexdigest(),
        "interpretation": "descriptive in-sample JA fits, not out-of-sample predictions",
    }
    return systems, evidence


def summarize(
    systems,
    *,
    n_top=18,
    min_solutes=MIN_SOLUTES_PER_CELL,
    syn_cut=PLOT_THRESHOLD,
    use_conditional=True,
):
    """Return original ``(prevalence, heatmap, pairs)`` numerical summaries.

    Prevalence counts curves, with Wilson intervals and >=5 curves per D bin.
    Pairs collapse each solute's temperatures to one median logR first. Extent
    in the pair table is UNCONDITIONAL; the heatmap's ``extent`` is conditional
    on gate-open solutes by default. ``visible`` contains only the lower half;
    numerical heatmap matrices are symmetric. Axis ordering is by occurrence.
    """
    prevalence = _prevalence_table_equal_width(systems)
    df = systems.loc[
        np.isfinite(systems["D"].astype(float))
        & np.isfinite(systems["J0_fit"].astype(float))
    ].reset_index(drop=True)
    logR = closed_form_S(df["J0_fit"].to_numpy(float), df["D"].to_numpy(float))
    n1, n2 = _solvent_labels(df)
    counts = pd.Series(np.concatenate([n1, n2])).value_counts()
    axis = list(counts.head(n_top).index)
    pos = {name: index for index, name in enumerate(axis)}
    k = len(axis)
    keep = np.array([(a in pos) and (b in pos) for a, b in zip(n1, n2)], dtype=bool)
    sysdf = pd.DataFrame(
        {
            "a": n1[keep],
            "b": n2[keep],
            "logR": logR[keep],
            "solute": df.loc[keep, "SMILES_Solute"].values,
        }
    )
    sysdf["i"] = sysdf["a"].map(pos)
    sysdf["j"] = sysdf["b"].map(pos)
    sysdf = sysdf[sysdf["i"] != sysdf["j"]].copy()
    sysdf["lo"] = np.minimum(sysdf["i"], sysdf["j"])
    sysdf["hi"] = np.maximum(sysdf["i"], sysdf["j"])
    per_sol = (
        sysdf.groupby(["lo", "hi", "solute"])
        .agg(logR=("logR", "median"), n_sys=("logR", "size"))
        .reset_index()
    )
    per_sol["syn"] = (10.0 ** per_sol["logR"]) > syn_cut
    per_sol["gate"] = per_sol["logR"] > 1e-12
    rate = np.full((k, k), np.nan)
    ext = np.full((k, k), np.nan)
    ext_all = np.full((k, k), np.nan)
    nsol = np.zeros((k, k), dtype=int)
    nsys = np.zeros((k, k), dtype=int)
    for (lo, hi), group in per_sol.groupby(["lo", "hi"]):
        values = (
            group.loc[group["gate"], "logR"].values
            if use_conditional
            else group["logR"].values
        )
        extent = float(np.median(values)) if len(values) else np.nan
        for i, j in ((lo, hi), (hi, lo)):
            rate[i, j] = float(group["syn"].mean())
            ext[i, j] = extent
            ext_all[i, j] = float(np.median(group["logR"].values))
            nsol[i, j] = len(group)
            nsys[i, j] = int(group["n_sys"].sum())
    visible = (nsol >= min_solutes) & np.isfinite(rate)
    alive = visible.any(axis=1)
    idx_keep = np.flatnonzero(alive)
    axis = [axis[i] for i in idx_keep]
    sl = np.ix_(idx_keep, idx_keep)
    rate, ext, ext_all = rate[sl], ext[sl], ext_all[sl]
    nsol, nsys, visible = nsol[sl], nsys[sl], visible[sl]
    visible &= ~np.triu(np.ones((len(axis), len(axis)), dtype=bool), k=0)
    hm = {
        "axis": axis,
        "rate": rate,
        "extent": ext,
        "extent_all": ext_all,
        "n_solutes": nsol,
        "n_systems": nsys,
        "visible": visible,
    }
    ii, jj = np.where(visible & np.isfinite(rate) & np.isfinite(ext_all))
    pairs = pd.DataFrame(
        {
            "solvent_1": [str(axis[a]) for a in ii],
            "solvent_2": [str(axis[b]) for b in jj],
            "P_syn": rate[ii, jj],
            "med_logR": ext_all[ii, jj],
            "n_solutes": nsol[ii, jj],
            "N": nsys[ii, jj],
        }
    )
    pairs["R_fold"] = 10.0 ** pairs["med_logR"]
    pairs["pair"] = (
        pairs["solvent_1"].astype(str) + " / " + pairs["solvent_2"].astype(str)
    )
    if len(pairs) >= 2:
        correlation = spearmanr(pairs["P_syn"], pairs["med_logR"])
        pairs.attrs["spearman_rho"] = float(correlation.statistic)
        pairs.attrs["spearman_pvalue"] = float(correlation.pvalue)
    return prevalence, hm, pairs
