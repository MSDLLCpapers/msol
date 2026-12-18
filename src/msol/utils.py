import warnings
from contextlib import ContextDecorator
from functools import lru_cache
from pathlib import Path
from typing import Literal

import chemicals
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors

from msol.constants import (
    MOLE_FRACTION_COLUMNS_3,
    SOLVENT_SMILES_COLUMNS_3,
    VOLUME_FRACTION_COLUMNS,
    WEIGHT_FRACTION_COLUMNS,
)


class DisableRDKitLogs(ContextDecorator):
    """
    Taken from moleculeresolver

    A context manager for disabling RDKit logging
    based on https://github.com/rdkit/rdkit/issues/2320#issuecomment-731261149

    This class allows for temporary suppression of RDKit log messages at various levels
    (error, warning, info, debug) to reduce noise in the output during specific operations.

    Attributes:
        previous_status (dict): The log status before entering the context manager.
        desired_status (dict): The log status desired during the context manager's execution.
    """

    def __init__(
        self,
        mute_errors: bool = True,
        mute_warning: bool = True,
        mute_info: bool = True,
        mute_debug: bool = True,
    ) -> None:
        """
        Initializes the disabling_rdkit_logger context manager.

        Args:
            mute_errors (bool): If True, suppress error messages. Defaults to True.
            mute_warning (bool): If True, suppress warning messages. Defaults to True.
            mute_info (bool): If True, suppress info messages. Defaults to True.
            mute_debug (bool): If True, suppress debug messages. Defaults to True.
        """

        self.previous_status = self._get_log_status()

        self.desired_status = {
            "rdApp.error": not mute_errors,
            "rdApp.warning": not mute_warning,
            "rdApp.debug": not mute_debug,
            "rdApp.info": not mute_info,
        }

    def _get_log_status(self) -> dict[str, bool]:
        """
        Get the current log status of RDKit logs.

        Returns:
            dict[str, bool]: A dictionary indicating the log status (enabled/disabled) for each log level.
        """
        log_status = rdBase.LogStatus()
        log_status = {
            st.split(":")[0]: st.split(":")[1] for st in log_status.split("\n")
        }
        log_status = {k: v == "enabled" for k, v in log_status.items()}
        return log_status

    def _apply_log_status(self, log_status: dict[str, bool]) -> None:
        """
        Apply an RDKit log status.

        Args:
            log_status (dict[str, bool]): A dictionary with log levels as keys and their desired status (True/False) as values.
        """
        for k, v in log_status.items():
            if v:
                rdBase.EnableLog(k)
            else:
                rdBase.DisableLog(k)

    def __enter__(self) -> "DisableRDKitLogs":
        """
        Enter the runtime context related to this object.

        Applies the desired log status when entering the context.

        Returns:
            disabling_rdkit_logger: The context manager itself.
        """
        self._apply_log_status(self.desired_status)
        return self

    def __exit__(self, exception_type, exception_value, exception_traceback) -> None:
        """
        Exit the runtime context related to this object.

        Restores the previous log status when exiting the context.
        """
        self._apply_log_status(self.previous_status)


@lru_cache
def canonicalize_smiles(
    smiles: str | None, errors: Literal["error", "warn", "ignore"] = "warn"
) -> str:
    if smiles is None or smiles == np.nan or smiles == "nan":
        return smiles

    failed = False
    canon_smiles = None
    with DisableRDKitLogs(
        mute_errors=True, mute_warning=True, mute_info=True, mute_debug=True
    ):
        try:
            canon_smiles = Chem.CanonSmiles(smiles)
        except Exception:
            failed = True
    if canon_smiles is None:
        failed = True
    message = f"Received invalid SMILES string {smiles}."
    if failed and errors == "error":
        raise ValueError(message)
    elif failed and errors == "warn":
        warnings.warn(message)
        canon_smiles = smiles
    return canon_smiles


@lru_cache
def get_mw(smiles: str) -> float:
    """Calculate molecular weight from SMILES string.

    Parameters
    ----------
    smiles : str
        SMILES string representing the molecule

    Returns
    -------
    float
        Exact molecular weight in g/mol
    """
    if smiles is None or pd.isna(smiles):
        return np.nan
    mol = Chem.MolFromSmiles(smiles)
    return Descriptors.ExactMolWt(mol) if mol else np.nan


@lru_cache
def _read_solvent_data():
    data_path = Path(__file__).parent / "data"
    try:
        rho_df = pd.read_csv(data_path / "densities.csv")
    except Exception as e:
        print("Failed to load rho_df:", e)
    try:
        solvent_df = pd.read_csv(data_path / "solvent_data.csv")
    except Exception as e:
        print("Failed to load solvent_df:", e)

    rho_df["Density_g/cm^3"] = pd.to_numeric(rho_df["Density_g/cm^3"], errors="coerce")
    avg_rho_df = (
        rho_df[["Solvent", "Temperature_K", "SMILES_Solvent", "Density_g/cm^3"]]
        .rename(
            columns={
                "Density_g/cm^3": "density_g_cm3",
                "SMILES_Solvent": "solvent_smiles",
            }
        )
        .dropna(subset=["density_g_cm3"])
        .groupby(["Solvent", "solvent_smiles", "Temperature_K"])
        .agg(["mean", "std"])
        .reset_index()
    )
    avg_rho_df["solvent_smiles"] = avg_rho_df["solvent_smiles"].apply(
        canonicalize_smiles
    )
    avg_rho_df.columns = [
        "_".join(a).rstrip("_") for a in avg_rho_df.columns.to_flat_index()
    ]

    params_df = chemicals.volume.rho_data_Perry_8E_105_l.reset_index()
    params_df = params_df.merge(
        solvent_df[["CAS", "smiles"]],
        on="CAS",
        how="left",
    )
    params_df = params_df[
        params_df["smiles"].notna() & (params_df["smiles"].str.strip() != "")
    ]

    params_df["smiles"] = params_df["smiles"].apply(canonicalize_smiles)
    params_df = params_df[
        params_df["smiles"].notna()
        & (params_df["smiles"].astype(str).str.strip() != "")
    ]
    return avg_rho_df, params_df


# @lru_cache(maxsize=1024)
def get_density(
    row: pd.Series,
    solvent_col: str,
    mw_column: str,
    temperature_column: str = "temperature",
    check_temperature: bool = False,
):
    if row[solvent_col] is None or pd.isna(row[solvent_col]):
        return np.nan
    avg_rho_df, params_df = _read_solvent_data()

    temp = row[temperature_column]
    solvent_smiles = canonicalize_smiles(row[solvent_col], errors="error")

    if solvent_smiles == "O":  # Water
        # From DDBST
        A, B, C, D = 0.14395, 0.0112, 649.727, 0.05107
        return A / (B ** (1 + (1 - temp / C) ** D)) * 1e-3
    if solvent_smiles == "CN1CCCC1=O":  # NMP
        # From DDBST
        A, B, C, D = 68.627, 0.226983, 1432.72, 0.824072
        return A / (B ** (1 + (1 - temp / C) ** D)) * 1e-3
    if solvent_smiles == "CC1CCCO1":  # 2-methyl THF:
        if np.abs(temp - 298.15) > 1:
            msg = f"2-methyl THF density only valid at 25°C (given {temp}K)"
            if check_temperature:
                raise ValueError(msg)
            else:
                warnings.warn(msg)
        return 0.854
    if solvent_smiles == "Cc1ccccc1":  # Toluene
        if np.abs(temp - 298.15) > 1:
            msg = f"Toluene density only valid at 25°C (given {temp}K)"
            if check_temperature:
                raise ValueError(msg)
            else:
                warnings.warn(msg)
        return 0.862
    if solvent_smiles == "COCCOC":  # DME
        if np.abs(temp - 298.15) > 1:
            msg = f"DME density only valid at 25°C (given {temp}K)"
            if check_temperature:
                raise ValueError(msg)
            else:
                warnings.warn(msg)
        return 0.868
    bigsol_solv_rho_df = avg_rho_df[avg_rho_df["solvent_smiles"] == solvent_smiles]
    dippr_df = params_df[params_df["smiles"] == solvent_smiles]
    if len(dippr_df) > 0:
        params = dippr_df.iloc[0]
        rho_pred_molar = chemicals.dippr.EQ105(
            T=temp,
            A=params["C1"],
            B=params["C2"],
            C=params["C3"],
            D=params["C4"],
        )
        mw = row[mw_column]
        return rho_pred_molar * mw * 1e-6
    elif len(bigsol_solv_rho_df) > 0:
        return np.interp(
            temp,
            bigsol_solv_rho_df["Temperature_K"],
            bigsol_solv_rho_df["density_g_cm3_mean"],
        )
    else:
        return np.nan


def get_solvent_systems(
    df: pd.DataFrame,
    solvent_smiles_columns: list[str],
) -> list[tuple[str]]:
    """Get unique solvent systems from the DataFrame.

    Parameters
    ----------
    df: pd.DataFrame
        DataFrame containing solvent information.
    solvent_smiles_columns: list[str]
        List of column names containing solvent SMILES strings.

    Returns
    -------
    list[str]
        List of solvent systems represented as tuples of SMILES strings.
        Each tuple contains the SMILES strings of the solvents in sorted order.

    """
    # solvent_system_map = {}
    results = []
    for _, row in df[solvent_smiles_columns].iterrows():
        solvent_system = tuple(
            sorted(
                [
                    row[col]
                    for col in solvent_smiles_columns
                    if (row[col] is not None and isinstance(row[col], str))
                ]
            )
        )
        # if solvent_system not in solvent_system_map:
        #     results.append(solvent_system)
        # else:
        results.append(solvent_system)
    return results


@lru_cache
def solvent_name_map() -> dict:
    """Canonical solvent SMILES -> human-readable name (from packaged data).

    Reads ``msol/data/solvent_data.csv`` once (columns ``solvent`` / ``smiles``),
    canonicalizing each SMILES so lookups match the canonical forms used across the
    codebase. Callers fall back to the SMILES on a miss: ``names.get(smiles, smiles)``.
    """
    data_path = Path(__file__).parent / "data" / "solvent_data.csv"
    solvent_df = pd.read_csv(data_path)
    name_by_smiles: dict[str, str] = {}
    for _, row in solvent_df.iterrows():
        smiles = canonicalize_smiles(row["smiles"], errors="ignore")
        if isinstance(smiles, str) and smiles and smiles not in name_by_smiles:
            name_by_smiles[smiles] = str(row["solvent"])
    return name_by_smiles


@lru_cache
def solute_name_map() -> dict:
    """Canonical solute SMILES -> human-readable compound name (from raw data).

    Unlike :func:`solvent_name_map` (packaged with the library), solute names
    aren't shipped in ``msol/data`` -- they're read from the vendored raw
    source CSVs (``constants.RAW_DATA_DIR``, git-ignored, repo-root-relative;
    callers must run from the repo root). Covers ``MixtureSolDB.csv``/``BigSolDBv2.0.csv``
    (``SMILES_Solute``/``Compound_Name``) and ``allen_dataset_raw_drugs.csv``
    (``Canonical_smiles``/``Drug``). Callers fall back to the SMILES (or a
    truncated form of it) on a miss: ``names.get(smiles, smiles)``. Returns an
    empty dict (all lookups miss) if the raw CSVs aren't present locally.
    """
    from msol.constants import RAW_DATA_DIR

    name_by_smiles: dict[str, str] = {}
    sources = [
        ("MixtureSolDB.csv", "SMILES_Solute", "Compound_Name"),
        ("BigSolDBv2.0.csv", "SMILES_Solute", "Compound_Name"),
        ("allen_dataset_raw_drugs.csv", "Canonical_smiles", "Drug"),
    ]
    for filename, smiles_col, name_col in sources:
        path = Path(RAW_DATA_DIR) / filename
        if not path.exists():
            continue
        df = pd.read_csv(path)
        for smiles, name in zip(df[smiles_col], df[name_col]):
            if not isinstance(name, str) or not name:
                continue
            canon = canonicalize_smiles(smiles, errors="ignore")
            if isinstance(canon, str) and canon and canon not in name_by_smiles:
                name_by_smiles[canon] = name
    return name_by_smiles


def merge_solvent_names(
    df: pd.DataFrame,
    solvent_data_path: str | Path,
    solvent_smiles_columns: list[str] = None,
) -> pd.DataFrame:
    solvent_df = pd.read_csv(solvent_data_path)
    solvent_df["smiles"] = solvent_df["smiles"].apply(canonicalize_smiles)
    solvent_df = solvent_df.rename(columns={"solvent": "name"})
    if solvent_smiles_columns is None:
        solvent_smiles_columns = ["solvent_smiles", "solvent2_smiles"]
    for i, col in enumerate(solvent_smiles_columns):
        df = df.merge(
            solvent_df[["name", "smiles"]],
            left_on=col,
            right_on="smiles",
            how="left",
        )
        df = df.rename(columns={"name": f"solvent_name_{i + 1}"})
        df.drop(columns=["smiles"], inplace=True)
    return df


def pack_solvent_slots(df: pd.DataFrame) -> pd.DataFrame:
    """Stably left-pack snapshot solvents and their mole/volume/weight fractions.

    Occupancy is determined by solvent identity, not its fraction: zero-fraction
    endpoint slots stay associated with their solvent. Row order, index, row IDs,
    solvent-system labels and all other metadata are unchanged. Missing fraction
    entries remain missing rather than borrowing an empty slot's zero. This is
    idempotent and never mutates the input; already-packed frames pass through.
    """
    solvents = df.reindex(columns=SOLVENT_SMILES_COLUMNS_3)
    order = np.argsort(solvents.isna().to_numpy(), axis=1, kind="stable")
    changed = (order != np.arange(len(SOLVENT_SMILES_COLUMNS_3))).any(axis=1)
    if not changed.any():
        return df

    out = df.copy()
    families = (
        SOLVENT_SMILES_COLUMNS_3,
        MOLE_FRACTION_COLUMNS_3,
        (*VOLUME_FRACTION_COLUMNS, "volume_fraction_3"),
        (*WEIGHT_FRACTION_COLUMNS, "weight_fraction_3"),
    )
    for columns in families:
        if not any(column in df.columns for column in columns):
            continue
        values = df.reindex(columns=columns).iloc[changed].to_numpy()
        packed = np.take_along_axis(values, order[changed], axis=1)
        for slot, column in enumerate(columns):
            if column not in out.columns:
                if not pd.notna(packed[:, slot]).any():
                    continue
                out[column] = None if columns == SOLVENT_SMILES_COLUMNS_3 else np.nan
            elif columns == SOLVENT_SMILES_COLUMNS_3 and out[column].dtype != object:
                out[column] = out[column].astype(object)
            out.loc[changed, column] = packed[:, slot]
    return out


def add_fractions(
    df: pd.DataFrame,
    solvent_smiles_columns: tuple[str, str] = ("solvent_smiles_1", "solvent_smiles_2"),
    mole_fraction_columns: tuple[str, str] = ("mole_fraction_1", "mole_fraction_2"),
    temperature_column: str = "temperature_K",
    default_temperature: float = 298.15,
) -> pd.DataFrame:
    """Add volume_fraction_1/2 and weight_fraction_1/2 columns derived from mole fractions.

    Uses solvent molecular weights (via :func:`get_mw`) and temperature-dependent densities
    (via :func:`get_density`) to calculate the weight fractions and ideal volume fractions.
    If the fraction columns already exist in ``df``, only missing values are populated.
    """
    s1_col, s2_col = solvent_smiles_columns
    x1_col, x2_col = mole_fraction_columns

    if df.empty or x1_col not in df.columns:
        return df

    out = df.copy()

    # Pre-cache MW for distinct solvents
    unique_solvents = pd.concat([out[s1_col], out[s2_col]]).dropna().unique()
    mw_map = {s: get_mw(s) for s in unique_solvents}

    # Pre-cache density for distinct (solvent, temp) pairs
    temps = (
        out[temperature_column].fillna(default_temperature)
        if temperature_column in out.columns
        else pd.Series(default_temperature, index=out.index)
    )
    p1 = pd.DataFrame({"solv": out[s1_col], "temp": temps}).dropna()
    p2 = pd.DataFrame({"solv": out[s2_col], "temp": temps}).dropna()
    all_pairs = pd.concat([p1, p2]).drop_duplicates()

    density_map = {}
    for _, r in all_pairs.iterrows():
        s, t = r["solv"], float(r["temp"])
        mw = mw_map.get(s)
        row_s = pd.Series({"solv": s, "T": t, "mw": mw})
        density_map[(s, t)] = get_density(
            row_s, "solv", "mw", "T", check_temperature=False
        )

    mw1 = out[s1_col].map(mw_map).to_numpy(dtype=float)
    mw2 = out[s2_col].map(mw_map).to_numpy(dtype=float)
    x1 = pd.to_numeric(out[x1_col], errors="coerce").to_numpy(dtype=float)
    x2 = (
        pd.to_numeric(out[x2_col], errors="coerce").to_numpy(dtype=float)
        if x2_col in out.columns
        else 1.0 - x1
    )

    is_pure1 = np.isnan(x2) | (x2 <= 1e-9) | out[s2_col].isna().to_numpy()
    is_pure2 = ~is_pure1 & ((x1 <= 1e-9) | out[s1_col].isna().to_numpy())

    # Mass calculations
    m1 = np.where(is_pure1, 1.0, np.where(is_pure2, 0.0, np.maximum(0.0, x1) * mw1))
    m2 = np.where(is_pure1, 0.0, np.where(is_pure2, 1.0, np.maximum(0.0, x2) * mw2))
    m_tot = m1 + m2
    w1 = np.where(m_tot > 0, m1 / m_tot, x1)
    w2 = np.where(m_tot > 0, m2 / m_tot, x2)
    w1 = np.where(is_pure1, 1.0, np.where(is_pure2, 0.0, w1))
    w2 = np.where(is_pure1, 0.0, np.where(is_pure2, 1.0, w2))

    # Density lookups
    temp_vals = temps.to_numpy(dtype=float)
    d1 = np.array(
        [density_map.get((s, t), np.nan) for s, t in zip(out[s1_col], temp_vals)],
        dtype=float,
    )
    d2 = np.array(
        [density_map.get((s, t), np.nan) for s, t in zip(out[s2_col], temp_vals)],
        dtype=float,
    )

    # Volume calculations (V = mass / density)
    # If density is unavailable, fall back to mass ratio
    v1_raw = np.where(d1 > 0, m1 / d1, m1)
    v2_raw = np.where(d2 > 0, m2 / d2, m2)
    v_tot = v1_raw + v2_raw
    vol1 = np.where(v_tot > 0, v1_raw / v_tot, w1)
    vol2 = np.where(v_tot > 0, v2_raw / v_tot, w2)
    vol1 = np.where(is_pure1, 1.0, np.where(is_pure2, 0.0, vol1))
    vol2 = np.where(is_pure1, 0.0, np.where(is_pure2, 1.0, vol2))

    out["weight_fraction_1"] = w1
    out["weight_fraction_2"] = w2
    out["volume_fraction_1"] = vol1
    out["volume_fraction_2"] = vol2
    return out
