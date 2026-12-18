"""Stateless, tabular inference for MSol deployment."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from msol.constants import ENDPOINT_COLUMNS_SRC, J_FIT_BOUND, TEMPERATURE
from msol.jouyban_acree import fit_ja_j0_from_point, ja_logS
from msol.utils import canonicalize_smiles

REQUIRED_COLUMNS = (
    "solute_smiles",
    "solvent_smiles_1",
)


def normalize_request_rows(rows: pd.DataFrame | list[dict[str, Any]]) -> pd.DataFrame:
    """Validate rows and put solvents, fractions, and supplied endpoints in order.

    ``solvent_smiles_2`` and ``mole_fraction_1`` are required for binary rows and
    must both be omitted (or null) for pure rows. Optional inputs are
    ``mole_fraction_2``, ``temperature_K``, ``logS1``, ``logS2``,
    ``midpoint_logS``, ``midpoint_fraction_1``, and ``support_endpoints``. The latter is a list of
    ``{"solvent_smiles": ..., "logS": ...}`` mappings used for request-local
    endpoint anchoring.
    """
    frame = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    frame = frame.reset_index(drop=True).copy()
    if frame.empty:
        return frame
    if "support_endpoints_json" in frame:
        if "support_endpoints" in frame:
            raise ValueError(
                "provide only one of support_endpoints or support_endpoints_json"
            )
        frame["support_endpoints"] = frame["support_endpoints_json"].map(
            lambda value: json.loads(value) if pd.notna(value) and value else []
        )
    for column in ("solute_smiles", "solvent_smiles_1"):
        frame[column] = frame[column].map(
            lambda value: canonicalize_smiles(value, errors="error")
        )
    if "solvent_smiles_2" not in frame:
        frame["solvent_smiles_2"] = None
    if "mole_fraction_1" not in frame:
        frame["mole_fraction_1"] = np.nan
    pure = frame["solvent_smiles_2"].isna()
    if frame.loc[~pure, "mole_fraction_1"].isna().any():
        raise ValueError("mole_fraction_1 is required for binary rows")
    if frame.loc[pure, "mole_fraction_1"].notna().any():
        raise ValueError("mole_fraction_1 must be omitted for pure rows")
    frame.loc[~pure, "solvent_smiles_2"] = frame.loc[~pure, "solvent_smiles_2"].map(
        lambda value: canonicalize_smiles(value, errors="error")
    )
    f1 = pd.to_numeric(frame["mole_fraction_1"], errors="raise").fillna(1.0)
    f1 = f1.to_numpy(float)
    if not np.isfinite(f1).all() or ((f1 < 0) | (f1 > 1)).any():
        raise ValueError("mole_fraction_1 must be finite and between 0 and 1")
    if "mole_fraction_2" in frame:
        f2 = pd.to_numeric(frame["mole_fraction_2"], errors="raise")
        if f2.loc[pure].notna().any():
            raise ValueError("mole_fraction_2 must be omitted for pure rows")
        f2 = f2.fillna(0.0).to_numpy(float)
        if not np.allclose(f1[~pure] + f2[~pure], 1.0, atol=1e-6):
            raise ValueError("mole fractions must sum to 1")
    else:
        f2 = 1.0 - f1
    frame["temperature_K"] = pd.to_numeric(
        frame.get("temperature_K", TEMPERATURE), errors="raise"
    )
    if not np.isfinite(frame["temperature_K"].to_numpy(float)).all():
        raise ValueError("temperature_K must be finite")

    swap = ~pure & (frame["solvent_smiles_1"] > frame["solvent_smiles_2"])
    if (~pure & (frame["solvent_smiles_1"] == frame["solvent_smiles_2"])).any():
        raise ValueError("solvent_smiles_1 and solvent_smiles_2 must be distinct")
    first = frame["solvent_smiles_1"].copy()
    second = frame["solvent_smiles_2"].copy()
    frame["solvent_smiles_1"] = first.where(~swap, second)
    frame["solvent_smiles_2"] = second.where(~swap, first)
    frame["mole_fraction_1"] = np.where(swap, f2, f1)
    frame["mole_fraction_2"] = np.where(pure, 0.0, 1.0 - frame["mole_fraction_1"])
    for column in ("logS1", "logS2"):
        if column not in frame:
            frame[column] = np.nan
    endpoint_1 = pd.to_numeric(frame["logS1"], errors="coerce").copy()
    endpoint_2 = pd.to_numeric(frame["logS2"], errors="coerce").copy()
    frame["logS1"] = endpoint_1.where(~swap, endpoint_2)
    frame["logS2"] = endpoint_2.where(~swap, endpoint_1)
    if "midpoint_fraction_1" in frame:
        midpoint_fraction = pd.to_numeric(
            frame["midpoint_fraction_1"], errors="coerce"
        ).to_numpy(float)
        supplied_midpoint = (
            pd.to_numeric(
                frame.get("midpoint_logS", pd.Series(np.nan, index=frame.index)),
                errors="coerce",
            )
            .notna()
            .to_numpy()
        )
        if (
            not np.isfinite(midpoint_fraction[supplied_midpoint]).all()
            or (
                (midpoint_fraction[supplied_midpoint] <= 0)
                | (midpoint_fraction[supplied_midpoint] >= 1)
            ).any()
        ):
            raise ValueError("midpoint_fraction_1 must be finite and between 0 and 1")
        frame["midpoint_fraction_1"] = np.where(
            swap, 1.0 - midpoint_fraction, midpoint_fraction
        )
    frame["is_pure_system"] = pure
    frame["solvent_system"] = [
        (solvent_1,) if is_pure else (solvent_1, solvent_2)
        for solvent_1, solvent_2, is_pure in zip(
            frame["solvent_smiles_1"], frame["solvent_smiles_2"], pure, strict=True
        )
    ]
    return frame


def _raw_endpoints(endpoint_model, pairs, temperature):
    method = getattr(endpoint_model, "predict_raw_endpoints", None)
    if method is None:
        method = getattr(endpoint_model, "_predict_raw", None)
    if method is None:
        raise TypeError("endpoint_model must expose predict_raw_endpoints")
    return method(pairs, temperature)


@dataclass
class MSolServingModel:
    """Loaded models plus a stateless DataFrame-to-DataFrame prediction API."""

    model: Any
    endpoint_model: Any | None = None

    @classmethod
    def load(cls, model_path: str | Path, endpoint_path: str | Path | None = None):
        """Load artifacts created by ``MSol.save`` and ``AutoGluonEndpoint.save``."""
        from msol.models import AutoGluonEndpoint, MSol

        model_path = Path(model_path)
        if endpoint_path is None:
            nested_endpoint = model_path / "endpoint_autogluon"
            if nested_endpoint.is_dir():
                endpoint_path = nested_endpoint
        model = MSol.load(model_path)
        endpoint = AutoGluonEndpoint.load(endpoint_path) if endpoint_path else None
        return cls(model, endpoint)

    def predict(self, rows: pd.DataFrame | list[dict[str, Any]]) -> pd.DataFrame:
        """Return one prediction and endpoint/J diagnostics per input row."""
        frame = normalize_request_rows(rows)
        if frame.empty:
            return pd.DataFrame(index=frame.index)
        raw: dict[tuple[str, str, float], float] = {}
        needed = []
        for row in frame.itertuples():
            endpoints = [(row.solvent_smiles_1, row.logS1)]
            if not row.is_pure_system:
                endpoints.append((row.solvent_smiles_2, row.logS2))
            for solvent, supplied in endpoints:
                if not np.isfinite(supplied):
                    needed.append(
                        (row.solute_smiles, solvent, float(row.temperature_K))
                    )
        support: dict[tuple[str, str, float], float] = {}
        if "support_endpoints" in frame:
            for row in frame.itertuples():
                points = row.support_endpoints
                if points is None or (isinstance(points, float) and np.isnan(points)):
                    continue
                if not isinstance(points, (list, tuple)):
                    raise ValueError("support_endpoints must be a list of mappings")
                for point in points:
                    solvent = canonicalize_smiles(
                        point["solvent_smiles"], errors="error"
                    )
                    support[(row.solute_smiles, solvent, float(row.temperature_K))] = (
                        float(point["logS"])
                    )
        if needed and self.endpoint_model is None:
            raise ValueError("Missing endpoints require an endpoint_model artifact")
        by_temperature: dict[float, set[tuple[str, str]]] = {}
        for solute, solvent, temperature in needed:
            by_temperature.setdefault(temperature, set()).add((solute, solvent))
        for temperature, pairs in by_temperature.items():
            for pair, value in _raw_endpoints(
                self.endpoint_model, sorted(pairs), temperature
            ).items():
                raw[(*pair, temperature)] = float(value)

        endpoints_1, endpoints_2, sources = [], [], []
        for row in frame.itertuples():
            values = []
            supplied_count = 0
            endpoints = [(row.solvent_smiles_1, row.logS1)]
            if not row.is_pure_system:
                endpoints.append((row.solvent_smiles_2, row.logS2))
            for solvent, supplied in endpoints:
                if np.isfinite(supplied):
                    values.append(float(supplied))
                    supplied_count += 1
                elif (row.solute_smiles, solvent, float(row.temperature_K)) in support:
                    values.append(
                        support[(row.solute_smiles, solvent, float(row.temperature_K))]
                    )
                    supplied_count += 1
                else:
                    values.append(
                        raw[(row.solute_smiles, solvent, float(row.temperature_K))]
                    )
            endpoints_1.append(values[0])
            endpoints_2.append(np.nan if row.is_pure_system else values[1])
            if row.is_pure_system:
                sources.append("supplied" if supplied_count else "autogluon_raw")
            else:
                sources.append(
                    "supplied"
                    if supplied_count == 2
                    else "mixed"
                    if supplied_count
                    else "autogluon"
                )

        endpoint_columns = tuple(
            getattr(self.model, "endpoint_columns", ENDPOINT_COLUMNS_SRC)
        )
        binary = ~frame["is_pure_system"].to_numpy(bool)
        j0 = np.full(len(frame), np.nan)
        j1 = np.full(len(frame), np.nan)
        j2 = np.full(len(frame), np.nan)
        if binary.any():
            model_frame = frame.loc[binary].copy()
            model_frame[endpoint_columns[0]] = np.asarray(endpoints_1)[binary]
            model_frame[endpoint_columns[1]] = np.asarray(endpoints_2)[binary]
            features = self.model.featurize(model_frame, fit=False)
            predicted_j0, predicted_j1 = self.model.predict_j(features)
            j0[binary] = np.asarray(predicted_j0, dtype=float)
            j1[binary] = np.asarray(predicted_j1, dtype=float)
            j2_pred = getattr(self.model, "predict_j2", lambda _: None)(features)
            j2[binary] = 0.0 if j2_pred is None else np.asarray(j2_pred, dtype=float)
        midpoint_calibrated = np.zeros(len(frame), dtype=bool)
        if "midpoint_logS" in frame:
            midpoint = pd.to_numeric(frame["midpoint_logS"], errors="coerce").to_numpy()
            for index in np.flatnonzero(binary & np.isfinite(midpoint)):
                midpoint_fraction = (
                    float(frame.loc[index, "midpoint_fraction_1"])
                    if "midpoint_fraction_1" in frame
                    else 0.5
                )
                calibrated_j0 = fit_ja_j0_from_point(
                    midpoint_fraction,
                    midpoint[index],
                    endpoints_1[index],
                    endpoints_2[index],
                    j1[index],
                )
                if abs(calibrated_j0) <= J_FIT_BOUND:
                    j0[index] = calibrated_j0
                    midpoint_calibrated[index] = True
        logS = np.asarray(endpoints_1).copy()
        logS[binary] = ja_logS(
            frame.loc[binary, "mole_fraction_1"].to_numpy(float),
            np.asarray(endpoints_1)[binary],
            np.asarray(endpoints_2)[binary],
            j0[binary],
            j1[binary],
            j2[binary],
        )
        output = pd.DataFrame(
            {
                "logS_log10_mol_L": logS,
                "solubility_mol_L": np.power(10.0, logS),
                "endpoint_logS_1": endpoints_1,
                "endpoint_logS_2": endpoints_2,
                "endpoint_source": sources,
                "is_pure_system": frame["is_pure_system"],
                "endpoint_anchor_offset": 0.0,
                "J0": j0,
                "J1": j1,
                "J2": j2,
                "midpoint_calibrated": midpoint_calibrated,
                "canonical_solvent_1": frame["solvent_smiles_1"],
                "canonical_solvent_2": frame["solvent_smiles_2"],
                "canonical_fraction_1": frame["mole_fraction_1"],
            },
            index=frame.index,
        )
        return output.astype(object).where(pd.notna(output), None)


def load_serving_model(model_path, endpoint_path=None) -> MSolServingModel:
    """Public convenience wrapper for loading a deployable artifact pair."""
    return MSolServingModel.load(model_path, endpoint_path)


__all__ = ["MSolServingModel", "load_serving_model", "normalize_request_rows"]
