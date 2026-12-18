"""Query-independent native fitting with deterministic in-memory fitted objects.

Native numerical jobs require SciPy 1.14.1. Query responses never reach a fit;
availability is retained independently for each physical query system.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict
from functools import lru_cache

import numpy as np
import pandas as pd

from msol.constants import (
    CONCENTRATION_COLUMN,
    MOLE_FRACTION_COLUMNS,
    SOLUTE_COLUMN,
    SOLVENT_COLUMNS,
    TEMPERATURE_COLUMN,
    VOLUME_FRACTION_COLUMNS,
)
from msol.utils import canonicalize_smiles, get_mw

_COORDINATES = [
    SOLUTE_COLUMN,
    *SOLVENT_COLUMNS,
    TEMPERATURE_COLUMN,
    *MOLE_FRACTION_COLUMNS,
    *VOLUME_FRACTION_COLUMNS,
]
_TRAINING_COLUMNS = [*_COORDINATES, CONCENTRATION_COLUMN, "fully_dissolved"]
_INFRASTRUCTURE_ERRORS = (ImportError, OSError, MemoryError)


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _hash(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _flags(frame):
    if (
        "fully_dissolved" not in frame
        or not frame["fully_dissolved"]
        .map(lambda value: isinstance(value, (bool, np.bool_)))
        .all()
    ):
        raise ValueError("Fully dissolved flags must be nonmissing booleans")


def _training_points(visible_pure, intermediate, *, solute=None):
    """Exact pure medians plus each artificial bound; natural omissions audited.

    Exact replicates collapse once per solvent/isotherm, retaining the inherited
    median-log protocol. Artificial bounds are independent likelihood rows and
    are never included in a median. Naturally censored pure observations remain
    omitted by the inherited observed-support protocol.
    """
    from msol.measurement_support import pure_support_points

    identities = set(visible_pure.get(SOLUTE_COLUMN, [])) | set(
        intermediate.get(SOLUTE_COLUMN, [])
    )
    if solute is not None:
        identities.add(solute)
    if len(identities) != 1:
        raise ValueError("A fit requires support from exactly one solute")
    solute = next(iter(identities))
    measured, contributor_rows = {}, []
    audit = {
        "n_exact_pure_rows": 0,
        "n_artificial_pure_bounds": 0,
        "n_natural_pure_bounds_omitted": 0,
    }
    if len(visible_pure):
        _flags(visible_pure)
        if "row_id" not in visible_pure or visible_pure.row_id.isna().any():
            raise ValueError("Original pure row identities are required")
        if visible_pure.row_id.duplicated().any():
            raise ValueError("Duplicate pure support row identity")
        concentrations = visible_pure[CONCENTRATION_COLUMN].to_numpy(float)
        if not np.isfinite(concentrations).all() or (concentrations <= 0).any():
            raise ValueError("Pure concentrations must be positive and finite")
        exact = visible_pure.loc[~visible_pure.fully_dissolved]
        audit["n_exact_pure_rows"] = len(exact)
        for key, group in exact.groupby(
            [SOLUTE_COLUMN, SOLVENT_COLUMNS[0], TEMPERATURE_COLUMN], sort=True
        ):
            measured[key] = float(np.median(np.log10(group[CONCENTRATION_COLUMN])))
            contributor_rows.append(group.row_id.astype(str).tolist())
    pure = pure_support_points(solute, measured)
    pure[VOLUME_FRACTION_COLUMNS[0]] = 1.0
    pure[VOLUME_FRACTION_COLUMNS[1]] = 0.0
    pure["fully_dissolved"] = False
    pure["censoring_origin"] = "none"
    pure["contributor_row_ids"] = [_json(ids) for ids in contributor_rows]
    pure["row_id"] = ["pure-median:" + _hash(ids) for ids in contributor_rows]
    if len(visible_pure):
        censored = visible_pure.loc[visible_pure.fully_dissolved]
        origin = censored.get(
            "censoring_origin", pd.Series("natural", index=censored.index)
        )
        artificial = censored.loc[origin.eq("artificial_100gL")].copy()
        invalid = set(origin) - {"natural", "artificial_100gL"}
        if invalid:
            raise ValueError(
                "Censored pure support requires an explicit censoring origin"
            )
        audit["n_natural_pure_bounds_omitted"] = int(origin.eq("natural").sum())
        audit["n_artificial_pure_bounds"] = len(artificial)
        if len(artificial):
            artificial[SOLVENT_COLUMNS[1]] = artificial[SOLVENT_COLUMNS[0]]
            for columns in (MOLE_FRACTION_COLUMNS, VOLUME_FRACTION_COLUMNS):
                artificial[columns[0]], artificial[columns[1]] = 1.0, 0.0
            artificial["contributor_row_ids"] = artificial.row_id.map(
                lambda x: _json([str(x)])
            )
            artificial["logS"] = np.log10(
                artificial[CONCENTRATION_COLUMN].to_numpy(float)
            )
            artificial["f1"] = 1.0
            artificial["solvent_system"] = artificial[SOLVENT_COLUMNS[0]].map(
                lambda solvent: repr((solvent, solvent))
            )
            pure = pd.concat([pure, artificial[pure.columns]], ignore_index=True)
    if len(intermediate):
        _flags(intermediate)
        binary = intermediate[_TRAINING_COLUMNS].copy()
        binary["row_id"] = intermediate.row_id.astype(str).to_numpy()
        binary["contributor_row_ids"] = binary.row_id.map(lambda x: _json([x]))
        binary["censoring_origin"] = intermediate.get(
            "censoring_origin",
            pd.Series(
                np.where(intermediate.fully_dissolved, "natural", "none"),
                index=intermediate.index,
            ),
        ).to_numpy()
    else:
        binary = pure.iloc[:0].copy()
    points = pd.concat([pure, binary], ignore_index=True)
    points["fully_dissolved"] = points["fully_dissolved"].astype(bool)
    points.attrs["pure_support_audit"] = audit
    points.attrs["solute_smiles"] = solute
    return points, len(pure)


def _model(series, config):
    if series == "Lovette":
        from msol.models.lovette import Lovette

        return Lovette(**config)
    if series == "UNIFAC":
        from msol.models.unifac import Unifac

        return Unifac(**config)
    raise ValueError(f"Unknown native series: {series}")


def figure3_model_config(series):
    config = {"fully_dissolved_column": "fully_dissolved", "mask_fully_dissolved": True}
    if series == "Lovette":
        config.update(
            ensemble=False,
            solubility_in_mols=False,
            max_solubility=None,
            mole_fraction_columns=VOLUME_FRACTION_COLUMNS,
        )
    elif series != "UNIFAC":
        raise ValueError(f"Unknown native series: {series}")
    return config


def _validate_coordinates(frame, *, require_volume=False):
    required = [
        SOLUTE_COLUMN,
        *SOLVENT_COLUMNS,
        TEMPERATURE_COLUMN,
        *MOLE_FRACTION_COLUMNS,
    ]
    if require_volume:
        required += list(VOLUME_FRACTION_COLUMNS)
    missing = set(required) - set(frame)
    if missing:
        raise ValueError(f"Missing physical coordinates: {sorted(missing)}")
    temperatures = frame[TEMPERATURE_COLUMN].to_numpy(float)
    if not np.isfinite(temperatures).all():
        raise ValueError("Temperatures must be finite")
    for columns in (MOLE_FRACTION_COLUMNS, VOLUME_FRACTION_COLUMNS):
        if set(columns).issubset(frame):
            values = frame[list(columns)].to_numpy(float)
            if (
                not np.isfinite(values).all()
                or (values < 0).any()
                or (values > 1).any()
                or not np.allclose(values.sum(axis=1), 1)
            ):
                raise ValueError("Invalid physical fractions")


def _records(frame, columns):
    selected = frame.loc[:, [column for column in columns if column in frame]]
    records = []
    for record in selected.to_dict("records"):
        records.append(
            {
                key: value.item() if isinstance(value, np.generic) else value
                for key, value in record.items()
            }
        )
    # Python's JSON float serialization retains the exact round-trip value;
    # pandas.to_json(double_precision=15) does not bind every input bit.
    return json.loads(_json(records))


def _diagnostic_value(value):
    if isinstance(value, dict):
        return {str(key): _diagnostic_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_diagnostic_value(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def native_fit_identity(series, training_points, *, model_config, support_row_ids):
    """Lean actual-input key and the established contributor/configuration seed."""
    configuration = asdict(_model(series, model_config))
    ids = [str(value) for value in support_row_ids]
    if len(ids) != len(set(ids)) or any(not value for value in ids):
        raise ValueError("Original contributor identities must be unique and nonempty")
    seed_payload = json.dumps([series, sorted(ids), configuration], sort_keys=True)
    seed = int.from_bytes(hashlib.sha256(seed_payload.encode()).digest()[:4], "big")
    identity = {
        "series": series,
        "configuration": configuration,
        "support_row_ids": ids,
        "training_points": _records(
            training_points, [*_TRAINING_COLUMNS, "contributor_row_ids", "row_id"]
        ),
        "optimization_seed": seed,
    }
    identity = json.loads(_json(identity))
    return identity, _hash(identity)


@lru_cache(maxsize=8)
def _hansen_coverage():
    from msol.models.lovette import SOLVENT_PARAMETERS_PATH

    return frozenset(
        pd.read_csv(SOLVENT_PARAMETERS_PATH).smiles.map(canonicalize_smiles)
    )


def _missing_solvents(model, series, frame):
    # A zero-fraction solvent does not participate in the physical composition.
    fractions = model.mole_fraction_columns
    solvents = set()
    for column, fraction in zip(model.solvent_smiles_columns, fractions, strict=True):
        solvents.update(frame.loc[frame[fraction].gt(0), column])
    if series == "Lovette":
        covered = _hansen_coverage()
        return sorted(s for s in solvents if canonicalize_smiles(s) not in covered)
    return sorted(s for s in solvents if not model._fragment(model._canon(s)))


def require_native_scipy():
    """Fail infrastructure setup rather than silently changing native optimizers."""
    import scipy

    if scipy.__version__ != "1.14.1":
        raise RuntimeError(
            f"Native mixture fits require SciPy 1.14.1; got {scipy.__version__}"
        )


def fit_native_support(series, training_points, *, model_config, support_row_ids):
    """Fit once, without accepting query coordinates or responses."""
    require_native_scipy()
    model = _model(series, dict(model_config))
    diagnostic = {
        "series": series,
        "status": "failed",
        "reason": "invalid_support",
        "n_support_rows": len(training_points),
        "n_usable_support": 0,
    }
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        train_columns = [c for c in _TRAINING_COLUMNS if c in training_points]
        train = training_points[train_columns].copy()
        if len(train) == 0 or train[SOLUTE_COLUMN].nunique() != 1:
            raise ValueError("A fit requires nonempty support from exactly one solute")
        _validate_coordinates(
            train,
            require_volume=tuple(model.mole_fraction_columns)
            == tuple(VOLUME_FRACTION_COLUMNS),
        )
        if model.mask_fully_dissolved:
            _flags(train)
        flags = train.get("fully_dissolved", pd.Series(False, index=train.index))
        diagnostic.update(
            n_exact_support=int((~flags.astype(bool)).sum()),
            n_bound_support=int(flags.astype(bool).sum()),
            **training_points.attrs.get("pure_support_audit", {}),
        )
        concentration = train[CONCENTRATION_COLUMN].to_numpy(float)
        if not np.isfinite(concentration).all() or (concentration <= 0).any():
            raise ValueError("Support concentrations must be positive and finite")
        identity, fit_key = native_fit_identity(
            series,
            training_points,
            model_config=model_config,
            support_row_ids=support_row_ids,
        )
        seed = identity["optimization_seed"]
        diagnostic.update(
            optimization_seed=seed,
            configuration=_json(identity["configuration"]),
            fit_identity=fit_key,
            identity=identity,
        )
        random.seed(seed)
        np.random.seed(seed)
        missing = _missing_solvents(model, series, train)
        if missing:
            diagnostic.update(
                reason="missing_hansen_coverage"
                if series == "Lovette"
                else "fragmentation_unavailable",
                missing_solvents=_json(missing),
            )
            return None, diagnostic
        conversion = 1.0
        if series == "Lovette":
            diagnostic["n_usable_support"] = len(train)
            if len(train) < (model.n_estimators if model.ensemble else 4):
                diagnostic["reason"] = "insufficient_usable_support"
                return None, diagnostic
            if not model.solubility_in_mols:
                mw = float(get_mw(train[SOLUTE_COLUMN].iloc[0]))
                if not np.isfinite(mw) or mw <= 0:
                    raise ValueError("Invalid solute molecular weight")
                train[CONCENTRATION_COLUMN] *= mw
                conversion = 1.0 / mw
        else:
            rows, _ = model._prepare_solute_rows(train)
            diagnostic["n_usable_support"] = len(rows)
            if len(rows) < 2:
                diagnostic["reason"] = "insufficient_usable_support"
                return None, diagnostic
            if model._solute_rq(model._canon(train[SOLUTE_COLUMN].iloc[0])) is None:
                diagnostic["reason"] = "geometry_unavailable"
                return None, diagnostic
        diagnostic["reason"] = "optimizer_failed"
        model.fit(train)
        if series == "UNIFAC":
            fit_diagnostic = model.solute_fit_diagnostics_.get(
                model._canon(train[SOLUTE_COLUMN].iloc[0]), {}
            )
            diagnostic["fit"] = fit_diagnostic
            if fit_diagnostic.get("status") != "success":
                diagnostic["reason"] = fit_diagnostic.get("reason", "optimizer_failed")
                return None, diagnostic
            parameter_sets = list(model.solute_parameters_.values())
        elif model.ensemble:
            parameter_sets = [
                p
                for estimator in getattr(model.model, "estimators_", [])
                for p in getattr(estimator, "solute_parameters_", {}).values()
            ]
            diagnostic["fit"] = _diagnostic_value(
                [
                    getattr(estimator, "fit_diagnostics_", {})
                    for estimator in getattr(model.model, "estimators_", [])
                ]
            )
        else:
            parameter_sets = list(
                getattr(model.model, "solute_parameters_", {}).values()
            )
            diagnostic["fit"] = _diagnostic_value(
                getattr(model.model, "fit_diagnostics_", {})
            )
        if not getattr(model, "_should_predict", False) or not parameter_sets:
            return None, diagnostic
        if series == "Lovette" and any(
            not np.isfinite(float(v)) for p in parameter_sets for v in p.values()
        ):
            return None, diagnostic
        diagnostic.update(
            status="success", reason="", optimizer_status="successful_parameters"
        )
        return {
            "schema_version": 1,
            "series": series,
            "model": model,
            "identity": identity,
            "fit_identity": fit_key,
            "configuration": identity["configuration"],
            "solute_smiles": train[SOLUTE_COLUMN].iloc[0],
            "native_output_to_mol_L": conversion,
            "diagnostic": diagnostic,
        }, diagnostic
    except _INFRASTRUCTURE_ERRORS:
        raise
    except (ValueError, TypeError, ArithmeticError, RuntimeError) as exc:
        diagnostic.update(error_type=type(exc).__name__, error=str(exc))
        return None, diagnostic
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def predict_native_support(fitted, query_coordinates):
    """Predict with fixed fitted parameters; availability is per physical point."""
    model, series = fitted["model"], fitted["series"]
    query = query_coordinates[
        [c for c in _COORDINATES if c in query_coordinates]
    ].copy()
    _validate_coordinates(
        query,
        require_volume=tuple(model.mole_fraction_columns)
        == tuple(VOLUME_FRACTION_COLUMNS),
    )
    values = np.full(len(query), np.nan)
    reasons = np.full(len(query), "", dtype=object)
    reasons[~query[SOLUTE_COLUMN].eq(fitted["solute_smiles"]).to_numpy()] = (
        "unknown_solute"
    )
    missing = _missing_solvents(model, series, query)
    if missing:
        reason = (
            "missing_hansen_coverage"
            if series == "Lovette"
            else "fragmentation_unavailable"
        )
        for column, fraction in zip(
            model.solvent_smiles_columns, model.mole_fraction_columns, strict=True
        ):
            unavailable = (
                query[column].isin(missing).to_numpy()
                & query[fraction].gt(0).to_numpy()
            )
            reasons[unavailable & (reasons == "")] = reason
    # Isolate prediction failures by physical system, not by the whole episode.
    pair_keys = query[list(SOLVENT_COLUMNS)].apply(tuple, axis=1)
    for pair in dict.fromkeys(pair_keys):
        eligible = np.flatnonzero(
            (reasons == "") & pair_keys.map(lambda key: key == pair).to_numpy()
        )
        if not len(eligible):
            continue
        try:
            predicted = np.asarray(model.predict(query.iloc[eligible]), dtype=float)
        except _INFRASTRUCTURE_ERRORS:
            raise
        except (ValueError, TypeError, ArithmeticError, RuntimeError) as exc:
            reasons[eligible] = "prediction_error:" + type(exc).__name__
        else:
            if predicted.shape != (len(eligible),):
                raise ValueError("Native model returned malformed predictions")
            predicted *= fitted["native_output_to_mol_L"]
            valid = np.isfinite(predicted) & (predicted > 0)
            values[eligible[valid]] = predicted[valid]
            reasons[eligible[~valid]] = "invalid_prediction"
    availability = pd.DataFrame(
        {
            "point_index": np.arange(len(query)),
            "row_id": query_coordinates.row_id.astype(str).to_numpy()
            if "row_id" in query_coordinates
            else np.arange(len(query)).astype(str),
            "status": np.where(np.isfinite(values), "available", "unavailable"),
            "reason": reasons,
        }
    )
    return values, availability


def fit_semiempirical(series, visible_pure, intermediate, query_coordinates):
    """Figure3 log10 adapter: native g/L Lovette, no concentration/log floor."""
    try:
        train, n_pure = _training_points(visible_pure, intermediate)
        temperatures = pd.concat(
            [train[TEMPERATURE_COLUMN], query_coordinates[TEMPERATURE_COLUMN]]
        )
        if temperatures.nunique() != 1:
            raise ValueError("Support and query must share one binned isotherm")
    except (ValueError, TypeError) as exc:
        return None, {
            "series": series,
            "status": "failed",
            "reason": "invalid_support",
            "error": str(exc),
        }
    ids = [
        str(x)
        for frame in (visible_pure, intermediate)
        for x in frame.get("row_id", [])
    ]
    fitted, diagnostic = fit_native_support(
        series, train, model_config=figure3_model_config(series), support_row_ids=ids
    )
    diagnostic.update(
        n_pure_support=n_pure,
        n_visible_pure_rows=len(visible_pure),
        n_intermediate_rows=len(intermediate),
        **train.attrs.get("pure_support_audit", {}),
    )
    if fitted is None:
        return None, diagnostic
    prediction, availability = predict_native_support(fitted, query_coordinates)
    diagnostic["point_availability"] = availability.to_dict("records")
    valid = np.isfinite(prediction) & (prediction > 0)
    logs = np.full(len(prediction), np.nan)
    logs[valid] = np.log10(prediction[valid])
    if not valid.all():
        failures = availability.loc[availability.status.eq("unavailable"), "reason"]
        diagnostic.update(
            status="unavailable",
            reason=failures.iloc[0] if len(failures) else "no_query_points",
        )
    return logs, diagnostic
