"""Exact-data Figure 2 prediction helpers; fixed raw-feature J, no regression."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from msol.constants import CONCENTRATION_COLUMN, FRACTION_TYPE
from msol.jouyban_acree import ja_logS
from msol.measurement_support import (
    add_concentration,
    pure_support_points,
    semi_log_solubility,
)
from msol.paper_workflow.evaluation import active_to_mole_fractions, few_shot_metrics
from msol.paper_workflow.provenance import (
    fold_entry,
    resolve_model,
    sha256_file,
    verify_model_provenance,
)
from msol.pipeline import explode_curve_points

from .manifest import FIGURE2_SUPPORT_SIZES, REVEAL_SEEDS

POINT = ["solute_smiles", "solvent_system", "temperature_K", "f1"]
CACHE = [
    "solute_smiles",
    "solvent_smiles_1",
    "solvent_smiles_2",
    "mole_fraction_1",
    "temperature_K",
]
SERIES = ["MSol-FS", "UNIFAC", "Lovette", "Fusion Cycle Ref-Ens", "Log-Linear"]
SIZES = FIGURE2_SUPPORT_SIZES


def signed_csv(path, signature):
    if not signature or sha256_file(path) != signature:
        raise ValueError(f"Unsigned or changed CSV: {path}")
    return pd.read_csv(path)


def selected_owners(manifest, parameters):
    if parameters.get("solute_subset_sha256") and not parameters.get(
        "solute_subset_path"
    ):
        raise ValueError("Solute subset SHA256 requires an explicit subset path")
    owners = manifest["owners"]
    if any(int(owner["seed"]) != 100 for owner in owners.values()) or len(
        {int(owner["solute_id"]) for owner in owners.values()}
    ) != len(owners):
        raise ValueError("Pinned owners must have seed100 and unique stable IDs")
    selected = set(owners)
    subset = parameters.get("solute_subset_path")
    if subset:
        frame = signed_csv(subset, parameters.get("solute_subset_sha256"))
        if frame.solute_smiles.isna().any() or frame.solute_smiles.duplicated().any():
            raise ValueError("Solute subset must contain distinct non-null identities")
        selected = set(frame.solute_smiles)
        if selected - set(owners):
            raise ValueError(f"Unknown pinned owners: {sorted(selected - set(owners))}")
    fold = parameters.get("owner_fold")
    if fold is not None:
        selected = {s for s in selected if int(owners[s]["fold"]) == int(fold)}
    if not selected:
        raise ValueError("Requested support shard has no pinned identities")
    return {s: owners[s] for s in sorted(selected)}


def with_owner(frame, owners):
    frame = frame.copy()
    frame["seed"] = frame.solute_smiles.map(lambda s: int(owners[s]["solute_id"]))
    frame["cv_seed"] = frame.solute_smiles.map(lambda s: int(owners[s]["seed"]))
    frame["fold"] = frame.solute_smiles.map(lambda s: int(owners[s]["fold"]))
    return frame


def normalised_cache_keys(points):
    physical = points[CACHE].copy()
    physical["solvent_smiles_2"] = physical.solvent_smiles_2.fillna("")
    pure1 = physical.mole_fraction_1.eq(1)
    pure2 = physical.mole_fraction_1.eq(0)
    physical.loc[pure2, "solvent_smiles_1"] = physical.loc[pure2, "solvent_smiles_2"]
    physical.loc[pure1 | pure2, "solvent_smiles_2"] = ""
    physical.loc[pure1 | pure2, "mole_fraction_1"] = 1.0
    physical["mole_fraction_1_exact"] = physical.mole_fraction_1
    physical["mole_fraction_1"] = physical.mole_fraction_1.round(6)
    return physical


def cache_logs(points, cache, output, kind):
    physical = normalised_cache_keys(points)
    concentrations = cache.reindex(pd.MultiIndex.from_frame(physical[CACHE])).to_numpy(
        float
    )
    valid = np.isfinite(concentrations) & (concentrations > 0)
    if not valid.all():
        missing = physical.loc[~valid].drop_duplicates()
        missing["query_kind"] = kind
        path = output / f"missing_fc_{kind}_keys.csv"
        missing.to_csv(path, index=False)
        raise ValueError(
            f"{len(missing)} missing positive staged FC {kind} keys: {path}"
        )
    return np.log10(concentrations)


def load_fc_cache(manifest, parameters):
    artifact = manifest.get("artifacts", {}).get("fusion_cycle_cache", {})
    path = parameters.get("cache_path") or artifact["path"]
    signature = parameters.get("cache_sha256") or artifact["sha256"]
    cache = signed_csv(path, signature)
    cache["solvent_smiles_2"] = cache.solvent_smiles_2.fillna("")
    cache["mole_fraction_1"] = cache.mole_fraction_1.astype(float).round(6)
    if (
        cache.duplicated(CACHE).any()
        or not np.isfinite(cache.concentration_mol_per_L).all()
        or not cache.concentration_mol_per_L.gt(0).all()
    ):
        raise ValueError(
            "FC cache must be distinct finite strictly positive physical keys"
        )
    return cache.set_index(CACHE).concentration_mol_per_L


def load_owner_model(manifest, fold, *, parameters=None):
    """Load the exact held-out owner at an explicitly mapped local location."""
    from msol.models import MSol

    parameters = parameters or {}
    seed = 100
    entry = fold_entry(manifest, seed, fold)
    owners = {
        s for s, owner in manifest["owners"].items() if int(owner["fold"]) == fold
    }
    if owners & set(entry["training_solutes"]["msol"]):
        raise ValueError("Pinned owner identity leaked into model training")
    mapped = parameters.get("mapped_models", {})
    path = (
        Path(mapped[str(fold)])
        if str(fold) in mapped
        else resolve_model(manifest, "msol", seed, fold)
    )
    from .manifest import verify_owner

    provenance = verify_model_provenance(manifest, "msol", seed, fold, path)
    for solute in sorted(owners):
        verify_owner(manifest, solute, seed=seed, fold=fold, provenance=provenance)
    model = MSol.load(path)
    if parameters.get("descriptor_path"):
        descriptor = Path(parameters["descriptor_path"])
        if sha256_file(descriptor) != parameters.get("descriptor_sha256"):
            raise ValueError("Mapped solute descriptors changed")
        model.solute_feature_path = descriptor
        provenance = {
            **provenance,
            "descriptor_location_rebinding": {
                "path": str(descriptor),
                "sha256": parameters["descriptor_sha256"],
            },
        }
    return model, path, provenance


def _raw_table(table, model, raw_endpoints):
    columns = POINT[:3] + ["solvent_smiles_1", "solvent_smiles_2"]
    unit = table[columns].drop_duplicates(POINT[:3]).reset_index(drop=True)
    for column, solvent in zip(
        model.endpoint_columns, ("solvent_smiles_1", "solvent_smiles_2")
    ):
        unit[column] = [
            raw_endpoints[(r.solute_smiles, getattr(r, solvent), r.temperature_K)]
            for r in unit.itertuples()
        ]
    if not np.isfinite(unit[list(model.endpoint_columns)].to_numpy(float)).all():
        raise ValueError("Raw AG endpoint features must be finite")
    return unit


def prime_model(model, table, raw_endpoints, manifest, fold):
    """Prime descriptor caches in sorted full-owner order, without responses."""
    primed = []
    for solute in sorted(manifest["owners"]):
        if int(manifest["owners"][solute]["fold"]) != int(fold):
            continue
        unit = table.loc[table.solute_smiles.eq(solute)]
        if len(unit):
            model.featurize(_raw_table(unit, model, raw_endpoints), fit=False)
            primed.append(solute)
    return primed


def freeze_figure2_j(owner_model, query_table, raw_endpoints):
    """Infer one raw-endpoint-feature J vector per actual curve, never from responses."""
    unit = _raw_table(query_table, owner_model, raw_endpoints)
    if unit.empty:
        return pd.DataFrame(
            columns=POINT[:3] + ["J0", "J1"] + (["J2"] if owner_model.use_j2 else [])
        )
    features = owner_model.featurize(unit, fit=False)
    result = unit[POINT[:3]].copy()
    result["J0"], result["J1"] = owner_model.predict_j(features)
    j2 = owner_model.predict_j2(features)
    if j2 is not None:
        result["J2"] = j2
    if not np.isfinite(result.filter(regex=r"^J[012]$").to_numpy(float)).all():
        raise ValueError("Nonfinite frozen Figure2 J")
    return result


def frozen_predictions(points, endpoints, j_predictions):
    """Direct JA arithmetic in the active fraction convention, with optional J2."""
    joined = points.merge(
        j_predictions, on=POINT[:3], how="left", validate="many_to_one"
    )
    if joined[["J0", "J1"]].isna().any().any():
        raise ValueError("Missing frozen J for a Figure2 curve")
    first = np.array(
        [
            endpoints.get(
                (r.solute_smiles, r.solvent_smiles_1, r.temperature_K), np.nan
            )
            for r in joined.itertuples()
        ]
    )
    second = np.array(
        [
            endpoints.get(
                (r.solute_smiles, r.solvent_smiles_2, r.temperature_K), np.nan
            )
            for r in joined.itertuples()
        ]
    )
    f = joined.f1.to_numpy(float)
    values = ja_logS(f, first, second, joined.J0.to_numpy(), joined.J1.to_numpy())
    if "J2" in joined:
        values += f * (1 - f) * (2 * f - 1) ** 2 * joined.J2.to_numpy()
    return values


def support_predictions(
    manifest,
    parameters,
    output,
    table,
    measured,
    expected,
    support,
    owners,
    *,
    owner_model=None,
    j_predictions=None,
):
    """Fit each solute/model once, exporting scored points and its pinned grids."""
    if "MSol-FS" in parameters.get("series", SERIES) and (
        owner_model is None or j_predictions is None
    ):
        raise ValueError(
            "MSol-FS requires explicit owner_model and frozen j_predictions"
        )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    series = parameters.get("series", SERIES)
    series = [series] if isinstance(series, str) else list(series)
    if set(series) - set(SERIES) or len(series) != len(set(series)):
        raise ValueError("Series must be distinct members of the five-model protocol")
    exact = exact_support(support)
    measured = exact_endpoint_medians(exact)
    cache = (
        load_fc_cache(manifest, parameters)
        if "Fusion Cycle Ref-Ens" in series
        else None
    )
    provenance, primed = {}, {}
    generated, missing, coverage, audits, grid_parts, grid_missing, fit_inventory = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    examples = parameters.get("example_curves")
    if examples is None and parameters.get("example_curves_path"):
        examples = signed_csv(
            parameters["example_curves_path"], parameters["example_curves_sha256"]
        )
    for solute, owner in owners.items():
        points = expected.loc[expected.solute_smiles.eq(solute)].copy()
        pure = exact.loc[exact.solute_smiles.eq(solute)].copy()
        pure_exact = exact.loc[exact.solute_smiles.eq(solute)].copy()
        for label in series:
            prediction = np.full(len(points), np.nan)
            reasons = np.full(len(points), "no_measured_support", dtype=object)
            diagnostic = {}
            if label in {"UNIFAC", "Lovette"} and not pure.empty:
                from .native import fit_native_support, predict_native_support

                config = dict(parameters.get("native_model_config", {}).get(label, {}))
                ids = support_ids(pure)
                fitted, diagnostic = fit_native_support(
                    label, pure, model_config=config, support_row_ids=ids
                )
                fit_inventory.append(
                    {"solute_smiles": solute, "series": label, **diagnostic}
                )
                if fitted is not None:
                    concentrations, availability = predict_native_support(
                        fitted, points
                    )
                    prediction = semi_log_solubility(concentrations)
                    reasons = availability.reason.to_numpy(object)
                else:
                    reasons[:] = diagnostic.get("reason", "optimizer_failed")
                if examples is not None:
                    selected = examples.loc[examples.solute_smiles.eq(solute)]
                    grid = example_grid(selected, parameters.get("example_coordinates"))
                    if len(grid):
                        values, available = (
                            predict_native_support(fitted, grid)
                            if fitted is not None
                            else (np.full(len(grid), np.nan), None)
                        )
                        grid["model"] = label
                        grid["logS_pred"] = semi_log_solubility(values)
                        good_grid = np.isfinite(grid.logS_pred)
                        grid_parts.append(grid.loc[good_grid])
                        absent = grid.loc[~good_grid].copy()
                        absent["reason"] = (
                            available.loc[~good_grid.to_numpy(), "reason"].to_numpy()
                            if available is not None
                            else diagnostic.get("reason", "optimizer_failed")
                        )
                        grid_missing.append(absent)
            elif label == "Fusion Cycle Ref-Ens" and not pure_exact.empty:
                audit = pure_exact.copy()
                audit["logS_fc_zero_shot"] = cache_logs(
                    pure_exact, cache, output, "pure_support"
                )
                audit["support_log_residual"] = audit.logS - audit.logS_fc_zero_shot
                offset = float(audit.support_log_residual.median())
                audit["solute_median_offset"] = offset
                audits.append(audit)
                prediction = cache_logs(points, cache, output, "binary_query") + offset
            elif label in {"MSol-FS", "Log-Linear"}:
                reasons[:] = "missing_measured_endpoint"
                if label == "Log-Linear":
                    first = [
                        measured.get(
                            (solute, r.solvent_smiles_1, r.temperature_K), np.nan
                        )
                        for r in points.itertuples()
                    ]
                    second = [
                        measured.get(
                            (solute, r.solvent_smiles_2, r.temperature_K), np.nan
                        )
                        for r in points.itertuples()
                    ]
                    prediction = ja_logS(
                        points.f1.to_numpy(),
                        np.asarray(first),
                        np.asarray(second),
                        0,
                        0,
                    )
                elif not pure_exact.empty:
                    prediction = frozen_predictions(points, measured, j_predictions)
            if label in {"UNIFAC", "Lovette"} and pure.empty and examples is not None:
                absent_grid = example_grid(
                    examples.loc[examples.solute_smiles.eq(solute)],
                    parameters.get("example_coordinates"),
                )
                if len(absent_grid):
                    grid_missing.append(
                        absent_grid.assign(
                            model=label, logS_pred=np.nan, reason="no_measured_support"
                        )
                    )
            if label in {"UNIFAC", "Lovette"} and pure.empty:
                fit_inventory.append(
                    {
                        "solute_smiles": solute,
                        "series": label,
                        "status": "unavailable",
                        "reason": "no_measured_support",
                    }
                )
            if label in {"MSol-FS", "Log-Linear"}:
                endpoint_available = np.array(
                    [
                        (solute, r.solvent_smiles_1, r.temperature_K) in measured
                        and (solute, r.solvent_smiles_2, r.temperature_K) in measured
                        for r in points.itertuples()
                    ],
                    dtype=bool,
                )
                if not np.array_equal(np.isfinite(prediction), endpoint_available):
                    raise ValueError(
                        f"Unexpected {label} prediction failure beyond exact endpoint availability: {solute}"
                    )
            available = np.isfinite(prediction)
            reasons[(~available) & (reasons == "")] = "nonfinite_model_prediction"
            good = points.loc[available].copy()
            good["series"], good["logS_pred"] = label, prediction[available]
            bad = points.loc[~available].copy()
            bad["series"], bad["reason"] = label, reasons[~available]
            bad["availability_category"] = bad.reason
            generated.append(good)
            missing.append(bad)
            coverage.append(
                {
                    "series": label,
                    "solute_smiles": solute,
                    "seed": int(owner["solute_id"]),
                    "cv_seed": int(owner["seed"]),
                    "fold": int(owner["fold"]),
                    "n_expected_query_points": int((~points.is_endpoint).sum()),
                    "n_query_points": int((~good.is_endpoint).sum()),
                    "n_support_points": len(pure),
                    "n_exact_support_points": len(pure_exact),
                    "reason": "no_genuine_query"
                    if points.empty
                    else "complete"
                    if available.all()
                    else ";".join(sorted(set(reasons[~available]))),
                    "availability_category": "complete"
                    if len(points) and available.all()
                    else "unavailable",
                }
            )
    predictions = (
        pd.concat(generated, ignore_index=True)
        if generated
        else expected.iloc[:0].assign(
            series=pd.Series(dtype=str), logS_pred=pd.Series(dtype=float)
        )
    )
    unavailable = (
        pd.concat(missing, ignore_index=True)
        if missing
        else expected.iloc[:0].assign(
            series=pd.Series(dtype=str),
            reason=pd.Series(dtype=str),
            availability_category=pd.Series(dtype=str),
        )
    )
    predictions.to_csv(output / "few_shot_predictions.csv", index=False)
    predictions.loc[predictions.is_endpoint].to_csv(
        output / "endpoint_predictions.csv", index=False
    )
    unavailable.to_csv(output / "few_shot_unavailable_points.csv", index=False)
    pd.DataFrame(
        coverage,
        columns=[
            "series",
            "solute_smiles",
            "seed",
            "cv_seed",
            "fold",
            "n_expected_query_points",
            "n_query_points",
            "n_support_points",
            "n_exact_support_points",
            "reason",
            "availability_category",
        ],
    ).to_csv(output / "few_shot_coverage.csv", index=False)
    if audits:
        pd.concat(audits, ignore_index=True).to_csv(
            output / "fc_support_audit.csv", index=False
        )
    grid_columns = [
        "curve_index",
        "model",
        "solute_smiles",
        "solvent_smiles_1",
        "solvent_smiles_2",
        "temperature_K",
        "f1",
        "mf1",
        "mole_fraction_1",
        "mole_fraction_2",
        "logS_pred",
    ]
    (
        pd.concat(grid_parts, ignore_index=True)
        if grid_parts
        else pd.DataFrame(columns=grid_columns)
    ).to_csv(output / "native_example_predictions.csv", index=False)
    (
        pd.concat(grid_missing, ignore_index=True)
        if grid_missing
        else pd.DataFrame(columns=grid_columns + ["reason"])
    ).to_csv(output / "native_example_unavailable.csv", index=False)
    if set(series) & {"UNIFAC", "Lovette"}:
        from .native import _diagnostic_value

        rows = [
            {
                "solute_smiles": record["solute_smiles"],
                "series": record["series"],
                "status": record["status"],
                "reason": record.get("reason", ""),
                "diagnostics": json.dumps(
                    _diagnostic_value(record), sort_keys=True, allow_nan=False
                ),
            }
            for record in fit_inventory
        ]
        pd.DataFrame(
            rows, columns=["solute_smiles", "series", "status", "reason", "diagnostics"]
        ).to_csv(output / "native_fit_diagnostics.csv", index=False)
    return {
        "model_provenance": provenance,
        "prime_order": primed,
        "series": series,
        "native_fit_inventory": fit_inventory,
        "counts": {
            "n_requested_fits": len(fit_inventory),
            "n_distinct_fits": len(
                {d["fit_identity"] for d in fit_inventory if "fit_identity" in d}
            ),
            "expected_binary_query_records": sum(
                row["n_expected_query_points"] for row in coverage
            ),
            "available_binary_query_records": sum(
                row["n_query_points"] for row in coverage
            ),
            "unavailable_binary_query_records": sum(
                row["n_expected_query_points"] - row["n_query_points"]
                for row in coverage
            ),
        },
    }


def learning_predictions(
    manifest,
    parameters,
    output,
    table,
    measured,
    expected,
    owners,
    *,
    owner_model,
    raw_endpoints,
    j_predictions,
    min_support_obs,
):
    """Predict a fixed exact-query cohort; revealed labels alter endpoints only."""
    if owner_model is None or j_predictions is None:
        raise ValueError("Learning requires the explicit owner and frozen J")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if int(min_support_obs) < 0:
        raise ValueError("min_support_obs must be nonnegative")
    reveals = parameters.get("reveal_seeds", REVEAL_SEEDS)
    if parameters.get("reveal_seed") is not None:
        reveals = [int(parameters["reveal_seed"])]
    if len(set(reveals)) != len(reveals) or set(reveals) - set(REVEAL_SEEDS):
        raise ValueError("Invalid reveal seeds")
    points, audit, coverage = [], [], []
    base_columns = list(expected.columns)
    for solute in sorted(owners):
        target = expected.loc[
            expected.solute_smiles.eq(solute) & ~expected.is_endpoint.astype(bool)
        ].copy()
        eligible = np.array(
            [
                (r.solute_smiles, r.solvent_smiles_1, r.temperature_K) in measured
                and (r.solute_smiles, r.solvent_smiles_2, r.temperature_K) in measured
                for r in target.itertuples()
            ],
            dtype=bool,
        )
        target = target.loc[eligible]
        support = {
            k: float(v)
            for k, v in measured.items()
            if k[0] == solute and np.isfinite(v)
        }
        keys = sorted(support)
        for n in SIZES:
            for seed in reveals:
                count = min(n, len(keys))
                indices = (
                    sorted(
                        np.random.default_rng(seed)
                        .choice(len(keys), size=count, replace=False)
                        .tolist()
                    )
                    if count
                    else []
                )
                selected = {keys[i]: support[keys[i]] for i in indices}
                residuals = [v - raw_endpoints[k] for k, v in selected.items()]
                delta = (
                    float(np.median(residuals))
                    if residuals and len(residuals) >= min_support_obs
                    else 0.0
                )
                endpoints = {
                    k: v + delta for k, v in raw_endpoints.items() if k[0] == solute
                }
                endpoints.update(selected)
                result = target.copy()
                result["logS_pred"] = frozen_predictions(
                    target, endpoints, j_predictions
                )
                result["series"] = "MSol-FS-AnchoredAG"
                result["n_requested"], result["seed"] = n, seed
                result["n_support"], result["delta"] = count, delta
                points.append(result)
                for key, value in selected.items():
                    audit.append(
                        dict(
                            zip(
                                ["solute_smiles", "solvent_smiles", "temperature_K"],
                                key,
                            ),
                            n_requested=n,
                            seed=seed,
                            logS_measured=value,
                            logS_raw_ag=raw_endpoints[key],
                            delta=delta,
                        )
                    )
                coverage.append(
                    dict(
                        solute_smiles=solute,
                        n_requested=n,
                        seed=seed,
                        n_support=count,
                        n_expected_query_points=len(target),
                        n_query_points=int(np.isfinite(result.logS_pred).sum()),
                        reason="complete" if len(target) else "no_exact_endpoint_query",
                    )
                )
    result = (
        pd.concat(points, ignore_index=True)
        if points
        else pd.DataFrame(
            columns=list(
                dict.fromkeys(
                    base_columns
                    + [
                        "logS_pred",
                        "series",
                        "n_requested",
                        "seed",
                        "n_support",
                        "delta",
                    ]
                )
            )
        )
    )
    result.to_csv(output / "learning_curve_points.csv", index=False)
    pd.DataFrame(
        audit,
        columns=[
            "solute_smiles",
            "solvent_smiles",
            "temperature_K",
            "n_requested",
            "seed",
            "logS_measured",
            "logS_raw_ag",
            "delta",
        ],
    ).to_csv(output / "revealed_support.csv", index=False)
    pd.DataFrame(
        coverage,
        columns=[
            "solute_smiles",
            "n_requested",
            "seed",
            "n_support",
            "n_expected_query_points",
            "n_query_points",
            "reason",
        ],
    ).to_csv(output / "learning_curve_coverage.csv", index=False)
    return {
        "n_prediction_points": len(result),
        "n_revealed_support_rows": len(audit),
        "fixed_j": True,
    }


def exact_support(support):
    """Bounds are never endpoint measurements, offsets, or J-feature truth."""
    flags = support.get("fully_dissolved", pd.Series(False, index=support.index))
    if flags.isna().any() or not flags.isin([True, False, 0, 1]).all():
        raise ValueError("Pure support requires explicit boolean censoring flags")
    return support.loc[~flags.astype(bool)].copy()


def exact_endpoint_medians(support):
    exact = exact_support(support)
    return (
        exact.groupby(["solute_smiles", "solvent_smiles_1", "temperature_K"], sort=True)
        .logS.median()
        .to_dict()
    )


def support_ids(support):
    if "contributor_row_ids" in support:
        ids = [
            str(identity)
            for value in support.contributor_row_ids
            for identity in json.loads(value)
        ]
    elif "row_id" in support:
        ids = support.row_id.astype(str).tolist()
    else:
        ids = [
            json.dumps(
                [r.solute_smiles, r.solvent_smiles_1, float(r.temperature_K)],
                separators=(",", ":"),
            )
            for r in support.itertuples()
        ]
    if len(ids) != len(set(ids)):
        raise ValueError("Pure support contributor identities must be unique")
    return ids


def example_grid(examples, coordinates=None):
    """Reuse pinned physical queries, or build a standalone uniform grid."""
    if coordinates is not None:
        metadata = [
            "solute_smiles",
            "solvent_smiles_1",
            "solvent_smiles_2",
            "temperature_K",
        ]
        allowed = {
            "curve_index",
            "solvent_system",
            *metadata,
            "f1",
            "mf1",
            "mole_fraction_1",
            "mole_fraction_2",
            "volume_fraction_1",
            "volume_fraction_2",
        }
        required = {"curve_index", *metadata, "f1", "mf1"}
        if not required <= set(coordinates) or set(coordinates) - allowed:
            raise ValueError(
                "Pinned example queries must contain physical coordinates only"
            )
        query = coordinates.loc[
            coordinates.curve_index.isin(examples.curve_index)
        ].copy()
        if set(query.curve_index) != set(examples.curve_index):
            raise ValueError(
                "Pinned physical queries do not cover every frozen example"
            )
        declared = examples[["curve_index", *metadata, "solvent_system"]].rename(
            columns={name: name + "_declared" for name in [*metadata, "solvent_system"]}
        )
        query = query.merge(declared, on="curve_index", validate="many_to_one")
        for name in metadata:
            matches = query[name].eq(query[name + "_declared"]).all()
            if not matches:
                raise ValueError(f"Pinned example query changed {name}")
        if (
            not np.isfinite(query[["f1", "mf1"]].to_numpy(float)).all()
            or not query[["f1", "mf1"]].ge(0).all().all()
            or not query[["f1", "mf1"]].le(1).all().all()
        ):
            raise ValueError("Pinned example query has invalid physical fractions")
        for name, expected in (
            ("mole_fraction_1", query.mf1),
            ("mole_fraction_2", 1 - query.mf1),
        ):
            if name in query and not np.allclose(
                query[name], expected, atol=1e-12, rtol=0
            ):
                raise ValueError("Pinned example mole fractions disagree")
            if name not in query:
                query[name] = expected
        query["solvent_system"] = query.solvent_system_declared
        if FRACTION_TYPE == "volume":
            query["volume_fraction_1"], query["volume_fraction_2"] = (
                query.f1,
                1 - query.f1,
            )
        keys = query[["curve_index"]].assign(
            f1=query.f1.round(12), mf1=query.mf1.round(12)
        )
        if keys.duplicated().any():
            raise ValueError("Duplicate pinned physical example query")
        return (
            query.drop(
                columns=[name + "_declared" for name in [*metadata, "solvent_system"]]
            )
            .sort_values(["curve_index", "f1", "mf1"])
            .reset_index(drop=True)
        )
    parts = []
    for index, row in examples.iterrows():
        identity = int(row.get("curve_index", index))
        part = pd.DataFrame(
            {
                "curve_index": identity,
                "solute_smiles": row.solute_smiles,
                "solvent_smiles_1": row.solvent_smiles_1,
                "solvent_smiles_2": row.solvent_smiles_2,
                "temperature_K": float(row.temperature_K),
                "f1": np.linspace(0, 1, 51),
            }
        )
        part["solvent_system"] = row.solvent_system
        parts.append(active_to_mole_fractions(part, FRACTION_TYPE))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def prepare_figure2(observations, examples, example_points, *, owners):
    """Prepare the exact-observation experiment without transporting query truth.

    Inputs are frozen, physically normalized observations. Curve aggregation and
    eligibility use the ordinary JA preparation; neither support nor queries have
    a synthetic concentration ceiling. Evaluator truth and genuine example
    observations are returned separately for local reporting only.
    """
    from msol.measurement_support import augment_curve_endpoints
    from msol.pipeline import fit_curve_table

    unknown = set(observations.solute_smiles) | set(examples.solute_smiles)
    unknown -= set(owners)
    if unknown:
        raise ValueError(
            f"Query identities lack pinned held-out owners: {sorted(unknown)}"
        )
    exact = exact_support(observations)
    excluded = observations.loc[~observations.index.isin(exact.index)].copy()
    excluded["reason"] = "naturally_censored_observation"
    pure_rows = exact.loc[exact.kind.eq("pure")].copy()
    binary = exact.loc[exact.kind.eq("binary")].copy()
    medians = exact_endpoint_medians(pure_rows)
    parts = [pure_support_points(solute, medians) for solute in sorted(owners)]
    pure = pd.concat(parts, ignore_index=True) if parts else pure_support_points("", {})
    pure["fully_dissolved"] = False
    pure["row_id"] = support_ids(pure)
    endpoint_keys = ["solute_smiles", "solvent_smiles_1", "temperature_K"]
    contributors = (
        pure_rows.groupby(endpoint_keys, sort=True)
        .row_id.agg(lambda ids: sorted(ids.astype(str)))
        .to_dict()
    )
    pure["contributor_row_ids"] = [
        json.dumps(contributors[(r.solute_smiles, r.solvent_smiles_1, r.temperature_K)])
        for r in pure.itertuples()
    ]
    pure["volume_fraction_1"], pure["volume_fraction_2"] = 1.0, 0.0
    pure = with_owner(pure, owners)
    audit = (
        pure_rows.groupby(endpoint_keys, sort=True)
        .logS.agg(endpoint_logS="median", n_source_rows="size")
        .reset_index()
    )
    audit["source_row_ids"] = [
        json.dumps(contributors[tuple(row)])
        for row in audit[endpoint_keys].itertuples(index=False, name=None)
    ]
    audit = audit.rename(
        columns={
            "solvent_smiles_1": "endpoint_solvent_smiles",
            "temperature_K": "endpoint_temperature_K",
        }
    )

    table_columns = POINT[:3] + [
        "solvent_smiles_1",
        "solvent_smiles_2",
        "f1",
        "mf1",
        "logS",
    ]
    table = (
        fit_curve_table(binary, pure_endpoints=medians)
        if len(binary)
        else pd.DataFrame()
    )
    if table.empty:
        table = pd.DataFrame(columns=table_columns)
    else:
        table = table.sort_values(POINT[:3]).reset_index(drop=True)
    observed_table = augment_curve_endpoints(table, medians)
    coordinate_columns = [
        *POINT,
        "row_id",
        "mf1",
        "mole_fraction_1",
        "mole_fraction_2",
        "solvent_smiles_1",
        "solvent_smiles_2",
        "is_endpoint",
        "seed",
        "cv_seed",
        "fold",
    ]
    if len(observed_table):
        truth = add_concentration(explode_curve_points(observed_table)[0])
        truth["mf1"] = truth.mole_fraction_1
        truth["row_id"] = [
            json.dumps(list(row), separators=(",", ":"))
            for row in truth[POINT].itertuples(index=False, name=None)
        ]
        truth["is_endpoint"] = np.isclose(truth.f1, 0) | np.isclose(truth.f1, 1)
        truth = with_owner(truth, owners)
    else:
        truth = pd.DataFrame(
            columns=[*coordinate_columns, "logS", CONCENTRATION_COLUMN]
        )
    truth["logS_true"] = truth.logS
    truth["fully_dissolved"] = False
    truth = truth[
        [
            *coordinate_columns,
            "logS",
            CONCENTRATION_COLUMN,
            "logS_true",
            "fully_dissolved",
        ]
    ]
    expected = truth[coordinate_columns].copy()
    eligible = [
        (r.solute_smiles, r.solvent_smiles_1, r.temperature_K) in medians
        and (r.solute_smiles, r.solvent_smiles_2, r.temperature_K) in medians
        for r in expected.itertuples()
    ]
    learning = expected.assign(
        eligible_exact_endpoints=pd.Series(eligible, index=expected.index, dtype=bool)
    )
    coordinates = observed_table[table_columns].copy()
    coordinates["logS"] = coordinates.f1.map(
        lambda values: np.full(len(values), np.nan)
    )

    examples = examples.copy()
    if "curve_index" not in examples:
        examples["curve_index"] = np.arange(len(examples))
    if len(examples) != 6 or examples.curve_index.nunique() != 6:
        raise ValueError(
            "Exactly six pinned Figure2 examples with unique curve indices are required"
        )
    example_columns = [
        "curve_index",
        "solute_smiles",
        "solvent_system",
        "solvent_smiles_1",
        "solvent_smiles_2",
        "temperature_K",
        "raw_temperature_K",
        "compound_name",
        "source",
    ]
    examples = examples[[key for key in example_columns if key in examples]].copy()
    if "row_id" not in example_points or example_points.row_id.isna().any():
        raise ValueError(
            "Pinned genuine example observations lack original row identities"
        )
    if set(example_points.curve_index) - set(examples.curve_index):
        raise ValueError("Genuine example observations have unknown curve indices")
    pinned = example_points.merge(
        examples[
            [
                "curve_index",
                "solute_smiles",
                "solvent_smiles_1",
                "solvent_smiles_2",
                "temperature_K",
            ]
        ],
        on="curve_index",
        validate="many_to_one",
        suffixes=("", "_curve"),
    )
    pinned_exact = exact_support(pinned)
    excluded_examples = pinned.loc[~pinned.index.isin(pinned_exact.index)].copy()
    excluded_examples["reason"] = "naturally_censored_example_observation"
    pinned_exact[CONCENTRATION_COLUMN] = np.power(10.0, pinned_exact.logS)
    pinned_exact["fully_dissolved"] = False
    exclusion_columns = [
        "row_id",
        "solute_smiles",
        "solvent_system",
        "source",
        "reason",
    ]
    exclusions = pd.concat([excluded, excluded_examples], ignore_index=True).reindex(
        columns=exclusion_columns
    )

    fitted_keys = set(table[POINT[:3]].itertuples(index=False, name=None))
    eligibility = (
        binary.groupby(POINT[:3], sort=True)
        .size()
        .rename("n_source_rows")
        .reset_index()
    )
    eligibility["eligible"] = [
        tuple(row) in fitted_keys
        for row in eligibility[POINT[:3]].itertuples(index=False, name=None)
    ]
    eligibility["reason"] = np.where(
        eligibility.eligible, "", "not_fittable_by_ordinary_curve_preparation"
    )
    funnel = pd.DataFrame(
        [
            {"stage": stage, "unit": unit, "count": int(count)}
            for stage, unit, count in (
                ("physical_input_cleaning", "rows", len(observations)),
                ("naturally_censored_observations_omitted", "rows", len(excluded)),
                ("exact_binary_source", "rows", len(binary)),
                ("JA_curve_eligibility", "isotherms", len(table)),
                (
                    "genuine_binary_query",
                    "points",
                    (~expected.is_endpoint.astype(bool)).sum(),
                ),
                ("original_pure_support", "source_rows", len(pure_rows)),
                ("exact_pure_medians", "factors", len(pure)),
                (
                    "full_exact_endpoint_query_coverage",
                    "points",
                    (
                        learning.eligible_exact_endpoints
                        & ~learning.is_endpoint.astype(bool)
                    ).sum(),
                ),
                ("pinned_examples", "curves", len(examples)),
            )
        ]
    )
    return {
        "curve_table": coordinates,
        "expected_points": expected,
        "learning_cohort": learning,
        "pure_support": pure,
        "pure_support_source_rows": pure_rows,
        "pure_support_audit": audit,
        "evaluator_truth": truth,
        "example_curves": examples,
        "example_points": pinned_exact,
        "cleaning_exclusions": exclusions,
        "curve_eligibility": eligibility,
        "eligibility_funnel": funnel,
    }


def inference_example_predictions(
    manifest,
    parameters,
    table,
    measured,
    owners,
    output,
    *,
    owner_model,
    raw_endpoints,
    j_predictions,
):
    """Cache-only FC and exact-owner MSol lines; never refit a J/endpoint model."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if owner_model is None or j_predictions is None:
        raise ValueError("Examples require explicit owner and frozen J")
    examples = parameters.get("example_curves")
    if examples is None:
        examples = signed_csv(
            parameters["example_curves_path"], parameters["example_curves_sha256"]
        )
    examples = examples.loc[examples.solute_smiles.isin(owners)]
    grids, missing = [], []
    proofs = {}
    cache = (
        load_fc_cache(manifest, parameters)
        if "Fusion Cycle Ref-Ens" in parameters.get("series", SERIES)
        else None
    )
    frozen = parameters.get("frozen_example_predictions")
    if frozen is None and parameters.get("frozen_example_predictions_path"):
        frozen = signed_csv(
            parameters["frozen_example_predictions_path"],
            parameters["frozen_example_predictions_sha256"],
        )
    for _, example in examples.iterrows():
        solute = example.solute_smiles
        grid = example_grid(
            pd.DataFrame([example]), parameters.get("example_coordinates")
        )
        for label in ("MSol", "MSol-FS", "Fusion Cycle", "Fusion Cycle Ref-Ens"):
            if label.startswith("MSol") and "MSol-FS" not in parameters.get(
                "series", SERIES
            ):
                continue
            if label.startswith("Fusion") and cache is None:
                continue
            values = np.full(len(grid), np.nan)
            reason = "missing_measured_endpoint"
            if label.startswith("MSol"):
                values = frozen_predictions(
                    grid, raw_endpoints if label == "MSol" else measured, j_predictions
                )
            else:
                values = (
                    frozen_fc_grid(grid, frozen)
                    if frozen is not None
                    else cache_logs(grid, cache, output, "example_grid")
                )
                if label == "Fusion Cycle Ref-Ens":
                    support = pure_support_points(solute, measured)
                    if support.empty:
                        values[:] = np.nan
                        reason = "no_measured_support"
                    else:
                        values += float(
                            np.median(
                                support.logS.to_numpy()
                                - cache_logs(support, cache, output, "example_support")
                            )
                        )
            frame = grid.assign(model=label, logS_pred=values)
            good = np.isfinite(values)
            grids.append(frame.loc[good])
            missing.append(frame.loc[~good].assign(reason=reason))
    columns = [
        "curve_index",
        "model",
        "solute_smiles",
        "solvent_smiles_1",
        "solvent_smiles_2",
        "temperature_K",
        "f1",
        "mf1",
        "mole_fraction_1",
        "mole_fraction_2",
        "logS_pred",
    ]
    (
        pd.concat(grids, ignore_index=True) if grids else pd.DataFrame(columns=columns)
    ).to_csv(output / "example_predictions.csv", index=False)
    (
        pd.concat(missing, ignore_index=True)
        if missing
        else pd.DataFrame(columns=columns + ["reason"])
    ).to_csv(output / "example_unavailable.csv", index=False)
    return {
        "model_provenance": proofs,
        "cache_only_fusion_cycle": True,
        "frozen_zero_shot_example_sha256": parameters.get(
            "frozen_example_predictions_sha256"
        ),
        "reference_ensemble_offset": "median exact full-pure support residual",
    }


def _score_figure2(frame):
    rows = []
    if len(frame):
        for (solute, series), group in frame.groupby(
            ["solute_smiles", "series"], sort=True
        ):
            rows.append(
                {
                    "solute_smiles": solute,
                    "model": series,
                    "seed": int(group.seed.iloc[0]),
                    **few_shot_metrics(group),
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "solute_smiles",
            "model",
            "seed",
            "rmse_log",
            "spearman",
            "synergy_balanced_accuracy",
            "n_points",
            "n_isotherms",
            "n_labeled_curves",
            "n_missing_temperature_points",
            "rmse_g_l",
            "spearman_per_solute",
            "pearson_per_solute",
        ],
    )


def _figure2_summary(metrics):
    from msol.metrics import mean_ci

    rows = []
    for model in SERIES:
        group = metrics.loc[metrics.model.eq(model)]
        for key in ("rmse_log", "spearman", "synergy_balanced_accuracy"):
            values = group[key].to_numpy(float)
            mean, ci = mean_ci(values) if len(values) else (np.nan, np.nan)
            rows.append(
                {
                    "model": model,
                    "metric": key,
                    "mean": mean,
                    "ci_half_width": ci,
                    "n_solutes": len(group),
                    "n_points": int(group.n_points.sum()),
                }
            )
    return pd.DataFrame(rows)


def frozen_fc_grid(grid, frozen):
    """Reuse only signed raw FC inference at identical physical grid coordinates."""
    frozen = frozen.loc[frozen.model.eq("Fusion Cycle")].copy()
    coordinates = [
        "curve_index",
        "solute_smiles",
        "solvent_smiles_1",
        "solvent_smiles_2",
        "temperature_K",
    ]
    frozen["fraction_key"] = frozen.f1.round(12)
    query = grid.copy()
    query["fraction_key"] = query.f1.round(12)
    query["grid_row"] = np.arange(len(query))
    if (
        query[coordinates + ["fraction_key"]]
        .assign(mole_fraction_key=query.mf1.round(12))
        .duplicated()
        .any()
    ):
        raise ValueError("Duplicate physical FC grid query")
    merged = query.merge(
        frozen[coordinates + ["fraction_key", "logS_pred", "mf1"]],
        on=coordinates + ["fraction_key"],
        how="left",
        validate="many_to_many",
        suffixes=("", "_reference"),
    )
    matched = merged.loc[
        np.isclose(merged.mf1, merged.mf1_reference, atol=1e-12, rtol=0)
    ]
    if (
        len(matched) != len(query)
        or matched.grid_row.duplicated().any()
        or not np.isfinite(matched.logS_pred).all()
    ):
        raise ValueError(
            "Signed FC example inference lacks an identical physical composition grid"
        )
    return matched.sort_values("grid_row").logS_pred.to_numpy(float)


def complete_figure2_row_ids(frames):
    """Reuse publication's complete-isotherm, identical-composition cohort rule."""
    from msol.paper_workflow.evaluation import common_prediction_points

    common = common_prediction_points(frames)
    return set(next(iter(common.values())).row_id) if common else set()
