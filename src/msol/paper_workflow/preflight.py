"""Pin exact publication folds and physical query inventories without models."""

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

from msol import constants as C
from msol.paper_workflow.evaluation import active_to_mole_fractions
from msol.paper_workflow.provenance import (
    object_hash,
    save_manifest,
    sha256_file,
)
from msol.paper_workflow.stages import baseline_config, profile_training_settings
from msol.paper_workflow.staging import stage_publication_inputs
from msol.pipeline import (
    explode_curve_points,
    few_shot_model_folds,
    filter_above_pure,
    fit_curve_table,
    load_binary_fold_with_endpoints,
    load_fold_frame,
    pure_endpoint_frame,
    test_only_solute_set,
    zero_shot_cv_folds,
)
from msol.random_forest import rf_training_settings, validate_rf_training

PHYSICAL = [
    "solute_smiles",
    "solvent_smiles_1",
    "solvent_smiles_2",
    "mole_fraction_1",
    "mole_fraction_2",
    "temperature_K",
]


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None if np.isnan(value) else str(value)
    if value is pd.NA:
        return None
    return value


def records(frame):
    return plain(frame.to_dict("records"))


def canonical(frame, observation=False):
    """Validate observation active keys separately from physical inference queries."""
    frame = frame.copy()
    frame["solvent_smiles_2"] = frame["solvent_smiles_2"].fillna("")
    if not np.isfinite(
        frame[["mole_fraction_1", "mole_fraction_2", "temperature_K"]].to_numpy(float)
    ).all():
        raise ValueError("Nonfinite physical query coordinates")
    keys = PHYSICAL + (["f1"] if observation else [])
    for _, group in frame.groupby(keys, dropna=False, sort=False):
        for column in ("logS", "logS_true", "f1"):
            if column in group and group[column].dropna().nunique() > 1:
                raise ValueError(
                    f"Conflicting exact physical query {column}: {records(group)}"
                )
    return frame.drop_duplicates(keys).sort_values(keys).reset_index(drop=True)


def pure_record(solute, solvent, temperature, log_s=None):
    row = dict(zip(PHYSICAL, [solute, solvent, "", 1.0, 0.0, float(temperature)]))
    row.update(solvent_smiles=solvent, f1=1.0, mf1=1.0, measurement_type="pure")
    if log_s is not None:
        row["logS"] = float(log_s)
    return row


def pin_csv(manifest, key, frame):
    root = Path(manifest["publication_root"]) / "inputs"
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f"{key}.csv"
    payload = frame.to_csv(index=False, lineterminator="\n").encode()
    if destination.exists() and destination.read_bytes() != payload:
        raise RuntimeError(f"Immutable publication input changed: {destination}")
    if not destination.exists():
        destination.write_bytes(payload)
    manifest["snapshot"].setdefault("inputs", {})[key] = {
        "path": destination.as_posix(),
        "sha256": sha256_file(destination),
        "repo_relative": f"data/05_model_input/paper_{key}.csv",
    }


def validate_example_inventory(manifest, examples, observed):
    """Scoped baselines retain the exact signed reference example inventory."""
    inputs = manifest["snapshot"]["inputs"]
    if "baseline" in manifest["settings"]:
        expected = tuple(
            inputs[name]["rows"] for name in ("example_curves", "example_points")
        )
        if (len(examples), len(observed)) != expected:
            raise ValueError(
                "Scoped baseline example inventory differs from signed row counts"
            )
    elif len(examples) != 6 or len(observed) != 148:
        raise ValueError(
            "Pinned example inventory must contain six curves and 148 observations"
        )


def training_settings(msol_overrides=None, ag_training=None, rf_training=None):
    from msol.models.msol import production_msol

    rf_training = validate_rf_training(rf_training)
    if ag_training is not None and rf_training is not None:
        raise ValueError("ag_training and rf_training are mutually exclusive")
    overrides = {"fraction_columns": C.VOLUME_FRACTION_COLUMNS, "use_j2": False}
    overrides.update(msol_overrides or {})
    if rf_training is not None:
        overrides["rf_training"] = rf_training
    model = production_msol(**overrides)
    msol = {
        field.name: plain(getattr(model, field.name))
        for field in dataclasses.fields(model)
        if not field.name.startswith("_")
    }
    if rf_training is None:
        msol.pop("rf_training", None)
    msol.update(
        fraction_type="volume",
        temperature_bin_K=5,
        degree=1,
        j_bound=C.J_FIT_BOUND,
        train_endpoint_source="experimental",
        test_endpoint_source="autogluon",
        use_endpoints_as_features=True,
        use_j2=False,
        shape_filter_tolerance=0.05,
        anchor_filter=False,
    )
    direct = dict(
        fraction_type="volume",
        temperature_bin_K=5,
        anchor_filter=False,
        shape_filter=False,
        dynamic_stacking=False,
        ag_presets=C.AG_PRESETS,
        ag_time_limit=C.AG_TIME_LIMIT,
        ag_num_gpus=C.AG_NUM_GPUS,
        feature_names="f0..fN+temperature_K",
        pure_training=True,
    )
    for family in (msol, direct):
        family["replicate_coordinate_decimals"] = 12
    return {
        "msol": rf_training_settings(
            profile_training_settings(msol, ag_training), rf_training
        ),
        "direct": rf_training_settings(
            profile_training_settings(direct, ag_training), rf_training
        ),
    }


def main(manifest_path):
    manifest = stage_publication_inputs(manifest_path)
    config = baseline_config(manifest)
    if C.FRACTION_TYPE != "volume" or C.TEMPERATURE_BIN_K != 5:
        raise RuntimeError("Publication requires fixed volume fractions and 5 K bins")
    binary, measured = load_binary_fold_with_endpoints()
    full = load_fold_frame()
    raw_snapshot = pd.read_csv(
        "data/05_model_input/benchmark_snapshot.csv", low_memory=False
    )
    table = fit_curve_table(
        binary,
        degree=1,
        j_bound=C.J_FIT_BOUND,
        pure_endpoints=measured,
        fraction_columns=C.VOLUME_FRACTION_COLUMNS,
        shape_tolerance=0.05,
    )
    forced = test_only_solute_set(binary)
    settings = training_settings(
        config["msol_overrides"], config.get("ag_training"), config.get("rf_training")
    )
    all_points, _ = explode_curve_points(table)
    pure_frame = pure_endpoint_frame(full)
    frame_measured = {
        (
            row[C.SOLUTE_COLUMN],
            row["solvent_smiles_1"],
            float(row[C.TEMPERATURE_COLUMN]),
        ): float(row["logS"])
        for _, row in pure_frame.iterrows()
    }
    common_keys = sorted(set(frame_measured) & set(measured))
    conflicts = [
        {
            "solute_smiles": s,
            "solvent_smiles": v,
            "temperature_K": t,
            "msol_logS_true": measured[(s, v, t)],
            "direct_logS_true": frame_measured[(s, v, t)],
        }
        for s, v, t in common_keys
        if not np.isclose(
            frame_measured[(s, v, t)], measured[(s, v, t)], atol=1e-8, rtol=0
        )
    ]
    pure = pd.DataFrame(
        [pure_record(s, v, t, y) for (s, v, t), y in sorted(measured.items())]
    )
    direct_pure = pd.DataFrame(
        [pure_record(s, v, t, y) for (s, v, t), y in sorted(frame_measured.items())]
    )
    pin_csv(
        manifest,
        "reference_pure_points",
        canonical(pure.rename(columns={"logS": "logS_true"})),
    )
    pin_csv(
        manifest,
        "direct_reference_pure_points",
        canonical(direct_pure.rename(columns={"logS": "logS_true"})),
    )
    manifest["snapshot"]["pure_endpoint_diagnostics"] = {
        "common_keys": len(common_keys),
        "msol_only_keys": len(set(measured) - set(frame_measured)),
        "direct_only_keys": len(set(frame_measured) - set(measured)),
        "truth_conflicts": conflicts,
        "msol_truth_source": "load_pure_endpoints",
        "direct_truth_source": "pure_endpoint_frame",
        "comparison_scope": "strict common binary points; model-specific pure truth retained",
    }
    folds, references, direct_references = [], [], []
    for seed, fold, train_idx, test_idx in zero_shot_cv_folds(
        table, list(C.CV_SEEDS), 5, test_only_solutes=forced
    ):
        train = table.iloc[train_idx]
        selected = {"msol": filter_above_pure(train, tolerance=0.05), "direct": train}
        entry = {
            "seed": int(seed),
            "fold": int(fold),
            "train_indices": train_idx.tolist(),
            "test_indices": test_idx.tolist(),
            "train_solutes": sorted(train[C.SOLUTE_COLUMN].unique()),
            "test_solutes": sorted(table.iloc[test_idx][C.SOLUTE_COLUMN].unique()),
            "training_solutes": {},
            "training_hashes": {},
            "training_settings": settings,
        }
        for family in config["models"]:
            curves = selected[family]
            solutes = sorted(curves[C.SOLUTE_COLUMN].unique())
            entry["training_solutes"][family] = solutes
            values = {
                "snapshot_rows": records(
                    raw_snapshot[raw_snapshot[C.SOLUTE_COLUMN].isin(solutes)]
                ),
                "curve_table": records(curves),
                "pure_endpoint_training": records(
                    direct_pure[direct_pure[C.SOLUTE_COLUMN].isin(solutes)]
                ),
                "pure_endpoint_truth": records(
                    (pure if family == "msol" else direct_pure).loc[
                        lambda f: f[C.SOLUTE_COLUMN].isin(solutes)
                    ]
                ),
                "settings": settings[family],
            }
            feature_path = settings[family].get("solute_feature_path")
            if feature_path:
                features = pd.read_csv(feature_path)
                key = "smiles" if "smiles" in features else C.SOLUTE_COLUMN
                values["solute_features"] = records(
                    features[features[key].isin(solutes)]
                )
            entry["training_hashes"][family] = object_hash(values)
        folds.append(entry)
        points, _ = explode_curve_points(table.iloc[test_idx])
        points["mf1"] = points["mole_fraction_1"]
        points["measurement_type"] = "binary"
        support = pure[pure[C.SOLUTE_COLUMN].isin(entry["test_solutes"])]
        reference = pd.concat([points, support], ignore_index=True)
        reference = reference.rename(columns={"logS": "logS_true"})
        reference["seed"], reference["fold"] = int(seed), int(fold)
        references.append(reference)
        direct_reference = pd.concat(
            [
                points,
                direct_pure[direct_pure[C.SOLUTE_COLUMN].isin(entry["test_solutes"])],
            ],
            ignore_index=True,
        )
        direct_reference = direct_reference.rename(columns={"logS": "logS_true"})
        direct_reference["seed"], direct_reference["fold"] = int(seed), int(fold)
        direct_references.append(direct_reference)
    if len(folds) != 25 or len(set(int(f["seed"]) for f in folds)) != 5:
        raise RuntimeError("Publication must contain all 25 CV cells")
    manifest["folds"] = folds
    mapping, _ = few_shot_model_folds(table, 100, 5, test_only_solutes=forced)
    manifest["owners"] = {
        solute: {"seed": 100, "fold": int(mapping[solute]), "solute_id": index}
        for index, solute in enumerate(sorted(mapping))
    }
    if set(owner["fold"] for owner in manifest["owners"].values()) != set(range(5)):
        raise RuntimeError("Publication must cover all five model owners")
    reference_points = pd.concat(references, ignore_index=True)
    # Preserve every CV cell: duplicate physical observations across cells are intentional.
    reference_points = pd.concat(
        [
            canonical(g, observation=True)
            for _, g in reference_points.groupby(["seed", "fold"], sort=False)
        ],
        ignore_index=True,
    )
    pin_csv(manifest, "reference_points", reference_points)
    direct_reference_points = pd.concat(direct_references, ignore_index=True)
    direct_reference_points = pd.concat(
        [
            canonical(g, observation=True)
            for _, g in direct_reference_points.groupby(["seed", "fold"], sort=False)
        ],
        ignore_index=True,
    )
    pin_csv(manifest, "direct_reference_points", direct_reference_points)

    # Explicit raw physical measurements as well as the model-temperature benchmark queries.
    queries = [all_points[PHYSICAL]]
    queries.append(binary[PHYSICAL])
    raw_systems = binary[
        [C.SOLUTE_COLUMN, *C.SOLVENT_SMILES_COLUMNS, C.TEMPERATURE_COLUMN]
    ].drop_duplicates()
    pure_queries = (
        pd.concat([pure, direct_pure], ignore_index=True)[PHYSICAL + ["solvent_smiles"]]
        .drop_duplicates(PHYSICAL)
        .to_dict("records")
    )
    for _, curve in table.iterrows():
        for solvent in (curve["solvent_smiles_1"], curve["solvent_smiles_2"]):
            pure_queries.append(
                pure_record(
                    curve[C.SOLUTE_COLUMN], solvent, curve[C.TEMPERATURE_COLUMN]
                )
            )
    for _, row in raw_systems.iterrows():
        for solvent in (row["solvent_smiles_1"], row["solvent_smiles_2"]):
            pure_queries.append(
                pure_record(row[C.SOLUTE_COLUMN], solvent, row[C.TEMPERATURE_COLUMN])
            )
    # Include all actual measured support temperatures, not just their 5 K bins.
    for _, row in full.iterrows():
        if pd.isna(row["solvent_smiles_2"]) or row["mole_fraction_2"] == 0:
            pure_queries.append(
                pure_record(
                    row[C.SOLUTE_COLUMN],
                    row["solvent_smiles_1"],
                    row[C.TEMPERATURE_COLUMN],
                )
            )
        elif row["mole_fraction_1"] == 0:
            pure_queries.append(
                pure_record(
                    row[C.SOLUTE_COLUMN],
                    row["solvent_smiles_2"],
                    row[C.TEMPERATURE_COLUMN],
                )
            )
    inputs = manifest["snapshot"]["inputs"]
    examples = pd.read_csv(inputs["example_curves"]["repo_relative"])
    observed = pd.read_csv(inputs["example_points"]["repo_relative"])
    validate_example_inventory(manifest, examples, observed)
    for index, curve in examples.iterrows():
        identity = int(curve.get("curve_index", index))
        if (
            float(curve["temperature_K"]) != 300
            or float(curve["raw_temperature_K"]) != 298.15
        ):
            raise ValueError("Pinned example temperatures changed")
        compositions = np.unique(
            np.concatenate(
                [
                    np.linspace(0, 1, 51),
                    observed.loc[observed["curve_index"] == identity, "f1"].to_numpy(
                        float
                    ),
                ]
            )
        )
        frame = pd.DataFrame(
            {
                "solute_smiles": curve[C.SOLUTE_COLUMN],
                "solvent_smiles_1": curve["solvent_smiles_1"],
                "solvent_smiles_2": curve["solvent_smiles_2"],
                "volume_fraction_1": compositions,
                "volume_fraction_2": 1 - compositions,
                "f1": compositions,
                "temperature_K": float(curve["temperature_K"]),
            }
        )
        frame = active_to_mole_fractions(frame, "volume")
        queries.append(frame[PHYSICAL])
        for solvent in (curve["solvent_smiles_1"], curve["solvent_smiles_2"]):
            pure_queries.append(
                pure_record(
                    curve[C.SOLUTE_COLUMN], solvent, curve[C.TEMPERATURE_COLUMN]
                )
            )
    physical_queries = pd.concat(queries, ignore_index=True)
    endpoints = physical_queries[
        (physical_queries["mole_fraction_1"] == 0)
        | (physical_queries["mole_fraction_1"] == 1)
    ]
    for _, row in endpoints.iterrows():
        solvent = (
            row["solvent_smiles_1"]
            if row["mole_fraction_1"] == 1
            else row["solvent_smiles_2"]
        )
        pure_queries.append(
            pure_record(row[C.SOLUTE_COLUMN], solvent, row[C.TEMPERATURE_COLUMN])
        )
    interior = physical_queries[
        (physical_queries["mole_fraction_1"] > 0)
        & (physical_queries["mole_fraction_1"] < 1)
    ]
    pin_csv(manifest, "fc_queries", canonical(interior))
    pin_csv(
        manifest,
        "fc_pure_queries",
        canonical(pd.DataFrame(pure_queries))[PHYSICAL + ["solvent_smiles"]],
    )

    actions = []
    for entry in folds:
        seed, fold = entry["seed"], entry["fold"]
        for family in config["models"]:
            path = (
                Path(manifest["publication_root"])
                / "models"
                / family
                / f"fold{fold}"
                / f"seed{seed}_fold{fold}"
            )
            manifest["models"] = [
                item
                for item in manifest["models"]
                if not (
                    item["model"] == family
                    and int(item["seed"]) == seed
                    and int(item["fold"]) == fold
                    and item.get("variant", "baseline") == "baseline"
                )
            ]
            provenance = {
                "state": "pending",
                "training_hash": entry["training_hashes"][family],
                "training_settings": entry["training_settings"][family],
                "train_solutes": entry["training_solutes"][family],
            }
            manifest["models"].append(
                {
                    "model": family,
                    "seed": seed,
                    "fold": fold,
                    "variant": "baseline",
                    "path": str(path),
                    "series": "MSol" if family == "msol" else "Direct",
                    "state": "pending",
                    "state_hash": None,
                    "training_provenance": provenance,
                }
            )
            actions.append(
                {
                    "model": family,
                    "seed": seed,
                    "fold": fold,
                    "action": "refit",
                    "path": str(path),
                }
            )
    manifest["snapshot"]["baseline_provenance_checks"] = actions
    manifest["snapshot"]["baseline_actions"] = {
        family: "refit" for family in config["models"]
    }
    for entry in manifest["snapshot"]["inputs"].values():
        if sha256_file(entry["path"]) != entry["sha256"]:
            raise RuntimeError(f"Input inventory changed: {entry['path']}")
    inventory = {
        "benchmark_snapshot": {
            "path": manifest["snapshot"]["path"],
            "sha256": manifest["snapshot"]["sha256"],
        },
        "benchmark_intake": {
            "path": manifest["snapshot"]["intake_path"],
            "sha256": manifest["snapshot"]["intake_sha256"],
        },
        **manifest["snapshot"]["inputs"],
    }
    for entry in inventory.values():
        if sha256_file(entry["path"]) != entry["sha256"]:
            raise RuntimeError(f"Frozen input changed: {entry['path']}")
    manifest["snapshot"]["input_inventory_sha256"] = object_hash(inventory)
    output = Path(manifest["publication_root"]) / "inputs" / "execution_manifest.json"
    if output.exists():
        previous = json.loads(output.read_text())
        if previous != manifest:
            raise RuntimeError(f"Immutable execution manifest changed: {output}")
    else:
        save_manifest(output, manifest)
    print(output)
    return output


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--publication-manifest",
        "--manifest",
        dest="manifest",
        type=Path,
        required=True,
    )
    main(parser.parse_args(argv).manifest)


if __name__ == "__main__":
    cli()
