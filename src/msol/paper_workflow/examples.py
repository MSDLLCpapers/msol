"""Retained-J MSol lines for the six immutable publication examples.

Model coordinates use metadata temperature_K, never raw_temperature_K. Pinned
measured points contribute evaluation compositions only, not inference targets.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from msol.constants import FRACTION_TYPE
from msol.models import AutoGluonEndpoint, MSol
from msol.paper_workflow.evaluation import active_to_mole_fractions
from msol.paper_workflow.provenance import (
    fold_entry,
    resolve_model,
    verify_model_provenance,
)
from msol.paper_workflow.staging import stage_publication_inputs
from msol.pipeline import load_measured_endpoints, populate_endpoints


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publication-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = stage_publication_inputs(args.publication_manifest)
    inputs = manifest["snapshot"]["inputs"]
    examples = pd.read_csv(inputs["example_curves"]["repo_relative"])
    points = pd.read_csv(inputs["example_points"]["repo_relative"])
    # Existing pinned metadata identifies curves by their original CSV row index.
    if "curve_index" not in examples:
        examples.insert(0, "curve_index", examples.index)
    if len(examples) != 6 or examples.curve_index.duplicated().any():
        raise ValueError("Publication requires six distinct pinned example identities")
    if set(points.curve_index) != set(examples.curve_index):
        raise ValueError("Pinned example points do not match the six curve identities")
    if not np.isfinite(points[["f1", "logS"]].to_numpy(dtype=float)).all():
        raise ValueError("Pinned measured example points must be finite")
    measured = load_measured_endpoints()
    models = {}
    frames = []
    for _, row in examples.iterrows():
        identity = row["curve_index"]
        solute = row["solute_smiles"]
        owner = manifest["owners"][solute]
        seed, fold = int(owner["seed"]), int(owner["fold"])
        if seed != 100:
            raise ValueError("Publication example ownership must use seed 100")
        inventory = fold_entry(manifest, seed, fold)
        if solute in inventory["training_solutes"]["msol"]:
            raise ValueError(f"Example solute leaked into MSol training: {solute}")
        if (seed, fold) not in models:
            path = resolve_model(manifest, "msol", seed, fold)
            verify_model_provenance(manifest, "msol", seed, fold, path)
            model = MSol.load(path)
            endpoint = AutoGluonEndpoint.load(path / "endpoint_autogluon")
            if model._pipeline is None or endpoint._pipeline is None:
                raise RuntimeError("Persisted descriptor pipelines are required")
            if endpoint._offsets:
                raise RuntimeError("MSol examples require raw zero-shot AG endpoints")
            models[seed, fold] = model, endpoint
        model, endpoint = models[seed, fold]
        table = pd.DataFrame([row]).reset_index(drop=True)
        fractions = np.unique(
            np.r_[
                np.linspace(0, 1, 51),
                points.loc[points.curve_index.eq(identity), "f1"].to_numpy(dtype=float),
            ]
        )
        if (fractions < 0).any() or (fractions > 1).any():
            raise ValueError(f"Invalid measured composition for example {identity}")
        if not np.isfinite(float(row["temperature_K"])):
            raise ValueError(f"Missing model temperature for example {identity}")
        for label, source in (("MSol", "autogluon"), ("MSol-FS", "experimental")):
            populated = populate_endpoints(
                table,
                source,
                measured=measured,
                fc=endpoint,
                endpoint_columns=model.endpoint_columns,
            )
            if not np.isfinite(
                populated[list(model.endpoint_columns)].to_numpy(dtype=float)
            ).all():
                raise RuntimeError(
                    f"Missing required {source} endpoint for example {identity}"
                )
            # Endpoint-aware J regressors must be re-featurized independently for
            # zero-shot and measured-support endpoints, without any J-model refit.
            features = model.featurize(populated, fit=False)
            j0, j1 = model.predict_j(features)
            lines = model.reconstruct_grid(
                populated, j0, j1, fractions, J2_pred=model.predict_j2(features)
            )
            if (
                set(lines) != {0}
                or not np.isfinite(lines[0]).all()
                or len(lines[0]) != len(fractions)
            ):
                raise RuntimeError(f"Incomplete real model line: {identity} {label}")
            output = pd.DataFrame(
                {
                    "curve_index": identity,
                    "model": label,
                    "solute_smiles": solute,
                    "solvent_smiles_1": row["solvent_smiles_1"],
                    "solvent_smiles_2": row["solvent_smiles_2"],
                    "temperature_K": float(row["temperature_K"]),
                    "f1": fractions,
                    "mole_fraction_1": fractions,
                    "mole_fraction_2": 1 - fractions,
                    "logS_pred": lines[0],
                }
            )
            frames.append(active_to_mole_fractions(output, FRACTION_TYPE))
    result = pd.concat(frames, ignore_index=True).sort_values(
        ["curve_index", "model", "f1"]
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_dir / "example_predictions.csv", index=False)


if __name__ == "__main__":
    main()
