"""Inference for the single pinned editorial Figure 1b selection."""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from msol.constants import (
    GRID_STEP,
    SOLUTE_COLUMN,
    SOLVENT_SYSTEM_COLUMN,
    TEMPERATURE_COLUMN,
)
from msol.direct_evaluation import direct_grid_records
from msol.models import AutoGluonEndpoint, MSol
from msol.paper_workflow.provenance import (
    fold_entry,
    resolve_model,
    sha256_file,
    verify_model_provenance,
)
from msol.paper_workflow.staging import stage_publication_inputs
from msol.pipeline import (
    fit_curve_table,
    grid_records,
    load_binary_fold_with_endpoints,
    populate_endpoints,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publication-manifest", type=Path, required=True)
    parser.add_argument("--selection-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = stage_publication_inputs(args.publication_manifest)
    registered = manifest["artifacts"]["figure1b_selection"]
    selection_path = Path(registered["path"])
    if not selection_path.resolve().is_relative_to(
        Path(manifest["publication_root"]).resolve()
    ):
        raise ValueError("Editorial selection must be inside the publication root")
    if args.selection_path.resolve() != selection_path.resolve():
        raise ValueError("Selection path is not the registered editorial artifact")
    if registered["rows"] != 1 or sha256_file(selection_path) != registered["sha256"]:
        raise RuntimeError("Editorial selection row count or immutable hash mismatch")
    selection = pd.read_csv(args.selection_path)
    if len(selection) != 1:
        raise ValueError("Figure 1b requires exactly one editorial selection row")
    selected = selection.iloc[0]
    seed, fold = int(selected["seed"]), int(selected["fold"])
    inventory = fold_entry(manifest, seed, fold)
    solute = selected[SOLUTE_COLUMN]
    for kind in ("msol", "direct"):
        if solute in inventory["training_solutes"][kind]:
            raise ValueError(f"Editorial selection is not held out from {kind}")
    msol_path = resolve_model(manifest, "msol", seed, fold)
    direct_path = resolve_model(manifest, "direct", seed, fold)
    verify_model_provenance(manifest, "msol", seed, fold, msol_path)
    verify_model_provenance(manifest, "direct", seed, fold, direct_path)
    model = MSol.load(msol_path)
    if model._pipeline is None:
        raise RuntimeError("Persisted MSol descriptor pipeline is missing")
    endpoint = AutoGluonEndpoint.load(msol_path / "endpoint_autogluon")
    if endpoint._offsets:
        raise RuntimeError(
            "Publication zero-shot endpoints must not be support anchored"
        )
    binary, measured = load_binary_fold_with_endpoints()
    selected_binary = binary.loc[
        binary[SOLUTE_COLUMN].eq(solute)
        & binary[SOLVENT_SYSTEM_COLUMN].eq(selected[SOLVENT_SYSTEM_COLUMN])
    ]
    table = fit_curve_table(
        selected_binary, degree=2 if model.use_j2 else 1, pure_endpoints=measured
    )
    table = table.loc[
        table[TEMPERATURE_COLUMN].eq(float(selected[TEMPERATURE_COLUMN]))
    ].reset_index(drop=True)
    if len(table) != 1:
        raise ValueError(
            "Pinned snapshot does not regenerate exactly one selected curve"
        )
    table = populate_endpoints(
        table, "autogluon", fc=endpoint, endpoint_columns=model.endpoint_columns
    )
    if not np.isfinite(table[list(model.endpoint_columns)].to_numpy(dtype=float)).all():
        raise RuntimeError("Selected curve has missing zero-shot endpoints")
    features = model.featurize(table, fit=False)
    j0, j1 = model.predict_j(features)
    grid = np.linspace(0, 1, round(1 / GRID_STEP) + 1)
    msol = pd.DataFrame(
        grid_records(table, j0, j1, model, grid, J2=model.predict_j2(features))
    )
    msol["seed"], msol["fold"] = seed, fold
    from autogluon.tabular import TabularPredictor

    predictor = TabularPredictor.load(str(direct_path))
    with (direct_path / "descriptor_pipeline.pkl").open("rb") as handle:
        pipeline = pickle.load(handle)
    direct = pd.DataFrame(direct_grid_records(table, pipeline, predictor, seed, fold))
    for name, frame in (
        ("figure1b_msol_grid.csv", msol),
        ("figure1b_direct_grid.csv", direct),
    ):
        if (
            len(frame) != 11
            or frame["f1"].nunique() != 11
            or not np.isfinite(frame[["f1", "logS"]].to_numpy(dtype=float)).all()
        ):
            raise RuntimeError(f"Incomplete or nonfinite editorial grid: {name}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    msol.to_csv(args.output_dir / "figure1b_msol_grid.csv", index=False)
    direct.to_csv(args.output_dir / "figure1b_direct_grid.csv", index=False)


if __name__ == "__main__":
    main()
