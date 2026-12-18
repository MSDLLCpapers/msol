"""Generate Fusion-Cycle curves for Figure 2's selected example overlays.

This is separate from ``03_predict_fusion_cycle.py``, which predicts the
benchmark CV query set and exports its benchmark predictions/endpoints. Figure 2
needs dense composition grids for its selected examples (including observed
compositions at their physical mole fractions) and both raw and support-anchored
Fusion-Cycle curves. This script generates those figure-specific predictions;
it does not replace the CV prediction pipeline.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from msol.constants import FRACTION_TYPE
from msol.models import FusionCycle
from msol.paper_workflow.evaluation import active_to_mole_fractions
from msol.pipeline import fc_endpoints_by_triple, load_binary_fold_with_endpoints


def prediction_points(examples, points):
    """Plot in the active coordinate, but send mole fractions to Fusion Cycle."""
    frames = []
    for i, row in examples.iterrows():
        fractions = np.unique(
            np.r_[np.linspace(0, 1, 51), points.loc[points.curve_index.eq(i), "f1"]]
        )
        frame = pd.DataFrame(
            {
                "curve_index": i,
                "solute_smiles": row.solute_smiles,
                "solvent_smiles_1": row.solvent_smiles_1,
                "solvent_smiles_2": row.solvent_smiles_2,
                "temperature_K": float(row.temperature_K),
                "f1": fractions,
                "mole_fraction_1": fractions,
                "mole_fraction_2": 1 - fractions,
            }
        )
        frame = active_to_mole_fractions(frame, FRACTION_TYPE)
        observed = points.loc[points.curve_index.eq(i)]
        if "mf1" in observed:
            if (
                not np.isfinite(observed["mf1"]).all()
                or not observed["mf1"].between(0, 1).all()
            ):
                raise ValueError(
                    "Observed FC example mole fractions must be finite within [0, 1]"
                )
            for fraction, measured in observed.groupby("f1", sort=False):
                physical = measured["mf1"].to_numpy(float)
                if not np.allclose(physical, physical[0], atol=1e-8, rtol=0):
                    raise ValueError(
                        "Ambiguous observed physical coordinates for an example composition"
                    )
                mask = frame["f1"].eq(fraction)
                frame.loc[mask, "mole_fraction_1"] = physical[0]
                frame.loc[mask, "mole_fraction_2"] = 1.0 - physical[0]
                frame.loc[mask, "mf1"] = physical[0]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def batch_predictions(fc, examples, points, measured, pure_fc=None):
    """Use the same all-support, per-solute median offset as script 05."""
    solutes = set(examples.solute_smiles)
    support = {k: v for k, v in measured.items() if k[0] in solutes and np.isfinite(v)}
    triples = set(support)
    for row in examples.itertuples():
        triples.update(
            (row.solute_smiles, s, float(row.temperature_K))
            for s in (row.solvent_smiles_1, row.solvent_smiles_2)
        )
    endpoints = fc_endpoints_by_triple(pure_fc or fc, sorted(triples))
    for key in sorted(triples):
        if key not in endpoints or not np.isfinite(endpoints[key]):
            raise RuntimeError(
                f"Missing or invalid Fusion-Cycle pure exact key {key!r}"
            )
    offsets = {
        solute: float(
            np.median(
                [
                    value - endpoints[key]
                    for key, value in support.items()
                    if key[0] == solute and np.isfinite(endpoints.get(key, np.nan))
                ]
            )
        )
        for solute in solutes
    }
    frame = prediction_points(examples, points)
    interior = frame[frame.f1.between(0, 1, inclusive="neither")].copy()
    concentrations = np.asarray(fc.predict(interior), dtype=float)
    if len(concentrations) != len(interior):
        raise RuntimeError("Fusion-Cycle example output length mismatch.")
    for row, value in zip(interior.itertuples(), concentrations):
        if not np.isfinite(value) or value <= 0:
            key = (
                row.solute_smiles,
                row.solvent_smiles_1,
                row.solvent_smiles_2,
                row.mole_fraction_1,
                row.temperature_K,
            )
            raise RuntimeError(
                f"Invalid Fusion-Cycle example exact key {key!r}: {value}"
            )
    interior["logS_pred"] = np.log10(concentrations)
    pure = frame[~frame.f1.between(0, 1, inclusive="neither")].copy()
    pure["logS_pred"] = [
        endpoints[
            (
                r.solute_smiles,
                r.solvent_smiles_1 if r.f1 == 1 else r.solvent_smiles_2,
                r.temperature_K,
            )
        ]
        for r in pure.itertuples()
    ]
    zero = pd.concat([interior, pure], ignore_index=True)
    anchored = zero.copy()
    anchored["logS_pred"] += anchored.solute_smiles.map(offsets)
    zero["model"] = "Fusion Cycle"
    anchored["model"] = "Fusion Cycle Ref-Ens"
    result = pd.concat([zero, anchored], ignore_index=True)[
        [
            "curve_index",
            "model",
            "f1",
            "mf1",
            "mole_fraction_1",
            "mole_fraction_2",
            "temperature_K",
            "solute_smiles",
            "solvent_smiles_1",
            "solvent_smiles_2",
            "logS_pred",
        ]
    ]
    if not np.isfinite(result.logS_pred).all():
        raise RuntimeError(
            "Non-finite Fusion Cycle batch predictions or support offsets."
        )
    return result.sort_values(["curve_index", "model", "f1"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("local", "http"), default="local")
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--points", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--publication-manifest", type=Path)
    parser.add_argument("--repo-path")
    args = parser.parse_args()
    if args.publication_manifest:
        from msol.paper_workflow.provenance import load_manifest
        from msol.paper_workflow.staging import stage_publication_inputs

        stage_publication_inputs(args.publication_manifest)
        manifest = load_manifest(args.publication_manifest)
        if args.backend != "local":
            raise ValueError(
                "Publication examples require real local Fusion-Cycle inference."
            )
        if (
            args.examples.resolve()
            != Path(
                manifest["snapshot"]["inputs"]["example_curves"]["repo_relative"]
            ).resolve()
        ):
            raise ValueError("Examples must be the pinned publication example_curves.")
        if (
            args.points.resolve()
            != Path(
                manifest["snapshot"]["inputs"]["example_points"]["repo_relative"]
            ).resolve()
        ):
            raise ValueError("Points must be the pinned publication example_points.")
    _, measured = load_binary_fold_with_endpoints()
    output = batch_predictions(
        FusionCycle(backend=args.backend, repo_path=args.repo_path, cache_path=None),
        pd.read_csv(args.examples),
        pd.read_csv(args.points),
        measured,
        pure_fc=FusionCycle(
            backend=args.backend, repo_path=args.repo_path, cache_path=None
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
