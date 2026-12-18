"""Measurement-only support, reveal, and retained-example producers.

No J/AG regressor is refit. A subset CSV is an explicit identity inventory, not a
dataset-specific exception; stable IDs/owners always come from the signed manifest.
All scientific inputs and outputs are signed in a job-local receipt. Missing FC
keys stop the job and are exported for explicit dedicated-pure/mixture inference.

For a focused refresh, solute_subset_path/solute_subset_sha256 sign the explicit
identity inventory for support, learning, and examples_msol. Subset learning also
requires predictions_path/predictions_sha256 and
predictions_receipt_path/predictions_receipt_sha256 from the corrected support
job, including its pure_support_audit.csv; no manifest-reference fallback is used.
Its reference must cover every currently eligible query point for those owners.
Example subset exports retain original curve_index values. Support, learning,
and MSol example jobs export audited original pure-source rows and medians.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from msol.constants import (
    CONCENTRATION_COLUMN,
    FRACTION_TYPE,
    SNAPSHOT_PATH,
)
from msol.jouyban_acree import canonical_f1, curve_solvents
from msol.measurement_support import (
    add_concentration,
    audit_pure_support,
    augment_curve_endpoints,
    pure_support_points,
)
from msol.models import AutoGluonEndpoint
from msol.paper_workflow.environment import fusion_cycle_runtime
from msol.paper_workflow.few_shot.support import (
    CACHE,
    POINT,
    SERIES,
    cache_logs,
    freeze_figure2_j,
    frozen_predictions,
    learning_predictions,
    load_fc_cache,
    load_owner_model,
    normalised_cache_keys,
    prime_model,
    selected_owners,
    signed_csv,
    support_predictions,
    with_owner,
)
from msol.paper_workflow.provenance import (
    csv_signature,
    save_manifest_json,
    sha256_file,
)
from msol.paper_workflow.staging import stage_publication_inputs
from msol.pipeline import (
    endpoint_pairs,
    explode_curve_points,
    fc_endpoints_by_triple,
    fit_curve_table,
    load_binary_fold_with_endpoints,
    load_fold_frame,
    populate_endpoints,
)
from msol.utils import add_fractions


def explicit_owner_predictions(
    manifest,
    parameters,
    output,
    table,
    measured,
    expected,
    support,
    owners,
    *,
    learning,
):
    """Supply each helper its original owner; combine disjoint fold outputs."""
    from tempfile import TemporaryDirectory

    from msol.paper_workflow.evaluation import (
        summarize_learning_curve,
        validate_full_reveal,
    )
    from msol.paper_workflow.few_shot.pipeline import (
        _attach_figure2_truth,
        _learning_metrics,
    )

    full_reveal_targets = []

    frames, proofs = {}, {}
    for fold in sorted({int(owner["fold"]) for owner in owners.values()}):
        selected = {
            s: owner for s, owner in owners.items() if int(owner["fold"]) == fold
        }
        model, model_path, provenance = load_owner_model(
            manifest, fold, parameters=parameters
        )
        base = AutoGluonEndpoint.load(model_path / "endpoint_autogluon")
        if base._offsets:
            raise ValueError("Expected unanchored AG endpoint")
        full = table.loc[
            table.solute_smiles.map(
                lambda s: int(manifest["owners"][s]["fold"]) == fold
            )
        ]
        required = set(endpoint_pairs(full)) | {
            key for key in measured if key[0] in set(full.solute_smiles)
        }
        raw = fc_endpoints_by_triple(base, sorted(required))
        prime_model(model, full, raw, manifest, fold)
        frozen = freeze_figure2_j(
            model, full.loc[full.solute_smiles.isin(selected)], raw
        )
        with TemporaryDirectory(prefix="msol-f2-owner-") as directory:
            coordinates = expected.loc[expected.solute_smiles.isin(selected)].drop(
                columns=["logS_true", "logS", CONCENTRATION_COLUMN], errors="ignore"
            )
            if learning:
                proof = learning_predictions(
                    manifest,
                    parameters,
                    directory,
                    table,
                    measured,
                    coordinates,
                    selected,
                    owner_model=model,
                    raw_endpoints=raw,
                    j_predictions=frozen,
                    min_support_obs=base.min_support_obs,
                )
                target = coordinates.loc[~coordinates.is_endpoint.astype(bool)].copy()
                target["logS_pred"] = frozen_predictions(target, measured, frozen)
                full_reveal_targets.append(target.loc[np.isfinite(target.logS_pred)])
            else:
                proof = support_predictions(
                    manifest,
                    parameters,
                    directory,
                    table,
                    measured,
                    coordinates,
                    support,
                    selected,
                    owner_model=model,
                    j_predictions=frozen,
                )
            proofs[str(fold)] = {"model_provenance": provenance, "prediction": proof}
            for path in Path(directory).glob("*.csv"):
                frames.setdefault(path.name, []).append(pd.read_csv(path))
    evaluated = {}
    for name, parts in frames.items():
        frame = pd.concat(parts, ignore_index=True)
        if name in {
            "few_shot_predictions.csv",
            "endpoint_predictions.csv",
            "learning_curve_points.csv",
        }:
            frame = _attach_figure2_truth(
                frame, expected, learning=name == "learning_curve_points.csv"
            )
        evaluated[name] = frame
        frame.to_csv(Path(output) / name, index=False)
    if learning:
        points = evaluated["learning_curve_points.csv"]
        target = _attach_figure2_truth(
            pd.concat(full_reveal_targets, ignore_index=True), expected
        )
        for _, all_reveal in points.loc[points.n_requested.eq(100000)].groupby(
            "seed", sort=True
        ):
            validate_full_reveal(all_reveal, target)
        metrics = _learning_metrics(points)
        metrics.to_csv(Path(output) / "learning_curve.csv", index=False)
        summarize_learning_curve(metrics).to_csv(
            Path(output) / "learning_curve_summary.csv", index=False
        )
    return {"owners": proofs, "fixed_j": True}


def export_support_audit(measured, owners, output):
    """Sign the original source-slot observations before any retained-J inference."""
    eligible = load_fold_frame()
    raw = pd.read_csv(SNAPSHOT_PATH, low_memory=False)
    raw = raw.loc[raw.row_id.isin(eligible.row_id)]
    observations, audit = audit_pure_support(raw, measured, owners)
    observations.to_csv(output / "pure_support_source_rows.csv", index=False)
    audit.to_csv(output / "pure_support_audit.csv", index=False)
    return {
        "pure_support_validated_before_inference": True,
        "n_audited_endpoints": len(audit),
        "n_audited_source_rows": len(observations),
        "selected_solutes": sorted(owners),
    }


def inventory(manifest):
    binary, measured = load_binary_fold_with_endpoints()
    table = fit_curve_table(binary, pure_endpoints=measured)
    unknown = set(table.solute_smiles) - set(manifest["owners"])
    if unknown:
        raise ValueError(
            f"New query identities require explicit owner assignment: {sorted(unknown)}"
        )
    table = table.sort_values(
        ["solute_smiles", "solvent_system", "temperature_K"]
    ).reset_index(drop=True)
    augmented = augment_curve_endpoints(table, measured)
    points = add_concentration(explode_curve_points(augmented)[0])
    points["mf1"] = points.mole_fraction_1
    points["logS_true"] = points.logS
    points["is_endpoint"] = np.isclose(points.f1, 0) | np.isclose(points.f1, 1)
    points["row_id"] = [
        json.dumps(list(row), separators=(",", ":"))
        for row in points[POINT].itertuples(index=False, name=None)
    ]
    if points.duplicated(POINT).any():
        raise ValueError("Duplicate physical observed query keys")
    points = with_owner(points, manifest["owners"])
    supports = [pure_support_points(s, measured) for s in sorted(manifest["owners"])]
    support = pd.concat([part for part in supports if len(part)], ignore_index=True)
    support = add_concentration(with_owner(support, manifest["owners"]))
    return augmented, measured, points, support


def rebuild_examples(manifest, output, owners=None):
    entry = manifest["snapshot"]["inputs"]["example_curves"]
    examples = pd.read_csv(entry["repo_relative"])
    if len(examples) != 6:
        raise ValueError("Exactly six original example identities are required")
    examples["curve_index"] = examples.index
    if owners is not None:
        examples = examples.loc[examples.solute_smiles.isin(owners)].copy()
        if examples.empty:
            raise ValueError("Selected owners contain no retained example identities")
    full = add_fractions(load_fold_frame())
    from msol.pipeline import load_pure_endpoints

    measured = load_pure_endpoints(full)
    parts, audits = [], []
    for identity, row in examples.iterrows():
        s1, s2 = curve_solvents(row.solvent_system)
        examples.loc[identity, ["solvent_smiles_1", "solvent_smiles_2"]] = [s1, s2]
        for suffix, solvent in (("1", s1), ("2", s2)):
            endpoint = measured.get(
                (row.solute_smiles, solvent, float(row.temperature_K))
            )
            if endpoint is None or not np.isfinite(endpoint):
                raise ValueError(
                    f"Missing genuine model-isotherm endpoint: example {identity}, {solvent}"
                )
            for column in (
                f"logS{suffix}_src",
                f"logS{suffix}_fit",
                f"logS{suffix}_measured",
            ):
                if column in examples:
                    examples.loc[identity, column] = endpoint
        if not np.isfinite(float(row.raw_temperature_K)) or not np.isfinite(
            float(row.temperature_K)
        ):
            raise ValueError(f"Missing raw/model temperature: example {identity}")
        same = full.loc[
            full.solute_smiles.eq(row.solute_smiles)
            & full.source.eq(row.source)
            & np.isclose(
                full.temperature_K, float(row.raw_temperature_K), atol=1e-8, rtol=0
            )
        ]
        binary = same.loc[same.solvent_system.eq(row.solvent_system)].copy()
        binary = binary.loc[(binary.mole_fraction_1 > 0) & (binary.mole_fraction_1 < 1)]
        if binary.empty:
            raise ValueError(
                f"No genuine exact-source/raw-temperature binary query: example {identity}"
            )
        canonical = canonical_f1(binary, row.solvent_system)
        binary["f1"] = canonical
        mole = canonical_f1(
            binary,
            row.solvent_system,
            fraction_columns=("mole_fraction_1", "mole_fraction_2"),
        )
        binary["mf1"] = mole
        if "mf1" in examples:
            examples.loc[identity, "mf1"] = np.array2string(
                binary.sort_values("f1").mf1.to_numpy(), precision=12
            )
        selected = [binary]
        counts = []
        for solvent, fraction in ((s1, 1.0), (s2, 0.0)):
            pure = same.loc[
                (same.solvent_smiles_1.eq(solvent) & same.mole_fraction_1.eq(1))
                | (same.solvent_smiles_2.eq(solvent) & same.mole_fraction_2.eq(1))
            ].copy()
            if pure.empty:
                raise ValueError(
                    f"No genuine exact-source/raw-temperature pure support: example {identity}, {solvent}"
                )
            pure["f1"] = fraction
            pure["mf1"] = fraction
            selected.append(pure)
            counts.append(len(pure))
        observations = pd.concat(selected, ignore_index=True)
        values = observations[CONCENTRATION_COLUMN].to_numpy(float)
        if not np.isfinite(values).all() or not (values > 0).all():
            raise ValueError("Invalid genuine measured example concentrations")
        observations["curve_index"], observations["logS"] = identity, np.log10(values)
        observations["mole_fraction_1"] = observations.mf1
        observations["mole_fraction_2"] = 1 - observations.mf1
        parts.append(
            observations[
                [
                    "curve_index",
                    "f1",
                    "logS",
                    "mf1",
                    "mole_fraction_1",
                    "mole_fraction_2",
                    "row_id",
                    "source",
                    "temperature_K",
                ]
            ]
        )
        audits.append(
            {
                "curve_index": identity,
                "compound_name": row.compound_name,
                "n_binary_rows": len(binary),
                "n_pure1_rows": counts[0],
                "n_pure2_rows": counts[1],
                "raw_temperature_K": float(row.raw_temperature_K),
                "model_temperature_K": float(row.temperature_K),
            }
        )
    points = pd.concat(parts, ignore_index=True)
    points.to_csv(output / "example_points.csv", index=False)
    examples.to_csv(output / "example_curves.csv", index=False)
    points.groupby(["curve_index", "f1"], sort=False).logS.agg(
        ["mean", "std", "count"]
    ).reset_index().to_csv(output / "example_errorbars.csv", index=False)
    pd.DataFrame(audits).to_csv(output / "example_measurement_audit.csv", index=False)
    return {
        "all_six_genuine": len(examples) == 6,
        "selected_example_indices": examples.index.tolist(),
        "observation_source": "pinned measurement-only snapshot; exact source/raw temperature; censored excluded",
    }


def example_predictions(manifest, parameters, output, phase, manifest_path):
    """Rebuild real observations first, then infer selected lines on AIR only."""
    owners = selected_owners(manifest, parameters)
    if phase == "examples_fc" and (
        parameters.get("solute_subset_path") or parameters.get("owner_fold") is not None
    ):
        raise ValueError("FC example subprocess does not support owner subsets")
    proof = rebuild_examples(manifest, output, owners)
    examples = pd.read_csv(output / "example_curves.csv")
    examples = examples.set_index("curve_index", drop=False)
    points = pd.read_csv(output / "example_points.csv")
    columns = ["curve_index", "f1", "logS"]
    pinned = pd.read_csv(
        manifest["snapshot"]["inputs"]["example_points"]["repo_relative"]
    )
    pinned = pinned.loc[pinned.curve_index.isin(examples.index)]
    left = points[columns].sort_values(columns).reset_index(drop=True)
    right = pinned[columns].sort_values(columns).reset_index(drop=True)
    if left.shape != right.shape or not np.allclose(
        left.to_numpy(float), right.to_numpy(float), atol=1e-8, rtol=0
    ):
        raise ValueError(
            "Register/hash new genuine example_points before source freeze; old generated observations cannot be staged"
        )
    table, measured, _, _ = inventory(manifest)
    proof.update(export_support_audit(measured, owners, output))
    if phase == "examples_fc":
        child_parameters = output / "fc_parameters.json"
        save_manifest_json(
            child_parameters,
            {
                "publication_root": manifest["publication_root"],
                "manifest_path": str(manifest_path),
            },
        )
        subprocess.run(
            [
                sys.executable,
                "scripts/paper.py",
                "worker",
                "--manifest",
                str(manifest_path),
                "--stage",
                "fc_examples",
                "--parameters",
                str(child_parameters),
            ],
            check=True,
        )
        source = Path(manifest["publication_root"]) / "examples" / "fusion_cycle"
        receipt_path = source / "receipt.json"
        receipt = json.loads(receipt_path.read_text())
        if (
            receipt["status"] != "SUCCESS"
            or receipt["input_sha256"] != manifest["snapshot"]["sha256"]
            or receipt["code_sha256"] != manifest["snapshot"]["source_sha256"]
        ):
            raise ValueError("FC example receipt source/input mismatch")
        signature = next(
            item for item in receipt["outputs"] if item["key"] == "example_predictions"
        )
        signed_csv(signature["path"], signature["sha256"])
        shutil.copyfile(signature["path"], output / "example_predictions.csv")
        proof.update(
            fusion_cycle_runtime=receipt["runtime"],
            producer_receipt_sha256=sha256_file(receipt_path),
            real_model_inference=True,
        )
        return proof
    models, contexts, provenances, frames = {}, {}, {}, []
    for identity, row in examples.iterrows():
        solute = row.solute_smiles
        owner = manifest["owners"][solute]
        fold = int(owner["fold"])
        if fold not in models:
            model, path, provenances[fold] = load_owner_model(manifest, fold)
            base = AutoGluonEndpoint.load(path / "endpoint_autogluon")
            union = pd.concat([table, examples], ignore_index=True).drop_duplicates(
                POINT[:3]
            )
            raw = fc_endpoints_by_triple(base, sorted(endpoint_pairs(union)))
            contexts[fold] = prime_model(model, union, raw, manifest, fold)
            frozen = freeze_figure2_j(
                model,
                union.loc[
                    union.solute_smiles.map(
                        lambda s: int(manifest["owners"][s]["fold"]) == fold
                    )
                ],
                raw,
            )
            if base._offsets:
                raise ValueError("Examples require the saved unanchored AG endpoint")
            models[fold] = model, base, raw, frozen
        model, base, raw, frozen = models[fold]
        unit = pd.DataFrame([row]).reset_index(drop=True)
        fractions = np.unique(
            np.r_[
                np.linspace(0, 1, 51), points.loc[points.curve_index.eq(identity), "f1"]
            ]
        )
        for label, source in (("MSol", "autogluon"), ("MSol-FS", "experimental")):
            filled = populate_endpoints(
                unit,
                source,
                measured=measured,
                fc=base,
                endpoint_columns=model.endpoint_columns,
            )
            if not np.isfinite(filled[list(model.endpoint_columns)]).all(axis=1).all():
                raise ValueError(
                    f"Missing genuine/saved endpoint: example {identity} {source}"
                )
            grid = unit.loc[unit.index.repeat(len(fractions))].reset_index(drop=True)
            grid["f1"] = fractions
            line = {
                0: frozen_predictions(
                    grid, raw if source == "autogluon" else measured, frozen
                )
            }
            if (
                set(line) != {0}
                or len(line[0]) != len(fractions)
                or not np.isfinite(line[0]).all()
            ):
                raise ValueError(f"Incomplete real example line: {identity} {label}")
            frame = pd.DataFrame(
                {
                    "curve_index": identity,
                    "model": label,
                    "solute_smiles": solute,
                    "solvent_smiles_1": row.solvent_smiles_1,
                    "solvent_smiles_2": row.solvent_smiles_2,
                    "temperature_K": float(row.temperature_K),
                    "f1": fractions,
                    "logS_pred": line[0],
                }
            )
            from msol.paper_workflow.evaluation import active_to_mole_fractions

            frames.append(active_to_mole_fractions(frame, FRACTION_TYPE))
    pd.concat(frames, ignore_index=True).sort_values(
        ["curve_index", "model", "f1"]
    ).to_csv(output / "example_predictions.csv", index=False)
    proof.update(
        model_provenance=provenances, prime_order=contexts, real_model_inference=True
    )
    return proof


def signed_json(path, signature):
    if not signature or sha256_file(path) != signature:
        raise ValueError(f"Unsigned or changed provenance JSON: {path}")
    return json.loads(Path(path).read_text())


def complete_fc_cache(manifest, parameters, output, manifest_path):
    """Verify the provisioned environment, then infer in a fresh interpreter."""
    provenance = signed_json(
        parameters["fc_provenance_path"], parameters["fc_provenance_sha256"]
    )
    base_signature = (
        parameters.get("cache_sha256")
        or manifest["artifacts"]["fusion_cycle_cache"]["sha256"]
    )
    if (
        provenance["base_cache_sha256"] != base_signature
        or provenance.get("state") != "complete"
    ):
        raise ValueError("Accepted FC provenance does not bind the signed base cache")
    runtime = fusion_cycle_runtime(manifest, provenance["checkpoint_hashes"])
    if runtime["source_hashes"] != provenance["source_hashes"]:
        raise ValueError(
            "FC completion source/density model differs from accepted cache"
        )
    for name in (
        "numpy",
        "pandas",
        "rdkit",
        "scikit-learn",
        "torch",
        "chemprop",
        "lightning",
    ):
        if runtime["dependencies"][name] != provenance["dependencies"][name]:
            raise ValueError(f"FC completion changed scientific dependency: {name}")
    runtime_path = output / "installation.json"
    save_manifest_json(runtime_path, runtime)
    child = dict(
        parameters,
        phase="fc_complete_inference",
        manifest_path=str(manifest_path),
        output_dir=str(output / "inference"),
        fc_runtime_path=str(runtime_path),
        fc_runtime_sha256=sha256_file(runtime_path),
    )
    child_path = output / "inference_parameters.json"
    save_manifest_json(child_path, child)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "msol.paper_workflow.measurement_support",
            "--parameters",
            str(child_path),
        ],
        check=True,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
        },
    )
    receipt_path = output / "inference" / "receipt.json"
    receipt = signed_json(receipt_path, sha256_file(receipt_path))
    if (
        receipt["status"] != "SUCCESS"
        or receipt["input_sha256"] != manifest["snapshot"]["sha256"]
        or receipt["code_sha256"] != manifest["snapshot"]["source_sha256"]
    ):
        raise ValueError("Fresh FC subprocess input/source receipt differs")
    for signature in receipt["outputs"]:
        signed_csv(signature["path"], signature["sha256"])
        shutil.copyfile(signature["path"], output / Path(signature["path"]).name)
    return {
        "installation": runtime,
        "fresh_inference_subprocess": True,
        "inference_receipt_sha256": sha256_file(receipt_path),
        **receipt["proof"],
    }


def complete_fc_inference(manifest, parameters, output):
    """Only explicitly missing physical requests are inferred, never a fallback."""
    from msol.models import FusionCycle

    runtime = signed_json(
        parameters["fc_runtime_path"], parameters["fc_runtime_sha256"]
    )
    provenance = signed_json(
        parameters["fc_provenance_path"], parameters["fc_provenance_sha256"]
    )
    if (
        runtime["checkpoint_hashes"] != provenance["checkpoint_hashes"]
        or runtime["source_hashes"] != provenance["source_hashes"]
    ):
        raise ValueError(
            "Fresh FC inference runtime differs from signed accepted ensemble/source"
        )
    requests = signed_csv(
        parameters["missing_keys_path"], parameters["missing_keys_sha256"]
    )
    # Accept either raw signed physical requests or the normalized audit export;
    # retain the unrounded observed coordinate for real local-model inference.
    if "mole_fraction_1_exact" in requests:
        requests["mole_fraction_1"] = requests.mole_fraction_1_exact
    elif "mf1" in requests and not np.allclose(
        requests.mf1, requests.mole_fraction_1, atol=1e-8, rtol=0
    ):
        raise ValueError(
            "Missing request mf1 disagrees with observed physical provenance"
        )
    keys = normalised_cache_keys(requests)
    for column in keys:
        requests[column] = keys[column]
    if requests.empty or requests.duplicated(CACHE).any():
        raise ValueError(
            "Missing request inventory is empty or has rounded-key collisions"
        )
    numbers = requests[
        ["mole_fraction_1", "mole_fraction_1_exact", "temperature_K"]
    ].to_numpy(float)
    if (
        not np.isfinite(numbers).all()
        or not requests.mole_fraction_1_exact.between(0, 1).all()
        or not requests.temperature_K.gt(0).all()
    ):
        raise ValueError("Nonphysical FC request coordinate or temperature")
    if not np.allclose(
        requests.mole_fraction_1,
        requests.mole_fraction_1_exact.round(6),
        atol=0,
        rtol=0,
    ):
        raise ValueError("Rounded FC request key disagrees with observed physical mf1")
    base = load_fc_cache(manifest, parameters)
    already = base.reindex(pd.MultiIndex.from_frame(requests[CACHE])).to_numpy(float)
    if np.isfinite(already).any():
        raise ValueError("Completion may infer only absent base-cache keys")
    pure_mask = requests.solvent_smiles_2.eq("")
    if (
        not requests.loc[pure_mask, "mole_fraction_1_exact"].eq(1).all()
        or not requests.loc[~pure_mask, "mole_fraction_1_exact"]
        .between(0, 1, inclusive="neither")
        .all()
    ):
        raise ValueError("Pure requests must be normalized to solvent2empty/mole1=1")
    predicted = np.full(len(requests), np.nan)
    models = {}
    repo = manifest["remote_paths"]["fusion_cycle_repo"]
    if (~pure_mask).any():
        mixture = requests.loc[~pure_mask].copy()
        mixture["mole_fraction_1"] = mixture.mole_fraction_1_exact
        mixture["mole_fraction_2"] = 1 - mixture.mole_fraction_1
        models["mixture"] = FusionCycle(
            backend="local",
            repo_path=repo,
            cache_path=None,
            ln_gamma_cache_path=None,
            num_ensembles=5,
        )
        values = np.asarray(models["mixture"].predict(mixture), dtype=float)
        if values.shape != (len(mixture),):
            raise ValueError("FC mixture completion returned a different request count")
        predicted[~pure_mask.to_numpy()] = values
    if pure_mask.any():
        pure = requests.loc[pure_mask]
        triples = list(
            pure[["solute_smiles", "solvent_smiles_1", "temperature_K"]].itertuples(
                index=False, name=None
            )
        )
        models["pure"] = FusionCycle(
            backend="local",
            repo_path=repo,
            cache_path=None,
            ln_gamma_cache_path=None,
            num_ensembles=5,
        )
        logs = models["pure"].predict_endpoint_triples(triples)
        predicted[pure_mask.to_numpy()] = np.power(10.0, [logs[key] for key in triples])
    if not np.isfinite(predicted).all() or not (predicted > 0).all():
        requests.loc[~np.isfinite(predicted) | (predicted <= 0)].to_csv(
            output / "invalid_fc_predictions.csv", index=False
        )
        raise ValueError(
            "Real FC completion must return finite strictly positive concentrations"
        )
    added = requests[CACHE].copy()
    added["concentration_mol_per_L"] = predicted
    combined = pd.concat(
        [base.rename("concentration_mol_per_L").reset_index(), added], ignore_index=True
    )
    if combined.duplicated(CACHE).any() or len(combined) != len(base) + len(added):
        raise ValueError("FC completion collision or base row loss")
    lookup = combined.set_index(CACHE).concentration_mol_per_L
    required = signed_csv(
        parameters["required_keys_path"], parameters["required_keys_sha256"]
    )
    required_physical = required.copy()
    if "mole_fraction_1_exact" in required_physical:
        required_physical["mole_fraction_1"] = required_physical.mole_fraction_1_exact
    required_keys = normalised_cache_keys(required_physical)[CACHE]
    values = lookup.reindex(pd.MultiIndex.from_frame(required_keys)).to_numpy(float)
    if not np.isfinite(values).all() or not (values > 0).all():
        required.loc[~np.isfinite(values) | (values <= 0)].to_csv(
            output / "remaining_missing_fc_keys.csv", index=False
        )
        raise ValueError(
            "Extended FC cache does not cover 100% of frozen required inventory"
        )
    companion = manifest["artifacts"]["fusion_cycle_cache"]["companions"][
        "fusion_cycle_cache_physical"
    ]
    if sha256_file(companion["path"]) != companion["sha256"]:
        raise ValueError("Signed physical base cache changed")
    physical = requests[CACHE].copy()
    physical["mole_fraction_1"] = requests.mole_fraction_1_exact
    physical["concentration_mol_per_L"] = predicted
    physical_output = output / "fusion_cycle_cache_physical.csv"
    shutil.copyfile(companion["path"], physical_output)
    physical.to_csv(physical_output, index=False, header=False, mode="a")
    cache_output = output / "fusion_cycle_predictions.csv"
    base_path = (
        parameters.get("cache_path")
        or manifest["artifacts"]["fusion_cycle_cache"]["path"]
    )
    shutil.copyfile(base_path, cache_output)
    # Never reserialize accepted base floats: CSV parsing can shift an ULP.
    added.to_csv(cache_output, index=False, header=False, mode="a")
    audit = requests.copy()
    audit["concentration_mol_per_L"], audit["logS_pred"] = (
        predicted,
        np.log10(predicted),
    )
    audit["backend"] = np.where(pure_mask, "dedicated_pure", "mixture")
    audit.to_csv(output / "fc_completion_physical_provenance.csv", index=False)
    return {
        "base_cache_sha256": parameters.get("cache_sha256")
        or manifest["artifacts"]["fusion_cycle_cache"]["sha256"],
        "base_rows": len(base),
        "new_rows": len(added),
        "extended_rows": len(combined),
        "n_required_physical_requests": len(required),
        "n_required_cached_keys": len(required[CACHE].drop_duplicates()),
        "required_coverage": 1.0,
        "positive_unclipped": True,
        "base_cache_unchanged": True,
        "local_runtime": {
            name: model.local_runtime_provenance() for name, model in models.items()
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", type=Path)
    parser.add_argument("--publication-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--phase",
        choices=[
            "inventory",
            "support",
            "learning",
            "example_observations",
            "examples_msol",
            "examples_fc",
            "fc_cache_audit",
            "fc_complete",
            "fc_complete_inference",
        ],
    )
    parser.add_argument("--owner-fold", type=int)
    parser.add_argument("--series", nargs="+", choices=SERIES)
    parser.add_argument("--solute-subset-path", type=Path)
    parser.add_argument("--solute-subset-sha256")
    parser.add_argument("--curve-subset-path", type=Path)
    parser.add_argument("--curve-subset-sha256")
    parser.add_argument("--reveal-seed", type=int, choices=[42, 43, 44])
    for name in (
        "cache",
        "missing-keys",
        "required-keys",
        "fc-provenance",
        "fc-runtime",
        "predictions",
        "predictions-receipt",
    ):
        parser.add_argument(f"--{name}-path", type=Path)
        parser.add_argument(f"--{name}-sha256")
    args = parser.parse_args(argv)
    path = args.parameters
    parameters = yaml.safe_load(Path(path).read_text()) if path else {}
    for key, value in vars(args).items():
        if value is not None and key != "parameters":
            parameters["manifest_path" if key == "publication_manifest" else key] = (
                str(value) if isinstance(value, Path) else value
            )
    manifest_path = parameters["manifest_path"]
    manifest = stage_publication_inputs(manifest_path)
    os.environ["MSOL_SOURCE_BUNDLE_SHA256"] = manifest["snapshot"]["source_sha256"]
    root = Path(manifest["publication_root"])
    if parameters.get("publication_root", str(root)) != str(root):
        raise ValueError("Publication root differs from pinned manifest")
    phase = parameters["phase"]
    if parameters.get("curve_subset_path") and phase not in {"inventory", "support"}:
        raise ValueError("Curve subsets are only supported for inventory/support")
    output = Path(
        parameters.get("output_dir")
        or root
        / "measurement_support"
        / phase
        / f"fold{parameters.get('owner_fold', 'all')}"
        / f"reveal{parameters.get('reveal_seed', 'all')}"
    )
    if not output.is_relative_to(root):
        raise ValueError("Support outputs must be inside immutable publication root")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "receipt.json").exists():
        raise FileExistsError("Completed support receipt is immutable")
    receipt = {
        "parameters": parameters,
        "input_sha256": manifest["snapshot"]["sha256"],
        "intake_sha256": manifest["snapshot"]["intake_sha256"],
        "code_sha256": manifest["snapshot"]["source_sha256"],
        "manifest_sha256": sha256_file(manifest_path),
        "phase": phase,
    }
    try:
        if phase == "example_observations":
            proof = rebuild_examples(manifest, output)
        elif phase in {"examples_msol", "examples_fc"}:
            proof = example_predictions(
                manifest, parameters, output, phase, manifest_path
            )
        elif phase == "fc_complete":
            proof = complete_fc_cache(manifest, parameters, output, manifest_path)
        elif phase == "fc_complete_inference":
            proof = complete_fc_inference(manifest, parameters, output)
        else:
            owners = selected_owners(manifest, parameters)
            table, measured, expected, support = inventory(manifest)
            if parameters.get("curve_subset_path"):
                if phase not in {"inventory", "support"}:
                    raise ValueError(
                        "Curve subsets are for affected FS prediction units, never learning cohorts"
                    )
                curves = signed_csv(
                    parameters["curve_subset_path"],
                    parameters.get("curve_subset_sha256"),
                )[POINT[:3]]
                if curves.isna().any().any() or curves.duplicated().any():
                    raise ValueError(
                        "Affected curve subset has null or duplicate isotherms"
                    )
                keys = table[POINT[:3]].drop_duplicates()
                joined = curves.merge(
                    keys,
                    on=POINT[:3],
                    how="left",
                    validate="one_to_one",
                    indicator=True,
                )
                if not joined._merge.eq("both").all():
                    raise ValueError(
                        "Affected requested curve lacks genuine eligible query"
                    )
                owners = {
                    s: owner
                    for s, owner in owners.items()
                    if s in set(curves.solute_smiles)
                }
                if not owners:
                    raise ValueError(
                        "Affected curve subset does not intersect the selected owner shard"
                    )
                expected = expected.merge(curves, on=POINT[:3], validate="many_to_one")
            expected = expected.loc[expected.solute_smiles.isin(owners)].copy()
            support_selected = support.loc[support.solute_smiles.isin(owners)].copy()
            support_proof = export_support_audit(measured, owners, output)
            expected.to_csv(output / "expected_points.csv", index=False)
            support_selected.to_csv(output / "pure_support_points.csv", index=False)
            required_keys = pd.concat(
                [
                    normalised_cache_keys(expected),
                    normalised_cache_keys(support_selected),
                ],
                ignore_index=True,
            ).drop_duplicates()
            required_keys.to_csv(output / "required_fc_keys.csv", index=False)
            if phase == "fc_cache_audit":
                cache = load_fc_cache(manifest, parameters)
                errors = []
                for kind, frame in (
                    ("pure_support", support_selected),
                    (
                        "binary_query",
                        expected.loc[
                            expected.solute_smiles.isin(support_selected.solute_smiles)
                        ],
                    ),
                ):
                    try:
                        cache_logs(frame, cache, output, kind)
                    except ValueError as exc:
                        errors.append(str(exc))
                if errors:
                    raise ValueError("; ".join(errors))
            if phase == "support":
                example = manifest["artifacts"]["example_curves"]
                parameters.setdefault("example_curves_path", example["path"])
                parameters.setdefault("example_curves_sha256", example["sha256"])
                if "MSol-FS" in parameters.get("series", SERIES):
                    proof = explicit_owner_predictions(
                        manifest,
                        parameters,
                        output,
                        table,
                        measured,
                        expected,
                        support,
                        owners,
                        learning=False,
                    )
                else:
                    proof = support_predictions(
                        manifest,
                        parameters,
                        output,
                        table,
                        measured,
                        expected,
                        support,
                        owners,
                    )
            elif phase == "learning":
                proof = explicit_owner_predictions(
                    manifest,
                    parameters,
                    output,
                    table,
                    measured,
                    expected,
                    support,
                    owners,
                    learning=True,
                )
            else:
                proof = {
                    "no_model_inference": True,
                    "n_owners": len(owners),
                    "n_points": len(expected),
                    "n_query_points": int((~expected.is_endpoint).sum()),
                    "n_support_points": len(support_selected),
                }
            proof.update(support_proof)
        receipt.update(status="SUCCESS", proof=proof)
    except Exception:
        receipt.update(status="FAILED", traceback=traceback.format_exc())
        save_manifest_json(output / "failure_receipt.json", receipt)
        raise
    receipt["outputs"] = [csv_signature(path) for path in sorted(output.glob("*.csv"))]
    save_manifest_json(output / "receipt.json", receipt)


if __name__ == "__main__":
    main()
