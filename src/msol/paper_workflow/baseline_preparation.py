"""Prepare fresh baseline inputs and audit matched or recomputed CV populations."""

import copy
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from msol.random_forest import rf_training_from_flags, rf_training_settings

from .provenance import (
    csv_signature,
    load_manifest,
    object_hash,
    save_manifest,
    sha256_file,
    source_inventory,
)
from .stages import (
    baseline_config,
    profile_training_settings,
    training_profile_from_flags,
)

CV_CELLS = {(seed, fold) for seed in (100, 200, 300, 400, 500) for fold in range(5)}
REQUIRED_INPUTS = {
    "features": "data/05_model_input/msol_unique_solutes_pred.csv",
    "catalog": "data/05_model_input/compound_catalog.csv",
    "example_curves": "data/08_reporting/paper_readiness/example_curves.csv",
    "example_points": "data/08_reporting/paper_readiness/example_points.csv",
}


def _digest(signature):
    digest = signature.get("sha256")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError("Reference file requires a signed SHA-256 digest")
    return digest


def resolve_signed_file(manifest, key, signature, *, cache_dir=None, download=False):
    """Resolve only identical signed bytes; optionally fetch the exact volume object.

    Local presentation artifacts are not substitutes for frozen scientific inputs.
    A stale local candidate is never modified by the remote fallback.
    """
    digest = _digest(signature)
    candidates = [signature.get("local_path")]
    artifact = manifest.get("artifacts", {}).get(key, {})
    if artifact.get("sha256") == digest:
        candidates.append(manifest.get("local_paths", {}).get(key))
    snapshot = manifest["snapshot"]
    if key == "benchmark_snapshot":
        candidates.append(snapshot.get("local_path"))
    elif key == "benchmark_intake":
        candidates.append(snapshot.get("intake_local_path"))
        if snapshot.get("local_path"):
            candidates.append(
                str(Path(snapshot["local_path"]).with_suffix(".intake.json"))
            )
    candidates.extend([signature.get("path"), signature.get("repo_relative")])
    mismatches = []
    for value in dict.fromkeys(value for value in candidates if value):
        path = Path(value)
        if path.is_file():
            if sha256_file(path) == digest:
                return path.resolve()
            mismatches.append(str(path))
    producer = signature.get("path")
    if not download:
        raise FileNotFoundError(
            f"Exact signed {key} unavailable locally; mismatched candidates: {mismatches}; producer: {producer}"
        )
    if (
        cache_dir is None
        or not isinstance(producer, str)
        or not producer.startswith("/Volumes/")
        or ".." in Path(producer).parts
    ):
        raise ValueError(f"Cannot download unsigned/non-volume {key}: {producer}")
    destination = Path(cache_dir) / f"{digest}-{Path(producer).name}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        subprocess.run(
            [
                "databricks",
                "fs",
                "cp",
                "--profile",
                "default",
                "dbfs:" + producer,
                str(destination),
            ],
            check=True,
        )
    if not destination.is_file() or sha256_file(destination) != digest:
        raise RuntimeError(f"Downloaded signed {key} digest mismatch: {producer}")
    return destination.resolve()


def _folds(manifest, name):
    result = {}
    if not isinstance(manifest["folds"], list):
        raise ValueError(f"{name}: CV folds must be a list")
    for entry in manifest["folds"]:
        if not isinstance(entry, dict) or any(
            isinstance(entry.get(key), bool) or not isinstance(entry.get(key), int)
            for key in ("seed", "fold")
        ):
            raise ValueError(f"{name}: invalid CV cell")
        cell = (entry["seed"], entry["fold"])
        if cell in result or cell not in CV_CELLS:
            raise ValueError(f"{name}: duplicate or unexpected CV cell {cell}")
        result[cell] = entry
    if set(result) != CV_CELLS:
        raise ValueError(
            f"{name}: incomplete CV cells; missing={sorted(CV_CELLS - result.keys())}"
        )
    return result


def _membership(values, cell, name):
    if (
        not isinstance(values, list)
        or any(not isinstance(value, str) or not value for value in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError(f"CV cell {cell}: invalid/duplicate {name}")
    return set(values)


def _same_membership(expected, actual, cell, name):
    if expected != actual:
        raise ValueError(
            f"CV cell {cell}: {name} differs; missing={sorted(expected - actual)}; extra={sorted(actual - expected)}"
        )


def _membership_delta(expected, actual):
    return {
        "reference_count": len(expected),
        "baseline_count": len(actual),
        "missing": sorted(expected - actual),
        "extra": sorted(actual - expected),
        "match": expected == actual,
    }


def _proprietary_source_inventory(candidate, proprietary_solutes, membership_policy):
    if membership_policy == "matched" and proprietary_solutes is not None:
        proprietary_solutes = set(proprietary_solutes)
        return proprietary_solutes, proprietary_solutes, set()
    snapshot = candidate["snapshot"]
    path = resolve_signed_file(
        candidate,
        "benchmark_snapshot",
        {"path": snapshot["path"], "sha256": snapshot["sha256"]},
    )
    if proprietary_solutes is None:
        frame = pd.read_csv(path, usecols=["solute_smiles", "source"])
        proprietary_solutes = set(
            frame.loc[frame.source == "proprietary_hte", "solute_smiles"].dropna()
        )
    proprietary_solutes = set(proprietary_solutes)
    if membership_policy == "matched":
        return proprietary_solutes, proprietary_solutes, set()

    from msol.constants import SOLVENT_SMILES_COLUMNS_3, TEST_ONLY_SOURCE
    from msol.pipeline import load_binary_fold, load_fold_frame, test_only_solute_set

    # Reuse the effective binary loader that determines preflight's forced holdout.
    # Raw source presence alone is not that protocol: mixed-source solutes can have
    # only pure uncensored proprietary measurements and literature binary training curves.
    binary = load_binary_fold(snapshot_path=path)
    binary_proprietary = set(test_only_solute_set(binary))
    full = load_fold_frame(snapshot_path=path)
    proprietary = full.loc[full.source == TEST_ONLY_SOURCE]
    occupied = proprietary.reindex(columns=SOLVENT_SMILES_COLUMNS_3).notna().sum(axis=1)
    pure_proprietary = set(
        proprietary.loc[occupied == 1, "solute_smiles"].dropna()
    ) - set(proprietary.loc[occupied != 1, "solute_smiles"].dropna())
    return proprietary_solutes, binary_proprietary, pure_proprietary


def _scientific_settings(settings, manifest, family):
    settings = copy.deepcopy(settings)
    if family == "msol":
        settings.pop("synergy_boost", None)
        if "solute_feature_path" in settings:
            feature = manifest["snapshot"]["inputs"]["features"]
            path = settings["solute_feature_path"]
            if path not in {feature.get("path"), feature.get("repo_relative")}:
                raise ValueError(f"Unsigned solute feature settings path: {path}")
            settings["solute_feature_path"] = {"sha256": _digest(feature)}
    return settings


def audit_baseline(reference, candidate, *, proprietary_solutes=None):
    """Audit current CV provenance against archival lineage and a signed policy.

    Matched is strict by default. Recomputed permits archival membership changes
    and effective pure-only proprietary source overlap, never binary held-out leakage,
    within-run overlap or changed scientific settings outside explicit overrides.
    """
    config = baseline_config(candidate)
    profile = config.get("ag_training")
    rf_profile = config.get("rf_training")
    membership_policy = config.get("membership_policy", "matched")
    old, new = _folds(reference, "reference"), _folds(candidate, "baseline")
    old_settings = {k: v for k, v in reference["settings"].items() if k != "baseline"}
    new_settings = {k: v for k, v in candidate["settings"].items() if k != "baseline"}
    if old_settings != new_settings:
        raise ValueError(
            "Non-boost publication scientific settings differ from reference"
        )
    if (
        candidate["settings"].get("cv_seeds") != [100, 200, 300, 400, 500]
        or candidate["settings"].get("cv_n_folds") != 5
    ):
        raise ValueError("Baseline requires the exact five seeds and five folds")
    for field in ("sha256", "intake_sha256"):
        if candidate["snapshot"][field] != reference["snapshot"][field]:
            raise ValueError(f"Baseline {field} differs from corrected reference")
    for key in ("features", "catalog"):
        if _digest(candidate["snapshot"]["inputs"][key]) != _digest(
            reference["snapshot"]["inputs"][key]
        ):
            raise ValueError(f"Baseline signed {key} differs from reference")
    if "direct" in config["models"] and membership_policy == "matched":
        # Canonical inventories pin query ownership and truth independently of
        # archived estimator predictions. Direct-specific archives are optional;
        # preflight regenerates them from the same exact signed snapshot.
        for key in ("reference_points", "reference_pure_points"):
            if key not in reference["snapshot"]["inputs"]:
                raise ValueError(f"Matched Direct reference requires signed {key}")
            if _digest(candidate["snapshot"]["inputs"][key]) != _digest(
                reference["snapshot"]["inputs"][key]
            ):
                raise ValueError(f"Baseline signed {key} differs from reference")
        for key in ("direct_reference_points", "direct_reference_pure_points"):
            if key in reference["snapshot"]["inputs"] and _digest(
                candidate["snapshot"]["inputs"][key]
            ) != _digest(reference["snapshot"]["inputs"][key]):
                raise ValueError(f"Baseline signed {key} differs from reference")
    # A matched rerun inherits the accepted effective source protocol, not the
    # older raw-source holdout rule. Membership equality remains mandatory.
    source_policy = membership_policy
    if (
        rf_profile is not None
        or baseline_config(reference).get("membership_policy") == "recomputed"
    ):
        source_policy = "recomputed"
    proprietary_solutes, binary_proprietary, pure_proprietary = (
        _proprietary_source_inventory(candidate, proprietary_solutes, source_policy)
    )
    forbidden_proprietary = (
        proprietary_solutes if source_policy == "matched" else binary_proprietary
    )
    from msol.constants import SYNERGY_BOOST

    boost = config["msol_overrides"].get("synergy_boost", SYNERGY_BOOST)
    archived_training_hashes = {
        digest for entry in old.values() for digest in entry["training_hashes"].values()
    }
    cells = []
    raw_proprietary_training, pure_proprietary_training = set(), set()
    for cell in sorted(CV_CELLS):
        before, after = old[cell], new[cell]
        train = _membership(after["train_solutes"], cell, "train_solutes")
        test = _membership(after["test_solutes"], cell, "test_solutes")
        if not train or not test:
            raise ValueError(f"CV cell {cell}: empty training/test solute split")
        memberships = {}
        for key, actual in (("train_solutes", train), ("test_solutes", test)):
            expected = _membership(before[key], cell, f"reference {key}")
            memberships[key] = _membership_delta(expected, actual)
            if membership_policy == "matched":
                _same_membership(expected, actual, cell, key)
        if train & test or train & forbidden_proprietary:
            raise ValueError(
                f"CV cell {cell}: held-out/proprietary training leakage {sorted((train & test) | (train & forbidden_proprietary))}"
            )
        source_overlap = train & proprietary_solutes
        if source_policy == "recomputed" and source_overlap - pure_proprietary:
            raise ValueError(
                f"CV cell {cell}: proprietary-source training overlap is not effective pure-only: {sorted(source_overlap - pure_proprietary)}"
            )
        raw_proprietary_training.update(source_overlap)
        pure_proprietary_training.update(source_overlap & pure_proprietary)
        for key in ("train_indices", "test_indices"):
            values = after[key]
            if (
                not isinstance(values, list)
                or not values
                or any(
                    isinstance(v, bool) or not isinstance(v, int) or v < 0
                    for v in values
                )
                or len(set(values)) != len(values)
            ):
                raise ValueError(f"CV cell {cell}: invalid recomputed {key}")
        if set(after["train_indices"]) & set(after["test_indices"]):
            raise ValueError(f"CV cell {cell}: positional train/test overlap")
        hashes = {}
        memberships["training_solutes"] = {}
        selected_source_overlap = {}
        for family in config["models"]:
            selected = _membership(
                after["training_solutes"][family], cell, f"{family} training_solutes"
            )
            archived_family = family in before["training_solutes"]
            if archived_family:
                expected_selected = _membership(
                    before["training_solutes"][family],
                    cell,
                    f"reference {family} training_solutes",
                )
            elif family == "direct":
                # Direct uses every training curve, without MSol's shape filter.
                # An MSol-only reference signs the split and Direct settings,
                # but has no previously fitted Direct population or hash.
                expected_selected = _membership(
                    before["train_solutes"], cell, "reference direct train_solutes"
                )
            else:
                raise ValueError(
                    f"CV cell {cell}: no archived {family} training population"
                )
            memberships["training_solutes"][family] = _membership_delta(
                expected_selected, selected
            )
            if not archived_family:
                memberships["training_solutes"][family]["reference_basis"] = (
                    "train_solutes"
                )
            if membership_policy == "matched":
                _same_membership(
                    expected_selected,
                    selected,
                    cell,
                    f"{family} shape-filtered training_solutes",
                )
            if family == "direct":
                _same_membership(train, selected, cell, "direct full training_solutes")
            if (
                not selected
                or not selected <= train
                or selected & (test | forbidden_proprietary)
            ):
                raise ValueError(
                    f"CV cell {cell}: {family} training solutes leak outside training split"
                )
            selected_source_overlap[family] = sorted(selected & proprietary_solutes)
            expected_settings = before["training_settings"][family]
            actual_settings = after["training_settings"][family]
            original = _scientific_settings(expected_settings, reference, family)
            expected = rf_training_settings(
                profile_training_settings(original, profile), rf_profile
            )
            actual = _scientific_settings(actual_settings, candidate, family)
            if expected != actual:
                changed = sorted(
                    key
                    for key in expected.keys() | actual.keys()
                    if expected.get(key) != actual.get(key)
                )
                raise ValueError(
                    f"CV cell {cell}: non-boost {family} training settings differ: {changed}"
                )
            if family == "msol" and actual_settings.get("synergy_boost") != boost:
                raise ValueError(
                    f"CV cell {cell}: synergy_boost differs from signed baseline config"
                )
            accepted_hash = (
                _digest({"sha256": before["training_hashes"][family]})
                if archived_family
                else None
            )
            new_hash = _digest({"sha256": after["training_hashes"][family]})
            if not archived_family and new_hash in archived_training_hashes:
                raise ValueError(
                    f"CV cell {cell}: new {family} training hash reused another reference family"
                )
            changed_training = (
                selected != expected_selected
                or original != actual
                or (
                    family == "msol" and expected_settings.get("synergy_boost") != boost
                )
            )
            if changed_training and new_hash == accepted_hash:
                raise ValueError(
                    f"CV cell {cell}: changed boost/membership/profile retained archived training hash"
                )
            hashes[family] = {"reference": accepted_hash, "baseline": new_hash}
        cells.append(
            {
                "seed": cell[0],
                "fold": cell[1],
                "training_hashes": hashes,
                "memberships": memberships,
                "proprietary_source_training_solutes": sorted(source_overlap),
                "pure_only_proprietary_training_solutes": sorted(
                    source_overlap & pure_proprietary
                ),
                "selected_proprietary_source_training_solutes": selected_source_overlap,
            }
        )
    split_match = all(
        row["memberships"][key]["match"]
        for row in cells
        for key in ("train_solutes", "test_solutes")
    )
    selected_match = all(
        membership["match"]
        for row in cells
        for membership in row["memberships"]["training_solutes"].values()
    )
    return {
        "cells": cells,
        "n_cells": len(cells),
        "membership_policy": membership_policy,
        "matched_comparison": split_match and selected_match,
        "training_memberships_match": split_match and selected_match,
        "split_memberships_match": split_match,
        "shape_filtered_memberships_match": selected_match,
        "n_changed_cells": sum(
            not all(
                membership["match"]
                for membership in (
                    row["memberships"]["train_solutes"],
                    row["memberships"]["test_solutes"],
                    *row["memberships"]["training_solutes"].values(),
                )
            )
            for row in cells
        ),
        "nonboost_settings_match": True,
        "n_proprietary_training_solutes": len(raw_proprietary_training),
        "proprietary_source_training_solutes": sorted(raw_proprietary_training),
        "n_binary_proprietary_training_solutes": 0,
        "pure_only_proprietary_training_solutes": sorted(pure_proprietary_training),
        "n_pure_only_proprietary_training_cells": sum(
            bool(row["pure_only_proprietary_training_solutes"]) for row in cells
        ),
        "training_source_caveat": (
            "Recomputed folds are not an archived matched-fold comparison. The "
            "existing protocol forces test-only solutes from effective binary "
            "proprietary inventory; pure-only proprietary-source solutes may therefore enter "
            "training. Reported source overlaps are not binary-proprietary held-out leakage."
            if membership_policy == "recomputed"
            else (
                "Matched accepted memberships under the effective binary-proprietary "
                "holdout protocol; pure-only proprietary-source training overlap retained."
                if raw_proprietary_training
                else "Matched archived memberships; no proprietary-source training solutes."
            )
        ),
    }


def validate_baseline_reference(manifest, reference_manifest):
    """Validate copied-reference identity and the signed membership-policy audit."""
    reference = (
        load_manifest(reference_manifest)
        if isinstance(reference_manifest, (str, Path))
        else reference_manifest
    )
    binding = manifest["snapshot"].get("baseline_reference")
    if not isinstance(binding, dict) or set(binding) != {"path", "sha256"}:
        raise ValueError("Baseline requires an exact copied reference binding")
    path = Path(binding["path"])
    root = Path(manifest["publication_root"])
    if ".." in path.parts or not path.resolve().is_relative_to(
        (root / "inputs").resolve()
    ):
        raise ValueError("Copied reference must be contained in baseline inputs")
    if sha256_file(path) != _digest(binding):
        raise ValueError("Copied baseline reference digest mismatch")
    copied = load_manifest(path)
    if copied != reference or (
        isinstance(reference_manifest, (str, Path))
        and sha256_file(reference_manifest) != binding["sha256"]
    ):
        raise ValueError(
            "Baseline copied reference identity differs from comparison reference"
        )
    return audit_baseline(reference, manifest)


def verify_reference_predictions(manifest, path, *, expected_boost=1.8):
    """Require complete signed MSol predictions and the expected reference arm."""
    entry = manifest["artifacts"].get("msol_predictions", {})
    if (
        entry.get("state") != "complete"
        or not isinstance(entry.get("rows"), int)
        or entry["rows"] <= 0
    ):
        raise ValueError(
            "Reference requires complete registered MSol predictions and row count"
        )
    signature = csv_signature(path)
    if signature["sha256"] != _digest(entry) or signature["rows"] != entry["rows"]:
        raise ValueError("Registered MSol reference prediction digest/rows mismatch")
    frame = pd.read_csv(path, low_memory=False)
    if (
        not {"seed", "fold"}.issubset(frame)
        or set(map(tuple, frame[["seed", "fold"]].drop_duplicates().to_numpy()))
        != CV_CELLS
    ):
        raise ValueError("Reference MSol predictions must cover all 25 exact CV cells")
    if "series" in frame and not frame.series.eq("MSol").all():
        raise ValueError("Registered MSol reference contains another estimator")
    from .evaluation import align_prediction_points

    align_prediction_points({"reference_msol": frame}, frame)
    for cell, fold in _folds(manifest, "reference").items():
        if fold["training_settings"]["msol"].get("synergy_boost") != expected_boost:
            raise ValueError(
                f"Reference CV cell {cell} is not the accepted boost {expected_boost} arm"
            )
    return frame


def audit_reference_coverage(
    predictions, reference_points, *, membership_policy="matched"
):
    """Audit corrected canonical query keys/truth independently of fold lineage."""
    from .assembly import _reference_observation_keys
    from .evaluation import align_prediction_points

    reference = _reference_observation_keys(reference_points)
    if membership_policy == "recomputed":
        from .zero_shot_comparison import archived_query_coverage

        _, counts = archived_query_coverage(predictions, reference)
    elif membership_policy == "matched":
        aligned, coverage = align_prediction_points(
            {"reference_msol": predictions}, reference
        )
        counts = {
            key: int(value)
            for key, value in coverage.iloc[0].to_dict().items()
            if key != "model"
        }
        counts["n_matched_points"] = len(aligned["reference_msol"])
    else:
        raise ValueError("Baseline membership_policy must be matched or recomputed")
    return counts | {"physical_truth_atol": 1e-8, "physical_truth_rtol": 0}


def _copy_input(source, destination, digest):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    shutil.copyfile(source, destination)
    if sha256_file(destination) != digest:
        raise RuntimeError(f"Signed input changed while copying: {source}")


def _isolated_preflight(manifest_path, sources, repository):
    with tempfile.TemporaryDirectory(prefix="msol-baseline-preflight-") as temporary:
        cwd = Path(temporary)
        for name, digest in sources.items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe signed source path: {name}")
            _copy_input(repository / relative, cwd / relative, digest)
        subprocess.run(
            [
                sys.executable,
                "scripts/paper.py",
                "worker",
                "--stage",
                "preflight",
                "--manifest",
                str(manifest_path),
            ],
            cwd=cwd,
            env={**os.environ, "PYTHONPATH": str(cwd / "src")},
            check=True,
        )


def prepare(args):
    """Prepare and accept fresh data-only preflight, never train or submit models."""
    from msol.constants import SYNERGY_BOOST

    from .cli import _accept_jobs

    if args.reference_manifest is None:
        raise ValueError("baseline preparation requires --reference-manifest")
    if args.manifest.exists():
        raise FileExistsError(args.manifest)
    repository = Path.cwd().resolve()
    root = args.run_dir.resolve()
    root.relative_to(repository)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Run directory must be empty: {root}")
    manifest_path = args.manifest.resolve()
    manifest_path.relative_to(root)
    reference_path = args.reference_manifest.resolve()
    reference = load_manifest(reference_path)
    models = getattr(args, "baseline_models", None) or ["msol", "direct"]
    requested_boost = getattr(args, "synergy_boost", None)
    config = {
        "models": models,
        "sharding": getattr(args, "baseline_sharding", None) or "fold",
        "msol_overrides": {
            "synergy_boost": SYNERGY_BOOST
            if requested_boost is None
            else requested_boost
        }
        if "msol" in models
        else {},
    }
    membership_policy = getattr(args, "baseline_membership_policy", None) or "matched"
    if membership_policy == "recomputed":
        config["membership_policy"] = membership_policy
    elif membership_policy != "matched":
        raise ValueError("Baseline membership_policy must be matched or recomputed")
    if requested_boost is not None and "msol" not in models:
        raise ValueError("--synergy-boost requires MSol selection")
    profile = training_profile_from_flags(
        ag_model_types=getattr(args, "ag_model_types", None),
        ag_dynamic_stacking=getattr(args, "ag_dynamic_stacking", None),
        ag_num_cpus=getattr(args, "ag_num_cpus", None),
        ag_time_limit=getattr(args, "ag_time_limit", None),
    )
    if profile is not None:
        config["ag_training"] = profile
    rf_profile = rf_training_from_flags(args)
    if rf_profile is not None:
        config["rf_training"] = rf_profile
    timeout = getattr(args, "baseline_job_timeout", None)
    if timeout is not None:
        config["job_timeout_seconds"] = timeout
    config = baseline_config({"settings": {"baseline": config}})
    with tempfile.TemporaryDirectory(prefix="msol-baseline-reference-") as temporary:
        cache = Path(temporary)
        predictions_path = resolve_signed_file(
            reference,
            "msol_predictions",
            reference["artifacts"].get("msol_predictions", {}),
            cache_dir=cache,
            download=True,
        )
        reference_boost = 1.8
        if "baseline" in reference["settings"]:
            reference_boost = baseline_config(reference)["msol_overrides"].get(
                "synergy_boost", SYNERGY_BOOST
            )
        predictions = verify_reference_predictions(
            reference, predictions_path, expected_boost=reference_boost
        )
        snapshot = reference["snapshot"]
        resolved = {}
        signatures = {
            "benchmark_snapshot": {
                "path": snapshot["path"],
                "sha256": snapshot["sha256"],
            },
            "benchmark_intake": {
                "path": snapshot["intake_path"],
                "sha256": snapshot["intake_sha256"],
            },
            **{name: snapshot["inputs"][name] for name in REQUIRED_INPUTS},
        }
        for name, signature in signatures.items():
            resolved[name] = resolve_signed_file(
                reference, name, signature, cache_dir=cache, download=True
            )
        sources = source_inventory()
        source_sha256 = object_hash(sources)
        copied_reference = root / "inputs/reference_manifest.json"
        manifest = {
            "publication_id": f"paper-{snapshot['sha256'][:12]}-{source_sha256[:12]}-{object_hash(config)[:12]}",
            "publication_root": str(root),
            "snapshot": {
                "path": str(root / "inputs/benchmark_snapshot.csv"),
                "local_path": (root / "inputs/benchmark_snapshot.csv")
                .relative_to(repository)
                .as_posix(),
                "sha256": snapshot["sha256"],
                "intake_path": str(root / "inputs/benchmark_snapshot.intake.json"),
                "intake_sha256": snapshot["intake_sha256"],
                "source_files": sources,
                "source_sha256": source_sha256,
                "source_scope": "portable-paper-v1",
                "inputs": {},
                "baseline_reference": {
                    "path": str(copied_reference),
                    "sha256": sha256_file(reference_path),
                },
                "baseline_actions": {family: "refit" for family in config["models"]},
                "existing_model_roots": {},
            },
            "settings": {**copy.deepcopy(reference["settings"]), "baseline": config},
            "remote_paths": {
                f"{family}_models": str(root / "models" / family)
                for family in config["models"]
            },
            "local_paths": {},
            "folds": [],
            "owners": {},
            "models": [],
            "jobs": [],
            "artifacts": {},
        }
        _copy_input(
            reference_path,
            copied_reference,
            manifest["snapshot"]["baseline_reference"]["sha256"],
        )
        for name, destination in (
            ("benchmark_snapshot", Path(manifest["snapshot"]["path"])),
            ("benchmark_intake", Path(manifest["snapshot"]["intake_path"])),
        ):
            _copy_input(resolved[name], destination, signatures[name]["sha256"])
        for name, relative in REQUIRED_INPUTS.items():
            destination = root / "inputs" / Path(relative).name
            _copy_input(resolved[name], destination, signatures[name]["sha256"])
            entry = {**csv_signature(destination), "repo_relative": relative}
            manifest["snapshot"]["inputs"][name] = entry
            if name.startswith("example_"):
                manifest["artifacts"][name] = {
                    **entry,
                    "state": "complete",
                    "stage": "preflight",
                }
                manifest["remote_paths"][name] = str(destination)
                manifest["local_paths"][name] = destination.relative_to(
                    repository
                ).as_posix()
        save_manifest(manifest_path, manifest)
        _isolated_preflight(manifest_path, sources, repository)
        executed = load_manifest(root / "inputs/execution_manifest.json")
        audit = validate_baseline_reference(executed, reference_path)
        points = pd.read_csv(
            executed["snapshot"]["inputs"]["reference_points"]["path"], low_memory=False
        )
        audit["reference_coverage"] = audit_reference_coverage(
            predictions, points, membership_policy=membership_policy
        )
        _accept_jobs(manifest, manifest_path, "preflight")
        executed["jobs"] = manifest["jobs"]
        executed["snapshot"]["baseline_audit"] = audit
        executed["artifacts"].setdefault("stages", {})["preflight"] = {
            "state": "complete"
        }
        save_manifest(manifest_path, executed)
    return str(args.manifest)
