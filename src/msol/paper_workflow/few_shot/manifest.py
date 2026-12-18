"""Pinned scientific configuration and held-out owner validation."""

from __future__ import annotations

import json
import math
from numbers import Real
from pathlib import Path

from msol.paper_workflow.provenance import fold_entry, sha256_file, state_hash

SUPPORT_SIZES = (0, 1, 2, 3)
FIGURE2_SUPPORT_SIZES = (0, 1, 2, 3, 5, 8, 12, 18, 100000)
REVEAL_SEEDS = (42, 43, 44)
SERIES = ("Scenario A", "Scenario D", "Lovette", "UNIFAC")
OBSERVATION_MODES = ("observed", "masked_100gL")
BINARY_SUPPORT = "pure_plus_n_binary"
INPUT_NAMES = (
    "snapshot",
    "descriptors",
    "example_curves",
    "example_points",
    "example_predictions",
    "fusion_cycle_cache",
)


def validate_figures(figures="all"):
    if figures not in {"all", "figure3"}:
        raise ValueError(f"Unknown few-shot figure scope: {figures}")
    return figures


def interaction_transfer_config(
    mode="independent", *, shared_sd=None, residual_sd=None
):
    """Validate the opt-in estimator before reading inputs or creating a run."""
    if mode == "independent":
        if shared_sd is not None or residual_sd is not None:
            raise ValueError("Hierarchy scales require hierarchical-j0 transfer")
        return None
    if mode != "hierarchical-j0":
        raise ValueError(f"Unknown interaction transfer: {mode}")
    for name, value in (("shared_sd", shared_sd), ("residual_sd", residual_sd)):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"Hierarchy {name} must be explicitly finite and positive")
        square = float(value) * float(value)
        if not math.isfinite(square) or square == 0 or not math.isfinite(1 / square):
            raise ValueError(f"Hierarchy {name} must yield finite positive precision")
    return {
        "version": 1,
        "mode": mode,
        "series": "Scenario D",
        "loading": "signed_rms_msol_j0",
        "pair_inventory": "full_solute_isotherm_prior",
        "zero_vector": "zero_loadings",
        "shared_sd": float(shared_sd),
        "residual_sd": float(residual_sd),
    }


def validate_interaction_transfer(config):
    if config is None:
        return None
    if not isinstance(config, dict):
        raise ValueError("Invalid interaction transfer configuration")
    if type(config.get("version")) is not int:
        raise ValueError("Invalid interaction transfer configuration version")
    expected = interaction_transfer_config(
        config.get("mode"),
        shared_sd=config.get("shared_sd"),
        residual_sd=config.get("residual_sd"),
    )
    if expected is None or config != expected:
        raise ValueError("Unknown or incomplete interaction transfer configuration")
    return expected


def checked_file(path, expected):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen input: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"Frozen input hash mismatch: {path}: {actual} != {expected}")
    return path


def contained_path(root, relative):
    root = Path(root).resolve()
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"Artifact path must be relative and contained: {relative}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Artifact escapes input root: {relative}")
    return path


def verify_owner(
    manifest, solute, *, seed=None, fold=None, provenance=None, model_path=None
):
    """Validate original owner identities and, when mapped, exact persisted bytes."""
    if solute not in manifest["owners"]:
        raise ValueError(f"No pinned held-out owner: {solute}")
    owner = manifest["owners"][solute]
    owner_seed, owner_fold = int(owner["seed"]), int(owner["fold"])
    if owner_seed != 100 or owner_fold not in range(5):
        raise ValueError(f"Invalid seed-100 held-out owner: {solute}: {owner}")
    if (seed is not None and int(seed) != owner_seed) or (
        fold is not None and int(fold) != owner_fold
    ):
        raise ValueError(f"Only pinned held-out owner may predict {solute}: {owner}")
    entry = fold_entry(manifest, owner_seed, owner_fold)
    if solute not in entry["test_solutes"]:
        raise ValueError(f"Owner is not an assigned test partition: {solute}")
    j_training = entry["training_solutes"]["msol"]
    endpoint_training = entry["training_solutes"].get("endpoint_autogluon", j_training)
    for label, identities in (
        ("fold", entry["train_solutes"]),
        ("J", j_training),
        ("endpoint", endpoint_training),
    ):
        if solute in identities:
            raise ValueError(
                f"Held-out solute is in {label} training identities: {solute}"
            )
    records = [
        record
        for record in manifest["models"]
        if record.get("model") == "msol"
        and int(record["seed"]) == owner_seed
        and int(record["fold"]) == owner_fold
        and record.get("variant", "baseline") == "baseline"
    ]
    if len(records) != 1 or records[0].get("state") != "complete":
        raise ValueError(
            f"Missing completed persisted owner model: seed={owner_seed} fold={owner_fold}"
        )
    record = records[0]
    path = Path(
        model_path
        if model_path is not None
        else record.get("path", record.get("uc_path", ""))
    )
    pinned = record["training_provenance"]
    if endpoint_training != j_training and "endpoint_train_solutes" not in pinned:
        raise ValueError(
            f"Missing separately bound endpoint training provenance: {path}"
        )
    candidates = [pinned]
    if provenance is not None:
        candidates.append(provenance)
    if model_path is not None:
        actual = json.loads((path / "provenance.json").read_text())
        if state_hash(path) != record["state_hash"]:
            raise ValueError(f"Mapped owner model state changed: {path}")
        if actual != pinned:
            raise ValueError(f"Mapped owner model training provenance changed: {path}")
        candidates.append(actual)
    for candidate in candidates:
        if candidate.get("train_solutes") != j_training:
            raise ValueError(
                f"J/endpoint training provenance differs from owner: {path}"
            )
        if (
            candidate.get("endpoint_train_solutes", endpoint_training)
            != endpoint_training
        ):
            raise ValueError(f"Endpoint training provenance differs from owner: {path}")
        for key, expected in (
            ("seed", owner_seed),
            ("fold", owner_fold),
            ("training_hash", entry["training_hashes"]["msol"]),
            ("training_settings", entry["training_settings"]["msol"]),
            ("state_hash", record["state_hash"]),
        ):
            if candidate.get(key) != expected:
                raise ValueError(f"Incompatible owner model {path}: {key}")
    return path


def verify_forced_test_exclusion(manifest, solutes):
    for entry in manifest["folds"]:
        for identities in [entry["train_solutes"], *entry["training_solutes"].values()]:
            leaked = set(solutes).intersection(identities)
            if leaked:
                raise ValueError(
                    f"Forced-test proprietary identities in training seed={entry['seed']} fold={entry['fold']}: {sorted(leaked)}"
                )
