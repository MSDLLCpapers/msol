"""Immutable publication inputs and portable model/content provenance."""

import hashlib
import json
import tempfile
from pathlib import Path

import pandas as pd

MANIFEST_KEYS = {
    "publication_id",
    "publication_root",
    "snapshot",
    "settings",
    "remote_paths",
    "local_paths",
    "folds",
    "owners",
    "models",
    "jobs",
    "artifacts",
}
ARTIFACT_KEYS = {
    "msol_predictions",
    "direct_predictions",
    "fusion_cycle_predictions",
    "fusion_cycle_cache",
    "few_shot_predictions",
    "learning_curve",
    "learning_curve_summary",
    "fitted_train_predictions",
    "msol_fc_endpoint_predictions",
    "figure1b_selection",
    "figure1b_msol_grid",
    "figure1b_direct_grid",
    "example_curves",
    "example_points",
    "example_predictions",
    "fraction_analysis_dir",
}
DERIVED_ARTIFACT_KEYS = {"mixture_learning_reports"}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def object_hash(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def source_inventory(root=Path(".")):
    from msol.paper_workflow.release import public_files

    root = Path(root)
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in public_files(root)
    }


def _canonical_absolute_path(value):
    if not isinstance(value, (str, Path)):
        return False
    path = Path(value)
    return path.is_absolute() and ".." not in path.parts and str(path) == str(value)


def execution_path(manifest, path) -> Path:
    """Map a signed producer path to collected bytes, without changing its identity."""
    transport = manifest.get("snapshot", {}).get("db_execution")
    if transport is None:
        return Path(path)
    root, local_root = transport["root"], transport["local_root"]
    if not all(_canonical_absolute_path(value) for value in (root, local_root, path)):
        raise ValueError("Execution paths must be canonical absolute paths")
    producer = Path(path)
    try:
        suffix = producer.relative_to(Path(root))
    except ValueError as exc:
        raise ValueError(f"Producer path escapes execution root: {path}") from exc
    local = Path(local_root) / suffix
    if not local.resolve().is_relative_to(Path(local_root).resolve()):
        raise ValueError(f"Collected path escapes local execution root: {local}")
    return local


def load_manifest(path):
    manifest = json.loads(Path(path).read_text())
    missing = MANIFEST_KEYS - manifest.keys()
    if missing:
        raise ValueError(f"Publication manifest missing keys: {sorted(missing)}")
    root = manifest["publication_root"]
    if not _canonical_absolute_path(root):
        raise ValueError(
            "publication_root must be a canonical absolute filesystem path"
        )
    for key, value in manifest["remote_paths"].items():
        if not _canonical_absolute_path(value):
            raise ValueError(f"Non-canonical absolute remote path: {key}={value}")
    unknown = set(manifest["local_paths"]) - ARTIFACT_KEYS - DERIVED_ARTIFACT_KEYS
    if unknown:
        raise ValueError(f"Forbidden local artifact keys: {sorted(unknown)}")
    for value in manifest["local_paths"].values():
        if Path(value).is_absolute() or ".." in Path(value).parts:
            raise ValueError(f"Local artifact must be repository-relative: {value}")
    return manifest


def save_manifest(path, manifest):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(manifest, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def verify_source(manifest):
    root = Path(manifest["snapshot"].get("source_root", Path.cwd())).resolve()
    for name, expected in manifest["snapshot"]["source_files"].items():
        source = root / name
        if not source.resolve().is_relative_to(root):
            raise RuntimeError(f"Publication source escapes its signed root: {name}")
        if sha256_file(source) != expected:
            raise RuntimeError(f"Publication source changed: {name}")
    if (
        object_hash(manifest["snapshot"]["source_files"])
        != manifest["snapshot"]["source_sha256"]
    ):
        raise RuntimeError("Publication source inventory hash mismatch")


# A repair may change transport/readers, never the producer or canonical split.
# FC is independent of measured-train/AG-test MSol and Direct baseline values.
ASSEMBLY_REPAIR_EXCLUSIONS = {
    "src/msol/paper_workflow/assembly.py": "assembly-only validation and artifact transport",
    "src/msol/paper_workflow/provenance.py": "immutable provenance and artifact transport",
    "src/msol/paper_workflow/cli.py": "assembly dispatch; original workers remain pinned to their source",
    "docs/paper_runtime.md": "nonexecuted runtime documentation",
    "src/msol/models/fusion_cycle.py": "FC runtime only; baseline uses experimental/AG endpoints and no FC grid",
    "scripts/03_predict_fusion_cycle.py": "independent FC producer; not executed by baseline or preflight",
}


def source_cutover_proof(original, current):
    """Reject every unapproved source difference, including additions/deletions."""
    differences = {
        name: {
            "original_sha256": original.get(name),
            "current_sha256": current.get(name),
            "reason": ASSEMBLY_REPAIR_EXCLUSIONS.get(name),
        }
        for name in sorted(original.keys() | current.keys())
        if original.get(name) != current.get(name)
    }
    forbidden = [name for name, entry in differences.items() if not entry["reason"]]
    if forbidden:
        raise RuntimeError(
            f"Assembly repair changes protected producer source: {forbidden}"
        )
    protected = {
        name: signature
        for name, signature in original.items()
        if name not in ASSEMBLY_REPAIR_EXCLUSIONS
    }
    return {
        "protected_source_files": protected,
        "protected_source_sha256": object_hash(protected),
        "differences": differences,
    }


def input_content_inventory(manifest):
    """Path-independent frozen inputs: relocation cannot alter bytes or staging."""
    snapshot = manifest["snapshot"]
    return {
        "snapshot": snapshot["sha256"],
        "intake": snapshot["intake_sha256"],
        "inputs": {
            name: {key: value for key, value in entry.items() if key != "path"}
            for name, entry in snapshot["inputs"].items()
        },
    }


def pinned_reuse_manifest(manifest, name):
    """Load an immutable original manifest; never rewrite old job provenance."""
    proof = manifest["snapshot"]["assembly_reuse"][name]
    path = Path(proof["manifest_path"])
    if not str(path).startswith(manifest["publication_root"] + "/inputs/provenance/"):
        raise RuntimeError(
            "Reuse proof must be pinned under the new publication inputs"
        )
    if sha256_file(path) != proof["manifest_sha256"]:
        raise RuntimeError(f"Original {name} manifest hash mismatch")
    original = load_manifest(path)
    if (
        original["publication_id"] != proof["publication_id"]
        or original["publication_root"] != proof["publication_root"]
        or original["snapshot"]["source_sha256"] != proof["source_sha256"]
        or object_hash(original["snapshot"]["source_files"]) != proof["source_sha256"]
        or input_content_inventory(original) != input_content_inventory(manifest)
    ):
        raise RuntimeError(f"Original {name} publication/input/source proof mismatch")
    for field in ("settings", "folds", "owners"):
        if original[field] != manifest[field]:
            raise RuntimeError(f"Assembly repair changes {name} {field}")
    if (
        source_cutover_proof(
            original["snapshot"]["source_files"], manifest["snapshot"]["source_files"]
        )
        != proof["source_cutover"]
    ):
        raise RuntimeError(f"Original {name} protected producer fingerprints differ")
    return original


def verify_inference_reuse(manifest, job, original, name):
    """Reuse signed completed inference only when its scientific sources are unchanged."""
    expected_stage = {
        "fusion_cycle": "fusion_cycle",
        "fc_examples": "fc_examples",
        "msol_examples": "msol_examples",
        "fitted_train": "endpoint_ablation",
    }.get(name)
    if expected_stage is None or job["stage"] != expected_stage:
        raise RuntimeError("Unsupported inference reuse stage")
    if name == "fitted_train" and job["parameters"].get("variant") != "fitted_train":
        raise RuntimeError(
            "Only the independent fitted-training ablation can be reused"
        )
    proof = manifest["snapshot"]["assembly_reuse"][name]
    scientific_changes = set(proof["source_cutover"]["differences"]) - {
        "src/msol/paper_workflow/assembly.py",
        "src/msol/paper_workflow/provenance.py",
        "src/msol/paper_workflow/cli.py",
        "docs/paper_runtime.md",
    }
    # These producers never execute script03. Its physical-query correction cannot
    # alter their outputs; the FC model implementation itself remains protected.
    if name in {"fc_examples", "msol_examples", "fitted_train"}:
        scientific_changes.discard("scripts/03_predict_fusion_cycle.py")
    if scientific_changes:
        raise RuntimeError(
            f"Inference reuse changes scientific code: {sorted(scientific_changes)}"
        )
    matches = [old for old in original["jobs"] if old["run_id"] == job["run_id"]]
    if len(matches) != 1 or matches[0] != job:
        raise RuntimeError("Original inference run record changed")
    if object_hash(job) not in proof["job_record_hashes"]:
        raise RuntimeError("Inference job is outside the exact pinned reuse inventory")
    verify_original_receipt(job, original)
    return original["snapshot"]["source_sha256"]


def verify_original_receipt(job, original):
    """Verify the original SUCCESS receipt and exact source/root/spec binding."""
    root = (
        original["snapshot"]
        .get("db_execution", {})
        .get("root", original["publication_root"])
    )
    if (
        job.get("status") != "SUCCESS"
        or not job.get("run_id")
        or not job.get("profile")
        or Path(job["receipt_path"])
        != execution_path(original, job.get("remote_receipt_path", job["receipt_path"]))
        or not Path(job.get("remote_receipt_path", job["receipt_path"])).is_relative_to(
            root
        )
        or sha256_file(job["receipt_path"]) != job["receipt_sha256"]
    ):
        raise RuntimeError("Original job is not receipt-verified SUCCESS")
    receipt = json.loads(Path(job["receipt_path"]).read_text())
    for field, expected in (
        ("status", "SUCCESS"),
        ("stage", job["stage"]),
        ("parameters", job["parameters"]),
        ("parameters_sha256", object_hash(job["parameters"])),
        ("code_sha256", job["code_sha256"]),
        ("input_sha256", original["snapshot"]["sha256"]),
        ("outputs", job["outputs"]),
    ):
        if receipt.get(field) != expected:
            raise RuntimeError(f"Original receipt mismatch {job['run_id']}: {field}")
    transport = original["snapshot"].get("db_execution")
    if job.get("backend") == "db" and transport:
        producer_binding_valid = (
            job.get("manifest_sha256") == transport["manifest_sha256"]
            and job.get("bootstrap_sha256") == transport["bootstrap_sha256"]
        )
    else:
        producer_binding_valid = (
            job.get("spec_sha256")
            == original["snapshot"]["source_files"].get(job.get("spec"))
            and job.get("spec") is not None
        )
    if (
        job["parameters"]["publication_root"] != root
        or job["input_sha256"] != original["snapshot"]["sha256"]
        or job["code_sha256"] != original["snapshot"]["source_sha256"]
        or not producer_binding_valid
        or any(
            not output["path"].startswith(root + "/") for output in receipt["outputs"]
        )
    ):
        raise RuntimeError(f"Original job source/root/spec mismatch: {job['run_id']}")
    return receipt


def verify_reused_preflight(manifest, original):
    jobs = [job for job in original["jobs"] if job["stage"] == "preflight"]
    if len(jobs) != 1:
        raise RuntimeError("Reuse requires exactly one accepted original preflight")
    receipt = verify_original_receipt(jobs[0], original)
    outputs = [
        output for output in receipt["outputs"] if output["key"] == "execution_manifest"
    ]
    if len(outputs) != 1 or sha256_file(outputs[0]["path"]) != outputs[0]["sha256"]:
        raise RuntimeError("Accepted preflight execution inventory changed")
    executed = load_manifest(outputs[0]["path"])
    for field in ("publication_id", "publication_root", "settings", "folds", "owners"):
        if executed[field] != original[field]:
            raise RuntimeError(f"Accepted preflight does not prove {field}")
    if (
        input_content_inventory(executed) != input_content_inventory(manifest)
        or executed["snapshot"]["source_files"] != original["snapshot"]["source_files"]
    ):
        raise RuntimeError("Accepted preflight input/producer inventory differs")
    proof = manifest["snapshot"]["assembly_reuse"]["baseline"]
    if proof["preflight_job_sha256"] != object_hash(jobs[0]):
        raise RuntimeError("Accepted preflight job record differs")


def verify_baseline_reuse(manifest, job, *, original=None):
    if original is None:
        original = pinned_reuse_manifest(manifest, "baseline")
        verify_reused_preflight(manifest, original)
    candidates = [
        entry for entry in original["jobs"] if entry["run_id"] == job["run_id"]
    ]
    pins = manifest["snapshot"]["assembly_reuse"]["baseline"]["jobs"]
    if (
        len(candidates) != 1
        or candidates[0] != job
        or pins.get(job["run_id"]) != object_hash(job)
        or job["stage"] != "baseline"
    ):
        raise RuntimeError("Reused baseline job is not an exact pinned original record")
    receipt = verify_original_receipt(job, original)
    expected = {
        (job["parameters"]["model"], seed, job["parameters"]["fold"])
        for seed in (100, 200, 300, 400, 500)
    }
    models = receipt.get("models", [])
    if (
        len(models) != 5
        or {(entry["model"], entry["seed"], entry["fold"]) for entry in models}
        != expected
    ):
        raise RuntimeError(
            "Original baseline receipt must carry five exact model states"
        )
    for entry in models:
        matches = [
            model
            for model in manifest["models"]
            if (model["model"], model["seed"], model["fold"])
            == (entry["model"], entry["seed"], entry["fold"])
        ]
        if len(matches) != 1 or matches[0] != entry or entry["state"] != "complete":
            raise RuntimeError(
                "Reused remote model differs from original receipt state"
            )
        provenance = verify_model_provenance(
            manifest, entry["model"], entry["seed"], entry["fold"], entry["path"]
        )
        if (
            provenance != entry["training_provenance"]
            or provenance["state_hash"] != entry["state_hash"]
        ):
            raise RuntimeError("Reused remote model training/state provenance differs")
    return original["snapshot"]["source_sha256"]


def fold_entry(manifest, seed, fold):
    matches = [
        entry
        for entry in manifest["folds"]
        if int(entry["seed"]) == int(seed) and int(entry["fold"]) == int(fold)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one fold inventory: seed={seed} fold={fold}"
        )
    return matches[0]


def state_hash(path):
    path = Path(path)
    files = sorted(
        item
        for item in path.rglob("*")
        if item.is_file() and item.name != "provenance.json"
    )
    if not files:
        raise FileNotFoundError(f"Empty model directory: {path}")
    return object_hash(
        {item.relative_to(path).as_posix(): sha256_file(item) for item in files}
    )


def resolve_model(manifest, model, seed, fold):
    matches = [
        entry
        for entry in manifest["models"]
        if entry["model"] == model
        and int(entry["seed"]) == int(seed)
        and int(entry["fold"]) == int(fold)
        and entry.get("variant", "baseline") == "baseline"
    ]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Missing/ambiguous publication model {model} seed={seed} fold={fold}"
        )
    path = matches[0].get("path", matches[0].get("uc_path"))
    if not _canonical_absolute_path(path):
        raise ValueError(
            f"Model path is not a canonical absolute filesystem path: {path}"
        )
    return Path(path)


def verify_model_provenance(manifest, model, seed, fold, path):
    path = Path(path)
    provenance = json.loads((path / "provenance.json").read_text())
    expected = fold_entry(manifest, seed, fold)
    for field, value in (
        ("model", model),
        ("seed", int(seed)),
        ("fold", int(fold)),
        ("training_hash", expected["training_hashes"][model]),
        ("training_settings", expected["training_settings"][model]),
        ("train_solutes", expected["training_solutes"][model]),
    ):
        if provenance.get(field) != value:
            raise RuntimeError(f"Incompatible model provenance {path}: {field}")
    if provenance["state_hash"] != state_hash(path):
        raise RuntimeError(f"Model state changed: {path}")
    return provenance


def write_model_provenance(manifest, model, seed, fold, path, variant=None):
    expected = fold_entry(manifest, seed, fold)
    settings = dict(expected["training_settings"][model])
    if variant == "fitted_train":
        settings["train_endpoint_source"] = "fitted"
    provenance = {
        "model": model,
        "seed": int(seed),
        "fold": int(fold),
        "variant": variant or "baseline",
        "train_solutes": expected["training_solutes"][model],
        "training_hash": expected["training_hashes"][model],
        "training_settings": settings,
        "state_hash": state_hash(path),
        "snapshot_sha256": manifest["snapshot"]["sha256"],
        "source_sha256": manifest["snapshot"]["source_sha256"],
    }
    save_manifest_json(Path(path) / "provenance.json", provenance)
    return provenance


def save_manifest_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def register_artifact(manifest, key, path, rows=None, stage=None):
    if key not in ARTIFACT_KEYS | DERIVED_ARTIFACT_KEYS:
        raise ValueError(f"Unknown publication artifact key: {key}")
    path = Path(path)
    if not path.as_posix().startswith(manifest["publication_root"] + "/"):
        raise ValueError(f"Artifact outside immutable publication root: {path}")
    if path.is_dir():
        hashes = {
            item.relative_to(path).as_posix(): sha256_file(item)
            for item in sorted(path.rglob("*"))
            if item.is_file()
        }
        if not hashes:
            raise FileNotFoundError(path)
        signature = object_hash(hashes)
    else:
        hashes = None
        signature = sha256_file(path)
    manifest["remote_paths"][key] = path.as_posix()
    manifest["artifacts"][key] = {
        "path": path.as_posix(),
        "sha256": signature,
        "rows": rows,
        "state": "complete",
        "stage": stage,
        **({"files": hashes} if hashes else {}),
    }
    return manifest["artifacts"][key]


def csv_row_count(path):
    try:
        return sum(
            len(chunk) for chunk in pd.read_csv(path, usecols=[0], chunksize=100000)
        )
    except pd.errors.EmptyDataError:
        return 0


def csv_signature(path):
    return {
        "path": Path(path).as_posix(),
        "sha256": sha256_file(path),
        "rows": csv_row_count(path) if Path(path).suffix == ".csv" else None,
    }
