"""Verify and stage immutable scientific inputs on a provisioned filesystem."""

import shutil
from pathlib import Path

from msol.paper_workflow.provenance import load_manifest, sha256_file, verify_source


def stage_publication_inputs(manifest_path):
    manifest = load_manifest(manifest_path)
    verify_source(manifest)
    snapshot = manifest["snapshot"]
    entries = [
        {
            "path": snapshot["path"],
            "sha256": snapshot["sha256"],
            "repo_relative": "data/05_model_input/benchmark_snapshot.csv",
        },
        {
            "path": snapshot["intake_path"],
            "sha256": snapshot["intake_sha256"],
            "repo_relative": "data/05_model_input/benchmark_snapshot.intake.json",
        },
        *snapshot.get("inputs", {}).values(),
    ]
    for entry in entries:
        source = Path(entry["path"])
        destination = Path(entry["repo_relative"])
        if (
            destination.is_absolute()
            or ".." in destination.parts
            or not destination.resolve().is_relative_to(Path.cwd().resolve())
        ):
            raise ValueError(f"Unsafe staged input path: {destination}")
        if sha256_file(source) != entry["sha256"]:
            raise RuntimeError(f"Frozen input hash mismatch: {source}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != destination.resolve():
            shutil.copyfile(source, destination)
        if sha256_file(destination) != entry["sha256"]:
            raise RuntimeError(f"Staged input hash mismatch: {destination}")
    return manifest
