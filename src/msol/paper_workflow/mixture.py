"""Portable mixture preparation, shard receipts and report assembly."""

from __future__ import annotations

import contextlib
import fcntl
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]
NUMERICAL_ENV = {
    "PYTHONHASHSEED": "0",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def _api():
    from msol.paper_workflow.few_shot import pipeline

    return pipeline


def _runtime_api():
    from msol.paper_workflow import provenance as paper_runtime

    return paper_runtime


def _load(path):
    return json.loads(Path(path).read_text())


def _save(path, manifest):
    _runtime_api().save_manifest(path, manifest)


def _command(arguments):
    return subprocess.run(
        [str(arg) for arg in arguments], check=True, text=True, capture_output=True
    )


@contextlib.contextmanager
def _lock(path):
    with Path(str(path) + ".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def _settings(manifest):
    return manifest["settings"]["mixture_learning"]


def prepare(args):
    from .few_shot.manifest import interaction_transfer_config

    transfer = interaction_transfer_config(
        getattr(args, "interaction_transfer", "independent"),
        shared_sd=getattr(args, "hierarchy_shared_sd", None),
        residual_sd=getattr(args, "hierarchy_residual_sd", None),
    )
    parent = _load(args.publication_manifest)
    bindings = {
        "snapshot": parent["snapshot"],
        "descriptors": parent["snapshot"]["inputs"]["features"],
        "example_curves": parent["artifacts"]["example_curves"],
        "example_points": parent["artifacts"]["example_points"],
        "example_predictions": parent["artifacts"]["example_predictions"],
        "fusion_cycle_cache": parent["artifacts"]["fusion_cycle_cache"],
    }
    overrides = {
        "snapshot": args.snapshot,
        "descriptors": args.descriptors,
        "example_curves": args.examples,
        "example_points": args.example_points,
        "example_predictions": args.example_predictions,
        "fusion_cycle_cache": args.fc_cache,
    }
    inputs = {}
    for name, entry in bindings.items():
        explicit = overrides[name]
        choices = (
            [explicit]
            if explicit
            else [
                entry.get("local_path"),
                parent.get("local_paths", {}).get(name),
                entry.get("repo_relative"),
            ]
        )
        local = next(
            (Path(value) for value in choices if value and Path(value).is_file()), None
        )
        if explicit and local is None:
            raise FileNotFoundError(f"{name}: {explicit}")
        if local is None:
            candidate = Path(entry["path"])
            if not candidate.is_file():
                raise FileNotFoundError(
                    f"Supply a local {name} input with the accepted SHA256; unavailable: {candidate}"
                )
            local = candidate
        if _runtime_api().sha256_file(local) != entry["sha256"]:
            raise ValueError(f"{name}: accepted SHA256 mismatch: {local}")
        inputs[name] = {**entry, "local_path": str(local)}
    return _api().prepare_run(
        args.run_dir,
        publication_manifest=args.publication_manifest,
        inputs=inputs,
        smoke=args.smoke,
        batch_size=args.batch_size,
        interaction_transfer=transfer,
        figures=getattr(args, "figures", "all"),
    )


def worker(args):
    os.environ.update(NUMERICAL_ENV)
    manifest = _load(args.publication_manifest)
    if sys.flags.hash_randomization:
        raise RuntimeError("Start mixture workers with PYTHONHASHSEED=0")
    api = _api()
    parameters = api.shard_parameters(
        manifest, args.publication_manifest, args.shard_id
    )
    existing_output = (
        api.execution_root(manifest, args.publication_manifest)
        / "results"
        / args.shard_id
    )
    if (existing_output / "receipt.json").is_file():
        api.verify_code(manifest)
        api.validate_shard_receipt(
            manifest,
            api.shard_record(manifest, args.shard_id),
            existing_output,
            parameters=parameters,
        )
        api._validate_shard_tables(
            manifest, api.shard_record(manifest, args.shard_id), existing_output
        )
        return str(existing_output / "receipt.json")
    result = api.run_shard(args.publication_manifest, args.shard_id)
    versions = {}
    for name in (
        "numpy",
        "pandas",
        "scipy",
        "lmfit",
        "chemicals",
        "thermo",
        "rdkit",
        "scikit-learn",
        "autogluon.tabular",
        "torch",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    receipt = {
        "stage": "mixture_learning",
        "parameters": parameters,
        "status": "SUCCESS",
        "input_sha256": manifest["snapshot"]["sha256"],
        "code_sha256": _settings(manifest)["source_sha256"],
        "parameters_sha256": _runtime_api().object_hash(parameters),
        "outputs": result["outputs"],
        "models": [],
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "versions": versions,
            "model_provenance": result.get("model_provenance", {}),
            "environment": {name: os.environ.get(name) for name in NUMERICAL_ENV},
            "python_hash_randomization": sys.flags.hash_randomization,
        },
    }
    output = Path(result["result_dir"])
    required = api.expected_outputs(api.shard_record(manifest, args.shard_id))
    if required - result["outputs"].keys():
        raise ValueError("Scientific shard omitted required numerical outputs")
    for key, signature in result["outputs"].items():
        relative = Path(key + ".csv")
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe numerical output: {key}")
        actual = _runtime_api().csv_signature(output / relative)
        if any(actual[field] != signature[field] for field in ("sha256", "rows")):
            raise ValueError(f"Shard output signature mismatch: {key}")
    # run_shard has already checked scientific point/system completeness.
    _save(output / "receipt.json", receipt)
    api.validate_shard_receipt(
        manifest,
        api.shard_record(manifest, args.shard_id),
        output,
        parameters=parameters,
    )
    return str(output / "receipt.json")


def _register(
    manifest, key, local, remote, *, companions=None, local_binding=None, reuse=None
):
    runtime = _runtime_api()
    if key not in runtime.ARTIFACT_KEYS | runtime.DERIVED_ARTIFACT_KEYS:
        raise ValueError(f"Unknown publication artifact key: {key}")
    local = Path(local)
    if local.is_dir():
        files = {
            item.relative_to(local).as_posix(): runtime.sha256_file(item)
            for item in sorted(local.rglob("*.csv"))
        }
        if not files:
            raise ValueError(f"No numerical report tables: {local}")
        signature = runtime.object_hash(files)
        rows = None
    else:
        files = None
        signature = runtime.sha256_file(local)
        rows = runtime.csv_signature(local)["rows"]
    old = manifest.get("artifacts", {}).get(key, {})
    if old.get("stage") == "mixture_learning" and old.get("sha256") != signature:
        raise FileExistsError(
            f"Completed mixture report changed; use a fresh run: {key}"
        )
    binding = Path(local_binding) if local_binding is not None else local
    entry = {
        "path": str(remote),
        "local_path": binding.resolve().relative_to(REPOSITORY.resolve()).as_posix(),
        "sha256": signature,
        "rows": rows,
        "stage": "mixture_learning",
        "state": "complete",
    }
    if files is not None:
        entry["files"] = files
    if companions:
        entry["companions"] = companions
    if reuse is not None:
        entry["reuse"] = reuse
    manifest.setdefault("artifacts", {})[key] = entry
    manifest.setdefault("remote_paths", {})[key] = str(remote)
    manifest.setdefault("local_paths", {})[key] = entry["local_path"]
    return entry


def report(args, *, publish=None):
    path = Path(args.publication_manifest)
    target = Path(args.output_dir).resolve()
    target.relative_to(REPOSITORY.resolve())
    target.parent.mkdir(parents=True, exist_ok=True)
    with _lock(path):
        manifest = _load(path)
        with tempfile.TemporaryDirectory(
            prefix=".mixture-report-", dir=target.parent
        ) as temporary:
            staging = Path(temporary).resolve()
            assembled = _api().assemble_run(path, staging)
            reuse = {
                "source_sha256": _settings(manifest)["source_sha256"],
                "assembler_sha256": _runtime_api().object_hash(
                    assembled["assembler_source_files"]
                ),
                "assembler_source_files": assembled["assembler_source_files"],
            }
            numerical = sorted(staging.rglob("*.csv"))
            names = {item.relative_to(staging) for item in numerical}
            existing = (
                {item.relative_to(target) for item in target.rglob("*.csv")}
                if target.exists()
                else set()
            )
            if existing - names:
                raise FileExistsError(
                    "Report directory contains other scientific outputs; choose a fresh directory"
                )
            for source in numerical:
                destination = target / source.relative_to(staging)
                if destination.is_file() and _runtime_api().sha256_file(
                    destination
                ) != _runtime_api().sha256_file(source):
                    raise FileExistsError(
                        f"Completed scientific report changed; choose a fresh run: {destination}"
                    )
            remote_root = Path(_settings(manifest)["root"]) / "reporting"

            def binding(local):
                return target / Path(local).resolve().relative_to(staging)

            for key, item in assembled["artifacts"].items():
                companions = {}
                for name, local in item.get("companions", {}).items():
                    remote = remote_root / "figure2" / Path(local).name
                    old = manifest.get("artifacts", {}).get(key, {})
                    previous = old.get("companions", {}).get(name, {})
                    digest = _runtime_api().sha256_file(local)
                    if (
                        old.get("stage") == "mixture_learning"
                        and previous
                        and previous.get("sha256") != digest
                    ):
                        raise FileExistsError(
                            f"Completed companion changed: {key}/{name}"
                        )
                    companions[name] = {
                        "path": str(remote),
                        "local_path": binding(local)
                        .relative_to(REPOSITORY.resolve())
                        .as_posix(),
                        **{
                            field: value
                            for field, value in _runtime_api()
                            .csv_signature(local)
                            .items()
                            if field != "path"
                        },
                    }
                _register(
                    manifest,
                    key,
                    item["path"],
                    remote_root / "figure2" / Path(item["path"]).name,
                    companions=companions,
                    local_binding=binding(item["path"]),
                    reuse=reuse,
                )
            _register(
                manifest,
                "mixture_learning_reports",
                assembled["mixture_learning_reports"],
                remote_root / "figure3",
                local_binding=target / "figure3",
                reuse=reuse,
            )
            if publish is not None:
                for source in numerical:
                    publish(source, remote_root / source.relative_to(staging))
            for source in numerical:
                destination = target / source.relative_to(staging)
                destination.parent.mkdir(parents=True, exist_ok=True)
                source.replace(destination)

            def relocate(value):
                if isinstance(value, dict):
                    return {key: relocate(item) for key, item in value.items()}
                if isinstance(value, str) and Path(value).is_relative_to(staging):
                    return str(binding(value))
                return value

            assembled = relocate(assembled)
            _save(path, manifest)
    return assembled


def render(path, target):
    from .few_shot.manifest import validate_interaction_transfer

    if validate_interaction_transfer(
        _settings(_load(path)).get("interaction_transfer")
    ):
        raise ValueError(
            "Hierarchical results require an experimental renderer; "
            "the paper Figure 3 schematic describes independent interactions"
        )
    figures = REPOSITORY / "paper/figures"
    _command(
        [
            sys.executable,
            figures / "figure_3.py",
            "--publication-manifest",
            path,
            "--output-dir",
            target / "images/figure2",
        ]
    )
    for mode in ("observed", "masked_100gL"):
        _command(
            [
                sys.executable,
                figures / "figure_4.py",
                "--publication-manifest",
                path,
                "--observation-mode",
                mode,
                "--output-dir",
                target / "images" / mode,
            ]
        )
