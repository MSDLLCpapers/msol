"""Prepare, plan, execute, assemble and render without a platform CLI."""

import argparse
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from msol.paper_workflow.provenance import (
    ARTIFACT_KEYS,
    csv_signature,
    load_manifest,
    object_hash,
    save_manifest,
    sha256_file,
    source_inventory,
)
from msol.random_forest import add_rf_training_arguments

from .execution import output_directory, run_job
from .receipts import verify_receipt
from .stages import (
    ASSEMBLY,
    DEPENDENCIES,
    RETIRED_STAGES,
    STAGES,
    add_training_profile_arguments,
    product,
    require_active_stage,
    require_dependencies,
)

ALL_STAGES = ("preflight", *STAGES, "mixture_learning")
TOOLS = {
    "compare-zero-shot": (
        "zero_shot_comparison",
        "Compare signed archived-enabled and classifier-off MSol zero-shot predictions",
    ),
    "compare-mixture": (
        "few_shot.transfer_comparison",
        "Compare signed independent/hierarchical Figure 3 reports on matched cohorts",
    ),
    "measurement-support": (
        "measurement_support",
        "Produce signed measurement-only support, reveal, or example artifacts",
    ),
    "assemble-support": ("support", "Assemble signed five-model support artifacts"),
}
INPUTS = {
    "features": "data/05_model_input/msol_unique_solutes_pred.csv",
    "catalog": "data/05_model_input/compound_catalog.csv",
    "example_curves": "data/08_reporting/paper_readiness/example_curves.csv",
    "example_points": "data/08_reporting/paper_readiness/example_points.csv",
}


def _read(path):
    return json.loads(Path(path).read_text())


def prepare(args):
    require_active_stage(args.stage)
    from .few_shot.manifest import interaction_transfer_config

    transfer = interaction_transfer_config(
        getattr(args, "interaction_transfer", "independent"),
        shared_sd=getattr(args, "hierarchy_shared_sd", None),
        residual_sd=getattr(args, "hierarchy_residual_sd", None),
    )
    if transfer is not None and args.stage != "mixture_learning":
        raise ValueError("Interaction transfer is only supported for mixture_learning")
    if getattr(args, "figures", "all") != "all" and args.stage != "mixture_learning":
        raise ValueError("Figure scope is only supported for mixture_learning")
    baseline_flags = (
        "reference_manifest",
        "baseline_models",
        "baseline_sharding",
        "baseline_membership_policy",
        "synergy_boost",
        "ag_model_types",
        "ag_dynamic_stacking",
        "ag_num_cpus",
        "ag_time_limit",
        "rf_n_estimators",
        "rf_max_leaf_nodes",
        "rf_num_cpus",
        "rf_random_state",
        "baseline_job_timeout",
    )
    if args.stage != "baseline" and any(
        getattr(args, name, None) is not None for name in baseline_flags
    ):
        raise ValueError("Baseline preparation flags are only supported for baseline")
    if args.stage == "baseline":
        from .baseline_preparation import prepare as prepare_baseline

        return prepare_baseline(args)
    if args.stage == "selected_grid":
        from msol.paper_workflow.provenance import register_artifact

        manifest = load_manifest(args.manifest)
        require_dependencies(manifest, "selected_grid")
        if args.selection is None or csv_signature(args.selection)["rows"] != 1:
            raise ValueError("Register exactly one editorial row with --selection")
        destination = (
            Path(manifest["publication_root"]) / "inputs/figure1b_selection.csv"
        )
        if destination.exists() and sha256_file(destination) != sha256_file(
            args.selection
        ):
            raise FileExistsError("Editorial selection is already pinned")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.resolve() != args.selection.resolve():
            shutil.copyfile(args.selection, destination)
        register_artifact(
            manifest, "figure1b_selection", destination, rows=1, stage="selection"
        )
        manifest["local_paths"]["figure1b_selection"] = destination.relative_to(
            Path.cwd()
        ).as_posix()
        save_manifest(args.manifest, manifest)
        return str(destination)
    if args.stage == "mixture_learning":
        from .mixture import prepare as prepare_mixture

        return prepare_mixture(args)
    if args.stage != "preflight":
        raise ValueError("prepare requires preflight, baseline or mixture_learning")
    if args.manifest.exists():
        raise FileExistsError(args.manifest)
    root = args.run_dir.resolve()
    root.relative_to(Path.cwd().resolve())
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Run directory must be empty: {root}")
    sources = source_inventory()
    snapshot, intake = args.snapshot, args.intake
    if snapshot is None or intake is None:
        raise ValueError("preflight preparation requires --snapshot and --intake")
    manifest = {
        "publication_id": f"paper-{sha256_file(snapshot)[:12]}-{object_hash(sources)[:12]}",
        "publication_root": str(root),
        "snapshot": {
            "path": str(root / "inputs/benchmark_snapshot.csv"),
            "local_path": (root / "inputs/benchmark_snapshot.csv")
            .relative_to(Path.cwd())
            .as_posix(),
            "sha256": sha256_file(snapshot),
            "intake_path": str(root / "inputs/benchmark_snapshot.intake.json"),
            "intake_sha256": sha256_file(intake),
            "source_files": sources,
            "source_sha256": object_hash(sources),
            "source_scope": "portable-paper-v1",
            "inputs": {},
            "baseline_actions": {"msol": "refit", "direct": "refit"},
            "existing_model_roots": {},
        },
        "settings": {
            "fraction_type": "volume",
            "temperature_bin_K": 5,
            "exclude_censored": True,
            "anchor_filter": False,
            "shape_tolerance": 0.05,
            "cv_seeds": [100, 200, 300, 400, 500],
            "cv_n_folds": 5,
        },
        "remote_paths": {
            "msol_models": str(root / "models/msol"),
            "direct_models": str(root / "models/direct"),
        },
        "local_paths": {},
        "folds": [],
        "owners": {},
        "models": [],
        "jobs": [],
        "artifacts": {},
    }
    if args.fusion_cycle_repo:
        manifest["remote_paths"]["fusion_cycle_repo"] = str(
            args.fusion_cycle_repo.resolve()
        )
    files = [
        (snapshot, Path(manifest["snapshot"]["path"])),
        (intake, Path(manifest["snapshot"]["intake_path"])),
    ]
    for name, relative in INPUTS.items():
        value = getattr(args, name)
        if value is None:
            raise ValueError(
                f"preflight preparation requires --{name.replace('_', '-')}"
            )
        signature = csv_signature(value)
        destination = root / "inputs" / Path(relative).name
        files.append((value, destination))
        entry = {
            **signature,
            "path": str(destination),
            "repo_relative": relative,
        }
        manifest["snapshot"]["inputs"][name] = entry
        if name.startswith("example_"):
            manifest["artifacts"][name] = {
                **entry,
                "state": "complete",
                "stage": "preflight",
            }
            manifest["remote_paths"][name] = str(destination)
            manifest["local_paths"][name] = destination.relative_to(
                Path.cwd()
            ).as_posix()
    for source, target in files:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if sha256_file(source) != sha256_file(target):
            raise RuntimeError(f"Prepared input changed during copying: {source}")
    save_manifest(args.manifest, manifest)
    return str(args.manifest)


def plan(args):
    if args.stage:
        require_active_stage(args.stage)
    manifest = load_manifest(args.manifest)
    if args.stage == "mixture_learning":
        settings = manifest["settings"]["mixture_learning"]
        return [
            {
                **shard,
                "environment": "inference"
                if shard["kind"] == "inference"
                else "native",
            }
            for shard in settings["shards"]
        ]
    stages = (args.stage,) if args.stage else ("preflight", *STAGES)
    result = []
    for stage in stages:
        missing = [
            key
            for key in DEPENDENCIES.get(stage, ())
            if manifest["artifacts"].get("stages", {}).get(key, {}).get("state")
            != "complete"
        ]
        selection = stage == "selected_grid" and not manifest["artifacts"].get(
            "figure1b_selection"
        )
        result.append(
            {
                "stage": stage,
                "dependencies": DEPENDENCIES.get(stage, ()),
                "blocked_by": [
                    *missing,
                    *(
                        ["retired producer; use unified few-shot"]
                        if stage in RETIRED_STAGES
                        else []
                    ),
                    *(["figure1b_selection"] if selection else []),
                ],
                "environment": "baseline-fc",
                "work_units": []
                if selection or stage == "final" or stage in RETIRED_STAGES
                else product(stage, manifest),
            }
        )
    return result


def worker(args):
    require_active_stage(args.stage)
    if args.stage == "mixture_learning":
        from .mixture import worker as mixture_worker

        if args.shard_id is None:
            raise ValueError("mixture worker requires --shard-id")
        return mixture_worker(args)
    if args.stage == "final":
        raise ValueError("final is assembly-only")
    manifest = load_manifest(args.manifest)
    require_dependencies(manifest, args.stage)
    parameters = _read(args.parameters) if args.parameters else {}
    parameters = {
        **parameters,
        "publication_root": manifest["publication_root"],
        "manifest_path": str(args.manifest.resolve()),
    }
    scientific = {
        key: value
        for key, value in parameters.items()
        if key not in {"publication_root", "manifest_path"}
    }
    if scientific not in product(args.stage, manifest):
        raise ValueError("Parameters are not a planned scientific work unit; see plan")
    return str(run_job(args.stage, parameters))


def _accept_jobs(manifest, manifest_path, stage):
    if stage == "fusion_cycle" and "fusion_cycle" in manifest["snapshot"].get(
        "assembly_reuse", {}
    ):
        from msol.paper_workflow.provenance import (
            pinned_reuse_manifest,
            verify_inference_reuse,
        )

        original = pinned_reuse_manifest(manifest, "fusion_cycle")
        for job in manifest["jobs"]:
            if job["stage"] == stage:
                verify_inference_reuse(manifest, job, original, "fusion_cycle")
        return
    if (
        stage in {"baseline", "fusion_cycle"}
        and manifest["snapshot"].get("db_execution") is not None
    ):
        from internal.db_baseline import verify_collected_jobs

        verify_collected_jobs(manifest, stage)
        return
    units = product(stage, manifest)
    for unit in units:
        parameters = {
            **unit,
            "publication_root": manifest["publication_root"],
            "manifest_path": str(manifest_path.resolve()),
        }
        receipt_path = (
            output_directory(Path(manifest["publication_root"]), stage, parameters)
            / "receipt.json"
        )
        receipt = verify_receipt(
            receipt_path,
            stage=stage,
            parameters=parameters,
            input_sha256=manifest["snapshot"]["sha256"],
            code_sha256=manifest["snapshot"]["source_sha256"],
            root=manifest["publication_root"],
        )
        identity = sha256_file(receipt_path)
        record = {
            **receipt,
            "backend": "local",
            "run_id": identity,
            "receipt_path": str(receipt_path),
            "receipt_sha256": identity,
        }
        previous = [
            job
            for job in manifest["jobs"]
            if job["stage"] == stage and job["parameters"] == parameters
        ]
        if previous and previous != [record]:
            raise ValueError(f"Accepted job changed: {stage} {unit}")
        if not previous:
            manifest["jobs"].append(record)
        for model in receipt.get("models", []):
            old = [
                entry
                for entry in manifest["models"]
                if (entry["model"], entry["seed"], entry["fold"])
                == (model["model"], model["seed"], model["fold"])
            ]
            if (
                old
                and old != [model]
                and any(entry.get("state") == "complete" for entry in old)
            ):
                raise ValueError("Accepted model changed")
            manifest["models"] = [
                entry
                for entry in manifest["models"]
                if (entry["model"], entry["seed"], entry["fold"])
                != (model["model"], model["seed"], model["fold"])
            ]
            manifest["models"].append(model)


def assemble(args):
    if args.stage == "mixture_learning":
        from .mixture import report

        return report(args)
    from msol.paper_workflow.assembly import assemble_publication_stage

    manifest = load_manifest(args.manifest)
    require_dependencies(manifest, args.stage)
    if args.stage != "final":
        _accept_jobs(manifest, args.manifest, args.stage)
    if args.stage == "preflight":
        accepted = load_manifest(
            Path(manifest["publication_root"]) / "inputs/execution_manifest.json"
        )
        accepted["jobs"] = manifest["jobs"]
        manifest = accepted
    elif args.stage in ASSEMBLY:
        manifest = assemble_publication_stage(manifest, ASSEMBLY[args.stage])
    else:
        # These stages are validated together by the existing final assembler.
        from msol.paper_workflow.assembly import _verified_outputs

        _verified_outputs(manifest, args.stage)
    for key, entry in manifest["artifacts"].items():
        if key in ARTIFACT_KEYS and entry.get("state") == "complete":
            manifest["local_paths"][key] = (
                Path(entry["path"])
                .resolve()
                .relative_to(Path.cwd().resolve())
                .as_posix()
            )
    manifest["artifacts"].setdefault("stages", {})[args.stage] = {"state": "complete"}
    save_manifest(args.manifest, manifest)
    return str(args.manifest)


def render(args):
    if args.stage == "mixture_learning":
        from .mixture import render as render_mixture

        return render_mixture(args.manifest, args.output_dir.resolve())
    scripts = {
        "baseline": "figure_2.py",
        "ja_units": "figure_s2.py",
    }
    if args.stage not in scripts:
        raise ValueError(
            f"No standalone renderer for {args.stage}; select baseline, ja_units or mixture_learning"
        )
    script = Path("paper/figures") / scripts[args.stage]
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--publication-manifest",
            str(args.manifest),
            "--output-dir",
            str(args.output_dir),
        ],
        check=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, (_, description) in TOOLS.items():
        sub = commands.add_parser(command, help=description, add_help=False)
        sub.set_defaults(tool=command)
    for command in ("prepare", "plan", "worker", "assemble", "render"):
        sub = commands.add_parser(command)
        sub.add_argument(
            "--manifest",
            "--publication-manifest",
            dest="manifest",
            type=Path,
            required=True,
        )
        sub.add_argument("--stage", choices=ALL_STAGES, required=command != "plan")
        if command == "prepare":
            sub.add_argument("--run-dir", type=Path)
            sub.add_argument("--smoke", action="store_true")
            sub.add_argument("--reference-manifest", type=Path)
            sub.add_argument("--baseline-models", nargs="+", choices=("msol", "direct"))
            sub.add_argument("--baseline-sharding", choices=("fold", "cell"))
            sub.add_argument(
                "--baseline-membership-policy", choices=("matched", "recomputed")
            )
            sub.add_argument("--synergy-boost", type=float)
            add_training_profile_arguments(sub)
            add_rf_training_arguments(sub)
            sub.add_argument(
                "--baseline-job-timeout",
                type=int,
                default=None,
                help="Explicit whole-worker timeout in seconds (required for standalone RF)",
            )
            sub.add_argument("--batch-size", type=int, default=50)
            sub.add_argument(
                "--interaction-transfer",
                choices=("independent", "hierarchical-j0"),
                default="independent",
            )
            sub.add_argument("--hierarchy-shared-sd", type=float)
            sub.add_argument("--hierarchy-residual-sd", type=float)
            sub.add_argument("--figures", choices=("all", "figure3"), default="all")
            for name in (
                "snapshot",
                "intake",
                "features",
                "catalog",
                "example-curves",
                "example-points",
                "descriptors",
                "examples",
                "example-predictions",
                "fc-cache",
                "fusion-cycle-repo",
                "selection",
            ):
                sub.add_argument("--" + name, type=Path)
        if command == "worker":
            sub.add_argument("--parameters", type=Path)
            sub.add_argument("--shard-id")
        if command in {"assemble", "render"}:
            sub.add_argument("--output-dir", type=Path, required=True)
    args, remaining = parser.parse_known_args(argv)
    if hasattr(args, "tool"):
        module, _ = TOOLS[args.tool]
        return importlib.import_module(f"msol.paper_workflow.{module}").main(remaining)
    if remaining:
        parser.error("unrecognized arguments: " + " ".join(remaining))
    args.publication_manifest = args.manifest
    if (
        args.command == "prepare"
        and args.stage != "selected_grid"
        and args.run_dir is None
    ):
        parser.error("prepare requires --run-dir")
    result = globals()[args.command](args)
    print(json.dumps(result, default=str, indent=2))
