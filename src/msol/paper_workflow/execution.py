"""Execute a scientific work unit in an already provisioned environment."""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from msol.paper_workflow.environment import (
    fusion_cycle_gpu_runtime,
    fusion_cycle_runtime,
    runtime_versions,
)
from msol.paper_workflow.provenance import (
    csv_signature,
    object_hash,
    resolve_model,
    save_manifest_json,
    verify_model_provenance,
)
from msol.paper_workflow.staging import stage_publication_inputs

PRIMARY = {
    "msol_cv_predictions": "msol_predictions",
    "direct_cv_predictions": "direct_predictions",
    "fusion_cycle_cv_predictions": "fusion_cycle_predictions",
    "fusion_cycle_predictions": "fusion_cycle_cache",
    "few_shot_predictions": "few_shot_predictions",
    "learning_curve": "learning_curve",
    "learning_curve_summary": "learning_curve_summary",
    "msol_fc_endpoint_cv_predictions": "msol_fc_endpoint_predictions",
    "figure1b_msol_grid": "figure1b_msol_grid",
    "figure1b_direct_grid": "figure1b_direct_grid",
    "example_predictions": "example_predictions",
}


def execute(script, *arguments, timeout=None):
    entrypoint = (
        ["-m", script]
        if script.startswith("msol.paper_workflow.")
        else [str(Path("scripts") / script)]
    )
    command = [sys.executable, *entrypoint, *map(str, arguments)]
    environment = {**os.environ, "PYTHONPATH": str(Path("src").resolve())}
    if timeout is None:
        subprocess.run(command, check=True, env=environment)
        return
    managed_group = os.environ.get("MSOL_BASELINE_PROCESS_GROUP") == "1"
    with subprocess.Popen(
        command, env=environment, start_new_session=not managed_group
    ) as process:
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(
                    os.getpgrp() if managed_group else process.pid, signal.SIGKILL
                )
            except ProcessLookupError:
                pass
            process.wait()
            raise
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)


def _remaining_baseline_time(deadline, job_timeout):
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise RuntimeError(
            f"Baseline singleton job exceeded its {job_timeout:g}-second deadline"
        )
    return remaining


def staged_models(manifest, model, folds, seeds):
    destination = Path(manifest["publication_root"]) / "work" / model
    for seed in seeds:
        for fold in folds:
            source = resolve_model(manifest, model, seed, fold)
            verify_model_provenance(manifest, model, seed, fold, source)
            target = destination / f"seed{seed}_fold{fold}"
            if not target.exists():
                shutil.copytree(source, target)
            verify_model_provenance(manifest, model, seed, fold, target)
    return destination


def output_directory(root, stage, parameters):
    if stage == "baseline":
        directory = root / "zero_shot" / parameters["model"]
        if len(parameters.get("seeds", [])) == 1:
            directory /= f"seed{parameters['seeds'][0]}"
        return directory / f"fold{parameters['fold']}"
    if stage == "endpoint_ablation":
        return root / stage / parameters["variant"] / f"fold{parameters['fold']}"
    if stage in ("fusion_cycle", "ja_units"):
        return (
            root
            / ("fraction_comparison" if stage == "ja_units" else stage)
            / f"shard{parameters['shard_index']}"
        )
    if stage == "few_shot":
        return root / stage / f"fold{parameters['owner_fold']}"
    if stage == "learning_curve":
        return (
            root
            / stage
            / f"fold{parameters['owner_fold']}"
            / f"reveal{parameters['reveal_seed']}"
        )
    if stage in ("fc_examples", "msol_examples"):
        return (
            root / "examples" / ("fusion_cycle" if stage == "fc_examples" else "msol")
        )
    if stage == "selected_grid":
        return root / "reporting" / "figure1b"
    if stage == "preflight":
        return root / "inputs" / "preflight"
    if stage == "assemble":
        return root / "assembly" / parameters["assembly_stage"]
    raise ValueError(stage)


def run_job(stage, parameters, *, runtime=None):
    from .stages import (
        baseline_config,
        baseline_job_timeout,
        product,
        require_active_stage,
    )

    started = time.monotonic()
    deadline = None
    profile = None
    rf_profile = None
    job_timeout = None
    require_active_stage(stage)
    manifest_path = Path(parameters["manifest_path"])
    manifest = stage_publication_inputs(manifest_path)
    os.environ["MSOL_SOURCE_BUNDLE_SHA256"] = manifest["snapshot"]["source_sha256"]
    root = Path(parameters["publication_root"])
    if root.as_posix() != manifest["publication_root"]:
        raise ValueError("Job publication root differs from pinned manifest")
    destination = output_directory(root, stage, parameters)
    receipt = destination / "receipt.json"
    if receipt.exists():
        raise FileExistsError(f"Immutable completed job already exists: {receipt}")
    destination.mkdir(parents=True, exist_ok=True)
    common = ["--publication-manifest", manifest_path]
    seeds = manifest["settings"]["cv_seeds"]
    if stage == "baseline":
        scientific = {
            key: value
            for key, value in parameters.items()
            if key not in {"manifest_path", "publication_root"}
        }
        if scientific not in product("baseline", manifest):
            raise ValueError(
                "Baseline job differs from the exact signed scientific product"
            )
        seeds = parameters["seeds"]
        config = baseline_config(manifest)
        profile = config.get("ag_training")
        rf_profile = config.get("rf_training")
        if profile is not None or rf_profile is not None:
            if len(seeds) != 1:
                raise ValueError(
                    "Explicit baseline training requires one seed/fold per job"
                )
            job_timeout = baseline_job_timeout(manifest, parameters)
            deadline = started + job_timeout
            _remaining_baseline_time(deadline, job_timeout)
    strict_fc_gpu = stage == "fusion_cycle" and (
        manifest["snapshot"].get("fusion_cycle_execution") is not None
        or manifest["snapshot"].get("db_worker", {}).get("expect_gpu") is True
    )
    runtime = {**runtime_versions(), **(runtime or {})}
    if strict_fc_gpu:
        os.environ["MSOL_FUSION_CYCLE_REQUIRE_CUDA"] = "1"
        runtime.update(fusion_cycle_gpu_runtime(manifest))
    elif stage in {"fusion_cycle", "fc_examples"}:
        runtime.update(fusion_cycle_runtime(manifest))
    if stage == "preflight":
        execute("msol.paper_workflow.preflight", *common)
    elif stage == "baseline":
        model, fold = parameters["model"], int(parameters["fold"])
        action = parameters["action"]
        if action == "refit":
            models_dir = root / "models" / model / f"fold{fold}"
            args = [
                "--seeds",
                *seeds,
                "--folds",
                fold,
                "--n-folds",
                5,
                "--no-anchor-filter",
                "--output-dir",
                destination,
                "--models-dir",
                models_dir,
                "--report-dir",
                destination / "reporting",
                *common,
            ]
            if profile is not None:
                args += [
                    "--ag-model-types",
                    *profile["model_types"],
                    "--ag-dynamic-stacking"
                    if profile["dynamic_stacking"]
                    else "--no-ag-dynamic-stacking",
                    "--ag-num-cpus",
                    profile["num_cpus"],
                    "--ag-time-limit",
                    profile["time_limit"],
                ]
            if rf_profile is not None:
                args += [
                    "--rf-n-estimators",
                    rf_profile["n_estimators"],
                    "--rf-max-leaf-nodes",
                    rf_profile["max_leaf_nodes"],
                    "--rf-num-cpus",
                    rf_profile["num_cpus"],
                    "--rf-random-state",
                    rf_profile["random_state"],
                ]
            if model == "msol":
                args += [
                    "--synergy-boost",
                    next(
                        entry["training_settings"]["msol"]["synergy_boost"]
                        for entry in manifest["folds"]
                        if entry["seed"] == seeds[0] and entry["fold"] == fold
                    ),
                    "--fraction-type",
                    "volume",
                    "--filter-tolerance",
                    0.05,
                    "--train-filter-a",
                    1,
                    "--train-endpoint-source",
                    "experimental",
                    "--test-endpoint-source",
                    "autogluon",
                    "--use-endpoints-as-features",
                    "--no-fusion-cycle-grid",
                    "--skip-final-parity",
                ]
            try:
                execute(
                    "01_train_msol.py" if model == "msol" else "02_train_direct.py",
                    *args,
                    **(
                        {"timeout": _remaining_baseline_time(deadline, job_timeout)}
                        if deadline is not None
                        else {}
                    ),
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"Baseline singleton job exceeded its {job_timeout:g}-second deadline"
                ) from exc
            _remaining_baseline_time(deadline, job_timeout)
        else:
            raise ValueError(f"Unknown baseline action {action}")
    elif stage == "fusion_cycle":
        execute(
            "03_predict_fusion_cycle.py",
            "--backend",
            "local",
            "--repo-path",
            manifest["remote_paths"]["fusion_cycle_repo"],
            "--no-anchor-filter",
            "--skip-msol-fc-endpoints",
            "--output-dir",
            destination,
            "--cache-export-path",
            destination / "fusion_cycle_predictions.csv",
            "--shard-index",
            parameters["shard_index"],
            "--n-shards",
            parameters["n_shards"],
            *common,
        )
    elif stage == "fc_examples":
        execute(
            "09_local_fusion_cycle_figure2.py",
            "--backend",
            "local",
            "--repo-path",
            manifest["remote_paths"]["fusion_cycle_repo"],
            "--examples",
            manifest["snapshot"]["inputs"]["example_curves"]["repo_relative"],
            "--points",
            manifest["snapshot"]["inputs"]["example_points"]["repo_relative"],
            "--output",
            destination / "example_predictions.csv",
            *common,
        )
    elif stage == "endpoint_ablation":
        fold = int(parameters["fold"])
        models = staged_models(manifest, "msol", [fold], seeds)
        if parameters["variant"] == "fitted_train":
            execute(
                "01_train_msol.py",
                "--seeds",
                *seeds,
                "--folds",
                fold,
                "--n-folds",
                5,
                "--fraction-type",
                "volume",
                "--filter-tolerance",
                0.05,
                "--train-filter-a",
                1,
                "--train-endpoint-source",
                "fitted",
                "--test-endpoint-source",
                "autogluon",
                "--use-endpoints-as-features",
                "--no-anchor-filter",
                "--no-fusion-cycle-grid",
                "--skip-final-parity",
                "--endpoint-models-dir",
                models,
                "--output-dir",
                destination,
                "--models-dir",
                root / "models" / "fitted_train" / f"fold{fold}",
                "--report-dir",
                destination / "reporting",
                *common,
            )
        else:
            execute(
                "03_predict_fusion_cycle.py",
                "--endpoints-only",
                "--models-dir",
                models,
                "--seeds",
                *seeds,
                "--folds",
                fold,
                "--cache-path",
                manifest["remote_paths"]["fusion_cycle_cache"],
                "--msol-fc-output-path",
                destination / "msol_fc_endpoint_cv_predictions.csv",
                "--output-dir",
                destination,
                *common,
            )
    elif stage == "ja_units":
        execute(
            "10_compare_ja_units.py",
            "--snapshot-path",
            "data/05_model_input/benchmark_snapshot.csv",
            "--intake-path",
            "data/05_model_input/benchmark_snapshot.intake.json",
            "--output-dir",
            destination,
            "--shard-index",
            parameters["shard_index"],
            "--n-shards",
            parameters["n_shards"],
            *common,
        )
    elif stage == "msol_examples":
        execute("msol.paper_workflow.examples", "--output-dir", destination, *common)
    elif stage == "selected_grid":
        execute(
            "msol.paper_workflow.grids",
            "--selection-path",
            parameters["selection_path"],
            "--output-dir",
            destination,
            *common,
        )
    elif stage == "assemble":
        from msol.paper_workflow.assembly import assemble_publication_stage
        from msol.paper_workflow.provenance import save_manifest

        assembled = assemble_publication_stage(manifest, parameters["assembly_stage"])
        save_manifest(destination / "publication_manifest.json", assembled)
    else:
        raise ValueError(f"Unknown scientific stage: {stage}")
    outputs = []
    for path in sorted(destination.rglob("*")):
        if (
            path.is_file()
            and path.suffix in (".csv", ".json", ".png", ".pdf")
            and path.name != "receipt.json"
            and "models" not in path.parts
        ):
            key = PRIMARY.get(path.stem, path.stem)
            if (
                stage == "endpoint_ablation"
                and parameters["variant"] == "fitted_train"
                and key == "msol_predictions"
            ):
                key = "fitted_train_predictions"
            outputs.append({"key": key, **csv_signature(path)})
    if stage == "preflight":
        outputs.append(
            {
                "key": "execution_manifest",
                **csv_signature(root / "inputs" / "execution_manifest.json"),
            }
        )
    models = []
    if stage == "baseline":
        for seed in seeds:
            path = (
                root
                / "models"
                / parameters["model"]
                / f"fold{parameters['fold']}"
                / f"seed{seed}_fold{parameters['fold']}"
                if parameters["action"] == "refit"
                else resolve_model(
                    manifest, parameters["model"], seed, parameters["fold"]
                )
            )
            provenance = json.loads((path / "provenance.json").read_text())
            models.append(
                {
                    "model": parameters["model"],
                    "series": "MSol"
                    if parameters["model"] == "msol"
                    else "AutoGluon-Direct",
                    "seed": seed,
                    "fold": int(parameters["fold"]),
                    "path": str(path),
                    "state": "complete",
                    "variant": "baseline",
                    "state_hash": provenance["state_hash"],
                    "training_provenance": provenance,
                }
            )
    if not outputs:
        raise RuntimeError(f"Scientific stage produced no outputs: {stage}")
    if strict_fc_gpu:
        # Recheck immutable pretrained bytes after inference before publishing success.
        runtime.update(fusion_cycle_gpu_runtime(manifest))
    _remaining_baseline_time(deadline, job_timeout)
    save_manifest_json(
        receipt,
        {
            "stage": stage,
            "parameters": parameters,
            "status": "SUCCESS",
            "input_sha256": manifest["snapshot"]["sha256"],
            "code_sha256": manifest["snapshot"]["source_sha256"],
            "parameters_sha256": object_hash(parameters),
            "outputs": outputs,
            "models": models,
            "runtime": runtime,
        },
    )
    try:
        _remaining_baseline_time(deadline, job_timeout)
    except RuntimeError:
        receipt.unlink(missing_ok=True)
        raise
    return receipt
