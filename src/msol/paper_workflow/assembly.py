"""Strict, receipt-driven assembly of publication artifacts (no model loading)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

POINT = ["solute_smiles", "solvent_system", "temperature_K", "f1"]
CELLS = {(seed, fold) for seed in (100, 200, 300, 400, 500) for fold in range(5)}
STAGES = {
    "zero_shot",
    "fc",
    "few_shot",
    "learning_curve",
    "endpoint_ablation",
    "ja_units",
    "final",
}
FS_SERIES = {"MSol-FS", "UNIFAC", "Lovette", "Fusion Cycle Ref-Ens", "Log-Linear"}


def _fail(message):
    raise ValueError(message)


def _finite(frame, columns):
    for column in columns:
        if (
            column not in frame
            or not np.isfinite(pd.to_numeric(frame[column], errors="coerce")).all()
        ):
            _fail(f"Missing or nonfinite {column}")


def _reference_observation_keys(frame):
    """Pure observations use their explicit solvent identity, not a null system."""
    frame = frame.copy()
    pure = frame["measurement_type"].eq("pure")
    solvent = frame["solvent_smiles_1"]
    if solvent[pure].isna().any() or not frame.loc[pure, "mf1"].eq(1.0).all():
        _fail("Pure reference lacks an explicit solvent identity or physical endpoint")
    missing = pure & frame["solvent_system"].isna()
    frame.loc[missing, "solvent_system"] = solvent[missing]
    if not frame.loc[pure, "solvent_system"].eq(solvent[pure]).all():
        _fail("Pure reference solvent identity conflicts with its system key")
    return frame


def _equal_points(frame, reference, partitions=True):
    keys = (["seed", "fold"] if partitions else []) + POINT
    if frame.duplicated(keys).any() or reference.duplicated(keys).any():
        _fail("Duplicate canonical observation keys")
    merged = frame.merge(
        reference[keys + ["mf1", "logS_true"]],
        on=keys,
        how="outer",
        suffixes=("", "_reference"),
        indicator=True,
        validate="one_to_one",
    )
    if not merged["_merge"].eq("both").all():
        _fail("Predictions do not cover the exact canonical observations")
    for column in ("mf1", "logS_true"):
        if column not in frame:
            if column != "mf1":
                _fail("Missing prediction truth")
            frame = frame.merge(
                reference[keys + ["mf1"]], on=keys, validate="one_to_one"
            )
        elif column == "mf1":
            provided = merged[column].notna()
            if not np.allclose(
                merged.loc[provided, column],
                merged.loc[provided, column + "_reference"],
                atol=1e-8,
                rtol=0,
            ):
                _fail("Canonical mf1 mismatch")
            if frame[column].isna().any():
                frame = frame.merge(
                    reference[keys + [column]].rename(
                        columns={column: "_observed_mf1"}
                    ),
                    on=keys,
                    validate="one_to_one",
                    sort=False,
                )
                frame[column] = frame[column].fillna(frame.pop("_observed_mf1"))
        elif not np.allclose(
            merged[column], merged[column + "_reference"], atol=1e-8, rtol=0
        ):
            _fail(f"Canonical {column} mismatch")
    _finite(frame, ["logS_pred", "logS_true", "mf1"])
    return frame


def _fc_comparison_pure(frame, reference, measured):
    """Keep exact held-out pure coverage; audit additional measured support separately."""
    if frame.duplicated(POINT).any():
        _fail("Duplicate FC pure prediction keys")
    _finite(frame, ["f1", "mf1", "logS_true", "logS_pred", "temperature_K"])
    if not frame.f1.eq(1.0).all() or not frame.mf1.eq(1.0).all():
        _fail("FC pure prediction is not a canonical endpoint")
    keys = zip(frame.solute_smiles, frame.solvent_system, frame.temperature_K)
    truth = np.array([measured.get(key, np.nan) for key in keys], dtype=float)
    if not np.allclose(frame.logS_true.to_numpy(float), truth, atol=1e-8, rtol=0):
        _fail("FC pure export is not grounded in frozen measured support")
    required = pd.MultiIndex.from_frame(reference[POINT])
    included = pd.MultiIndex.from_frame(frame[POINT]).isin(required)
    comparison = _equal_points(frame.loc[included].copy(), reference, partitions=False)
    return comparison, frame.loc[~included].copy()


def _cells(frame):
    if set(map(tuple, frame[["seed", "fold"]].drop_duplicates().to_numpy())) != CELLS:
        _fail("Publication requires every cell of the fixed 5x5 CV")


def _verified_outputs(manifest, stage):
    from msol.paper_workflow.provenance import (
        execution_path,
        object_hash,
        pinned_reuse_manifest,
        sha256_file,
        verify_baseline_reuse,
        verify_inference_reuse,
        verify_model_provenance,
        verify_reused_preflight,
    )
    from msol.paper_workflow.stages import baseline_config, product

    if stage == "zero_shot":
        overrides = baseline_config(manifest)["msol_overrides"]
        if any(
            entry["training_settings"]["msol"].get(name) != value
            for entry in manifest["folds"]
            for name, value in overrides.items()
        ):
            _fail("Baseline MSol training settings disagree with the signed overrides")

    jobs = manifest["jobs"]
    entries = (
        list(jobs.items())
        if isinstance(jobs, dict)
        else [(str(i), job) for i, job in enumerate(jobs)]
    )
    selected = [
        (key, job)
        for key, job in entries
        if job["stage"]
        == ({"fc": "fusion_cycle", "zero_shot": "baseline"}.get(stage, stage))
    ]
    counts = {
        "zero_shot": len(product("baseline", manifest)),
        "fc": 5,
        "few_shot": 5,
        "learning_curve": 15,
        "endpoint_ablation": 10,
        "ja_units": 5,
        "fc_examples": 1,
        "msol_examples": 1,
        "selected_grid": 1,
    }
    if len(selected) != counts[stage]:
        _fail(f"{stage} requires exactly {counts[stage]} jobs, found {len(selected)}")
    fields, expected = {
        "zero_shot": ((), set()),
        "fc": (("shard_index", "n_shards"), {(f, 5) for f in range(5)}),
        "few_shot": (("owner_fold", "cv_seed"), {(f, 100) for f in range(5)}),
        "learning_curve": (
            ("owner_fold", "reveal_seed", "cv_seed"),
            {(f, r, 100) for f in range(5) for r in (42, 43, 44)},
        ),
        "endpoint_ablation": (
            ("variant", "fold"),
            {(v, f) for v in ("fitted_train", "fc_endpoints") for f in range(5)},
        ),
        "ja_units": (("shard_index", "n_shards"), {(f, 5) for f in range(5)}),
        "fc_examples": (
            ("publication_root",),
            {
                (
                    manifest["snapshot"]
                    .get("assembly_reuse", {})
                    .get("fc_examples", {})
                    .get("publication_root", manifest["publication_root"]),
                )
            },
        ),
        "msol_examples": (
            ("publication_root",),
            {
                (
                    manifest["snapshot"]
                    .get("assembly_reuse", {})
                    .get("msol_examples", {})
                    .get("publication_root", manifest["publication_root"]),
                )
            },
        ),
        "selected_grid": (("publication_root",), {(manifest["publication_root"],)}),
    }[stage]
    if stage in {"zero_shot", "fc"}:
        actual = [
            object_hash(
                {
                    name: value
                    for name, value in job["parameters"].items()
                    if name not in {"manifest_path", "publication_root"}
                }
            )
            for _, job in selected
        ]
        expected = {
            object_hash(unit)
            for unit in product(
                "baseline" if stage == "zero_shot" else "fusion_cycle", manifest
            )
        }
    else:
        actual = [
            tuple(job["parameters"].get(field) for field in fields)
            for _, job in selected
        ]
    if len(set(actual)) != len(actual) or set(actual) != expected:
        _fail(f"Wrong exact job parameter product for {stage}")
    if stage == "endpoint_ablation" and any(
        job["parameters"].get("seeds") != [100, 200, 300, 400, 500]
        for _, job in selected
    ):
        _fail("Ablation jobs must explicitly carry all five seeds")
    outputs = {}
    original = None
    if stage == "zero_shot" and "baseline" in manifest["snapshot"].get(
        "assembly_reuse", {}
    ):
        original = pinned_reuse_manifest(manifest, "baseline")
        verify_reused_preflight(manifest, original)
    reuse_name = {
        "fc": "fusion_cycle",
        "fc_examples": "fc_examples",
        "msol_examples": "msol_examples",
    }.get(stage)
    if reuse_name and reuse_name in manifest["snapshot"].get("assembly_reuse", {}):
        original = pinned_reuse_manifest(manifest, reuse_name)
    for key, job in selected:
        job_original = original
        job_reuse_name = reuse_name
        if (
            stage == "endpoint_ablation"
            and job["parameters"]["variant"] == "fitted_train"
        ):
            if "fitted_train" in manifest["snapshot"].get("assembly_reuse", {}):
                job_original = pinned_reuse_manifest(manifest, "fitted_train")
                job_reuse_name = "fitted_train"
        producer_manifest = job_original or manifest
        expected_source = manifest["snapshot"]["source_sha256"]
        if job_original is not None:
            expected_source = (
                verify_baseline_reuse(manifest, job, original=job_original)
                if stage == "zero_shot"
                else verify_inference_reuse(manifest, job, job_original, job_reuse_name)
            )
        if (
            job.get("status") != "SUCCESS"
            or not job.get("run_id")
            or (job.get("backend") != "local" and not job.get("profile"))
        ):
            _fail(f"Job {key} is not a completed publication job")
        receipt_path = Path(job["receipt_path"])
        receipt = json.loads(receipt_path.read_text())
        if sha256_file(receipt_path) != job.get("receipt_sha256"):
            _fail(f"Receipt hash mismatch for {key}")
        if (
            receipt.get("outputs") != job["outputs"]
            or receipt.get("status") != "SUCCESS"
        ):
            _fail(f"Receipt outputs disagree for {key}")
        if (
            receipt.get("stage") != job["stage"]
            or receipt.get("parameters") != job["parameters"]
            or receipt.get("input_sha256") != manifest["snapshot"]["sha256"]
            or receipt.get("code_sha256") != expected_source
        ):
            _fail(f"Receipt source/input/parameter provenance mismatch: {key}")
        if receipt.get("parameters_sha256") != object_hash(job["parameters"]):
            _fail(f"Receipt parameter signature mismatch: {key}")
        if (
            stage == "fc"
            and producer_manifest["snapshot"].get("db_execution", {}).get("stage")
            == "fusion_cycle"
        ):
            from msol.paper_workflow.environment import verify_fusion_cycle_gpu_receipt

            verify_fusion_cycle_gpu_receipt(producer_manifest, receipt)
        if stage == "zero_shot":
            parameters = job["parameters"]
            model_entries = receipt.get("models", [])
            expected_models = {
                (parameters["model"], seed, parameters["fold"])
                for seed in parameters["seeds"]
            }
            actual_models = [
                (entry.get("model"), entry.get("seed"), entry.get("fold"))
                for entry in model_entries
            ]
            if (
                len(set(actual_models)) != len(actual_models)
                or set(actual_models) != expected_models
            ):
                _fail(f"Wrong baseline receipt model ownership: {key}")
            for entry in model_entries:
                producer_root = Path(
                    manifest["snapshot"]
                    .get("db_execution", {})
                    .get("root", manifest["publication_root"])
                )
                model_path = Path(entry["path"])
                if (
                    ".." in model_path.parts
                    or not model_path.is_absolute()
                    or not model_path.is_relative_to(producer_root)
                ):
                    _fail(
                        f"Model is outside its pinned producer publication root: {model_path}"
                    )
                provenance = verify_model_provenance(
                    manifest,
                    entry["model"],
                    entry["seed"],
                    entry["fold"],
                    execution_path(manifest, entry["path"]),
                )
                if (
                    entry.get("state") != "complete"
                    or entry.get("training_provenance") != provenance
                    or entry.get("state_hash") != provenance["state_hash"]
                ):
                    _fail(f"Baseline receipt model provenance mismatch: {key}")
        if not job["outputs"]:
            _fail(f"Job {key} has no outputs")
        for output in job["outputs"]:
            producer_path = Path(output["path"])
            root = Path(
                producer_manifest["snapshot"]
                .get("db_execution", {})
                .get("root", producer_manifest["publication_root"])
            )
            if (
                ".." in producer_path.parts
                or not producer_path.is_absolute()
                or not producer_path.is_relative_to(root)
                or producer_path == root
            ):
                _fail(
                    f"Output is outside its pinned producer publication root: {producer_path}"
                )
            path = execution_path(producer_manifest, producer_path)
            if not path.is_file() or sha256_file(path) != output["sha256"]:
                _fail(f"Missing or changed output: {path}")
            if path.suffix == ".csv":
                try:
                    frame = pd.read_csv(
                        path,
                        float_precision="round_trip"
                        if path.name == "fusion_cycle_query_provenance.csv"
                        else None,
                    )
                except pd.errors.EmptyDataError:
                    if output.get("rows") != 0 or not path.name.endswith(
                        "_cv_grid.csv"
                    ):
                        _fail(f"Empty required tabular artifact: {path}")
                    frame = pd.DataFrame()
                if output.get("rows") != len(frame):
                    _fail(f"Output row-count mismatch: {path}")
                parameters = job["parameters"]
                expected_fold = parameters.get("owner_fold", parameters.get("fold"))
                if (
                    expected_fold is not None
                    and "fold" in frame
                    and not frame.fold.eq(expected_fold).all()
                ):
                    _fail(f"Wrong fold inside job output: {path}")
                if stage == "zero_shot" and output["key"] in {
                    "msol_predictions",
                    "direct_predictions",
                }:
                    expected_key = parameters["model"] + "_predictions"
                    if (
                        output["key"] != expected_key
                        or not {"seed", "fold"} <= set(frame.columns)
                        or frame.empty
                    ):
                        _fail(
                            f"Wrong baseline prediction family or missing cell identity: {path}"
                        )
                    cells = set(
                        map(tuple, frame[["seed", "fold"]].drop_duplicates().to_numpy())
                    )
                    if cells != {
                        (seed, parameters["fold"]) for seed in parameters["seeds"]
                    }:
                        _fail(f"Wrong seed/fold inside baseline job output: {path}")
                if (
                    stage == "learning_curve"
                    and "seed" in frame
                    and not frame.seed.eq(parameters["reveal_seed"]).all()
                ):
                    _fail(f"Wrong reveal seed inside job output: {path}")
                outputs.setdefault(output["key"], []).append((job, frame))
            elif path.suffix == ".json":
                if output.get("rows") is not None:
                    _fail(f"Non-tabular receipt output has a row count: {path}")
                json.loads(path.read_text())
            elif path.suffix in {".png", ".pdf"}:
                if output.get("rows") is not None:
                    _fail(f"Image receipt output has a row count: {path}")
            else:
                _fail(f"Unexpected non-tabular stage output: {path}")
    return outputs


def _owner_check(frame, manifest):
    if "solute_smiles" not in frame:
        _fail("Missing solute ownership")
    for solute, rows in frame.groupby("solute_smiles"):
        owner = manifest["owners"].get(solute)
        if (
            owner is None
            or "fold" not in rows
            or not rows["fold"].eq(owner["fold"]).all()
        ):
            _fail(f"Wrong few-shot owner: {solute}")
        if "cv_seed" in rows and not rows["cv_seed"].eq(100).all():
            _fail("Few-shot owner seed must be 100")


def _cache(frame, manifest, provenance):
    keys = [
        "solute_smiles",
        "solvent_smiles_1",
        "solvent_smiles_2",
        "mole_fraction_1",
        "temperature_K",
    ]
    frame["solvent_smiles_2"] = frame["solvent_smiles_2"].fillna("")
    _finite(frame, ["mole_fraction_1", "temperature_K", "concentration_mol_per_L"])
    frame["mole_fraction_1"] = frame.mole_fraction_1.map(lambda x: round(float(x), 12))
    frame["temperature_K"] = frame.temperature_K.map(lambda x: round(float(x), 12))
    if not frame["concentration_mol_per_L"].gt(0).all():
        _fail("Nonpositive FC cache concentration")
    if frame.duplicated(keys).any():
        _fail("Duplicate exact FC cache key")
    query = manifest["snapshot"]["inputs"].get("fc_queries")
    if query is None:
        _fail("Missing pinned FC pure/binary preflight query table")
    pure = manifest["snapshot"]["inputs"].get("fc_pure_queries")
    if pure is None:
        _fail("Missing pinned FC pure query universe")
    from msol.paper_workflow.provenance import sha256_file

    for entry in (query, pure):
        if sha256_file(entry["path"]) != entry["sha256"]:
            _fail("FC preflight input changed")
    expected = pd.concat(
        [pd.read_csv(entry["path"]) for entry in (query, pure)], ignore_index=True
    )
    expected["solvent_smiles_2"] = expected["solvent_smiles_2"].fillna("")
    expected["temperature_K"] = expected.temperature_K.map(
        lambda x: round(float(x), 12)
    )
    if provenance is not None:
        provenance = provenance.copy()
        provenance["temperature_K"] = provenance.temperature_K.map(
            lambda x: round(float(x), 12)
        )
    expected["pinned_original_mole_fraction_1"] = expected.mole_fraction_1
    expected["mole_fraction_1"] = expected.mole_fraction_1.map(
        lambda x: round(float(x), 12)
    )
    zero = expected.mole_fraction_1.eq(0)
    endpoints = zero | expected.mole_fraction_1.eq(1)
    expected.loc[zero, "solvent_smiles_1"] = expected.loc[zero, "solvent_smiles_2"]
    expected.loc[endpoints, "solvent_smiles_2"] = ""
    expected.loc[endpoints, "mole_fraction_1"] = 1.0
    coverage = (
        expected[keys]
        .drop_duplicates()
        .merge(frame[keys], on=keys, how="left", indicator=True)
    )
    if not coverage["_merge"].eq("both").all():
        _fail("FC cache does not cover 100% of preflight queries")
    expected_keys = pd.MultiIndex.from_frame(expected[keys].drop_duplicates())
    retained = pd.MultiIndex.from_frame(frame[keys]).isin(expected_keys)
    aliases = []
    identity = keys[:3] + keys[-1:]
    for _, extra in frame.loc[~retained].iterrows():
        if provenance is None or "original_mole_fraction_1" not in provenance:
            _fail("Unpinned FC request lacks original-coordinate provenance")
        origin = provenance.loc[provenance[keys].eq(extra[keys]).all(axis=1)]
        if len(origin) != 1:
            _fail("Unpinned FC request has missing/ambiguous provenance")
        raw = float(origin.iloc[0].original_mole_fraction_1)
        if not 0 < raw < 1 or round(raw, 12) != extra.mole_fraction_1:
            _fail("Unpinned FC request is not a canonical interior observation")
        candidates = expected.loc[expected[identity].eq(extra[identity]).all(axis=1)]
        raw_pinned = candidates.pinned_original_mole_fraction_1.to_numpy(float)
        spacing = np.maximum(np.spacing(abs(raw)), np.spacing(np.abs(raw_pinned)))
        candidates = candidates.loc[np.abs(raw_pinned - raw) <= 4 * spacing]
        canonical = candidates[keys].drop_duplicates()
        if len(canonical) != 1:
            _fail("Unpinned FC request is not an unambiguous serialization alias")
        pinned_key = canonical.iloc[0]
        authority = frame.loc[frame[keys].eq(pinned_key).all(axis=1)]
        if len(authority) != 1:
            _fail("Serialization alias lacks its actual pinned prediction")
        pinned_value = float(authority.iloc[0].concentration_mol_per_L)
        delta = abs(np.log10(extra.concentration_mol_per_L) - np.log10(pinned_value))
        if delta > 1e-5:
            _fail(
                "Serialization-alias predictions exceed upstream numerical equivalence"
            )
        aliases.append(
            {
                **extra.to_dict(),
                "original_mole_fraction_1": raw,
                "pinned_original_mole_fraction_1": float(
                    candidates.iloc[0].pinned_original_mole_fraction_1
                ),
                "authoritative_mole_fraction_1": float(pinned_key.mole_fraction_1),
                "authoritative_concentration_mol_per_L": pinned_value,
                "abs_delta_log10": float(delta),
                "reason": "regenerated_float_serialization_alias; pinned request retained without averaging",
            }
        )
    frame = frame.loc[retained].copy()
    compact = frame.copy()
    compact["mole_fraction_1"] = compact["mole_fraction_1"].round(6)
    collisions = compact.loc[compact.duplicated(keys, keep=False)]
    for _, group in collisions.groupby(keys, dropna=False):
        if not np.allclose(
            group.concentration_mol_per_L,
            group.concentration_mol_per_L.iloc[0],
            atol=0,
            rtol=1e-10,
        ):
            _fail("Inconsistent rounded-six FC cache collision")
    return frame, pd.DataFrame(aliases)


def assemble_examples(manifest):
    from msol.paper_workflow.provenance import register_artifact

    pieces = []
    for stage in ("fc_examples", "msol_examples"):
        outputs = _verified_outputs(manifest, stage)
        if "example_predictions" not in outputs:
            _fail(f"Missing example lines for {stage}")
        pieces.extend(frame for _, frame in outputs["example_predictions"])
    frame = pd.concat(pieces, ignore_index=True)
    if frame.duplicated(["curve_index", "f1", "model"]).any() or set(frame.model) != {
        "MSol",
        "MSol-FS",
        "Fusion Cycle",
        "Fusion Cycle Ref-Ens",
    }:
        _fail("Example lines must contain exactly four models without duplicates")
    metadata = pd.read_csv(manifest["artifacts"]["example_curves"]["path"])
    if len(metadata) != 6 or set(frame.curve_index) != set(range(6)):
        _fail("Example metadata requires the same six identities")
    for index, rows in frame.groupby("curve_index"):
        for column in (
            "solute_smiles",
            "solvent_smiles_1",
            "solvent_smiles_2",
            "temperature_K",
        ):
            if not rows[column].eq(metadata.iloc[index][column]).all():
                _fail("Example metadata identity mismatch")
        grids = [set(g.f1) for _, g in rows.groupby("model")]
        if len(grids) != 4 or any(g != grids[0] for g in grids):
            _fail("Example models use different composition grids")
        for _, compositions in rows.groupby("f1"):
            if not np.allclose(
                compositions.mf1, compositions.mf1.iloc[0], atol=1e-8, rtol=0
            ):
                _fail("Example lines disagree on physical mole fractions")
    _finite(frame, ["logS_pred", "f1", "mf1"])
    path = (
        Path(manifest["publication_root"]) / "examples/combined/example_predictions.csv"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    register_artifact(
        manifest, "example_predictions", path, rows=len(frame), stage="final"
    )
    outputs = _verified_outputs(manifest, "selected_grid")
    for key in ("figure1b_msol_grid", "figure1b_direct_grid"):
        if key not in outputs or len(outputs[key]) != 1:
            _fail(f"Missing selected grid {key}")
        grid = outputs[key][0][1]
        _finite(grid, ["logS", "f1"])
        target = (
            Path(manifest["publication_root"]) / "reporting/figure1b" / f"{key}.csv"
        )
        job = outputs[key][0][0]
        declared = [output for output in job["outputs"] if output["key"] == key]
        if len(declared) != 1 or Path(declared[0]["path"]) != target:
            _fail(f"Selected grid does not use fixed reporting destination: {key}")
        register_artifact(manifest, key, target, rows=len(grid), stage="final")
    return manifest


def _reuse_ja_artifact(manifest):
    """Copy an accepted full analysis byte-for-byte; do not rerun its solvers."""
    import shutil

    from msol.paper_workflow.provenance import (
        object_hash,
        pinned_reuse_manifest,
        register_artifact,
        sha256_file,
        verify_original_receipt,
    )

    original = pinned_reuse_manifest(manifest, "ja_units")
    proof = manifest["snapshot"]["assembly_reuse"]["ja_units"]
    assemblies = [
        job
        for job in original["jobs"]
        if job["stage"] == "assemble"
        and job["parameters"].get("assembly_stage") == "ja_units"
    ]
    if (
        len(assemblies) != 1
        or object_hash(assemblies[0]) != proof["assembly_job_sha256"]
    ):
        _fail("JA reuse requires exactly one pinned accepted full analysis assembly")
    receipt = verify_original_receipt(assemblies[0], original)
    outputs = [
        entry for entry in receipt["outputs"] if entry["key"] == "publication_manifest"
    ]
    if len(outputs) != 1 or sha256_file(outputs[0]["path"]) != outputs[0]["sha256"]:
        _fail("JA accepted assembly publication manifest changed")
    accepted = json.loads(Path(outputs[0]["path"]).read_text())
    artifact = original["artifacts"]["fraction_analysis_dir"]
    if (
        accepted["artifacts"].get("fraction_analysis_dir") != artifact
        or artifact != proof["artifact"]
    ):
        _fail("JA accepted artifact receipt/proof mismatch")
    if artifact.get("state") != "complete" or not artifact["path"].startswith(
        original["publication_root"] + "/"
    ):
        _fail("JA artifact is not a completed original-publication report")
    source = Path(artifact["path"])
    hashes = {
        path.relative_to(source).as_posix(): sha256_file(path)
        for path in sorted(source.rglob("*"))
        if path.is_file()
    }
    if hashes != artifact["files"] or object_hash(hashes) != artifact["sha256"]:
        _fail("JA original analysis/report signatures changed")
    analysis = json.loads((source / "manifest.json").read_text())
    if (
        analysis.get("assembly_provenance", {}).get("analysis_reuse")
        != original["snapshot"].get("analysis_reuse", {}).get("ja_units")
        or analysis["snapshot"]["sha256"] != manifest["snapshot"]["sha256"]
        or analysis["intake"]["sha256"] != manifest["snapshot"]["intake_sha256"]
        or analysis["assembly_provenance"]["source_bundle_sha256"]
        != original["snapshot"]["source_sha256"]
        or analysis["assembly_provenance"]["summary_module_sha256"]
        != manifest["snapshot"]["source_files"]["src/msol/paper_workflow/ja_units.py"]
        or analysis["assembly_provenance"]["implementation_sha256"]
        != manifest["snapshot"]["source_files"][
            "src/msol/paper_workflow/ja_assembly.py"
        ]
    ):
        _fail("JA original scientific input/implementation provenance differs")
    shards = [job for job in original["jobs"] if job["stage"] == "ja_units"]
    current_shards = [job for job in manifest["jobs"] if job["stage"] == "ja_units"]
    if (
        len(shards) != 5
        or {
            (job["parameters"]["shard_index"], job["parameters"]["n_shards"])
            for job in shards
        }
        != {(index, 5) for index in range(5)}
        or {job["run_id"]: object_hash(job) for job in current_shards} != proof["jobs"]
        or {job["run_id"]: object_hash(job) for job in shards} != proof["jobs"]
    ):
        _fail("JA original five-shard run records differ")
    scientific = original["snapshot"].get("analysis_reuse", {}).get("ja_units")
    origin = dict(original)
    if scientific:
        origin = {
            **origin,
            "publication_id": scientific["publication_id"],
            "publication_root": scientific["publication_root"],
            "snapshot": {
                **origin["snapshot"],
                "source_sha256": scientific["source_sha256"],
            },
        }
    for job in shards:
        verify_original_receipt(job, origin)
    destination = Path(manifest["publication_root"]) / "fraction_comparison/combined"
    destination.mkdir(parents=True, exist_ok=True)
    for name, signature in hashes.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            _fail("Unsafe JA artifact member")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if sha256_file(target) != signature:
                _fail("Immutable reused JA report conflict")
        else:
            shutil.copyfile(source / relative, target)
        if sha256_file(target) != signature:
            _fail("Reused JA report copy hash mismatch")
    registered = register_artifact(
        manifest, "fraction_analysis_dir", destination, stage="ja_units"
    )
    if registered["sha256"] != artifact["sha256"] or registered["files"] != hashes:
        _fail("Reused JA report file inventory differs")
    registered["reuse"] = {
        "publication_id": original["publication_id"],
        "publication_root": original["publication_root"],
        "manifest_sha256": proof["manifest_sha256"],
        "assembly_run_id": assemblies[0]["run_id"],
        "artifact_sha256": artifact["sha256"],
        "assembler_sha256": manifest["snapshot"]["source_files"][
            "src/msol/paper_workflow/assembly.py"
        ],
    }
    return manifest


def assemble_publication_stage(manifest, stage):
    """Assemble only explicit successful manifest jobs; return the updated manifest."""
    from msol.paper_workflow.provenance import (
        register_artifact,
        sha256_file,
        verify_source,
    )
    from msol.paper_workflow.stages import baseline_config

    verify_source(manifest)
    if (
        manifest["settings"]["cv_seeds"] != [100, 200, 300, 400, 500]
        or manifest["settings"]["cv_n_folds"] != 5
    ):
        _fail("Publication must use the fixed five-by-five CV settings")
    if stage not in STAGES:
        _fail(f"Unknown publication stage: {stage}")
    if stage == "final":
        from msol.constants import SYNERGY_BOOST

        config = baseline_config(manifest)
        if (
            set(config["models"]) != {"msol", "direct"}
            or config["msol_overrides"].get("synergy_boost", SYNERGY_BOOST)
            != SYNERGY_BOOST
        ):
            _fail(
                "Scoped baseline experiments cannot satisfy final/full-paper assembly"
            )
        assemble_examples(manifest)
        for required in STAGES - {"final"}:
            if not any(
                a.get("stage") == required and a.get("state") == "complete"
                for a in manifest["artifacts"].values()
            ):
                _fail(f"Final assembly is missing {required}")
        from msol.paper_workflow.provenance import ARTIFACT_KEYS, object_hash

        if not ARTIFACT_KEYS <= manifest["artifacts"].keys():
            _fail(
                f"Missing final artifact keys: {sorted(ARTIFACT_KEYS - manifest['artifacts'].keys())}"
            )
        for key, artifact in manifest["artifacts"].items():
            if key not in ARTIFACT_KEYS:
                continue
            signature = (
                object_hash(
                    {
                        name: sha256_file(Path(artifact["path"]) / name)
                        for name in artifact["files"]
                    }
                )
                if "files" in artifact
                else sha256_file(artifact["path"])
            )
            if artifact.get("state") != "complete" or signature != artifact["sha256"]:
                _fail(f"Invalid final artifact {key}")
            from msol.paper_workflow.provenance import csv_row_count

            if (
                artifact.get("rows") is not None
                and Path(artifact["path"]).suffix == ".csv"
                and csv_row_count(artifact["path"]) != artifact["rows"]
            ):
                _fail(f"Invalid final artifact row count: {key}")
            for companion in artifact.get("companions", {}).values():
                if (
                    sha256_file(companion["path"]) != companion["sha256"]
                    or csv_row_count(companion["path"]) != companion["rows"]
                ):
                    _fail(f"Invalid final companion for {key}")
        return manifest
    if stage == "ja_units" and "ja_units" in manifest["snapshot"].get(
        "assembly_reuse", {}
    ):
        return _reuse_ja_artifact(manifest)
    if stage == "ja_units":
        from msol.paper_workflow.ja_assembly import assemble_ja_units_streaming

        return assemble_ja_units_streaming(manifest)
    reference_input = manifest["snapshot"]["inputs"]["reference_points"]
    if sha256_file(reference_input["path"]) != reference_input["sha256"]:
        _fail("Pinned canonical reference changed")
    reference = _reference_observation_keys(pd.read_csv(reference_input["path"]))
    direct_reference = None
    if stage != "zero_shot" or "direct" in baseline_config(manifest)["models"]:
        direct_reference_input = manifest["snapshot"]["inputs"][
            "direct_reference_points"
        ]
        if (
            sha256_file(direct_reference_input["path"])
            != direct_reference_input["sha256"]
        ):
            _fail("Pinned Direct reference changed")
        direct_reference = _reference_observation_keys(
            pd.read_csv(direct_reference_input["path"])
        )
    root = Path(manifest["publication_root"])
    destinations = {
        "msol_predictions": root / "zero_shot/combined/msol_cv_predictions.csv",
        "direct_predictions": root / "zero_shot/combined/direct_cv_predictions.csv",
        "fusion_cycle_predictions": root
        / "fusion_cycle/combined/fusion_cycle_cv_predictions.csv",
        "fusion_cycle_cache": root
        / "fusion_cycle/combined/fusion_cycle_predictions.csv",
        "few_shot_predictions": root / "few_shot/combined/few_shot_predictions.csv",
        "learning_curve": root / "learning_curve/combined/learning_curve.csv",
        "learning_curve_summary": root
        / "learning_curve/combined/learning_curve_summary.csv",
        "fitted_train_predictions": root
        / "endpoint_ablation/combined/fitted_train_predictions.csv",
        "msol_fc_endpoint_predictions": root
        / "endpoint_ablation/combined/msol_fc_endpoint_cv_predictions.csv",
        "fraction_analysis_dir": root / "fraction_comparison/combined",
    }
    outputs = _verified_outputs(manifest, stage)
    frames = {
        key: pd.concat([f for _, f in shards], ignore_index=True)
        for key, shards in outputs.items()
    }
    from msol.paper_workflow.provenance import ARTIFACT_KEYS

    auxiliary = {
        key: frame
        for key, frame in frames.items()
        if key not in ARTIFACT_KEYS
        and key not in {"few_shot_coverage", "learning_curve_points"}
    }
    for key in auxiliary:
        del frames[key]
    required = {
        "zero_shot": {
            model + "_predictions" for model in baseline_config(manifest)["models"]
        },
        "fc": {"fusion_cycle_predictions", "fusion_cycle_cache"},
        "few_shot": {"few_shot_predictions", "few_shot_coverage"},
        "learning_curve": {
            "learning_curve",
            "learning_curve_points",
            "learning_curve_summary",
        },
        "endpoint_ablation": {
            "fitted_train_predictions",
            "msol_fc_endpoint_predictions",
        },
    }[stage]
    if not required <= frames.keys():
        _fail(f"Missing mandatory outputs: {sorted(required - frames.keys())}")
    if stage in {"zero_shot", "endpoint_ablation"}:
        shard_count = (
            25
            if stage == "zero_shot" and baseline_config(manifest)["sharding"] == "cell"
            else 5
        )
        for key in required:
            if len(outputs[key]) != shard_count:
                _fail(
                    f"Each prediction family requires {shard_count} exact shards: {key}"
                )
    if stage == "fc":
        for key in required:
            if len(outputs[key]) != 5:
                _fail(f"Each FC family requires five exact shards: {key}")
    if stage == "few_shot":
        if set(frames["few_shot_predictions"].series) != FS_SERIES:
            _fail("Every few-shot series must execute")
        coverage = frames["few_shot_coverage"]
        if set(coverage.series) != FS_SERIES or set(coverage.solute_smiles) != set(
            manifest["owners"]
        ):
            _fail("Incomplete few-shot model/solute coverage accounting")
        if coverage.duplicated(["solute_smiles", "series"]).any() or len(
            coverage
        ) != 5 * len(manifest["owners"]):
            _fail("Few-shot coverage requires every owner/model pair")
        for row in coverage.itertuples():
            subset = frames["few_shot_predictions"].loc[
                lambda f: (
                    f.solute_smiles.eq(row.solute_smiles) & f.series.eq(row.series)
                )
            ]
            if len(subset) != row.n_points or row.n_points != row.n_query_points:
                _fail("Few-shot coverage counts disagree with query universe")
            if row.reason not in {
                "complete",
                "missing_measured_endpoint",
                "no_measured_support",
            }:
                _fail("Unexpected few-shot exclusion or prediction failure")
            if row.n_missing_endpoint_query_points and row.series not in {
                "MSol-FS",
                "Log-Linear",
            }:
                _fail("Prediction failure is not a legitimate endpoint omission")
            if subset.duplicated(POINT).any():
                _fail("Repeated few-shot physical point")
            canonical = reference.loc[
                reference.seed.eq(100)
                & reference.fold.eq(manifest["owners"][row.solute_smiles]["fold"])
                & reference.solute_smiles.eq(row.solute_smiles)
                & reference.measurement_type.eq("binary")
                & reference.f1.between(0, 1, inclusive="neither")
            ].drop_duplicates(POINT)
            measured = reference.loc[
                reference.seed.eq(100)
                & reference.fold.eq(manifest["owners"][row.solute_smiles]["fold"])
                & reference.solute_smiles.eq(row.solute_smiles)
                & reference.measurement_type.eq("pure")
            ].drop_duplicates(POINT)
            if (row.reason == "no_measured_support") != measured.empty:
                _fail(
                    "Few-shot support exclusion disagrees with measured pure reference"
                )
            if row.n_expected_query_points != len(canonical):
                _fail(
                    "Few-shot expected query count differs from canonical owner observations"
                )
            if row.reason == "no_measured_support":
                if row.n_query_points != 0 or row.n_points != 0:
                    _fail("Unsupported solute cannot have predictions")
                continue
            if (
                row.n_query_points + row.n_missing_endpoint_query_points
                != row.n_expected_query_points
            ):
                _fail("Supported solute query pool is incomplete")
            if not row.n_missing_endpoint_query_points:
                _equal_points(subset, canonical, partitions=False)
            else:
                from msol.jouyban_acree import curve_solvents

                measured_keys = set(
                    zip(measured.solvent_system, measured.temperature_K)
                )
                valid = canonical.apply(
                    lambda point: all(
                        (solvent, point.temperature_K) in measured_keys
                        for solvent in curve_solvents(point.solvent_system)
                    ),
                    axis=1,
                )
                eligible = canonical.loc[valid]
                if row.n_missing_endpoint_query_points != len(canonical) - len(
                    eligible
                ):
                    _fail(
                        "Few-shot omission does not correspond to missing measured endpoints"
                    )
                _equal_points(subset, eligible, partitions=False)
    if stage == "learning_curve":
        from msol.paper_workflow.evaluation import (
            summarize_learning_curve,
            validate_full_reveal,
        )

        points = frames["learning_curve_points"]
        allowed = {0, 1, 2, 3, 5, 8, 12, 18, 100000}
        if set(points.n_requested) != allowed or set(points.series) != {
            "MSol-FS-AnchoredAG"
        }:
            _fail("Learning-curve reveal schedule or model mismatch")
        if points.duplicated(POINT + ["seed", "n_requested"]).any():
            _fail("Duplicate learning-curve point")
        expected = pd.read_csv(manifest["artifacts"]["few_shot_predictions"]["path"])
        expected = expected.loc[expected.series.eq("MSol-FS")]
        for (fold, reveal), group in points.groupby(["fold", "seed"]):
            if set(group.n_requested) != allowed:
                _fail("Incomplete learning-curve owner/reveal schedule")
            validate_full_reveal(
                group.loc[group.n_requested.eq(100000)],
                expected.loc[expected.fold.eq(fold)],
            )
            canonical = expected.loc[
                expected.fold.eq(fold), POINT + ["mf1", "logS_true"]
            ]
            for _, reveal_points in group.groupby("n_requested"):
                _equal_points(reveal_points, canonical, partitions=False)
        metrics = frames["learning_curve"]
        if metrics.duplicated(["solute_smiles", "seed", "n_requested"]).any():
            _fail("Duplicate learning-curve metrics")
        if set(map(tuple, metrics[["fold", "seed"]].drop_duplicates().to_numpy())) != {
            (f, r) for f in expected.fold.unique() for r in (42, 43, 44)
        }:
            _fail("Learning-curve metrics missing owner/reveal cells")
        expected_units = {
            (s, r, n)
            for s in expected.solute_smiles.unique()
            for r in (42, 43, 44)
            for n in allowed
        }
        if (
            set(
                map(tuple, metrics[["solute_smiles", "seed", "n_requested"]].to_numpy())
            )
            != expected_units
        ):
            _fail("Learning-curve metrics require every owner/reveal/N unit")
        for row in metrics.itertuples():
            selected = points.loc[
                points.solute_smiles.eq(row.solute_smiles)
                & points.seed.eq(row.seed)
                & points.n_requested.eq(row.n_requested)
            ]
            if (
                len(selected) != row.n_points
                or not selected.n_support.eq(row.n_support).all()
            ):
                _fail("Learning-curve metric and support counts disagree with points")
        frames["learning_curve_summary"] = summarize_learning_curve(metrics)
    for key, frame in frames.items():
        if stage == "zero_shot" and "logS_true" in frame:
            _cells(frame)
            frame = _equal_points(
                frame, direct_reference if key == "direct_predictions" else reference
            )
        elif stage == "fc" and "concentration_mol_per_L" in frame:
            frame, aliases = _cache(
                frame, manifest, auxiliary.get("fusion_cycle_query_provenance")
            )
            if not aliases.empty:
                auxiliary["fusion_cycle_query_aliases"] = aliases
            physical_cache = frame.copy()
            physical_path = (
                destinations["fusion_cycle_cache"].parent
                / "fusion_cycle_cache_physical.csv"
            )
            physical_path.parent.mkdir(parents=True, exist_ok=True)
            physical_cache.to_csv(physical_path, index=False)
            frame["mole_fraction_1"] = frame["mole_fraction_1"].round(6)
            frame = frame.drop_duplicates(
                [
                    "solute_smiles",
                    "solvent_smiles_1",
                    "solvent_smiles_2",
                    "mole_fraction_1",
                    "temperature_K",
                ]
            )
        elif stage == "fc" and "logS_true" in frame:
            physical = (
                reference.loc[reference.measurement_type.eq("binary")]
                .drop(columns=["seed", "fold"])
                .drop_duplicates(POINT)
            )
            binary = frame.loc[frame.measurement_type.eq("binary")].copy()
            binary = _equal_points(binary, physical, partitions=False)
            pure = (
                reference.loc[reference.measurement_type.eq("pure")]
                .drop(columns=["seed", "fold"])
                .drop_duplicates(POINT)
            )
            from msol.pipeline import load_measured_endpoints

            measured = load_measured_endpoints(
                snapshot_path=manifest["snapshot"]["path"]
            )
            comparison_pure, additional_pure = _fc_comparison_pure(
                frame.loc[frame.measurement_type.eq("pure")].copy(), pure, measured
            )
            if not additional_pure.empty:
                auxiliary["fusion_cycle_additional_measured_pure_predictions"] = (
                    additional_pure
                )
            frame = pd.concat([binary, comparison_pure], ignore_index=True)
            _finite(frame, ["logS_pred", "logS_true", "mf1"])
        elif stage in {"few_shot", "learning_curve"}:
            if "solute_smiles" in frame:
                _owner_check(frame, manifest)
            if "logS_pred" in frame:
                _finite(frame, ["logS_pred", "logS_true", "mf1"])
                if (
                    "is_endpoint" not in frame
                    or frame["is_endpoint"].astype(str).str.lower().ne("false").any()
                ):
                    _fail("Queries must explicitly exclude support endpoints")
        elif stage == "endpoint_ablation" and "logS_true" in frame:
            binary = frame.loc[frame.measurement_type.eq("binary")].copy()
            _cells(binary)
            binary = _equal_points(
                binary, reference.loc[reference.measurement_type.eq("binary")]
            )
            pure = frame.loc[frame.measurement_type.eq("pure")].copy()
            if not pure.empty:
                keys = ["seed", "fold"] + POINT
                canonical_pure = reference.loc[
                    reference.measurement_type.eq("pure")
                ].merge(pure[keys], on=keys, how="inner", validate="one_to_one")
                pure = _equal_points(pure, canonical_pure)
            frame = pd.concat([binary, pure], ignore_index=True)
        companion_parent = {
            "few_shot_coverage": "few_shot_predictions",
            "learning_curve_points": "learning_curve",
        }.get(key)
        if companion_parent:
            path = destinations[companion_parent].parent / f"{key}.csv"
        else:
            target = destinations.get(key)
            if target is None:
                _fail(f"Missing fixed remote artifact destination: {key}")
            path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        if not companion_parent:
            register_artifact(manifest, key, path, rows=len(frame), stage=stage)
            if stage == "zero_shot" and "baseline" in manifest["snapshot"].get(
                "assembly_reuse", {}
            ):
                proof = manifest["snapshot"]["assembly_reuse"]["baseline"]
                manifest["artifacts"][key]["reuse"] = {
                    "publication_id": proof["publication_id"],
                    "publication_root": proof["publication_root"],
                    "source_sha256": proof["source_sha256"],
                    "manifest_sha256": proof["manifest_sha256"],
                    "original_jobs": proof["jobs"],
                    "assembler_sha256": manifest["snapshot"]["source_files"][
                        "src/msol/paper_workflow/assembly.py"
                    ],
                    "runtime_sha256": manifest["snapshot"]["source_files"][
                        "src/msol/paper_workflow/provenance.py"
                    ],
                }
            elif stage == "fc" and "fusion_cycle" in manifest["snapshot"].get(
                "assembly_reuse", {}
            ):
                proof = manifest["snapshot"]["assembly_reuse"]["fusion_cycle"]
                manifest["artifacts"][key]["reuse"] = {
                    "publication_id": proof["publication_id"],
                    "source_sha256": proof["source_sha256"],
                    "manifest_sha256": proof["manifest_sha256"],
                    "original_job_record_hashes": proof["job_record_hashes"],
                    "assembler_sha256": manifest["snapshot"]["source_files"][
                        "src/msol/paper_workflow/assembly.py"
                    ],
                }
    if stage == "fc":
        manifest["artifacts"]["fusion_cycle_cache"].setdefault("companions", {})[
            "fusion_cycle_cache_physical"
        ] = {
            "path": str(physical_path),
            "sha256": sha256_file(physical_path),
            "rows": len(physical_cache),
        }
    if auxiliary:
        parent = {
            "zero_shot": baseline_config(manifest)["models"][0] + "_predictions",
            "endpoint_ablation": "fitted_train_predictions",
            "fc": "fusion_cycle_predictions",
            "few_shot": "few_shot_predictions",
            "learning_curve": "learning_curve",
        }[stage]
        for key, frame in auxiliary.items():
            path = (
                Path(manifest["publication_root"])
                / "assembly"
                / stage
                / "companions"
                / f"{key}.csv"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(path, index=False)
            manifest["artifacts"][parent].setdefault("companions", {})[key] = {
                "path": str(path),
                "sha256": sha256_file(path),
                "rows": len(frame),
            }
    for companion, parent in (
        ("few_shot_coverage", "few_shot_predictions"),
        ("learning_curve_points", "learning_curve"),
    ):
        if companion in frames:
            path = Path(manifest["remote_paths"][parent]).parent / f"{companion}.csv"
            manifest["artifacts"][parent].setdefault("companions", {})[companion] = {
                "path": str(path),
                "sha256": sha256_file(path),
                "rows": len(frames[companion]),
            }
    return manifest
