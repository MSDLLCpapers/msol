"""Data-only integration of signed support artifacts; never loads a model.

The main comparison uses available query coverage. Endpoint predictions remain a
separate companion, and learning predictions remain on AIR. Original scientific
receipts are embedded verbatim, including failed transports and solver traces.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from msol.paper_workflow.evaluation import (
    PHYSICAL_KEY,
    align_prediction_points,
    few_shot_metrics,
    summarize_learning_curve,
    validate_full_reveal,
)

SERIES = frozenset(
    {"MSol-FS", "UNIFAC", "Lovette", "Log-Linear", "Fusion Cycle Ref-Ens"}
)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Assemble signed five-model support artifacts without inference."
    )
    for name in (
        "publication-manifest",
        "msol-part",
        "semi-part",
        "fc-part",
        "output-dir",
    ):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args(argv)
    result = assemble_support_artifacts(
        args.publication_manifest,
        args.msol_part,
        args.semi_part,
        args.fc_part,
        args.output_dir,
    )
    print(json.dumps(result, indent=2))


OWNER_KEY = ["solute_smiles", "seed", "cv_seed", "fold"]
POINT_KEY = ["seed", "fold"] + PHYSICAL_KEY
ALLOWED_REASONS = frozenset(
    {
        "complete",
        "missing_measured_endpoint",
        "no_measured_support",
        "no_genuine_query",
        "no_support",
        "model_unavailable",
        "nonfinite_model_prediction",
    }
)


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _signature(path, rows=None):
    return {"path": str(path), "sha256": _hash(path), "rows": rows}


def _read_signed(signature, path=None):
    path = Path(path or signature.get("local_path") or signature["path"])
    if _hash(path) != signature["sha256"]:
        raise ValueError(f"Signature mismatch: {path}")
    if path.suffix == ".csv":
        data = pd.read_csv(path)
        if signature.get("rows") is not None and len(data) != signature["rows"]:
            raise ValueError(f"Row count mismatch: {path}")
        return data
    return json.loads(path.read_text())


def _flags(frame):
    if "is_endpoint" not in frame or not frame.is_endpoint.isin([True, False]).all():
        raise ValueError("Explicit non-null boolean is_endpoint is required")
    return frame.is_endpoint.astype(bool)


def _prediction_kinds(frame):
    """Declare observed point types from authoritative flags after heterogeneous joins."""
    result = frame.copy()
    result["measurement_type"] = np.where(_flags(result), "pure", "binary")
    result["dataset"] = "query"
    return result


def _check_owners(frame, owners):
    if len({v["solute_id"] for v in owners.values()}) != len(owners):
        raise ValueError("Overlapping stable owner IDs")
    if frame[OWNER_KEY].isna().any().any():
        raise ValueError("Missing owner identity")
    for row in frame[OWNER_KEY].drop_duplicates().itertuples(index=False):
        owner = owners.get(row.solute_smiles)
        if owner is None or (row.seed, row.cv_seed, row.fold) != (
            owner["solute_id"],
            owner["seed"],
            owner["fold"],
        ):
            raise ValueError(f"Wrong owner/stable ID: {row.solute_smiles}")


def _aligned(frame, expected):
    if frame.empty:
        return frame.copy()
    return align_prediction_points({"support": frame}, expected)[0]["support"]


def validate_few_shot_parts(predictions, expected, unavailable, coverage, owners):
    """Require exactly one finite prediction or declared failure per model/key.

    All frames include explicit endpoint flags. Coverage has one row per owner
    and series, including owners with zero query rows. Exceptions must have been
    resolved before calling this boundary; arbitrary software exceptions block.
    """
    for frame in (predictions, expected, unavailable):
        _flags(frame)
        _check_owners(frame, owners)
    _check_owners(coverage, owners)
    if (
        set(predictions.series) | set(unavailable.series) | set(coverage.series)
        != SERIES
    ):
        raise ValueError("Exactly five support series are required")
    if coverage.duplicated(["series", "solute_smiles"]).any():
        raise ValueError("Duplicate owner coverage")
    if len(coverage) != len(owners) * len(SERIES):
        raise ValueError("Missing owner/model coverage")
    if not coverage.reason.isin(ALLOWED_REASONS).all():
        raise ValueError(
            "Undeclared scientific reason or unresolved software exception"
        )
    if "error_type" in coverage and coverage.error_type.fillna("").ne("").any():
        raise ValueError("Unresolved software exception")
    if not unavailable.reason.isin(ALLOWED_REASONS - {"complete"}).all():
        raise ValueError("Invalid unavailable reason")
    if "error_type" in unavailable and unavailable.error_type.fillna("").ne("").any():
        raise ValueError("Unresolved unavailable software exception")
    # Validate reference even when a model has no available rows.
    reference = expected.assign(logS_pred=expected.logS_true)
    _aligned(reference, expected)
    diagnostics = {}
    for series in sorted(SERIES):
        available = predictions.loc[predictions.series.eq(series)]
        missing = unavailable.loc[unavailable.series.eq(series)]
        ledger = pd.concat(
            [available, missing.assign(logS_pred=missing.logS_true)], ignore_index=True
        )
        aligned = _aligned(ledger, expected)
        if len(aligned) != len(expected):
            raise ValueError(f"{series}: undeclared missing points")
        # Duplicate/overlap/near-key collisions are rejected by the shared matcher.
        if not np.isfinite(available.logS_pred.to_numpy(float)).all():
            raise ValueError(f"{series}: nonfinite included prediction")
        flags = aligned.is_endpoint.to_numpy(bool)
        target_flags = expected.set_index(POINT_KEY).is_endpoint
        if not np.array_equal(
            flags,
            target_flags.reindex(pd.MultiIndex.from_frame(aligned[POINT_KEY])).to_numpy(
                bool
            ),
        ):
            raise ValueError(f"{series}: changed endpoint flags")
        for solute, unit in (
            coverage.loc[coverage.series.eq(series)]
            .set_index("solute_smiles")
            .iterrows()
        ):
            n_expected = int(
                (expected.solute_smiles.eq(solute) & ~expected.is_endpoint).sum()
            )
            n_available = int(
                (available.solute_smiles.eq(solute) & ~available.is_endpoint).sum()
            )
            if (
                int(unit.n_expected_query_points) != n_expected
                or int(unit.n_query_points) != n_available
            ):
                raise ValueError(f"{series}: coverage count mismatch for {solute}")
        diagnostics[series] = {
            "n_expected_query_points": int((~expected.is_endpoint).sum()),
            "n_query_points": int((~available.is_endpoint).sum()),
            "n_unavailable_query_points": int((~missing.is_endpoint).sum()),
            "n_endpoint_predictions": int(available.is_endpoint.sum()),
            "n_available_solutes": int(
                available.loc[~available.is_endpoint, "solute_smiles"].nunique()
            ),
            "unavailable_reasons": missing.loc[~missing.is_endpoint]
            .reason.value_counts()
            .to_dict(),
            "scientific_failure_categories": missing.loc[
                ~missing.is_endpoint, "availability_category"
            ]
            .value_counts()
            .to_dict()
            if "availability_category" in missing
            else {},
        }
    return diagnostics


def _output_map(part):
    result = {}
    for signature in part.get("outputs", []):
        key = signature.get(
            "key", Path(signature["path"]).stem if "path" in signature else ""
        )
        result[key] = signature
    result.update(part.get("local_outputs", {}))
    return result


def _validate_receipts(msol, fs, semi, fc, private):
    records = []
    fs_root = Path(fs["local_outputs"]["few_shot_predictions"]["path"]).parent.parent
    for job in fs["owner_jobs"]:
        if (
            job["status"] != "SUCCESS"
            or job["spec_sha256"] != job["parameters"]["spec_sha256"]
        ):
            raise ValueError("Unsuccessful MSol scientific job/spec link")
        path = fs_root / f"fold{job['owner_fold']}" / "receipt.json"
        receipt = _read_signed({"sha256": job["receipt_sha256"]}, path)
        if receipt["parameters"]["spec_sha256"] != job["spec_sha256"]:
            raise ValueError("MSol receipt spec mismatch")
        records.append(receipt)
    for record, fold in zip(semi["receipts"], semi["per_fold"], strict=True):
        if record["fold"] != fold["fold"]:
            raise ValueError("Semi owner receipt order mismatch")
        path = Path(fold["outputs"][0]["local_path"]).parent / "receipt.json"
        receipt = _read_signed({"sha256": record["receipt_sha256"]}, path)
        if receipt["parameters"]["spec_sha256"] != semi["spec_sha256"]:
            raise ValueError("Semi receipt spec mismatch")
        records.append(receipt)
    for receipt in records:
        for key, expected in (
            ("input_sha256", msol["snapshot_sha256"]),
            ("intake_sha256", msol["intake_sha256"]),
            ("code_sha256", msol["source_sha256"]),
            ("manifest_sha256", msol["private_execution_manifest_sha256"]),
        ):
            if receipt[key] != expected:
                raise ValueError(f"Scientific receipt provenance mismatch: {key}")
    for job in msol["learning_jobs"]:
        if job["status"] != "SUCCESS":
            raise ValueError("Unsuccessful learning-curve job")
        root = Path(msol["local_paths"]["matched_learning_curve"]).parent.parent
        if (
            "learning_curve_per_solute_context/fold4" not in job["receipt_path"]
            and job["owner_fold"] == 4
        ):
            root = root.parent / "learning_curve"
        path = (
            root
            / f"fold{job['owner_fold']}"
            / f"reveal{job['reveal_seed']}"
            / "receipt.json"
        )
        receipt = _read_signed({"sha256": job["receipt_sha256"]}, path)
        if (
            receipt["input_sha256"] != msol["snapshot_sha256"]
            or receipt["code_sha256"] != msol["source_sha256"]
        ):
            raise ValueError("Learning receipt input/source mismatch")
        records.append(receipt)
    for record in fc["per_fold"]:
        receipt = _read_signed(record)
        if (
            receipt != record["data"]
            or receipt["dependency_sha256"] != fc["cache_dependency_sha256"]
            or receipt["cache_sha256"]
            != fc["signed_inputs"]["fusion_cycle_cache"]["sha256"]
            or receipt["owners_sha256"] != msol["owners_sha256"]
        ):
            raise ValueError("FC receipt/cache/owner mismatch")
        records.append(receipt)
    if fc["signed_inputs"]["expected_points"]["sha256"] != next(
        v["sha256"] for v in semi["outputs"] if v["key"] == "expected_points"
    ):
        raise ValueError("FC query universe dependency mismatch")
    cache = fc["signed_inputs"]["fusion_cycle_cache"]
    if _hash(cache["local_path"]) != cache["sha256"]:
        raise ValueError("Accepted FC cache changed")
    if fc["owners_sha256"] != msol["owners_sha256"] or private["owners"] == {}:
        raise ValueError("Missing owner proof binding")
    return records


def _reference_path(private, key):
    signature = private["snapshot"]["inputs"][key]
    candidates = [Path(signature["path"]), Path(signature["repo_relative"])]
    root = (
        Path("data/07_model_output/paper_readiness/repair")
        / private["publication_id"]
        / "inputs"
    )
    candidates.append(root / (key + ".csv"))
    for path in candidates:
        if path.is_file():
            if _hash(path) != signature["sha256"]:
                raise ValueError(f"Frozen reference hash mismatch: {path}")
            return path
    raise FileNotFoundError(f"Signed frozen reference unavailable: {key}")


def _ground_expected(expected, support, private, owners):
    """Use the frozen observed master, not inverse-bin-temperature coordinates."""
    reference_path = _reference_path(private, "reference_points")
    pieces = []
    owner_fold = {k: v["fold"] for k, v in owners.items()}
    for chunk in pd.read_csv(reference_path, chunksize=200000):
        keep = (
            chunk.seed.eq(100)
            & chunk.fold.eq(chunk.solute_smiles.map(owner_fold))
            & chunk.measurement_type.eq("binary")
        )
        pieces.append(chunk.loc[keep])
    reference = pd.concat(pieces, ignore_index=True)
    reference["seed"] = reference.solute_smiles.map(
        {k: v["solute_id"] for k, v in owners.items()}
    )
    query = expected.loc[~expected.is_endpoint]
    aligned = _aligned(query.assign(logS_pred=query.logS_true), reference)
    if len(aligned) != len(reference):
        raise ValueError("Expected query universe differs from frozen master")
    pure_path = _reference_path(private, "reference_pure_points")
    pure = pd.read_csv(pure_path)
    pure_key = ["solute_smiles", "solvent_smiles", "temperature_K"]
    if pure.duplicated(pure_key).any():
        raise ValueError("Ambiguous frozen measured endpoint")
    measured = pure.set_index(pure_key).logS_true
    support_keys = support.rename(columns={"solvent_smiles_1": "solvent_smiles"})[
        pure_key
    ]
    if support_keys.duplicated().any():
        raise ValueError("Duplicate measured pure support keys")
    support_truth = measured.reindex(pd.MultiIndex.from_frame(support_keys)).to_numpy(
        float
    )
    if not np.allclose(support.logS, support_truth, atol=1e-8, rtol=0):
        raise ValueError("Pure support differs from measured frozen reference")
    if len(support) != int(pure.solute_smiles.isin(owners).sum()):
        raise ValueError("Missing/extra measured pure support")
    endpoints = expected.loc[expected.is_endpoint].copy()
    if not endpoints.f1.isin([0, 1]).all() or not np.allclose(
        endpoints.f1, endpoints.mf1, atol=1e-8, rtol=0
    ):
        raise ValueError("Invalid measured endpoint coordinate")
    solvent = np.where(
        endpoints.f1.eq(1), endpoints.solvent_smiles_1, endpoints.solvent_smiles_2
    )
    keys = endpoints[["solute_smiles", "temperature_K"]].assign(solvent_smiles=solvent)[
        pure_key
    ]
    values = measured.reindex(pd.MultiIndex.from_frame(keys)).to_numpy(float)
    if not np.allclose(endpoints.logS_true, values, atol=1e-8, rtol=0):
        raise ValueError("Augmented endpoints are not measured support")
    # Every observed isotherm gets exactly its available measured endpoints.
    systems = query[
        [
            "solute_smiles",
            "solvent_system",
            "temperature_K",
            "solvent_smiles_1",
            "solvent_smiles_2",
        ]
    ].drop_duplicates()
    n_required = 0
    for column in ("solvent_smiles_1", "solvent_smiles_2"):
        keys = systems.rename(columns={column: "solvent_smiles"})[pure_key]
        n_required += int(
            measured.reindex(pd.MultiIndex.from_frame(keys)).notna().sum()
        )
    if len(endpoints) != n_required:
        raise ValueError("Incomplete measured endpoint augmentation")
    return {
        "reference": _signature(reference_path, None),
        "pure_reference": _signature(pure_path, len(pure)),
    }


def _normalize_transport(coverage, unavailable, semi):
    proof = semi["loglinear_transport_validation"]
    if str(proof["run_id"]) != "651968585444810" or proof.get("status") != "SUCCESS":
        raise ValueError("Missing independent AIR empty-endpoint transport proof")
    receipt = _read_signed(
        {"sha256": proof["receipt_sha256"]}, proof["local_receipt_path"]
    )
    validation = _read_signed(proof["output"])
    if (
        not validation.n_expected_available_points_with_endpoints.eq(0).all()
        or not validation.n_generated_points_with_endpoints.eq(0).all()
    ):
        raise ValueError("Log-Linear exception has an eligible scientific cohort")
    failures = coverage.loc[coverage.reason.eq("predict_exception")]
    if len(failures) != len(validation):
        raise ValueError("Transport exception proof count mismatch")
    if (
        not failures.series.eq("Log-Linear").all()
        or not failures.error_type.eq("IndexError").all()
    ):
        raise ValueError("Unapproved software exception")
    matched = failures.merge(
        validation,
        on=OWNER_KEY + ["series"],
        validate="one_to_one",
        suffixes=("", "_proof"),
    )
    if len(matched) != len(failures):
        raise ValueError("Missing independent endpoint-mask proof")
    for frame in (coverage, unavailable):
        for col in ("reason", "error_type", "error"):
            if col in frame:
                frame["original_" + col] = frame[col]
        bad = frame.reason.eq("predict_exception")
        frame.loc[bad, "reason"] = "missing_measured_endpoint"
        for col in ("error_type", "error"):
            if col in frame:
                frame.loc[bad, col] = np.nan
    return {
        "accepted_proof": proof,
        "original_receipt": receipt,
        "normalized_transport_owners": len(failures),
    }


def assemble_support_artifacts(
    publication_manifest, msol_part_path, semi_part_path, fc_part_path, output_dir
):
    """Validate signed actual parts and emit local reader artifacts only.

    msol_part_path names the accepted prerequisites manifest (FS plus LC);
    the other arguments name their accepted part manifests. This does not mutate
    the publication registry or claim remote publication completion.
    """
    manifest = json.loads(Path(publication_manifest).read_text())
    paths = [msol_part_path, semi_part_path, fc_part_path]
    msol, semi, fc = [json.loads(Path(path).read_text()) for path in paths]
    private = json.loads(Path(msol["private_execution_manifest"]).read_text())
    if (
        _hash(msol["private_execution_manifest"])
        != msol["private_execution_manifest_sha256"]
    ):
        raise ValueError("Private scientific execution manifest changed")
    snapshot_hash = manifest["snapshot"]["sha256"]
    intake_hash = manifest["snapshot"]["intake_sha256"]
    for part in (msol, semi, fc):
        if (
            part.get("snapshot_sha256", part.get("input_sha256")) != snapshot_hash
            or part["intake_sha256"] != intake_hash
        ):
            raise ValueError("Snapshot/intake provenance mismatch")
        if (
            part.get("source_sha256", part.get("source_scientific_helpers_sha256"))
            != private["snapshot"]["source_sha256"]
        ):
            raise ValueError("Scientific source provenance mismatch")
    owners = manifest["owners"]
    if owners != private["owners"]:
        raise ValueError("Frozen owners changed")
    contract = json.loads(Path(msol["integration_contract"]).read_text())
    for model in contract["fs_models"]:
        candidates = [
            v
            for v in private["models"]
            if v.get("seed") == model["seed"]
            and v.get("fold") == model["fold"]
            and v.get("series") == "MSol"
        ]
        if not any(v.get("state_hash") == model["state_hash"] for v in candidates):
            raise ValueError("MSol model state link mismatch")
    fs = json.loads(Path(msol["fs_accepted_manifest"]).read_text())
    original_receipts = _validate_receipts(msol, fs, semi, fc, private)
    ms = _output_map(fs)
    ss = _output_map(semi)
    fsig = _output_map(fc)
    expected = _read_signed(ss["expected_points"])
    support = _read_signed(ss["pure_support_points"])
    _check_owners(support, owners)
    grounding = _ground_expected(expected, support, private, owners)
    mp = _read_signed(ms["few_shot_predictions"])
    sp = _read_signed(ss["semi_only_fs_predictions"])
    fp = _read_signed(fsig["fc_only_fs_predictions"])
    mc = _read_signed(ms["few_shot_coverage"])
    sc = _read_signed(ss["coverage"])
    fcov = _read_signed(fsig["coverage"])
    su = _read_signed(ss["unavailable_points"])
    fu = _read_signed(fsig["unavailable_points"])
    categories = _read_signed(semi["availability_diagnostics"])
    category_keys = OWNER_KEY + ["series"]
    categories = categories[category_keys + ["availability_category"]]
    sc = sc.merge(categories, on=category_keys, validate="one_to_one")
    su = su.merge(categories, on=category_keys, validate="many_to_one")
    transport = _normalize_transport(sc, su, semi)
    # MSol has no point ledger: derive only the independently proven measured-
    # endpoint mask, never infer missing scientific predictions from an anti-join.
    system_key = PHYSICAL_KEY[:3]
    endpoint_counts = expected.loc[expected.is_endpoint].groupby(system_key).size()
    mask = (
        pd.MultiIndex.from_frame(expected[system_key])
        .map(endpoint_counts)
        .fillna(0)
        .to_numpy()
        < 2
    )
    mu = expected.loc[mask].assign(series="MSol-FS", reason="missing_measured_endpoint")
    predictions = _prediction_kinds(
        pd.concat([mp, sp, fp], ignore_index=True, sort=False)
    )
    coverage = pd.concat([mc, sc, fcov], ignore_index=True, sort=False)
    unavailable = pd.concat([mu, su, fu], ignore_index=True, sort=False)
    diagnostics = validate_few_shot_parts(
        predictions, expected, unavailable, coverage, owners
    )
    query = predictions.loc[~predictions.is_endpoint].copy()
    endpoints = predictions.loc[predictions.is_endpoint].copy()
    original_query = mp.loc[~mp.is_endpoint].copy()
    final_query = query.loc[query.series.eq("MSol-FS")].copy()
    # Actual AIR full-reveal proof is transitive through unchanged signed FS.
    validate_full_reveal(final_query, original_query)
    lc_signature = msol["artifacts"]["matched_learning_curve"]
    summary_signature = msol["artifacts"]["matched_learning_curve_summary"]
    lc = _read_signed(lc_signature, msol["local_paths"]["matched_learning_curve"])
    summary = _read_signed(
        summary_signature, msol["local_paths"]["matched_learning_curve_summary"]
    )
    recomputed = summarize_learning_curve(lc)
    pd.testing.assert_frame_equal(
        summary, recomputed[summary.columns], check_exact=False, atol=1e-8, rtol=0
    )
    full = lc.loc[lc.n_requested.eq(100000)]
    for solute, rows in final_query.groupby("solute_smiles", sort=False):
        metrics = few_shot_metrics(rows)
        units = full.loc[full.solute_smiles.eq(solute)]
        if len(units) != 3 or set(units.seed) != {42, 43, 44}:
            raise ValueError("Missing/extra full-reveal metric units")
        for column in (
            "rmse_log",
            "spearman",
            "synergy_balanced_accuracy",
            "n_points",
            "n_labeled_curves",
            "n_isotherms",
            "n_missing_temperature_points",
        ):
            if not np.allclose(
                units[column], metrics[column], atol=1e-5, rtol=0, equal_nan=True
            ):
                raise ValueError(
                    f"Full reveal metric/count mismatch: {solute} {column}"
                )
    proof_record = msol["final_owner_reference_proof"]
    if proof_record["status"] != "SUCCESS":
        raise ValueError("Independent AIR full-reveal proof failed")
    proof_signature = next(
        v for v in proof_record["outputs"] if v["path"].endswith("/proof.json")
    )
    proof = _read_signed(proof_signature, proof_record["local_proof_path"])
    for key in ("snapshot_sha256", "intake_sha256", "source_sha256", "owners_sha256"):
        if proof[key] != msol[key]:
            raise ValueError(f"Full-reveal proof provenance mismatch: {key}")
    if proof["n_available_msol_query_points"] != len(final_query) or proof[
        "n_frozen_owner_query_points"
    ] != int((~expected.is_endpoint).sum()):
        raise ValueError("Full-reveal proof cohort count mismatch")
    if (
        ms["few_shot_predictions"]["sha256"]
        != msol["artifacts"]["msol_only_fs_predictions"]["sha256"]
    ):
        raise ValueError("Full-reveal proof signed FS dependency mismatch")
    if (
        not proof["full_reveal_prediction_metric_count_checks_passed"]
        or proof["full_reveal_max_abs_delta_log10"] > 1e-5
    ):
        raise ValueError("Independent AIR full-reveal acceptance failed")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for name, frame in (
        ("few_shot_predictions", query),
        ("few_shot_coverage", coverage),
        ("few_shot_unavailable_points", unavailable),
        ("few_shot_endpoint_predictions", endpoints),
    ):
        path = output / (name + ".csv")
        frame.to_csv(path, index=False)
        artifacts[name] = _signature(path, len(frame))
    for key, signature in (
        ("matched_learning_curve", lc_signature),
        ("matched_learning_curve_summary", summary_signature),
    ):
        destination = output / Path(signature["path"]).name
        source = Path(msol["local_paths"][key])
        if source.resolve() != destination.resolve():
            shutil.copyfile(source, destination)
        artifacts[key] = _signature(destination, signature["rows"])
    provenance = {
        "state": "validated_local_data_only_support_integration",
        "publication_id": manifest["publication_id"],
        "remote_publication_registered": False,
        "no_model_inference": True,
        "query_only": True,
        "coverage_basis": "available",
        "diagnostics": diagnostics,
        "snapshot_sha256": snapshot_hash,
        "intake_sha256": intake_hash,
        "scientific_source_sha256": private["snapshot"]["source_sha256"],
        "part_manifest_signatures": [_signature(v) for v in paths],
        "original_accepted_manifests": {"msol": msol, "semi": semi, "fc": fc},
        "frozen_grounding": grounding,
        "transport_normalization": transport,
        "original_scientific_receipts": original_receipts,
        "scientific_failure_categories": semi["availability_diagnostics"],
        "original_AIR_full_reveal_proof": proof,
        "original_AIR_full_reveal_record": proof_record,
        "final_msol_query_unchanged": True,
        "full_reveal_validation": "Original AIR pointwise proof bound transitively to unchanged signed FS query subset; local full-reveal metrics/counts independently compared.",
        "remote_learning_points": msol["artifacts"]["matched_learning_curve_points"],
        "artifacts": artifacts,
    }
    path = output / "support_provenance.json"
    path.write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    return {
        "artifacts": artifacts,
        "provenance": _signature(path),
        "diagnostics": diagnostics,
    }


def measurement_support_reuse_proof(
    old_points,
    new_points,
    old_support,
    new_support,
    old_covariates,
    new_covariates,
    old_contract,
    new_contract,
):
    """Conservative data-only ordinary support/LC reuse, with no inference.

    Contracts must contain signed owners, model_state_hashes, model_settings,
    reveal_sizes, reveal_seeds and descriptor_context_hash. The latter is an AIR
    descriptor-context fingerprint, not a model name or the unchanged source hash.
    Without an unchanged context proof learning shards must execute fresh on AIR.
    Genuine observations are compared exactly after stable sorting; coordinates,
    truths, source/covariates, support and reveal choices are all part of the proof.
    Caller validates the file/receipt signatures before supplying these frames.
    """
    required = {
        "owners",
        "model_state_hashes",
        "model_settings",
        "reveal_sizes",
        "reveal_seeds",
        "descriptor_context_hash",
    }
    if required - set(old_contract) or required - set(new_contract):
        raise ValueError("Incomplete signed support/reveal/model-context contract")
    point_columns = PHYSICAL_KEY + [
        "mf1",
        "mole_fraction_1",
        "mole_fraction_2",
        "logS_true",
        "is_endpoint",
    ]
    support_columns = [
        "solute_smiles",
        "solvent_smiles_1",
        "temperature_K",
        "logS",
    ]
    curve_key = PHYSICAL_KEY[:3]
    for frame in (old_points, new_points):
        if frame.duplicated(PHYSICAL_KEY).any():
            raise ValueError("Duplicate physical keys in support reuse inventory")
    for frame in (old_support, new_support):
        if frame.duplicated(support_columns[:3]).any():
            raise ValueError("Duplicate pure support keys in reuse inventory")
    for frame in (old_covariates, new_covariates):
        if frame.duplicated(curve_key).any():
            raise ValueError("Duplicate source/covariate keys in reuse inventory")

    def same_rows(old, new, solute, columns, key):
        if set(columns) - set(old) or set(columns) - set(new):
            return False
        left = (
            old.loc[old.solute_smiles.eq(solute), columns]
            .sort_values(key)
            .reset_index(drop=True)
        )
        right = (
            new.loc[new.solute_smiles.eq(solute), columns]
            .sort_values(key)
            .reset_index(drop=True)
        )
        return left.equals(right)

    context_keys = required - {"owners"}
    context_equal = all(old_contract[k] == new_contract[k] for k in context_keys)
    context_equal &= bool(old_contract["descriptor_context_hash"])
    covariate_columns = list(old_covariates.columns)
    results = []
    for solute in sorted(set(new_points.solute_smiles)):
        proofs = {
            "point_truth_physical_exact": same_rows(
                old_points, new_points, solute, point_columns, PHYSICAL_KEY
            ),
            "pure_support_exact": same_rows(
                old_support, new_support, solute, support_columns, support_columns[:3]
            ),
            "source_covariates_exact": set(old_covariates) == set(new_covariates)
            and same_rows(
                old_covariates, new_covariates, solute, covariate_columns, curve_key
            ),
            "stable_owner_exact": old_contract["owners"].get(solute)
            == new_contract["owners"].get(solute)
            and solute in new_contract["owners"],
            "model_reveal_descriptor_context_exact": context_equal,
        }
        results.append(
            {"solute_smiles": solute, "reusable": all(proofs.values()), **proofs}
        )
    return pd.DataFrame(results)
