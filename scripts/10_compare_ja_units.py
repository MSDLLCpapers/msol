"""Run in-sample JA coordinate diagnostics on a frozen snapshot.

Outputs numerical CSVs and provenance only. Full fitting needs provisioned compute;
``--limit-systems`` exists solely for an explicitly requested smoke run. All
shards export identical adapter observations/endpoints/exclusions, partition the
sorted eligible system keys, and compute shard-local summaries. Assembly must
recompute the summaries from the combined fits/predictions, never average them.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

from msol.constants import SNAPSHOT_PATH, SOURCES
from msol.paper_workflow.ja_units import (
    ADAPTER_DIFFERENCES,
    FIT_KEY,
    IDENTITY_COLUMNS,
    SOLVER_SETTINGS,
    fit_ja_units_system,
    ja_units_system_metrics,
    prepare_ja_units_snapshot,
    summarize_ja_units,
)
from msol.pipeline import load_fold_frame


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _input_provenance(
    snapshot_path: Path, intake_path: Path, publication_manifest: Path | None
):
    snapshot_hash = _sha256(snapshot_path)
    intake_hash = _sha256(intake_path) if intake_path.is_file() else None
    publication = {}
    if publication_manifest is not None:
        publication = json.loads(publication_manifest.read_text())
        pinned = publication["snapshot"]
        expected_snapshot = pinned.get("sha256", pinned.get("hash"))
        expected_intake = pinned.get("intake_sha256", pinned.get("intake_hash"))
        if expected_snapshot != snapshot_hash:
            raise ValueError("snapshot does not match publication manifest hash")
        if expected_intake != intake_hash or not intake_hash:
            raise ValueError("snapshot intake does not match publication manifest hash")
    return {
        "snapshot": {
            "path": str(snapshot_path),
            "sha256": snapshot_hash,
            "bytes": snapshot_path.stat().st_size,
        },
        "intake": {
            "path": str(intake_path),
            "sha256": intake_hash,
            "bytes": intake_path.stat().st_size if intake_hash else None,
        },
        "publication_id": publication.get("publication_id"),
        "publication_manifest_sha256": _sha256(publication_manifest)
        if publication_manifest
        else None,
    }


def main(
    snapshot_path: Path = SNAPSHOT_PATH,
    output_dir: Path = Path("data/08_reporting/paper_readiness/fraction_comparison"),
    sources: list[str] | None = None,
    limit_systems: int | None = None,
    shard_index: int = 0,
    n_shards: int = 1,
    intake_path: Path | None = None,
    publication_manifest: Path | None = None,
    air_run_id: str | None = None,
) -> dict:
    if n_shards < 1 or not 0 <= shard_index < n_shards:
        raise ValueError("require n_shards>=1 and 0<=shard_index<n_shards")
    if limit_systems is not None and limit_systems < 1:
        raise ValueError("limit_systems must be positive")
    snapshot_path, output_dir = Path(snapshot_path), Path(output_dir)
    intake_path = (
        Path(intake_path)
        if intake_path is not None
        else snapshot_path.with_suffix(".intake.json")
    )
    provenance = _input_provenance(snapshot_path, intake_path, publication_manifest)
    source_list = SOURCES if sources is None else sources
    frame = load_fold_frame(
        snapshot_path=snapshot_path, sources=source_list, keep_fully_dissolved=True
    )
    observations, endpoints, exclusions = prepare_ja_units_snapshot(frame)
    systems = (
        observations.loc[~observations["is_endpoint"], IDENTITY_COLUMNS]
        .drop_duplicates()
        .sort_values(IDENTITY_COLUMNS[1:], kind="stable")
    )
    eligible_count = len(systems)
    if limit_systems is not None:
        systems = systems.iloc[:limit_systems]
    selected = systems.iloc[shard_index::n_shards]
    selected_ids = set(selected["system_id"])
    fit_observations = observations.loc[
        ~observations["is_endpoint"] & observations["system_id"].isin(selected_ids)
    ]
    fits, predictions = fit_ja_units_system(fit_observations, endpoints)
    if len(fits) != 20 * len(selected_ids) or fits.duplicated(FIT_KEY).any():
        raise RuntimeError(
            "JA fit inventory is not twenty unique variants per selected system"
        )
    if (
        len(predictions) != 20 * (len(fit_observations) + 102 * len(selected_ids))
        or predictions.duplicated(FIT_KEY + ["row_id"]).any()
    ):
        raise RuntimeError(
            "JA prediction inventory differs from required observed/endpoint/grid keys"
        )
    system_metrics = ja_units_system_metrics(fits, predictions)
    summary, drift = summarize_ja_units(fits, predictions)
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "observations": observations,
        "endpoints": endpoints,
        "fits": fits,
        "predictions": predictions,
        "system_metrics": system_metrics,
        "fraction_fit_comparison": summary,
        "endpoint_drift": drift,
        "exclusions": exclusions,
    }
    artifacts = {}
    for name, table in tables.items():
        path = output_dir / f"{name}.csv"
        table.to_csv(path, index=False)
        artifacts[name] = {
            "path": str(path),
            "sha256": _sha256(path),
            "rows": len(table),
            "columns": table.columns.tolist(),
        }
    versions = {}
    for name in ("msol", "numpy", "pandas", "scipy", "rdkit", "chemicals"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed-as-distribution"
    module_path = (
        Path(__file__).resolve().parents[1] / "src/msol/paper_workflow/ja_units.py"
    )
    manifest = provenance | {
        "analysis": "in-sample JA fitting diagnostic; not held-out model CV",
        "adapter_differences": ADAPTER_DIFFERENCES,
        "solver_settings": SOLVER_SETTINGS,
        "dependencies": versions,
        "implementation_sha256": {
            "producer": _sha256(Path(__file__)),
            "ja_units": _sha256(module_path),
        },
        "source_bundle_sha256": os.environ.get("MSOL_SOURCE_BUNDLE_SHA256"),
        "air_run_id": air_run_id
        or os.environ.get("AIR_RUN_ID")
        or os.environ.get("DATABRICKS_RUN_ID"),
        "sources": source_list,
        "sharding": {
            "shard_index": shard_index,
            "n_shards": n_shards,
            "key_order": IDENTITY_COLUMNS[1:],
            "assignment": "sorted-key index modulo n_shards",
            "limit_systems": limit_systems,
        },
        "counts": {
            "snapshot_rows_loaded": len(frame),
            "valid_observations": len(observations),
            "eligible_systems_full_snapshot": eligible_count,
            "selected_systems": len(selected),
            "successful_fits": int(fits["solver_success"].sum()),
            "failed_fits": int((~fits["solver_success"]).sum()),
            "excluded_rows": len(exclusions),
        },
        "selected_systems": selected.to_dict("records"),
        "fit_key": FIT_KEY,
        "prediction_key": FIT_KEY + ["row_id"],
        "artifact_scope": {
            "observations": "full adapter",
            "endpoints": "full adapter",
            "exclusions": "full adapter",
            "fits": "shard",
            "predictions": "shard",
            "system_metrics": "shard",
            "fraction_fit_comparison": "shard-local; recompute after assembly",
            "endpoint_drift": "shard-local; recompute after assembly",
        },
        "metric_definitions": {
            "all_binary": "observed exact values and each censored lower bound treated as equality; not unknown true censored RMSE",
            "uncensored_binary": "exact binary observations only; empty subset n=0 and NaN",
            "overshoot": "solver-specific maximum over 100 common physical volume grid points divided by max reconciled measured endpoint",
            "compliance": "binary prediction >= its own observed lower bound; no universal threshold",
            "summary_pairing": "errors use paired finite-success, finite-scored source/solute/system/isotherm systems; overshoot/compliance use paired finite-success systems even when no exact observations; replicate rows are not aggregation units",
            "endpoint_drift": "fitted scalar OLS endpoint absolute and signed percentage changes from reconciled measured anchors, paired successful systems",
        },
        "artifacts": artifacts,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "selected_systems": len(selected),
                "fits": len(fits),
                "failed_fits": manifest["counts"]["failed_fits"],
            }
        )
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-path", type=Path, default=SNAPSHOT_PATH)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/08_reporting/paper_readiness/fraction_comparison"),
    )
    parser.add_argument("--sources", nargs="+", default=None)
    parser.add_argument("--limit-systems", type=int)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1)
    parser.add_argument("--intake-path", type=Path)
    parser.add_argument("--publication-manifest", type=Path)
    parser.add_argument("--air-run-id")
    main(**vars(parser.parse_args()))
