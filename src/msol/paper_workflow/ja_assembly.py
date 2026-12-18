"""Bounded-memory, prediction-verified assembly of the JA diagnostic shards."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from msol.jouyban_acree import ja_logS
from msol.paper_workflow.ja_units import (
    FIT_KEY,
    IDENTITY_COLUMNS,
    PREDICTION_COLUMNS,
    summarize_ja_units,
)
from msol.paper_workflow.provenance import (
    register_artifact,
    save_manifest_json,
    sha256_file,
)

GROUP_COLUMNS = ["system_id", "fraction_type", "endpoint_mode", "loss", "n_j"]
NUMERIC_PREDICTIONS = [
    "mf1",
    "vf1",
    "observed_log10_gpl",
    "predicted_log10_gpl",
    "predicted_mol_per_L",
    "predicted_gpl",
]
METRIC_VALUES = [
    "n_scored",
    "rmse_log",
    "mrd_percent",
    "overshoot",
    "censored_hits",
    "censored_total",
]


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read_output(output):
    path = Path(output["path"])
    _require(
        path.is_file() and sha256_file(path) == output["sha256"],
        f"JA output hash mismatch: {path}",
    )
    return path


def _close(actual, expected, message, atol=1e-8):
    _require(np.allclose(actual, expected, atol=atol, rtol=0, equal_nan=True), message)


def _observation_context(rows, fit):
    rows = rows.sort_values("row_id", kind="stable")
    row_ids = rows.row_id.astype(str).to_numpy()
    _require(
        len(set(row_ids)) == len(row_ids), "Duplicate JA adapter observation row IDs"
    )
    _require(
        len(rows) == int(fit.n_observations),
        "JA fit observation count differs from adapter",
    )
    _require(
        int(rows.is_cens.sum()) == int(fit.n_bounds)
        and int((~rows.is_cens).sum()) == int(fit.n_exact),
        "JA exact/bound fit counts differ from observations",
    )
    system = fit.system_id
    grid_vf = np.linspace(0.01, 0.99, 100)
    first = rows.iloc[0]
    grid_mf = (grid_vf / float(first.vm1_bin)) / (
        grid_vf / float(first.vm1_bin) + (1 - grid_vf) / float(first.vm2_bin)
    )
    ids = np.concatenate(
        (
            [f"{system}:endpoint1"],
            row_ids,
            [f"{system}:endpoint2"],
            [f"{system}:grid{i}" for i in range(100)],
        )
    )
    mf = np.r_[1.0, rows.mf1.to_numpy(float), 0.0, grid_mf]
    vf = np.r_[1.0, rows.vf1.to_numpy(float), 0.0, grid_vf]
    truth = np.r_[
        np.log10(float(fit.p1_measured_gpl)),
        rows.observed_log10_gpl.to_numpy(float),
        np.log10(float(fit.p2_measured_gpl)),
        np.full(100, np.nan),
    ]
    cens = np.r_[
        bool(fit.p1_is_cens),
        rows.is_cens.to_numpy(bool),
        bool(fit.p2_is_cens),
        np.zeros(100, bool),
    ]
    endpoint = np.zeros(len(ids), bool)
    endpoint[[0, len(rows) + 1]] = True
    grid = np.arange(len(ids)) >= len(rows) + 2
    flags = np.where(grid, "grid", np.where(cens, "lower_bound", "exact"))
    _close(
        rows.solute_mw.to_numpy(float),
        float(fit.solute_mw),
        "JA observation molecular-weight mismatch",
    )
    for column in IDENTITY_COLUMNS:
        _require(
            rows[column].eq(getattr(fit, column)).all(),
            f"JA observation identity mismatch: {column}",
        )
    return ids, mf, vf, truth, cens, endpoint, grid, flags


def _prediction_groups(path, chunksize):
    """Yield contiguous fit groups, retaining only one split group across chunks."""
    strings = {
        column: "string"
        for column in [
            *IDENTITY_COLUMNS[:4],
            "fraction_type",
            "endpoint_mode",
            "loss",
            "row_id",
            "flag",
        ]
    }
    pending = None
    # The default CSV parser can shift equality bounds by an ULP.
    # Preserve producer floats for strict censored-hit counts.
    for chunk in pd.read_csv(
        path, chunksize=chunksize, dtype=strings, float_precision="round_trip"
    ):
        _require(
            list(chunk.columns) == PREDICTION_COLUMNS,
            f"JA prediction schema mismatch: {path}",
        )
        if pending is not None:
            chunk = pd.concat([pending, chunk], ignore_index=True)
        changes = np.r_[
            True,
            chunk[GROUP_COLUMNS]
            .iloc[1:]
            .reset_index(drop=True)
            .ne(chunk[GROUP_COLUMNS].iloc[:-1].reset_index(drop=True))
            .any(axis=1)
            .to_numpy(),
        ]
        starts = np.flatnonzero(changes)
        # Object/numeric conversion occurs once per chunk, never per fit.
        identity = chunk[FIT_KEY].to_numpy()
        row_ids = chunk.row_id.to_numpy(dtype=str)
        numeric = chunk[NUMERIC_PREDICTIONS].to_numpy(float)
        boolean = chunk[
            ["is_cens", "is_endpoint", "is_grid", "solver_success"]
        ].to_numpy(bool)
        flags = chunk.flag.to_numpy(dtype=str)
        for start, stop in zip(starts[:-1], starts[1:]):
            yield (
                identity[start:stop],
                row_ids[start:stop],
                numeric[start:stop],
                boolean[start:stop],
                flags[start:stop],
            )
        pending = chunk.iloc[int(starts[-1]) :].copy()
    if pending is not None and not pending.empty:
        yield (
            pending[FIT_KEY].to_numpy(),
            pending.row_id.to_numpy(dtype=str),
            pending[NUMERIC_PREDICTIONS].to_numpy(float),
            pending[["is_cens", "is_endpoint", "is_grid", "solver_success"]].to_numpy(
                bool
            ),
            pending.flag.to_numpy(dtype=str),
        )


def _validate_predictions(
    path, fits, observations, metric_array, hits_array, seen, fit_lookup, chunksize
):
    contexts = observations.groupby("system_id", sort=False).indices
    cached_system, context = None, None
    count = 0
    for identity, row_ids, values, boolean, flags in _prediction_groups(
        path, chunksize
    ):
        key = tuple(identity[0])
        index = fit_lookup.get(key)
        _require(index is not None, f"JA prediction has unknown fit: {key}")
        _require(not seen[index], f"JA prediction fit repeats/noncontiguous: {key}")
        fit = fits.iloc[index]
        _require(
            fit.system_id in contexts,
            f"JA prediction belongs to another system shard: {key}",
        )
        _require(
            all(
                np.all(identity[:, column] == value) for column, value in enumerate(key)
            ),
            f"JA prediction identity changes within fit: {key}",
        )
        if cached_system != fit.system_id:
            context = _observation_context(
                observations.iloc[contexts[fit.system_id]], fit
            )
            cached_system = fit.system_id
        ids, mf, vf, truth, cens, endpoint, grid, expected_flags = context
        # The producer order is an explicit reproducibility invariant: endpoint1,
        # retained replicate rows, endpoint2, grid0..99. Equality catches every
        # missing/extra/duplicate row and guarantees both coordinates use the same rows.
        _require(
            np.array_equal(row_ids, ids),
            f"JA observed/endpoint/grid row inventory differs: {key}",
        )
        _close(values[:, 0], mf, f"JA physical mole coordinates differ: {key}")
        _close(values[:, 1], vf, f"JA physical volume coordinates differ: {key}")
        _close(values[:, 2], truth, f"JA observation truth differs: {key}")
        _require(
            np.array_equal(boolean[:, 0], cens)
            and np.array_equal(boolean[:, 1], endpoint)
            and np.array_equal(boolean[:, 2], grid),
            f"JA censoring/endpoint/grid flags differ: {key}",
        )
        _require(
            np.array_equal(flags, expected_flags), f"JA observation flags differ: {key}"
        )
        success = bool(fit.solver_success)
        _require(np.all(boolean[:, 3] == success), f"JA solver status differs: {key}")
        predicted_log, predicted_molar, predicted_gpl = (
            values[:, 3],
            values[:, 4],
            values[:, 5],
        )
        if success:
            _require(
                np.isfinite(values[:, 3:]).all() and np.all(values[:, 4:] > 0),
                f"JA successful predictions nonfinite/nonpositive: {key}",
            )
            expected_log = ja_logS(
                vf if fit.fraction_type == "volume" else mf,
                float(fit.logS1_gpl),
                float(fit.logS2_gpl),
                float(fit.J0),
                float(fit.J1),
            )
            _close(
                predicted_log,
                expected_log,
                f"JA prediction does not reconstruct fitted parameters: {key}",
            )
            with np.errstate(over="ignore", invalid="ignore"):
                expected_gpl = np.power(10.0, expected_log)
            _require(
                np.allclose(predicted_gpl, expected_gpl, atol=1e-10, rtol=1e-10)
                and np.allclose(
                    predicted_molar,
                    expected_gpl / float(fit.solute_mw),
                    atol=1e-10,
                    rtol=1e-10,
                ),
                f"JA g/L or mol/L conversion differs: {key}",
            )
        else:
            _require(
                pd.notna(fit.solver_status) and pd.notna(fit.solver_message),
                f"JA failed optimizer lacks explicit status: {key}",
            )
            _require(
                np.isnan(values[:, 3:]).all(),
                f"JA failed fit predictions must remain NaN: {key}",
            )
        binary = ~endpoint & ~grid
        bound = binary & cens
        overshoot = (
            float(
                predicted_gpl[grid].max()
                / max(float(fit.p1_measured_gpl), float(fit.p2_measured_gpl))
            )
            if success
            else np.nan
        )
        hits = (
            int(np.count_nonzero(predicted_log[bound] >= truth[bound]))
            if success
            else 0
        )
        hits_array[index] = hits, int(bound.sum())
        for subset, selected in enumerate((binary, binary & ~cens)):
            n = int(selected.sum()) if success else 0
            if n:
                residual = predicted_log[selected] - truth[selected]
                rmse = float(np.sqrt(np.mean(residual**2)))
                with np.errstate(over="ignore", invalid="ignore"):
                    mrd = float(np.mean(np.abs(10.0**residual - 1.0)) * 100.0)
            else:
                rmse = mrd = np.nan
            metric_array[index, subset] = n, rmse, mrd, overshoot
        seen[index] = True
        count += len(row_ids)
    return count


def _metrics_frame(fits, values, hits):
    frame = fits.loc[fits.index.repeat(2), FIT_KEY].reset_index(drop=True)
    frame["scoring_subset"] = np.tile(["all_binary", "uncensored_binary"], len(fits))
    flat = values.reshape(-1, 4)
    frame["n_scored"] = flat[:, 0].astype(np.int64)
    for index, name in enumerate(("rmse_log", "mrd_percent", "overshoot"), start=1):
        frame[name] = flat[:, index]
    frame["censored_hits"] = np.repeat(hits[:, 0], 2)
    frame["censored_total"] = np.repeat(hits[:, 1], 2)
    frame["solver_success"] = np.repeat(fits.solver_success.to_numpy(bool), 2)
    return frame


def _combine_csv(paths, destination):
    """Concatenate original validated CSV bytes without allocating prediction tables."""
    destination = Path(destination)
    temporary = destination.with_suffix(".csv.tmp")
    header = None
    with temporary.open("wb") as target:
        for path in paths:
            with Path(path).open("rb") as source:
                current = source.readline()
                _require(
                    header is None or current == header, "JA shard CSV headers differ"
                )
                if header is None:
                    target.write(current)
                    header = current
                shutil.copyfileobj(source, target, length=1024 * 1024)
    temporary.replace(destination)


def assemble_ja_units_streaming(manifest, *, chunksize=100000):
    """Verify every prediction against fits/observations and stream the complete CSV."""
    jobs = [job for job in manifest["jobs"] if job["stage"] == "ja_units"]
    _require(
        len(jobs) == 5
        and {
            (int(job["parameters"]["shard_index"]), int(job["parameters"]["n_shards"]))
            for job in jobs
        }
        == {(i, 5) for i in range(5)},
        "JA assembly requires all five exact shard jobs",
    )
    jobs.sort(key=lambda job: int(job["parameters"]["shard_index"]))
    reuse = manifest["snapshot"].get("analysis_reuse", {}).get("ja_units")
    expected_source = manifest["snapshot"]["source_sha256"]
    expected_root = manifest["publication_root"]
    expected_publication = manifest["publication_id"]
    if reuse:
        _require(
            reuse["snapshot_sha256"] == manifest["snapshot"]["sha256"]
            and reuse["intake_sha256"] == manifest["snapshot"]["intake_sha256"],
            "Reused JA frozen inputs differ",
        )
        expected_source, expected_root, expected_publication = (
            reuse["source_sha256"],
            reuse["publication_root"],
            reuse["publication_id"],
        )
        _require(
            Path(expected_root).is_absolute()
            and ".." not in Path(expected_root).parts
            and str(Path(expected_root)) == str(expected_root)
            and bool(reuse["implementation_sha256"]),
            "Reused JA provenance map is incomplete",
        )
    scientific = []
    outputs = []
    shared_tables = {}
    for job in jobs:
        _require(
            job.get("status") == "SUCCESS" and job.get("run_id") and job.get("profile"),
            "JA shard is not terminal SUCCESS",
        )
        receipt_path = Path(job["receipt_path"])
        _require(
            sha256_file(receipt_path) == job["receipt_sha256"],
            "JA receipt hash mismatch",
        )
        receipt = json.loads(receipt_path.read_text())
        _require(
            receipt.get("outputs") == job["outputs"]
            and receipt.get("parameters") == job["parameters"]
            and receipt.get("status") == "SUCCESS"
            and receipt.get("stage") == "ja_units",
            "JA receipt provenance mismatch",
        )
        _require(
            receipt["input_sha256"] == manifest["snapshot"]["sha256"]
            and receipt["code_sha256"] == expected_source
            and job["parameters"]["publication_root"] == expected_root,
            "JA receipt input/source/root mismatch",
        )
        by_key = {output["key"]: output for output in job["outputs"]}
        _require(
            len(by_key) == len(job["outputs"])
            and {
                "fits",
                "predictions",
                "observations",
                "endpoints",
                "exclusions",
                "system_metrics",
                "manifest",
            }
            <= by_key.keys(),
            "JA shard required output inventory missing/ambiguous",
        )
        for output in by_key.values():
            _require(
                Path(output["path"]).is_relative_to(Path(expected_root)),
                "JA output is outside its pinned original publication root",
            )
            _read_output(output)
        analysis = json.loads(Path(by_key["manifest"]["path"]).read_text())
        _require(
            analysis["snapshot"]["sha256"] == manifest["snapshot"]["sha256"]
            and analysis["intake"]["sha256"] == manifest["snapshot"]["intake_sha256"]
            and analysis["source_bundle_sha256"] == expected_source
            and analysis["publication_id"] == expected_publication,
            "JA scientific frozen provenance mismatch",
        )
        if reuse:
            _require(
                analysis["implementation_sha256"] == reuse["implementation_sha256"],
                "Reused JA producer/module hashes differ",
            )
        for key in (
            "fits",
            "predictions",
            "observations",
            "endpoints",
            "exclusions",
            "system_metrics",
        ):
            declared = analysis["artifacts"][key]
            _require(
                declared["sha256"] == by_key[key]["sha256"]
                and declared["rows"] == by_key[key]["rows"],
                f"JA scientific manifest disagrees with receipt: {key}",
            )
        scientific.append(analysis)
        tables = {}
        for key in ("fits", "system_metrics"):
            tables[key] = pd.read_csv(by_key[key]["path"], float_precision="round_trip")
            _require(
                len(tables[key]) == by_key[key]["rows"], f"JA row count mismatch: {key}"
            )
        for key in ("observations", "endpoints", "exclusions"):
            # Full adapter exports are identical across shards; compare exact hashes
            # before reading one copy. Producer order is deterministic.
            if key not in shared_tables:
                table = pd.read_csv(by_key[key]["path"], float_precision="round_trip")
                _require(
                    len(table) == by_key[key]["rows"], f"JA row count mismatch: {key}"
                )
                shared_tables[key] = (by_key[key], table)
            else:
                _require(
                    by_key[key]["sha256"] == shared_tables[key][0]["sha256"]
                    and by_key[key]["rows"] == shared_tables[key][0]["rows"],
                    f"JA full adapter differs across shards: {key}",
                )
        outputs.append((job, by_key, tables))
    scientific_fields = (
        "adapter_differences",
        "solver_settings",
        "dependencies",
        "implementation_sha256",
        "snapshot",
        "intake",
        "source_bundle_sha256",
        "publication_id",
        "fit_key",
        "prediction_key",
        "metric_definitions",
    )
    for field in scientific_fields:
        _require(
            field in scientific[0]
            and all(item.get(field) == scientific[0][field] for item in scientific),
            f"JA scientific provenance differs: {field}",
        )
    fits = pd.concat([tables["fits"] for _, _, tables in outputs], ignore_index=True)
    _require(not fits.duplicated(FIT_KEY).any(), "Duplicate JA fit keys")
    _require(
        fits.solver_success.isin([True, False]).all(),
        "Invalid JA solver success status",
    )
    observations = shared_tables["observations"][1]
    observations = observations.loc[~observations.is_endpoint].reset_index(drop=True)
    _require(
        set(observations.system_id) == set(fits.system_id),
        "JA eligible system inventory differs",
    )
    variants = {
        (fraction, mode, loss, n)
        for fraction in ("volume", "mole")
        for mode in ("fixed", "fitted")
        for loss, n in (
            ("ols", 1),
            ("ols", 2),
            ("tobit", 1),
            ("tobit", 2),
            ("hinge", 1),
        )
    }
    endpoints = shared_tables["endpoints"][1]
    endpoint_key = ["source", "solute_smiles", "solvent_smiles", "temperature_K"]
    _require(
        not endpoints.duplicated(endpoint_key).any(),
        "Duplicate JA reconciled endpoints",
    )
    endpoint_lookup = {
        tuple(row[column] for column in endpoint_key): row
        for row in endpoints.to_dict("records")
    }
    for _, group in fits.groupby("system_id", sort=False):
        _require(
            len(group) == 20
            and len(group[IDENTITY_COLUMNS].drop_duplicates()) == 1
            and set(
                map(
                    tuple,
                    group[["fraction_type", "endpoint_mode", "loss", "n_j"]].to_numpy(),
                )
            )
            == variants,
            "Incomplete/inconsistent JA twenty-fit system",
        )
        invariant = [
            *IDENTITY_COLUMNS,
            "solute_mw",
            "p1_measured_gpl",
            "p2_measured_gpl",
            "p1_is_cens",
            "p2_is_cens",
            "n_observations",
            "n_exact",
            "n_bounds",
        ]
        _require(
            len(group[invariant].drop_duplicates()) == 1,
            "JA fit variants disagree on measured system metadata",
        )
        _require(
            np.isfinite(
                group[["solute_mw", "p1_measured_gpl", "p2_measured_gpl"]].to_numpy(
                    float
                )
            ).all()
            and group[["solute_mw", "p1_measured_gpl", "p2_measured_gpl"]]
            .gt(0)
            .all()
            .all(),
            "Invalid JA measured anchor/molecular weight",
        )
        fit = group.iloc[0]
        for side in (1, 2):
            anchor = endpoint_lookup.get(
                (
                    fit.source,
                    fit.solute_smiles,
                    fit[f"solvent_smiles_{side}"],
                    fit.temperature_K,
                )
            )
            _require(
                anchor is not None
                and bool(anchor["is_cens"]) == bool(fit[f"p{side}_is_cens"]),
                "JA reconciled endpoint eligibility/flag differs",
            )
            _close(
                float(fit[f"p{side}_measured_gpl"]),
                float(anchor["pure_gpl"]),
                "JA fitted anchor differs from reconciled measured endpoint",
            )
    lookup = {
        tuple(key): index
        for index, key in enumerate(fits[FIT_KEY].itertuples(index=False, name=None))
    }
    values = np.empty((len(fits), 2, 4), float)
    hits = np.empty((len(fits), 2), np.int64)
    seen = np.zeros(len(fits), bool)
    counts = []
    for job, by_key, tables in outputs:
        ids = set(tables["fits"].system_id)
        declared = scientific[int(job["parameters"]["shard_index"])]["selected_systems"]
        declared_ids = {
            item["system_id"] if isinstance(item, dict) else item for item in declared
        }
        _require(ids == declared_ids, "JA shard selected-system inventory differs")
        before_count = int(seen.sum())
        count = _validate_predictions(
            Path(by_key["predictions"]["path"]),
            fits,
            observations.loc[observations.system_id.isin(ids)].reset_index(drop=True),
            values,
            hits,
            seen,
            lookup,
            chunksize,
        )
        _require(
            count == by_key["predictions"]["rows"],
            "JA prediction receipt row count mismatch",
        )
        _require(
            int(seen.sum()) - before_count == len(tables["fits"]),
            "JA shard prediction fit inventory differs",
        )
        counts.append(count)
    _require(seen.all(), "JA predictions omit fitted variants")
    metrics = _metrics_frame(fits, values, hits)
    supplied = pd.concat(
        [tables["system_metrics"] for _, _, tables in outputs], ignore_index=True
    )
    metric_key = FIT_KEY + ["scoring_subset"]
    _require(
        not supplied.duplicated(metric_key).any(), "Duplicate JA shard system metrics"
    )
    comparable = metrics.merge(
        supplied,
        on=metric_key,
        how="outer",
        indicator=True,
        validate="one_to_one",
        suffixes=("", "_supplied"),
    )
    _require(
        comparable._merge.eq("both").all(), "JA system metric key inventory differs"
    )
    metric_validation = []
    for column in METRIC_VALUES:
        actual = comparable[column].to_numpy(float)
        supplied_values = comparable[column + "_supplied"].to_numpy(float)
        integer = column in {"n_scored", "censored_hits", "censored_total"}
        atol = 0.0 if integer else 1e-8
        rtol = 1e-10 if column in {"mrd_percent", "overshoot"} else 0.0
        accepted = np.isclose(
            actual, supplied_values, atol=atol, rtol=rtol, equal_nan=True
        )
        strict = np.isclose(actual, supplied_values, atol=atol, rtol=0, equal_nan=True)
        finite = np.isfinite(actual) & np.isfinite(supplied_values)
        absolute = np.abs(actual[finite] - supplied_values[finite])
        relative = absolute / np.maximum(
            np.maximum(np.abs(actual[finite]), np.abs(supplied_values[finite])),
            np.finfo(float).tiny,
        )
        diagnostic = {
            "metric": column,
            "atol": atol,
            "rtol": rtol,
            "n_rows": len(actual),
            "n_strict_absolute_mismatches": int((~strict).sum()),
            "n_tolerance_mismatches": int((~accepted).sum()),
            "max_finite_absolute_error": float(absolute.max())
            if len(absolute)
            else 0.0,
            "max_finite_relative_error": float(relative.max())
            if len(relative)
            else 0.0,
        }
        if (~accepted).any():
            index = int(np.flatnonzero(~accepted)[0])
            diagnostic["first_failure"] = {
                **comparable.iloc[index][metric_key].to_dict(),
                "actual": str(actual[index]),
                "supplied": str(supplied_values[index]),
            }
        metric_validation.append(diagnostic)
        if (~strict).any():
            print(json.dumps(diagnostic, default=str), flush=True)
        _require(
            accepted.all(),
            f"JA prediction-derived metric mismatch: {column}; {diagnostic}",
        )
    _require(
        comparable.solver_success.eq(comparable.solver_success_supplied).all(),
        "JA system metric solver status differs",
    )
    summary, drift = summarize_ja_units(fits, metrics=metrics)
    directory = Path(manifest["publication_root"]) / "fraction_comparison/combined"
    directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "fits": fits,
        "system_metrics": metrics,
        "fraction_fit_comparison": summary,
        "endpoint_drift": drift,
    }
    counts_by_key = {}
    columns_by_key = {}
    for key, table in tables.items():
        table.to_csv(directory / f"{key}.csv", index=False)
        counts_by_key[key], columns_by_key[key] = len(table), list(table.columns)
    for key, (output, table) in shared_tables.items():
        shutil.copyfile(output["path"], directory / f"{key}.csv")
        counts_by_key[key], columns_by_key[key] = len(table), list(table.columns)
    _combine_csv(
        [by_key["predictions"]["path"] for _, by_key, _ in outputs],
        directory / "predictions.csv",
    )
    counts_by_key["predictions"] = sum(counts)
    columns_by_key["predictions"] = PREDICTION_COLUMNS
    combined = {field: scientific[0][field] for field in scientific_fields}
    combined.update(
        {
            "sharding": {"assembled": True, "n_shards": 5},
            "artifact_scope": "complete publication",
            "counts": counts_by_key,
            "selected_systems": sorted(fits.system_id.unique()),
            "shard_manifests": scientific,
            "assembly_provenance": {
                "implementation_sha256": sha256_file(__file__),
                "validation": "every observation/endpoint/grid row, physical coordinates, truth, reconstructed parameters, status, units and prediction-derived system metrics",
                "chunksize": chunksize,
                "metric_validation": metric_validation,
            },
            "artifacts": {
                key: {
                    "path": f"{key}.csv",
                    "sha256": sha256_file(directory / f"{key}.csv"),
                    "rows": count,
                    "columns": columns_by_key[key],
                }
                for key, count in counts_by_key.items()
            },
        }
    )
    combined["assembly_provenance"].update(
        {
            "publication_id": manifest["publication_id"],
            "source_bundle_sha256": manifest["snapshot"]["source_sha256"],
            "raw_fit_implementation_sha256": scientific[0]["implementation_sha256"],
            "summary_module_sha256": sha256_file(
                Path(__file__).with_name("ja_units.py")
            ),
            "analysis_reuse": reuse,
            "metric_formula_contract": "unchanged ja_units_system_metrics formulas independently recomputed from every prediction; summarize_ja_units metrics keyword changes transport only",
            "runs": [
                {
                    "run_id": job["run_id"],
                    "profile": job["profile"],
                    "status": job["status"],
                    "receipt_sha256": job["receipt_sha256"],
                }
                for job in jobs
            ],
        }
    )
    save_manifest_json(directory / "manifest.json", combined)
    register_artifact(manifest, "fraction_analysis_dir", directory, stage="ja_units")
    return manifest
