"""Produce fresh Fusion-Cycle physical predictions and strict endpoint ablations.

JA curves retain their active-volume coordinate ``f1``; inference uses the measured
physical mole coordinate ``mf1`` at each isotherm temperature. Local runs instantiate
separate true-mixture and pure-solvent ensembles. The job-local cache records linear
mol/L once per exact physical key, never merges historical predictions, and rejects
invalid predictions or inconsistent rounded-six collisions. Sorted exact mixture
keys and pure triples are sharded independently by index modulo ``n_shards``.

Publication mode stages SHA-pinned inputs before reading data and requires fresh
local inference. ``--endpoints-only`` instead strictly consumes the fresh exported
cache to rescore requested persisted MSol folds, verifying manifest provenance.
The ablation uses above-pure training filtering (0.05), train-only median endpoint
calibration, and freshly computed J features; absent folds or endpoints are errors.
Full local runs batch varied-temperature pure triples and physical mixture keys;
instance-local model/trainer and upstream QSPR memoization retain the ensemble and
thermodynamic equations. ``--smoke-query-limit`` writes isolated smoke artifacts;
``--smoke-compare-scalar`` compares them with untouched upstream singleton calls.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from msol.constants import (
    ANCHOR_HI,
    ANCHOR_LO,
    CV_N_FOLDS,
    CV_SEEDS,
    ENDPOINT_COLUMNS_SRC,
    FUSION_CYCLE_CACHE,
    FUSION_CYCLE_URL,
    LN_GAMMA_CACHE_PATH,
    MODEL_OUTPUT_DIR,
    MSOL_CV_MODELS_DIR,
    SOLUTE_COLUMN,
    SOLVENT_COLUMNS,
    SOLVENT_SYSTEM_COLUMN,
    TEMPERATURE,
    TEMPERATURE_COLUMN,
)
from msol.constants import (
    MOLE_FRACTION_COLUMNS_LIST as MOLE_FRACTION_COLUMNS,
)
from msol.jouyban_acree import curve_solvents, temperature_bin
from msol.models import FusionCycle, MSol
from msol.pipeline import (
    apply_endpoint_calibration,
    filter_above_pure,
    filter_anchored,
    fit_curve_table,
    fit_endpoint_offset,
    load_binary_fold_with_endpoints,
    pooled_records,
    populate_endpoints,
    test_only_solute_set,
    zero_shot_cv_folds,
)

load_dotenv()
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

OUTPUT_PATH = MODEL_OUTPUT_DIR / "fusion_cycle_cv_predictions.csv"
MSOL_FC_PATH = MODEL_OUTPUT_DIR / "msol_fc_endpoint_cv_predictions.csv"
MSOL_FC_SERIES_NAME = "MSol (FC endpoints)"


def _physical_key(row):
    solute = str(row[SOLUTE_COLUMN])
    first = str(row[SOLVENT_COLUMNS[0]])
    second = "" if pd.isna(row[SOLVENT_COLUMNS[1]]) else str(row[SOLVENT_COLUMNS[1]])
    fraction = round(float(row[MOLE_FRACTION_COLUMNS[0]]), 12)
    temperature = float(row[TEMPERATURE_COLUMN])
    if fraction == 1.0:
        return solute, first, "", 1.0, temperature
    if fraction == 0.0:
        return solute, second, "", 1.0, temperature
    return solute, first, second, fraction, temperature


def _positive(value, key):
    if not np.isfinite(value) or value <= 0:
        raise RuntimeError(
            f"Invalid Fusion-Cycle concentration for exact key {key!r}: {value}"
        )
    return float(value)


def _write_fresh_cache(values, path):
    records = []
    for key, value in sorted(values.items()):
        _positive(value, key)
        records.append(
            dict(
                zip(
                    [
                        SOLUTE_COLUMN,
                        *SOLVENT_COLUMNS,
                        MOLE_FRACTION_COLUMNS[0],
                        TEMPERATURE_COLUMN,
                        "concentration_mol_per_L",
                    ],
                    (*key, value),
                )
            )
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        records,
        columns=[
            SOLUTE_COLUMN,
            *SOLVENT_COLUMNS,
            MOLE_FRACTION_COLUMNS[0],
            TEMPERATURE_COLUMN,
            "concentration_mol_per_L",
        ],
    )
    # Preserve complete finite inference even if the derived cache rejects collisions.
    frame.to_csv(path.with_name("fusion_cycle_raw_exact_predictions.csv"), index=False)
    rounded = {}
    for key, value in sorted(values.items()):
        compact = (*key[:3], round(key[3], 6), key[4])
        if compact in rounded and not np.isclose(
            rounded[compact], value, rtol=1e-10, atol=0
        ):
            raise RuntimeError(f"Inconsistent rounded-six cache collision: {key!r}")
        rounded[compact] = value
    frame.to_csv(path, index=False)


def main(
    limit=None,
    anchor_filter=False,
    anchor_lo=ANCHOR_LO,
    anchor_hi=ANCHOR_HI,
    skip_msol_fc_endpoints=False,
    cache_only=False,
    backend="local",
    repo_path=None,
    output_dir=MODEL_OUTPUT_DIR,
    cache_export_path=None,
    publication_manifest=None,
    models_dir=MSOL_CV_MODELS_DIR,
    seeds=CV_SEEDS,
    folds=None,
    cache_path=FUSION_CYCLE_CACHE,
    msol_fc_output_path=None,
    endpoints_only=False,
    shard_index=0,
    n_shards=1,
    smoke_query_limit=None,
    smoke_compare_scalar=False,
):
    from msol.paper_workflow.provenance import (
        load_manifest,
        object_hash,
        save_manifest_json,
        sha256_file,
    )
    from msol.paper_workflow.staging import stage_publication_inputs

    manifest = None
    if publication_manifest:
        stage_publication_inputs(publication_manifest)
        manifest = load_manifest(publication_manifest)
        if cache_only or backend != "local" or limit is not None or anchor_filter:
            raise ValueError(
                "Publication predictions require complete fresh local inference without anchor filtering."
            )
    if n_shards < 1 or not 0 <= shard_index < n_shards:
        raise ValueError("Require 0 <= shard-index < n-shards.")
    if smoke_query_limit is not None:
        if smoke_query_limit < 1 or backend != "local" or cache_only or endpoints_only:
            raise ValueError(
                "Smoke inference requires a positive limit and fresh local backend."
            )
        if not skip_msol_fc_endpoints or cache_export_path is not None:
            raise ValueError(
                "Smoke runs require --skip-msol-fc-endpoints and use an isolated smoke cache."
            )
    elif smoke_compare_scalar:
        raise ValueError("--smoke-compare-scalar requires --smoke-query-limit.")
    output_dir = Path(output_dir)
    if smoke_query_limit is not None:
        output_dir /= "smoke"
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_name = (
        "fusion_cycle_smoke_cache.csv"
        if smoke_query_limit
        else "fusion_cycle_predictions.csv"
    )
    export_path = Path(cache_export_path or output_dir / cache_name)
    ablation_path = Path(msol_fc_output_path or output_dir / MSOL_FC_PATH.name)
    if endpoints_only:
        build_msol_fc_endpoint_predictions(
            models_dir, seeds, folds, cache_path, ablation_path, publication_manifest
        )
        return
    binary, measured = load_binary_fold_with_endpoints()
    clean = fit_curve_table(binary, pure_endpoints=measured)
    if limit is not None:
        clean = clean.head(limit).reset_index(drop=True)
    if anchor_filter:
        clean = filter_anchored(clean, anchor_lo, anchor_hi)
    if clean.empty:
        raise RuntimeError("No clean curves to predict.")
    rows = []
    triples = set(measured)
    for _, curve in clean.iterrows():
        first, second = curve_solvents(curve[SOLVENT_SYSTEM_COLUMN])
        temperature = float(curve[TEMPERATURE_COLUMN])
        triples.update(
            (curve[SOLUTE_COLUMN], solvent, temperature) for solvent in (first, second)
        )
        if "mf1" not in curve:
            raise RuntimeError(
                "Curve is missing physical mole-fraction provenance (mf1)."
            )
        for active, physical, truth in zip(curve.f1, curve.mf1, curve.logS):
            rows.append(
                {
                    SOLUTE_COLUMN: curve[SOLUTE_COLUMN],
                    SOLVENT_COLUMNS[0]: first,
                    SOLVENT_COLUMNS[1]: second,
                    MOLE_FRACTION_COLUMNS[0]: float(physical),
                    MOLE_FRACTION_COLUMNS[1]: 1 - float(physical),
                    TEMPERATURE_COLUMN: temperature,
                    "f1": float(active),
                    "mf1": float(physical),
                    "logS_true": float(truth),
                    SOLVENT_SYSTEM_COLUMN: curve[SOLVENT_SYSTEM_COLUMN],
                }
            )
    if manifest:
        examples_path = manifest["snapshot"]["inputs"]["example_curves"][
            "repo_relative"
        ]
        if examples_path:
            for example in pd.read_csv(examples_path).itertuples():
                triples.update(
                    (example.solute_smiles, solvent, float(example.temperature_K))
                    for solvent in (example.solvent_smiles_1, example.solvent_smiles_2)
                )
    unique = {_physical_key(row): row for row in rows}
    if manifest:
        from msol.constants import FRACTION_TYPE
        from msol.paper_workflow.evaluation import active_to_mole_fractions

        examples = pd.read_csv(
            manifest["snapshot"]["inputs"]["example_curves"]["repo_relative"]
        )
        example_points = pd.read_csv(
            manifest["snapshot"]["inputs"]["example_points"]["repo_relative"]
        )
        for i, example in examples.iterrows():
            fractions = np.unique(
                np.r_[
                    np.linspace(0, 1, 51),
                    example_points.loc[example_points.curve_index.eq(i), "f1"],
                ]
            )
            frame = pd.DataFrame(
                {
                    SOLUTE_COLUMN: example[SOLUTE_COLUMN],
                    SOLVENT_COLUMNS[0]: example[SOLVENT_COLUMNS[0]],
                    SOLVENT_COLUMNS[1]: example[SOLVENT_COLUMNS[1]],
                    TEMPERATURE_COLUMN: float(example[TEMPERATURE_COLUMN]),
                    "f1": fractions,
                }
            )
            frame = active_to_mole_fractions(frame, FRACTION_TYPE)
            for _, point in frame.iterrows():
                if 0 < point["f1"] < 1:
                    unique[_physical_key(point)] = point.to_dict()
        for _, point in pd.read_csv(
            manifest["snapshot"]["inputs"]["fc_queries"]["repo_relative"]
        ).iterrows():
            unique[_physical_key(point)] = point.to_dict()
        pure_universe = pd.read_csv(
            manifest["snapshot"]["inputs"]["fc_pure_queries"]["repo_relative"],
            keep_default_na=False,
        )
        triples.update(
            (
                row[SOLUTE_COLUMN],
                row[SOLVENT_COLUMNS[0]],
                float(row[TEMPERATURE_COLUMN]),
            )
            for _, row in pure_universe.iterrows()
        )
    # Physical endpoint rows always use the dedicated pure-solvent ensemble.
    for key in list(unique):
        if key[2] == "" and key[3] == 1.0:
            triples.add((key[0], key[1], key[4]))
            del unique[key]
    query_keys = [
        key for i, key in enumerate(sorted(unique)) if i % n_shards == shard_index
    ]
    pure_keys = [
        key for i, key in enumerate(sorted(triples)) if i % n_shards == shard_index
    ]
    universe_counts = {"mixture": len(query_keys), "pure": len(pure_keys)}
    if smoke_query_limit is not None:
        # Spread across the sorted shard rather than silently truncating a full run.
        def subset(keys):
            indices = np.linspace(
                0, len(keys) - 1, min(smoke_query_limit, len(keys)), dtype=int
            )
            return [keys[i] for i in indices]

        query_keys, pure_keys = subset(query_keys), subset(pure_keys)
        logger.warning(
            "Explicit smoke subset: mixture=%d pure=%d of %s",
            len(query_keys),
            len(pure_keys),
            universe_counts,
        )
    logger.info(
        "Predicting physical mixture=%d and pure triples=%d (shard %d/%d)",
        len(query_keys),
        len(pure_keys),
        shard_index,
        n_shards,
    )
    mixture = pure = None
    values = {}
    if cache_only:
        cache_frame = pd.read_csv(cache_path, keep_default_na=False)
        lookup = {}
        for _, row in cache_frame.iterrows():
            key = _physical_key(row)
            value = _positive(float(row["concentration_mol_per_L"]), key)
            if key in lookup and not np.isclose(lookup[key], value, rtol=1e-10, atol=0):
                raise RuntimeError(f"Inconsistent exact cache key {key!r}")
            lookup[key] = value
        for key in query_keys + [(s, v, "", 1.0, float(t)) for s, v, t in pure_keys]:
            values[key] = _positive(lookup.get(key, np.nan), key)
    else:
        mixture = FusionCycle(
            backend=backend,
            url=FUSION_CYCLE_URL,
            mixture_strategy="mixture",
            cache_path=None,
            ln_gamma_cache_path=None if manifest is not None else LN_GAMMA_CACHE_PATH,
            repo_path=repo_path,
        )
        pure = FusionCycle(
            backend=backend,
            url=FUSION_CYCLE_URL,
            cache_path=None,
            repo_path=repo_path,
            ln_gamma_cache_path=None if manifest is not None else LN_GAMMA_CACHE_PATH,
        )
        if query_keys:
            predictions = mixture.predict(
                pd.DataFrame(
                    [
                        {
                            **unique[key],
                            MOLE_FRACTION_COLUMNS[0]: key[3],
                            MOLE_FRACTION_COLUMNS[1]: 1.0 - key[3],
                        }
                        for key in query_keys
                    ]
                )
            )
            if len(predictions) != len(query_keys):
                raise RuntimeError("Fusion-Cycle mixture output length mismatch.")
            values.update(
                (key, _positive(value, key))
                for key, value in zip(query_keys, predictions)
            )
        endpoint_logs = pure.predict_endpoint_triples(pure_keys)
        for s, v, t in pure_keys:
            key = (s, v, "", 1.0, float(t))
            log_value = endpoint_logs.get((s, v, t), np.nan)
            if not np.isfinite(log_value) or log_value > np.log10(np.finfo(float).max):
                raise RuntimeError(
                    f"Invalid Fusion-Cycle endpoint log prediction for exact key {key!r}: {log_value}"
                )
            values[key] = _positive(float(np.power(10.0, log_value)), key)
    expected_keys = query_keys + [(s, v, "", 1.0, float(t)) for s, v, t in pure_keys]
    if set(values) != set(expected_keys):
        raise RuntimeError(
            "Fusion-Cycle did not produce the exact required physical query universe."
        )
    smoke_comparison = []
    if smoke_compare_scalar:
        reference = FusionCycle(
            backend="local",
            repo_path=repo_path,
            ln_gamma_cache_path=None,
            cache_local_models=False,
        )
        for key in query_keys:
            original = float(reference.predict(pd.DataFrame([unique[key]]))[0])
            smoke_comparison.append((key, np.log10(_positive(original, key))))
        for s, v, t in pure_keys:
            original = reference.predict_endpoints([(s, v)], t)[(s, v)]
            smoke_comparison.append(((s, v, "", 1.0, float(t)), original))
        comparison_rows = []
        for key, original in smoke_comparison:
            optimized = np.log10(values[key])
            comparison_rows.append(
                {
                    "physical_key": repr(key),
                    "logS_upstream_singleton": original,
                    "logS_batched": optimized,
                    "absolute_delta": abs(original - optimized),
                }
            )
        pd.DataFrame(comparison_rows).to_csv(
            output_dir / "upstream_equivalence.csv", index=False
        )
        if any(
            not np.isclose(
                row["logS_upstream_singleton"], row["logS_batched"], atol=1e-5, rtol=0
            )
            for row in comparison_rows
        ):
            raise RuntimeError(
                "Batched Fusion-Cycle differs from upstream singleton inference beyond 1e-5 log10."
            )
    _write_fresh_cache(values, export_path)
    provenance_rows = [
        {
            **unique[key],
            "original_mole_fraction_1": unique[key][MOLE_FRACTION_COLUMNS[0]],
            MOLE_FRACTION_COLUMNS[0]: key[3],
            MOLE_FRACTION_COLUMNS[1]: 1.0 - key[3],
            "query_kind": "mixture",
        }
        for key in query_keys
    ] + [
        {
            SOLUTE_COLUMN: s,
            SOLVENT_COLUMNS[0]: v,
            SOLVENT_COLUMNS[1]: "",
            MOLE_FRACTION_COLUMNS[0]: 1.0,
            MOLE_FRACTION_COLUMNS[1]: 0.0,
            TEMPERATURE_COLUMN: float(t),
            "f1": 1.0,
            "mf1": 1.0,
            "query_kind": "pure",
        }
        for s, v, t in pure_keys
    ]
    pd.DataFrame(provenance_rows).to_csv(
        output_dir / "fusion_cycle_query_provenance.csv", index=False
    )
    records = []
    for row in rows:
        key = _physical_key(row)
        if key in values:
            records.append(
                {
                    **row,
                    "logS_pred": np.log10(values[key]),
                    "measurement_type": "binary",
                    "series": "Fusion Cycle",
                }
            )
    for s, v, t in pure_keys:
        if (s, v, t) in measured:
            records.append(
                {
                    SOLUTE_COLUMN: s,
                    SOLVENT_SYSTEM_COLUMN: v,
                    TEMPERATURE_COLUMN: float(t),
                    "f1": 1.0,
                    "mf1": 1.0,
                    SOLVENT_COLUMNS[0]: v,
                    SOLVENT_COLUMNS[1]: "",
                    MOLE_FRACTION_COLUMNS[0]: 1.0,
                    MOLE_FRACTION_COLUMNS[1]: 0.0,
                    "logS_true": float(measured[(s, v, t)]),
                    "logS_pred": np.log10(values[(s, v, "", 1.0, float(t))]),
                    "measurement_type": "pure",
                    "series": "Fusion Cycle",
                }
            )
    prediction_path = output_dir / (
        "fusion_cycle_smoke_predictions.csv" if smoke_query_limit else OUTPUT_PATH.name
    )
    pd.DataFrame(records).to_csv(prediction_path, index=False)
    save_manifest_json(
        output_dir / "fusion_cycle_execution.json",
        {
            "publication_id": manifest["publication_id"] if manifest else None,
            "snapshot_sha256": manifest["snapshot"]["sha256"] if manifest else None,
            "intake_sha256": manifest["snapshot"]["intake_sha256"]
            if manifest
            else None,
            "code_source_sha256": manifest["snapshot"]["source_sha256"]
            if manifest
            else None,
            "input_query_hashes": {
                name: entry["sha256"]
                for name, entry in manifest["snapshot"]["inputs"].items()
                if name in ("fc_queries", "fc_pure_queries")
            }
            if manifest
            else {},
            "backend": backend,
            "cache_only": cache_only,
            "shard_index": shard_index,
            "n_shards": n_shards,
            "shard_universe_counts": universe_counts,
            "generated_counts": {"mixture": len(query_keys), "pure": len(pure_keys)},
            "physical_query_keys_sha256": object_hash(expected_keys),
            "all_required_finite": True,
            "smoke_query_limit": smoke_query_limit,
            "publication_complete": bool(manifest) and smoke_query_limit is None,
            "upstream_singleton_comparison": {
                "executed": smoke_compare_scalar,
                "n_queries": len(smoke_comparison),
                "atol_log10": 1e-5,
                "rtol": 0,
            },
            "runtime": {
                "mixture": mixture.local_runtime_provenance(),
                "pure": pure.local_runtime_provenance(),
            }
            if backend == "local" and not cache_only
            else {},
            "output_hashes": {
                str(path): sha256_file(path)
                for path in (
                    prediction_path,
                    export_path,
                    output_dir / "fusion_cycle_query_provenance.csv",
                )
            },
        },
    )
    if not skip_msol_fc_endpoints:
        if n_shards != 1:
            raise ValueError(
                "Sharded inference requires --skip-msol-fc-endpoints; run ablation on the merged fresh cache."
            )
        build_msol_fc_endpoint_predictions(
            models_dir, seeds, folds, export_path, ablation_path, publication_manifest
        )


class CachedFusionCycleEndpoints:
    """Strict reader of the newly exported physical pure-solvent cache."""

    backend = "http"

    def __init__(self, cache_path=FUSION_CYCLE_CACHE):
        df = pd.read_csv(cache_path)
        pure = df[
            (df["mole_fraction_1"] == 1.0)
            & (df["solvent_smiles_2"].isna() | (df["solvent_smiles_2"] == ""))
        ]
        self._lookup = {}
        for _, row in pure.iterrows():
            key = (
                row[SOLUTE_COLUMN],
                row[SOLVENT_COLUMNS[0]],
                float(row[TEMPERATURE_COLUMN]),
            )
            value = np.log10(_positive(float(row["concentration_mol_per_L"]), key))
            if key in self._lookup and not np.isclose(
                self._lookup[key], value, rtol=1e-10, atol=0
            ):
                raise RuntimeError(f"Inconsistent pure cache key {key!r}")
            self._lookup[key] = value
        logger.info(
            "Loaded %d cached pure-solvent Fusion-Cycle endpoints from %s.",
            len(self._lookup),
            cache_path,
        )

    def predict_endpoints_http(
        self, pairs: list[tuple[str, str]], temperature: float
    ) -> dict[tuple[str, str], float]:
        t = float(temperature)
        out = {}
        for solute, solvent in dict.fromkeys(pairs):
            v = self._lookup.get((solute, solvent, t))
            if v is None:
                raise RuntimeError(
                    f"Missing fresh FC pure endpoint exact key {(solute, solvent, t)!r}"
                )
            out[(solute, solvent)] = v
        return out


def _pure_fc_records(
    test_table: pd.DataFrame,
    measured: dict,
    fc: CachedFusionCycleEndpoints,
    seed: int,
    fold: int,
) -> list[dict]:
    """Pure-solvent rows: cached FC endpoint prediction vs the measured value."""
    test_solutes = set(test_table[SOLUTE_COLUMN].unique())
    has_temp = TEMPERATURE_COLUMN in test_table.columns
    triples = set()
    for _, row in test_table.iterrows():
        first, second = curve_solvents(row[SOLVENT_SYSTEM_COLUMN])
        tbin = float(
            temperature_bin(
                np.array([row[TEMPERATURE_COLUMN] if has_temp else TEMPERATURE])
            )[0]
        )
        triples.add((row[SOLUTE_COLUMN], first, tbin))
        triples.add((row[SOLUTE_COLUMN], second, tbin))

    by_tbin: dict[float, list[tuple[str, str]]] = {}
    for solute, solvent, tbin in triples:
        if solute not in test_solutes:
            continue
        by_tbin.setdefault(tbin, []).append((solute, solvent))

    records = []
    for tbin, pairs in by_tbin.items():
        preds = fc.predict_endpoints_http(pairs, tbin)
        for (solute, solvent), logS_pred in preds.items():
            logS_true = measured.get((solute, solvent, tbin))
            if logS_true is None or not np.isfinite(logS_pred):
                continue
            records.append(
                {
                    "seed": seed,
                    "fold": fold,
                    "dataset": "test",
                    "compound_id": np.nan,
                    "solute_smiles": solute,
                    "solvent_system": solvent,
                    "temperature_K": float(tbin),
                    "f1": 1.0,
                    "mf1": 1.0,
                    "logS_true": float(logS_true),
                    "logS_pred": float(logS_pred),
                    "measurement_type": "pure",
                    "series": MSOL_FC_SERIES_NAME,
                }
            )
    return records


def build_msol_fc_endpoint_predictions(
    models_dir=MSOL_CV_MODELS_DIR,
    seeds=CV_SEEDS,
    folds=None,
    cache_path=FUSION_CYCLE_CACHE,
    output_path=MSOL_FC_PATH,
    publication_manifest=None,
) -> pd.DataFrame:
    """Strictly rescore requested leakage-safe J-models using fresh FC endpoints."""
    from msol.paper_workflow.provenance import (
        load_manifest,
        resolve_model,
        verify_model_provenance,
    )
    from msol.paper_workflow.staging import stage_publication_inputs

    manifest = None
    if publication_manifest:
        stage_publication_inputs(publication_manifest)
        manifest = load_manifest(publication_manifest)
    binary, measured = load_binary_fold_with_endpoints()
    clean = fit_curve_table(binary, degree=1, pure_endpoints=measured)
    test_only_solutes = test_only_solute_set(binary)
    fc = CachedFusionCycleEndpoints(cache_path)
    requested = {
        (int(seed), int(fold))
        for seed in seeds
        for fold in (range(CV_N_FOLDS) if folds is None else folds)
    }
    seen = set()
    pooled = []
    for seed, fold, train_idx, test_idx in zero_shot_cv_folds(
        clean, seeds, CV_N_FOLDS, test_only_solutes=test_only_solutes
    ):
        if (seed, fold) not in requested:
            continue
        seen.add((seed, fold))
        model_dir = (
            Path(resolve_model(manifest, "msol", seed, fold))
            if manifest
            else Path(models_dir) / f"seed{seed}_fold{fold}"
        )
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Requested MSol fold missing: {model_dir}")
        if manifest:
            verify_model_provenance(manifest, "msol", seed, fold, model_dir)

        train_table = clean.iloc[train_idx].reset_index(drop=True)
        test_table = clean.iloc[test_idx].reset_index(drop=True)
        train_table = filter_above_pure(train_table, 0.05)

        test_table = populate_endpoints(
            test_table,
            "fusion_cycle",
            measured=measured,
            fc=fc,
            endpoint_columns=ENDPOINT_COLUMNS_SRC,
        )
        offset = fit_endpoint_offset(train_table, fc, measured)
        test_table = apply_endpoint_calibration(test_table, "median", offset)
        if not np.isfinite(
            test_table[list(ENDPOINT_COLUMNS_SRC)].to_numpy(dtype=float)
        ).all():
            raise RuntimeError(f"Missing FC endpoints for seed={seed}, fold={fold}")

        model = MSol.load(model_dir)
        X_test = model.featurize(test_table, fit=False)
        J0, J1 = model.predict_j(X_test)
        J2 = model.predict_j2(X_test)
        rows = pooled_records(test_table, J0, J1, "test", model, J2=J2)
        expected = sum(len(row.f1) for row in test_table.itertuples())
        if len(rows) != expected or any(not np.isfinite(r["logS_pred"]) for r in rows):
            raise RuntimeError(
                f"Incomplete FC endpoint ablation for seed={seed}, fold={fold}"
            )
        physical = [float(x) for row in test_table.itertuples() for x in row.mf1]
        for record, mf1 in zip(rows, physical):
            record["mf1"] = mf1
        for r in rows:
            r["seed"] = seed
            r["fold"] = fold
            r["series"] = MSOL_FC_SERIES_NAME
        pooled += rows
        pooled += _pure_fc_records(test_table, measured, fc, seed, fold)
        logger.info(
            "seed=%d fold=%d: %d test curves, %d binary points scored (FC endpoints).",
            seed,
            fold,
            len(test_table),
            len(rows),
        )

    if seen != requested:
        raise RuntimeError(f"Requested folds unavailable: {sorted(requested - seen)}")
    result = pd.DataFrame(pooled)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap the number of curves predicted (quick smoke test).",
    )
    parser.add_argument(
        "--backend",
        choices=("http", "local"),
        default="local",
        help=(
            "Fusion-Cycle execution backend. local imports a checkout and runs the "
            "binary-mixture model directly; it does not use the HTTP CSV cache."
        ),
    )
    parser.add_argument(
        "--repo-path",
        default=None,
        help=(
            "Fusion-Cycle checkout for --backend local. Defaults to FUSION_CYCLE_REPO "
            "then the project default."
        ),
    )
    parser.add_argument(
        "--anchor-filter",
        dest="anchor_filter",
        action="store_true",
        default=False,
        help="Drop curves not anchored near both pure solvents.",
    )
    parser.add_argument(
        "--no-anchor-filter",
        dest="anchor_filter",
        action="store_false",
        help="Keep all curves regardless of composition span.",
    )
    parser.add_argument(
        "--anchor-lo",
        type=float,
        default=ANCHOR_LO,
        help="Anchoring filter: require min f1 <= this near pure solvent 2.",
    )
    parser.add_argument(
        "--anchor-hi",
        type=float,
        default=ANCHOR_HI,
        help="Anchoring filter: require max f1 >= this near pure solvent 1.",
    )
    parser.add_argument(
        "--cache-only",
        action="store_true",
        default=False,
        help="Use cached Fusion-Cycle predictions only, without querying the live server.",
    )
    parser.add_argument(
        "--skip-msol-fc-endpoints",
        action="store_true",
        default=False,
        help="Skip the strict MSol-with-FC-endpoints stage.",
    )
    parser.add_argument("--output-dir", type=Path, default=MODEL_OUTPUT_DIR)
    parser.add_argument("--cache-export-path", type=Path)
    parser.add_argument("--publication-manifest", type=Path)
    parser.add_argument("--models-dir", type=Path, default=MSOL_CV_MODELS_DIR)
    parser.add_argument("--seeds", type=int, nargs="+", default=CV_SEEDS)
    parser.add_argument("--folds", type=int, nargs="+")
    parser.add_argument("--cache-path", type=Path, default=FUSION_CYCLE_CACHE)
    parser.add_argument("--msol-fc-output-path", type=Path)
    parser.add_argument("--endpoints-only", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1)
    parser.add_argument(
        "--smoke-query-limit",
        type=int,
        help="Explicit AIR-only smoke subset per query kind; writes output-dir/smoke, never publication CSVs.",
    )
    parser.add_argument(
        "--smoke-compare-scalar",
        action="store_true",
        help="With --smoke-query-limit, require original upstream singleton equivalence at 1e-5 log10 (rtol=0).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(**vars(args))
