"""Publication-only physical matching, cohort provenance and scoring contracts."""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from msol.jouyban_acree import temperature_bin
from msol.metrics import compute_metrics, mean_ci, per_isotherm_synergy_labels
from msol.pipeline import test_only_solute_set
from msol.utils import add_fractions, get_mw

PHYSICAL_KEY = ["solute_smiles", "solvent_system", "temperature_K", "f1"]
COUNT_KEYS = [
    "n_points",
    "n_labeled_curves",
    "n_isotherms",
    "n_missing_temperature_points",
]
METRICS = [
    "spearman",
    "spearman_per_solute",
    "pearson_per_solute",
    "rmse_log",
    "rmse_g_l",
    "synergy_balanced_accuracy",
]


def publication_cohorts(binary: pd.DataFrame) -> dict[str, set[str]]:
    all_solutes = set(binary.solute_smiles.dropna())
    proprietary = set(test_only_solute_set(binary)) & all_solutes
    cohorts = {
        "all": all_solutes,
        "proprietary": proprietary,
        "literature": all_solutes - proprietary,
    }
    if "source" in binary:
        cohorts.update(
            {
                f"source:{source}": set(group.solute_smiles.dropna())
                for source, group in binary.groupby("source", sort=True)
            }
        )
    return cohorts


def active_to_mole_fractions(frame: pd.DataFrame, fraction_type: str) -> pd.DataFrame:
    if fraction_type not in {"volume", "mole"}:
        raise ValueError(f"Unsupported fraction type: {fraction_type}")
    required = {"solvent_smiles_1", "solvent_smiles_2", "temperature_K", "f1"}
    if required - set(frame):
        raise ValueError(f"Missing coordinate columns: {sorted(required - set(frame))}")
    out = frame.copy()
    f = out.f1.to_numpy(float)
    if not np.isfinite(f).all() or np.any((f < 0) | (f > 1)):
        raise ValueError("Active fractions must be finite and in [0, 1].")
    if not np.isfinite(out.temperature_K.to_numpy(float)).all():
        raise ValueError("Coordinate conversion requires finite temperatures.")
    x = f
    if fraction_type == "volume" and len(out):
        reference = out.drop(
            columns=[
                c
                for c in (
                    "volume_fraction_1",
                    "volume_fraction_2",
                    "weight_fraction_1",
                    "weight_fraction_2",
                )
                if c in out
            ]
        ).copy()
        reference["mole_fraction_1"] = reference["mole_fraction_2"] = 0.5
        v = add_fractions(reference).volume_fraction_1.to_numpy(float)
        if not np.isfinite(v).all() or np.any((v <= 0) | (v >= 1)):
            raise ValueError("Invalid equimolar volume reference.")
        x = f * (1 - v) / (f * (1 - v) + (1 - f) * v)
    out["mole_fraction_1"] = out["mf1"] = x
    out["mole_fraction_2"] = 1 - x
    return out


def query_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Flags are authoritative; legacy point exports exclude pure f1 boundaries."""
    if "is_endpoint" in rows:
        flags = rows.is_endpoint
        if flags.isna().any() or not flags.isin([True, False, 0, 1]).all():
            raise ValueError("is_endpoint must contain explicit boolean flags.")
        return rows.loc[~flags.astype(bool)].copy()
    return rows.loc[~(np.isclose(rows.f1, 0) | np.isclose(rows.f1, 1))].copy()


def zero_shot_fold_metrics(rows: pd.DataFrame, mt_filter: str = "binary") -> dict:
    if mt_filter not in {"binary", "pure", "all"}:
        raise ValueError(f"Unknown measurement selection: {mt_filter}")
    types = rows.get("measurement_type", pd.Series("binary", index=rows.index))
    scored = rows if mt_filter == "all" else rows.loc[types.eq(mt_filter)]
    binary = rows.loc[types.eq("binary")] if mt_filter != "pure" else rows.iloc[:0]
    labels = per_isotherm_synergy_labels(binary)
    counts = {
        "n_points": len(scored),
        "n_labeled_curves": sum(
            t is not None and p is not None for t, p in zip(*labels)
        ),
        "n_isotherms": len(scored[PHYSICAL_KEY[:3]].dropna().drop_duplicates()),
        "n_missing_temperature_points": int(scored.temperature_K.isna().sum()),
    }
    if scored.empty:
        return {**dict.fromkeys(METRICS, np.nan), **counts}
    yt, yp = scored.logS_true.to_numpy(float), scored.logS_pred.to_numpy(float)
    if not np.isfinite(yt).all() or not np.isfinite(yp).all():
        raise ValueError("Nonfinite scored predictions or truth.")
    result = compute_metrics(yt, yp, *labels)
    mw = scored.solute_smiles.map(get_mw).to_numpy(float)
    valid = np.isfinite(mw)
    result["rmse_g_l"] = (
        float(np.sqrt(np.mean((mw[valid] * (10 ** yt[valid] - 10 ** yp[valid])) ** 2)))
        if valid.any()
        else np.nan
    )
    correlations = {"spearman_per_solute": [], "pearson_per_solute": []}
    for _, group in scored.groupby("solute_smiles", sort=False):
        if (
            len(group) < 3
            or np.ptp(group.logS_true) == 0
            or np.ptp(group.logS_pred) == 0
        ):
            continue
        for key, fn in (
            ("spearman_per_solute", spearmanr),
            ("pearson_per_solute", pearsonr),
        ):
            value = fn(group.logS_true, group.logS_pred)[0]
            if np.isfinite(value):
                correlations[key].append(value)
    result.update(
        {
            key: float(np.mean(values)) if values else np.nan
            for key, values in correlations.items()
        }
    )
    return {**result, **counts}


def few_shot_metrics(rows: pd.DataFrame) -> dict:
    return zero_shot_fold_metrics(query_rows(rows))


def _validated(frame: pd.DataFrame, name: str, cell: bool) -> pd.DataFrame:
    required = set(PHYSICAL_KEY + ["mf1", "logS_true"])
    if cell:
        required.update(["seed", "fold"])
    if required - set(frame):
        raise ValueError(
            f"{name}: missing physical columns {sorted(required - set(frame))}"
        )
    out = frame.copy().reset_index(drop=True)

    def canonical_system(value):
        if isinstance(value, str) and not value.startswith(("(", "[", "{")):
            return value  # Dedicated pure-solvent prediction key.
        components = ast.literal_eval(value) if isinstance(value, str) else value
        if len(components) != 2 or len(set(components)) != 2:
            raise ValueError(f"{name}: invalid binary solvent system {value}")
        return str(tuple(sorted(components)))

    systems = out.solvent_system.drop_duplicates()
    out["solvent_system"] = out.solvent_system.map(
        {value: canonical_system(value) for value in systems}
    )
    out["temperature_K"] = temperature_bin(out.temperature_K)
    out["f1"] = out.f1.astype(float)
    out["mf1"] = out.mf1.astype(float)
    key = (["seed", "fold"] if cell else []) + PHYSICAL_KEY
    if (
        out[key].isna().any().any()
        or not np.isfinite(
            out[["temperature_K", "f1", "mf1", "logS_true"]].to_numpy(float)
        ).all()
    ):
        raise ValueError(f"{name}: invalid physical key/truth")
    if np.any((out.f1 < 0) | (out.f1 > 1) | (out.mf1 < 0) | (out.mf1 > 1)):
        raise ValueError(f"{name}: physical coordinates outside [0, 1]")
    grouped = out.groupby(PHYSICAL_KEY, sort=False, observed=True)
    for column in ("mf1", "logS_true"):
        bounds = grouped[column].agg(["min", "max", "first"])
        if (
            (bounds["max"] - bounds["first"] > 1e-8)
            | (bounds["first"] - bounds["min"] > 1e-8)
        ).any():
            raise ValueError(f"{name}: conflicting repeated-cell {column}")
    if out.duplicated(key).any():
        raise ValueError(f"{name}: duplicate physical keys")
    # Vectorized adjacent differences detect decimal-near collisions per cell.
    group_keys = key[:-1]
    ordered = out.sort_values(key)
    distance = ordered.groupby(group_keys, sort=False, observed=True).f1.diff()
    if distance.le(1e-8).any():
        raise ValueError(f"{name}: ambiguous composition collision")
    return out


def align_prediction_points(
    frames: dict[str, pd.DataFrame], reference: pd.DataFrame
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Expand cell-independent FC only onto exact reference physical observations.

    Unavailable reference observations are reported, never imputed. Extra/wrong
    physical points, conflicting truth and ambiguous/duplicate keys fail closed.
    """
    ref_cell = {"seed", "fold"}.issubset(reference)
    ref = _validated(reference, "reference", ref_cell)
    aligned, coverage = {}, []
    for name, frame in frames.items():
        cell = {"seed", "fold"}.issubset(frame)
        data = _validated(frame, name, cell)
        if (
            "logS_pred" not in data
            or not np.isfinite(data.logS_pred.to_numpy(float)).all()
        ):
            raise ValueError(f"{name}: missing/nonfinite predictions")
        if cell and not ref_cell:
            raise ValueError("Cell-specific predictions require a cell reference")
        if data.empty:
            aligned[name] = data
            coverage.append(
                {
                    "model": name,
                    "n_expected_points": len(ref),
                    "n_available_points": 0,
                    "n_missing_points": len(ref),
                }
            )
            continue
        match_columns = (["seed", "fold"] if cell else []) + PHYSICAL_KEY[:3]
        # Two directed as-of joins detect both tolerance candidates without
        # rounding coordinates or allocating a DataFrame for each observation.
        left = ref[match_columns + ["f1"]].copy()
        left["_reference_index"] = np.arange(len(ref))
        right = data[match_columns + ["f1"]].copy()
        right["_prediction_index"] = np.arange(len(data))
        left = left.sort_values("f1", kind="stable")
        right = right.sort_values("f1", kind="stable")
        backward = pd.merge_asof(
            left, right, on="f1", by=match_columns, direction="backward", tolerance=1e-8
        )
        forward = pd.merge_asof(
            left, right, on="f1", by=match_columns, direction="forward", tolerance=1e-8
        )
        before = backward._prediction_index.to_numpy(float)
        after = forward._prediction_index.to_numpy(float)
        has_before, has_after = np.isfinite(before), np.isfinite(after)
        if np.any(has_before & has_after & (before != after)):
            raise ValueError(f"{name}: ambiguous matching composition")
        chosen = np.where(has_before, before, after)
        matched = np.isfinite(chosen)
        reference_index = left._reference_index.to_numpy()[matched]
        prediction_index = chosen[matched].astype(np.int64)
        order = np.argsort(reference_index)
        reference_index, prediction_index = (
            reference_index[order],
            prediction_index[order],
        )
        for column in ("mf1", "logS_true"):
            if not np.allclose(
                data[column].to_numpy(float)[prediction_index],
                ref[column].to_numpy(float)[reference_index],
                atol=1e-8,
                rtol=0,
            ):
                raise ValueError(
                    f"{name}: inconsistent {column} at matched physical point"
                )
        n_used = np.unique(prediction_index).size
        if n_used != len(data):
            raise ValueError(
                f"{name}: {len(data) - n_used} unexpected physical points/isotherms"
            )
        output = data.iloc[prediction_index].reset_index(drop=True).copy()
        for column in PHYSICAL_KEY + (["seed", "fold"] if ref_cell else []):
            output[column] = ref[column].to_numpy()[reference_index]
        aligned[name] = output
        coverage.append(
            {
                "model": name,
                "n_expected_points": len(ref),
                "n_available_points": len(output),
                "n_missing_points": len(ref) - len(output),
            }
        )
    return aligned, pd.DataFrame(coverage)


def common_prediction_points(
    frames: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Retain complete isotherms shared by all models, with identical point sets.

    Input should be physically validated and query-filtered. No cell or model
    predictions are collapsed: repeated CV cells remain distinct units.
    """
    if not frames:
        return {}
    cell = all({"seed", "fold"}.issubset(frame) for frame in frames.values())
    keys = (["seed", "fold"] if cell else []) + PHYSICAL_KEY
    curve_keys = keys[:-1]
    indexes = {
        name: pd.MultiIndex.from_frame(frame[keys]) for name, frame in frames.items()
    }
    common_points = None
    for index in indexes.values():
        if index.has_duplicates:
            raise ValueError("Duplicate physical points in common-coverage input")
        common_points = (
            index
            if common_points is None
            else common_points.intersection(index, sort=False)
        )
    common_curves = None
    for name, frame in frames.items():
        present = indexes[name].isin(common_points)
        counts = (
            frame.assign(_common_point=present)
            .groupby(curve_keys, sort=False, dropna=False, observed=True)
            ._common_point.agg(["sum", "size"])
        )
        complete = counts.index[counts["sum"].eq(counts["size"])]
        common_curves = (
            complete
            if common_curves is None
            else common_curves.intersection(complete, sort=False)
        )
    return {
        name: frame.loc[
            pd.MultiIndex.from_frame(frame[curve_keys]).isin(common_curves)
        ].copy()
        for name, frame in frames.items()
    }


def load_publication_manifest(path) -> dict:
    manifest = json.loads(Path(path).read_text())
    required = {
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
    if required - set(manifest):
        raise ValueError(
            f"Incomplete publication manifest: {sorted(required - set(manifest))}"
        )
    return manifest


def publication_path(manifest: dict, key: str, remote: bool = False) -> Path:
    paths = manifest["remote_paths" if remote else "local_paths"]
    if key not in paths:
        raise ValueError(f"Publication dependency not completed: {key}")
    path = Path(paths[key])
    if not remote and (
        path.is_absolute()
        or ".." in path.parts
        or any(
            part.lower().startswith(("models", "wheels", "checkpoint"))
            for part in path.parts
        )
    ):
        raise ValueError(f"Invalid downloadable artifact path: {path}")
    return path


def companion_path(manifest: dict, key: str, companion: str) -> Path:
    """Resolve a completed, already-downloaded publication companion."""
    entry = (
        manifest.get("artifacts", {}).get(key, {}).get("companions", {}).get(companion)
    )
    if not isinstance(entry, dict) or not entry.get("local_path"):
        raise ValueError(f"Publication companion not completed: {key}/{companion}")
    path = Path(entry["local_path"])
    if (
        path.is_absolute()
        or not path.parts
        or ".." in path.parts
        or any(
            part.lower().startswith(("models", "wheels", "checkpoint"))
            for part in path.parts
        )
    ):
        raise ValueError(f"Invalid downloadable artifact path: {path}")
    return path


def validate_full_reveal(generated: pd.DataFrame, expected: pd.DataFrame) -> None:
    keys = PHYSICAL_KEY
    for name, frame in (("generated", generated), ("expected", expected)):
        if frame.duplicated(keys).any():
            raise ValueError(f"Duplicate {name} full-reveal points")
    matched = generated.merge(
        expected,
        on=keys,
        how="outer",
        suffixes=("", "_expected"),
        indicator=True,
        validate="one_to_one",
    )
    if len(generated) != len(expected) or not matched._merge.eq("both").all():
        raise ValueError("Missing/extra full-reveal query points")
    for column in ("logS_true", "logS_pred"):
        if not np.allclose(
            matched[column],
            matched[column + "_expected"],
            atol=1e-5,
            rtol=0,
            equal_nan=True,
        ):
            raise ValueError(f"Changed full-reveal {column}")
    for solute, group in generated.groupby("solute_smiles", sort=False):
        target_rows = expected.loc[expected.solute_smiles.eq(solute)]
        finite = np.isfinite(group[["logS_true", "logS_pred"]].to_numpy(float)).all(
            axis=1
        )
        target_finite = np.isfinite(
            target_rows[["logS_true", "logS_pred"]].to_numpy(float)
        ).all(axis=1)
        actual = few_shot_metrics(group.loc[finite])
        target = few_shot_metrics(target_rows.loc[target_finite])
        for key in METRICS + COUNT_KEYS:
            if not np.isclose(
                actual[key], target[key], atol=1e-5, rtol=0, equal_nan=True
            ):
                raise ValueError(f"Changed full-reveal metric/count {key}")


def source_metric_reports(
    frames: dict[str, pd.DataFrame], cohorts: dict[str, set[str]], track: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frames = {
        name: query_rows(frame)
        if track == "few_shot"
        else frame.loc[
            frame.get("measurement_type", pd.Series("binary", index=frame.index)).eq(
                "binary"
            )
        ].copy()
        for name, frame in frames.items()
    }
    if all("mf1" in frame for frame in frames.values()):
        cell_columns = ["seed", "fold"] if track == "zero_shot" else []
        reference_columns = cell_columns + PHYSICAL_KEY + ["mf1", "logS_true"]
        reference = pd.concat(
            [frame[reference_columns] for frame in frames.values()], ignore_index=True
        ).drop_duplicates(cell_columns + PHYSICAL_KEY)
        validated, _ = align_prediction_points(
            {
                name: frame
                if track == "zero_shot"
                else frame.drop(columns=["seed", "fold"], errors="ignore")
                for name, frame in frames.items()
            },
            reference,
        )
        if track == "zero_shot":
            frames = validated
    units, numbers, coverage = [], [], []
    for basis, selected in (
        ("available", frames),
        ("common", common_prediction_points(frames)),
    ):
        for cohort in ("all", "literature", "proprietary"):
            for model, frame in selected.items():
                subset = frame.loc[frame.solute_smiles.isin(cohorts[cohort])]
                subset = (
                    query_rows(subset)
                    if track == "few_shot"
                    else subset.loc[
                        subset.get(
                            "measurement_type", pd.Series("binary", index=subset.index)
                        ).eq("binary")
                    ]
                )
                group_keys = ["seed", "fold"] if track == "zero_shot" else ["seed"]
                rows = []
                for key, group in subset.groupby(group_keys, sort=False):
                    key = key if isinstance(key, tuple) else (key,)
                    metric = zero_shot_fold_metrics(group)
                    if not metric["n_points"]:
                        continue
                    record = {
                        "track": track,
                        "cohort": cohort,
                        "coverage_basis": basis,
                        "model": model,
                        **dict(zip(group_keys, key)),
                        **metric,
                    }
                    units.append(record)
                    rows.append(record)
                unique = subset.drop_duplicates(PHYSICAL_KEY)
                counts = {
                    "n_solutes": unique.solute_smiles.nunique(),
                    "n_isotherms": len(
                        unique[PHYSICAL_KEY[:3]].dropna().drop_duplicates()
                    ),
                    "n_query_points": len(unique),
                    "n_labeled_curves": sum(
                        t is not None and p is not None
                        for t, p in zip(*per_isotherm_synergy_labels(unique))
                    ),
                }
                coverage.append(
                    {
                        "track": track,
                        "cohort": cohort,
                        "coverage_basis": basis,
                        "model": model,
                        **counts,
                    }
                )
                for metric in (
                    "spearman",
                    "spearman_per_solute",
                    "rmse_log",
                    "synergy_balanced_accuracy",
                ):
                    values = np.array([row[metric] for row in rows], float)
                    mean, half = mean_ci(values)
                    numbers.append(
                        {
                            "track": track,
                            "cohort": cohort,
                            "coverage_basis": basis,
                            "model": model,
                            "metric": metric,
                            "mean": mean,
                            "ci_half_width": half,
                            "aggregation_unit": "cv_cell"
                            if track == "zero_shot"
                            else "solute",
                            "n_valid_units": int(np.isfinite(values).sum()),
                            **counts,
                        }
                    )
    return pd.DataFrame(units), pd.DataFrame(numbers), pd.DataFrame(coverage)


def summarize_learning_curve(frame: pd.DataFrame) -> pd.DataFrame:
    """Average reveals within solute; count a fixed cohort only once."""
    keys = ["series", "n_requested", "solute_smiles", "seed"]
    if frame.duplicated(keys).any():
        raise ValueError("Duplicate learning-curve metric units")
    rows = []
    for (series, requested), group in frame.groupby(
        ["series", "n_requested"], sort=True
    ):
        counts = {}
        for column in (
            "n_curves",
            "n_points",
            "n_isotherms",
            "n_missing_temperature_points",
        ):
            if column in group:
                by_solute = group.groupby("solute_smiles")[column]
                if by_solute.nunique(dropna=False).gt(1).any():
                    raise ValueError(f"Reveal seeds change fixed-cohort {column}")
                counts[column] = by_solute.first().sum()
        row = {
            "series": series,
            "n_requested": requested,
            "n_solutes": group.solute_smiles.nunique(),
            **counts,
        }
        for metric in ("rmse_log", "spearman", "synergy_balanced_accuracy"):
            values = group.groupby("solute_smiles")[metric].mean().to_numpy(float)
            mean, half = mean_ci(values)
            row[metric + "_mean"] = mean
            row[metric + "_ci"] = half
            row[metric + "_n_valid_solutes"] = int(np.isfinite(values).sum())
        rows.append(row)
    return pd.DataFrame(rows)
