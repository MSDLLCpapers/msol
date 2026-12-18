"""Observed solvent-similarity panel d and reproducible downstream evidence.

No interaction fitting, prediction, or accepted-artifact replacement is performed.
Run from the repository root with PYTHONPATH=src:paper/figures and MPLBACKEND=Agg.
"""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from rdkit import Chem
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from msol.descriptors import make_mixture_descriptor_transformer
from msol.paper_workflow.provenance import sha256_file
from msol.plots import setup_plotting_style

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUDIT = Path("data/08_reporting/synergy_descriptors/figure4_j0_only/audit.json")
DEFAULT_ISOTHERMS = DEFAULT_AUDIT.with_name("isotherms.csv")
DEFAULT_OUTPUT = Path("data/08_reporting/paper_readiness/figure4_five_panel_20261114")
THRESHOLD = 1.2
OBSERVED_COLUMNS = [
    "SMILES_Solute",
    "SMILES_Solvent1",
    "SMILES_Solvent2",
    "Solvent1_name",
    "Solvent2_name",
    "Temperature_K",
    "logS1",
    "logS2",
    "D",
    "logS_max_obs",
    "S_obs",
    "synergy_obs_ratio",
    "n_points",
    "sources",
]
OUTPUT_NAMES = [
    "similarity_panel.pdf",
    "similarity_panel.png",
    "similarity_cohort.csv",
    "similarity_cells.csv",
    "similarity_pair_cosines.csv",
    "similarity_solvent_descriptors.csv",
    "similarity_solvent_vectors.csv",
    "similarity_excluded_isotherms.csv",
    "similarity_transform.json",
    "similarity_analysis.json",
]


def _absolute(path: Path | str) -> Path:
    path = Path(path)
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def _binding(path: Path, expected: str) -> dict:
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"Audit-bound input hash mismatch: {path}")
    return {"path": str(path), "sha256": actual}


def prepare_observed_cohort(table: pd.DataFrame) -> pd.DataFrame:
    """Keep >=3 exact interior medians; ignore every fitted column.

    The audit binds the endpoint/censoring/replicate-pooling construction. Check
    observed arithmetic here, without calling the historical fitting producer.
    """
    missing = set(OBSERVED_COLUMNS) - set(table.columns)
    if missing:
        raise ValueError(f"Observed isotherm columns missing: {sorted(missing)}")
    observed = table.loc[:, OBSERVED_COLUMNS].copy()
    numeric = [
        "Temperature_K",
        "logS1",
        "logS2",
        "D",
        "logS_max_obs",
        "S_obs",
        "synergy_obs_ratio",
        "n_points",
    ]
    observed[numeric] = observed[numeric].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(observed[numeric].to_numpy(float)).all():
        raise ValueError("Nonfinite observed isotherm values")
    if not np.equal(observed["n_points"], np.floor(observed["n_points"])).all():
        raise ValueError("Interior composition counts must be integers")
    if (observed["n_points"] < 1).any():
        raise ValueError("Interior composition counts must be positive")
    observed = observed.loc[observed["n_points"] >= 3].copy()
    if observed.empty:
        raise ValueError("No observed isotherms with >=3 interior compositions")
    identity = ["SMILES_Solute", "SMILES_Solvent1", "SMILES_Solvent2"]
    if observed[identity].isna().any().any() or observed[identity].eq("").any().any():
        raise ValueError("Missing observed chemical identity")
    if observed["SMILES_Solvent1"].eq(observed["SMILES_Solvent2"]).any():
        raise ValueError("A binary isotherm requires distinct solvents")
    derived = {
        "D": np.abs(observed["logS1"] - observed["logS2"]),
        "S_obs": observed["logS_max_obs"] - observed[["logS1", "logS2"]].max(axis=1),
    }
    derived["synergy_obs_ratio"] = 10.0 ** derived["S_obs"]
    for name, values in derived.items():
        if not np.allclose(observed[name], values, rtol=1e-10, atol=1e-10):
            raise ValueError(f"Inconsistent measured {name}")
        observed[name] = values
    reverse = observed["SMILES_Solvent1"] > observed["SMILES_Solvent2"]
    for left, right in [
        ("SMILES_Solvent1", "SMILES_Solvent2"),
        ("Solvent1_name", "Solvent2_name"),
        ("logS1", "logS2"),
    ]:
        observed.loc[reverse, [left, right]] = observed.loc[
            reverse, [right, left]
        ].to_numpy()
    observed["pair_id"] = [
        json.dumps([left, right], separators=(",", ":"))
        for left, right in zip(observed["SMILES_Solvent1"], observed["SMILES_Solvent2"])
    ]
    key = ["SMILES_Solute", "pair_id", "Temperature_K"]
    if observed.duplicated(key).any():
        raise ValueError("Duplicate observed solute/pair/temperature isotherms")
    observed["positive"] = observed["S_obs"] > np.log10(THRESHOLD)
    return observed.sort_values(key).reset_index(drop=True)


def load_observed_cohort(
    isotherms_path: Path = DEFAULT_ISOTHERMS,
    audit_path: Path = DEFAULT_AUDIT,
) -> tuple[pd.DataFrame, dict]:
    """Verify the audit-bound table and frozen snapshot/intake before selection."""
    isotherms_path, audit_path = _absolute(isotherms_path), _absolute(audit_path)
    audit = json.loads(audit_path.read_text())
    registered = {
        str(_absolute(path)): digest
        for path, digest in audit["generated_sha256"].items()
    }
    expected = registered.get(str(isotherms_path))
    if expected is None:
        raise ValueError("Isotherm path is not registered by the supplied audit")
    bindings = {
        "isotherms": _binding(isotherms_path, expected),
        "audit": {"path": str(audit_path), "sha256": sha256_file(audit_path)},
    }
    for name in ("analysis_snapshot", "analysis_intake"):
        record = audit[name]
        bindings[name] = _binding(_absolute(record["path"]), record["sha256"])
    intake = json.loads(Path(bindings["analysis_intake"]["path"]).read_text())
    if intake.get("snapshot_sha256") != bindings["analysis_snapshot"]["sha256"]:
        raise ValueError("Frozen intake does not bind the analysis snapshot")
    if intake.get("min_binary_system_samples") != 1:
        raise ValueError(
            "Frozen intake must retain singleton candidates before panel eligibility"
        )
    table = pd.read_csv(isotherms_path)
    observed = prepare_observed_cohort(table)
    return observed, {
        "inputs": bindings,
        "n_audited_isotherms": len(table),
        "n_ge3_isotherms": len(observed),
        "n_ge3_solutes": int(observed["SMILES_Solute"].nunique()),
    }


def transform_descriptors(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Median-impute, population-standardize, then unit-normalize unique solvents.

    Input index is the frozen unique solvent identity, not repeated isotherms.
    Entirely unavailable descriptor columns are explicitly recorded and omitted;
    constant columns retain StandardScaler's scale=1 convention.
    """
    if raw.empty or raw.index.has_duplicates:
        raise ValueError("Descriptors require a nonempty unique solvent set")
    values = raw.astype(float).replace([np.inf, -np.inf], np.nan)
    available = values.notna().any(axis=1)
    dropped_solvents = values.index[~available].tolist()
    values = values.loc[available]
    if values.empty:
        raise ValueError("No solvents have finite descriptor coverage")
    kept = values.notna().any(axis=0)
    removed = values.columns[~kept].tolist()
    values = values.loc[:, kept]
    imputer = SimpleImputer(strategy="median")
    imputed = imputer.fit_transform(values)
    scaler = StandardScaler()
    standardized = scaler.fit_transform(imputed)
    norms = np.linalg.norm(standardized, axis=1)
    covered = norms > 0.0
    unit = standardized[covered] / norms[covered, None]
    vectors = pd.DataFrame(unit, index=values.index[covered], columns=values.columns)
    vectors.index.name = "solvent_smiles"
    evidence = {
        "convention": "finite values; column median imputation; population z-score; row L2 normalization; signed dot product",
        "input_solvents": raw.index.tolist(),
        "scaler_fit_solvents": values.index.tolist(),
        "unit_vector_solvents": vectors.index.tolist(),
        "unavailable_solvents": dropped_solvents,
        "zero_norm_solvents": values.index[~covered].tolist(),
        "input_descriptor_names": raw.columns.tolist(),
        "descriptor_names": values.columns.tolist(),
        "all_missing_descriptor_names": removed,
        "imputation_medians": imputer.statistics_.tolist(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "scaler_variance": scaler.var_.tolist(),
        "zero_variance_descriptor_names": values.columns[scaler.var_ == 0].tolist(),
        "standardized_norms": dict(zip(values.index, norms.tolist())),
        "n_missing_values_imputed": int(values.isna().sum().sum()),
        "n_solvents_fit": len(values),
    }
    return vectors, evidence


def solvent_descriptor_vectors(
    cohort: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Use the current production transformer (all descriptors, excluding Ipc)."""
    solvents = sorted(set(cohort["SMILES_Solvent1"]) | set(cohort["SMILES_Solvent2"]))
    invalid = [smiles for smiles in solvents if Chem.MolFromSmiles(smiles) is None]
    valid = [smiles for smiles in solvents if smiles not in invalid]
    if not valid:
        raise ValueError("No valid solvent structures for descriptor construction")
    transformer = make_mixture_descriptor_transformer(
        ["solvent_smiles"],
        ["volume_fraction"],
        solvent_desc_list="all",
        cache_results=True,
        safe_inference_mode=False,
        n_jobs=1,
    )
    values = transformer.fit_transform(
        pd.DataFrame({"solvent_smiles": valid, "volume_fraction": 1.0})
    )
    names = [str(name).split("__")[-1] for name in transformer.get_feature_names_out()]
    if "Ipc" in names:
        raise ValueError("Current solvent descriptors unexpectedly include Ipc")
    raw = pd.DataFrame(
        values, index=pd.Index(valid, name="solvent_smiles"), columns=names
    )
    raw = raw.reindex(solvents)
    vectors, evidence = transform_descriptors(raw)
    evidence["invalid_smiles"] = invalid
    evidence["transformer_feature_names"] = [
        str(name) for name in transformer.get_feature_names_out()
    ]
    evidence["descriptor_source"] = {
        "path": "src/msol/descriptors.py",
        "sha256": sha256_file(REPO_ROOT / "src/msol/descriptors.py"),
    }
    return raw, vectors, evidence


def tied_quantile_bins(values: pd.Series, n_bins: int) -> tuple[np.ndarray, dict]:
    """Empirical linear quantiles with duplicate edges removed, never rank-split ties."""
    array = np.asarray(values, dtype=float)
    if array.size == 0 or not np.isfinite(array).all() or n_bins < 1:
        raise ValueError(
            "Quantile bins require finite nonempty values and positive bin count"
        )
    requested = np.quantile(array, np.linspace(0.0, 1.0, n_bins + 1), method="linear")
    edges = np.unique(requested)
    if len(edges) == 1:
        labels = np.zeros(len(array), dtype=int)
        intervals = [[float(edges[0]), float(edges[0])]]
    else:
        labels = np.searchsorted(edges[1:-1], array, side="left")
        intervals = [
            [float(left), float(right)] for left, right in zip(edges[:-1], edges[1:])
        ]
    return labels, {
        "requested_n_bins": n_bins,
        "actual_n_bins": len(intervals),
        "requested_quantile_edges": requested.tolist(),
        "intervals": intervals,
        "closure": "right-closed; first interval also includes its lower bound",
        "weighting": "one eligible temperature-resolved isotherm per vote",
        "ties": "identical numeric values are always assigned together",
    }


def summarize_similarity(
    cohort: pd.DataFrame,
    vectors: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Keep every covered observed denominator, including zero/negative enhancement."""
    covered = cohort["SMILES_Solvent1"].isin(vectors.index) & cohort[
        "SMILES_Solvent2"
    ].isin(vectors.index)
    excluded = cohort.loc[~covered].copy()
    excluded["exclusion_reason"] = "missing or zero-norm solvent descriptor vector"
    analysis = cohort.loc[covered].copy()
    if analysis.empty:
        raise ValueError("No observed isotherms have both solvent descriptor vectors")
    pairs = (
        analysis[["pair_id", "SMILES_Solvent1", "SMILES_Solvent2"]]
        .drop_duplicates()
        .copy()
    )
    left = vectors.loc[pairs["SMILES_Solvent1"]].to_numpy(float)
    right = vectors.loc[pairs["SMILES_Solvent2"]].to_numpy(float)
    pairs["signed_cosine"] = np.clip(np.einsum("ij,ij->i", left, right), -1.0, 1.0)
    analysis = analysis.merge(
        pairs[["pair_id", "signed_cosine"]], on="pair_id", validate="many_to_one"
    )
    analysis["D_bin"], d_bins = tied_quantile_bins(analysis["D"], 4)
    analysis["similarity_bin"], similarity_bins = tied_quantile_bins(
        analysis["signed_cosine"], 5
    )
    cells = []
    for d_bin in range(d_bins["actual_n_bins"]):
        for similarity_bin in range(similarity_bins["actual_n_bins"]):
            subset = analysis.loc[
                (analysis["D_bin"] == d_bin)
                & (analysis["similarity_bin"] == similarity_bin)
            ]
            n = len(subset)
            n_pairs = int(subset["pair_id"].nunique())
            cells.append(
                {
                    "D_bin": d_bin,
                    "similarity_bin": similarity_bin,
                    "D_lower": d_bins["intervals"][d_bin][0],
                    "D_upper": d_bins["intervals"][d_bin][1],
                    "similarity_lower": similarity_bins["intervals"][similarity_bin][0],
                    "similarity_upper": similarity_bins["intervals"][similarity_bin][1],
                    "n_isotherms": n,
                    "n_positive": int(subset["positive"].sum()),
                    "prevalence": float(subset["positive"].mean()) if n else np.nan,
                    "n_solutes": int(subset["SMILES_Solute"].nunique()),
                    "n_pairs": n_pairs,
                    "one_pair_only": n_pairs == 1,
                }
            )
    support = analysis.groupby("pair_id").agg(
        n_isotherms=("positive", "size"), n_solutes=("SMILES_Solute", "nunique")
    )
    pairs = (
        pairs.join(support, on="pair_id").sort_values("pair_id").reset_index(drop=True)
    )
    return (
        analysis,
        pd.DataFrame(cells),
        pairs,
        excluded,
        {"D_bins": d_bins, "similarity_bins": similarity_bins},
    )


def draw_on_axes(axis, color_axis, cells: pd.DataFrame, bins: dict) -> None:
    """Draw measured cells directly on caller-owned axes without resizing them."""
    figure = axis.figure
    n_d = bins["D_bins"]["actual_n_bins"]
    n_similarity = bins["similarity_bins"]["actual_n_bins"]
    grid = np.full((n_d, n_similarity), np.nan)
    for row in cells.itertuples():
        grid[row.D_bin, row.similarity_bin] = row.prevalence
    cmap = LinearSegmentedColormap.from_list(
        "observed_similarity", ["#f0f5fb", "#8fb8e0", "#1f5fa8", "#12335f"]
    )
    cmap.set_bad("#eeeeee")
    image = axis.imshow(
        np.ma.masked_invalid(grid),
        origin="lower",
        aspect="auto",
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
    )
    for row in cells.itertuples():
        if row.n_isotherms:
            mark = "*" if row.one_pair_only else ""
            label = f"{100 * row.prevalence:.0f}%{mark}\n$n$={row.n_isotherms:,}"
            color = "white" if row.prevalence >= 0.62 else "#111111"
            if row.one_pair_only:
                axis.add_patch(
                    Rectangle(
                        (row.similarity_bin - 0.5, row.D_bin - 0.5),
                        1,
                        1,
                        fill=False,
                        hatch="///",
                        edgecolor="#777777",
                        linewidth=0.0,
                        alpha=0.35,
                    )
                )
        else:
            label, color = "—\n$n$=0", "#666666"
        axis.text(
            row.similarity_bin,
            row.D_bin,
            label,
            ha="center",
            va="center",
            fontsize=8.2,
            color=color,
        )

    def interval_labels(intervals):
        return [
            f"{'[' if i == 0 else '('}{left:.2f}, {right:.2f}]"
            for i, (left, right) in enumerate(intervals)
        ]

    axis.set_xticks(
        np.arange(n_similarity),
        interval_labels(bins["similarity_bins"]["intervals"]),
        rotation=25,
        ha="right",
        fontsize=8,
    )
    axis.set_yticks(
        np.arange(n_d), interval_labels(bins["D_bins"]["intervals"]), fontsize=8
    )
    axis.set_xlabel(
        "Signed descriptor cosine similarity", fontsize=9, color="black", labelpad=5
    )
    axis.set_ylabel(
        r"Measured endpoint gap, $D$", fontsize=9, color="black", labelpad=5
    )
    axis.grid(False)
    axis.set_xticks(np.arange(-0.5, n_similarity, 1), minor=True)
    axis.set_yticks(np.arange(-0.5, n_d, 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=1)
    axis.tick_params(which="minor", bottom=False, left=False)
    colorbar = figure.colorbar(image, cax=color_axis, ticks=[0, 0.25, 0.5, 0.75, 1])
    colorbar.ax.set_yticklabels(["0", "25", "50", "75", "100"], fontsize=8)
    colorbar.set_label(
        r"Observed synergy prevalence, $R>1.2$ (%)", fontsize=9, color="black"
    )


def draw_panel(cells: pd.DataFrame, bins: dict) -> plt.Figure:
    """Render the standalone evidence panel using the shared native artists."""
    setup_plotting_style()
    figure, axis = plt.subplots(figsize=(6.15, 3.65))
    figure.subplots_adjust(left=0.16, right=0.83, bottom=0.30, top=0.93)
    color_axis = figure.add_axes([0.86, 0.30, 0.025, 0.63])
    draw_on_axes(axis, color_axis, cells, bins)
    figure.text(0.025, 0.975, "d", fontsize=13, fontweight="bold", ha="left", va="top")
    figure.text(
        0.16,
        0.035,
        r"$n$: isotherms; * / hatching: one solvent pair only",
        fontsize=8,
        ha="left",
    )
    return figure


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def build_panel(
    output_dir: Path,
    *,
    audit_path: Path = DEFAULT_AUDIT,
    isotherms_path: Path = DEFAULT_ISOTHERMS,
) -> dict:
    """Render standalone PDF/PNG plus cohort, cell, descriptor and scaler evidence.

    A caller-created shared delivery directory is allowed, but none of this
    module's output names may already exist.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    conflicts = [name for name in OUTPUT_NAMES if (output_dir / name).exists()]
    if conflicts:
        raise FileExistsError(
            f"Similarity delivery would overwrite existing artifacts: {conflicts}"
        )
    cohort, evidence = load_observed_cohort(isotherms_path, audit_path)
    raw, vectors, transform = solvent_descriptor_vectors(cohort)
    analysis, cells, pairs, excluded, bins = summarize_similarity(cohort, vectors)
    for name, frame, index in [
        ("similarity_cohort.csv", analysis, False),
        ("similarity_cells.csv", cells, False),
        ("similarity_pair_cosines.csv", pairs, False),
        ("similarity_solvent_descriptors.csv", raw, True),
        ("similarity_solvent_vectors.csv", vectors, True),
        ("similarity_excluded_isotherms.csv", excluded, False),
    ]:
        frame.to_csv(output_dir / name, index=index)
    _write_json(output_dir / "similarity_transform.json", transform)
    figure = draw_panel(cells, bins)
    try:
        figure.savefig(output_dir / "similarity_panel.pdf", bbox_inches=None)
        figure.savefig(output_dir / "similarity_panel.png", dpi=300, bbox_inches=None)
    finally:
        plt.close(figure)
    evidence.update(
        {
            "panel": "d",
            "threshold": THRESHOLD,
            "positive_rule": "S_obs > log10(1.2), strictly",
            "cohort": "audit-bound exact measured same-5-K-bin endpoints and >=3 distinct exact interior volume fractions; replicate log medians; bounds excluded",
            "weighting": "one temperature-resolved isotherm per vote; repeated temperatures remain separate, not independent experimental replicates",
            "interpretation": "descriptive association; cosine zero denotes orthogonal centered descriptor vectors, not a local-solvation measurement",
            "n_isotherms": len(analysis),
            "n_solutes": int(analysis["SMILES_Solute"].nunique()),
            "n_pairs": int(analysis["pair_id"].nunique()),
            "n_positive": int(analysis["positive"].sum()),
            "prevalence": float(analysis["positive"].mean()),
            "descriptor_excluded_isotherms": len(excluded),
            "descriptor_excluded_solutes": int(
                cohort["SMILES_Solute"].nunique() - analysis["SMILES_Solute"].nunique()
            ),
            "n_one_pair_cells": int(cells["one_pair_only"].sum()),
            **bins,
            "runtime_versions": {
                name: version(name)
                for name in (
                    "numpy",
                    "pandas",
                    "scikit-learn",
                    "scikit-mol",
                    "rdkit",
                    "matplotlib",
                )
            },
            "analysis_source": {
                "path": str(Path(__file__).resolve()),
                "sha256": sha256_file(Path(__file__)),
            },
            "outputs": {
                name: {
                    "path": str(output_dir / name),
                    "sha256": sha256_file(output_dir / name),
                }
                for name in OUTPUT_NAMES
                if name != "similarity_analysis.json"
            },
        }
    )
    _write_json(output_dir / "similarity_analysis.json", evidence)
    return evidence


def _fresh_output() -> Path:
    suffix = 0
    while True:
        candidate = (
            DEFAULT_OUTPUT
            if suffix == 0
            else DEFAULT_OUTPUT.with_name(f"{DEFAULT_OUTPUT.name}_{suffix}")
        )
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            suffix += 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="New/shared delivery directory; existing similarity outputs are never overwritten",
    )
    parser.add_argument("--audit-path", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--isotherms-path", type=Path, default=DEFAULT_ISOTHERMS)
    args = parser.parse_args()
    output_dir = args.output_dir if args.output_dir is not None else _fresh_output()
    evidence = build_panel(
        output_dir, audit_path=args.audit_path, isotherms_path=args.isotherms_path
    )
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "n_isotherms": evidence["n_isotherms"],
                "n_solutes": evidence["n_solutes"],
                "n_pairs": evidence["n_pairs"],
                "n_positive": evidence["n_positive"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
