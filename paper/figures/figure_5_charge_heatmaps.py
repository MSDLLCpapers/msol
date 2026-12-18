"""Experimental signed-enhancement heatmaps, faceted by endpoint divergence.

Create MaxPartialCharge and MinAbsPartialCharge alternatives to panel d, plus
readable standalone versions. No fits, model predictions or manuscript changes.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experimental_cosine_logp import load_inputs
from figure_5 import (
    DEFAULT_DELIVERY,
    DEFAULT_SIMILARITY,
    build_figure,
    summarize_cosine,
)
from figure_5_analytical import load_analysis, summarize
from figure_5_similarity import tied_quantile_bins
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from msol.paper_workflow.provenance import sha256_file
from msol.plots import setup_plotting_style

OUTPUT = Path("data/08_reporting/paper_readiness/figure4_charge_heatmaps_20261117")
DESCRIPTORS = ("MaxPartialCharge", "MinAbsPartialCharge")


def prepare_systems(systems, observed, raw):
    grouped = (
        observed.groupby(["SMILES_Solute", "pair_id"])
        .agg(D=("D", "median"), S=("S_obs", "median"))
        .rename_axis(index=["solute_smiles", "pair_id"])
    )
    result = systems.merge(
        grouped, on=["solute_smiles", "pair_id"], how="left", validate="one_to_one"
    )
    if len(result) != len(grouped) or not np.isfinite(result[["D", "S"]]).all().all():
        raise ValueError("System and observed cohorts do not match")
    np.testing.assert_allclose(result.S, result.synergy_magnitude, atol=1e-12)
    for descriptor in DESCRIPTORS:
        values = (
            raw.loc[result.SMILES_Solvent1, descriptor].to_numpy(float)
            + raw.loc[result.SMILES_Solvent2, descriptor].to_numpy(float)
        ) / 2
        if descriptor in result:
            np.testing.assert_allclose(result[descriptor], values, atol=1e-7)
        else:
            result[descriptor] = values
    return result


def summarize_cells(systems, descriptor):
    table = systems.copy()
    table["D_bin"], d_bins = tied_quantile_bins(table.D, 4)
    table["charge_bin"], charge_bins = tied_quantile_bins(table[descriptor], 4)
    n_logp = int(table.logp_bin_index.max()) + 1
    rows = []
    for d in range(d_bins["actual_n_bins"]):
        for charge in range(charge_bins["actual_n_bins"]):
            for logp in range(n_logp):
                cell = table.loc[
                    table.D_bin.eq(d)
                    & table.charge_bin.eq(charge)
                    & table.logp_bin_index.eq(logp)
                ]
                rows.append(
                    {
                        "D_bin": d,
                        "charge_bin": charge,
                        "logp_bin": logp,
                        "n_systems": len(cell),
                        "n_solutes": cell.solute_smiles.nunique(),
                        "mean_S": cell.S.mean(),
                        "median_S": cell.S.median(),
                    }
                )
    for bins in (d_bins, charge_bins):
        bins["weighting"] = (
            "one temperature-median solute/unordered-solvent-pair system per vote"
        )
    return table, pd.DataFrame(rows), {"D": d_bins, "charge": charge_bins}


def draw_facets(figure, rect, table, cells, bins, descriptor, norm, *, compact=False):
    left, bottom, width, height = rect
    gap_x, gap_y = width * 0.12, height * 0.21
    w, h = (width - gap_x) / 2, (height - gap_y) / 2
    cmap = LinearSegmentedColormap.from_list(
        "experimental_S", ["#b08a00", "#efefed", "#1f5fa8"]
    )
    cmap.set_bad("white")
    size = 5 if compact else 9
    n_charge = bins["charge"]["actual_n_bins"]
    n_logp = int(table.logp_bin_index.max()) + 1
    logp_medians = table.groupby("logp_bin_index").MolLogP.median()
    charge_medians = table.groupby("charge_bin")[descriptor].median()
    for d in range(bins["D"]["actual_n_bins"]):
        row, col = divmod(d, 2)
        ax = figure.add_axes(
            [left + col * (w + gap_x), bottom + (1 - row) * (h + gap_y), w, h]
        )
        selected = cells.loc[cells.D_bin.eq(d)]
        grid = selected.pivot(
            index="charge_bin", columns="logp_bin", values="mean_S"
        ).to_numpy(float)
        image = ax.imshow(
            np.ma.masked_invalid(grid),
            origin="lower",
            aspect="auto",
            cmap=cmap,
            norm=norm,
        )
        for cell in selected.itertuples():
            if cell.n_systems:
                ax.text(
                    cell.logp_bin,
                    cell.charge_bin + 0.12,
                    f"{cell.mean_S:+.2f}",
                    ha="center",
                    va="center",
                    fontsize=size,
                    fontweight="bold",
                )
                ax.text(
                    cell.logp_bin,
                    cell.charge_bin - 0.21,
                    f"n={cell.n_systems}",
                    ha="center",
                    va="center",
                    fontsize=size - 1,
                )
        lo, hi = bins["D"]["intervals"][d]
        ax.set_title(
            f"$D$ Q{d + 1}: {lo:.2f}–{hi:.2f}",
            fontsize=size + 1,
            loc="left",
            color="black",
            pad=4,
        )
        ax.set_xticks(
            np.arange(n_logp),
            [f"Q{i + 1}\n{logp_medians.loc[i]:.2f}" for i in range(n_logp)],
        )
        ax.set_yticks(
            np.arange(n_charge),
            [f"Q{i + 1}\n{charge_medians.loc[i]:.2f}" for i in range(n_charge)],
        )
        ax.tick_params(
            labelsize=size - 1, labelbottom=row == 1, labelleft=col == 0, length=2
        )
        ax.grid(False)
    figure.text(
        left + width / 2,
        bottom - height * 0.16,
        "Solute MolLogP quintile",
        ha="center",
        fontsize=size + 1,
    )
    figure.text(
        left - width * 0.16,
        bottom + height / 2,
        f"50:50 mixture {descriptor} quartile",
        rotation=90,
        ha="center",
        va="center",
        fontsize=size + 1,
    )
    cax = figure.add_axes([left + width + 0.012, bottom, 0.011, height])
    bar = figure.colorbar(image, cax=cax)
    bar.ax.tick_params(labelsize=size)
    bar.set_label(
        r"Mean experimental $S$ (log$_{10}$ units)", fontsize=size + 1, color="black"
    )


def main():
    systems, _, system_meta, inputs = load_inputs()
    sim_meta_path = DEFAULT_SIMILARITY / "similarity_analysis.json"
    sim_meta = json.loads(sim_meta_path.read_text())
    tables = {}
    for key in ("similarity_cohort.csv", "similarity_solvent_descriptors.csv"):
        record = sim_meta["outputs"][key]
        if sha256_file(record["path"]) != record["sha256"]:
            raise ValueError(f"Registered input changed: {key}")
        tables[key] = pd.read_csv(record["path"])
        inputs[key] = record
    combined = prepare_systems(
        systems,
        tables["similarity_cohort.csv"],
        tables["similarity_solvent_descriptors.csv"].set_index("solvent_smiles"),
    )
    summaries = {
        descriptor: summarize_cells(combined, descriptor) for descriptor in DESCRIPTORS
    }
    bound = max(float(cells.mean_S.abs().max()) for _, cells, _ in summaries.values())
    bound = max(0.1, np.ceil(bound * 10) / 10)
    norm = TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)
    native_path = DEFAULT_DELIVERY / "native_analysis.json"
    native = json.loads(native_path.read_text())
    cache = Path(native["cache_path"])
    if not cache.is_file() or sha256_file(cache) != native["cache_sha256"]:
        raise ValueError("Verified existing analytical cache required; no refitting")
    if native["snapshot_sha256"] != inputs["analysis_snapshot"]["sha256"]:
        raise ValueError("Analytical and experimental snapshots differ")
    analytical, evidence = load_analysis(native["snapshot_path"], cache)
    if not evidence["cache_loaded"]:
        raise ValueError("Cache-only preview required")
    prevalence, heatmap, pairs = summarize(analytical)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    outputs, variant_bins = [], {}
    for descriptor, (table, cells, bins) in summaries.items():
        for standalone in (False, True):
            if standalone:
                setup_plotting_style()
                figure = plt.figure(figsize=(10.5, 8.5))
                rect = [0.12, 0.13, 0.72, 0.72]
                figure.suptitle(f"Experimental synergy: {descriptor}", fontsize=15)
                stem = f"experimental_synergy_{descriptor}"
            else:
                figure, axes = build_figure(
                    prevalence,
                    heatmap,
                    pairs,
                    summarize_cosine(tables["similarity_cohort.csv"]),
                )
                rect = list(axes[3].get_position().bounds)
                axes[3].remove()
                figure.text(
                    rect[0] - 0.15 * rect[2],
                    rect[1] + 1.06 * rect[3],
                    "d",
                    fontsize=13,
                    fontweight="bold",
                )
                stem = f"synergy_drivers_{descriptor}"
            draw_facets(
                figure,
                rect,
                table,
                cells,
                bins,
                descriptor,
                norm,
                compact=not standalone,
            )
            for suffix in ("png", "pdf"):
                path = OUTPUT / f"{stem}.{suffix}"
                figure.savefig(path, dpi=300)
                outputs.append(path)
            plt.close(figure)
        for name, frame in (("cells", cells), ("systems", table)):
            path = OUTPUT / f"{descriptor}_{name}.csv"
            frame.to_csv(path, index=False)
            outputs.append(path)
        variant_bins[descriptor] = bins
    evidence.update(
        {
            "analysis_source": {"path": __file__, "sha256": sha256_file(__file__)},
            "inputs": inputs,
            "MolLogP_bins": system_meta["MolLogP_bins"],
            "variant_bins": variant_bins,
            "color_limits": [-float(bound), float(bound)],
            "n_systems": len(combined),
            "n_solutes": combined.solute_smiles.nunique(),
            "outcome": "signed observed peak above stronger measured pure endpoint; per-system temperature median S, then arithmetic mean across systems per cell; no rectification or positivity threshold",
            "D_rule": "per-system median measured endpoint divergence across temperatures",
            "charge_rule": "raw descriptor arithmetic mean at 50:50 volume fractions; global system-weighted quartiles per descriptor",
            "manuscript_replaced": False,
            "outputs": {str(p): sha256_file(p) for p in outputs},
        }
    )
    (OUTPUT / "preview.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(
        f"Two charge variants; {len(combined)} systems / {combined.solute_smiles.nunique()} solutes; shared color limits ±{bound:.1f}."
    )


if __name__ == "__main__":
    main()
