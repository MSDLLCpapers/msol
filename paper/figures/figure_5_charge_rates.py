"""Panel-d alternatives: measured P(R>1.2) versus solute MolLogP quintile."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experimental_cosine_logp import load_inputs
from experimental_descriptor_synergy import GROUPS
from experimental_descriptor_synergy import summarize as summarize_rates
from figure_5 import (
    DEFAULT_DELIVERY,
    DEFAULT_SIMILARITY,
    build_figure,
    summarize_cosine,
)
from figure_5_analytical import load_analysis, summarize
from figure_5_charge_heatmaps import DESCRIPTORS, prepare_systems

from msol.paper_workflow.provenance import sha256_file
from msol.plots import setup_plotting_style

OUTPUT = Path("data/08_reporting/paper_readiness/figure4_charge_rates_20261117")


def rate_table(systems, descriptor):
    table = systems.copy()
    table["synergy_label"] = table.S.gt(np.log10(1.2))
    if descriptor == "MaxPartialCharge":
        cutoff = 0.0
        lower = table[descriptor].lt(cutoff)
        labels = [r"MaxPartialCharge $<0$", r"MaxPartialCharge $\geq0$"]
        rule = "negative versus nonnegative"
    else:
        cutoff = float(table[descriptor].median())
        lower = table[descriptor].le(cutoff)
        labels = [
            f"Low MinAbsPartialCharge (≤{cutoff:.3f})",
            f"High MinAbsPartialCharge (>{cutoff:.3f})",
        ]
        rule = "system-weighted median split; ties retained in low group"
    if lower.all() or not lower.any():
        raise ValueError("Both charge strata must have measured systems")
    table["charge_group"] = np.where(lower, *GROUPS)
    summary = summarize_rates(table, int(table.logp_bin_index.max()) + 1)
    summary["charge_group"] = summary.charge_group.map(
        dict(zip(GROUPS, ("low", "high")))
    )
    table["charge_group"] = table.charge_group.map(dict(zip(GROUPS, ("low", "high"))))
    return (
        table,
        summary,
        {"descriptor": descriptor, "cutoff": cutoff, "rule": rule, "legend": labels},
    )


def draw_rates(axis, table, summary, grouping, *, compact=False):
    for key, label, color, marker in zip(
        ("low", "high"), grouping["legend"], ("#1f5fa8", "#7773cd"), ("o", "s")
    ):
        data = summary.loc[summary.charge_group.eq(key)]
        x = data.logp_bin_index.to_numpy() + 1
        axis.plot(
            x,
            data.synergy_rate * 100,
            marker=marker,
            color=color,
            label=label,
            markersize=4 if compact else 6,
        )
        axis.fill_between(
            x,
            data.ci_low * 100,
            data.ci_high * 100,
            color=color,
            alpha=0.15,
            linewidth=0,
        )
    axis.axhline(
        table.synergy_label.mean() * 100,
        color="gray",
        ls="--",
        lw=1,
        label=f"Overall {table.synergy_label.mean():.1%}",
    )
    axis.set_xticks(
        np.arange(1, int(table.logp_bin_index.max()) + 2),
        [f"Q{i + 1}" for i in range(int(table.logp_bin_index.max()) + 1)],
    )
    axis.set_xlabel("Solute MolLogP quintile (low to high)", fontsize=9)
    axis.set_ylabel(r"Synergy rate, $P(R>1.2)$ (%)", fontsize=9)
    upper = float(summary.ci_high.max()) * 100
    axis.set_ylim(0, min(100, max(50, np.ceil((upper + 5) / 10) * 10)))
    axis.tick_params(labelsize=8)
    axis.legend(frameon=False, loc="upper right", fontsize=6 if compact else 9)
    axis.grid(axis="x", visible=False)
    axis.set_axisbelow(True)


def main():
    systems, _, system_meta, inputs = load_inputs()
    similarity = json.loads(
        (DEFAULT_SIMILARITY / "similarity_analysis.json").read_text()
    )
    tables = {}
    for key in ("similarity_cohort.csv", "similarity_solvent_descriptors.csv"):
        record = similarity["outputs"][key]
        if sha256_file(record["path"]) != record["sha256"]:
            raise ValueError(f"Registered input changed: {key}")
        tables[key] = pd.read_csv(record["path"])
        inputs[key] = record
    combined = prepare_systems(
        systems,
        tables["similarity_cohort.csv"],
        tables["similarity_solvent_descriptors.csv"].set_index("solvent_smiles"),
    )
    native = json.loads((DEFAULT_DELIVERY / "native_analysis.json").read_text())
    cache = Path(native["cache_path"])
    if not cache.is_file() or sha256_file(cache) != native["cache_sha256"]:
        raise ValueError("Verified existing cache required; no refitting")
    if native["snapshot_sha256"] != inputs["analysis_snapshot"]["sha256"]:
        raise ValueError("Source snapshots differ")
    analytical, evidence = load_analysis(native["snapshot_path"], cache)
    if not evidence["cache_loaded"]:
        raise ValueError("Cache-only preview required")
    prevalence, heatmap, pairs = summarize(analytical)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    outputs, groupings = [], {}
    for descriptor in DESCRIPTORS:
        table, summary, grouping = rate_table(combined, descriptor)
        # Mathtext inequalities avoid missing Unicode glyphs in the paper font.
        grouping["legend"] = [
            label.replace("≤", r"$\leq$") for label in grouping["legend"]
        ]
        for standalone in (False, True):
            if standalone:
                setup_plotting_style()
                figure, axis = plt.subplots(figsize=(6.4, 5.2), layout="constrained")
                axis.set_title(
                    "Observed synergy by solute lipophilicity",
                    fontsize=12,
                    fontweight="bold",
                )
                stem = f"experimental_descriptor_synergy_panel_b_{descriptor}"
            else:
                figure, axes = build_figure(
                    prevalence,
                    heatmap,
                    pairs,
                    summarize_cosine(tables["similarity_cohort.csv"]),
                )
                axis = axes[3]
                axis.clear()
                axis.text(
                    -0.15,
                    1.06,
                    "d",
                    transform=axis.transAxes,
                    fontsize=13,
                    fontweight="bold",
                    color="black",
                )
                stem = f"synergy_drivers_rate_{descriptor}"
            draw_rates(axis, table, summary, grouping, compact=not standalone)
            for suffix in ("png", "pdf"):
                path = OUTPUT / f"{stem}.{suffix}"
                figure.savefig(path, dpi=300)
                outputs.append(path)
            plt.close(figure)
        for name, frame in (("systems", table), ("summary", summary)):
            path = OUTPUT / f"{descriptor}_{name}.csv"
            frame.to_csv(path, index=False)
            outputs.append(path)
        groupings[descriptor] = grouping
    evidence.update(
        {
            "analysis_source": {"path": __file__, "sha256": sha256_file(__file__)},
            "inputs": inputs,
            "positive_rule": "strict temperature-median S > log10(1.2); unlike the historical 0.06-log10 panel",
            "n_systems": len(combined),
            "n_solutes": combined.solute_smiles.nunique(),
            "n_positive": int(combined.S.gt(np.log10(1.2)).sum()),
            "MolLogP_bins": system_meta["MolLogP_bins"],
            "strata": groupings,
            "bootstrap": {
                "unit": "whole solute, jointly across cells",
                "draws": 2000,
                "seed": 2026,
                "interval": "pointwise 95% percentile",
            },
            "manuscript_replaced": False,
            "outputs": {str(p): sha256_file(p) for p in outputs},
        }
    )
    (OUTPUT / "preview.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(
        f"Two rate-panel alternatives; {len(combined)} systems, {evidence['n_positive']} with R>1.2."
    )
    print(groupings)


if __name__ == "__main__":
    main()
