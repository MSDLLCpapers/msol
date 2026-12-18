"""Reproduce historical descriptor-synergy panel b on the current measured cohort.

No JA fits, model predictions, or accepted report modifications. Temperatures are
collapsed within each solute/pair before the original 0.06-log10 label is applied.
"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figure_5_similarity import load_observed_cohort, tied_quantile_bins

from msol.constants import SYNERGY_TOLERANCE
from msol.descriptors import make_mixture_descriptor_transformer
from msol.paper_workflow.provenance import sha256_file
from msol.plots import setup_plotting_style

DEFAULT_OUTPUT = Path(
    "data/08_reporting/paper_readiness/experimental_descriptor_synergy_20261116"
)
GROUPS = ("Negative charge", "Nonnegative charge")


def system_table(cohort):
    """One vote per solute/unordered solvent pair; median measured enhancement."""
    keys = ["SMILES_Solute", "pair_id", "SMILES_Solvent1", "SMILES_Solvent2"]
    systems = (
        cohort.groupby(keys, sort=True, as_index=False)
        .agg(
            synergy_magnitude=("S_obs", "median"),
            n_temperatures=("Temperature_K", "nunique"),
        )
        .rename(columns={"SMILES_Solute": "solute_smiles"})
    )
    systems["synergy_label"] = systems.synergy_magnitude.gt(SYNERGY_TOLERANCE)
    return systems


def add_descriptors(systems):
    """Raw production RDKit features at 50:50 volume fraction, not peak fractions."""
    frame = systems.assign(volume_fraction_1=0.5, volume_fraction_2=0.5)
    transformer = make_mixture_descriptor_transformer(
        ["SMILES_Solvent1", "SMILES_Solvent2"],
        ["volume_fraction_1", "volume_fraction_2"],
        solvent_desc_list=["MaxPartialCharge"],
        solute_smiles_column="solute_smiles",
        solute_desc_list=["MolLogP"],
        n_jobs=1,
    )
    values = np.asarray(transformer.fit_transform(frame), dtype=float)
    names = [str(name).split("__")[-1] for name in transformer.get_feature_names_out()]
    result = systems.copy()
    for feature in ("MolLogP", "MaxPartialCharge"):
        result[feature] = values[:, names.index(feature)]
    if not np.isfinite(result[["MolLogP", "MaxPartialCharge"]].to_numpy()).all():
        raise ValueError("Missing/nonfinite descriptors; no systems silently dropped")
    result["charge_group"] = np.where(result.MaxPartialCharge < 0, *GROUPS)
    result["logp_bin_index"], bins = tied_quantile_bins(result.MolLogP, 5)
    bins["weighting"] = (
        "one solute/unordered-pair system per vote after temperature medians"
    )
    return result, bins


def summarize(systems, n_bins, *, draws=2000, seed=2026):
    """Percentile CIs resampling whole solutes, jointly across all plotted cells."""
    cells = n_bins * len(GROUPS)
    solutes = sorted(systems.solute_smiles.unique())
    codes = pd.Categorical(systems.solute_smiles, categories=solutes).codes
    group_codes = pd.Categorical(systems.charge_group, categories=GROUPS).codes
    cell_codes = systems.logp_bin_index.to_numpy(int) * len(GROUPS) + group_codes
    counts = np.zeros((len(solutes), cells), dtype=int)
    positives = np.zeros_like(counts)
    np.add.at(counts, (codes, cell_codes), 1)
    np.add.at(positives, (codes, cell_codes), systems.synergy_label.to_numpy(int))
    weights = np.random.default_rng(seed).multinomial(
        len(solutes), np.full(len(solutes), 1.0 / len(solutes)), size=draws
    )
    denominators = weights @ counts
    numerators = weights @ positives
    rates = np.full(denominators.shape, np.nan)
    np.divide(numerators, denominators, out=rates, where=denominators > 0)
    rows = []
    for bin_index in range(n_bins):
        for group_index, group in enumerate(GROUPS):
            column = bin_index * len(GROUPS) + group_index
            selected = systems.loc[
                systems.logp_bin_index.eq(bin_index) & systems.charge_group.eq(group)
            ]
            finite = rates[np.isfinite(rates[:, column]), column]
            lo, hi = (
                np.quantile(finite, [0.025, 0.975]) if finite.size else (np.nan, np.nan)
            )
            rows.append(
                {
                    "logp_bin_index": bin_index,
                    "charge_group": group,
                    "n_systems": len(selected),
                    "n_solutes": selected.solute_smiles.nunique(),
                    "n_solvent_pairs": selected.pair_id.nunique(),
                    "n_positive": int(selected.synergy_label.sum()),
                    "synergy_rate": selected.synergy_label.mean(),
                    "ci_low": lo,
                    "ci_high": hi,
                    "n_bootstrap_valid": len(finite),
                }
            )
    return pd.DataFrame(rows)


def render(summary, systems, n_bins):
    setup_plotting_style()
    figure, axis = plt.subplots(figsize=(6.4, 5.2), layout="constrained")
    for group, color, marker, label in zip(
        GROUPS,
        ("#1f5fa8", "#7773cd"),
        ("o", "s"),
        (r"MaxPartialCharge $< 0$", r"MaxPartialCharge $\geq 0$"),
    ):
        data = summary.loc[summary.charge_group.eq(group)]
        x = data.logp_bin_index.to_numpy() + 1
        axis.plot(x, data.synergy_rate * 100, marker=marker, color=color, label=label)
        axis.fill_between(
            x,
            data.ci_low * 100,
            data.ci_high * 100,
            color=color,
            alpha=0.15,
            linewidth=0,
        )
    overall = systems.synergy_label.mean() * 100
    axis.axhline(overall, color="gray", ls="--", lw=1)
    axis.text(
        0.02,
        overall + 0.8,
        f"Overall {overall:.1f}%",
        ha="left",
        color="gray",
        fontsize=9,
        transform=axis.get_yaxis_transform(),
    )
    axis.set_xticks(np.arange(1, n_bins + 1), [f"Q{i + 1}" for i in range(n_bins)])
    axis.set_xlabel("Solute MolLogP quintile\n(low to high)")
    axis.set_ylabel("Synergistic systems (%)")
    upper = summary.ci_high.max() * 100
    axis.set_ylim(0, min(100, max(50, np.ceil((upper + 5) / 10) * 10)))
    axis.set_title(
        "Observed synergy by solute lipophilicity", fontsize=12, fontweight="bold"
    )
    axis.legend(frameon=False, loc="upper right", fontsize=9)
    axis.grid(axis="x", visible=False)
    axis.set_axisbelow(True)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    cohort, evidence = load_observed_cohort()
    systems, bins = add_descriptors(system_table(cohort))
    summary = summarize(systems, bins["actual_n_bins"])
    figure = render(summary, systems, bins["actual_n_bins"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for suffix in ("png", "pdf"):
        path = args.output_dir / f"experimental_descriptor_synergy_panel_b.{suffix}"
        figure.savefig(path, dpi=300)
        outputs.append(path)
    plt.close(figure)
    for name, table in (("systems", systems), ("marginal", summary)):
        path = args.output_dir / f"experimental_descriptor_synergy_{name}.csv"
        table.to_csv(path, index=False)
        outputs.append(path)
    evidence.update(
        {
            "analysis_source": {"path": __file__, "sha256": sha256_file(__file__)},
            "n_systems": len(systems),
            "n_solutes": systems.solute_smiles.nunique(),
            "n_pairs": systems.pair_id.nunique(),
            "n_positive": int(systems.synergy_label.sum()),
            "overall_prevalence": float(systems.synergy_label.mean()),
            "positive_rule": f"median across temperatures of measured log10 enhancement > {SYNERGY_TOLERANCE}",
            "descriptor_rule": "raw production RDKit MolLogP; arithmetic mean solvent MaxPartialCharge at 50:50 volume fractions; sign split at zero",
            "MolLogP_bins": bins,
            "bootstrap": {
                "draws": 2000,
                "seed": 2026,
                "unit": "whole solute",
                "interval": "pointwise 95% percentile; empty draws omitted per cell",
            },
            "interpretation": "descriptive associations; no causal charge effect or significance established; not controlled for solvent-pair composition or endpoint gap D",
            "versions": {
                name: version(name)
                for name in ("rdkit", "numpy", "pandas", "scikit-mol")
            },
            "outputs": {str(path): sha256_file(path) for path in outputs},
        }
    )
    (args.output_dir / "analysis.json").write_text(
        json.dumps(evidence, indent=2) + "\n"
    )
    print(
        f"{len(cohort):,} isotherms → {len(systems):,} systems / {systems.solute_smiles.nunique()} solutes"
    )
    print(summary.to_string(index=False))
    print(f"Overall synergy: {systems.synergy_label.mean():.4%}")


if __name__ == "__main__":
    main()
