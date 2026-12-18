"""Observed synergy prevalence by solvent descriptor cosine and solute MolLogP.

Read registered downstream tables only; preserve the preceding panel-b systems,
quintiles and synergy labels. No fitting, prediction or manuscript replacement.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figure_5 import COSINE_EDGES, COSINE_LABELS, DEFAULT_SIMILARITY
from matplotlib.colors import LinearSegmentedColormap

from msol.paper_workflow.provenance import sha256_file
from msol.plots import setup_plotting_style

SYSTEM_DIR = Path(
    "data/08_reporting/paper_readiness/experimental_descriptor_synergy_20261116"
)
OUTPUT_DIR = Path("data/08_reporting/paper_readiness/experimental_cosine_logp_20261116")


def load_inputs():
    system_meta_path = SYSTEM_DIR / "analysis.json"
    cosine_meta_path = DEFAULT_SIMILARITY / "similarity_analysis.json"
    system_meta = json.loads(system_meta_path.read_text())
    cosine_meta = json.loads(cosine_meta_path.read_text())
    system_path = SYSTEM_DIR / "experimental_descriptor_synergy_systems.csv"
    pair_record = cosine_meta["outputs"]["similarity_pair_cosines.csv"]
    pair_path = Path(pair_record["path"])
    bindings = {
        "systems": {
            "path": str(system_path),
            "sha256": system_meta["outputs"][str(system_path)],
        },
        "pairs": pair_record,
        "system_metadata": {
            "path": str(system_meta_path),
            "sha256": sha256_file(system_meta_path),
        },
        "cosine_metadata": {
            "path": str(cosine_meta_path),
            "sha256": sha256_file(cosine_meta_path),
        },
    }
    # Require both upstream reports to bind the same unchanged measured inputs.
    for key in ("analysis_snapshot", "analysis_intake", "isotherms", "audit"):
        left, right = system_meta["inputs"][key], cosine_meta["inputs"][key]
        if left["sha256"] != right["sha256"]:
            raise ValueError(f"Upstream reports disagree on {key}")
        bindings[key] = left
    for record in bindings.values():
        if sha256_file(record["path"]) != record["sha256"]:
            raise ValueError(f"Registered input hash mismatch: {record['path']}")
    return pd.read_csv(system_path), pd.read_csv(pair_path), system_meta, bindings


def summarize_heatmap(systems, pairs, n_logp_bins):
    """Keep every system, including negative labels, and every empty grid cell."""
    if systems.duplicated(["solute_smiles", "pair_id"]).any():
        raise ValueError("Duplicate solute/pair systems")
    analysis = systems.merge(
        pairs[["pair_id", "signed_cosine"]],
        on="pair_id",
        how="left",
        validate="many_to_one",
    )
    analysis["cosine_bin"] = pd.cut(
        analysis.signed_cosine, COSINE_EDGES, labels=False, include_lowest=True
    )
    if analysis.cosine_bin.isna().any():
        raise ValueError("Missing/nonfinite/out-of-range solvent-pair cosine")
    analysis["cosine_bin"] = analysis.cosine_bin.astype(int)
    rows = []
    for y in range(n_logp_bins):
        for x in range(len(COSINE_LABELS)):
            cell = analysis.loc[
                analysis.logp_bin_index.eq(y) & analysis.cosine_bin.eq(x)
            ]
            rows.append(
                {
                    "logp_bin_index": y,
                    "cosine_bin": x,
                    "cosine_lower": COSINE_EDGES[x],
                    "cosine_upper": COSINE_EDGES[x + 1],
                    "n_systems": len(cell),
                    "n_solutes": cell.solute_smiles.nunique(),
                    "n_pairs": cell.pair_id.nunique(),
                    "n_positive": int(cell.synergy_label.sum()),
                    "prevalence": float(cell.synergy_label.mean())
                    if len(cell)
                    else np.nan,
                }
            )
    return analysis, pd.DataFrame(rows)


def render(cells, systems, n_logp_bins):
    setup_plotting_style()
    figure, axis = plt.subplots(figsize=(7.2, 5.5), layout="constrained")
    grid = cells.pivot(
        index="logp_bin_index", columns="cosine_bin", values="prevalence"
    ).to_numpy(float)
    cmap = LinearSegmentedColormap.from_list(
        "observed_synergy", ["#eef3fa", "#6b9fd4", "#1f5fa8", "#12335f"]
    )
    cmap.set_bad("#eeeeee")
    image = axis.imshow(
        np.ma.masked_invalid(grid * 100),
        origin="lower",
        aspect="auto",
        cmap=cmap,
        vmin=0,
        vmax=100,
    )
    for row in cells.itertuples():
        label = (
            f"{row.prevalence:.0%}\n$n$={row.n_systems:,}"
            if row.n_systems
            else "No data"
        )
        axis.text(
            row.cosine_bin,
            row.logp_bin_index,
            label,
            ha="center",
            va="center",
            fontsize=10,
            color="white" if row.prevalence >= 0.55 else "black",
        )
    medians = systems.groupby("logp_bin_index").MolLogP.median()
    axis.set_xticks(np.arange(len(COSINE_LABELS)), COSINE_LABELS, fontsize=9)
    axis.set_yticks(
        np.arange(n_logp_bins),
        [f"Q{i + 1}\nmedian {medians.loc[i]:.2f}" for i in range(n_logp_bins)],
        fontsize=9,
    )
    axis.set_xlabel("Solvent descriptor cosine similarity", color="black")
    axis.set_ylabel("Solute MolLogP quintile", color="black")
    axis.set_title("Observed synergy prevalence", fontsize=13, fontweight="bold")
    axis.grid(False)
    axis.set_xticks(np.arange(-0.5, len(COSINE_LABELS), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, n_logp_bins, 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=1)
    axis.tick_params(which="minor", bottom=False, left=False)
    figure.colorbar(
        image, ax=axis, label="Synergistic systems (%)", ticks=[0, 25, 50, 75, 100]
    )
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    systems, pairs, metadata, bindings = load_inputs()
    n_bins = metadata["MolLogP_bins"]["actual_n_bins"]
    analysis, cells = summarize_heatmap(systems, pairs, n_bins)
    figure = render(cells, systems, n_bins)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for suffix in ("png", "pdf"):
        path = args.output_dir / f"cosine_logp_heatmap.{suffix}"
        figure.savefig(path, dpi=300)
        outputs.append(path)
    plt.close(figure)
    for name, table in (("systems", analysis), ("cells", cells)):
        path = args.output_dir / f"{name}.csv"
        table.to_csv(path, index=False)
        outputs.append(path)
    evidence = {
        "inputs": bindings,
        "analysis_source": {"path": __file__, "sha256": sha256_file(__file__)},
        "n_systems": len(analysis),
        "n_solutes": analysis.solute_smiles.nunique(),
        "n_positive": int(analysis.synergy_label.sum()),
        "positive_rule": metadata["positive_rule"],
        "weighting": "one solute/unordered-pair system after temperature-median enhancement",
        "cosine_rule": "registered signed dot product of median-imputed, unique-solvent-standardized, L2-normalized descriptor vectors",
        "cosine_edges": COSINE_EDGES,
        "MolLogP_bins": metadata["MolLogP_bins"],
        "cell_annotations": "n counts systems, not temperatures; empty cells are missing, not zero",
        "interpretation": "descriptive prevalence, no significance or causal claim; sparse high-cosine cells; no endpoint-D adjustment",
        "outputs": {str(path): sha256_file(path) for path in outputs},
    }
    (args.output_dir / "analysis.json").write_text(
        json.dumps(evidence, indent=2) + "\n"
    )
    print(cells.to_string(index=False))
    print(
        f"Retained {len(analysis):,} systems; {int(analysis.synergy_label.sum())} positive."
    )


if __name__ == "__main__":
    main()
