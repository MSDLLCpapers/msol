"""Figure S2: render paired in-sample JA coordinate diagnostics from validated CSV reports.

No model loading, fitting, database access or historical report ingestion. The
48-row numerical SI table and endpoint drift artifact are copied alongside the
fixed/fitted joint OLS/Tobit comparison panels for author integration.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from msol.plots import COLORS, setup_plotting_style


def read_analysis(analysis_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = pd.read_csv(analysis_dir / "fraction_fit_comparison.csv")
    drift = pd.read_csv(analysis_dir / "endpoint_drift.csv")
    key = ["cohort", "endpoint_mode", "loss", "n_j", "scoring_subset"]
    required = set(key) | {
        "n_eligible_systems",
        "n_paired_scored_systems",
        "median_rmse_log_volume",
        "median_rmse_log_mole",
    }
    if required.difference(summary.columns):
        raise ValueError(
            f"fraction summary missing columns: {sorted(required.difference(summary.columns))}"
        )
    if len(summary) != 48 or summary.duplicated(key).any():
        raise ValueError(
            "expected the original 48 unique subgroup/endpoint/loss/subset summary selections"
        )
    if (
        len(drift) != 16
        or drift.duplicated(["cohort", "fraction_type", "endpoint_side"]).any()
    ):
        raise ValueError("expected 16 paired fitted scalar OLS endpoint-drift rows")
    return summary, drift


def main(
    analysis_dir: Path = Path("data/08_reporting/paper_readiness/fraction_comparison"),
    output_dir: Path = Path("paper/figures/output"),
) -> None:
    summary, drift = read_analysis(Path(analysis_dir))
    setup_plotting_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    labels = ["All\nOLS", "All\nTobit", "Water\nOLS", "Water\nTobit"]
    for panel, mode in zip(axes, ("fixed", "fitted")):
        rows = []
        for cohort in ("All", "Water"):
            for loss in ("ols", "tobit"):
                selected = summary.loc[
                    (summary["cohort"] == cohort)
                    & (summary["endpoint_mode"] == mode)
                    & (summary["loss"] == loss)
                    & (summary["n_j"] == 2)
                    & (summary["scoring_subset"] == "uncensored_binary")
                ]
                if len(selected) != 1:
                    raise ValueError(f"missing joint {mode}/{loss}/{cohort} summary")
                rows.append(selected.iloc[0])
        x = np.arange(len(rows))
        for offset, coordinate, color in (
            (-0.18, "volume", COLORS["primary"]),
            (0.18, "mole", COLORS["tertiary_1"]),
        ):
            values = np.array([row[f"median_rmse_log_{coordinate}"] for row in rows])
            for i, value in enumerate(values):
                if np.isfinite(value):
                    panel.bar(
                        x[i] + offset,
                        value,
                        width=0.34,
                        color=color,
                        label=coordinate.capitalize() if i == 0 else None,
                    )
                else:
                    panel.text(
                        x[i] + offset,
                        0,
                        "n/a",
                        rotation=90,
                        va="bottom",
                        ha="center",
                        fontsize=8,
                        color=color,
                    )
        panel.set_xticks(x, labels)
        panel.set_title(
            f"{'(a)' if mode == 'fixed' else '(b)'} {mode.capitalize()} pure endpoints",
            loc="left",
            fontsize=14,
        )
        panel.set_ylim(bottom=0)
        panel.spines[["top", "right"]].set_visible(False)
        panel.grid(axis="y", alpha=0.2)
        panel.set_axisbelow(True)
        for i, row in enumerate(rows):
            panel.text(
                i,
                -0.19,
                f"N={int(row['n_paired_scored_systems'])}/{int(row['n_eligible_systems'])}",
                transform=panel.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=9,
            )
    axes[0].set_ylabel("Median uncensored-binary\nlog$_{10}$ RMSE (g/L)", fontsize=11)
    # Explicit handles keep a missing/empty Water subgroup from altering the key.
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLORS["primary"]),
        plt.Rectangle((0, 0), 1, 1, color=COLORS["tertiary_1"]),
    ]
    fig.legend(
        handles,
        ["Volume fraction", "Mole fraction"],
        loc="upper center",
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.5,
        0.015,
        "In-sample source/isotherm systems; N = paired finite-scored / eligible systems. No error bars.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 0.91))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(
            output_dir / f"fraction_fit_comparison.{extension}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(fig)
    summary.to_csv(output_dir / "fraction_si_table.csv", index=False)
    drift.to_csv(output_dir / "fraction_endpoint_drift.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        default=Path("data/08_reporting/paper_readiness/fraction_comparison"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("paper/figures/output"))
    main(**vars(parser.parse_args()))
