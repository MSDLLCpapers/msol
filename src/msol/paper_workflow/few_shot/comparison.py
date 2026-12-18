"""Data-only Figure 2 comparison summaries and Tukey inputs."""

import logging

import pandas as pd

from msol.metrics import mean_ci, tukey_multiple_comparison
from msol.paper_workflow.evaluation import COUNT_KEYS, few_shot_metrics

logger = logging.getLogger(__name__)
MODEL_ORDER = ["MSol-FS", "Fusion Cycle Ref-Ens", "UNIFAC", "Lovette", "Log-Linear"]
METRIC_KEYS = ["spearman", "rmse_log", "rmse_g_l", "synergy_balanced_accuracy"]


def build_per_seed_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    """Score each model/solute resampling unit, excluding pure support."""
    rows = []
    for (series, seed), group in pred.groupby(["series", "seed"], sort=False):
        metrics = few_shot_metrics(group)
        if metrics["n_points"]:
            rows.append(
                {
                    "model": series,
                    "seed": int(seed),
                    **{key: metrics[key] for key in METRIC_KEYS + COUNT_KEYS},
                }
            )
    return pd.DataFrame(rows)


def _seed_series(per_seed, model, metric):
    return per_seed.loc[per_seed.model.eq(model)].set_index("seed")[metric]


def summarize(per_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODEL_ORDER:
        if model not in per_seed.model.unique():
            continue
        for metric in METRIC_KEYS:
            mean, half = mean_ci(
                _seed_series(per_seed, model, metric).to_numpy(dtype=float)
            )
            rows.append(dict(model=model, metric=metric, mean=mean, ci_half_width=half))
    return pd.DataFrame(rows)


def multi_comparison_frame(per_seed: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    for metric in METRIC_KEYS:
        comparison = tukey_multiple_comparison(
            {
                model: _seed_series(per_seed, model, metric).to_numpy(dtype=float)
                for model in models
            },
            higher_is_better=not metric.startswith("rmse"),
        )
        for _, row in comparison.iterrows():
            logger.info(
                "Tukey HSD [%s] %-20s half_width=%.4g letters=%s",
                metric,
                row["model"],
                row["simultaneous_half_width"],
                row["letters"],
            )
        comparison.insert(0, "metric", metric)
        if not comparison.empty:
            rows.append(comparison)
    return (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(
            columns=["metric", "model", "simultaneous_half_width", "letters"]
        )
    )
