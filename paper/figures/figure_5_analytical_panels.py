"""Axes-only rendering of the supplied J0-only analytical producer's panels.

The caller owns figure creation, axes positions, typography, and panel letters.
Tables follow ``figure_5_analytical.summarize``; no fitting or file I/O
is performed here. The original symmetric pair map and lower-triangle extent
cohort are deliberately distinct views of the same supported solvent pairs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox
from scipy.stats import spearmanr

THRESHOLDS = (1.05, 1.5, 2.0)
RATE_THRESHOLD = 1.2
MIN_SOLUTES = 5
PRIMARY = "#1f5fa8"
GRID = "#d1d5db"
RATE_CMAP = LinearSegmentedColormap.from_list(
    "figure4_analytical_rate", ["#cfe0f3", "#9dc1e6", "#5a8fcb", PRIMARY, "#12335f"]
)


def draw_prevalence(ax, table: pd.DataFrame) -> None:
    """Draw original equal-width endpoint-gap prevalence and Wilson intervals."""
    if table.empty:
        ax.text(
            0.5,
            0.5,
            "No endpoint-gap bins with at least five systems",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    else:
        x = np.arange(len(table))
        for threshold, color in zip(THRESHOLDS, (PRIMARY, "#8c564b", "#d66b00")):
            y = table[f"P>{threshold:g}"].to_numpy(float)
            lo = table[f"lo>{threshold:g}"].to_numpy(float)
            hi = table[f"hi>{threshold:g}"].to_numpy(float)
            ax.plot(
                x,
                y,
                "o-",
                color=color,
                lw=1.8,
                ms=5,
                label=rf"$S_{{max}}/S_{{endpoint}} > {threshold:g}$",
            )
            ax.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0)
        labels = []
        for lo, hi, count in zip(table["D_lo"], table["D_hi"], table["N"]):
            interval = f"{lo:.1f}–{hi:.1f}" if np.isfinite(hi) else f"> {lo:.1f}"
            labels.append(f"{interval}\nN={int(count)}")
        ax.set_xticks(x, labels)
        ax.set_xlim(-0.5, len(table) - 0.5)
        ax.legend(loc="upper right", frameon=False)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel(r"Endpoint divergence, $D = |\log_{10} S_1 - \log_{10} S_2|$")
    ax.set_ylabel(r"$P(\mathrm{synergy})$")
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.5)


def draw_pairs(ax, cax, hm: dict):
    """Draw both symmetric halves, keeping supplied axis order and support.

    ``visible`` is intentionally not used as the image mask: it contains only
    the strict lower triangle for counting/correlation in the original code.
    The explicit colorbar axes prevents colorbar creation from resizing ax.
    """
    labels = [str(solvent)[:18] for solvent in hm["axis"]]
    if not labels:
        ax.text(
            0.5,
            0.5,
            "No qualifying solvent pairs",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        cax.set_axis_off()
        return None
    rate = np.asarray(hm["rate"], dtype=float)
    support = np.asarray(hm["n_solutes"]) >= hm.get("min_solutes", MIN_SOLUTES)
    masked = np.ma.masked_where(~np.isfinite(rate) | ~support, rate)
    cmap = RATE_CMAP.copy()
    cmap.set_bad("#eeeeee")
    image = ax.imshow(masked, cmap=cmap, aspect="equal", origin="upper")
    k = len(labels)
    ax.set_xticks(np.arange(k), labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(k), labels)
    ax.set_xlabel("Solvent 1")
    ax.set_ylabel("Solvent 2")
    for i in range(k):
        ax.add_patch(
            Rectangle(
                (i - 0.5, i - 0.5),
                1,
                1,
                facecolor="white",
                edgecolor=GRID,
                hatch="///",
                lw=0.5,
            )
        )
    ax.set_xticks(np.arange(-0.5, k, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, k, 1), minor=True)
    ax.grid(False)
    ax.grid(which="minor", color="white", lw=0.5)
    ax.tick_params(which="minor", length=0)
    colorbar = ax.figure.colorbar(image, cax=cax)
    colorbar.outline.set_edgecolor(GRID)
    colorbar.outline.set_linewidth(0.8)
    colorbar.set_label(rf"$P(R > {hm.get('syn_cut', RATE_THRESHOLD):g})$")
    return image


def _place_pair_labels(ax, xs, ys, texts, obstacles) -> None:
    """Place original top-rate labels in display coordinates with leader lines.

    This is the producer's greedy ring search. Call only after axes positions
    are final: the geometry is resolved against the caller's existing canvas.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = ax.get_window_extent(renderer)
    radius = 0.5 * np.sqrt(50.0) * fig.dpi / 72 + 1
    marker_boxes = [
        Bbox.from_extents(px - radius, py - radius, px + radius, py + radius)
        for px, py in ax.transData.transform(obstacles)
    ]
    placed = []
    radii = (14, 22, 32, 44, 58, 75, 95, 120, 150, 185, 225)
    angles = np.deg2rad([30, 0, 60, 330, 90, 300, 150, 180, 120, 210, 270, 240])
    anchors = ax.transData.transform(np.column_stack([xs, ys]))
    crowd = [np.sum(np.hypot(*(anchors - anchor).T) < 60) for anchor in anchors]
    fixed = [
        i
        for i, text in enumerate(texts)
        if frozenset(text.split(" / ")) == frozenset(("MTBE", "methanol"))
    ]
    order = fixed + [i for i in np.argsort(crowd)[::-1] if i not in fixed]

    def overlaps(box, others):
        return any(
            box.x0 < other.x1
            and box.x1 > other.x0
            and box.y0 < other.y1
            and box.y1 > other.y0
            for other in others
        )

    for i in order:
        label = ax.annotate(
            texts[i],
            (xs[i], ys[i]),
            xytext=(0, 0),
            textcoords="offset points",
            fontsize=7,
            zorder=7,
            bbox=dict(
                boxstyle="round,pad=0.2", fc="white", ec="0.7", alpha=0.95, lw=0.6
            ),
        )
        best = None
        if i in fixed:
            # Requested figure placement: equal point offsets give a 45° leader.
            label.set_position((16, 16))
            label.set_ha("left")
            label.set_va("bottom")
            best = (16, 16, "left", "bottom", label.get_window_extent(renderer))
        for r in () if best is not None else radii:
            for angle in angles:
                c, s = np.cos(angle), np.sin(angle)
                label.set_ha("left" if c > 0.3 else "right" if c < -0.3 else "center")
                label.set_va("bottom" if s > 0.3 else "top" if s < -0.3 else "center")
                label.set_position((r * c, r * s))
                box = label.get_window_extent(renderer)
                box = Bbox.from_extents(box.x0 - 3, box.y0 - 3, box.x1 + 3, box.y1 + 3)
                inside = (
                    box.x0 >= bounds.x0
                    and box.x1 <= bounds.x1
                    and box.y0 >= bounds.y0
                    and box.y1 <= bounds.y1
                )
                if (
                    inside
                    and not overlaps(box, placed)
                    and not overlaps(box, marker_boxes)
                ):
                    best = (r * c, r * s, label.get_ha(), label.get_va(), box)
                    break
            if best is not None:
                break
        if best is None:
            # Preserve the producer's outer-ring fallback rather than silently
            # dropping any of the selected pair labels.
            for angle in angles:
                c, s = np.cos(angle), np.sin(angle)
                label.set_ha("left" if c > 0.3 else "right" if c < -0.3 else "center")
                label.set_va("bottom" if s > 0.3 else "top" if s < -0.3 else "center")
                label.set_position((radii[-1] * c, radii[-1] * s))
                box = label.get_window_extent(renderer)
                if not overlaps(box, placed):
                    best = (
                        radii[-1] * c,
                        radii[-1] * s,
                        label.get_ha(),
                        label.get_va(),
                        box,
                    )
                    break
            if best is None:
                best = (
                    radii[-1],
                    radii[-1],
                    "left",
                    "bottom",
                    label.get_window_extent(renderer),
                )
        x, y, ha, va, box = best
        placed.append(box)
        label.remove()
        ax.annotate(
            texts[i],
            (xs[i], ys[i]),
            xytext=(x, y),
            textcoords="offset points",
            ha=ha,
            va=va,
            zorder=7,
            fontsize=7,
            bbox=dict(
                boxstyle="round,pad=0.2", fc="white", ec="0.7", alpha=0.95, lw=0.6
            ),
            arrowprops=dict(
                arrowstyle="-",
                color="0.45",
                lw=0.7,
                shrinkA=0,
                shrinkB=6,
                relpos=(0, 0) if i in fixed else (0.5, 0.5),
            ),
        )


def draw_extent(ax, tab: pd.DataFrame):
    """Draw original supported unordered pairs and calculate their Spearman rho.

    Returns the calculated correlation (NaN for fewer than two pairs), making
    it available for the caller's downstream evidence without a pinned value.
    """
    rho = np.nan
    ax.set_xlabel(rf"Synergy rate, $P(R > {RATE_THRESHOLD:g})$")
    ax.set_ylabel(r"Synergy extent, median $\log_{10} R$")
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.5)
    if tab.empty:
        ax.text(
            0.5,
            0.5,
            "No qualifying solvent pairs",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        return rho
    xs = tab["P_syn"].to_numpy(float)
    ys = tab["med_logR"].to_numpy(float)
    ax.scatter(
        xs,
        ys,
        s=28,
        c=PRIMARY,
        edgecolors="#12335f",
        linewidths=0.5,
        alpha=0.88,
        zorder=5,
    )
    selected = sorted(np.argsort(xs)[::-1][: min(15, len(xs))].tolist())
    labels = (
        tab["solvent_1"].astype(str) + " / " + tab["solvent_2"].astype(str)
    ).to_numpy()
    _place_pair_labels(
        ax,
        xs[selected],
        ys[selected],
        [str(labels[i])[:28] for i in selected],
        np.column_stack([xs, ys]),
    )
    if len(tab) >= 2:
        rho = float(spearmanr(xs, ys).statistic)
        ax.text(
            0.04,
            0.76,
            rf"Spearman $\rho = {rho:+.2f}$" + "\n" + f"$N = {len(tab)}$ pairs",
            transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=GRID, alpha=0.92),
        )
    return rho
