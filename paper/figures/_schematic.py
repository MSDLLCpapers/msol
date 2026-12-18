"""Shared boxes-and-arrows schematic primitives for the paper figures.

The helpers draw onto a caller-supplied ``Axes`` at caller-supplied data
coordinates.
"""

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from msol.plots import COLORS

# Dark-to-brand-blue gradient stops, matching the reference deck's pill boxes
# (accent1 lumMod 50% -> lumMod 75%).
PILL_DARK = "#174a85"
PILL_LIGHT = COLORS["primary"]
PILL_OUT_DARK = COLORS["secondary"]
PILL_OUT_LIGHT = "#dbe8f6"
# Faint blue tint used for the light end of each input chip's gradient.
CHIP_TINT = "#eaf1fa"
# Muted gray-to-red gradient for a "discarded"/excluded branch pill.
PILL_DISCARD_DARK = "#8c3a3a"
PILL_DISCARD_LIGHT = "#c98f8f"


def gradient_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    c0: str,
    c1: str,
    rounding_size: float,
    edgecolor: str | None = None,
    linewidth: float = 0.0,
    shadow: bool = True,
    zorder: int = 2,
) -> FancyBboxPatch:
    """Draw a rounded box with a diagonal two-tone gradient fill (matching the
    source deck's ``accent1`` linear gradient, dark ``c0`` to light ``c1``,
    at roughly the deck's ~20 degree angle) and an optional soft drop shadow;
    return the patch (usable as a clip path for text/further art)."""
    if shadow:
        shadow_patch = FancyBboxPatch(
            (x + 0.045, y - 0.045),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={rounding_size}",
            facecolor="#000000",
            edgecolor="none",
            alpha=0.14,
            mutation_aspect=1,
            zorder=zorder - 0.1,
        )
        ax.add_patch(shadow_patch)
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={rounding_size}",
        facecolor="none",
        edgecolor="none",
        mutation_aspect=1,
        zorder=zorder,
    )
    ax.add_patch(patch)
    n = 128
    xx, yy = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    diag = (xx + 0.4 * yy) / 1.4  # ~20 degree diagonal gradient, like the source deck
    cmap = mcolors.LinearSegmentedColormap.from_list("box", [c0, c1])
    im = ax.imshow(
        diag,
        extent=(x, x + w, y, y + h),
        origin="lower",
        cmap=cmap,
        aspect="auto",
        zorder=zorder,
    )
    im.set_clip_path(patch)
    if edgecolor is not None and linewidth > 0:
        edge_patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={rounding_size}",
            facecolor="none",
            edgecolor=edgecolor,
            linewidth=linewidth,
            mutation_aspect=1,
            zorder=zorder + 0.1,
        )
        ax.add_patch(edge_patch)
    return patch


def pill(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    c0: str,
    c1: str,
    text_color: str = "white",
    fontsize: float = 11,
) -> tuple[float, float, float, float]:
    """Draw a stadium-shaped ("pill") box with a diagonal two-tone gradient
    fill and a soft drop shadow, and a centered bold label; return its bbox."""
    gradient_box(ax, x, y, w, h, c0, c1, rounding_size=h / 2, zorder=2)
    ax.text(
        x + w / 2,
        y + h / 2,
        label,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=text_color,
        zorder=3,
    )
    return x, y, w, h


def chip(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    subtitle: str | None = None,
) -> tuple[float, float, float, float]:
    """Small light rounded 'input' chip above a pill (matches the reference
    icon boxes), with a subtle white-to-blue-tint gradient fill and a soft
    drop shadow so it reads as part of the same visual family as the pills.
    ``subtitle`` adds a smaller italic gray second line, used to note *where*
    a value comes from (e.g. which model/measurement)."""
    gradient_box(
        ax,
        x,
        y,
        w,
        h,
        c0="#ffffff",
        c1=CHIP_TINT,
        rounding_size=0.1,
        edgecolor=COLORS["primary"],
        linewidth=1.3,
        zorder=2,
    )
    ax.text(
        x + w / 2,
        y + h / 2 + (0.13 if subtitle else 0),
        label,
        ha="center",
        va="center",
        fontsize=8.5,
        color=COLORS["title"],
        zorder=3,
    )
    if subtitle:
        ax.text(
            x + w / 2,
            y + h / 2 - 0.16,
            subtitle,
            ha="center",
            va="center",
            fontsize=7,
            style="italic",
            color=COLORS["subtitle"],
            zorder=3,
        )
    return x, y, w, h


def curved_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    rad: float = -0.3,
    color: str | None = None,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.6,
            color=color or COLORS["primary"],
        )
    )


def straight_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str | None = None,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=16,
            linewidth=1.8,
            color=color or COLORS["axes"],
        )
    )


def section_header(ax: plt.Axes, x0: float, x1: float, y: float, label: str) -> None:
    ax.text(
        x0,
        y + 0.18,
        label,
        ha="left",
        va="bottom",
        fontsize=12.5,
        fontweight="bold",
        color=COLORS["title"],
    )
    ax.plot(
        [x0, x1], [y, y], color=COLORS["grid"], linewidth=1.2, solid_capstyle="butt"
    )
