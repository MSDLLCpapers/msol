"""Figure 4a: molecular structure, binary support and held-out predictions.

Drawn natively in the same visual language as Figure 2d and the
filtering-flow schematic.
The content mirrors
``msol.tobit.fit_multi_system_map`` and
``msol.paper_workflow.few_shot.priors.build_priors``:

* one endpoint ``logS_s`` per solvent, shared by every pair containing it;
* one ``(J0, J1)`` per solvent pair, never shared between pairs;
* exact support points enter a Gaussian term, fully dissolved (>= charged
  amount) points a Tobit ``-log Phi`` term, both with ``sigma_obs``;
* the J prior is either zero-centered Gaussian ``N(0, 3^2) / N(0, 1.5^2)``
  or the held-out MSol prediction with its uncertainty.

A held-out pair has no support rows, so its J stays at the prior mean: zero
under the zero-centered prior, the MSol estimate with it.
Both predictions are MSol Tobit fits; the zero-J held-out prediction is
log-linear between its jointly fitted endpoints, not the measured pure points.

The two curve panels plot one real solvent triangle (measured points, J-prior
support fits and both held-out Tobit-JA predictions, fitted with the production
Scenario A and D priors) from
``output/tobit_schematic_example.{csv,json}``, written by
``tobit_schematic_example.py``. Points show original exact measurements; shading
marks the region above 100 g/L artificially censored in the fit.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import AutoMinorLocator
from rdkit import Chem
from rdkit.Chem import Draw

from msol.plots import COLORS

DATA_COLOR = "#808080"
NO_PRIOR_COLOR = COLORS["axes"]
PRIOR_COLOR = COLORS["primary"]
WIDTH, HEIGHT = 21.2, 5.6
EXAMPLE_DIR = Path(__file__).resolve().parent / "output"


def load_example(directory=EXAMPLE_DIR):
    """Read the precomputed real example; this never fits or selects."""
    directory = Path(directory)
    table = pd.read_csv(directory / "tobit_schematic_example.csv")
    metadata = json.loads((directory / "tobit_schematic_example.json").read_text())
    expected = {
        ("curve", "j_prior", "A/B"),
        ("curve", "j_prior", "A/C"),
        ("curve", "no_j_prior", "B/C"),
        ("curve", "j_prior", "B/C"),
        ("support", "measured", "A/B"),
        ("support", "measured", "A/C"),
        ("query", "measured", "B/C"),
    }
    present = set(table[["kind", "series", "pair"]].itertuples(index=False, name=None))
    if not expected <= present or set(table.loc[table.kind.eq("pure"), "pair"]) != {
        "A",
        "B",
        "C",
    }:
        raise ValueError("Incomplete Figure 3a example table")
    return table, metadata


def _label(ax, x, y, s, size=10, color=None, **kwargs):
    kwargs.setdefault("ha", "center")
    kwargs.setdefault("va", "center")
    return ax.text(x, y, s, fontsize=size, color=color or COLORS["text"], **kwargs)


def style_plot_axes(ax):
    """Use the same axis typography and frame for both Figure 3 rows."""
    for label in (ax.xaxis.label, ax.yaxis.label):
        label.set_fontsize(12)
        label.set_color(COLORS["text"])
    ax.xaxis.labelpad = ax.yaxis.labelpad = 8
    ax.tick_params(
        which="major",
        labelsize=11,
        length=3.5,
        width=0.8,
        colors=COLORS["axes"],
        pad=3.5,
    )
    ax.minorticks_on()
    for axis in (ax.xaxis, ax.yaxis):
        if axis.get_scale() == "linear":
            axis.set_minor_locator(AutoMinorLocator(5))
    ax.tick_params(which="minor", length=2, width=0.6, colors=COLORS["axes"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(COLORS["axes"])
        ax.spines[side].set_linewidth(1.0)
    ax.set_axisbelow(True)
    ax.grid(False, axis="both", which="both")


def _mini_axes(ax, bounds, xlabel):
    inset = ax.inset_axes(bounds, transform=ax.transData)
    inset.set_xlim(-0.06, 1.06)
    inset.set_xticks([0, 1])
    inset.set_yticks([])
    role = "A" if xlabel == r"$f_A$" else "C"
    inset.set_xlabel(f"Volume fraction {role}")
    inset.set_ylabel(r"$\log_{10} S$ [mol/L]")
    style_plot_axes(inset)
    inset.patch.set_alpha(0)
    return inset


def _pure(inset, x, y, color=DATA_COLOR, markersize=5.5):
    inset.plot(
        x,
        y,
        marker="D",
        markersize=markersize,
        markerfacecolor="white",
        markeredgecolor=color,
        markeredgewidth=1.2,
        linestyle="none",
        zorder=5,
        clip_on=False,
    )


def _rows(table, kind, series, pair):
    rows = table.loc[
        table.kind.eq(kind) & table.series.eq(series) & table.pair.eq(pair)
    ].sort_values("x_fraction")
    values = rows.original_logS if series == "measured" else rows.logS
    return rows.x_fraction.to_numpy(float), values.to_numpy(float)


def _pure_value(table, role):
    return float(
        table.loc[table.kind.eq("pure") & table.pair.eq(role), "original_logS"].iloc[0]
    )


def _censoring_region(inset, metadata):
    if metadata.get("observation_mode") == "masked_100gL":
        limit = metadata["masking_limit_log10"]
        low, high = inset.get_ylim()
        high = max(high, limit) + max(0.22, 0.25 * (high - low))
        inset.set_ylim(low, high)
        inset.set_yticks([low, high])
        inset.axhspan(
            limit,
            high,
            facecolor=DATA_COLOR,
            alpha=0.12,
            edgecolor="none",
            zorder=0,
            label="Fully dissolved (censored)",
        )
        inset.text(
            0.5,
            0.96,
            "Fully dissolved (censored)",
            transform=inset.transAxes,
            ha="center",
            va="top",
            fontsize=8.5,
            color=COLORS["text"],
        )


def _measured(inset, x, y):
    inset.plot(x, y, "o", color=DATA_COLOR, markersize=4.6, zorder=4, clip_on=False)


def _role_label(inset, x, y, text, color, ha):
    inset.text(
        x,
        y,
        text,
        ha=ha,
        va="center",
        fontsize=9,
        color=color,
        fontweight="bold",
        clip_on=False,
    )


def _limits(inset, values, pad=0.12):
    low, high = float(np.min(values)), float(np.max(values))
    span = high - low
    limits = (
        np.array([np.floor((low - pad * span) * 10), np.ceil((high + pad * span) * 10)])
        / 10
    )
    inset.set_ylim(*limits)
    inset.set_yticks(limits)


def _draw_support(ax, table, metadata, bounds):
    """Block 1: one real solute's pure + binary support with fitted curves."""
    inset = _mini_axes(ax, bounds, r"$f_A$")
    center = bounds[0] + bounds[2] / 2
    values = []
    for pair, color in (("A/B", PRIOR_COLOR), ("A/C", COLORS["secondary"])):
        x, y = _rows(table, "curve", "j_prior", pair)
        inset.plot(x, y, color=color, linewidth=1.3)
        mx, my = _rows(table, "support", "measured", pair)
        inset.plot(
            mx,
            my,
            "o",
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.2,
            markersize=4.6,
            zorder=4,
            clip_on=False,
        )
        other = pair.split("/")[1]
        left = _pure_value(table, other)
        _pure(inset, 0, left, color=color)
        _role_label(inset, 0.04, left, other, color, "left")
        values.extend([*y, *my, left])
    right = _pure_value(table, "A")
    _pure(inset, 1, right, color=PRIOR_COLOR)
    _pure(inset, 1, right, color=COLORS["secondary"], markersize=3.0)
    _role_label(inset, 1.1, right, "A", PRIOR_COLOR, "left")
    _limits(inset, [*values, right])
    _censoring_region(inset, metadata)
    _label(
        ax,
        center,
        5.55,
        "Support systems",
        size=10.5,
        color=COLORS["title"],
    )
    names = metadata["solvent_labels"]
    _label(
        ax,
        center,
        4.98,
        f"$\\mathbf{{A}}$ {names['A']}  ·  $\\mathbf{{B}}$ {names['B']}  ·  $\\mathbf{{C}}$ {names['C']}",
        size=8.5,
    )


def _draw_structure(ax, metadata, bounds):
    molecule = Chem.MolFromSmiles(metadata["solute_smiles"])
    if molecule is None:
        raise ValueError("Invalid solute structure in schematic metadata")
    image = Draw.MolToImage(molecule, size=(600, 300))
    center = bounds[0] + bounds[2] / 2
    ax.add_artist(
        AnnotationBbox(
            OffsetImage(np.asarray(image), zoom=0.28),
            (center, 4.0),
            xycoords=ax.transData,
            frameon=False,
        )
    )
    _label(ax, center, 2.65, metadata["solute_name"], size=8, color=COLORS["title"])
    x, _, width, _ = bounds
    support_width, held_width = 0.61 * width, 0.31 * width
    held_x = x + width - held_width
    names = metadata["solvent_labels"]
    for left, box_width in ((x, support_width), (held_x, held_width)):
        ax.add_patch(
            FancyBboxPatch(
                (left, 1.05),
                box_width,
                1.15,
                boxstyle="round,pad=0.03,rounding_size=0.08",
                facecolor=to_rgba(PRIOR_COLOR, 0.08),
                edgecolor=PRIOR_COLOR,
                linewidth=0.8,
            )
        )
    _label(ax, x + support_width / 2, 1.94, "Support", size=7.5, color=PRIOR_COLOR)
    _label(
        ax,
        x + support_width / 2,
        1.48,
        f"{names['A']} / {names['B']}\n{names['A']} / {names['C']}",
        size=6.5,
        color=COLORS["axes"],
    )
    _label(ax, held_x + held_width / 2, 1.94, "Held-out", size=7.5, color=PRIOR_COLOR)
    _label(
        ax,
        held_x + held_width / 2,
        1.48,
        f"{names['B']} / {names['C']}",
        size=6.5,
        color=COLORS["axes"],
    )
    ax.annotate(
        "",
        xy=(held_x - 0.04, 1.63),
        xytext=(x + support_width + 0.04, 1.63),
        arrowprops={
            "arrowstyle": "-|>",
            "color": PRIOR_COLOR,
            "lw": 0.8,
            "mutation_scale": 6,
        },
    )


def _draw_prediction(ax, table, metadata, bounds):
    """Block 4: held-out B/C system predicted with and without the J prior."""
    inset = _mini_axes(ax, bounds, r"$f_C$")
    center = bounds[0] + bounds[2] / 2
    nx, ny = _rows(table, "curve", "no_j_prior", "B/C")
    px, py = _rows(table, "curve", "j_prior", "B/C")
    qx, qy = _rows(table, "query", "measured", "B/C")
    inset.plot(nx, ny, color=NO_PRIOR_COLOR, linewidth=1.5, linestyle=(0, (4, 2)))
    inset.plot(px, py, color=PRIOR_COLOR, linewidth=1.6)
    _measured(inset, qx, qy)
    b, c = _pure_value(table, "B"), _pure_value(table, "C")
    _pure(inset, 0, b)
    _pure(inset, 1, c)
    _role_label(inset, -0.1, b, "B", PRIOR_COLOR, "right")
    _role_label(inset, 1.1, c, "C", PRIOR_COLOR, "left")
    _limits(inset, [*ny, *py, *qy, b, c], pad=0.3)
    _censoring_region(inset, metadata)
    peak = int(np.argmax(py))
    inset.annotate(
        "J prior\n(MSol Tobit)",
        xy=(px[peak], py[peak]),
        xytext=(0, 7),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=PRIOR_COLOR,
    )
    middle = len(nx) * 3 // 5
    inset.annotate(
        "no J prior\n(MSol Tobit)",
        xy=(nx[middle], ny[middle]),
        xytext=(0, -7),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=8.5,
        color=NO_PRIOR_COLOR,
    )
    _label(ax, center, 5.55, "Held out system", size=10.5, color=COLORS["title"])
    names = metadata["solvent_labels"]
    _label(
        ax,
        center,
        4.98,
        f"$\\mathbf{{B}}$ {names['B']}  ·  $\\mathbf{{C}}$ {names['C']}",
        size=8.5,
    )


def draw_tobit_schematic(ax: plt.Axes, example=None, *, columns=None) -> None:
    """Draw the full Figure 3a schematic into ``ax`` (axis frame removed).

    ``example`` is ``(table, metadata)`` from :func:`load_example`.
    ``columns`` gives the three bottom panels' (left, width) figure fractions.
    """
    table, metadata = load_example() if example is None else example
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.set_aspect("auto")
    ax.axis("off")
    if columns is None:
        columns = ((0.075, 0.24), (0.415, 0.24), (0.755, 0.24))
    left, middle, right = columns
    structure = (left[0] * WIDTH, 1.15, left[1] * WIDTH, 3.65)
    support = (middle[0] * WIDTH, 1.15, middle[1] * WIDTH, 3.65)
    prediction = (right[0] * WIDTH, 1.15, right[1] * WIDTH, 3.65)
    _draw_structure(ax, metadata, structure)
    _draw_support(ax, table, metadata, support)
    _draw_prediction(ax, table, metadata, prediction)
