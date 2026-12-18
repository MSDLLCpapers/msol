# Figure 1 (conceptual figure)

`figure/figure.js` and `figure/parts.js` are the drawing source for Figure 1. They
target an external vector layout tool (the `F`/`L` drawing API) that is not
included in this repository, so the figure cannot be re-rendered from these
files alone. `conceptual_figure.pdf` is the figure as used in the paper, and
`figure/out/` holds the layout manifest and a thumbnail from that render.

The source uses the repository's blue and orange palette; the PDF, manifest and
thumbnail keep the paper's original colours.
