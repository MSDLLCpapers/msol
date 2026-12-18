// Shared parts for the conceptual Figure 1. Units: pt at final size.
// Colours and type follow the paper's matplotlib theme (src/msol/plots.py COLORS, Invention font).

export const K = {
  blue: '#1f5fa8', blueTint: '#e8f0f9', // MSol (COLORS.primary)
  orange: '#e08a1e', orangeTint: '#fcf1e2', // Fusion Cycle / Thermo-ML (COLORS.tertiary_1)
  axes: '#777777', // COLORS.axes: axis lines, connectors, Direct-ML
  text: '#8C8C8C', // COLORS.text: secondary labels
  title: '#000000', // COLORS.title: primary labels
  greyTint: '#f3f3f3', rule: '#d4d4d4', // COLORS.grid
};
export const FONT = 'Invention, Arial, Helvetica, sans-serif';

// Illustrative Jouyban-Acree curve in volume fraction v1. Arbitrary declared values, not data.
const JA = { l1: -1.7, l2: -2.5, j0: 4.0, j1: 1.5 };
const ja = (v) => v * JA.l1 + (1 - v) * JA.l2 + v * (1 - v) * (JA.j0 + JA.j1 * (2 * v - 1));
const trace = (fn, n = 80) => Array.from({ length: n + 1 }, (_, i) => fn(i / n));

// Molecular inputs: RDKit skeletal formulas (tools/molecule.py), drawn once.
export async function inputs(L, p, x, y, w, h, o = {}) {
  L.rect(p, x, y, w, h, { r: 3, fill: K.greyTint, stroke: 'none' });
  L.text(p, x + w / 2, y + 10, 'Inputs', { anchor: 'middle', size: 7, weight: 'bold', color: K.title });
  const sw = o.solute ?? 52, iw = o.ipa ?? 26, cx = x + w / 2, gap = o.gap ?? 12;
  // RDKit canvases: solute 260 x 220, isopropanol 140 x 120 (tools/molecule.py --width/--height).
  const sh = (sw * 220) / 260, ih = (iw * 120) / 140;
  const content = sh + 8 + gap + ih + 8 + gap + 7;
  let yy = y + 16 + Math.max(0, (h - 16 - content) / 2);
  await L.svgFile(p, '/figure/art/solute_3asa.svg', cx - sw / 2, yy, sw);
  yy += sh + 1;
  L.text(p, cx, yy, 'Solute', { anchor: 'middle', size: 6, valign: 'top', color: K.text });
  yy += 7 + gap;
  await L.svgFile(p, '/figure/art/solvent_ipa.svg', x + w * 0.29 - iw / 2, yy, iw);
  L.text(p, x + w * 0.73, yy + ih * 0.62, 'H_{2}O', { anchor: 'middle', size: 7.5, color: K.title });
  yy += ih + 1;
  L.text(p, x + w * 0.29, yy, 'Solvent 1', { anchor: 'middle', size: 6, valign: 'top', color: K.text });
  L.text(p, x + w * 0.73, yy, 'Solvent 2', { anchor: 'middle', size: 6, valign: 'top', color: K.text });
  L.text(p, cx, yy + 7 + gap, '+ temperature *T*', { anchor: 'middle', size: 6, valign: 'top', color: K.text });
  return [x + w, y + h / 2];
}

// Mini output axes: log S against v1. mode 'points' (pointwise queries) or 'curve' (whole curve).
export function miniPlot(L, p, x, y, w, h, o = {}) {
  const yr = [-2.75, -0.8], X = (v) => x + v * w, Y = (s) => y + h - ((s - yr[0]) / (yr[1] - yr[0])) * h;
  const ax = { stroke: K.axes, width: 0.5 };
  L.line(p, [x, y + h], [x + w + 2, y + h], ax);
  L.line(p, [x, y + h], [x, y - 2], ax);
  L.text(p, x + w / 2, y + h + 2.5, '*v*_{1}', { anchor: 'middle', size: 6, valign: 'top', color: K.text });
  L.text(p, x - 3, y + h / 2, 'log *S*', { anchor: 'middle', size: 6, rotate: -90, valign: 'bottom', color: K.text });
  const c = o.color ?? K.blue;
  if (o.mode === 'points') {
    for (let i = 0; i < 7; i++) { const v = 0.08 + i * 0.14; L.circle(p, X(v), Y(ja(v)), 1.3, { fill: c, stroke: 'none' }); }
  } else {
    L.polyline(p, trace((v) => [X(v), Y(ja(v))]), { stroke: c, width: 1.2 });
    for (const v of [0, 1]) L.circle(p, X(v), Y(ja(v)), 1.9, { fill: c, stroke: '#fff', width: 0.4 });
  }
}

export const laneName = (L, p, x, y, str, color) => L.text(p, x, y, str, { size: 7.5, weight: 'bold', color });

// Outline box with coloured stroke and a pale fill; label inside.
export const block = (L, p, x, y, w, h, label, color, tint, o = {}) =>
  L.box(p, x, y, w, h, label, { fill: tint, stroke: color, width: 0.6, r: 2.2, size: o.size ?? 7, color: o.textColor ?? K.title, ...o });

export const arrow = (L, p, a, b, color = K.axes, o = {}) => L.arrow(p, a, b, { stroke: color, width: 0.6, head: 3.2, ...o });
