// Conceptual Figure 1: three routes to binary-solvent solubility on one template (prior work vs MSol).
// Hero: none, a method-positioning diagram with no physical object; route=flat (P25, P30 "when not").
import { K, FONT, inputs, miniPlot, laneName, block, arrow } from './parts.js';

export const figure = { width: 183, height: 72, name: 'conceptual_figure', format: 'journal' };

export default async function draw(F, L) {
  F.style.font.family = FONT;
  const p = F.root;
  const c1 = 120, bw = 80, c2 = 218, c3 = 276, ox = 386, ow = 58, oh = 30;
  const head = (x, s) => L.text(p, x, 11, s, { anchor: 'middle', size: 6.5, color: K.text });
  head(c1 + bw / 2, 'Learned model'); head(c2 + 15, 'Learned quantities');
  head(c3 + bw / 2, 'Physical model'); head(ox + ow / 2, 'Prediction');
  L.line(p, [c1, 16], [ox + ow, 16], { stroke: K.rule, width: 0.4 });

  const out = await inputs(L, p, 6, 20, 96, 180, { solute: 64, ipa: 30, gap: 12 });
  const busX = 110;
  L.line(p, out, [busX, out[1]], { stroke: K.axes, width: 0.6 });

  // one lane: model box -> learned quantities -> physical model box -> prediction glyph
  const lane = (y, name, color, tint, model, quantities, physics, mode) => {
    laneName(L, p, c1, y - 18, name, color);
    block(L, p, c1, y - 11, bw, 22, model, color, tint);
    if (physics) {
      arrow(L, p, [c1 + bw, y], [c2 - 4, y], color);
      L.text(p, c2 + 15, y, quantities, { anchor: 'middle', valign: 'middle', size: 7, color: mode === 'curve' ? K.blue : K.title, weight: mode === 'curve' ? 'bold' : 'normal' });
      arrow(L, p, [c2 + 36, y], [c3 - 4, y], color);
      block(L, p, c3 - 4, y - 11, bw + 14, 22, physics, color, tint);
      arrow(L, p, [c3 + bw + 10, y], [ox - 10, y], color);
    } else arrow(L, p, [c1 + bw, y], [ox - 10, y], color);
    miniPlot(L, p, ox, y - oh / 2 - 3, ow, oh, { mode, color });
  };
  const y1 = 48, y2 = 104, y3 = 168;
  lane(y1, 'Thermo-ML', K.orange, K.orangeTint, 'Property models', 'Δ*G*_{solv}, γ, …', 'Thermodynamic cycle', 'points');
  lane(y2, 'Direct-ML', K.axes, K.greyTint, 'Solubility model', null, null, 'points');
  L.rect(p, c1 - 6, 140, ox + ow + 12 - c1, 60, { r: 3, fill: K.blueTint, stroke: 'none' });
  lane(y3, 'HybridThermo-ML', K.blue, '#ffffff', '**MSol**', '*S*_{1}, *S*_{2}, *J*_{0}, *J*_{1}', 'Thermodynamic equation', 'curve');

  L.line(p, [busX, y1], [busX, y3], { stroke: K.axes, width: 0.6 });
  for (const y of [y1, y2, y3]) arrow(L, p, [busX, y], [c1, y]);

  const bx = 458;
  L.bracket(p, [bx, 30], [bx, 124], { side: 'right', depth: 3, stroke: K.axes });
  L.text(p, bx + 7, 77, 'Prior work', { size: 7.5, valign: 'middle', color: K.text });
  L.bracket(p, [bx, 144], [bx, 196], { side: 'right', depth: 3, stroke: K.blue });
  L.text(p, bx + 7, 170, 'This work', { size: 7.5, valign: 'middle', color: K.blue, weight: 'bold' });
}
