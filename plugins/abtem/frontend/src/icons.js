// Pictures of the plugin's processes (their Process-tab tiles): SVG content in
// a 48 × 48 box, stroked in the text colour, the accent for what it makes.

const ACCENT = "var(--accent)";

/** The icon of each process id, drawn with ``React``. */
export function processIcons(React) {
  const h = React.createElement;
  const g = (...children) => () => h(React.Fragment, null, ...children);
  const atom = (cx, cy, r = 3, accent = true) => h("circle", { cx, cy, r, fill: accent ? ACCENT : "currentColor", stroke: "none" });
  // A slab of specimen seen edge on: a parallelogram from y to y + 6.
  const slab = (y, stroke) => h("path", { d: `M8 ${y}H36L40 ${y + 6}H12Z`, stroke });
  // Downward arrows of a plane wave at each x.
  const arrows = (xs, y1, y2) => h("path", { d: xs.map((x) => `M${x} ${y1}V${y2}M${x - 3} ${y2 - 3}L${x} ${y2}L${x + 3} ${y2 - 3}`).join("") });

  return {
    // A unit cell with its atoms.
    structure: g(
      h("path", { d: "M10 16L24 8L38 16V32L24 40L10 32Z M10 16L24 24L38 16M24 24V40" }),
      atom(10, 16), atom(38, 16), atom(24, 24), atom(24, 40), atom(10, 32, 3, false), atom(38, 32, 3, false),
    ),
    // A supercell of repeated cells, looked at along its zone axis.
    model: g(
      h("rect", { x: 6, y: 12, width: 36, height: 24 }),
      h("path", { d: "M18 12V36M30 12V36M6 24H42", strokeWidth: 1.5 }),
      ...[12, 24, 36].flatMap((y) => [6, 18, 30, 42].map((x) => atom(x, y, 2.4))),
    ),
    // The engine: a cog.
    engine: g(
      h("circle", { cx: 24, cy: 24, r: 7, stroke: ACCENT }),
      h("path", {
        d: Array.from({ length: 8 }, (_, i) => {
          const a = (i * Math.PI) / 4;
          const [c, s] = [Math.cos(a), Math.sin(a)];
          return `M${(24 + 13 * c).toFixed(1)} ${(24 + 13 * s).toFixed(1)}L${(24 + 18 * c).toFixed(1)} ${(24 + 18 * s).toFixed(1)}`;
        }).join(""),
        strokeWidth: 4,
      }),
      h("circle", { cx: 24, cy: 24, r: 13 }),
    ),
    // The potential slice by slice, with its peaks at the atoms.
    potential: g(
      slab(8), slab(20), slab(32),
      h("path", { d: "M14 26V22M22 26V18M30 26V22M14 38V34M22 38V30M30 38V34", stroke: ACCENT, strokeWidth: 2.5 }),
    ),
    // The CTF: oscillating with spatial frequency, inside its envelope.
    ctf: g(
      h("path", { d: "M6 24H42M6 8V40" }),
      h("path", { d: "M6 24C10 24 11 10 14 10S17 38 20 38S23 13 25 13S28 33 30 33S32 18 34 18S36 28 38 28S40 24 42 24", stroke: ACCENT }),
      h("path", { d: "M8 9C20 10 30 18 42 22M8 39C20 38 30 30 42 26", strokeDasharray: "2 3", strokeWidth: 1.5 }),
    ),
    // A new lens.
    "new-ctf": g(
      h("ellipse", { cx: 20, cy: 26, rx: 14, ry: 5, stroke: ACCENT }),
      h("path", { d: "M6 26H34" }),
      h("path", { d: "M38 6V18M32 12H44" }),
    ),
    // A run's exit wave through the lens, to an image.
    "apply-ctf": g(
      h("path", { d: "M8 6C12 6 12 12 16 12S20 6 24 6S28 12 32 12S36 6 40 6" }),
      h("ellipse", { cx: 24, cy: 22, rx: 16, ry: 4 }),
      arrows([24], 14, 19),
      h("rect", { x: 12, y: 30, width: 24, height: 14, stroke: ACCENT }),
      atom(18, 37, 2.2), atom(24, 37, 2.2), atom(30, 37, 2.2),
    ),
    // A plane wave through the specimen, then the lens: an image.
    hrtem: g(
      arrows([14, 24, 34], 4, 14),
      slab(17),
      h("ellipse", { cx: 24, cy: 31, rx: 15, ry: 3.5 }),
      h("path", { d: "M10 42H38", stroke: ACCENT, strokeWidth: 3 }),
      atom(16, 42, 2.4), atom(24, 42, 2.4), atom(32, 42, 2.4),
    ),
    // A wave kept at every depth of the specimen.
    wavefunction: g(
      h("rect", { x: 10, y: 6, width: 28, height: 36 }),
      h("path", { d: "M10 14H38M10 22H38M10 30H38", strokeDasharray: "2 3", strokeWidth: 1.5 }),
      h("path", { d: "M24 4C30 9 18 13 24 18S18 27 24 32S30 39 24 44", stroke: ACCENT }),
    ),
    // A pattern of spots: the direct beam and the reflections round it.
    diffraction: g(
      atom(24, 24, 4),
      ...[[24, 10], [24, 38], [10, 24], [38, 24]].map(([x, y]) => atom(x, y, 2.6, false)),
      ...[[14, 14], [34, 14], [14, 34], [34, 34]].map(([x, y]) => atom(x, y, 1.8, false)),
      h("circle", { cx: 24, cy: 24, r: 19, strokeDasharray: "2 3", strokeWidth: 1.5 }),
    ),
    // A probe's overlapping discs: the central beam and its neighbours.
    cbed: g(
      h("circle", { cx: 24, cy: 24, r: 10, stroke: ACCENT }),
      ...[[10, 24], [38, 24], [24, 10], [24, 38]].map(([x, y]) => h("circle", { cx: x, cy: y, r: 7, strokeWidth: 1.5 })),
    ),
    // Patterns of a scan averaged into one disc.
    pacbed: g(
      ...[6, 16].flatMap((x) => [6, 16].map((y) => h("circle", { cx: x, cy: y, r: 3.5 }))),
      h("path", { d: "M22 22L28 28M22 29H28V23" }),
      h("circle", { cx: 34, cy: 34, r: 11, stroke: ACCENT }),
      h("circle", { cx: 34, cy: 34, r: 5, strokeWidth: 1.5 }),
    ),
    // A probe converging onto the specimen, scanned; an annular detector below.
    stem: g(
      h("path", { d: "M12 4L24 18L36 4" }),
      slab(18),
      h("path", { d: "M16 24L24 18L32 24", strokeWidth: 1.5 }),
      h("ellipse", { cx: 24, cy: 38, rx: 16, ry: 5, stroke: ACCENT }),
      h("ellipse", { cx: 24, cy: 38, rx: 7, ry: 2 }),
    ),
    // An annular detector's rings: the image integrated between two angles.
    "stem-detector": g(
      h("circle", { cx: 24, cy: 24, r: 18 }),
      h("circle", { cx: 24, cy: 24, r: 13, stroke: ACCENT, strokeWidth: 5 }),
      h("circle", { cx: 24, cy: 24, r: 6 }),
    ),
    // An image interpolated, blurred and given shot noise.
    "stem-post": g(
      h("rect", { x: 6, y: 6, width: 36, height: 36 }),
      h("circle", { cx: 18, cy: 18, r: 5 }), h("circle", { cx: 30, cy: 30, r: 5 }),
      ...[[12, 34], [16, 30], [22, 38], [28, 12], [34, 20], [38, 14], [26, 24], [10, 24], [36, 38]].map(([x, y]) => atom(x, y, 1.4)),
    ),
  };
}
