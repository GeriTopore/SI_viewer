// The 3D view's slab, without three.js (the scene is loaded on demand; the
// 2D view draws the slab too).

/** A slab between two planes parallel to the depth: its normal at ``angle``
 * (radians, counter-clockwise from the image's x as the 2D view shows it),
 * and the planes at distances ``lo`` < ``hi`` along it from the box's centre
 * (in the units of the spacing). */
export interface Slab {
  angle: number;
  lo: number;
  hi: number;
}

/** The slab's normal in the image, (along columns, along rows): rows run down
 * the 2D view, so counter-clockwise there is −sin along rows. */
export const slabNormal = (angle: number): [number, number] => [Math.cos(angle), -Math.sin(angle)];

/** Where the line nx·x + nz·z = d crosses the rectangle |x| ≤ hx, |z| ≤ hz:
 * its two ends, or null if it misses. */
export function lineInRect(nx: number, nz: number, d: number, hx: number, hz: number): [number, number][] | null {
  const tol = 1e-9 * (hx + hz);
  const points: [number, number][] = [];
  const add = (x: number, z: number) => {
    if (Math.abs(x) > hx + tol || Math.abs(z) > hz + tol) return;
    if (!points.some(([px, pz]) => Math.abs(px - x) <= tol && Math.abs(pz - z) <= tol)) points.push([x, z]);
  };
  if (Math.abs(nz) > 1e-12) for (const x of [-hx, hx]) add(x, (d - nx * x) / nz);
  if (Math.abs(nx) > 1e-12) for (const z of [-hz, hz]) add((d - nz * z) / nx, z);
  return points.length >= 2 ? [points[0], points[1]] : null;
}

/** The part of the rectangle |x| ≤ hx, |z| ≤ hz between the slab's planes, as
 * a polygon (corners in order; empty if none). */
export function slabInRect(slab: Slab, hx: number, hz: number): [number, number][] {
  const [nx, nz] = slabNormal(slab.angle);
  let poly: [number, number][] = [[-hx, -hz], [hx, -hz], [hx, hz], [-hx, hz]];
  // Clip to d >= lo, then to −d >= −hi (Sutherland–Hodgman).
  for (const [sign, bound] of [[1, slab.lo], [-1, -slab.hi]] as const) {
    const inside = ([x, z]: [number, number]) => sign * (nx * x + nz * z) >= bound;
    const out: [number, number][] = [];
    poly.forEach((p, i) => {
      const q = poly[(i + 1) % poly.length];
      const pi = inside(p);
      const qi = inside(q);
      if (pi) out.push(p);
      if (pi !== qi) {
        const dp = sign * (nx * p[0] + nz * p[1]) - bound;
        const dq = sign * (nx * q[0] + nz * q[1]) - bound;
        const t = dp / (dp - dq);
        out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
      }
    });
    poly = out;
  }
  return poly;
}
