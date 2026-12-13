import type { Frame } from "../api/arrays";
import type { DisplayParams } from "./renderer";

/** Limits an image gets each time it changes: its range with the tails
 * clipped ("auto"), or all of it ("full"). */
export type ContrastMode = "auto" | "full";

/** The mode an image follows (null: its limits stay), ``all`` being the
 * app's toggle: limits held here come first, then the toggle, then a view
 * that redoes each image by itself. */
export const contrastModeOf = (
  display: Pick<DisplayParams, "held" | "follows"> | undefined, all: ContrastMode | null,
): ContrastMode | null => (display?.held ? null : (all ?? (display?.follows ? "auto" : null)));

// Contrast statistics from a strided sample of the data (but the full range): fast and accurate
// enough for percentiles and a display histogram, even for 4k × 4k images.

const MAX_SAMPLES = 65536;

/** Sorted finite values sampled evenly from ``data``. */
export function sortedSample(data: Float32Array): Float32Array {
  const step = Math.max(1, Math.floor(data.length / MAX_SAMPLES));
  const out = new Float32Array(Math.ceil(data.length / step));
  let n = 0;
  for (let i = 0; i < data.length; i += step) {
    const v = data[i];
    if (Number.isFinite(v)) out[n++] = v;
  }
  return out.subarray(0, n).sort();
}

export function percentile(sorted: Float32Array, p: number): number {
  if (!sorted.length) return 0;
  const i = Math.round((p / 100) * (sorted.length - 1));
  return sorted[Math.min(sorted.length - 1, Math.max(0, i))];
}

/** Auto contrast: clip ``clip`` % at both ends (never a zero-width range). */
export function autoRange(sorted: Float32Array, clip: number): [number, number] {
  let lo = percentile(sorted, clip);
  let hi = percentile(sorted, 100 - clip);
  if (hi <= lo) {
    lo = sorted.length ? sorted[0] : 0;
    hi = sorted.length ? sorted[sorted.length - 1] : 1;
  }
  if (hi <= lo) hi = lo + 1;
  return [lo, hi];
}

/** Min–max of every finite value (never a zero-width range): a sample would
 * miss a single bright pixel. */
export function fullRange(data: Float32Array): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    if (v < lo && v > -Infinity) lo = v;
    if (v > hi && v < Infinity) hi = v;
  }
  if (lo > hi) return [0, 1];
  return [lo, hi > lo ? hi : lo + 1];
}

// Decades a log10 image shows below its brightest at first.
const LOG_DECADES = 4;
// The lowest top of a log10 window: a frame with nothing above float32 round-off (a vacuum slice)
// shows black, not its noise stretched over LOG_DECADES.
const LOG_FLOOR = -10;

/** The limits of ``frame`` drawn in ``colormap``. */
export function limitsOf(frame: Frame, colormap: string, mode: ContrastMode, clip: number): [number, number] {
  // A direction drawn with its magnitude as brightness (DPC): the whole circle.
  if (frame.shade) return [-180, 180];
  const sorted = sortedSample(frame.data);
  let [lo, hi] = mode === "full" ? fullRange(frame.data) : autoRange(sorted, clip);
  if (mode === "auto" && sorted.length) {
    const top = sorted[sorted.length - 1];
    // A phase (cmocean's phase map): 0–2π, as kemstem plots it; values that go
    // negative (angles in ±π, a CTF in ±1), symmetric about 0 over all of them.
    // A CTF stays within ±1 even where it has no negative values (a frame of a sweep).
    if (colormap === "phase") {
      const extreme = Math.max(Math.abs(sorted[0]), Math.abs(top)) || 1;
      [lo, hi] = sorted[0] < 0 || extreme <= 1 ? [-extreme, extreme] : [0, 2 * Math.PI];
    }
    // A log10 frame (a diffraction pattern): up to its brightest, so the strongest spots aren't clipped,
    // and down LOG_DECADES (the numerical floor between spots is ~10 decades lower and would fill it).
    if (frame.log) {
      hi = Math.max(top, LOG_FLOOR);
      lo = Math.max(lo, hi - LOG_DECADES);
    }
  }
  // Colours darkened by a value (an orientation map's IPF images, by the
  // correlation): from 0, so the shading is a fraction of the best.
  if (frame.rgb) lo = 0;
  // Diverging maps (strain): symmetric about 0.
  return colormap === "rdbu" ? symmetricOf(lo, hi) : [lo, hi];
}

/** ±the larger of |lo| and |hi|. */
export const symmetricOf = (lo: number, hi: number): [number, number] => {
  const m = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
  return [-m, m];
};

export function histogram(sorted: Float32Array, lo: number, hi: number, bins: number): Float32Array {
  const counts = new Float32Array(bins);
  const width = (hi - lo) / bins || 1;
  for (const v of sorted) {
    const b = Math.floor((v - lo) / width);
    if (b >= 0 && b < bins) counts[b]++;
  }
  return counts;
}
