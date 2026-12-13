import { useEffect } from "react";
import type { Frame } from "../api/arrays";
import { defaultColormap, useDisplay } from "../state/display";
import { useUi } from "../state/ui";
import { autoRange, sortedSample } from "../viewer/contrast";
import type { DisplayParams } from "../viewer/renderer";

// The data version each display key was last auto-contrasted for.
const contrastedFor = new Map<string, string>();

/** Auto contrast for ``key`` from ``frame``: the first time, and again when
 * the data's ``version`` changes (e.g. a filter was applied), keeping the
 * colormap and gamma. */
// Decades a log10 image shows below its brightest at first.
const LOG_DECADES = 4;
// The lowest top of a log10 window: a frame with nothing above float32 round-off (a vacuum slice)
// shows black, not its noise stretched over LOG_DECADES.
const LOG_FLOOR = -10;

export function autoContrast(key: string, frame: Frame, version = "", colormap?: () => string) {
  const { display, initDisplay, setDisplay } = useDisplay.getState();
  const seen = contrastedFor.get(key);
  contrastedFor.set(key, version);
  if (display[key] && (seen === undefined || seen === version)) return;
  const cmap = display[key]?.colormap ?? colormap?.() ?? defaultColormap();
  const sorted = sortedSample(frame.data);
  // A direction drawn with its magnitude as brightness (DPC): the whole
  // circle. A phase (cmocean's phase map): 0–2π, as kemstem plots it; values
  // that go negative (angles in ±π, a CTF in ±1), symmetric about 0 over all
  // of them. Diverging maps (strain): symmetric about 0.
  const extreme = sorted.length ? Math.max(Math.abs(sorted[0]), Math.abs(sorted[sorted.length - 1])) || 1 : 1;
  // A CTF stays within ±1 even where it has no negative values (a frame of a sweep).
  const phaseRange: [number, number] = sorted.length && (sorted[0] < 0 || extreme <= 1) ? [-extreme, extreme] : [0, 2 * Math.PI];
  let [lo, hi] = frame.shade ? [-180, 180] : cmap === "phase" ? phaseRange : autoRange(sorted, useUi.getState().contrastClip);
  // A log10 frame (a diffraction pattern): up to its brightest, so the strongest spots aren't clipped,
  // and down LOG_DECADES (the numerical floor between spots is ~10 decades lower and would fill it).
  if (frame.log && sorted.length) {
    hi = Math.max(sorted[sorted.length - 1], LOG_FLOOR);
    lo = Math.max(lo, hi - LOG_DECADES);
  }
  // Colours darkened by a value (an orientation map's IPF images, by the
  // correlation): from 0, so the shading is a fraction of the best.
  if (frame.rgb) lo = 0;
  if (cmap === "rdbu" && !frame.shade) {
    const m = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
    [lo, hi] = [-m, m];
  }
  if (display[key]) setDisplay(key, display[key].symmetric ? { lo: -Math.max(Math.abs(lo), Math.abs(hi)), hi: Math.max(Math.abs(lo), Math.abs(hi)) } : { lo, hi });
  // Diverging maps start with their limits locked symmetric.
  else initDisplay(key, { lo, hi, gamma: 1, colormap: cmap, ...(cmap === "rdbu" && !frame.shade && { symmetric: true }) });
}

/** Display settings for ``key``, auto-contrasted from the first frame seen.
 *
 * ``frame`` must be the image that ``key`` describes at ``version`` (or null
 * while it loads). ``colormap`` gives the starting colormap (e.g. an element
 * colour).
 */
export function useImageDisplay(key: string, frame: Frame | null, colormap?: () => string, version?: string) {
  const display = useDisplay((s) => s.display[key]);
  const setDisplay = useDisplay((s) => s.setDisplay);

  useEffect(() => {
    if (frame) autoContrast(key, frame, version, colormap);
  }, [key, frame]); // eslint-disable-line react-hooks/exhaustive-deps

  return {
    display,
    setDisplay: (patch: Partial<DisplayParams>) => setDisplay(key, patch),
  };
}
