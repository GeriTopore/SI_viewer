import { useEffect } from "react";
import type { Frame } from "../api/arrays";
import { defaultColormap, useDisplay } from "../state/display";
import { useUi } from "../state/ui";
import { contrastModeOf, limitsOf, symmetricOf, type ContrastMode } from "../viewer/contrast";
import type { DisplayParams } from "../viewer/renderer";

/** What each display key last got its limits for. The image is only known by
 * a weak reference: this must not keep its data alive. */
const contrastedFor = new Map<string, { version: string; data: WeakRef<Float32Array>; mode: ContrastMode | null; clip: number }>();

/** Contrast for ``key`` from ``frame``: the first time, when the data's
 * ``version`` changes (e.g. a filter was applied), and for every new image
 * while the contrast toggle is on. The colormap and gamma are kept.
 *
 * ``follows``: the view redoes each image even with the app's toggle off.
 * ``toggle: false``: a view without the contrast toolbar ignores the toggle. */
export function autoContrast(
  key: string, frame: Frame, version = "", colormap?: () => string,
  { follows = false, toggle = true }: { follows?: boolean; toggle?: boolean } = {},
) {
  const { display, initDisplay, setDisplay } = useDisplay.getState();
  const { contrastMode, contrastClip: clip } = useUi.getState();
  const d = display[key];
  const all = toggle ? contrastMode : null;
  const mode = contrastModeOf({ held: d?.held, follows }, all);
  const last = contrastedFor.get(key);
  contrastedFor.set(key, { version, data: new WeakRef(frame.data), mode, clip });
  const redrawn = !!last && last.version !== version;
  const moved = !!mode && (last?.data.deref() !== frame.data || last.mode !== mode || last.clip !== clip);
  if (d && !redrawn && !moved) {
    if (!!d.follows !== follows) setDisplay(key, { follows });
    return;
  }
  const cmap = d?.colormap ?? colormap?.() ?? defaultColormap();
  let [lo, hi] = limitsOf(frame, cmap, mode ?? all ?? "auto", clip);
  if (!d) {
    // Diverging maps start with their limits locked symmetric.
    initDisplay(key, { lo, hi, gamma: 1, colormap: cmap, ...(follows && { follows }), ...(cmap === "rdbu" && !frame.shade && { symmetric: true }) });
    return;
  }
  if (d.symmetric) [lo, hi] = symmetricOf(lo, hi);
  if (d.lo !== lo || d.hi !== hi || !!d.follows !== follows) setDisplay(key, { lo, hi, follows });
}

/** Changes with the contrast toggle's settings: views redo their contrast then. */
export const useContrastToggle = () => useUi((s) => `${s.contrastMode}|${s.contrastClip}`);

/** Display settings for ``key``, contrasted from the first frame seen (see
 * ``autoContrast``).
 *
 * ``frame`` must be the image that ``key`` describes at ``version`` (or null
 * while it loads). ``colormap`` gives the starting colormap (e.g. an element
 * colour).
 */
export function useImageDisplay(key: string, frame: Frame | null, colormap?: () => string, version?: string, follows = false) {
  const display = useDisplay((s) => s.display[key]);
  const setDisplay = useDisplay((s) => s.setDisplay);
  const toggle = useContrastToggle();

  useEffect(() => {
    if (frame) autoContrast(key, frame, version, colormap, { follows });
  }, [key, frame, toggle, display?.held, follows]); // eslint-disable-line react-hooks/exhaustive-deps

  return {
    display,
    setDisplay: (patch: Partial<DisplayParams>) => setDisplay(key, patch),
  };
}
