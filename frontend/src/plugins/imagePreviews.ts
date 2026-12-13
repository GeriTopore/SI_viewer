import { create } from "zustand";

/** What an image dataset would become (e.g. a process's result before it is
 * applied), shown in its place in the viewer, or beside it to compare. */
export interface ImagePreview {
  /** float32, [y (down), x], ``width`` × ``height``. */
  data: Float32Array;
  width: number;
  height: number;
  /** Pixel size along x and y, in ``units``. */
  sampling: [number, number];
  units: string;
  label: string;
  /** The image and the preview side by side (else the preview alone). */
  compare: boolean;
  /** Changes when the preview's values change kind (e.g. to counts): its
   * contrast is redone then; otherwise it is kept as the user set it. */
  version?: string;
}

interface ImagePreviews {
  /** By dataset id. */
  byId: Record<string, ImagePreview>;
  set: (id: string, preview: ImagePreview | null) => void;
  /** The frame each stack's viewer shows (a stack's preview is of that frame). */
  shownFrame: Record<string, number>;
  setShownFrame: (id: string, index: number) => void;
  /** A frame asked for (e.g. by a plugin's tab), for the stack's viewer to show. */
  frameRequest: Record<string, { index: number; at: number }>;
  requestFrame: (id: string, index: number) => void;
}

export const useImagePreviews = create<ImagePreviews>((set) => ({
  shownFrame: {},
  setShownFrame: (id, index) => set((s) => (s.shownFrame[id] === index ? s : { shownFrame: { ...s.shownFrame, [id]: index } })),
  frameRequest: {},
  requestFrame: (id, index) => set((s) => ({ frameRequest: { ...s.frameRequest, [id]: { index, at: performance.now() } } })),
  byId: {},
  set: (id, preview) =>
    set((s) => {
      const byId = { ...s.byId };
      if (preview) byId[id] = preview;
      else delete byId[id];
      return { byId };
    }),
}));
