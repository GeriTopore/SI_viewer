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
}

export const useImagePreviews = create<ImagePreviews>((set) => ({
  byId: {},
  set: (id, preview) =>
    set((s) => {
      const byId = { ...s.byId };
      if (preview) byId[id] = preview;
      else delete byId[id];
      return { byId };
    }),
}));
