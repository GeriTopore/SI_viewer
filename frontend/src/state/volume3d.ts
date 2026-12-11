import { create } from "zustand";
import type { DisplayParams } from "../viewer/renderer";
import type { CameraState, VolumeMode, VolumeView } from "../volume3d/scene";

/** A depth stack's cross-section and 3D view: the settings of both and where
 * the 3D camera was left (null: the preset's fit). Saved with an analysis. */
export interface Volume3dState {
  /** The 2D cross-section (a mean along the view) or the 3D view. */
  dims: "2d" | "3d";
  /** The 2D view's own contrast (null: automatic) and whether it shows log10. */
  sectionDisplay: DisplayParams | null;
  sectionLog: boolean;
  mode: VolumeMode;
  view: VolumeView;
  perspective: boolean;
  opacity: number;
  threshold: number;
  /** The depth factor chosen (null: the default). */
  depthChosen: number | null;
  /** The slab: its angle (degrees), thickness (null: all) and centre (null: the middle). */
  slabAngle: number;
  slabChosen: number | null;
  slabCentre: number | null;
  showBox: boolean;
  showSlice: boolean;
  camera: CameraState | null;
}

// The view's state before it is changed: the 2D cross-section first.
export const VOLUME_DEFAULTS: Volume3dState = {
  dims: "2d", sectionDisplay: null, sectionLog: false,
  mode: "volume", view: "3D", perspective: false, opacity: 0.5, threshold: 0,
  depthChosen: 0.05, slabAngle: 0, slabChosen: null, slabCentre: null, showBox: true, showSlice: true, camera: null,
};

interface Volume3dStore {
  /** By dataset id. */
  byId: Record<string, Volume3dState>;
  /** Merge ``patch`` into ``id``'s state (``defaults`` where it has none). */
  patch: (id: string, patch: Partial<Volume3dState>, defaults: Volume3dState) => void;
}

export const useVolume3d = create<Volume3dStore>((set) => ({
  byId: {},
  patch: (id, patch, defaults) =>
    set((s) => ({ byId: { ...s.byId, [id]: { ...defaults, ...s.byId[id], ...patch } } })),
}));
