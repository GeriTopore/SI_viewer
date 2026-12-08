import { create } from "zustand";
import type { CameraState, VolumeMode, VolumeView } from "../volume3d/scene";

/** A dataset's 3D view: its settings and where its camera was left (null:
 * the preset's fit). Saved with an analysis. */
export interface Volume3dState {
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
