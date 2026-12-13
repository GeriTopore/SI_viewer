import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { DisplayParams } from "../viewer/renderer";
import { downloadBlob, safeFileName } from "../download";
import type { VolumeData, VolumeMode, VolumeScene, VolumeView as ViewPreset } from "../volume3d/scene";
import { VOLUME_DEFAULTS, useVolume3d, type Volume3dState } from "../state/volume3d";
import { slabNormal, type Slab } from "../volume3d/slab";
import { Chevron } from "./Icons";

export type Volume = VolumeData;

const MODES: { key: VolumeMode; label: string }[] = [
  { key: "mip", label: "MIP" },
  { key: "volume", label: "Volume" },
  { key: "mean", label: "Mean" },
];
// The preset views (the oblique start, "3D", has no button; Reset goes back to it until one is chosen).
const VIEWS: { key: ViewPreset; label: string; title: string }[] = [
  { key: "xz", label: "xz", title: "Along y: x across, depth down" },
  { key: "yz", label: "yz", title: "Along x: y across, depth down" },
  { key: "xy", label: "xy", title: "Down the depth, as the slices" },
  { key: "Slab", label: "Slab", title: "Along the slab's normal" },
];
/** A view kept under an earlier name. */
const viewOf = (v: string | undefined): ViewPreset =>
  v === "Side" ? "Slab" : v === "Beam" ? "xy" : (["3D", "xz", "yz", "xy", "Slab"] as string[]).includes(v ?? "") ? (v as ViewPreset) : "3D";
const THRESHOLD_MAX = 0.95;
const MIN_DEPTH = 0.05;
// A new 3D view starts with the threshold and the depth at their lowest.
const DEFAULT_THRESHOLD = 0;
const DEFAULT_DEPTH = MIN_DEPTH;

/** The range of the finite values (0–1 when there are none). */
function rangeOf(data: Float32Array): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    if (!Number.isFinite(v)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return lo <= hi ? [lo, hi] : [0, 1];
}

// The depth slider is logarithmic: position 0–1 for ×MIN_DEPTH to ×1.
const depthFromSlider = (s: number) => MIN_DEPTH ** (1 - s);
const sliderFromDepth = (f: number) => 1 - Math.log(f) / Math.log(MIN_DEPTH);

const compact = (x: number) => String(Number(x.toPrecision(3)));

// Where the slab slider reaches the whole extent: "All".
const ALL_AT = 0.995;
// The slab slider is logarithmic: position 0–1 for one voxel up to the extent.
const slabFromSlider = (s: number, voxel: number, extent: number) => voxel * (extent / voxel) ** s;
const sliderFromSlab = (w: number, voxel: number, extent: number) => Math.log(w / voxel) / Math.log(extent / voxel);

/** The slab the Side view starts with: 0.4 nm (4 Å), else two voxels. */
function sideSlab(units: string, voxel: number): number {
  const u = units.normalize("NFC");
  if (u === "nm") return 0.4;
  if (u === "Å") return 4;
  return 2 * voxel;
}

/** A slider's value as a box to type in: shows ``value`` (``text`` of it)
 * while not being edited; Enter or leaving it applies what was typed (an
 * empty box gives null), Escape drops it. */
function ValueBox({ value, text, onCommit, placeholder, unit }: {
  value: number | null;
  text: (v: number) => string;
  onCommit: (v: number | null) => void;
  placeholder?: string;
  unit?: string;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const commit = () => {
    if (draft === null) return;
    const v = draft.trim() === "" ? null : Number(draft);
    setDraft(null);
    if (v === null || Number.isFinite(v)) onCommit(v);
  };
  return (
    <>
      <input
        className="cell-input volume-view-number"
        type="text"
        inputMode="decimal"
        value={draft ?? (value === null ? "" : text(value))}
        placeholder={placeholder}
        onFocus={(e) => e.target.select()}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === "Enter") (e.target as HTMLInputElement).blur();
          if (e.key === "Escape") {
            setDraft(null);
            (e.target as HTMLInputElement).blur();
          }
          e.stopPropagation(); // the app's keys (e.g. frame stepping) stay out
        }}
      />
      {unit && <span className="volume-view-unit">{unit}</span>}
    </>
  );
}

const clamp = (x: number, lo: number, hi: number) => Math.min(Math.max(x, lo), hi);

// The views a 2D cross-section has (a mean along y, along x, or along the slab's normal).
export type SectionView = "xz" | "yz" | "Slab";
const SECTION_VIEWS = VIEWS.filter((v): v is (typeof VIEWS)[number] & { key: SectionView } => v.key !== "xy");
const DIMS = [
  { key: "2d", label: "2D", title: "A cross-section: the mean along the view" },
  { key: "3d", label: "3D", title: "The volume in 3D" },
] as const;

/** What the 2D cross-section shows: the view, the slab's angle (degrees) and
 * the slab (null: All), and the buttons it puts first in its bar. */
export interface SectionProps {
  view: SectionView;
  angle: number;
  slab: Slab | null;
  controls: ReactNode;
}

/** A stack of slices through the thickness, as a 2D cross-section (default:
 * ``section`` draws it) or as a 3D volume: a maximum intensity projection or
 * an alpha-composited volume, drawn with the slice viewer's contrast and
 * colormap, the current ``slice`` outlined. Both share the view and the slab. */
export function VolumeView({ volume, spacing, units, display, slice, onSlab, stateKey, name, box, section, error: loadError }: {
  /** Why the volume couldn't be loaded (shown in its place; the controls stay). */
  error?: string | null;
  /** The region's true size [x, y, z] (the extent while there is no volume: the 2D view). */
  box?: [number, number, number];
  /** Draws the 2D cross-section. */
  section?: (p: SectionProps) => ReactNode;
  /** The saved PNG's file name (without .png). */
  name?: string;
  /** null while loading. data index = z * height * width + y * width + x. */
  volume: Volume | null;
  /** Physical size of one voxel [z, y, x], in ``units``. */
  spacing: [number, number, number];
  units: string;
  display: DisplayParams | undefined;
  slice: number;
  /** The slab (distances along its normal from the box's centre), or null with none (All). */
  onSlab?: (slab: Slab | null) => void;
  /** Settings and camera are kept under this (the dataset's id; saved with
   * an analysis) as they change, and come back when the view opens again. */
  stateKey?: string;
}) {
  const hostRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<VolumeScene | null>(null);
  const [ready, setReady] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [saved] = useState(() => (stateKey ? useVolume3d.getState().byId[stateKey] : undefined));
  const keep = (patch: Partial<Volume3dState>) => {
    if (stateKey) useVolume3d.getState().patch(stateKey, patch, VOLUME_DEFAULTS);
  };
  const [dims, setDims] = useState<"2d" | "3d">(saved?.dims ?? "2d");
  const three = dims === "3d";
  // Volume first: a MIP over many slices saturates in the slice view's contrast.
  const [mode, setMode] = useState<VolumeMode>(saved?.mode ?? "volume");
  const [view, setView] = useState<ViewPreset>(viewOf(saved?.view));
  const [perspective, setPerspective] = useState(saved?.perspective ?? false);
  const [opacity, setOpacity] = useState(saved?.opacity ?? 0.5);
  const [threshold, setThreshold] = useState(saved?.threshold ?? DEFAULT_THRESHOLD);
  // The depth factor chosen (null: as long as the larger side of the image).
  const [depthChosen, setDepthChosen] = useState<number | null>(saved ? saved.depthChosen : DEFAULT_DEPTH);
  const [showBox, setShowBox] = useState(saved?.showBox ?? true);
  const [showSlice, setShowSlice] = useState(saved?.showSlice ?? true);
  // The settings panel (the sliders), folded at first.
  const [settingsOpen, setSettingsOpen] = useState(false);

  // The scene only while 3D is shown.
  useEffect(() => {
    if (!three) return undefined;
    let stale = false;
    import("../volume3d/scene")
      .then(({ createVolumeScene }) => {
        if (stale || !hostRef.current) return;
        // Where the camera is left is kept as it moves.
        sceneRef.current = createVolumeScene(hostRef.current, (camera) => keep({ camera }));
        setReady((n) => n + 1);
      })
      .catch((e: Error) => { if (!stale) setError(e.message); });
    return () => {
      stale = true;
      sceneRef.current?.dispose();
      sceneRef.current = null;
    };
  }, [three]); // eslint-disable-line react-hooks/exhaustive-deps

  // The true size, [x, y, z]: the volume's in 3D, the region's in 2D.
  const extent = three
    ? volume ? [volume.width * spacing[2], volume.height * spacing[1], volume.depth * spacing[0]] : null
    : box ?? null;
  // By default the depth is no longer than the larger side of the image.
  const depthDefault = extent && extent[2] > 0
    ? Math.min(1, Math.max(MIN_DEPTH, Math.max(extent[0], extent[1]) / extent[2]))
    : 1;
  const depth = depthChosen ?? depthDefault;

  // The slab: its normal's angle (degrees, counter-clockwise from the image's
  // x), its thickness (null: all) and centre (null: the middle) along the
  // normal, in ``units``, kept inside the box's extent along it.
  const [slabAngle, setSlabAngle] = useState(saved?.slabAngle ?? 0);
  const [slabChosen, setSlabChosen] = useState<number | null>(saved?.slabChosen ?? null);
  const [slabCentre, setSlabCentre] = useState<number | null>(saved?.slabCentre ?? null);
  // The settings are kept as they change (the camera as it moves).
  useEffect(() => {
    keep({ dims, mode, view, perspective, opacity, threshold, depthChosen, slabAngle, slabChosen, slabCentre, showBox, showSlice });
  }, [stateKey, dims, mode, view, perspective, opacity, threshold, depthChosen, slabAngle, slabChosen, slabCentre, showBox, showSlice]); // eslint-disable-line react-hooks/exhaustive-deps
  const [nx, nz] = slabNormal((slabAngle * Math.PI) / 180);
  const nExtent = extent ? Math.abs(nx) * extent[0] + Math.abs(nz) * extent[1] : 0;
  const voxel = Math.min(spacing[1], spacing[2]);
  const canSlab = nExtent > voxel * 1.0001;
  const slabWidth = canSlab && slabChosen !== null ? Math.min(Math.max(slabChosen, voxel), nExtent) : nExtent;
  const slabAll = !canSlab || slabChosen === null || slabWidth >= nExtent * ALL_AT;
  // Its centre as a distance from the box's edge along the normal.
  const slabAt = Math.min(Math.max(slabCentre ?? nExtent / 2, slabWidth / 2), nExtent - slabWidth / 2);
  const slab: Slab | null = slabAll
    ? null
    : { angle: (slabAngle * Math.PI) / 180, lo: slabAt - slabWidth / 2 - nExtent / 2, hi: slabAt + slabWidth / 2 - nExtent / 2 };
  const slabKey = slab ? `${slab.angle},${slab.lo},${slab.hi}` : "all";
  useEffect(() => {
    sceneRef.current?.setSlab(slab);
  }, [ready, slabKey]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    onSlab?.(slab);
  }, [slabKey]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => () => onSlab?.(null), []); // eslint-disable-line react-hooks/exhaustive-deps
  /** Turn the slab to ``next`` degrees, through the same point: its centre
   * stays the same distance from the middle of the box. */
  const turnSlab = (next: number) => {
    const [ax, az] = slabNormal((next * Math.PI) / 180);
    const nextExtent = extent ? Math.abs(ax) * extent[0] + Math.abs(az) * extent[1] : 0;
    setSlabCentre(slabAt - nExtent / 2 + nextExtent / 2);
    setSlabAngle(next);
  };
  const chooseView = (key: ViewPreset) => {
    setView(key);
    // A view along a thin slab: its mean, as a projection of the slab (the 2D view is a mean).
    if (key === "Slab" && slabAll && canSlab) {
      setSlabChosen(sideSlab(units, voxel));
      if (three) setMode("mean");
    }
  };
  // The 2D view's: xz unless the view is one it has.
  const sectionView: SectionView = SECTION_VIEWS.some((v) => v.key === view) ? (view as SectionView) : "xz";

  const spacingKey = spacing.join();
  useEffect(() => {
    sceneRef.current?.setSpacing(spacing);
  }, [ready, spacingKey]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    sceneRef.current?.setDepthScale(depth);
  }, [ready, depth]);
  useEffect(() => {
    sceneRef.current?.setVolume(volume);
  }, [ready, volume]);

  const range = useMemo(() => (volume ? rangeOf(volume.data) : null), [volume]);
  const lo = display?.lo ?? range?.[0] ?? 0;
  const hi = display?.hi ?? range?.[1] ?? 1;
  const gamma = display?.gamma ?? 1;
  const colormap = display?.colormap ?? "inferno";
  useEffect(() => {
    sceneRef.current?.setDisplay({ lo, hi, gamma, colormap });
  }, [ready, lo, hi, gamma, colormap]);

  useEffect(() => {
    sceneRef.current?.setPerspective(perspective);
  }, [ready, perspective]);
  useEffect(() => {
    sceneRef.current?.setView(view);
  }, [ready, view]);
  // After the preset (which fits the box): the camera as it was left.
  const restored = useRef(false);
  useEffect(() => {
    if (!ready || restored.current) return;
    restored.current = true;
    if (saved?.camera) sceneRef.current?.setCamera(saved.camera);
  }, [ready]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    sceneRef.current?.setOutlines({ box: showBox, slice: showSlice });
  }, [ready, showBox, showSlice]);
  useEffect(() => {
    sceneRef.current?.setMode(mode);
  }, [ready, mode]);
  useEffect(() => {
    sceneRef.current?.setOpacity(opacity);
  }, [ready, opacity]);
  useEffect(() => {
    sceneRef.current?.setThreshold(threshold);
  }, [ready, threshold]);
  useEffect(() => {
    sceneRef.current?.setSlice(slice);
  }, [ready, slice, volume]);

  const message = error ?? loadError ?? (volume ? null : "Loading volume…");
  // The data value the threshold is at: t = ((v - lo) / (hi - lo)) ** gamma.
  const thresholdValue = lo + threshold ** (1 / Math.max(gamma, 1e-3)) * (hi - lo);
  const dimsButtons = (
    <div className="segmented" role="group" aria-label="2D or 3D">
      {DIMS.map(({ key, label, title }) => (
        <button
          key={key}
          type="button"
          className={dims === key ? "active" : undefined}
          aria-pressed={dims === key}
          onClick={() => setDims(key)}
          title={title}
        >
          {label}
        </button>
      ))}
    </div>
  );
  const viewButtons = (
    <div className="segmented" role="group" aria-label="View">
      {(three ? VIEWS : SECTION_VIEWS).map(({ key, label, title }) => (
        <button
          key={key}
          type="button"
          className={(three ? view : sectionView) === key ? "active" : undefined}
          aria-pressed={(three ? view : sectionView) === key}
          onClick={() => chooseView(key)}
          title={title}
        >
          {label}
        </button>
      ))}
    </div>
  );
  const slabRows = canSlab && (
    <>
      <label className="volume-view-slider">
        Slab
        <input
          type="range"
          min={0}
          max={1}
          step={0.005}
          value={slabAll ? 1 : sliderFromSlab(slabWidth, voxel, nExtent)}
          onChange={(e) => {
            const s = Number(e.target.value);
            setSlabChosen(s >= ALL_AT ? null : slabFromSlider(s, voxel, nExtent));
          }}
        />
        <ValueBox
          value={slabAll ? null : slabWidth}
          text={compact}
          placeholder="All"
          unit={units}
          // Empty, or the whole extent: All.
          onCommit={(v) => setSlabChosen(v === null || v <= 0 || v >= nExtent * ALL_AT ? null : Math.max(v, voxel))}
        />
      </label>
      {!slabAll && (
        <label className="volume-view-slider">
          at
          <input
            type="range"
            min={slabWidth / 2}
            max={nExtent - slabWidth / 2}
            step={nExtent / 1000}
            value={slabAt}
            onChange={(e) => setSlabCentre(Number(e.target.value))}
          />
          <ValueBox
            value={slabAt}
            text={compact}
            unit={units}
            onCommit={(v) => setSlabCentre(v === null ? null : clamp(v, slabWidth / 2, nExtent - slabWidth / 2))}
          />
        </label>
      )}
      {(!slabAll || (!three && sectionView === "Slab")) && (
        <label className="volume-view-slider">
          Angle
          <input
            type="range"
            min={-90}
            max={90}
            step={0.1}
            value={slabAngle}
            onChange={(e) => turnSlab(Number(e.target.value))}
          />
          <ValueBox
            value={slabAngle}
            text={(v) => v.toFixed(1)}
            unit="°"
            // Any angle: the same slab as one in −90°–90° (a half turn
            // gives the same planes).
            onCommit={(v) => turnSlab(v === null ? 0 : (((v + 90) % 180) + 180) % 180 - 90)}
          />
        </label>
      )}
    </>
  );
  const settingsPanel = (body: ReactNode) => (
    // The sliders: a panel over the view's top right, folded at first,
    // see-through until pointed at (as the main viewer's Layers).
    <div className="layers-panel volume-view-settings">
      <button className="layers-header" onClick={() => setSettingsOpen(!settingsOpen)} aria-expanded={settingsOpen}>
        <span><Chevron dir={settingsOpen ? "down" : "right"} inline /> Settings</span>
      </button>
      {settingsOpen && <div className="volume-view-settings-body">{body}</div>}
    </div>
  );

  if (!three) {
    return (
      <div className={`volume-view volume-view-2d${settingsOpen ? " settings-open" : ""}`}>
        {section?.({
          view: sectionView,
          angle: slabAngle,
          slab,
          controls: <>{dimsButtons}{viewButtons}</>,
        })}
        {canSlab && settingsPanel(slabRows)}
      </div>
    );
  }
  return (
    <div className={settingsOpen ? "volume-view settings-open" : "volume-view"}>
      <div className="volume-view-canvas" ref={hostRef} />
      {message && (
        <div className="volume-view-message"><p className="placeholder">{message}</p></div>
      )}
      {extent && (
        <div className="volume-view-size">
          {extent.map(compact).join(" × ")}
          {units ? ` ${units}` : ""}
        </div>
      )}
      <div className="volume-view-controls">
        <div className="volume-view-row">
          {dimsButtons}
          {viewButtons}
          <div className="segmented" role="group" aria-label="Render mode">
            {MODES.map(({ key, label }) => (
              <button
                key={key}
                type="button"
                className={mode === key ? "active" : undefined}
                aria-pressed={mode === key}
                onClick={() => setMode(key)}
              >
                {label}
              </button>
            ))}
          </div>
          <div className="segmented" role="group" aria-label="Projection">
            {[false, true].map((on) => (
              <button
                key={String(on)}
                type="button"
                className={perspective === on ? "active" : undefined}
                aria-pressed={perspective === on}
                onClick={() => setPerspective(on)}
                title={on ? "Rays from the eye: nearer is larger" : "Parallel rays: no perspective"}
              >
                {on ? "Perspective" : "Ortho"}
              </button>
            ))}
          </div>
          <div className="segmented" role="group" aria-label="Outlines shown">
            {([["Box", showBox, setShowBox], ["Slice", showSlice, setShowSlice]] as const).map(([label, on, set]) => (
              <button
                key={label}
                type="button"
                className={on ? "active" : undefined}
                aria-pressed={on}
                onClick={() => set(!on)}
                title={label === "Box" ? "The box's outline (and the slab's)" : "The outline of the slice shown above"}
              >
                {label}
              </button>
            ))}
          </div>
          <button type="button" className="volume-view-reset" onClick={() => sceneRef.current?.reset()}>
            Reset
          </button>
          <button
            type="button"
            className="volume-view-reset"
            disabled={!volume}
            onClick={async () => {
              const url = sceneRef.current?.toPng();
              if (url) downloadBlob(await (await fetch(url)).blob(), `${safeFileName(name ?? "volume")}.png`);
            }}
            title="Save the view as PNG"
          >
            Save PNG
          </button>
        </div>
      </div>
      {settingsPanel(<>
          <label className="volume-view-slider">
            Threshold
            <input
              type="range"
              min={0}
              max={THRESHOLD_MAX}
              step={0.01}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
            />
            <ValueBox
              value={thresholdValue}
              text={compact}
              onCommit={(v) => {
                // A data value back to the mapped t = ((v - lo) / (hi - lo)) ** gamma.
                if (v === null) return setThreshold(DEFAULT_THRESHOLD);
                const t = clamp((v - lo) / (hi - lo || 1), 0, 1) ** gamma;
                setThreshold(clamp(t, 0, THRESHOLD_MAX));
              }}
            />
          </label>
          <label className="volume-view-slider">
            Depth ×
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={sliderFromDepth(depth)}
              onChange={(e) => setDepthChosen(depthFromSlider(Number(e.target.value)))}
            />
            <ValueBox
              value={depth}
              text={(v) => v.toFixed(2)}
              // Empty: back to the default.
              onCommit={(v) => setDepthChosen(v === null ? DEFAULT_DEPTH : clamp(v, MIN_DEPTH, 1))}
            />
          </label>
          {slabRows}
          {mode === "volume" && (
            <label className="volume-view-slider">
              Opacity
              <input
                type="range"
                min={0.02}
                max={1}
                step={0.01}
                value={opacity}
                onChange={(e) => setOpacity(Number(e.target.value))}
              />
              <ValueBox
                value={opacity}
                text={(v) => v.toFixed(2)}
                onCommit={(v) => setOpacity(v === null ? 0.5 : clamp(v, 0.02, 1))}
              />
            </label>
          )}
      </>)}
    </div>
  );
}
