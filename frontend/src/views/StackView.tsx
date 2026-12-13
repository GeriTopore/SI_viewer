import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { fetchStackFrame, fetchVolume, type Frame } from "../api/arrays";
import { VolumeView, type Volume } from "../components/VolumeView";
import { DepthSection } from "../components/DepthSection";
import { useVolume3d } from "../state/volume3d";
import { useDisplay } from "../state/display";
import { shapeBounds, useSiState } from "../state/si";
import { api, dataVersion, type DatasetSummary } from "../api/client";
import { BASE_LAYER, LayeredViewer, type StackLayer } from "../components/LayeredViewer";
import type { Transform } from "../components/ImageView";
import { lineInRect, slabInRect, slabNormal, type Slab } from "../volume3d/slab";
import { AlignmentSummary } from "../components/AlignmentSummary";
import { cropDataset, initialColormap, useDatasets } from "../state/datasets";
import { formatValue } from "../format";
import { ComponentSpectrum, ScreePlot } from "../components/PcaTabs";
import { keptOf, usePca } from "../state/pca";
import { imageGeometry, isAbort } from "./geometry";
import { isTyping } from "../keyboard";
import { useImagePreviews } from "../plugins/imagePreviews";
import { shownFrame } from "./LineScanView";
import { logShown } from "../state/display";

type Projection = "frame" | "mean" | "sum";

interface Request {
  index: number;
  projection: Projection;
  bin: number;
}

const CACHE_SIZE = 32;
// While dragging the slider, frames larger than this are fetched binned.
const PREVIEW_MAX_SIZE = 1024;
// The 3D view's volume is binned to at most this many pixels a side.
const VOLUME_MAX_SIZE = 256;

const keyOf = (r: Request) => (r.projection === "frame" ? `${r.index}@${r.bin}` : `${r.projection}`);

/** A frame of a stack shown as a panel of the view (``key``). */
interface FramePanel {
  key: string;
  dataset: DatasetSummary;
  /** Its frame (clamped to the stack's length). */
  index: number;
}

/** The frames of ``panels`` (other stacks shown with the main one, or frames
 * of one stack side by side), each at its own frame or all at the
 * projection: per panel, at most one request in flight, the latest wanted
 * fetched next, the last frame kept on screen meanwhile. Returns the frame of
 * a panel (by key). */
function usePanelFrames(panels: FramePanel[], projection: Projection, scrubbing: boolean) {
  const [shown, setShown] = useState<Record<string, { projection: Projection; version: string; frame: Frame }>>({});
  const caches = useRef(new Map<string, Map<string, Frame>>());
  const busy = useRef(new Set<string>());
  const wanted = useRef(new Map<string, { key: string; run: () => Promise<Frame>; projection: Projection; version: string }>());

  const pump = useCallback((id: string) => {
    const w = wanted.current.get(id);
    if (!w || busy.current.has(id)) return;
    const cache = caches.current.get(id) ?? new Map<string, Frame>();
    caches.current.set(id, cache);
    const show = (frame: Frame) =>
      setShown((s) => ({ ...s, [id]: { projection: w.projection, version: w.version, frame } }));
    const hit = cache.get(w.key);
    if (hit) {
      show(hit);
      return;
    }
    busy.current.add(id);
    w.run()
      .then((f) => {
        cache.delete(w.key);
        cache.set(w.key, f);
        if (cache.size > CACHE_SIZE) cache.delete(cache.keys().next().value!);
        show(f);
      })
      .catch(() => {})
      .finally(() => {
        busy.current.delete(id);
        if (wanted.current.get(id)?.key !== w.key) pump(id);
      });
  }, []);

  const versions = panels
    .map((p) => `${p.key}:${dataVersion(p.dataset)}:${p.dataset.navigation_shape[0]}:${p.index}`)
    .join(",");
  useEffect(() => {
    for (const { key, dataset: d, index } of panels) {
      const n = d.navigation_shape[0] ?? 1;
      const i = Math.min(index, n - 1);
      const g = imageGeometry(d, "signal");
      const bin = scrubbing ? Math.max(1, Math.ceil(Math.max(g.width, g.height) / PREVIEW_MAX_SIZE)) : 1;
      const version = dataVersion(d);
      const r: Request = { index: i, projection, bin };
      wanted.current.set(key, {
        key: `${version}|${keyOf(r)}`,
        projection,
        version,
        run: () => fetchStackFrame(d, projection === "frame" ? { index: i, bin } : { projection }),
      });
      pump(key);
    }
  }, [versions, projection, scrubbing, pump]); // eslint-disable-line react-hooks/exhaustive-deps

  return (key: string): Frame | null => {
    const s = shown[key];
    // Another projection's frame is not shown (its contrast is another's).
    return s && s.projection === projection ? s.frame : null;
  };
}

// The last volume fetched (one at a time: they are large), by dataset, data
// version and region.
type Fetched = { id: string; key: string; volume: Volume; bin: number; zbin: number; x0: number; y0: number };
/** A slab of the 3D view in slice pixels (x, y): the part of the region
 * between its planes, and where each plane crosses the region. */
type SlabBounds = { band: [number, number][]; lines: [number, number][][] };
let volumeCache: Fetched | null = null;
// The 3D view follows a region once it has been still this long (ms).
const REGION_SETTLE = 350;

/** The region of ``ds``'s slices the 3D view shows, "x0,y0,x1,y1" (px), once
 * it has stopped moving: the bounds of the selected region drawn on the
 * slices, else of the last one shown; null (the whole slice) with none. */
function useSettledRegion(ds: DatasetSummary) {
  const { rois, selected } = useSiState(ds.id);
  const shown = rois.filter((r) => r.visible);
  const roi = shown.find((r) => r.id === selected) ?? shown[shown.length - 1];
  const [width, height] = ds.signal_shape;
  let region: string | null = null;
  if (roi) {
    const [x0, y0, x1, y1] = shapeBounds(roi.shape);
    const box = [
      Math.max(0, Math.floor(x0)), Math.max(0, Math.floor(y0)),
      Math.min(width, Math.ceil(x1)), Math.min(height, Math.ceil(y1)),
    ];
    if (box[2] - box[0] >= 2 && box[3] - box[1] >= 2) region = box.join(",");
  }
  const [settled, setSettled] = useState(region);
  useEffect(() => {
    const t = setTimeout(() => setSettled(region), REGION_SETTLE);
    return () => clearTimeout(t);
  }, [region]);
  return settled;
}

/** The 3D view of a stack of slices through the thickness: the region drawn
 * on the slices (or all of them), in the colours and contrast of the slice shown (``displayKey``), with
 * that slice outlined. */
function VolumeTab({ ds, displayKey, slice, onSlab }: {
  ds: DatasetSummary;
  displayKey: string;
  slice: number;
  /** The slab set in the 3D view, in slice pixels (null: none). */
  onSlab: (bounds: SlabBounds | null) => void;
}) {
  const region = useSettledRegion(ds);
  const key = `${ds.id}:${dataVersion(ds)}:${region ?? "all"}`;
  const [fetched, setFetched] = useState<Fetched | null>(volumeCache?.id === ds.id ? volumeCache : null);
  const [error, setError] = useState<string | null>(null);
  const display = useDisplay((s) => s.display[displayKey]);
  // The volume is fetched for the 3D view only; the 2D one asks for its section.
  const three = useVolume3d((s) => s.byId[ds.id]?.dims === "3d");
  const [width, height] = ds.signal_shape;
  const box = (region ? region.split(",").map(Number) : [0, 0, width, height]) as [number, number, number, number];
  useEffect(() => {
    if (!three) return;
    if (volumeCache?.key === key) return setFetched(volumeCache);
    const abort = new AbortController();
    const [x0, y0, x1, y1] = region ? region.split(",").map(Number) : [];
    fetchVolume(ds.id, VOLUME_MAX_SIZE, abort.signal, region ? { x0, y0, x1, y1 } : undefined)
      .then(({ bin, zbin, ...volume }) => {
        volumeCache = { id: ds.id, key, volume, bin, zbin, x0: x0 ?? 0, y0: y0 ?? 0 };
        setFetched(volumeCache);
        setError(null);
      })
      .catch((e) => !isAbort(e) && setError((e as Error).message));
    return () => abort.abort();
  }, [key, three]); // eslint-disable-line react-hooks/exhaustive-deps
  const [depthAxis, yAxis, xAxis] = ds.axes;
  // The previous region stays on screen while the next one loads.
  const current = fetched?.id === ds.id ? fetched : null;
  const bin = current?.bin ?? 1;
  const zbin = current?.zbin ?? 1;
  const sx = xAxis?.scale || 1;
  const sy = yAxis?.scale || 1;
  // The slab (distances along its normal from the box's centre, in axis
  // units) back in slice pixels: in 3D the box is the region binned (the
  // remainder dropped), in 2D the region.
  const [slab, setSlab] = useState<Slab | null>(null);
  useEffect(() => {
    const v = current?.volume;
    const geometry = three
      ? v && current && { x0: current.x0, y0: current.y0, w: v.width * current.bin, h: v.height * current.bin }
      : { x0: box[0], y0: box[1], w: box[2] - box[0], h: box[3] - box[1] };
    if (!slab || !geometry) return onSlab(null);
    const { w, h } = geometry;
    const cx = geometry.x0 + w / 2;
    const cy = geometry.y0 + h / 2;
    const toPx = ([x, z]: [number, number]): [number, number] => [cx + x / sx, cy + z / sy];
    const [nx, nz] = slabNormal(slab.angle);
    const hx = (w * sx) / 2;
    const hz = (h * sy) / 2;
    onSlab({
      band: slabInRect(slab, hx, hz).map(toPx),
      lines: [slab.lo, slab.hi]
        .map((d) => lineInRect(nx, nz, d, hx, hz))
        .filter((ends): ends is [number, number][] => !!ends)
        .map((ends) => ends.map(toPx)),
    });
  }, [slab, current, three, region]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => () => onSlab(null), []); // eslint-disable-line react-hooks/exhaustive-deps
  const zs = depthAxis?.scale ?? 1;
  return (
    <VolumeView
      // Each dataset keeps its own settings and camera.
      key={ds.id}
      stateKey={ds.id}
      name={`${ds.title} 3D`}
      volume={three ? current?.volume ?? null : null}
      error={three ? error : null}
      spacing={[zs * zbin, sy * bin, sx * bin]}
      box={[(box[2] - box[0]) * sx, (box[3] - box[1]) * sy, ds.axes.length && depthAxis ? depthAxis.size * zs : 0]}
      units={xAxis?.units ?? ""}
      display={display}
      slice={Math.floor(slice / zbin)}
      onSlab={setSlab}
      section={(p) => (
        <DepthSection
          datasetId={ds.id}
          version={dataVersion(ds)}
          region={box}
          stateKey={ds.id}
          colormap={display?.colormap ?? initialColormap(ds)}
          xUnits={xAxis?.units ?? ""}
          depthAxis={{ scale: zs, offset: depthAxis?.offset ?? 0, units: depthAxis?.units ?? "" }}
          name={ds.title}
          {...p}
        />
      )}
    />
  );
}

// Least distance (px) of a crop limit from the knob's middle, as the in-situ range slider's.
const LIMIT_GAP = 12;

type CropGrip = "knob" | "start" | "end";

/** The frame slider while cropping, drawn as an in-situ series' frame range:
 * the band of frames kept, a limit at each end (each dragged on its own) and
 * the knob (the frame shown), which stays within the band. A press on the
 * track moves the knob there. The limits' frames show while one is held. */
function CropSlider({ n, crop, index, disabled, onCrop, onIndex, onScrub }: {
  n: number;
  crop: [number, number];
  index: number;
  disabled: boolean;
  onCrop: (crop: [number, number]) => void;
  onIndex: (i: number) => void;
  onScrub: (on: boolean) => void;
}) {
  const track = useRef<HTMLDivElement>(null);
  const [held, setHeld] = useState<CropGrip | null>(null);
  const [s, e] = crop;
  /** The pointer's position in frames along the track (0 … n). */
  const frameAt = (clientX: number) => {
    const r = track.current!.getBoundingClientRect();
    return (Math.min(Math.max(clientX - r.left, 0), r.width) / Math.max(1, r.width)) * n;
  };
  const apply = (grip: CropGrip, at: number) => {
    if (grip === "start") onCrop([Math.min(Math.max(Math.round(at), 0), e), e]);
    else if (grip === "end") onCrop([s, Math.max(Math.min(Math.round(at) - 1, n - 1), s)]);
    else onIndex(Math.min(Math.max(Math.floor(at), s), e));
  };
  const onDown = (ev: React.PointerEvent<HTMLDivElement>) => {
    if (disabled || ev.button !== 0) return;
    ev.preventDefault();
    const grip = ((ev.target as HTMLElement).dataset.grip as CropGrip | undefined) ?? "knob";
    if (grip === "knob") {
      onScrub(true);
      apply("knob", frameAt(ev.clientX));
    }
    setHeld(grip);
    ev.currentTarget.setPointerCapture(ev.pointerId);
  };
  const onMove = (ev: React.PointerEvent<HTMLDivElement>) => {
    if (held) apply(held, frameAt(ev.clientX));
  };
  const onUp = () => {
    if (held === "knob") onScrub(false);
    setHeld(null);
  };
  const pct = (k: number) => `${(k / n) * 100}%`;
  // The limits stay clear of the knob, wherever it is in the band.
  const knob = pct(index + 0.5);
  const tips = held === "start" || held === "end";
  return (
    <div
      className={`range-slider${disabled ? " disabled" : ""}${held ? " held" : ""}`}
      onPointerDown={onDown}
      onPointerMove={onMove}
      onPointerUp={onUp}
      onPointerCancel={onUp}
      aria-label="Frames kept"
    >
      <div ref={track} className="range-track">
        <div className="range-band" style={{ left: pct(s), width: pct(e + 1 - s) }} />
        <div className="range-limit" data-grip="start" style={{ left: `min(${pct(s)}, calc(${knob} - ${LIMIT_GAP}px))` }}>
          {tips && <span className="range-tip">{s + 1}</span>}
        </div>
        <div className="range-limit" data-grip="end" style={{ left: `max(${pct(e + 1)}, calc(${knob} + ${LIMIT_GAP}px))` }}>
          {tips && <span className="range-tip">{e + 1}</span>}
        </div>
        <div className="range-centre" data-grip="knob" style={{ left: knob }} />
      </div>
    </div>
  );
}

/** The slab of the 3D view drawn on the slices: its two bounds and a faint band. */
function SlabOverlay({ t, bounds }: { t: Transform; bounds: SlabBounds }) {
  const screen = (p: [number, number]) => t.toScreen(p[0], p[1]);
  return (
    <g className="slab-bounds">
      <polygon points={bounds.band.map((p) => screen(p).join(",")).join(" ")} />
      {bounds.lines.map(([a, b], i) => {
        const [ax, ay] = screen(a);
        const [bx, by] = screen(b);
        return <line key={i} x1={ax} y1={ay} x2={bx} y2={by} />;
      })}
    </g>
  );
}

type Sweep = NonNullable<NonNullable<DatasetSummary["plugin"]>["stack"]>["sweep"];

// A sweep's grid shows at most this many frames at once.
const MAX_GRID_PANELS = 64;

// A parameter sweep's flattened frame index (C order, last axis fastest) as one index per axis.
const unravel = (sweep: NonNullable<Sweep>, index: number) => {
  let rest = index;
  const at = sweep.map(() => 0);
  for (let k = sweep.length - 1; k >= 0; k--) {
    const m = sweep[k].values.length;
    at[k] = rest % m;
    rest = Math.floor(rest / m);
  }
  return at;
};

// An axis at value ``i``: "Dose 1e+04 e⁻/Å²", or its label ("Segment A").
const axisAt = (s: NonNullable<Sweep>[number], i: number) =>
  `${s.name} ${s.labels?.[i] ?? formatValue(s.values[i])} ${s.units}`.trim();

/** One slider per swept parameter; the frame index stays the single flattened one. */
function SweepSliders({ sweep, index, disabled, fixed = [], onIndex, onScrub }: {
  sweep: NonNullable<Sweep>;
  index: number;
  disabled: boolean;
  /** Axes laid out in the grid: their sliders are off. */
  fixed?: number[];
  onIndex: (i: number) => void;
  onScrub: (scrubbing: boolean) => void;
}) {
  const at = unravel(sweep, index);
  const set = (k: number, v: number) => {
    const next = at.slice();
    next[k] = v;
    onIndex(next.reduce((acc, a, j) => acc * sweep[j].values.length + a, 0));
  };
  return (
    <div style={{ flex: "1 1 240px", display: "flex", flexDirection: "column", gap: 2 }}>
      {sweep.map((s, k) => (
        <div key={s.param} style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <input
            type="range"
            className="stack-slider"
            min={0}
            max={s.values.length - 1}
            step={1}
            value={at[k]}
            disabled={disabled || fixed.includes(k)}
            onChange={(e) => set(k, Number(e.target.value))}
            onPointerDown={() => onScrub(true)}
            onPointerUp={() => onScrub(false)}
            onBlur={() => onScrub(false)}
            aria-label={s.name}
          />
          <span className="stack-index">{axisAt(s, at[k])}</span>
        </div>
      ))}
    </div>
  );
}

export function StackView({ ds, images, others = [] }: {
  ds: DatasetSummary;
  images: DatasetSummary[];
  /** Other stacks shown with it, at the same frame (one slider). */
  others?: DatasetSummary[];
}) {
  const n = ds.navigation_shape[0] ?? 1;
  const g = imageGeometry(ds, "signal");
  const previewBin = Math.max(1, Math.ceil(Math.max(g.width, g.height) / PREVIEW_MAX_SIZE));

  // A plugin's stack can name its frames and projections, and start on one.
  const names = ds.plugin?.stack;
  const [index, setIndex] = useState(names?.start === "last" ? n - 1 : 0);
  // A PCA: its kept components' maps side by side.
  const [pcaGrid, setPcaGrid] = useState(false);
  // A sweep's grid: the axes along its columns and rows (none: as fits best).
  const [sweepGrid, setSweepGrid] = useState<{ cols: number; rows: number | null } | null>(null);
  const [sameContrast, setSameContrast] = useState(false);
  const frameName = names?.frame ?? "Frame";
  const framesName = names?.frames ?? "frames";
  const sumName = names?.sum ?? "Sum";
  const [projection, setProjection] = useState<Projection>(names?.initial ?? "frame");
  const [scrubbing, setScrubbing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // The 3D tab's slab, drawn on the slices while it is set.
  const [slabBounds, setSlabBounds] = useState<SlabBounds | null>(null);

  // Frames share one contrast setting (base key) so scrubbing doesn't flicker;
  // projections (with different ranges) get their own. The shown image is
  // kept with its projection, so right after switching the previous one isn't
  // used (e.g. to auto-contrast the new projection).
  // Frames are also kept with the filters they were made with.
  const [shown, setShown] = useState<{ projection: Projection; filterRev: number; index: number; frame: Frame } | null>(null);
  // As shown: log10 when switched so, or as its plugin asks (a diffraction pattern).
  const logOn = useDisplay((s) => logShown(s.imageLog, ds));
  const frame = shownFrame(shown && shown.projection === projection && shown.filterRev === ds.filter_rev ? shown.frame : null, logOn);
  const filterRev = useRef(ds.filter_rev);

  // At most one request in flight; when it lands, fetch whatever is wanted now.
  // Every frame that arrives is shown, so dragging stays responsive.
  const cache = useRef(new Map<string, Frame>());
  const wanted = useRef<Request>({ index: 0, projection, bin: 1 });
  const inFlight = useRef(false);

  const remember = (key: string, f: Frame) => {
    cache.current.delete(key);
    cache.current.set(key, f);
    if (cache.current.size > CACHE_SIZE) cache.current.delete(cache.current.keys().next().value!);
  };

  const get = (r: Request) =>
    fetchStackFrame(ds, r.projection === "frame" ? { index: r.index, bin: r.bin } : { projection: r.projection });

  const pump = useCallback(async () => {
    if (inFlight.current) return;
    const r = wanted.current;
    const key = keyOf(r);
    const rev = filterRev.current;
    const hit = cache.current.get(key);
    if (hit) {
      setShown({ projection: r.projection, filterRev: rev, index: r.index, frame: hit });
      return;
    }
    inFlight.current = true;
    try {
      const f = await get(r);
      if (rev !== filterRev.current) return; // filtered differently meanwhile
      remember(key, f);
      setShown({ projection: r.projection, filterRev: rev, index: r.index, frame: f });
      setError(null);
    } catch (e) {
      if (!isAbort(e)) setError((e as Error).message);
    } finally {
      inFlight.current = false;
      if (keyOf(wanted.current) !== key || rev !== filterRev.current) pump();
    }
  }, [ds.id]); // eslint-disable-line react-hooks/exhaustive-deps

  // New filters: cached frames are stale.
  if (filterRev.current !== ds.filter_rev) {
    filterRev.current = ds.filter_rev;
    cache.current.clear();
  }

  useEffect(() => {
    const bin = scrubbing ? previewBin : 1;
    wanted.current = { index, projection, bin };
    pump();
    // Prefetch the neighbours at full resolution once the slider settles.
    if (!scrubbing && projection === "frame") {
      for (const i of [index + 1, index - 1]) {
        const r = { index: i, projection, bin: 1 } as Request;
        if (i >= 0 && i < n && !cache.current.has(keyOf(r))) {
          const rev = filterRev.current;
          get(r).then((f) => rev === filterRev.current && remember(keyOf(r), f)).catch(() => {});
        }
      }
    }
  }, [index, projection, scrubbing, previewBin, n, pump, ds.filter_rev]); // eslint-disable-line react-hooks/exhaustive-deps

  // The backend loads small stacks into memory on the first frame request;
  // refresh the summary so the Inspector says so.
  const updateDataset = useDatasets((s) => s.updateDataset);
  const loadedFrame = frame !== null;
  useEffect(() => {
    if (ds.lazy && loadedFrame) api.getDataset(ds.id).then(updateDataset).catch(() => {});
  }, [ds.id, ds.lazy, loadedFrame, updateDataset]);

  // Drift-corrected stacks: switch between the aligned frames (fewer,
  // cropped) and the frames as loaded.
  const replaceFile = useDatasets((s) => s.replaceFile);
  const alignment = ds.alignment;
  const showAligned = async (active: boolean) => {
    try {
      replaceFile((await api.showAlignment(ds.id, active)).file);
    } catch (e) {
      setError((e as Error).message);
    }
  };
  useEffect(() => setIndex((i) => Math.min(i, n - 1)), [n]);

  // Cropping along the stack: the frames kept, first and last (null: not
  // cropping). The frame shown stays between them.
  const [crop, setCrop] = useState<[number, number] | null>(null);
  const [first, last] = crop ?? [0, n - 1];
  useEffect(() => setCrop((c) => c && [Math.min(c[0], n - 1), Math.min(c[1], n - 1)]), [n]);
  useEffect(() => setIndex((i) => Math.min(Math.max(i, first), last)), [first, last]);

  // ←/→ step through frames (unless typing in a field).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || isTyping(e)) return;
      if (projection !== "frame") return;
      if (e.key === "ArrowRight") setIndex((i) => Math.min(last, i + 1));
      else if (e.key === "ArrowLeft") setIndex((i) => Math.max(first, i - 1));
      else if (e.key === "Home") setIndex(first);
      else if (e.key === "End") setIndex(last);
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [n, projection, first, last]);

  const isPca = ds.origin === "pca" && !!ds.pca;
  // A strain lattice fit: named frames (g1 x … O y) of different quantities.
  const fitParts = ds.strain?.output === "lattice" ? ds.strain.components : undefined;
  const pcaKept = usePca((s) => (isPca ? keptOf(ds, s.kept[ds.id]) : 0));
  const sweep = names?.sweep?.length ? names.sweep : undefined;
  const sweepAt = sweep ? unravel(sweep, index) : [];
  // A sweep's grid: a panel per value of one or two of its axes (columns,
  // rows), its other axes as on their sliders.
  const gridAxes = sweep && sweepGrid ? [sweepGrid.rows, sweepGrid.cols].filter((k): k is number => k !== null) : [];
  const sweepFrames: number[] = [];
  if (sweep && sweepGrid) {
    const rowsN = sweepGrid.rows === null ? 1 : sweep[sweepGrid.rows].values.length;
    for (let r = 0; r < rowsN; r++) {
      for (let c = 0; c < sweep[sweepGrid.cols].values.length; c++) {
        const at = sweepAt.slice();
        if (sweepGrid.rows !== null) at[sweepGrid.rows] = r;
        at[sweepGrid.cols] = c;
        sweepFrames.push(at.reduce((acc, a, j) => acc * sweep[j].values.length + a, 0));
      }
    }
  }
  const tooMany = sweepFrames.length > MAX_GRID_PANELS;
  // Frames side by side: a PCA's kept components, or a sweep's grid; a panel
  // per frame (the first as the base), each with its own contrast.
  const showGrid = projection === "frame" && ((isPca && pcaGrid) || (sweepFrames.length > 0 && !tooMany));
  const components = !showGrid ? [] : isPca ? Array.from({ length: pcaKept }, (_, i) => i) : sweepFrames;
  // Panels are keyed by their place in the grid (``p``), not by the frame they
  // show: moving a sweep's other axes changes every panel's frame, and new
  // keys would lose the panel being edited (the grid then jumped between panels).
  const componentKey = (p: number) => (p === 0 ? BASE_LAYER : `${ds.id}#${p}`);
  const activePos = Math.max(0, components.indexOf(index));
  const pctOf = (i: number) => (ds.pca?.explained.length ? ` · ${formatValue((ds.pca.explained[i] ?? 0) * 100)} %` : "");
  const componentLabel = (i: number) => isPca || !sweep
    ? `Component ${i + 1}${pctOf(i)}`
    : gridAxes.map((k) => axisAt(sweep[k], unravel(sweep, i)[k])).join(" · ");
  // A PCA's maps (and a lattice fit's components, a sweep's frames) differ in range: each is auto-contrasted as it is shown.
  const perFrame = projection === "frame" && !!(isPca || fitParts || names?.sweep?.length);
  // A sweep's panels can share one contrast (redone when the other axes move).
  const panelDisplayKey = (i: number) => (isPca ? `${ds.id}:pc${i}` : sameContrast ? `${ds.id}:sweep` : `${ds.id}:sw${i}`);
  const panelVersion = String(ds.filter_rev);
  const fetchedPanel = usePanelFrames(
    [
      ...others.map((d) => ({ key: d.id, dataset: d, index })),
      ...components.map((i, p) => ({ key: `${ds.id}#${p}`, dataset: ds, index: i })),
    ],
    projection,
    scrubbing,
  );
  // This stack's panels as shown (log10 too, as its frame).
  const panelFrame = (key: string) => shownFrame(fetchedPanel(key), logOn && key.startsWith(`${ds.id}#`));
  const stacks: StackLayer[] = showGrid
    ? components.slice(1).map((i, q) => ({
        dataset: ds,
        key: componentKey(q + 1),
        label: componentLabel(i),
        displayKey: panelDisplayKey(i),
        frame: panelFrame(`${ds.id}#${q + 1}`),
        version: panelVersion,
        follows: true,
        removable: false,
      }))
    : others.map((d) => ({
        dataset: d,
        displayKey: `${d.id}:${projection}`,
        frame: panelFrame(d.id),
        version: String(d.filter_rev),
      }));
  // In the grid the component shown is the panel being edited.
  const activeRequest = useMemo(() => (showGrid ? { key: componentKey(activePos) } : null), [showGrid, activePos]); // eslint-disable-line react-hooks/exhaustive-deps
  // A named stack's frame: where it is along its axis.
  const stackAxis = names ? ds.axes.find((a) => a.navigate) : undefined;
  const depth = stackAxis
    ? names?.planes
      ? `${stackAxis.name} ${formatValue(stackAxis.offset + index * stackAxis.scale)} ${stackAxis.units}`
      : `${stackAxis.name} ${formatValue(stackAxis.offset + index * stackAxis.scale)}–${formatValue(stackAxis.offset + (index + 1) * stackAxis.scale)} ${stackAxis.units}`
    : null;
  const frameLabel = sweep && projection === "frame"
    ? sweep.map((s, k) => axisAt(s, sweepAt[k])).join(" · ")
    : isPca && projection === "frame"
    ? `Component ${index + 1} / ${n}${pctOf(index)}`
    : fitParts && projection === "frame"
    ? `${fitParts[index] ?? `${frameName} ${index + 1}`} (${index + 1} / ${n})`
    : (projection === "frame"
        ? `${frameName} ${index + 1} / ${n}${depth ? ` · ${depth}` : ""}`
        : projection === "sum" && names
          ? `${sumName} · ${n} ${framesName}`
          : `${projection} of ${n} ${framesName}`) +
      (alignment?.active ? " · aligned" : "");

  const stackBar = (
    <div className="stack-bar">
      {sweep ? (
        <SweepSliders
          sweep={sweep}
          index={index}
          disabled={projection !== "frame"}
          fixed={gridAxes}
          onIndex={setIndex}
          onScrub={setScrubbing}
        />
      ) : crop ? (
        <CropSlider
          n={n}
          crop={crop}
          index={index}
          disabled={projection !== "frame" || showGrid}
          onCrop={setCrop}
          onIndex={setIndex}
          onScrub={setScrubbing}
        />
      ) : (
        <input
          type="range"
          className="stack-slider"
          min={0}
          max={n - 1}
          step={1}
          value={index}
          disabled={projection !== "frame" || showGrid}
          onChange={(e) => setIndex(Number(e.target.value))}
          onPointerDown={() => setScrubbing(true)}
          onPointerUp={() => setScrubbing(false)}
          onBlur={() => setScrubbing(false)}
          aria-label={frameName}
        />
      )}
      {!sweep && <span className="stack-index" title={crop ? "Frame / frames; the frames kept" : undefined}>
        {index + 1} / {n}
        {crop && <span className="stack-crop-range"> · {crop[0] + 1}–{crop[1] + 1}</span>}
      </span>}
      {/* A lattice fit's frames are different quantities: no mean or sum. */}
      {!fitParts && <div className="segmented" role="group" aria-label="Projection">
        {(names?.projections === false ? ["frame"] : ["frame", "mean", "sum"] as Projection[]).map((p) => (
          <button
            key={p}
            className={projection === p ? "active" : undefined}
            aria-pressed={projection === p}
            onClick={() => setProjection(p as Projection)}
          >
            {p === "frame" ? frameName : p === "mean" ? "Mean" : sumName}
          </button>
        ))}
      </div>}
      {n > 1 && !sweep && (
        <button
          className={crop ? "secondary active" : "secondary"}
          aria-pressed={!!crop}
          onClick={() => setCrop(crop ? null : [0, n - 1])}
          title="Frames to keep"
        >
          Crop
        </button>
      )}
      {sweep && (
        <button
          className={sweepGrid ? "secondary active" : "secondary"}
          aria-pressed={!!sweepGrid}
          onClick={() => setSweepGrid(sweepGrid ? null : { cols: sweep.length - 1, rows: sweep.length > 1 ? sweep.length - 2 : null })}
          title="Frames side by side, along one or two parameters"
        >
          Grid
        </button>
      )}
      {sweep && sweepGrid && (
        <>
          <select
            value={sweepGrid.cols}
            aria-label="Columns"
            title="Columns"
            onChange={(e) => {
              const cols = Number(e.target.value);
              setSweepGrid({ cols, rows: sweepGrid.rows === cols ? null : sweepGrid.rows });
            }}
          >
            {sweep.map((s, k) => <option key={s.param} value={k}>{s.name}</option>)}
          </select>
          {sweep.length > 1 && (
            <select
              value={sweepGrid.rows ?? ""}
              aria-label="Rows"
              title="Rows"
              onChange={(e) => setSweepGrid({ ...sweepGrid, rows: e.target.value === "" ? null : Number(e.target.value) })}
            >
              <option value="">—</option>
              {sweep.map((s, k) => k !== sweepGrid.cols && <option key={s.param} value={k}>{s.name}</option>)}
            </select>
          )}
          <button
            className={sameContrast ? "secondary active" : "secondary"}
            aria-pressed={sameContrast}
            onClick={() => setSameContrast(!sameContrast)}
            title="One contrast for every panel"
          >
            Same contrast
          </button>
          {tooMany && <span className="muted small">{sweepFrames.length} panels: {MAX_GRID_PANELS} at most</span>}
        </>
      )}
      {sweep && (
        <button
          className="secondary"
          onClick={() => void cropDataset(ds, { frames: [index, index] })}
          title="This combination as an image"
        >
          Extract
        </button>
      )}
      {isPca && (
        <button
          className={showGrid ? "secondary active" : "secondary"}
          aria-pressed={showGrid}
          onClick={() => {
            setPcaGrid(!showGrid);
            setProjection("frame");
          }}
          title="The kept components' maps side by side"
        >
          Grid · 1–{pcaKept}
        </button>
      )}
      {alignment && (
        <div className="segmented" role="group" aria-label="Drift correction">
          {[false, true].map((on) => (
            <button
              key={String(on)}
              className={alignment.active === on ? "active" : undefined}
              aria-pressed={alignment.active === on}
              onClick={() => alignment.active !== on && showAligned(on)}
              title={on ? "Frames after drift correction (cropped)" : "Frames as loaded"}
            >
              {on ? "Aligned" : "Original"}
            </button>
          ))}
        </div>
      )}
    </div>
  );

  // A process's preview of the frame shown (a plugin's: host.setImagePreview,
  // of the frame published here), in its place or beside it (compare).
  const setShownFrame = useImagePreviews((s) => s.setShownFrame);
  useEffect(() => setShownFrame(ds.id, index), [ds.id, index, setShownFrame]);
  // A frame asked for from outside (a plugin's tab: host.showFrame).
  const frameRequest = useImagePreviews((s) => s.frameRequest[ds.id]);
  useEffect(() => {
    if (frameRequest && frameRequest.index >= 0 && frameRequest.index < n) setIndex(frameRequest.index);
  }, [frameRequest]); // eslint-disable-line react-hooks/exhaustive-deps
  const preview = useImagePreviews((s) => s.byId[ds.id]);
  const previewFrame = useMemo(
    () => (preview ? { data: preview.data, width: preview.width, height: preview.height, bin: 1 } : null),
    [preview],
  );
  const shownColormap = useDisplay((s) => s.display[`${ds.id}:${projection}`]?.colormap) ?? initialColormap(ds);
  if (preview && previewFrame) {
    const cal = (scale: number) => ({ scale, offset: 0, units: preview.units });
    return (
      <div className="view">
        <LayeredViewer
          viewKey={`preview:${ds.id}`}
          base={{
            key: `${ds.id}:preview`,
            label: preview.label,
            frame: previewFrame,
            version: preview.version ?? "",
            colormap: () => shownColormap,
          }}
          images={[]}
          stacks={preview.compare ? [{
            dataset: ds, key: `${ds.id}#shown`, label: frameLabel, displayKey: `${ds.id}:${projection}`,
            frame, geometry: g, version: String(ds.filter_rev), follows: perFrame, removable: false,
          }] : []}
          geometry={{ width: preview.width, height: preview.height, calX: cal(preview.sampling[0]), calY: cal(preview.sampling[1]) }}
          gridOnly={preview.compare}
          footer={stackBar}
        />
      </div>
    );
  }

  return (
    <div className="view">
      <LayeredViewer
        viewKey={ds.id}
        base={
          showGrid
            ? {
                key: panelDisplayKey(components[0]),
                label: componentLabel(components[0]),
                frame: panelFrame(`${ds.id}#0`),
                version: panelVersion,
                follows: true,
                colormap: () => initialColormap(ds),
                source: ds,
              }
            : {
                key: `${ds.id}:${projection}`,
                label: ds.title,
                frame,
                version: String(ds.filter_rev),
                follows: perFrame,
                colormap: () => initialColormap(ds),
                source: ds,
              }
        }
        images={images}
        stacks={stacks}
        gridContext={others.length || showGrid ? "stacks" : undefined}
        gridColumns={showGrid && sweepGrid && sweepGrid.rows !== null && !isPca ? sweep?.[sweepGrid.cols].values.length : undefined}
        requestActive={activeRequest}
        onActiveChange={(key) => {
          if (!showGrid) return;
          const i = components[key === BASE_LAYER ? 0 : Number(key.split("#")[1])];          if (Number.isInteger(i) && i !== index) setIndex(i);
        }}
        geometry={g}
        loading={(showGrid ? panelFrame(`${ds.id}#0`) : frame) ? null : "Loading frame…"}
        error={error}
        footer={stackBar}
        overlays={false}
        imageMenu={() => crop ? [{
          label: `Crop ${ds.title} to frames ${crop[0] + 1}–${crop[1] + 1}`,
          title: "A new dataset of these frames",
          onSelect: () => void cropDataset(ds, { frames: crop }),
        }] : sweep ? [{
          label: `Extract ${sweep.map((s, k) => axisAt(s, sweepAt[k])).join(" · ")}`,
          title: "This combination as an image",
          onSelect: () => void cropDataset(ds, { frames: [index, index] }),
        }] : []}
        renderOverlay={slabBounds ? (t) => <SlabOverlay t={t} bounds={slabBounds} /> : undefined}
        bottomTabs={[
          ...(ds.depth ? [{
            id: "volume" as const,
            label: "Cross-section",
            content: <VolumeTab ds={ds} displayKey={`${ds.id}:${projection}`} slice={index} onSlab={setSlabBounds} />,
          }] : []),
          ...(alignment ? [{ id: "alignment" as const, label: "Alignment", content: <AlignmentSummary ds={ds} calX={g.calX} /> }] : []),
          ...(isPca
            ? [
                { id: "pca-component" as const, label: "Component", content: <ComponentSpectrum pca={ds} index={index} /> },
                ...(ds.pca?.explained.length ? [{
                  id: "pca-scree" as const,
                  label: "Scree",
                  content: (
                    <ScreePlot
                      pca={ds}
                      current={projection === "frame" ? index : undefined}
                      onShow={(i) => {
                        setProjection("frame");
                        setIndex(i);
                      }}
                    />
                  ),
                }] : []),
              ]
            : []),
        ]}
      >
        <span className="frame-chip">{frameLabel}</span>
      </LayeredViewer>
    </div>
  );
}
