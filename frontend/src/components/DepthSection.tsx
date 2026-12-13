import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { fetchDepthSection, type DepthSection as Section } from "../api/arrays";
import { safeFileName } from "../download";
import { formatValue, niceScaleBar } from "../format";
import { useUi } from "../state/ui";
import { VOLUME_DEFAULTS, useVolume3d } from "../state/volume3d";
import { colormapLut } from "../viewer/colormaps";
import { autoRange, sortedSample } from "../viewer/contrast";
import type { DisplayParams } from "../viewer/renderer";
import { slabNormal, type Slab } from "../volume3d/slab";
import { ContrastControls } from "./ContrastControls";
import { PngExportDialog } from "./PngExportDialog";
import type { SectionView } from "./VolumeView";
import type { SnapshotPanel } from "../viewer/snapshot";

// Room round the section (px), and the depth axis' width and least tick spacing (px).
const MARGIN = 16;
const AXIS_W = 52;
const TICK_PX = 40;
// Decades a log10 section shows below its brightest at first (the viewer's).
const LOG_DECADES = 4;
// The longest side of a saved section stretched to the view's shape (px).
const EXPORT_MAX_SIDE = 4096;
const ZOOM = { max: 64, speed: 0.003 };
const NO_ZOOM = { k: 1, x: 0, y: 0 };

const short = (v: number) => String(Number(v.toPrecision(4)));

/** The direction across the section, (along columns, along rows): x, y, or
 * along the slab's planes. */
function acrossOf(view: SectionView, angle: number): [number, number] {
  if (view === "xz") return [1, 0];
  if (view === "yz") return [0, 1];
  const [nx, ny] = slabNormal((angle * Math.PI) / 180);
  return [-ny, nx];
}

/** A depth stack's 2D cross-section: its ``region`` (slice px) averaged along
 * the view (and within the slab), as distance across × depth, stretched to
 * the pane. Its contrast and Linear / Log are its own (kept under
 * ``stateKey``); the wheel zooms, dragging pans, a double-click fits. */
export function DepthSection({
  datasetId, version, region, view, angle, slab, controls, stateKey, colormap, xUnits, depthAxis, name,
}: {
  datasetId: string;
  /** Changes when the data shown does (filters, crops). */
  version: string;
  region: [number, number, number, number];
  view: SectionView;
  angle: number;
  slab: Slab | null;
  /** The buttons put first in the bar (2D / 3D, the views). */
  controls: ReactNode;
  stateKey: string;
  /** The colormap it starts with (the slices'). */
  colormap: string;
  xUnits: string;
  depthAxis: { scale: number; offset: number; units: string };
  name: string;
}) {
  const [section, setSection] = useState<Section | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [hover, setHover] = useState<{ i: number; p: number; value: number } | null>(null);
  const [box, setBox] = useState({ w: 0, h: 0 });
  const [zoom, setZoom] = useState(NO_ZOOM);
  const [exporting, setExporting] = useState<{ name: string; panels: SnapshotPanel[] } | null>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const holder = useRef<HTMLDivElement>(null);
  const pan = useRef<{ x: number; y: number } | null>(null);
  const stored = useVolume3d((s) => s.byId[stateKey]);
  const display = stored?.sectionDisplay ?? null;
  const log = stored?.sectionLog ?? false;
  const keep = (patch: { sectionDisplay?: DisplayParams | null; sectionLog?: boolean }) =>
    useVolume3d.getState().patch(stateKey, patch, VOLUME_DEFAULTS);
  const phase = (display?.colormap ?? colormap) === "phase";

  const across = acrossOf(view, angle);
  const request = JSON.stringify({
    x0: region[0], y0: region[1], x1: region[2], y1: region[3], across,
    slab: slab && { normal: slabNormal(slab.angle), lo: slab.lo, hi: slab.hi },
  });
  // One request at a time, the latest wins: while the slab is dragged the
  // section follows it as fast as the sections come back.
  const latest = useRef({ id: datasetId, version, body: request });
  const busy = useRef(false);
  const alive = useRef(true);
  useEffect(() => () => { alive.current = false; }, []);
  useEffect(() => {
    latest.current = { id: datasetId, version, body: request };
    if (busy.current) return;
    const send = () => {
      const asked = latest.current;
      busy.current = true;
      fetchDepthSection(asked.id, asked.body)
        .then((s) => {
          // A section on the way to the latest is shown; another dataset's is not.
          if (!alive.current || latest.current.id !== asked.id) return;
          setSection(s);
          setError(null);
        })
        .catch((e: Error) => { if (alive.current) setError(e.message); })
        .finally(() => {
          busy.current = false;
          if (alive.current && latest.current !== asked) send();
        });
    };
    send();
  }, [datasetId, version, request]);
  useEffect(() => setZoom(NO_ZOOM), [datasetId, view]);

  // Log: log10 of the positive values, zeros and negatives at the smallest (as the viewer's).
  const values = useMemo(() => {
    if (!section || !log || phase) return section?.data;
    const out = section.data.map((v) => (v > 0 ? Math.log10(v) : NaN));
    let floor = Infinity;
    for (const v of out) if (v < floor) floor = v;
    return out.map((v) => (Number.isNaN(v) ? (Number.isFinite(floor) ? floor : 0) : v));
  }, [section, log, phase]);

  // Auto contrast for every new section (the slab moved, Linear / Log): the
  // viewer's clip, a log10 section up to its brightest, a phase
  // symmetric about 0. Colormap and gamma are kept; limits set by hand last
  // until the section changes.
  useEffect(() => {
    if (!values) return;
    const sorted = sortedSample(values);
    if (!sorted.length) return;
    let [lo, hi] = autoRange(sorted, useUi.getState().contrastClip);
    if (phase) {
      hi = Math.max(Math.abs(sorted[0]), Math.abs(sorted[sorted.length - 1]));
      lo = -hi;
    } else if (log) {
      hi = sorted[sorted.length - 1];
      lo = Math.max(lo, hi - LOG_DECADES);
    }
    const now = useVolume3d.getState().byId[stateKey]?.sectionDisplay;
    keep({ sectionDisplay: { gamma: 1, colormap, ...now, lo, hi: hi > lo ? hi : lo + 1, ...(phase && { symmetric: true }) } });
  }, [values]); // eslint-disable-line react-hooks/exhaustive-deps
  const switchLog = (on: boolean) => keep({ sectionLog: on });

  const frame = useMemo(
    () => (values && section ? { data: values, width: section.width, height: section.depth, bin: 1, log } : null),
    [values], // eslint-disable-line react-hooks/exhaustive-deps
  );

  useEffect(() => {
    const c = canvas.current;
    if (!c || !frame || !display) return;
    c.width = frame.width;
    c.height = frame.height;
    const ctx = c.getContext("2d")!;
    const image = ctx.createImageData(frame.width, frame.height);
    const lut = colormapLut(display.colormap);
    const { lo, hi, gamma } = display;
    const span = Math.max(hi - lo, 1e-30);
    for (let i = 0; i < frame.data.length; i++) {
      const v = frame.data[i];
      if (!Number.isFinite(v)) continue; // no pixel there: left clear
      const k = Math.round(Math.max(0, Math.min(1, (v - lo) / span)) ** gamma * 255);
      image.data.set(lut.subarray(k * 4, k * 4 + 4), i * 4);
    }
    ctx.putImageData(image, 0, 0);
  }, [frame, display]);

  useEffect(() => {
    const el = holder.current;
    if (!el) return undefined;
    const observer = new ResizeObserver(([e]) => setBox({ w: e.contentRect.width, h: e.contentRect.height }));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  // Stretched to the pane (depths are often far larger than distances across).
  const w = box.w - AXIS_W - MARGIN;
  const h = box.h - MARGIN;
  const shown = section && w > 0 && h > 0
    ? { w, h, left: AXIS_W + MARGIN / 2, top: MARGIN / 2, n: section.width, planes: section.depth, across: section.width * section.step }
    : null;
  const shownRef = useRef(shown);
  shownRef.current = shown;
  const { scale: zs, offset: z0 } = depthAxis;
  const zOf = (p: number) => z0 + p * zs;

  // The wheel zooms about the pointer (it must not scroll the page).
  useEffect(() => {
    const el = holder.current;
    if (!el) return undefined;
    const onWheel = (e: WheelEvent) => {
      const s = shownRef.current;
      if (!s) return;
      e.preventDefault();
      const r = el.getBoundingClientRect();
      const mx = e.clientX - r.left - s.left;
      const my = e.clientY - r.top - s.top;
      setZoom((z) => {
        const k = Math.min(ZOOM.max, Math.max(1, z.k * Math.exp(-e.deltaY * ZOOM.speed)));
        if (k === 1) return NO_ZOOM;
        return { k, x: mx - ((mx - z.x) / z.k) * k, y: my - ((my - z.y) / z.k) * k };
      });
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);

  // Scale bar across; depth ticks (1/2/5 × 10ⁿ, at least TICK_PX apart), Å shown as nm when deep.
  const bar = shown && niceScaleBar(shown.across / (shown.w * zoom.k), xUnits);
  const ticks: { y: number; label: string }[] = [];
  const nm = depthAxis.units === "Å" && shown && shown.planes * zs >= 100;
  const depthUnit = nm ? "nm" : depthAxis.units;
  if (shown) {
    const perPx = (shown.planes * zs) / (shown.h * zoom.k);
    const pow = 10 ** Math.floor(Math.log10(TICK_PX * perPx));
    const step = [1, 2, 5, 10].map((m) => m * pow).find((v) => v >= TICK_PX * perPx)!;
    const yOf = (z: number) => shown.top + zoom.y + (((z - z0) / zs + 0.5) / shown.planes) * shown.h * zoom.k;
    for (let z = Math.ceil(z0 / step) * step; z <= zOf(shown.planes - 1) + 1e-9; z += step) {
      const y = yOf(z);
      if (y >= 0 && y <= box.h) ticks.push({ y, label: short(nm ? z / 10 : z) });
    }
  }

  // Saved as shown: columns (or rows) repeated a whole number of times so the
  // PNG has the stretched view's shape.
  const save = () => {
    if (!frame || !display || !shown || !section) return;
    const { width: n, height: planes } = frame;
    const ratio = (shown.w / shown.h) * (planes / n);
    const rx = ratio > 1 ? Math.max(1, Math.min(Math.round(ratio), Math.floor(EXPORT_MAX_SIDE / n))) : 1;
    const ry = ratio < 1 ? Math.max(1, Math.min(Math.round(1 / ratio), Math.floor(EXPORT_MAX_SIDE / planes))) : 1;
    const data = new Float32Array(n * rx * planes * ry);
    for (let p = 0; p < planes * ry; p++) {
      const row = Math.floor(p / ry) * n;
      for (let i = 0; i < n * rx; i++) data[p * n * rx + i] = frame.data[row + Math.floor(i / rx)];
    }
    setExporting({
      name: `${safeFileName(`${name} ${view}`)}.png`,
      panels: [{
        layers: [{ key: "section", frame: { data, width: n * rx, height: planes * ry, bin: 1, log }, display, opacity: 1 }],
        width: n * rx,
        height: planes * ry,
        calX: { scale: section.step / rx, offset: 0, units: xUnits },
        calY: { scale: zs / ry, offset: z0 - zs / 2, units: depthAxis.units },
        titles: { x: { title: "Distance", units: xUnits }, y: { title: "z", units: depthAxis.units }, value: { title: name, units: "" } },
      }],
    });
  };

  const onMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!shown || !section) return;
    const r = e.currentTarget.getBoundingClientRect();
    const i = Math.floor(((e.clientX - r.left) / r.width) * shown.n);
    const p = Math.floor(((e.clientY - r.top) / r.height) * shown.planes);
    if (i < 0 || i >= shown.n || p < 0 || p >= shown.planes) return setHover(null);
    setHover({ i, p, value: section.data[p * shown.n + i] });
  };

  return (
    <div className="depth-section">
      <div className="depth-section-bar">
        {controls}
        {display && frame && (
          <ContrastControls frame={frame} display={display} onChange={(patch) => keep({ sectionDisplay: { ...display, ...patch } })} />
        )}
        {!phase && (
          <div className="segmented" role="group" aria-label="Intensity scale">
            {[false, true].map((on) => (
              <button
                key={String(on)}
                type="button"
                className={log === on ? "active" : undefined}
                aria-pressed={log === on}
                title={on ? "log10 of the values (zeros take the lowest)" : undefined}
                onClick={() => switchLog(on)}
              >
                {on ? "Log" : "Linear"}
              </button>
            ))}
          </div>
        )}
      </div>
      <div className="depth-section-plot" ref={holder}>
        {error && <p className="placeholder depth-section-message">{error}</p>}
        {!section && !error && <p className="placeholder depth-section-message">Loading section…</p>}
        <canvas
          ref={canvas}
          className="depth-section-canvas"
          style={shown && !error ? {
            width: shown.w,
            height: shown.h,
            left: shown.left,
            top: shown.top,
            transform: `translate(${zoom.x}px, ${zoom.y}px) scale(${zoom.k})`,
            cursor: zoom.k > 1 ? "grab" : "crosshair",
          } : { display: "none" }}
          onMouseMove={onMove}
          onMouseLeave={() => setHover(null)}
          onPointerDown={(e) => {
            if (e.button !== 0) return;
            e.currentTarget.setPointerCapture(e.pointerId);
            pan.current = { x: e.clientX - zoom.x, y: e.clientY - zoom.y };
          }}
          onPointerMove={(e) => {
            const start = pan.current;
            if (start && zoom.k > 1) setZoom((z) => ({ ...z, x: e.clientX - start.x, y: e.clientY - start.y }));
          }}
          onPointerUp={() => { pan.current = null; }}
          onPointerCancel={() => { pan.current = null; }}
          onDoubleClick={() => setZoom(NO_ZOOM)}
        />
        {shown && !error && (
          <svg className="depth-section-axis" width={AXIS_W} height={box.h}>
            <text x={4} y={12}>z{depthUnit ? ` (${depthUnit})` : ""}</text>
            {ticks.map((t) => (
              <g key={t.label}>
                <line x1={AXIS_W - 6} x2={AXIS_W} y1={t.y} y2={t.y} />
                <text x={AXIS_W - 8} y={t.y + 3.5} textAnchor="end">{t.label}</text>
              </g>
            ))}
          </svg>
        )}
        {bar && !error && (
          <div className="scale-bar">
            <div className="scale-bar-line" style={{ width: bar.pixels }} />
            <span>{bar.label}</span>
          </div>
        )}
      </div>
      <div className="readout">
        <span className="readout-pos">
          {hover && section ? (
            <>
              {short(hover.i * section.step + section.step / 2)} {xUnits}, z {short(zOf(hover.p))} {depthAxis.units}
              {" · "}{formatValue(hover.value)}
            </>
          ) : section ? (
            <span className="muted">{short(section.width * section.step)} × {short(section.depth * zs)} {xUnits}</span>
          ) : null}
        </span>
        <span className="readout-zoom">
          {Math.round(zoom.k * 100)}%
          <button className="link-button" onClick={() => setZoom(NO_ZOOM)} title="Fit to the pane (double-click the section)">
            Fit
          </button>
          <button className="link-button" onClick={save} disabled={!frame || !display} title="Save the section as shown, at full resolution, as PNG">
            Save PNG
          </button>
        </span>
      </div>
      {exporting && (
        <PngExportDialog panels={exporting.panels} cols={1} grid={false} name={exporting.name} onClose={() => setExporting(null)} />
      )}
    </div>
  );
}
