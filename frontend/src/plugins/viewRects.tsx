import { useState, type ReactNode } from "react";
import { create } from "zustand";
import type { DatasetSummary } from "../api/client";
import { GRAB, GRABBING, type Interaction, type Transform } from "../components/ImageView";
import { useUi } from "../state/ui";

/** A rectangle in an image's data pixels (x0 < x1, y0 < y1). */
export interface ViewRect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/** A rectangle a plugin draws on the views of some datasets, moved and
 * resized there; its value is kept under ``key(d)`` (``useViewRect``). */
export interface PluginViewRect {
  id: string;
  /** Shown only while this process (the plugin's id for it) is on screen. */
  process?: string;
  applies: (d: DatasetSummary) => boolean;
  key: (d: DatasetSummary) => string;
  label?: string;
  color?: string;
  /** A point (x0, y0; x1 = x0, y1 = y0) drawn as a marker, placed by a
   * click on the view while it is being picked (``pick``). */
  point?: boolean;
  /** A line from (x0, y0) to (x1, y1), drawn as an arrow; while picked, a
   * press sets its start and dragging its end. */
  line?: boolean;
  /** Marks along it (data px), e.g. the positions a line stands for. */
  points?: (d: DatasetSummary) => { x: number; y: number }[];
}

interface ViewRectsState {
  rects: Record<string, ViewRect>;
  /** The point whose clicks on the view place it, if any. */
  picking: string | null;
  set: (key: string, rect: ViewRect | null) => void;
  pick: (key: string | null) => void;
}

export const useViewRects = create<ViewRectsState>((set) => ({
  rects: {},
  picking: null,
  pick: (picking) => set({ picking }),
  set: (key, rect) =>
    set((s) => {
      const rects = { ...s.rects };
      if (rect) rects[key] = rect;
      else delete rects[key];
      return { rects };
    }),
}));

type Part = "move" | "n" | "s" | "e" | "w" | "ne" | "nw" | "se" | "sw";
const CURSOR: Record<Part, string> = {
  move: GRAB, n: "ns-resize", s: "ns-resize", e: "ew-resize", w: "ew-resize",
  ne: "nesw-resize", sw: "nesw-resize", nw: "nwse-resize", se: "nwse-resize",
};
/** How near an edge (screen px) a press resizes rather than moves. */
const EDGE = 6;
const DEFAULT_COLOR = "#e5484d";

/** The part of ``r`` under ``p`` (data px), if any. */
function partAt(r: ViewRect, p: { x: number; y: number }, zoom: number): Part | null {
  const e = EDGE / zoom;
  if (p.x < r.x0 - e || p.x > r.x1 + e || p.y < r.y0 - e || p.y > r.y1 + e) return null;
  const v = Math.abs(p.y - r.y0) <= e ? "n" : Math.abs(p.y - r.y1) <= e ? "s" : "";
  const h = Math.abs(p.x - r.x0) <= e ? "w" : Math.abs(p.x - r.x1) <= e ? "e" : "";
  return ((v + h) || "move") as Part;
}

/** ``r`` dragged by ``dx, dy`` at ``part``, kept inside ``w × h`` and at least a pixel. */
function dragged(r: ViewRect, part: Part, dx: number, dy: number, w: number, h: number): ViewRect {
  if (part === "move") {
    const mx = Math.min(Math.max(dx, -r.x0), w - r.x1);
    const my = Math.min(Math.max(dy, -r.y0), h - r.y1);
    return { x0: r.x0 + mx, x1: r.x1 + mx, y0: r.y0 + my, y1: r.y1 + my };
  }
  const out = { ...r };
  if (part.includes("w")) out.x0 = Math.min(Math.max(0, r.x0 + dx), r.x1 - 1);
  if (part.includes("e")) out.x1 = Math.max(Math.min(w, r.x1 + dx), r.x0 + 1);
  if (part.includes("n")) out.y0 = Math.min(Math.max(0, r.y0 + dy), r.y1 - 1);
  if (part.includes("s")) out.y1 = Math.max(Math.min(h, r.y1 + dy), r.y0 + 1);
  return out;
}

/** The plugins' rectangles on the view of ``d`` (``width × height`` data px):
 * ``wrap`` gives the view's interaction with them taking presses on them
 * first, ``overlay`` draws them. */
export function usePluginViewRects(specs: PluginViewRect[], d: DatasetSummary | undefined, width: number, height: number) {
  const processTab = useUi((s) => s.rightTab === "process");
  const openProcess = useUi((s) => s.processOpen);
  const splitProcess = useUi((s) => s.processSplit?.id);
  const shownProcess = processTab ? [openProcess, splitProcess] : [];
  const rects = useViewRects((s) => s.rects);
  const picking = useViewRects((s) => s.picking);
  const [drag, setDrag] = useState<{ key: string; part: Part; from: { x: number; y: number }; rect: ViewRect } | null>(null);
  const [hover, setHover] = useState<Part | null>(null);
  const applicable = d ? specs.filter((s) => (!s.process || shownProcess.includes(s.process)) && s.applies(d)) : [];
  const shown = applicable
    .map((s) => ({ spec: s, key: s.key(d!), rect: rects[s.key(d!)] }))
    .filter((x): x is { spec: PluginViewRect; key: string; rect: ViewRect } => !!x.rect);
  // A point or line being picked: a press anywhere places the point (or the line's start), dragging
  // moves the point (or sets the line's end).
  const pickSpec = applicable.find((s) => (s.point || s.line) && s.key(d!) === picking);
  const pickKey = pickSpec ? picking : null;
  const clamp = (p: { x: number; y: number }) => ({ x: Math.min(Math.max(p.x, 0), width), y: Math.min(Math.max(p.y, 0), height) });
  const place = (key: string, p: { x: number; y: number }, start?: { x: number; y: number }) => {
    const { x, y } = clamp(p);
    const s = start ?? { x, y };
    useViewRects.getState().set(key, { x0: s.x, y0: s.y, x1: x, y1: y });
  };

  const hit = (p: { x: number; y: number }, zoom: number) => {
    for (const x of [...shown].reverse()) {
      if (x.spec.point || x.spec.line) continue;
      const part = partAt(x.rect, p, zoom);
      if (part) return { ...x, part };
    }
    return null;
  };

  const wrap = (inner: Interaction | undefined): Interaction | undefined => {
    if (!shown.length && !pickKey) return inner;
    return {
      ...inner,
      cursor: pickKey ? "crosshair" : drag ? (drag.part === "move" ? GRABBING : CURSOR[drag.part]) : hover ? CURSOR[hover] : inner?.cursor,
      onDown: (p, e, t) => {
        if (pickKey && e.button === 0) {
          place(pickKey, p);
          setDrag({ key: pickKey, part: "move", from: { x: p.x, y: p.y }, rect: { x0: p.x, x1: p.x, y0: p.y, y1: p.y } });
          return true;
        }
        const h = e.button === 0 ? hit(p, t.zoom) : null;
        if (h) {
          setDrag({ key: h.key, part: h.part, from: { x: p.x, y: p.y }, rect: h.rect });
          return true;
        }
        return inner?.onDown?.(p, e, t) ?? false;
      },
      onMove: (p, e, t) => {
        if (!drag) return inner?.onMove?.(p, e, t);
        if (drag.key === pickKey) return place(pickKey, p, pickSpec?.line ? clamp(drag.from) : undefined);
        useViewRects.getState().set(drag.key, dragged(drag.rect, drag.part, p.x - drag.from.x, p.y - drag.from.y, width, height));
      },
      onUp: (p, e, t) => {
        if (!drag) return inner?.onUp?.(p, e, t);
        setDrag(null);
      },
      onHover: (p, t) => {
        setHover(p && t ? (hit(p, t.zoom)?.part ?? null) : null);
        inner?.onHover?.(p, t);
      },
    };
  };

  const overlay = (t: Transform): ReactNode =>
    shown.map(({ spec, key, rect }) => {
      const [x0, y0] = t.toScreen(rect.x0, rect.y0);
      const [x1, y1] = t.toScreen(rect.x1, rect.y1);
      const color = spec.color ?? DEFAULT_COLOR;
      if (spec.line) {
        // An arrow start → end (the scan's direction), a dot at each of its marks.
        const angle = Math.atan2(y1 - y0, x1 - x0);
        const head = (a: number) => `${x1 - 10 * Math.cos(angle + a)},${y1 - 10 * Math.sin(angle + a)}`;
        return (
          <g key={key} className="plugin-rect" style={{ color }} pointerEvents="none">
            <line x1={x0} y1={y0} x2={x1} y2={y1} stroke="currentColor" strokeWidth={1.5} />
            {(x1 !== x0 || y1 !== y0) && <polygon points={`${x1},${y1} ${head(0.4)} ${head(-0.4)}`} fill="currentColor" />}
            {(spec.points?.(d!) ?? []).map((m, i) => {
              const [sx, sy] = t.toScreen(m.x, m.y);
              return <circle key={i} cx={sx} cy={sy} r={3} fill="currentColor" stroke="black" strokeWidth={0.5} />;
            })}
            {spec.label && (
              <text className="roi-label" x={x0 + 6} y={y0 - 6} fill="currentColor">
                {spec.label}
              </text>
            )}
          </g>
        );
      }
      if (spec.point)
        return (
          <g key={key} className="plugin-rect" style={{ color }} pointerEvents="none">
            <circle cx={x0} cy={y0} r={6} fill="none" stroke="currentColor" strokeWidth={1.5} />
            <path d={`M${x0 - 12},${y0}h6m12,0h6M${x0},${y0 - 12}v6m0,12v6`} stroke="currentColor" strokeWidth={1.5} />
            {spec.label && (
              <text className="roi-label" x={x0 + 9} y={y0 - 9} fill="currentColor">
                {spec.label}
              </text>
            )}
          </g>
        );
      return (
        <g key={key} className="plugin-rect" style={{ color }}>
          <rect x={Math.min(x0, x1)} y={Math.min(y0, y1)} width={Math.abs(x1 - x0)} height={Math.abs(y1 - y0)}
            fill="currentColor" fillOpacity={0.2} stroke="currentColor" strokeWidth={1.5} />
          {spec.label && (
            <text className="roi-label" x={Math.min(x0, x1) + 3} y={Math.min(y0, y1) - 4} fill="currentColor">
              {spec.label}
            </text>
          )}
        </g>
      );
    });

  return { wrap, overlay };
}
