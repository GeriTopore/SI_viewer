import { useLayoutEffect, useMemo, useRef, useState, type DragEvent, type PointerEvent as ReactPointerEvent, type ReactNode } from "react";
import { safeFileName } from "../download";
import { useDisplay } from "../state/display";
import { useLayers } from "../state/layers";
import { useUi, type Swipe } from "../state/ui";
import { ContextMenu } from "./ContextMenu";
import { isColour } from "../viewer/colormaps";
import type { SnapshotPanel } from "../viewer/snapshot";
import { PngExportDialog } from "./PngExportDialog";
import { ImageView, type AxisCal, type Interaction, type Transform, type ViewControls, type ViewLayer } from "./ImageView";
import { CloseIcon } from "./Icons";

/** One image of the grid: its layer, size and calibration, and the key under
 * which its pan/zoom is stored (shared by panels of the same pixel size). */
export interface GridPanel {
  layer: ViewLayer;
  width: number;
  height: number;
  calX: AxisCal;
  calY: AxisCal;
  viewKey: string;
  loading?: string | null;
  error?: string | null;
  /** The image's opacity, when it is the background of something drawn
   * over it (default 1). */
  background?: number;
}

interface Props {
  /** The panels to show, in order (one per layer, hidden or not). */
  panels: GridPanel[];
  /** Key of the layer the toolbar edits; its panel is outlined and publishes
   * its image for the FFT. */
  active: string | undefined;
  onActivate: (key: string) => void;
  interaction?: Interaction;
  renderOverlay?: (t: Transform, p: GridPanel) => ReactNode;
  /** Removes a panel's image from the view (× on its label); null for
   * panels that can't be removed. */
  onRemove?: (key: string) => (() => void) | null;
  empty?: string | null;
  /** Panels over a navigator k times finer than the scan show the
   * spectrum-image pixel under the pointer too. */
  scanFactor?: number;
  /** Key of the FFT boxes drawn on the panels (published with the image). */
  fftView?: string;
  /** Key under which a hand-made arrangement of the panels is kept; without
   * it the panels can't be moved. */
  layoutKey?: string;
  /** Panels per row, fixed (e.g. a sweep's grid: one column per value);
   * default: the count giving the largest panels. */
  columns?: number;
}

const GAP = 6;

/** Drag-and-drop type of a panel being moved (its key is kept in the grid). */
const PANEL_MIME = "application/x-si-viewer-panel";

/** Where a moved panel goes: beside the target in its row, in a new row
 * above or below the target's, or onto it (a swipe: put together with it). */
type DropSide = "left" | "right" | "above" | "below" | "onto";

/** Dividers spreading ``n`` panels evenly across a swipe. */
const evenCuts = (n: number) => Array.from({ length: n - 1 }, (_, i) => (i + 1) / n);

/** The swipes of the panels shown: their shown members (2 or more; evenly
 * spread again if some are gone). */
function shownSwipes(saved: Swipe[] | undefined, shown: Set<string>): Swipe[] {
  return (saved ?? []).flatMap((s) => {
    const keys = s.keys.filter((k) => shown.has(k));
    if (keys.length < 2) return [];
    return [{ keys, cuts: keys.length === s.keys.length && s.cuts.length === keys.length - 1 ? s.cuts : evenCuts(keys.length) }];
  });
}

/** The rows to show: the saved arrangement (panels no longer shown dropped,
 * new ones added to the last row), else ``keys`` in rows of ``cols``. */
function arrange(keys: string[], saved: string[][] | undefined, cols: number): string[][] {
  if (saved) {
    const shown = new Set(keys);
    const rows = saved.map((r) => r.filter((k) => shown.has(k))).filter((r) => r.length);
    if (rows.length) {
      const placed = new Set(rows.flat());
      const rest = keys.filter((k) => !placed.has(k));
      if (rest.length) rows[rows.length - 1] = [...rows[rows.length - 1], ...rest];
      return rows;
    }
  }
  return Array.from({ length: Math.ceil(keys.length / cols) }, (_, i) => keys.slice(i * cols, (i + 1) * cols));
}

/** ``rows`` with the panel ``key`` moved to ``side`` of ``target``. */
function movePanel(rows: string[][], key: string, target: string, side: DropSide): string[][] {
  const out = rows.map((r) => r.filter((k) => k !== key));
  const ri = out.findIndex((r) => r.includes(target));
  if (ri < 0) return rows;
  if (side === "left" || side === "right") {
    const row = [...out[ri]];
    row.splice(row.indexOf(target) + (side === "right" ? 1 : 0), 0, key);
    out[ri] = row;
  } else {
    out.splice(side === "above" ? ri : ri + 1, 0, [key]);
  }
  return out.filter((r) => r.length);
}

/** The side of the panel under the pointer: its top or bottom quarter makes a
 * new row, else the nearer half. */
function sideOf(e: DragEvent): DropSide {
  const r = e.currentTarget.getBoundingClientRect();
  const fx = (e.clientX - r.left) / r.width;
  const fy = (e.clientY - r.top) / r.height;
  if (fy < 0.25) return "above";
  if (fy > 0.75) return "below";
  // Its middle: onto it (a swipe).
  if (fx > 0.3 && fx < 0.7) return "onto";
  return fx < 0.5 ? "left" : "right";
}

/** Number of columns giving the largest panels (the smallest panel area,
 * images fitted into equal cells) in a ``w`` × ``h`` area. */
export function bestColumns(aspects: number[], w: number, h: number): number {
  const n = aspects.length;
  if (n < 2 || w <= 0 || h <= 0) return 1;
  let best = 1;
  let bestArea = -1;
  for (let c = 1; c <= n; c++) {
    const rows = Math.ceil(n / c);
    const cw = (w - GAP * (c - 1)) / c;
    const ch = (h - GAP * (rows - 1)) / rows;
    if (cw <= 0 || ch <= 0) continue;
    const area = Math.min(
      ...aspects.map((a) => {
        const iw = Math.min(cw, ch * a);
        return (iw * iw) / a;
      }),
    );
    if (area > bestArea * 1.001) {
      best = c;
      bestArea = area;
    }
  }
  return best;
}

/** One panel per image, in a grid; panels of the same pixel size share
 * pan and zoom. Clicking a panel makes it the one being edited. */
export function ViewerGrid({
  panels, active, onActivate, interaction, renderOverlay, onRemove, empty, scanFactor, fftView, layoutKey, columns,
}: Props) {
  const areaRef = useRef<HTMLDivElement>(null);
  const [area, setArea] = useState({ w: 0, h: 0 });
  useLayoutEffect(() => {
    const el = areaRef.current!;
    const ro = new ResizeObserver(() => setArea({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const byKey = new Map(panels.map((p) => [p.layer.key, p]));
  const keys = panels.map((p) => p.layer.key);
  // Swipes: panels put together in one cell, the cell keyed by the first.
  const savedSwipes = useUi((s) => (layoutKey ? s.gridSwipes[layoutKey] : undefined));
  const setGridSwipes = useUi((s) => s.setGridSwipes);
  const swipes = shownSwipes(savedSwipes, new Set(keys));
  const swipeOf = new Map(swipes.flatMap((s) => s.keys.map((k) => [k, s] as const)));
  const cellKeys = keys.filter((k) => (swipeOf.get(k)?.keys[0] ?? k) === k);
  const cols = columns ?? bestColumns(
    cellKeys.map((k) => byKey.get(k)!).map((p) => p.width / Math.max(1, p.height)),
    area.w,
    area.h,
  );
  // Rows of cells: as arranged by hand, else automatic.
  const saved = useUi((s) => (layoutKey ? s.gridLayouts[layoutKey] : undefined));
  const setGridLayout = useUi((s) => s.setGridLayout);
  const rows = arrange(cellKeys, saved, cols);
  // Every panel in the order shown (a swipe's left to right).
  const ordered = rows.flat().flatMap((k) => swipeOf.get(k)?.keys ?? [k]).map((k) => byKey.get(k)!);
  const notify = useLayers((s) => s.notify);

  /** Put the panel (or swipe) ``dragged`` onto ``target``'s cell: one swipe,
   * the target's panels on the left. Only images of one pixel size. */
  const swipeOnto = (dragged: string, target: string) => {
    const from = swipeOf.get(dragged);
    const onto = swipeOf.get(target);
    const all = [...(onto?.keys ?? [target]), ...(from?.keys ?? [dragged])];
    const t = byKey.get(target)!;
    if (!all.every((k) => byKey.get(k)!.width === t.width && byKey.get(k)!.height === t.height)) {
      notify("Only images of the same size can be put together (swiped)");
      return;
    }
    const rest = swipes.filter((s) => s !== from && s !== onto);
    setGridSwipes(layoutKey!, [...rest, { keys: all, cuts: evenCuts(all.length) }]);
  };
  /** A swipe's panels back as cells of their own, where the swipe was. */
  const split = (head: string) => {
    const s = swipeOf.get(head);
    if (!s) return;
    setGridSwipes(layoutKey!, swipes.filter((x) => x !== s));
    // An arrangement by hand keeps them where the swipe was; else the automatic grid.
    if (saved) setGridLayout(layoutKey!, rows.map((r) => r.flatMap((k) => (k === head ? s.keys : [k]))));
  };
  const setCuts = (head: string, cuts: number[]) =>
    setGridSwipes(layoutKey!, swipes.map((s) => (s.keys[0] === head ? { ...s, cuts } : s)));

  // Moving a panel: dragged by the strip along its top edge, dropped beside
  // another panel or in a new row above or below it.
  const [dragged, setDragged] = useState<string | null>(null);
  const [drop, setDrop] = useState<{ key: string; side: DropSide } | null>(null);
  const movable = !!layoutKey && panels.length > 1;
  const dropProps = (key: string) =>
    !movable
      ? {}
      : {
          onDragOver: (e: DragEvent) => {
            if (!dragged || !e.dataTransfer.types.includes(PANEL_MIME)) return;
            e.preventDefault();
            e.dataTransfer.dropEffect = "move";
            const side = sideOf(e);
            const next = key === dragged ? null : { key, side };
            if (next?.key !== drop?.key || next?.side !== drop?.side) setDrop(next);
          },
          onDragLeave: (e: DragEvent) => {
            if (!e.currentTarget.contains(e.relatedTarget as Node)) setDrop((d) => (d?.key === key ? null : d));
          },
          onDrop: (e: DragEvent) => {
            e.preventDefault();
            const side = sideOf(e);
            if (dragged && dragged !== key) {
              if (side === "onto") swipeOnto(dragged, key);
              else setGridLayout(layoutKey!, movePanel(rows, dragged, key, side));
            }
            setDragged(null);
            setDrop(null);
          },
        };
  const gripProps = (key: string) =>
    !movable
      ? null
      : {
          draggable: true,
          onDragStart: (e: DragEvent) => {
            e.dataTransfer.setData(PANEL_MIME, key);
            e.dataTransfer.effectAllowed = "move";
            // The whole panel as the drag image.
            const panel = e.currentTarget.parentElement;
            if (panel) e.dataTransfer.setDragImage(panel, e.nativeEvent.offsetX, e.nativeEvent.offsetY);
            setDragged(key);
          },
          onDragEnd: () => {
            setDragged(null);
            setDrop(null);
          },
        };

  // The edited panel publishes for the FFT (the first one if it is hidden).
  const publishKey = panels.some((p) => p.layer.key === active) ? active : ordered[0]?.layer.key;

  // Fit and 1:1 for every distinct view (panels sharing a key follow each other).
  const controls = useRef(new Map<string, { current: ViewControls | null }>());
  const controlRef = (viewKey: string) => {
    let r = controls.current.get(viewKey);
    if (!r) controls.current.set(viewKey, (r = { current: null }));
    return r;
  };
  const eachView = (fn: (c: ViewControls) => void) => {
    for (const k of new Set(panels.map((p) => p.viewKey))) {
      const c = controls.current.get(k)?.current;
      if (c) fn(c);
    }
  };

  const first = ordered[0];
  const zoom = useDisplay((s) => (first ? s.views[first.viewKey]?.zoom : undefined));

  // The export dialog, opened on the panels shown at that moment.
  const [exporting, setExporting] = useState<{ panels: SnapshotPanel[]; cols: number[]; name: string } | null>(null);
  const saveImage = () => {
    const ready = (p: GridPanel) => !!(p.layer.frame && p.layer.display);
    const shown = ordered.filter(ready);
    if (!shown.length) return;
    // The figure keeps the rows as shown (a swipe's panels side by side).
    const lengths = rows
      .map((r) => r.flatMap((k) => swipeOf.get(k)?.keys ?? [k]).filter((k) => ready(byKey.get(k)!)).length)
      .filter((n) => n > 0);
    setExporting({
      name: `${safeFileName(shown.map((p) => p.layer.label).join("+"))}.png`,
      cols: lengths,
      panels: shown.map((p) => ({
        label: p.layer.label,
        colour: isColour(p.layer.display!.colormap) ? p.layer.display!.colormap : undefined,
        layers: [{ key: p.layer.key, frame: p.layer.frame!, display: p.layer.display!, opacity: 1 }],
        width: p.width,
        height: p.height,
        calX: p.calX,
      })),
    });
  };
  const save = useRef(saveImage);
  save.current = saveImage;
  const onSave = useRef(() => save.current()).current;

  return (
    <div className="image-view">
      <div className="viewer-grid-wrap">
        <div ref={areaRef} className={`viewer-grid${dragged ? " moving" : ""}`} style={{ gap: GAP }}>
          {rows.map((row) => (
            <div key={row.join("|")} className="viewer-grid-row" style={{ gap: GAP }}>
              {row.map((k) => {
                const p = byKey.get(k)!;
                const swipe = swipeOf.get(k);
                if (swipe) {
                  return (
                    <SwipeCell
                      key={k}
                      panels={swipe.keys.map((m) => byKey.get(m)!)}
                      cuts={swipe.cuts}
                      onCuts={(cuts) => setCuts(k, cuts)}
                      onSplit={() => split(k)}
                      activeKey={swipe.keys.includes(publishKey ?? "") ? publishKey! : null}
                      first={p === first}
                      onActivate={onActivate}
                      interaction={interaction}
                      renderOverlay={renderOverlay}
                      controlRef={controlRef(p.viewKey)}
                      onSave={onSave}
                      onRemove={(m) => onRemove?.(m) ?? null}
                      scanFactor={scanFactor}
                      fftView={fftView}
                      loupeGroup={layoutKey ?? fftView ?? "grid"}
                      grip={gripProps(k)}
                      dropProps={dropProps(k)}
                      dropSide={drop?.key === k ? drop.side : null}
                      dragging={dragged === k}
                    />
                  );
                }
                return (
                  <GridCell
                    key={k}
                    p={p}
                    active={k === publishKey}
                    first={p === first}
                    onActivate={() => onActivate(k)}
                    interaction={interaction}
                    renderOverlay={renderOverlay}
                    controlRef={controlRef(p.viewKey)}
                    onSave={onSave}
                    onRemove={onRemove?.(k) ?? null}
                    scanFactor={scanFactor}
                    fftView={fftView}
                    loupeGroup={layoutKey ?? fftView ?? "grid"}
                    grip={gripProps(k)}
                    dropProps={dropProps(k)}
                    dropSide={drop?.key === k ? drop.side : null}
                    dragging={dragged === k}
                  />
                );
              })}
              {/* The automatic grid keeps its columns: a short last row is padded. */}
              {!saved && Array.from({ length: cols - row.length }, (_, i) => <div key={`pad${i}`} className="grid-pad" />)}
            </div>
          ))}
          {!panels.length && empty && <div className="image-message">{empty}</div>}
        </div>
      </div>
      <div className="readout">
        <span className="readout-pos" />
        <span className="readout-zoom">
          {zoom !== undefined && `${Math.round(zoom * 100)}%`}
          <button className="link-button" onClick={() => eachView((c) => c.fit())} title="Fit all panels (F, or double-click a panel)">
            Fit
          </button>
          <button className="link-button" onClick={() => eachView((c) => c.oneToOne())} title="One screen pixel per data pixel">
            1:1
          </button>
          {(saved || swipes.length > 0) && (
            <button
              className="link-button"
              onClick={() => {
                setGridLayout(layoutKey!, null);
                setGridSwipes(layoutKey!, null);
              }}
              title="Back to the automatic grid (swipes split)"
            >
              Reset layout
            </button>
          )}
          <button
            className="link-button"
            onClick={saveImage}
            disabled={!panels.some((p) => p.layer.frame)}
            title="Save the grid as shown, at full resolution, as PNG"
          >
            Save PNG
          </button>
        </span>
      </div>
      {exporting && (
        <PngExportDialog
          panels={exporting.panels}
          cols={exporting.cols}
          grid
          name={exporting.name}
          onClose={() => setExporting(null)}
        />
      )}
    </div>
  );
}

// A swipe's dividers stay at least this far apart (fraction of its width).
const MIN_BAND = 0.01;

/** Panels of one pixel size put together in one cell (a swipe): stacked, each
 * shown between the dividers around it (left to right), all at one pan and
 * zoom. Dragging a divider shows more of one and less of its neighbour.
 * Right-click: split them back into cells of their own. */
function SwipeCell({
  panels, cuts, onCuts, onSplit, activeKey, first, onActivate, interaction, renderOverlay, controlRef, onSave,
  onRemove, scanFactor, fftView, loupeGroup, grip, dropProps, dropSide, dragging,
}: {
  panels: GridPanel[];
  cuts: number[];
  onCuts: (cuts: number[]) => void;
  onSplit: () => void;
  /** The member being edited, if one is. */
  activeKey: string | null;
  first: boolean;
  onActivate: (key: string) => void;
  interaction?: Interaction;
  renderOverlay?: (t: Transform, p: GridPanel) => ReactNode;
  controlRef: { current: ViewControls | null };
  onSave: () => void;
  onRemove: (key: string) => (() => void) | null;
  scanFactor?: number;
  fftView?: string;
  loupeGroup?: string;
  grip: object | null;
  dropProps: object;
  dropSide: DropSide | null;
  dragging: boolean;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  // The dividers are fixed in the images (fractions of their width): on
  // screen they follow the pan and zoom, as the images under them do.
  const viewKey = panels[0].viewKey;
  const imageWidth = panels[0].width;
  const view = useDisplay((s) => s.views[viewKey]);
  const [boxWidth, setBoxWidth] = useState(0);
  useLayoutEffect(() => {
    const el = box.current!;
    setBoxWidth(el.clientWidth);
    const ro = new ResizeObserver(() => setBoxWidth(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  /** Screen x in the cell (px) of image fraction ``f``; the cell's fraction until the view is known. */
  const screenOf = (f: number, v = view, w = boxWidth) =>
    v ? (f * imageWidth - v.cx) * v.zoom + w / 2 : f * w;
  /** Image fraction at screen x (px) in the cell. */
  const fractionAt = (x: number, v = view, w = boxWidth) =>
    v ? ((x - w / 2) / v.zoom + v.cx) / Math.max(1, imageWidth) : x / Math.max(1, w);
  // Each band on screen: from its left divider (or the image's left edge, or
  // further) to its right one, clipped to the cell.
  const edges = [-Infinity, ...cuts.map((c) => screenOf(c)), Infinity].map((x) => Math.min(Math.max(x, 0), boxWidth));
  const px = (x: number) => `${x}px`;
  // A divider follows the pointer, kept between its neighbours.
  const dragCut = (i: number) => (e: ReactPointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    const el = e.currentTarget;
    el.setPointerCapture(e.pointerId);
    const move = (ev: PointerEvent) => {
      const cell = box.current!;
      const r = cell.getBoundingClientRect();
      const f = fractionAt(ev.clientX - r.left - cell.clientLeft, useDisplay.getState().views[viewKey], cell.clientWidth);
      const lo = (i > 0 ? cuts[i - 1] : 0) + MIN_BAND;
      const hi = (i < cuts.length - 1 ? cuts[i + 1] : 1) - MIN_BAND;
      const next = [...cuts];
      next[i] = Math.min(Math.max(f, lo), hi);
      onCuts(next);
    };
    const up = () => {
      el.removeEventListener("pointermove", move);
      el.removeEventListener("pointerup", up);
      el.removeEventListener("pointercancel", up);
    };
    el.addEventListener("pointermove", move);
    el.addEventListener("pointerup", up);
    el.addEventListener("pointercancel", up);
  };
  return (
    <div
      ref={box}
      className={`grid-panel swipe-panel${activeKey ? " active" : ""}${dragging ? " dragging" : ""}`}
      {...dropProps}
      // Its own menu (split), in place of the images' own.
      onContextMenuCapture={(e) => {
        e.preventDefault();
        e.stopPropagation();
        setMenu({ x: e.clientX, y: e.clientY });
      }}
    >
      {grip && <div className="panel-grip" title="Drag to move the panel" {...grip} />}
      {dropSide && <div className={`panel-drop ${dropSide}`} aria-hidden />}
      {panels.map((p, i) => {
        const k = p.layer.key;
        return (
          <div
            key={k}
            className="swipe-layer"
            style={{ clipPath: `inset(0 ${px(boxWidth - edges[i + 1])} 0 ${px(edges[i])})` }}
            onPointerDownCapture={() => onActivate(k)}
          >
            <SwipeImage
              p={p}
              active={k === activeKey}
              // The scale bar at the bottom right: the rightmost image's.
              scaleBar={first && i === panels.length - 1}
              controlRef={i === 0 ? controlRef : undefined}
              interaction={interaction}
              renderOverlay={renderOverlay}
              onSave={onSave}
              scanFactor={scanFactor}
              fftView={fftView}
              loupeGroup={loupeGroup}
            />
          </div>
        );
      })}
      {panels.map((p, i) => {
        const remove = onRemove(p.layer.key);
        const colormap = p.layer.display?.colormap;
        return (
          <span
            key={p.layer.key}
            className="panel-label swipe-label"
            // Within its band.
            style={{
              left: px(edges[i] + 6),
              maxWidth: px(Math.max(0, edges[i + 1] - edges[i] - 12)),
              // No label for a band panned out of view (or too narrow for one).
              visibility: edges[i + 1] - edges[i] < 24 ? "hidden" : undefined,
            }}
            title={p.layer.label}
          >
            {colormap && isColour(colormap) && <span className="editing-swatch" style={{ background: colormap }} />}
            {p.layer.label}
            {remove && (
              <button
                className="panel-remove"
                title={`Remove ${p.layer.label} from the view`}
                aria-label={`Remove ${p.layer.label} from the view`}
                onPointerDown={(e) => e.stopPropagation()}
                onClick={remove}
              >
                <CloseIcon />
              </button>
            )}
          </span>
        );
      })}
      {cuts.map((c, i) => (
        <div
          key={i}
          className="swipe-divider"
          style={{
            left: px(screenOf(c)),
            // Panned out of the cell: not drawn.
            display: screenOf(c) < 0 || screenOf(c) > boxWidth ? "none" : undefined,
          }}
          onPointerDown={dragCut(i)}
          title="Drag to show more of either side"
          role="separator"
          aria-orientation="vertical"
          aria-valuenow={Math.round(c * 100)}
        />
      ))}
      {menu && (
        <ContextMenu
          x={menu.x}
          y={menu.y}
          items={[{ label: "Split", title: "Back to a panel each", onSelect: onSplit }]}
          onClose={() => setMenu(null)}
        />
      )}
    </div>
  );
}

/** One image of a swipe: as a grid panel's, without its label (the swipe draws them). */
function SwipeImage({
  p, active, scaleBar, controlRef, interaction, renderOverlay, onSave, scanFactor, fftView, loupeGroup,
}: {
  p: GridPanel;
  active: boolean;
  scaleBar: boolean;
  controlRef?: { current: ViewControls | null };
  interaction?: Interaction;
  renderOverlay?: (t: Transform, p: GridPanel) => ReactNode;
  onSave: () => void;
  scanFactor?: number;
  fftView?: string;
  loupeGroup?: string;
}) {
  const { layer } = p;
  const layers = useMemo(
    () => [{ ...layer, opacity: p.background ?? 1, visible: true }],
    [layer.key, layer.label, layer.frame, layer.display, p.background], // eslint-disable-line react-hooks/exhaustive-deps
  );
  return (
    <ImageView
      viewKey={p.viewKey}
      follow
      layers={layers}
      fullWidth={p.width}
      fullHeight={p.height}
      calX={p.calX}
      calY={p.calY}
      loading={p.loading ?? (layer.frame ? null : "Loading…")}
      error={p.error}
      interaction={interaction}
      renderOverlay={renderOverlay && ((t) => renderOverlay(t, p))}
      analysisKey={layer.key}
      publish={active}
      fftView={fftView}
      loupeGroup={loupeGroup}
      scaleBar={scaleBar}
      readout={false}
      hoverChip
      scanFactor={scanFactor}
      onSave={onSave}
      controlRef={controlRef}
    />
  );
}

function GridCell({
  p, active, first, onActivate, interaction, renderOverlay, controlRef, onSave, onRemove, scanFactor, fftView,
  loupeGroup, grip, dropProps, dropSide, dragging,
}: {
  /** The panels share the magnifier (see ImageView's ``loupeGroup``). */
  loupeGroup?: string;
  p: GridPanel;
  active: boolean;
  first: boolean;
  onActivate: () => void;
  interaction?: Interaction;
  renderOverlay?: (t: Transform, p: GridPanel) => ReactNode;
  controlRef: { current: ViewControls | null };
  onSave: () => void;
  onRemove: (() => void) | null;
  scanFactor?: number;
  fftView?: string;
  /** The strip along the top edge that moves the panel (null: it can't move). */
  grip: object | null;
  dropProps: object;
  /** A moved panel would land on this side. */
  dropSide: DropSide | null;
  dragging: boolean;
}) {
  const { layer } = p;
  const layers = useMemo(
    () => [{ ...layer, opacity: p.background ?? 1, visible: true }],
    [layer.key, layer.label, layer.frame, layer.display, p.background], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const colormap = layer.display?.colormap;
  return (
    <div
      className={`grid-panel${active ? " active" : ""}${dragging ? " dragging" : ""}`}
      onPointerDownCapture={onActivate}
      {...dropProps}
    >
      {grip && <div className="panel-grip" title="Drag to move the panel" {...grip} />}
      {dropSide && <div className={`panel-drop ${dropSide}`} aria-hidden />}
      <ImageView
        viewKey={p.viewKey}
        follow
        layers={layers}
        fullWidth={p.width}
        fullHeight={p.height}
        calX={p.calX}
        calY={p.calY}
        loading={p.loading ?? (layer.frame ? null : "Loading…")}
        error={p.error}
        interaction={interaction}
        renderOverlay={renderOverlay && ((t) => renderOverlay(t, p))}
        analysisKey={layer.key}
        publish={active}
        fftView={fftView}
        loupeGroup={loupeGroup}
        scaleBar={first}
        readout={false}
        hoverChip
        scanFactor={scanFactor}
        onSave={onSave}
        controlRef={controlRef}
      >
        <span className="panel-label">
          {colormap && isColour(colormap) && <span className="editing-swatch" style={{ background: colormap }} />}
          {layer.label}
          {onRemove && (
            <button
              className="panel-remove"
              title={`Remove ${layer.label} from the view`}
              aria-label={`Remove ${layer.label} from the view`}
              onPointerDown={(e) => e.stopPropagation()}
              onClick={onRemove}
            >
              <CloseIcon />
            </button>
          )}
        </span>
      </ImageView>
    </div>
  );
}
