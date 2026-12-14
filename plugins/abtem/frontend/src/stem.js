// STEM imaging of a Potential: the probe and scan form (a flexible annular
// detector: the scattering kept to the sampling's limit), images of a run's
// detectors generated from its polar data, and post-processing of its images.

import { MAX_SWEEP, angleRange, savedValues, spanOf, sweepControls, sweepOf, typedOf, typedValues } from "./sweep.js";

const API = "/api/plugins/abtem";
const ENERGY = { initial: 300, min: 20, max: 1000 };
const STEM = {
  semiangle: 20,
  // The cell a probe is given by default, so it doesn't wrap into itself.
  probeExtent: 20,
  maxTile: 64,
  minSampling: 0.01,
  step: 1,
  maxGpts: 4096,
  batchBytes: 256 * 1024 ** 2,
  // A segmented detector's rings and segments per ring at most (the backend's).
  maxRings: 8,
  maxSegments: 32,
  maxInterpolation: 10,
};
// Detectors to add: abTEM's scan and detect walkthrough (BF, MAADF, HAADF; the
// quickstart's BF is 0 to the convergence), the usual ABF, half to all of the
// convergence, and ADF, the convergence to the largest angle. Their angles follow
// the convergence until edited; outer angles are cut to what the sampling allows.
const DETECTORS = [
  { name: "BF", inner: () => 0, outer: (alpha) => alpha, title: "0 to the convergence" },
  { name: "ABF", inner: (alpha) => alpha / 2, outer: (alpha) => alpha, title: "Half to all of the convergence" },
  { name: "ADF", inner: (alpha) => alpha, outer: (alpha, limit) => limit, title: "The convergence to the largest angle" },
  { name: "MAADF", inner: () => 50, outer: () => 120, title: "50–120 mrad" },
  { name: "HAADF", inner: () => 90, outer: () => 200, title: "90–200 mrad" },
];
const CUSTOM = { name: "Detector", inner: (alpha) => alpha, outer: (alpha, limit) => limit };
// The detectors listed to generate on each run, and each potential's probe CTF, kept while the page is open.
const detectorLists = new Map();
const probeChoice = new Map();
const detectorChoice = new Map();
const algorithmChoice = new Map();
// What runs compute on, kept for every potential while the page is open.
let deviceChoice = "cpu";
// A segmented detector as it starts: one ring of four quadrants (as for DPC),
// over the bright-field disc (outer empty: the probe's convergence).
const SEGMENTED_DEFAULT = { inner: "", outer: "", rings: "1", segments: "4", rotation: "" };
// The STEM process's detector choices.
const DETECTOR_KINDS = [
  { key: "annular", label: "Annular", title: "A flexible annular detector: the scattering kept, images of any annulus made afterwards" },
  { key: "segmented", label: "Segmented", title: "An annulus cut into rings and segments: a stack of the segments (e.g. for DPC)" },
  { key: "pixelated", label: "Pixelated", title: "A diffraction pattern at every position: 4D-STEM data" },
];
const ALGORITHMS = [
  { key: "multislice", label: "Multislice", title: "Every position's probe taken through the potential" },
  { key: "prism", label: "PRISM", title: "The probe's plane waves taken through once, then added up for each position: faster for large scans" },
];
const DEVICES = [
  { key: "cpu", label: "Processor", title: "On the computer's processor" },
  { key: "gpu", label: "GPU", title: "On the NVIDIA card: the same result, about 20–40× faster for multislice" },
];
// The least a scan needs of the GPU's memory, in waves beside the potential (the backend's ``gpu_bytes``).
const GPU_WAVES = 36;
const GPU_PROPAGATION = 0.5 * 1024 ** 3; // bytes: PRISM's plane waves under way there (the backend's)
const GPU_SHARE = 0.9; // of the card's free memory, for a run
// What a scan position costs in PRISM, in plane waves (measured on SrTiO3).
const PRISM_POSITION = 1 / 8;
let detectorId = 0;
const ANTIALIAS = 2 / 3;
const BYTES = ["B", "kB", "MB", "GB"];

// Badge colours of the STEM objects: apart from the app's and the plugin's.
export const STEM_BADGES = {
  stem: "#b2749a",
  bf: "#857b56",
  abf: "#47362e",
  adf: "#7a994c",
  maadf: "#644970",
  haadf: "#7c0899",
  detector: "#04470a",
  segment: "#1f6f8b",
  segments: "#1f6f8b",
};

/** A detector's angle, or its values if it is swept. */
const angleText = (x, key) => (x.sweep?.[key] ? spanOf(savedValues(x.sweep[key]), (v) => num(v, 2), "–") : num(x[key], 2));

/** Detector rows with their angles: those typed (or a sweep's first value),
 * else their preset's at convergence ``alpha`` (the outer cut to ``top``),
 * and whether they can be used: every inner angle below every outer one. */
const resolved = (rows, alpha, top) => rows.map((r) => {
  const preset = DETECTORS.find((p) => p.name === r.preset) ?? CUSTOM;
  const typed = (key, text) => (r.range?.[key] ? String(typedValues(r.range[key])?.[0] ?? "") : r[key] ?? text);
  const inner = typed("inner", num(alpha > 0 ? preset.inner(alpha) : 0, 2));
  const outer = typed("outer", num(alpha > 0 ? Math.min(preset.outer(alpha, top), top) : 0, 2));
  const values = (key, text) => (r.range?.[key] ? typedValues(r.range[key]) : text.trim() !== "" ? [Number(text)] : null);
  const lows = values("inner", inner);
  const highs = values("outer", outer);
  const ok = !!lows && !!highs && lows.length * highs.length <= MAX_SWEEP && Math.min(...lows) >= 0 && Math.max(...lows) < Math.min(...highs);
  return { ...r, inner, outer, lows, highs, ok, beyond: !!highs && Math.max(...highs) > top, combinations: lows && highs ? lows.length * highs.length : 0 };
});
/** A CTF's lens as a probe: energy, convergence, defocus, Cs, and C5 and astigmatism when set; a swept setting by its values. */
const lensSummary = (s) => {
  const at = (key, label, units, text) => (s.sweep?.[key] ? `${label}${spanOf(savedValues(s.sweep[key]), (v) => num(v, 2))}${units}` : text);
  return [
    `${num(s.energy_kv)} kV`,
    at("semiangle", "", " mrad", `${num(s.semiangle, 1)} mrad`),
    at("defocus", "Δf ", " Å", `Δf ${num(s.defocus, 1)} Å`),
    at("cs_um", "Cs ", " µm", `Cs ${num(s.cs_um, 2)} µm`),
    s.c5_mm || s.sweep?.c5_mm ? at("c5_mm", "C5 ", " mm", `C5 ${num(s.c5_mm, 2)} mm`) : null,
    s.astigmatism || s.sweep?.astigmatism
      ? at("astigmatism", "A1 ", " Å", `A1 ${num(s.astigmatism, 1)} Å`) + at("astigmatism_angle", " at ", "°", ` at ${num(s.astigmatism_angle, 1)}°`) : null,
  ].filter(Boolean).join(" · ");
};
// A detector's badge colour: its name's own, or the generic one (as the run's images get).
const badgeOf = (name) => STEM_BADGES[DETECTORS.some((p) => p.name === name) ? name.toLowerCase() : "detector"];
/** A time left (s) in words: "40 s", "12 min", "2 h 5 min". */
const timeText = (s) => {
  const min = Math.round(s / 60);
  return s < 60 ? `${Math.round(s)} s` : min < 60 ? `${min} min` : `${Math.floor(min / 60)} h${min % 60 ? ` ${min % 60} min` : ""}`;
};

const wavelength = (kv) => 12.39842 / Math.sqrt(kv * (2 * 510.99895 + kv));
const num = (x, digits = 4) => String(+Number(x).toFixed(digits));
const size = (bytes) => {
  let i = 0;
  while (bytes >= 1024 && i < BYTES.length - 1) {
    bytes /= 1024;
    i += 1;
  }
  return `${bytes < 10 && i > 0 ? bytes.toFixed(1) : Math.round(bytes)} ${BYTES[i]}`;
};

// The scan area as a rectangle on a potential's view (data pixels). The view
// shows x to the right and y up, so the scan's y fractions count from the bottom.
const scanRectKey = (d) => `abtem-stem-scan:${d.id}`;
const rectOf = (a, b, width, height) => ({ x0: a[0] * width, x1: b[0] * width, y0: (1 - b[1]) * height, y1: (1 - a[1]) * height });
const fractionsOf = (r, width, height) => [[r.x0 / width, 1 - r.y1 / height], [r.x1 / width, 1 - r.y0 / height]];
const sameRect = (r, q) => !!r && !!q && ["x0", "x1", "y0", "y1"].every((k) => Math.abs(r[k] - q[k]) < 1e-6);

/** A number in short scientific notation (1.2e6). */
const sci = (x) => Number(x.toPrecision(2)).toExponential().replace("e+", "e");
export function activateStem(host, { useProjectCtfs, ctfLabel, ParamsSection, editButtons, infoRow, made }) {
  const { React } = host;
  const h = React.createElement;
  const { RangeCell } = sweepControls(React);

  const row = (label, value, title, key = label) => [
    h("dt", { key: `${key}-t`, title }, label),
    h("dd", { key: `${key}-d` }, value),
  ];

  const swept = (x) => Object.values(x.range ?? {}).some(Boolean);
  const detectorWarnings = (rows, upTo) => [
    ...rows.filter((x) => !x.ok).map((x) => h("p", {
      key: `${x.id}-order`, className: "model-warning small",
    }, `${x.name}: ${swept(x) ? "check the values" : "inner below outer"}`)),
    ...rows.filter((x) => x.ok && x.beyond).map((x) => h("p", { key: `${x.id}-beyond`, className: "model-warning small" }, `${x.name}: outer up to ${upTo}`)),
    ...rows.filter((x) => x.ok && swept(x)).map((x) => h("p", { key: `${x.id}-combinations`, className: "small" }, `${x.name}: ${x.combinations} combinations`)),
  ];

  /** The detectors: ``fixed`` ones already made (shown as they are), then
   * ``rows`` (``resolved``), renamed with a double-click and removed with ×,
   * and + Detector ▾ to add one from the presets or named by the user. */
  function DetectorList({ fixed = [], rows, setRows, top, disabled, single }) {
    const [renaming, setRenaming] = React.useState(null);
    const [menu, setMenu] = React.useState(null);
    const edit = (id, change) => setRows((all) => all.map((r) => (r.id === id ? { ...r, ...change } : r)));
    const add = (preset) => {
      detectorId += 1;
      const id = `detector-${detectorId}`;
      setRows((all) => [...all, { id, name: preset?.name ?? CUSTOM.name, preset: preset?.name ?? null, inner: null, outer: null }]);
      if (!preset) setRenaming(id);
    };
    const have = new Set([...fixed, ...rows].map((x) => x.name));
    const items = [
      ...DETECTORS.map((p) => ({ label: p.name, title: p.title, checked: have.has(p.name), onSelect: () => add(p) })),
      { label: "Custom", title: "Named by you; the convergence to the largest angle", onSelect: () => add(null) },
    ];
    const angle = (label, value, set, extra) => h("input", {
      className: "cell-input", type: "number", min: 0, step: 1, value, disabled, "aria-label": label,
      onChange: (e) => set(e.target.value), ...extra,
    });
    const swatch = (name) => h("span", { className: "layer-swatch", style: { background: badgeOf(name) } });
    return h(React.Fragment, null,
      h("p", { className: "process-heading small", title: "Inner and outer angles (mrad)" }, "Detectors"),
      h("ul", { className: "group-list" },
        fixed.map((x, i) => h("li", { key: `fixed-${i}`, className: "layer-row stem-detector made", title: "Already made" },
          swatch(x.name),
          h("span", { className: "layer-label" }, x.name),
          h("span", { className: "stem-angle" }, angleText(x, "inner")),
          h("span", { className: "stem-angle" }, angleText(x, "outer")),
          h("span", null))),
        rows.map((x) => h(React.Fragment, { key: x.id },
          h("li", { className: "layer-row stem-detector", title: "Double-click the name to rename" },
            swatch(x.name),
            renaming === x.id
              ? h("input", {
                className: "cell-input", autoFocus: true, defaultValue: x.name, maxLength: 24, "aria-label": "Detector name",
                onFocus: (e) => e.target.select(),
                onBlur: (e) => {
                  const name = e.target.value.trim();
                  if (name) edit(x.id, { name });
                  setRenaming(null);
                },
                onKeyDown: (e) => {
                  if (e.key === "Enter") e.target.blur();
                  if (e.key === "Escape") setRenaming(null);
                },
              })
              : h("span", { className: "layer-label", onDoubleClick: () => !disabled && setRenaming(x.id) }, x.name),
            angle(`${x.name} inner`, x.inner, (v) => edit(x.id, { inner: v }), { disabled: disabled || !!x.range?.inner }),
            angle(`${x.name} outer`, x.outer, (v) => edit(x.id, { outer: v }), { max: top || undefined, disabled: disabled || !!x.range?.outer }),
            single ? h("span", null) : h("button", {
              className: "icon-button", title: `Remove ${x.name}`, disabled,
              onClick: () => setRows((all) => all.filter((r) => r.id !== x.id)),
            }, "×")),
          // Each angle can be a range instead, beside the other angle or its sweep's nearest value.
          h("li", { className: `layer-row stem-range${swept(x) ? " on" : ""}` }, ["inner", "outer"].map((key) => h(React.Fragment, { key },
            h("span", { className: "muted small" }, key === "inner" ? "Inner" : "Outer"),
            h(RangeCell, {
              name: `${x.name} ${key}`, disabled,
              range: x.range?.[key] ?? null,
              setRange: (r) => edit(x.id, { range: { ...x.range, [key]: r } }),
              begin: angleRange(key, key === "outer" ? Math.max(...x.lows ?? [x.inner]) : Number(x.inner),
                key === "inner" ? Math.min(...x.highs ?? [x.outer]) : Number(x.outer), top),
            }))))))),
      !single && h("div", { className: "virtual-row" },
        h("button", {
          className: "secondary",
          "aria-haspopup": "menu",
          disabled,
          onMouseDown: (e) => menu && e.stopPropagation(),
          onClick: (e) => {
            if (menu) return setMenu(null);
            const r = e.currentTarget.getBoundingClientRect();
            return setMenu({ x: r.left, y: r.bottom + 4 });
          },
        }, "+ Detector ▾"),
        menu && h(host.ContextMenu, { x: menu.x, y: menu.y, items, onClose: () => setMenu(null) })));
  }

  /** The names of a segmented detector's segments, ring by ring (as the
   * backend's): A, B, … with one ring; 1A, 1B, …, 2A, … with more. */
  const segmentNames = (rings, segments) => {
    const letters = Array.from({ length: segments }, (_, k) => (k < 26 ? String.fromCharCode(65 + k) : `S${k + 1}`));
    return rings === 1 ? letters : Array.from({ length: rings }, (_, r) => letters.map((x) => `${r + 1}${x}`)).flat();
  };

  /** A segmented detector in the diffraction plane, as abTEM bins it: the
   * annulus ``inner``–``outer`` (mrad) cut into ``rings`` and ``segments``,
   * segment A from ``rotation``° counter-clockwise from +kx (ky up, as the
   * images show x and y); the probe's bright-field disc (``alpha``) dashed,
   * the sampling's limit (``top``) dotted. */
  function SegmentSchematic({ inner, outer, rings, segments, rotation, alpha, top, selected, onPick }) {
    const size = 200;
    const c = size / 2;
    const R = 84;
    // The scale: the detector and the bright-field disc fill it (the
    // sampling's limit is drawn only when it is that close; else in the caption).
    const span = Math.max(outer, alpha) * 1.15 || 1;
    const showLimit = top > 0 && top <= span;
    const rad = (mrad) => (mrad / span) * R;
    const pt = (r, deg) => [c + r * Math.cos((deg * Math.PI) / 180), c - r * Math.sin((deg * Math.PI) / 180)];
    const f = (x) => x.toFixed(2);
    const names = segmentNames(rings, segments);
    const dr = (outer - inner) / rings;
    const da = 360 / segments;
    const regions = [];
    for (let r = 0; r < rings; r++) {
      for (let k = 0; k < segments; k++) {
        const r0 = rad(inner + r * dr);
        const r1 = rad(inner + (r + 1) * dr);
        const a0 = rotation + k * da;
        const a1 = a0 + da;
        let d;
        if (segments === 1) {
          // A whole ring: two circles, the inner one cut out.
          const circle = (q) => `M${f(c + q)} ${f(c)}A${f(q)} ${f(q)} 0 1 0 ${f(c - q)} ${f(c)}A${f(q)} ${f(q)} 0 1 0 ${f(c + q)} ${f(c)}Z`;
          d = circle(r1) + (r0 > 0 ? circle(r0) : "");
        } else {
          // Counter-clockwise on screen (y down): sweep 0 outwards, 1 back.
          const large = da > 180 ? 1 : 0;
          const [x0, y0] = pt(r1, a0);
          const [x1, y1] = pt(r1, a1);
          const [x2, y2] = pt(r0, a1);
          const [x3, y3] = pt(r0, a0);
          d = `M${f(x0)} ${f(y0)}A${f(r1)} ${f(r1)} 0 ${large} 0 ${f(x1)} ${f(y1)}`
            + (r0 > 0 ? `L${f(x2)} ${f(y2)}A${f(r0)} ${f(r0)} 0 ${large} 1 ${f(x3)} ${f(y3)}Z` : `L${f(c)} ${f(c)}Z`);
        }
        const [lx, ly] = pt((r0 + r1) / 2, segments === 1 ? 90 : a0 + da / 2);
        regions.push({ d, name: names[r * segments + k], lx, ly, shade: (r + k) % 2, big: (r1 - r0) > 11 && (r1 + r0) * Math.PI / segments > 14 });
      }
    }
    return h("figure", { className: "stem-schematic" },
      h("svg", { viewBox: `0 0 ${size} ${size}`, role: "img", "aria-label": "Segmented detector" },
        showLimit && h("circle", { className: "seg-limit", cx: c, cy: c, r: rad(top) }),
        // With ``onPick``, a click shows that segment (index ring by ring); ``selected`` is the one shown.
        regions.map((g, i) => h("path", {
          key: g.name, d: g.d, fillRule: "evenodd",
          className: `seg-region${g.shade ? " alt" : ""}${i === selected ? " selected" : ""}${onPick ? " pick" : ""}`,
          ...(onPick && { onClick: () => onPick(i), role: "button", "aria-label": `Segment ${g.name}` }),
        }, onPick && h("title", null, `Segment ${g.name}`))),
        alpha > 0 && h("circle", { className: "seg-bf", cx: c, cy: c, r: rad(alpha) }),
        regions.filter((g) => g.big).map((g) => h("text", { key: `t${g.name}`, x: g.lx, y: g.ly, className: "seg-name" }, g.name)),
        // The axes, at the bottom left: +kx right, +ky up.
        h("g", { className: "seg-axes" },
          h("path", { d: "M10 190H34M30 186l4 4-4 4M10 190V166M6 170l4-4 4 4" }),
          h("text", { x: 37, y: 193 }, "kx"),
          h("text", { x: 4, y: 162 }, "ky"))),
      h("figcaption", { className: "small muted" },
        `${num(inner, 3)}–${num(outer, 3)} mrad · ${rings} × ${segments}`,
        alpha > 0 && h("span", { className: "seg-key bf" }, ` · α ${num(alpha, 3)}`),
        top > 0 && h("span", { className: "seg-key limit" }, ` · limit ${top}`)));
  }

  /** A probe scanned over a Potential, with annular detectors. ``initial`` (a
   * run's settings), ``done`` and ``target`` (that run): that run edited from
   * its Info tab, Update replacing it or Create copy. */
  function StemSection({ d, initial, done, target }) {
    const s = d.plugin.settings;
    const [cellX, cellY] = s.gpts.map((n, i) => n * s.sampling_xy[i]);
    const probeTile = [Math.ceil(STEM.probeExtent / cellX), Math.ceil(STEM.probeExtent / cellY)];
    const [engine, setEngine] = React.useState(null);
    // The probe: a CTF of the project, its lens (energy, aperture as the convergence, aberrations).
    const ctfs = useProjectCtfs(d.file_id, d.id);
    const [ctfId, setCtfId] = React.useState(() => (initial ? initial.ctf ?? null : probeChoice.get(d.id) ?? null));
    const probeCtfs = (ctfs ?? []).filter((c) => c.settings.semiangle !== null || c.settings.sweep?.semiangle);
    React.useEffect(() => {
      if (ctfs && !probeCtfs.some((c) => c.id === ctfId)) setCtfId(probeCtfs[0]?.id ?? null);
    }, [ctfs]); // eslint-disable-line react-hooks/exhaustive-deps
    React.useEffect(() => { if (ctfId && !initial) probeChoice.set(d.id, ctfId); }, [d.id, ctfId]); // eslint-disable-line react-hooks/exhaustive-deps
    const lens = probeCtfs.find((c) => c.id === ctfId)?.settings ?? null;
    const [tile, setTile] = React.useState((initial?.tile ?? probeTile).map(String));
    // The scan area is also a rectangle on the potential's view, moved and resized there.
    const scanKey = scanRectKey(d);
    const scanRect = host.useViewRect(scanKey);
    const [width, height] = s.gpts;
    const [from, setFrom] = React.useState(() => (initial ? initial.start.map(String)
      : scanRect ? fractionsOf(scanRect, width, height)[0].map((v) => num(v, 3)) : ["0", "0"]));
    const [to, setTo] = React.useState(() => (initial ? initial.end.map(String)
      : scanRect ? fractionsOf(scanRect, width, height)[1].map((v) => num(v, 3)) : ["1", "1"]));
    // The run's scan sampling is the one it used, whether typed or the Nyquist one.
    const [samplingText, setSamplingText] = React.useState(initial?.sampling ? String(initial.sampling) : "");
    const [step, setStep] = React.useState(String(initial?.step ?? STEM.step));
    // The detector scanned with, and a segmented one's settings (text as
    // typed; empty: inner 0, outer the probe's convergence, rotation 0),
    // kept per potential while the page is open.
    // (An edited run's own detector wins over those, and is not remembered.)
    const remember = (choice) => { if (!initial) detectorChoice.set(d.id, choice); };
    const [kind, setKindState] = React.useState(() => (initial ? initial.detector ?? "annular" : detectorChoice.get(d.id)?.kind ?? "annular"));
    const [seg, setSegState] = React.useState(() => (initial
      ? initial.segmented ? Object.fromEntries(Object.entries(initial.segmented).map(([k, v]) => [k, String(v)])) : SEGMENTED_DEFAULT
      : detectorChoice.get(d.id)?.seg ?? SEGMENTED_DEFAULT));
    // A pixelated detector's largest angle (mrad, as typed; empty: the sampling's limit).
    const [pix, setPixState] = React.useState(() => (initial ? String(initial.pixelated?.max_angle ?? "") : detectorChoice.get(d.id)?.pix ?? ""));
    const setKind = (k) => { setKindState(k); remember({ kind: k, seg, pix }); };
    const setSeg = (patch) => setSegState((old) => {
      const next = { ...old, ...patch };
      remember({ kind, seg: next, pix });
      return next;
    });
    const setPix = (v) => { setPixState(v); remember({ kind, seg, pix: v }); };
    // Multislice or PRISM, and PRISM's interpolation (as typed).
    const [algorithm, setAlgorithm] = React.useState(() => (initial ?? algorithmChoice.get(d.id))?.algorithm ?? "multislice");
    const [interpolation, setInterpolation] = React.useState(() => String((initial ?? algorithmChoice.get(d.id))?.interpolation ?? "1"));
    React.useEffect(() => { if (!initial) algorithmChoice.set(d.id, { algorithm, interpolation }); }, [d.id, algorithm, interpolation]);
    const [device, setDeviceState] = React.useState(() => (initial ? initial.device ?? "cpu" : deviceChoice));
    const onGpu = device === "gpu";
    const setDevice = (k) => {
      if (!initial) deviceChoice = k;
      setDeviceState(k);
      // The card's free memory changes.
      host.request(`${API}/engine`).then((e) => { if (mounted.current) setEngine(e); }).catch(() => undefined);
    };
    const [job, setJob] = React.useState(null);
    const [error, setError] = React.useState(null);
    // How many times the model repeats along x and y: 1/kx × 1/ky of the cell tiles the rest.
    const [periods, setPeriods] = React.useState(null);
    const mounted = React.useRef(true);
    const active = job?.status === "queued" || job?.status === "running";

    // ``replace``: the run an Update swaps this one into, even if the user has moved away meanwhile.
    // ``edit`` ({replace}, from the Edit form; replace null: Create copy) goes through ``made``, the normal path shows the file.
    const finish = React.useCallback(async (j, edit = null) => {
      const result = j.status === "done" && j.result?.file ? j.result : null;
      if (result && edit) {
        // The job's dataset is the last image the run made (a Segments stack, 4D data): the run is it or its parent.
        const x = result.file.datasets.find((y) => y.id === result.dataset_id);
        await made(result.file, x?.plugin?.item === "stem" ? x.id : x?.parent_id, edit.replace);
      }
      if (!mounted.current) return;
      setJob(j);
      if (j.status === "failed") setError(j.error);
      if (result && !edit) host.showFile(result.file, result.dataset_id);
    }, []);

    React.useEffect(() => {
      mounted.current = true;
      let stale = false;
      host.request(`${API}/engine`).then((e) => { if (!stale) setEngine(e); }).catch((e) => { if (!stale) setError(e.message); });
      host.request(`${API}/potentials/${d.id}/stem`)
        .then((r) => {
          if (!stale && r.job) host.followJob(r.job, (j) => { if (mounted.current) setJob(j); }).then(finish).catch((e) => setError(e.message));
        })
        .catch((e) => { if (!stale) setError(e.message); });
      host.request(`${API}/potentials/${d.id}/periods`).then((r) => { if (!stale) setPeriods(r.periods); }).catch(() => undefined);
      return () => {
        stale = true;
        mounted.current = false;
      };
    }, [d.id, finish]);

    const kv = lens?.energy_kv ?? ENERGY.initial;
    // A CTF's sweep: a scan for each combination, all at the sampling of the widest probe.
    const lensSweep = lens?.sweep ?? {};
    const sweeping = Object.keys(lensSweep).length > 0;
    const combinations = Object.values(lensSweep).reduce((n, r) => n * savedValues(r).length, 1);
    const aperture = lensSweep.semiangle;
    const widest = aperture ? Math.max(...savedValues(aperture)) : null;
    const alpha = widest ?? lens?.semiangle ?? 0;
    const energyOk = !!lens;
    const limit = (wavelength(kv) / (2 * s.potential.sampling)) * ANTIALIAS * 1000;
    const alphaOk = alpha > 0 && alpha <= limit;
    const tiles = tile.map(Number);
    const tileOk = tiles.every((n) => Number.isInteger(n) && n >= 1 && n <= STEM.maxTile);
    const a = from.map(Number);
    const b = to.map(Number);
    const regionOk = [0, 1].every((i) => from[i].trim() !== "" && to[i].trim() !== "" && a[i] >= 0 && a[i] < b[i] && b[i] <= 1);
    // The fields move the rectangle; the rectangle moved in the view sets the fields.
    React.useEffect(() => {
      if (!regionOk) return;
      const r = rectOf(a, b, width, height);
      if (!sameRect(r, host.getViewRect(scanKey))) host.setViewRect(scanKey, r);
    }, [from.join(), to.join(), regionOk, scanKey]); // eslint-disable-line react-hooks/exhaustive-deps
    // An edited run's scan moves the rectangle; the rectangle as it was must not move it back.
    // The rectangle as it was, put back when the edit ends (Cancel, or after Update / Create copy).
    const savedRect = React.useRef(initial ? { rect: host.getViewRect(scanKey) } : null);
    React.useEffect(() => () => {
      if (savedRect.current) host.setViewRect(scanKey, savedRect.current.rect);
    }, []); // eslint-disable-line react-hooks/exhaustive-deps
    const adopted = React.useRef(!initial);
    React.useEffect(() => {
      if (!adopted.current) {
        adopted.current = true;
        return;
      }
      if (!scanRect || (regionOk && sameRect(scanRect, rectOf(a, b, width, height)))) return;
      const [fa, fb] = fractionsOf(scanRect, width, height);
      setFrom(fa.map((v) => num(v, 3)));
      setTo(fb.map((v) => num(v, 3)));
    }, [scanRect]); // eslint-disable-line react-hooks/exhaustive-deps
    const nyquist = energyOk && alpha > 0 ? (wavelength(kv) * 1000) / (4 * alpha) : null;
    const given = samplingText.trim() !== "";
    const sampling = given ? Number(samplingText) : nyquist;
    const samplingOk = sampling !== null && Number.isFinite(sampling) && sampling >= STEM.minSampling && sampling <= 10;
    const stepValue = Number(step);
    const stepOk = stepValue >= 0.1 && stepValue <= 10;
    const positions = samplingOk && regionOk
      ? [0, 1].map((i) => Math.max(1, Math.ceil(Math.round(((b[i] - a[i]) * (i ? cellY : cellX) / sampling) * 1e9) / 1e9)))
      : null;
    // The flexible annular detector keeps the scattering out to the sampling's limit.
    const top = limit !== null ? Math.floor(limit) : 0;

    // A segmented detector: the annulus inner–outer cut into rings and
    // segments; the outer edge follows the probe's convergence until typed.
    const segmented = kind === "segmented";
    const segValue = {
      inner: seg.inner.trim() === "" ? 0 : Number(seg.inner),
      outer: seg.outer.trim() === "" ? alpha : Number(seg.outer),
      rings: Number(seg.rings),
      segments: Number(seg.segments),
      rotation: seg.rotation.trim() === "" ? 0 : Number(seg.rotation),
    };
    const segProblem = !segmented ? null
      : !(segValue.inner >= 0 && segValue.outer > segValue.inner) ? "Segments: 0 ≤ inner < outer"
      : segValue.outer > top ? `Segments: outer up to ${top} mrad at this sampling`
      : !(Number.isInteger(segValue.rings) && segValue.rings >= 1 && segValue.rings <= STEM.maxRings) ? `Rings: 1–${STEM.maxRings}`
      : !(Number.isInteger(segValue.segments) && segValue.segments >= 1 && segValue.segments <= STEM.maxSegments) ? `Segments per ring: 1–${STEM.maxSegments}`
      : !(Math.abs(segValue.rotation) <= 360) ? "Rotation: −360° to 360°"
      : null;

    // A pixelated detector: patterns out to the largest angle, their pixels
    // λ / extent of the tiled cell (square at the coarser), as abTEM makes them.
    const pixelated = kind === "pixelated";
    const annular = !segmented && !pixelated;
    const maxAngle = pix.trim() === "" ? top : Number(pix);
    const pixProblem = !pixelated ? null
      : !(maxAngle > 0) ? "Largest angle: above 0 mrad"
      : maxAngle > top ? `Largest angle: up to ${top} mrad at this sampling`
      : null;
    const prism = algorithm === "prism";
    const factor = prism ? Number(interpolation) : 1;
    const factorOk = Number.isInteger(factor) && factor >= 1 && factor <= STEM.maxInterpolation;
    // The cell each position's wave has: PRISM's interpolation cuts it.
    const windowXY = tileOk && factorOk ? [(cellX * tiles[0]) / factor, (cellY * tiles[1]) / factor] : null;
    const kStep = windowXY ? Math.max(...windowXY.map((l) => (wavelength(kv) * 1000) / l)) : null;
    const patternSide = pixelated && !pixProblem && kStep ? 2 * Math.floor(maxAngle / kStep) + 1 : null;

    // What a run keeps per position: the polar bins, a value per segment, or a pattern.
    const bins = segmented
      ? (segProblem ? null : segValue.rings * segValue.segments)
      : pixelated ? (patternSide ? patternSide * patternSide : null)
      : limit !== null && stepOk ? Math.floor(limit / stepValue) : null;
    const polarBytes = positions && bins ? positions[0] * positions[1] * bins * 4 * combinations : null;
    // A sweep is a scan for each combination (not for a pixelated detector, and not of a spread, which a probe here doesn't use).
    const sweepProblem = !sweeping ? null
      : pixelated ? "The CTF has a sweep: not for a pixelated detector"
      : lensSweep.focal_spread || lensSweep.angular_spread ? "The CTF sweeps a spread: not used by STEM"
      : null;

    const tiledX = s.gpts[0] * tiles[0];
    const tiledY = s.gpts[1] * tiles[1];
    const tooLarge = tileOk && Math.max(tiledX, tiledY) > STEM.maxGpts;
    const resources = host.useResources(polarBytes);
    const tooMuchPolar = resources.tooLarge;
    const small = windowXY && Math.min(...windowXY) < STEM.probeExtent;
    const divides = !tileOk || !factorOk || (tiledX % factor === 0 && tiledY % factor === 0);
    // PRISM's plane waves (those in the aperture, λ / window apart), and its speed against multislice's wave per position.
    const planeWaves = windowXY && alphaOk ? Math.PI * (alpha / 1000 / wavelength(kv)) ** 2 * windowXY[0] * windowXY[1] : null;
    const count = positions && positions[0] * positions[1] * combinations;
    const speedup = planeWaves && count ? count / (planeWaves + count * PRISM_POSITION) : null;
    const times = (x) => `≈ ${num(x, x < 3 ? 1 : 0)}×`;
    // Measured on the processor: not shown for the GPU.
    const speed = !speedup || onGpu ? null
      : prism ? (speedup > 1.2 ? `${times(speedup)} faster than multislice` : speedup < 0.8 ? `${times(1 / speedup)} slower than multislice` : "About the same as multislice")
      : speedup > 1.5 ? `PRISM: ${times(speedup)} faster` : null;
    let memory = null;
    if (tileOk && positions && polarBytes !== null && (!prism || planeWaves)) {
      const waves = Math.min(resources.threads * STEM.batchBytes, positions[0] * positions[1] * tiledX * tiledY * 8 * 4);
      // PRISM: its matrix (as the backend's ``prism_bytes``).
      const matrix = planeWaves * tiledX * tiledY * (4 / 9) * 8 * (onGpu ? (factor === 1 ? 1 : 2) : factor === 1 ? 2 : 3) + (onGpu ? GPU_PROPAGATION : 0);
      const potential = tiledX * tiledY * s.slices * 4;
      memory = onGpu
        ? Math.max(2.2 * potential, potential + Math.max(tiledX * tiledY * 8 * GPU_WAVES, prism ? matrix : 0))
        : potential + polarBytes + (prism ? matrix : waves);
    }
    const gpu = engine?.gpu;
    const gpuMissing = onGpu && !gpu?.installed;
    const gpuProblem = !onGpu || !engine ? null
      : !gpu ? "No NVIDIA GPU was found"
      : gpu.error ?? (!gpu.installed ? "Set up the GPU first: Settings › Plugins"
      : memory !== null && memory > GPU_SHARE * gpu.free ? `More than the GPU's free memory (${size(gpu.free)})` : null);
    const valid = energyOk && alphaOk && tileOk && regionOk && samplingOk && (!annular || stepOk) && !segProblem
      && !pixProblem && !sweepProblem && !tooLarge && !tooMuchPolar && factorOk && divides;

    // ``replace``: the run an Update swaps the result into (none: a new one).
    const go = async (replace) => {
      setError(null);
      try {
        const j = await host.runJob(`${API}/potentials/${d.id}/stem`, {
          ctf: ctfId,
          energy_kv: kv,
          semiangle: alpha,
          defocus: lens.defocus,
          cs_um: lens.cs_um,
          tile: tiles,
          start: a,
          end: b,
          sampling: given ? sampling : null,
          step: stepOk ? stepValue : STEM.step,
          detector: kind,
          segmented: segmented ? segValue : null,
          pixelated: pixelated ? { max_angle: maxAngle } : null,
          algorithm,
          interpolation: factor,
          device,
        }, (p) => { if (mounted.current) setJob(p); });
        await finish(j, done ? { replace } : null);
        if (done && j.status === "done") done();
      } catch (e) {
        if (mounted.current) setError(e.message);
      }
    };
    const number =(label, value, set, extra = {}) => h("input", {
      className: "cell-input",
      type: "number",
      value,
      disabled: active,
      "aria-label": label,
      onChange: (e) => set(e.target.value),
      ...extra,
    });
    const segNumber = (key, label, extra = {}) => number(label, seg[key], (v) => setSeg({ [key]: v }), extra);
    const pair = (label, values, set, extra = {}) => h("span", { className: "model-zone" },
      [0, 1].map((i) => number(`${label} ${"xy"[i]}`, values[i], (v) => set(values.map((old, j) => (j === i ? v : old))), extra)));
    return h("div", { className: "engine-form model-form" },
      h("dl", { className: "props" },
        row("Probe", h("select", {
          className: "cell-input", style: { width: 170 }, value: ctfId ?? "", disabled: active || !probeCtfs.length, "aria-label": "Probe",
          onChange: (e) => setCtfId(e.target.value || null),
        },
        !probeCtfs.length && h("option", { value: "" }, "No CTF with an aperture"),
        probeCtfs.map((c) => h("option", { key: c.id, value: c.id }, `${ctfLabel(c)} · ${num(c.settings.semiangle, 1)} mrad`))),
        "The CTF whose lens forms the probe. The scan uses the coherent probe: its focal spread and source size are in its Probe tab"),
        lens && row("Lens", lensSummary(lens), "The CTF's"),
        row("Tiling", pair("Tiling", tile, setTile, { min: 1, max: STEM.maxTile, step: 1 }), "Repeats of the potential along x and y, for the probe. The scan stays over one cell"),
        row("Scan from", pair("Scan from", from, setFrom, { min: 0, max: 1, step: 0.1 }), "Fractions of the cell"),
        row("Scan to", h("span", { className: "model-zone" },
          pair("Scan to", to, setTo, { min: 0, max: 1, step: 0.1 }),
          h("button", {
            className: "secondary",
            disabled: active || !periods,
            title: periods
              ? `Scan the smallest area that tiles the cell: 1/${periods[0]} × 1/${periods[1]} (${num(cellX / periods[0], 2)} × ${num(cellY / periods[1], 2)} Å)`
              : undefined,
            onClick: () => {
              setFrom(["0", "0"]);
              setTo(periods.map((k) => num(1 / k, 6)));
            },
          }, "Periodic unit")), "Fractions of the cell"),
        row("Sampling (Å)", h("span", { className: "model-zone" },
          number("Scan sampling", samplingText, setSamplingText, {
            min: STEM.minSampling, step: 0.01, placeholder: nyquist ? num(nyquist, 3) : "", title: "Empty: Nyquist sampling of the probe",
          }),
          h("button", {
            className: "secondary",
            disabled: active || nyquist === null,
            title: nyquist ? `Set the probe's Nyquist sampling, ${num(nyquist, 4)} Å` : "Needs an energy and a convergence",
            onClick: () => setSamplingText(num(nyquist, 4)),
          }, "Nyquist")), "Empty: Nyquist sampling of the probe"),
        row("Detector", h("div", { className: "segmented", role: "group", "aria-label": "Detector" },
          DETECTOR_KINDS.map((k) => h("button", {
            key: k.key, type: "button", className: kind === k.key ? "active" : undefined, "aria-pressed": kind === k.key,
            disabled: active || k.disabled, title: k.title, onClick: () => setKind(k.key),
          }, k.label)))),
        annular && row("Radial bin (mrad)", number("Radial bin", step, setStep, { min: 0.1, max: 10, step: 0.1 }), "Width of the bins the scattered beam is saved in, from which any annulus can be integrated later"),
        segmented && row("Inner (mrad)", segNumber("inner", "Segments inner angle", { min: 0, step: 1, placeholder: "0" })),
        segmented && row("Outer (mrad)", segNumber("outer", "Segments outer angle", { min: 0, step: 1, placeholder: num(alpha, 3) }),
          "Empty: the probe's convergence (the bright-field disc)"),
        segmented && row("Rings", segNumber("rings", "Rings", { min: 1, max: STEM.maxRings, step: 1 }), "Radial divisions of the annulus"),
        segmented && row("Segments", segNumber("segments", "Segments per ring", { min: 1, max: STEM.maxSegments, step: 1 }), "Azimuthal divisions of each ring"),
        segmented && row("Rotation (°)", segNumber("rotation", "Segments rotation", { min: -360, max: 360, step: 5, placeholder: "0" }),
          "Where segment A starts, counter-clockwise from +kx"),
        pixelated && row("Largest angle (mrad)", number("Largest angle", pix, setPix, { min: 1, step: 10, placeholder: String(top) }),
          "Empty: the sampling's limit"),
        row("Algorithm", h("div", { className: "segmented", role: "group", "aria-label": "Algorithm" },
          ALGORITHMS.map((k) => h("button", {
            key: k.key, type: "button", className: algorithm === k.key ? "active" : undefined, "aria-pressed": algorithm === k.key,
            disabled: active, title: k.title, onClick: () => setAlgorithm(k.key),
          }, k.label)))),
        prism && row("Interpolation", number("Interpolation", interpolation, setInterpolation, { min: 1, max: STEM.maxInterpolation, step: 1 }),
          "1: the same as multislice. f: 1/f² of the plane waves in 1/f of the cell, faster but approximate"),
        (gpu || onGpu) && row("Run on", h("div", { className: "segmented", role: "group", "aria-label": "Run on" },
          DEVICES.map((k) => h("button", {
            key: k.key, type: "button", className: device === k.key ? "active" : undefined, "aria-pressed": device === k.key,
            disabled: active, title: k.title, onClick: () => setDevice(k.key),
          }, k.label))), gpu?.card)),
      segmented && !segProblem && h(SegmentSchematic, { ...segValue, alpha, top }),
      h("dl", { className: "props" },
        annular && limit !== null && row("Scattering kept", `0–${top} mrad`,
          "A flexible annular detector: images of any annulus within it are made afterwards (Generate image on the run)"),
        tileOk && row("Cell", `${(cellX * tiles[0]).toFixed(1)} × ${(cellY * tiles[1]).toFixed(1)} Å`),
        tileOk && row("Grid", `${tiledX} × ${tiledY}`),
        positions && row("Positions", `${positions[0]} × ${positions[1]} = ${positions[0] * positions[1]}`),
        prism && planeWaves && row("Plane waves", `≈ ${Math.round(planeWaves)}`, "PRISM is faster when there are more positions than plane waves"),
        prism && factor > 1 && windowXY && row("Window", `${windowXY.map((x) => x.toFixed(1)).join(" × ")} Å`, "What each position's wave is cut to"),
        speed && row("Speed", speed, "An estimate from the positions and the plane waves"),
        sweeping && row("Combinations", String(combinations), prism ? "The plane waves are propagated once for all of them" : "A scan for each: its data and time are that many times as much"),
        pixelated && patternSide && row("Patterns", `≈ ${patternSide} × ${patternSide} · ${num(kStep, 3)} mrad`),
        polarBytes !== null && (segmented
          ? row("Segment data", size(polarBytes), `${bins} segments: a frame each`)
          : pixelated ? row("4D data", `≈ ${size(polarBytes)}`)
          : row("Polar data", size(polarBytes), `${bins} bins`)),
        memory !== null && row(onGpu ? "GPU memory" : "Memory", `≈ ${size(memory)}`, onGpu ? "The least it needs: more is used, up to the card's free memory, to compute faster" : undefined),
        row("Potential", `${s.potential.sampling} Å · ${s.potential.slice_thickness} Å slices`),
        active && row("Progress", `${Math.round((job.progress ?? 0) * 100)}%${job.message ? ` · ${job.message}` : ""}`)),
      ctfs && !probeCtfs.length && h("p", { className: "model-warning small" }, "Make a CTF with an aperture (New CTF)"),
      initial && ctfs && !probeCtfs.some((c) => c.id === initial.ctf) && ctfId !== initial.ctf
        && h("p", { className: "model-warning small" }, "Its CTF was deleted: choose one"),
      energyOk && !alphaOk && h("p", { className: "model-warning small" }, `The CTF's aperture: up to ${limit.toFixed(0)} mrad at this sampling`),
      !tileOk && h("p", { className: "model-warning small" }, `Tiling: 1–${STEM.maxTile}`),
      !regionOk && h("p", { className: "model-warning small" }, "Scan: 0 ≤ from < to ≤ 1"),
      regionOk && !samplingOk && h("p", { className: "model-warning small" }, `Sampling: ${STEM.minSampling}–10 Å`),
      annular && !stepOk && h("p", { className: "model-warning small" }, "Radial bin: 0.1–10 mrad"),
      segProblem && h("p", { className: "model-warning small" }, segProblem),
      pixProblem && h("p", { className: "model-warning small" }, pixProblem),
      sweepProblem && h("p", { className: "model-warning small" }, sweepProblem),
      tooLarge && h("p", { className: "model-warning small" }, `Limit: ${STEM.maxGpts} pixels per side`),
      tooMuchPolar && resources.note(`${pixelated ? "4D" : "polar"} data`),
      small && h("p", { className: "model-warning small" }, `Small ${factor > 1 ? "window" : "cell"}: the probe can wrap into itself`),
      !factorOk && h("p", { className: "model-warning small" }, `Interpolation: 1–${STEM.maxInterpolation}`),
      !divides && h("p", { className: "model-warning small" }, `Interpolation ${factor}: tile by a multiple of ${factor}`),
      prism && factorOk && factor > 1 && h("p", { className: "model-warning small" }, "Interpolation is approximate, most at high angles"),
      engine && !engine.installed && h("p", { className: "model-warning small" }, "Install abTEM first"),
      gpuProblem && h("p", { className: "model-warning small" }, gpuProblem),
      error && h("p", { className: "model-warning small" }, error),
      active
        ? h("button", { className: "secondary", disabled: !job.id, onClick: () => host.cancelJob(job.id), title: job.resumable ? INTERRUPT_TIP : undefined }, job.resumable ? "Interrupt" : "Cancel")
        : done
          ? editButtons({ update: () => go(target.id), copy: () => go(null), cancel: done, valid: valid && !!engine?.installed && !gpuMissing })
          : h("button", { className: "primary", disabled: !valid || !engine?.installed || gpuMissing, onClick: () => go(null) }, "Scan"));
  }

  /** A STEM run's parameters as Info rows. */
  const stemRows = (s) => [
    s.ctf_title && infoRow("Probe", s.ctf_title),
    infoRow("Lens", lensSummary(s.ctf_settings ?? s)),
    infoRow("Tiling", s.tile.join(" × ")),
    infoRow("Scan", `${num(s.start[0], 3)}–${num(s.end[0], 3)} × ${num(s.start[1], 3)}–${num(s.end[1], 3)}`),
    infoRow("Sampling", `${num(s.sampling, 3)} Å`),
    infoRow("Detector", s.detector === "pixelated" ? `Pixelated 0–${num(s.pixelated.max_angle, 3)} mrad`
      : s.detector === "segmented" ? `Segmented ${num(s.segmented.inner, 3)}–${num(s.segmented.outer, 3)} mrad, ${s.segmented.rings} × ${s.segmented.segments}, ${num(s.segmented.rotation, 3)}°`
      : `Annular, ${num(s.step, 2)} mrad bins`),
  ];

  /** The potential of a run ``d``, with the form that made it, to edit it. */
  function StemEdit({ d, done }) {
    const potential = host.useDataset(d.parent_id);
    if (!potential) return h("p", { className: "model-warning small" }, "Its potential isn't open");
    return h(StemSection, { d: potential, initial: d.plugin.settings, done, target: d });
  }

  /** Images of a STEM run, each an annulus integrated from its saved polar
   * data (the flexible annular detector's): the run's detectors (those its
   * images are of now), then the ones to make. */
  function GenerateImage({ d, initial, done, target }) {
    const s = d.plugin.settings;
    // (A run just begun doesn't have its data's limits yet.)
    const top = Math.floor(s.max_angle ?? 0);
    const [existing, setExisting] = React.useState([]);
    // The detectors to make: {id, name, preset, inner, outer}; an angle not
    // typed (null) follows the preset. Kept per run while the page is open.
    // An image edited (``initial``: its settings; ``done``; ``target``: it) is
    // one detector: its own, not kept, and the only one made.
    const [rows, setRowsState] = React.useState(() => {
      const x = initial?.detector;
      if (!x) return detectorLists.get(d.id) ?? [];
      return [{
        id: "detector-edit", name: x.name, preset: DETECTORS.some((p) => p.name === x.name) ? x.name : null,
        inner: String(x.inner), outer: String(x.outer),
        range: Object.fromEntries(Object.entries(x.sweep ?? {}).map(([k, r]) => [k, typedOf(r)])),
      }];
    });
    const setRows = (change) => setRowsState((old) => {
      const next = typeof change === "function" ? change(old) : change;
      if (!initial) detectorLists.set(d.id, next);
      return next;
    });
    const [busy, setBusy] = React.useState(false);
    const [error, setError] = React.useState(null);
    // Again whenever the project's summary changes (an image added or deleted).
    const load = React.useCallback(
      () => host.request(`${API}/stems/${d.id}/detectors`).then((r) => setExisting(r.detectors)).catch((e) => setError(e.message)),
      [d],
    );
    React.useEffect(() => { load(); }, [load]);
    const pending = resolved(rows, s.semiangle, top);
    const valid = pending.length > 0 && pending.every((x) => x.ok && !x.beyond);
    // An edited image: its one detector, made and shown (Create copy) or swapped in (Update).
    const make = async (replace) => {
      setBusy(true);
      setError(null);
      try {
        const x = pending[0];
        const r = await host.request(`${API}/stems/${d.id}/detectors`, {
          method: "POST", body: JSON.stringify({ name: x.name, inner: Number(x.inner), outer: Number(x.outer), sweep: sweepOf(x.range) }),
        });
        await made(r.file, r.dataset_id, replace);
        done();
      } catch (e) {
        setError(e.message);
      } finally {
        await load();
        setBusy(false);
      }
    };
    const add = async () => {
      setBusy(true);
      setError(null);
      try {
        let last = null;
        for (const x of pending) {
          last = await host.request(`${API}/stems/${d.id}/detectors`, {
            method: "POST", body: JSON.stringify({ name: x.name, inner: Number(x.inner), outer: Number(x.outer), sweep: sweepOf(x.range) }),
          });
          host.updateFile(last.file);
          setRows((all) => all.filter((r) => r.id !== x.id));
        }
        // The last image made, shown.
        if (last) host.showFile(last.file, last.dataset_id);
      } catch (e) {
        setError(e.message);
      } finally {
        await load();
        setBusy(false);
      }
    };
    if (!top) return h("p", { className: "muted small" }, "Ready once its first scan is done");
    return h("div", { className: "engine-form model-form" },
      h(DetectorList, { fixed: done ? [] : existing, rows: pending, setRows, top, disabled: busy, single: !!done }),
      detectorWarnings(pending, `${top} mrad in this run`),
      error && h("p", { className: "model-warning small" }, error),
      done
        ? editButtons({ update: () => make(target.id), copy: () => make(null), cancel: done, valid, busy })
        : h("button", { className: "primary", disabled: busy || !valid, onClick: add },
          busy ? "Generating…" : pending.length > 1 ? `Generate ${pending.length} images` : "Generate image"));
  }

  /** An annular detector image's parameters as Info rows. */
  const detectorRows = (s) => [
    infoRow("Detector", s.detector.name),
    infoRow("Inner", `${angleText(s.detector, "inner")} mrad`),
    infoRow("Outer", `${angleText(s.detector, "outer")} mrad`),
  ];

  /** The run of detector image ``d``, with the form that made it, to edit it. */
  function DetectorEdit({ d, done }) {
    const run = host.useDataset(d.parent_id);
    if (!run) return h("p", { className: "model-warning small" }, "Its run isn't open");
    return h(GenerateImage, { d: run, initial: d.plugin.settings, done, target: d });
  }

  // The post-processing sliders: tiling up to TILE_SLIDER (more typed), the
  // source size up to SOURCE_SLIDER Å, the dose on a log scale (10^2–10^9
  // e⁻/Å², its left end Off).
  const TILE_SLIDER = 12;
  const TILE_MAX = 64;
  const SOURCE_SLIDER = 1.5;
  const DOSE_EXP = [2, 9];
  // The preview is asked for once the settings have been still this long (ms).
  const PREVIEW_SETTLE = 200;

  /** A number typed (scientific notation too: "1e6"), or null if empty; NaN if not a number. */
  const parsed = (text) => (text.trim() === "" ? null : Number(text.trim()));
  /** A text box for a number, with a slider beside it (``slider``: its range
   * input props, or null for none). */
  function SliderField({ label, value, setValue, slider, placeholder, disabled }) {
    return h("span", { className: "q-inline process-slider" },
      slider && h("input", { type: "range", disabled, "aria-label": `${label} slider`, ...slider }),
      h("input", {
        className: "cell-input", type: "text", inputMode: "decimal", value, placeholder, disabled,
        "aria-label": label, onChange: (e) => setValue(e.target.value),
      }));
  }

  /** A STEM image tiled, interpolated, blurred by the source size and given
   * shot noise: previewed in the viewer as the settings change (or beside the
   * image, Compare), made by Apply. */
  /** ``initial`` (the settings an image was processed with, its ``post``),
   * ``done`` and ``target`` (that processed image): ``d``'s processing edited
   * from the target's Info tab, previewed in the target's place; one image
   * made, by Update (replacing the target) or Create copy. */
  function PostProcess({ d, initial, done, target }) {
    const sampling = d.axes?.find((a) => !a.navigate)?.scale ?? 0.1;
    // The image the preview is drawn in.
    const previewId = target?.id ?? d.id;
    const [tileX, setTileX] = React.useState(String(initial?.tile[0] ?? 1));
    const [tileY, setTileY] = React.useState(String(initial?.tile[1] ?? 1));
    const [source, setSource] = React.useState(initial?.source_size > 0 ? String(initial.source_size) : "");
    const [interpolate, setInterpolate] = React.useState(initial?.interpolate > 0 ? String(initial.interpolate) : "");
    const [dose, setDose] = React.useState(initial?.dose > 0 ? String(initial.dose) : "");
    const [seed, setSeed] = React.useState("");
    // The source size and the dose as sweeps (as typed; null: off), a frame for each combination.
    const [ranges, setRanges] = React.useState({
      source_size: initial?.sweep?.source_size ? typedOf(initial.sweep.source_size) : null,
      dose: initial?.sweep?.dose ? typedOf(initial.sweep.dose) : null,
    });
    const [compare, setCompare] = React.useState(false);
    // The noise drawn when no seed is given: the same for the preview and Apply (an edited image's own).
    const [randomSeed] = React.useState(() => initial?.seed ?? Math.floor(Math.random() * 2 ** 31));
    const [busy, setBusy] = React.useState(false);
    const [error, setError] = React.useState(null);
    const [previewError, setPreviewError] = React.useState(null);

    const tile = [parsed(tileX) ?? 1, parsed(tileY) ?? 1];
    const values = { interpolate: parsed(interpolate), source: parsed(source), dose: parsed(dose), seed: parsed(seed) };
    const sweep = sweepOf(ranges);
    const rangeLists = Object.values(ranges).filter(Boolean).map(typedValues);
    const combinations = rangeLists.reduce((n, list) => n * (list?.length ?? 1), 1);
    const problem =
      !tile.every((n) => Number.isInteger(n) && n >= 1 && n <= TILE_MAX) ? `Tiling: whole numbers from 1 to ${TILE_MAX}`
      : [values.interpolate, values.source, values.dose].some((v) => v !== null && !(v >= 0)) ? "Values must be numbers, 0 or more"
      : values.seed !== null && !(Number.isInteger(values.seed) && values.seed >= 0) ? "Seed: a whole number, 0 or more"
      : rangeLists.some((list) => !list || Math.min(...list) < 0) || combinations > MAX_SWEEP ? "Check the values"
      // A dose of 0 is no noise: that frame would be an intensity among counts.
      : ranges.dose && Math.min(...(typedValues(ranges.dose) ?? [0])) <= 0 ? "Dose: start above 0"
      : null;
    const tiled = tile[0] !== 1 || tile[1] !== 1;
    const something = tiled || values.interpolate > 0 || values.source > 0 || values.dose > 0 || rangeLists.length > 0;
    const body = {
      tile,
      interpolate: values.interpolate > 0 ? values.interpolate : null,
      source_size: values.source > 0 ? values.source : 0,
      dose: values.dose > 0 ? values.dose : null,
      seed: values.seed ?? randomSeed,
      sweep,
    };
    const bodyKey = JSON.stringify(body);

    // The preview: asked for once the settings are still (the latest wins),
    // shown in the viewer in place of the image, or beside it.
    const latest = React.useRef(0);
    const [preview, setPreview] = React.useState(null);
    // A stack's preview is of the frame its viewer shows.
    const shown = host.useShownFrame?.(previewId) ?? 0;
    const frame = d.kind === "stack" ? shown : null;
    React.useEffect(() => {
      if (problem || !something || (d.kind !== "image" && d.kind !== "stack")) {
        setPreview(null);
        setPreviewError(null);
        return undefined;
      }
      const ask = ++latest.current;
      const controller = new AbortController();
      const timer = setTimeout(async () => {
        try {
          const res = await fetch(`${API}/stem-images/${d.id}/preview${frame === null ? "" : `?frame=${frame}`}`, {
            method: "POST", headers: { "Content-Type": "application/json" }, body: bodyKey, signal: controller.signal,
          });
          if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail ?? res.statusText);
          const [height, width] = (res.headers.get("X-Array-Shape") ?? "").split(",").map(Number);
          const meta = JSON.parse(res.headers.get("X-Array-Meta") ?? "{}");
          const data = new Float32Array(await res.arrayBuffer());
          if (ask !== latest.current) return;
          setPreview({ data, width, height, sampling: meta.sampling, counts: meta.counts });
          setPreviewError(null);
        } catch (e) {
          if (e.name !== "AbortError" && ask === latest.current) setPreviewError(e.message);
        }
      }, PREVIEW_SETTLE);
      return () => {
        clearTimeout(timer);
        controller.abort();
      };
    }, [bodyKey, problem, something, d.id, frame]);
    React.useEffect(() => {
      if (!preview) return host.setImagePreview(previewId, null);
      host.setImagePreview(previewId, {
        data: preview.data, width: preview.width, height: preview.height, sampling: preview.sampling, units: "Å",
        label: "Preview", compare,
        // New contrast when the values become counts, or the dose changes them.
        version: preview.counts ? `counts:${body.dose}` : "intensity",
      });
    }, [preview, compare]); // eslint-disable-line react-hooks/exhaustive-deps
    // The image again when the process is left.
    React.useEffect(() => () => host.setImagePreview(previewId, null), [previewId]);

    // The run's detector images (this one first): Apply to all makes each (not when editing one).
    const [siblings, setSiblings] = React.useState([]);
    React.useEffect(() => {
      let stale = false;
      if (initial) return undefined;
      host.request(`${API}/stem-images/${d.id}/siblings`)
        .then((r) => { if (!stale) setSiblings(r.images); })
        .catch(() => { if (!stale) setSiblings([]); });
      return () => { stale = true; };
    }, [d.id]);

    // ``replace``: the image an Update swaps the result into (none: a new one is shown).
    const run = async (all, replace) => {
      setBusy(true);
      setError(null);
      try {
        const r = await host.request(`${API}/stem-images/${d.id}/${all ? "post-all" : "post"}`, { method: "POST", body: bodyKey });
        host.setImagePreview(previewId, null);
        if (all) host.showFile(r.file, r.dataset_ids[0]);
        else if (done) await made(r.file, r.dataset_id, replace);
        else host.showFile(r.file, r.dataset_id);
        if (done) done();
      } catch (e) {
        setError(e.message);
      } finally {
        setBusy(false);
      }
    };
    const apply = () => run(false, null);

    const doseExp = values.dose > 0 ? Math.log10(values.dose) : DOSE_EXP[0] - 0.5;
    const tileSlider = (value, set) => ({
      min: 1, max: TILE_SLIDER, step: 1, value: Math.min(parsed(value) ?? 1, TILE_SLIDER),
      onChange: (e) => set(e.target.value),
    });
    const owned = d.plugin.settings?.source_size;
    const setRange = (key) => (r) => setRanges((all) => ({ ...all, [key]: r }));
    // A range starts at the value typed (else ``fallback``), five times it in as many steps.
    const first = (value, fallback) => (value > 0 ? value : fallback);
    return h("div", { className: "engine-form model-form" },
      h("dl", { className: "props" },
        row("Tiling x", h(SliderField, { label: "Tiling along x", value: tileX, setValue: setTileX, slider: tileSlider(tileX, setTileX), disabled: busy }),
          "Repeats of the (periodic) scan along x"),
        row("Tiling y", h(SliderField, { label: "Tiling along y", value: tileY, setValue: setTileY, slider: tileSlider(tileY, setTileY), disabled: busy }),
          "Repeats along y"),
        row("Interpolate (Å)", h(SliderField, {
          label: "Interpolated sampling", value: interpolate, setValue: setInterpolate, disabled: busy, placeholder: "Off",
          slider: {
            // Finer than the image; at its right end (its own sampling): off.
            min: sampling / 10, max: sampling, step: sampling / 200,
            value: values.interpolate > 0 ? Math.min(values.interpolate, sampling) : sampling,
            onChange: (e) => { const v = Number(e.target.value); setInterpolate(v >= sampling ? "" : num(v, 3)); },
          },
        }), `A finer sampling than the image's ${num(sampling, 3)} Å, before the blur`),
        row("Source size (Å)", h(RangeCell, {
          name: "Source size", range: ranges.source_size, setRange: setRange("source_size"), disabled: busy,
          begin: { from: String(first(values.source, 0.2)), to: String(+(5 * first(values.source, 0.2)).toFixed(4)), step: String(first(values.source, 0.2)) },
          plain: h(SliderField, {
            label: "Source size", value: source, setValue: setSource, disabled: busy, placeholder: "Off",
            slider: {
              min: 0, max: SOURCE_SLIDER, step: 0.01, value: Math.min(values.source > 0 ? values.source : 0, SOURCE_SLIDER),
              onChange: (e) => { const v = Number(e.target.value); setSource(v > 0 ? String(v) : ""); },
            },
          }),
        }), owned ? `Gaussian σ of the blur; this image already has the probe's ${owned} Å` : "Gaussian σ of the blur"),
        row("Dose (e⁻/Å²)", h(RangeCell, {
          name: "Dose", range: ranges.dose, setRange: setRange("dose"), disabled: busy,
          begin: { from: sci(first(values.dose, 1e4)), to: sci(5 * first(values.dose, 1e4)), step: sci(first(values.dose, 1e4)) },
          plain: h(SliderField, {
            label: "Dose", value: dose, setValue: setDose, disabled: busy, placeholder: "Off",
            slider: {
              min: DOSE_EXP[0] - 0.5, max: DOSE_EXP[1], step: 0.05, value: Math.min(doseExp, DOSE_EXP[1]),
              onChange: (e) => {
                const x = Number(e.target.value);
                setDose(x < DOSE_EXP[0] ? "" : sci(10 ** x));
              },
            },
          }),
        }), "Poisson noise (e.g. 1e6): the image then counts electrons per pixel"),
        (values.dose > 0 || ranges.dose) && row("Seed", h(SliderField, {
          label: "Noise seed", value: seed, setValue: setSeed, disabled: busy, placeholder: String(randomSeed), slider: null,
        }), "The noise drawn; the preview's and the image's are the same"),
        row("Compare", h("input", {
          type: "checkbox", checked: compare, onChange: (e) => setCompare(e.target.checked), "aria-label": "Compare",
        }), "The image and the preview side by side")),
      (problem || error || previewError) && h("p", { className: "model-warning small" }, problem ?? error ?? previewError),
      !problem && rangeLists.length > 0 && h("p", { className: "small" }, `${combinations} combinations`),
      done
        ? editButtons({ update: () => run(false, target.id), copy: apply, cancel: done, valid: !problem && something, busy })
        : h("div", { className: "process-actions" },
          h("button", { className: "primary", disabled: busy || !!problem || !something, onClick: apply }, busy ? "Processing…" : "Apply"),
          siblings.length > 1 && h("button", {
            className: "secondary", disabled: busy || !!problem || !something, onClick: () => run(true),
            title: `The same for every detector of this run: ${siblings.map((s) => s.title).join(", ")}`
              + (values.dose > 0 ? " (each its own noise)" : ""),
          }, `Apply to all (${siblings.length})`)));
  }

  /** A processed STEM image's parameters as Info rows. */
  const postRows = (s) => {
    const p = s.post;
    const range = (key, text) => (p.sweep?.[key] ? spanOf(savedValues(p.sweep[key]), text, "–") : null);
    const sourceText = range("source_size", (x) => num(x, 3)) ?? (p.source_size > 0 ? num(p.source_size, 3) : null);
    const doseText = range("dose", sci) ?? (p.dose > 0 ? sci(p.dose) : null);
    return [
      (p.tile[0] !== 1 || p.tile[1] !== 1) && infoRow("Tiling", p.tile.join(" × ")),
      p.interpolate > 0 && infoRow("Interpolate", `${num(p.interpolate, 4)} Å`),
      sourceText && infoRow("Source size", `${sourceText} Å`),
      doseText && infoRow("Dose", `${doseText} e⁻/Å²`),
      doseText && infoRow("Seed", p.seed),
    ];
  };

  /** The image processed to make ``d``, with the form that did it, to edit it. */
  function PostEdit({ d, done }) {
    const source = host.useDataset(d.plugin.settings.from ?? d.parent_id);
    if (!source) return h("p", { className: "model-warning small" }, "Its image isn't open");
    return h(PostProcess, { d: source, initial: d.plugin.settings.post, done, target: d });
  }

  const isUnfinished = (d) => d.plugin?.id === "abtem" && !!d.plugin.run;
  // An image of a run that isn't finished: its frames fill as they are made.
  const isPartial = (d) => d.plugin?.id === "abtem" && d.plugin.settings?.result === "stem-image" && !!d.plugin.recontrast;
  const INTERRUPT_TIP = "Keeps every scan done; only the current one is lost";

  /** ``change``: "interrupt" or "resume" the unfinished run ``d``. */
  async function changeRun(d, change) {
    try {
      const r = await host.request(`${API}/stems/${d.id}/${change}`, { method: "POST" });
      if (r.file) host.updateFile(r.file);
    } catch (e) {
      host.notify(`Could not ${change} ${d.title}: ${e.message}`);
    }
  }

  /** How far the run ``d`` (or the one image ``d`` is of) is, and its Interrupt or Resume. */
  function RunSection({ d }) {
    const parent = host.useDataset(d.parent_id);
    const shown = host.useShownFrame(d.id);
    const run = isUnfinished(d) ? d : parent;
    const state = run && run.plugin?.run;
    const interrupted = state?.state === "interrupted";
    // Its folder can hold more than the project saved (the app closed during the run).
    React.useEffect(() => {
      if (!interrupted) return;
      host.request(`${API}/stems/${run.id}/catch-up`, { method: "POST" })
        .then((r) => { if (r.file) host.updateFile(r.file); }).catch(() => undefined);
    }, [run?.id, interrupted]); // eslint-disable-line react-hooks/exhaustive-deps
    if (!state) return null;
    const { frames, configs, seconds } = state;
    const total = frames.length * configs;
    const done = frames.reduce((a, b) => a + b, 0);
    // An image's frames: each combination's, for every combination of its detector (or segment).
    const perScan = d === run ? 0 : (d.navigation_shape[0] ?? 0) / frames.length;
    const here = perScan ? frames[Math.floor(shown / perScan)] : undefined;
    return h("section", null,
      h("div", { className: "section-header" }, h("h3", null, "Run")),
      h("dl", { className: "props" },
        infoRow("Status", { queued: "Waiting to run", running: "Running", interrupted: "Interrupted" }[state.state]),
        infoRow("Scans done", `${done} of ${total}`),
        configs > 1 && infoRow("Frames", `${frames.filter((n) => n === configs).length} of ${frames.length} finished`),
        here !== undefined && infoRow("This frame", here === configs ? "Finished" : here ? `${here} of ${configs} configurations` : "Not scanned yet"),
        seconds > 0 && done < total && infoRow("Time left", `≈ ${timeText(seconds * (total - done))}`)),
      state.error && h("p", { className: "model-warning small" }, state.error),
      h("div", { style: { display: "flex", gap: 8, marginTop: 8 } }, interrupted
        ? h("button", { className: "primary", onClick: () => changeRun(run, "resume") }, "Resume")
        : h("button", { className: "secondary", onClick: () => changeRun(run, "interrupt"), title: INTERRUPT_TIP }, "Interrupt"),
        // Its annular detectors' images can be made already, and fill as the run goes on.
        d === run && d.plugin.settings.max_angle
          && h("button", { className: "secondary", onClick: () => host.openProcess("plugin:abtem:stem-detector"), title: "The scans done so far; it fills as the run goes on" }, "Generate image…")));
  }

  function StemInfo({ d }) {
    const s = d.plugin.settings;
    const [lx, ly] = s.scan_extent;
    // The detectors its images are of now (those added later too).
    const [detectors, setDetectors] = React.useState(s.detectors);
    React.useEffect(() => {
      let stale = false;
      host.request(`${API}/stems/${d.id}/detectors`).then((r) => { if (!stale) setDetectors(r.detectors); }).catch(() => undefined);
      return () => { stale = true; };
    }, [d]);
    // A CTF's sweep: a scan for each combination; those settings are shown as the ranges they are.
    const sweep = s.sweep ?? [];
    const swept = (param) => sweep.some((a) => a.param === param);
    return h("div", { className: "run-info" },
      h("dl", { className: "props" },
        row("Energy", `${s.energy_kv} kV`),
        sweep.length > 0 && row("Sweep", sweep.map((a) => `${a.name} ${spanOf(a.values)} ${a.units}`).join(" × "),
          `${sweep.reduce((n, a) => n * a.values.length, 1)} combinations`),
        !swept("semiangle") && row("Convergence", `${s.semiangle} mrad`),
        !swept("defocus") && row("Defocus", `${s.defocus} Å`),
        !swept("cs_um") && row("Cs", `${s.cs_um} µm`),
        s.ctf_settings?.c5_mm && !swept("c5_mm") ? row("C5", `${s.ctf_settings.c5_mm} mm`) : null,
        s.ctf_settings?.astigmatism && !swept("astigmatism") ? row("Astigmatism", `${s.ctf_settings.astigmatism} Å at ${s.ctf_settings.astigmatism_angle}°`) : null,
        s.ctf_title && row("Probe", s.ctf_title, "The CTF it was formed by, as it was then"),
        s.source_size ? row("Source size", `${s.source_size} Å`, "Gaussian σ: every detector image is blurred by it") : null,
        row("Tiling", s.tile.join(" × ")),
        row("Scan", `${num(s.start[0], 3)}–${num(s.end[0], 3)} × ${num(s.start[1], 3)}–${num(s.end[1], 3)} of the cell`),
        row("Sampling", `${s.scan_sampling.map((x) => num(x, 3)).join(" × ")} Å`),
        row("Positions", `${s.gpts.join(" × ")} · ${num(lx, 2)} × ${num(ly, 2)} Å`),
        (!s.detector || s.detector === "annular") && s.bins ? row("Polar data", `${s.bins} bins of ${s.step} mrad`) : null,
        s.detector === "pixelated"
          ? row("Detector", `Pixelated 0–${num(s.pixelated.max_angle, 3)} mrad, ${s.pattern_shape.join(" × ")} · ${s.angular_sampling.map((x) => num(x, 3)).join(" × ")} mrad`)
          : s.detector === "segmented"
          ? row("Detector", `Segmented ${num(s.segmented.inner, 3)}–${num(s.segmented.outer, 3)} mrad, ${s.segmented.rings} × ${s.segmented.segments}, ${num(s.segmented.rotation, 3)}°`,
            "Rings × segments per ring; segment A from the rotation, counter-clockwise from +kx")
          : s.max_angle && row("Scattering kept", `0–${Math.floor(s.max_angle)} mrad`, "Any annulus within it: Generate image"),
        (!s.detector || s.detector === "annular") && row("Detectors", detectors.length ? detectors.map((x) => `${x.name} ${angleText(x, "inner")}–${angleText(x, "outer")}`).join(", ") : "None"),
        row("Potential", `${s.potential.sampling} Å · ${s.potential.slice_thickness} Å slices`),
        row("Algorithm", s.algorithm === "prism" ? `PRISM, interpolation ${s.interpolation}` : "Multislice"),
        s.device === "gpu" && row("Run on", "GPU"),
        s.abtem && row("abTEM", s.abtem),
        row("Folder", s.run)));
  }

  host.addProcess({
    id: "stem", title: "STEM", tip: "A probe scanned over this potential, with annular detectors", section: "Simulation",
    applies: (d) => d.plugin?.id === "abtem" && d.plugin.label === "Potential",
    render: (d) => h(StemSection, { key: d.id, d }),
  });

  host.addViewRect({
    id: "stem-scan", process: "stem", label: "Scan", key: scanRectKey,
    applies: (d) => d.plugin?.id === "abtem" && d.plugin.label === "Potential",
  });

  host.addProcess({
    id: "stem-detector", title: "Generate image", tip: "Images of annular detectors, integrated from this run's saved scattering", section: "Simulation",
    // Annular runs only: a segmented run's images are made with it; a pixelated run's 4D data has virtual detectors.
    applies: (d) => d.plugin?.id === "abtem" && d.plugin.item === "stem" && (d.plugin.settings?.detector ?? "annular") === "annular",
    render: (d) => h(GenerateImage, { key: d.id, d }),
  });

  host.addProcess({
    id: "stem-post", title: "Source size and noise", tip: "Interpolate, blur by the source size and add shot noise to this STEM image", section: "Simulation",
    // Only on what the simulation made: processed images (older ones have ``from``) are plain images. Once its run is finished.
    applies: (d) => d.plugin?.id === "abtem" && d.plugin.settings?.result === "stem-image" && !d.plugin.settings.from && !isPartial(d),
    render: (d) => h(PostProcess, { key: d.id, d }),
  });

  host.addItemView({
    item: "stem",
    label: "STEM",
    render: (d) => h(StemInfo, { key: d.id, d }),
  });

  // A run with a sweep while it isn't finished: interrupted and resumed from its row's menu and the Info tab.
  host.addDatasetMenu((d) => (!isUnfinished(d) ? []
    : d.plugin.run.state === "interrupted"
      ? [{ label: "Resume", onSelect: () => changeRun(d, "resume") }]
      : [{ label: "Interrupt", title: INTERRUPT_TIP, onSelect: () => changeRun(d, "interrupt") }]));

  host.addInfoSection({
    id: "stem-run",
    applies: (d) => isUnfinished(d) || isPartial(d),
    render: (d) => h(RunSection, { d }),
  });

  // The parameters on the Info tab, edited there: a run, an annular detector's image (not a Segments stack's), a processed image.
  host.addInfoSection({
    id: "stem",
    applies: (d) => d.plugin?.id === "abtem" && d.plugin.item === "stem",
    render: (d) => h(ParamsSection, { locked: stemRows(d.plugin.settings), form: !isUnfinished(d) && ((done) => h(StemEdit, { d, done })) }),
  });

  host.addInfoSection({
    id: "stem-detector",
    applies: (d) => d.plugin?.id === "abtem" && d.plugin.settings?.result === "stem-image" && !d.plugin.settings.from
      && !d.plugin.settings.segmented && typeof d.plugin.settings.detector === "object",
    render: (d) => h(ParamsSection, { locked: detectorRows(d.plugin.settings), form: (done) => h(DetectorEdit, { d, done }) }),
  });

  host.addInfoSection({
    id: "stem-post",
    applies: (d) => d.plugin?.id === "abtem" && d.plugin.settings?.result === "stem-image-processed" && !!d.plugin.settings.post,
    render: (d) => h(ParamsSection, { locked: postRows(d.plugin.settings), form: (done) => h(PostEdit, { d, done }) }),
  });

  /** A Segments stack's detector: click a segment to show its image (the
   * other axes as they are), and the way to its DPC / iDPC. */
  function SegmentsTab({ d }) {
    // A processed stack made before it kept the layout: its source's.
    const source = host.useDataset(d.plugin.settings.segmented ? undefined : d.plugin.settings.from);
    const seg = d.plugin.settings.segmented ?? source?.plugin?.settings?.segmented;
    const shown = host.useShownFrame(d.id);
    if (!seg) return h("p", { className: "muted small" }, "No detector layout recorded");
    const n = seg.rings * seg.segments;
    const selected = shown % n;
    return h("div", { className: "segments-tab" },
      h(SegmentSchematic, {
        ...seg, alpha: seg.semiangle ?? 0, top: 0, selected,
        onPick: (i) => host.showFrame(d.id, shown - selected + i),
      }),
      h("div", null,
        h("button", { className: "secondary", onClick: () => host.openProcess("dpc"), title: "DPC and iDPC from these segments" }, "DPC / iDPC")));
  }

  host.addBottomTab({
    id: "segments",
    label: "Segments",
    applies: (d) => d.plugin?.id === "abtem" && d.plugin.label === "Segments",
    render: (d) => h(SegmentsTab, { key: d.id, d }),
  });
}
