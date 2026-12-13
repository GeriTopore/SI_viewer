// Sweeping a parameter: over a range (from, to and step) or over values typed
// one by one. The numbers, and the controls every form shares.

/** The most combinations of a sweep (the backend's). */
export const MAX_SWEEP = 100;

const tidy = (x) => +x.toFixed(6);
const numberOf = (text) => (text.trim() === "" ? NaN : Number(text));

/** The numbers of a list typed with commas, semicolons or spaces, in
 * increasing order and each once; null if one isn't a number. */
export const listOf = (text) => {
  const list = text.split(/[\s,;]+/).filter(Boolean).map(Number);
  return list.every(Number.isFinite) ? [...new Set(list.map(tidy))].sort((a, b) => a - b) : null;
};
/** The values of a range; null if it isn't one: fewer than two values, or more than a sweep can have. */
const stepsOf = (from, to, step) => {
  if (![from, to, step].every(Number.isFinite) || step <= 0) return null;
  const n = Math.floor((to - from) / step + 1e-9) + 1;
  return n >= 2 && n <= MAX_SWEEP ? Array.from({ length: n }, (_, i) => tidy(from + i * step)) : null;
};

/** A sweep as typed: {mode: "steps" or "values", from, to, step, list}, all text. Its values, or null if they can't be swept. */
export const typedValues = (r) => {
  if (r.mode !== "values") return stepsOf(numberOf(r.from), numberOf(r.to), numberOf(r.step));
  const list = listOf(r.list);
  return list && list.length >= 2 && list.length <= MAX_SWEEP ? list : null;
};
/** The sweeps typed that are on, as the backend's: {param: {start, stop, step} or {values}}. */
export const sweepOf = (typed) => Object.fromEntries(Object.entries(typed ?? {}).filter(([, r]) => r).map(([k, r]) => [
  k, r.mode === "values" ? { values: typedValues(r) ?? [] } : { start: Number(r.from), stop: Number(r.to), step: Number(r.step) },
]));

/** Where a sweep of a detector's "inner" or "outer" angle starts, as typed
 * (mrad): 20 up from the angle in steps of 5, or the last 20 below the highest
 * it can be. Every inner angle stays below every outer one, and those up to ``top``. */
export const angleRange = (key, inner, outer, top) => {
  const gap = Math.min(5, (outer - inner) / 2);
  const [at, low, high] = key === "inner" ? [inner, 0, outer - gap] : [outer, inner + gap, top];
  const room = Math.min(at + 20, high) - at >= 5;
  const [from, to] = room ? [at, Math.min(at + 20, high)] : [Math.max(low, high - 20), high];
  return { from: String(tidy(from)), to: String(tidy(to)), step: String(tidy(Math.min(5, to - from))) };
};

/** The values of a saved sweep. */
export const savedValues = (r) => r.values ?? stepsOf(r.start, r.stop, r.step) ?? [r.start];
/** A saved sweep as typed. */
export const typedOf = (r) => {
  if (!r.values) return { mode: "steps", from: String(r.start), to: String(r.stop), step: String(r.step) };
  const [first, last] = [r.values[0], r.values[r.values.length - 1]];
  return {
    mode: "values", list: r.values.join(", "),
    from: String(first), to: String(last), step: String(tidy((last - first) / Math.max(r.values.length - 1, 1))),
  };
};
/** Values in a few words: "0 to 40", or each one if they are few and unevenly spaced. */
export const spanOf = (values, format = String, between = " to ") => {
  const step = (values[values.length - 1] - values[0]) / (values.length - 1);
  const even = values.every((v, i) => Math.abs(v - values[0] - i * step) <= 1e-3 * step + 1e-6);
  return !even && values.length <= 5 ? values.map((v) => format(v)).join(", ") : `${format(values[0])}${between}${format(values[values.length - 1])}`;
};

/** A run's planes through the thickness in words (null: only the exit). */
export const thicknessText = (s) => (s.thickness_slices ? `after ${spanOf(s.thickness_slices)} slices`
  : s.thickness_step ? `every ${s.thickness_step} slices` : null);

/** A thickness range as typed ({mode, every, list}; null: only the exit) in a
 * potential of ``slices``: the planes it keeps, what is wrong, and its settings for the backend. */
export const thicknessOf = (t, slices) => {
  const off = { planes: null, problem: null, body: { thickness_step: null, thickness_slices: null } };
  if (!t) return off;
  if (t.mode === "values") {
    const list = listOf(t.list);
    if (!list || list.length < 2 || !list.every(Number.isInteger) || list[0] < 1 || list[list.length - 1] > slices) {
      return { ...off, problem: `Thickness: two or more whole numbers, 1 to ${slices}` };
    }
    return { planes: list.length, problem: null, body: { thickness_step: null, thickness_slices: list } };
  }
  const every = numberOf(t.every);
  if (!Number.isInteger(every) || every < 1 || 2 * every > slices) return { ...off, problem: `Every: 1 to ${Math.floor(slices / 2)} slices` };
  return { planes: Math.floor(slices / every), problem: null, body: { thickness_step: every, thickness_slices: null } };
};

const MODES = [
  { key: "steps", label: "Steps", title: "Evenly spaced values" },
  { key: "values", label: "Values", title: "Values of your own" },
];

export function sweepControls(React) {
  const h = React.createElement;

  const modeToggle = (name, mode, setMode, disabled) => h("span", { className: "segmented", role: "group", "aria-label": `${name} as` },
    MODES.map((m) => h("button", {
      key: m.key, className: mode === m.key ? "active" : undefined, "aria-pressed": mode === m.key, title: m.title, disabled,
      onClick: () => mode !== m.key && setMode(m.key),
    }, m.label)));
  // It grows with the list, so that every value shows.
  const listBox = (name, list, setList, disabled, placeholder, title = "Separated by commas or spaces") => h("textarea", {
    className: "cell-input sweep-list", rows: 1, value: list, placeholder, disabled, "aria-label": `${name} values`,
    title, onChange: (e) => setList(e.target.value),
  });

  /** A setting that can be swept: its ``plain`` value and Range; or, swept, its
   * ``boxes`` over Steps/Values, how many values they make and × (one value
   * again). Range and × are one button, so it keeps the keyboard's focus. */
  const sweepZone = ({ name, on, plain, boxes, mode, setMode, count, unit, toggle, disabled, offDisabled, titles }) => h("span",
    { className: `model-zone sweep${on ? " on" : ""}` },
    on ? h("span", { className: "sweep-boxes" }, boxes) : plain,
    on && modeToggle(name, mode, setMode, disabled),
    on && h("span", { className: "muted small" }, count ? `${count} ${unit}` : "—"),
    h("button", {
      key: "toggle", className: on ? "icon-button" : "secondary", "aria-pressed": on, "aria-label": `Sweep ${name}`,
      title: on ? titles.off : titles.on, disabled: disabled || (!on && offDisabled), onClick: toggle,
    }, on ? "×" : "Range"));

  /** A setting as a sweep: its ``plain`` value box, or, with ``range`` (as
   * typed), from, to and step or a list of values, and how many values they
   * make (— if they can't be swept). Range turns it on (``begin``), × off. */
  function RangeCell({ name, range, setRange, begin, plain, disabled }) {
    const values = range && typedValues(range);
    const byHand = range?.mode === "values";
    return sweepZone({
      name, plain, disabled, on: !!range, mode: byHand ? "values" : "steps",
      boxes: range && (byHand ? listBox(name, range.list, (list) => setRange({ ...range, list }), disabled, "0, 5, 20")
        : ["from", "to", "step"].map((field) => h("input", {
          key: field, className: "cell-input", type: "text", inputMode: "decimal", value: range[field], "aria-label": `${name} ${field}`,
          title: field, disabled, onChange: (e) => setRange({ ...range, [field]: e.target.value }),
        }))),
      // The list starts with the range's values; each keeps what was typed while the other is shown.
      setMode: (mode) => setRange({ ...range, mode, list: range.list ?? (values ?? []).join(", ") }),
      count: values?.length, unit: "values",
      toggle: () => setRange(range ? null : begin), titles: { on: `Sweep ${name}`, off: "One value again" },
    });
  }

  /** The planes through the thickness a run keeps, as a form edits them
   * (``initial``: a run's settings): ``thicknessOf``'s, and ``rows`` for the form. */
  function useThickness(initial, slices) {
    const every = String(Math.max(1, Math.floor(slices / 10)));
    const [typed, setTyped] = React.useState(() => (initial?.thickness_slices ? { mode: "values", every, list: initial.thickness_slices.join(", ") }
      : initial?.thickness_step ? { mode: "steps", every: String(initial.thickness_step) } : null));
    const state = thicknessOf(typed, slices);
    const byHand = typed?.mode === "values";
    const rows = ({ row, off, keep, title, disabled }) => row("Thickness (slices)", sweepZone({
      name: "Thickness", disabled, offDisabled: slices < 2, on: !!typed, mode: byHand ? "values" : "steps",
      plain: h("span", { className: "muted small" }, off),
      boxes: typed && (byHand
        ? listBox("Thickness", typed.list, (list) => setTyped({ ...typed, list }), disabled, "5, 10, 40", `Numbers of slices from the top, up to ${slices}`)
        : [h("span", { key: "every", className: "muted small" }, "Every"), h("input", {
          key: "step", className: "cell-input", type: "number", value: typed.every, disabled, "aria-label": "Slices between planes",
          min: 1, max: Math.floor(slices / 2), step: 1, onChange: (e) => setTyped({ ...typed, every: e.target.value }),
        })]),
      setMode: (mode) => setTyped((t) => ({
        ...t, mode,
        list: t.list ?? Array.from({ length: state.planes ?? 0 }, (_, i) => (i + 1) * state.body.thickness_step).join(", "),
      })),
      count: state.planes, unit: "planes",
      toggle: () => setTyped(typed ? null : { mode: "steps", every }), titles: { on: keep, off: `${off} only` },
    }), title);
    return { ...state, rows };
  }

  return { RangeCell, useThickness };
}
