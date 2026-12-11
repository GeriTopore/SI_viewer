// The abTEM plugin's diffraction: SAED patterns of an HRTEM run's exit wave,
// CBED runs of a probe through a Potential, and the PACBED of 4D-STEM data.

const API = "/api/plugins/abtem";
const ENERGY = { min: 20, max: 1000 };
const MAX_TILE = 64;
// Share of the Nyquist frequency abTEM keeps, to avoid aliasing.
const ANTIALIAS = 2 / 3;

// Badge colours of the diffraction objects: apart from the app's and the plugin's.
export const DIFFRACTION_BADGES = {
  saed: "#4a4ae0",
  cbed: "#0aa5a5",
  pacbed: "#5e3c99",
};

const wavelength = (kv) => 12.39842 / Math.sqrt(kv * (2 * 510.99895 + kv));
/** The largest angle (mrad) a sampling holds, rounded down (the backend's ``default_angle``). */
const limitOf = (kv, sampling) => Math.floor((wavelength(kv) / (2 * sampling)) * ANTIALIAS * 1000 * 100) / 100;
const num = (x, digits = 4) => String(+Number(x).toFixed(digits));
const probeKey = (d) => `abtem-cbed-probe:${d.id}`;
const lineKey = (d) => `abtem-cbed-line:${d.id}`;
// The most positions along a line (the backend's ``MAX_LINE_POINTS``).
export const MAX_LINE_POINTS = 64;
// A line's positions in the view's pixels, by its view-rect key (drawn as its marks).
const lineMarks = new Map();

/** The positions along a line from (x0, y0) to (x1, y1) every ``step`` Å, as
 * the backend makes them (``line_positions``): the start, then every step,
 * the end only when the length is a whole number of steps. */
export function linePositions(x0, y0, x1, y1, step) {
  const length = Math.hypot(x1 - x0, y1 - y0);
  if (!(step > 0) || !(length > 0)) return [];
  const count = Math.floor(length / step + 1e-9) + 1;
  if (count > 4 * MAX_LINE_POINTS) return new Array(count); // too many: only the count matters
  return Array.from({ length: count }, (_, k) => [x0 + ((x1 - x0) * k * step) / length, y0 + ((y1 - y0) * k * step) / length]);
}
const mod = (x, m) => ((x % m) + m) % m;

/** A model's atom columns along the beam (z), by what they hold: label
 * ("Mo", "2 S") → the columns' fractional x, y in the cell. */
export function columnsOf(atoms) {
  const columns = new Map();
  atoms.frac.forEach((f, i) => {
    const [fx, fy] = [mod(f[0], 1), mod(f[1], 1)].map((v) => Math.round(v * 1000) / 1000 % 1);
    const key = `${fx},${fy}`;
    const c = columns.get(key) ?? { at: [fx, fy], symbols: {} };
    c.symbols[atoms.symbol[i]] = (c.symbols[atoms.symbol[i]] ?? 0) + 1;
    columns.set(key, c);
  });
  const sites = {};
  for (const c of columns.values()) {
    const label = Object.keys(c.symbols).sort().map((e) => (c.symbols[e] > 1 ? `${c.symbols[e]} ${e}` : e)).join(" + ");
    (sites[label] ??= []).push(c.at);
  }
  return sites;
}

/** Of columns ``at`` (fractions of a ``cell`` [x, y] Å), repeated ``tile``
 * times, the position (Å) nearest the tiled cell's centre. */
export function nearestCentre(at, cell, tile) {
  const centre = cell.map((c, i) => (c * tile[i]) / 2);
  let best = null;
  for (const [fx, fy] of at)
    for (let i = 0; i < tile[0]; i++)
      for (let j = 0; j < tile[1]; j++) {
        const p = [(fx + i) * cell[0], (fy + j) * cell[1]];
        const r = Math.hypot(p[0] - centre[0], p[1] - centre[1]);
        if (!best || r < best.r - 1e-9) best = { p, r };
      }
  return best.p;
}

export function activateDiffraction(host, { useProjectCtfs, CtfChoice, potentialLabel, ParamsSection, editButtons, infoRow, made }) {
  const { React } = host;
  const h = React.createElement;

  const rows = (label, value, title) => [
    h("dt", { key: `${label}-t`, title }, label),
    h("dd", { key: `${label}-d` }, value),
  ];

  /** Run ``make`` (a request giving the file and the dataset to show) while ``busy``. */
  function useRequest(make) {
    const [busy, setBusy] = React.useState(false);
    const [error, setError] = React.useState(null);
    // ``replace``: editing only (the Edit form): the id of the object an Update swaps the result into, or null (Create copy).
    const go = async (replace) => {
      setBusy(true);
      setError(null);
      try {
        const { file, dataset_id } = await make();
        if (replace === undefined) host.showFile(file, dataset_id);
        else await made(file, dataset_id, replace);
        return true;
      } catch (e) {
        setError(e.message);
        return false;
      } finally {
        setBusy(false);
      }
    };
    return { busy, error, go };
  }

  /** The patterns of an HRTEM run's exit wave: a new SAED image (a stack through its thickness range) under the run. */
  function SaedSection({ d, initial, done, target }) {
    const s = d.plugin.settings;
    const limit = limitOf(s.energy_kv, s.potential.sampling);
    const [angle, setAngle] = React.useState(String(initial ? initial.max_angle : limit));
    const [block, setBlock] = React.useState(initial?.block_direct ?? false);
    const max = Number(angle);
    const valid = angle.trim() !== "" && max > 0 && max <= limit;
    const { busy, error, go } = useRequest(() => host.request(`${API}/runs/${d.id}/diffraction`, {
      method: "POST", body: JSON.stringify({ max_angle: max, block_direct: block }),
    }));
    return h("div", { className: "engine-form model-form" },
      h("dl", { className: "props" },
        rows("Largest angle (mrad)", h("input", {
          className: "cell-input", type: "number", value: angle, disabled: busy, "aria-label": "Largest angle", min: 0, max: limit, step: 1,
          onChange: (e) => setAngle(e.target.value),
        }), `Up to ${limit} mrad at this sampling`),
        rows("Block direct beam", h("input", {
          type: "checkbox", checked: block, disabled: busy, "aria-label": "Block direct beam", onChange: (e) => setBlock(e.target.checked),
        }), "Mask the undeflected beam")),
      !valid && h("p", { className: "model-warning small" }, `Largest angle: up to ${limit} mrad`),
      error && h("p", { className: "model-warning small" }, error),
      done
        ? editButtons({ update: () => go(target.id).then((ok) => ok && done()), copy: () => go(null), cancel: done, valid, busy })
        : h("button", { className: "primary", disabled: busy || !valid, onClick: () => go() }, busy ? "Computing…" : "Diffract"));
  }

  /** The SAED of an edited image: the form on its HRTEM run, with its settings. */
  function SaedEdit({ d, done }) {
    const run = host.useDataset(d.parent_id);
    if (!run) return h("p", { className: "model-warning small" }, "Its run isn't open");
    return h(SaedSection, { d: run, initial: d.plugin.settings, done, target: d });
  }

  const saedRows = (s) => [
    infoRow("Largest angle", `${num(s.max_angle, 3)} mrad`),
    infoRow("Direct beam", s.block_direct ? "Blocked" : "Kept"),
  ];

  /** A probe formed by a CTF of the project, through a Potential: a CBED run. */
  function CbedSection({ d, initial, done, target }) {
    const s = d.plugin.settings;
    const ctfs = useProjectCtfs(d.file_id, d.id);
    const [ctfId, setCtfId] = React.useState(undefined);
    const [angle, setAngle] = React.useState(initial ? String(initial.max_angle) : "");
    const [tileX, setTileX] = React.useState(String(initial?.tile[0] ?? 1));
    const [tileY, setTileY] = React.useState(String(initial?.tile[1] ?? 1));
    const [posX, setPosX] = React.useState(initial?.position ? num(initial.position[0], 3) : "");
    const [posY, setPosY] = React.useState(initial?.position ? num(initial.position[1], 3) : "");
    // Positions along a line instead of one (null): its fields as typed.
    const [line, setLine] = React.useState(() => (initial?.line ? {
      x0: num(initial.line.start[0], 3), y0: num(initial.line.start[1], 3),
      x1: num(initial.line.end[0], 3), y1: num(initial.line.end[1], 3), step: num(initial.line.step, 4),
    } : null));
    const [every, setEvery] = React.useState(initial?.thickness_step ? String(initial.thickness_step) : null);
    const [engine, setEngine] = React.useState(null);
    const [job, setJob] = React.useState(null);
    const [error, setError] = React.useState(null);
    const mounted = React.useRef(true);
    const active = job?.status === "queued" || job?.status === "running";

    React.useEffect(() => {
      if (ctfId === undefined && ctfs) setCtfId((ctfs.find((c) => c.id === initial?.ctf) ?? ctfs[0])?.id ?? null);
    }, [ctfs, ctfId]); // eslint-disable-line react-hooks/exhaustive-deps

    // ``replace`` is set when editing: ``made`` then runs outside the mounted guard, so an Update finishing after the user moved away still lands.
    const finish = React.useCallback(async (job, replace) => {
      if (mounted.current) {
        setJob(job);
        if (job.status === "failed") setError(job.error);
      }
      if (job.status !== "done" || !job.result?.file) return;
      if (replace === undefined) {
        if (mounted.current) host.showFile(job.result.file, job.result.dataset_id);
        return;
      }
      try {
        await made(job.result.file, job.result.dataset_id, replace);
        if (replace && mounted.current) done?.();
      } catch (e) {
        if (mounted.current) setError(e.message);
      }
    }, []);

    React.useEffect(() => {
      mounted.current = true;
      let stale = false;
      host.request(`${API}/engine`).then((e) => { if (!stale) setEngine(e); }).catch((e) => { if (!stale) setError(e.message); });
      host.request(`${API}/potentials/${d.id}/cbed`)
        .then((r) => {
          if (!stale && r.job) host.followJob(r.job, (j) => { if (mounted.current) setJob(j); })
            .then((j) => { // only follows: nothing to show or swap
              if (!mounted.current) return;
              setJob(j);
              if (j.status === "failed") setError(j.error);
            })
            .catch((e) => { if (mounted.current) setError(e.message); });
        })
        .catch((e) => { if (!stale) setError(e.message); });
      return () => {
        stale = true;
        mounted.current = false;
      };
    }, [d.id, finish]);

    const chosen = ctfs?.find((c) => c.id === ctfId);
    const kv = chosen?.settings.energy_kv;
    const limit = chosen ? limitOf(kv, s.potential.sampling) : null;
    const why = !chosen ? null
      : Object.keys(chosen.settings.sweep ?? {}).length ? "The CTF has a sweep: not yet for CBED"
        : chosen.settings.semiangle === null ? "The CTF has no aperture: a probe needs one"
          : chosen.settings.semiangle > limit ? `The CTF's aperture: up to ${Math.floor(limit)} mrad at this sampling` : null;
    const [tx, ty] = [Number(tileX), Number(tileY)];
    const tileOk = [tx, ty].every((n) => Number.isInteger(n) && n >= 1 && n <= MAX_TILE);
    const [extentX, extentY] = tileOk ? s.gpts.map((n, i) => n * s.sampling_xy[i] * [tx, ty][i]) : [0, 0];
    const placed = !line && (posX.trim() !== "" || posY.trim() !== "");
    const [px, py] = [Number(posX), Number(posY)];
    const inside = (x, y) => x >= 0 && x <= extentX && y >= 0 && y <= extentY;
    const positionOk = !placed || (tileOk && posX.trim() !== "" && posY.trim() !== "" && inside(px, py));
    // A line's positions, as the backend makes them (``line_positions``); null while its fields aren't numbers.
    const along = line && tileOk && Object.values(line).every((v) => v.trim() !== "" && Number.isFinite(Number(v)))
      ? linePositions(...["x0", "y0", "x1", "y1", "step"].map((k) => Number(line[k]))) : null;
    const lineOk = !line || (!!along && along.length >= 2 && along.length <= MAX_LINE_POINTS
      && inside(Number(line.x0), Number(line.y0)) && inside(Number(line.x1), Number(line.y1)));

    // The probe is also a marker on the potential's view (one cell: the position modulo the cell),
    // placed there by clicks while Pick is on; a placed marker sets the fields, in the middle tile.
    const key = probeKey(d);
    const marker = host.useViewRect(key);
    const picking = host.useViewPick() === key;
    const [width, height] = s.gpts;
    const [sx, sy] = s.sampling_xy;
    const cell = [width * sx, height * sy];
    // Sample i (at i × sampling Å) is pixel i's centre; rows run down from the top (y up).
    const markerAt = (x, y) => {
      const mx = mod(x, cell[0]) / sx + 0.5;
      const my = height - mod(y, cell[1]) / sy - 0.5;
      return { x0: mx, x1: mx, y0: my, y1: my };
    };
    const near = (r, q) => !!r && !!q && Math.abs(r.x0 - q.x0) < 1e-3 && Math.abs(r.y0 - q.y0) < 1e-3;
    const shownAt = tileOk && positionOk ? (placed ? [px, py] : [extentX / 2, extentY / 2]) : null;
    React.useEffect(() => {
      if (!shownAt || line) return; // a line has its own marks
      const r = markerAt(...shownAt);
      if (!near(r, host.getViewRect(key))) host.setViewRect(key, r);
    }, [shownAt?.join(), key, !!line]); // eslint-disable-line react-hooks/exhaustive-deps
    React.useEffect(() => {
      if (!picking || !marker || !tileOk || (shownAt && near(marker, markerAt(...shownAt)))) return;
      const middle = [tx, ty].map((t, i) => Math.floor(t / 2) * cell[i]);
      // Rounded down: rounding to nearest can pass the extent at the cell edge.
      const down = (v) => String(Math.floor(v * 100) / 100);
      setPosX(down(mod((marker.x0 - 0.5) * sx, cell[0]) + middle[0]));
      setPosY(down(mod((height - marker.y0 - 0.5) * sy, cell[1]) + middle[1]));
    }, [marker]); // eslint-disable-line react-hooks/exhaustive-deps
    React.useEffect(() => () => host.pickViewPoint(null), [key]);
    React.useEffect(() => { if (active && host.getViewPick?.() !== null) host.pickViewPoint(null); }, [active]); // eslint-disable-line react-hooks/exhaustive-deps

    // A line is drawn on the same one-cell view, from the tile its start is in; a line picked there
    // goes into the middle tile. Its marks are the positions.
    const lKey = lineKey(d);
    const lineRect = host.useViewRect(lKey);
    const pickingLine = host.useViewPick() === lKey;
    const pxOf = (x, y, off) => [(x - off[0]) / sx + 0.5, height - (y - off[1]) / sy - 0.5];
    const lineOff = line ? [Number(line.x0), Number(line.y0)].map((v, i) => Math.floor(v / cell[i]) * cell[i]) : [0, 0];
    const lineAt = () => {
      const [a, b] = pxOf(Number(line.x0), Number(line.y0), lineOff);
      const [c, e] = pxOf(Number(line.x1), Number(line.y1), lineOff);
      return { x0: a, y0: b, x1: c, y1: e };
    };
    const sameLine = (r, q) => !!r && !!q && ["x0", "y0", "x1", "y1"].every((k) => Math.abs(r[k] - q[k]) < 1e-3);
    React.useEffect(() => {
      if (!line) {
        host.setViewRect(lKey, null);
        return;
      }
      host.setViewRect(key, null); // the point marker: not while a line is used
      if (!along) return;
      lineMarks.set(lKey, along.map(([x, y]) => {
        const [mx, my] = pxOf(x, y, lineOff);
        return { x: mx, y: my };
      }));
      host.setViewRect(lKey, lineAt()); // a new object each time: the marks are drawn again
    }, [JSON.stringify(line), JSON.stringify(along), lKey]); // eslint-disable-line react-hooks/exhaustive-deps
    React.useEffect(() => {
      if (!pickingLine || !lineRect || !line || (along && sameLine(lineRect, lineAt()))) return;
      const middle = [tx, ty].map((t, i) => Math.floor(t / 2) * cell[i]);
      const down = (v) => String(Math.floor(v * 100) / 100);
      const at = (x, y) => [down((x - 0.5) * sx + middle[0]), down((height - y - 0.5) * sy + middle[1])];
      const [x0, y0] = at(lineRect.x0, lineRect.y0);
      const [x1, y1] = at(lineRect.x1, lineRect.y1);
      setLine((l) => ({ ...l, x0, y0, x1, y1 }));
    }, [lineRect]); // eslint-disable-line react-hooks/exhaustive-deps
    React.useEffect(() => () => host.setViewRect(lKey, null), [lKey]); // eslint-disable-line react-hooks/exhaustive-deps
    // Point → line: across the cell through the probe's position (or the centre), 8 steps.
    const toLine = () => {
      const [cx, cy] = shownAt ?? [extentX / 2, extentY / 2];
      const half = Math.min(cell[0] / 2, cx, extentX - cx);
      setLine({ x0: num(cx - half, 2), y0: num(cy, 2), x1: num(cx + half, 2), y1: num(cy, 2), step: num((2 * half) / 8, 3) });
    };

    // Atom columns of the model: a site puts the probe on the one nearest the tiled cell's centre.
    const [sites, setSites] = React.useState(null);
    React.useEffect(() => {
      let stale = false;
      host.request(`${API}/structures/${s.model}/atoms`).then((a) => { if (!stale) setSites(columnsOf(a.atoms)); }).catch(() => {});
      return () => { stale = true; };
    }, [s.model]);
    const siteAt = (label) => nearestCentre(sites[label], cell, [tx, ty]);
    const site = sites && tileOk && placed
      ? Object.keys(sites).find((l) => siteAt(l).every((v, i) => Math.abs(v - [px, py][i]) < 0.006)) ?? "" : "";
    const max = Number(angle);
    const angleOk = angle.trim() === "" || (max > 0 && (limit === null || max <= limit));
    const { slices } = s;
    const everyN = Number(every);
    const everyOk = every === null || (Number.isInteger(everyN) && everyN >= 1 && 2 * everyN <= slices);
    const planes = every !== null && everyOk ? Math.floor(slices / everyN) : null;
    const valid = !!chosen && !why && tileOk && positionOk && lineOk && angleOk && everyOk;
    const run = async (replace) => {
      setError(null);
      try {
        await finish(await host.runJob(`${API}/potentials/${d.id}/cbed`, {
          ctf: ctfId, tile: [tx, ty], position: placed ? [px, py] : null, thickness_step: every === null ? null : everyN,
          line: line ? { start: [Number(line.x0), Number(line.y0)], end: [Number(line.x1), Number(line.y1)], step: Number(line.step) } : null,
          max_angle: angle.trim() === "" ? null : max,
        }, (j) => { if (mounted.current) setJob(j); }), replace);
      } catch (e) {
        if (mounted.current) setError(e.message);
      }
    };
    const number = (label, value, set, extra = {}) => h("input", {
      className: "cell-input", type: "number", value, disabled: active, "aria-label": label, onChange: (e) => set(e.target.value), ...extra,
    });
    return h("div", { className: "engine-form model-form" },
      h("dl", { className: "props" },
        CtfChoice({ ctfs, ctfId, setCtfId, disabled: active, allowNone: false }),
        chosen && rows("Energy", `${kv} kV`, "The CTF's"),
        rows("Tiling", h("span", { className: "model-zone" },
          number("Tiling x", tileX, setTileX, { min: 1, max: MAX_TILE, step: 1 }),
          number("Tiling y", tileY, setTileY, { min: 1, max: MAX_TILE, step: 1 })), "Repeats of the potential along x and y"),
        rows("Probe", h("div", { className: "segmented", role: "group", "aria-label": "Probe positions" },
          [["point", "Point"], ["line", "Line"]].map(([id, label]) => h("button", {
            key: id, className: (id === "line") === !!line ? "active" : undefined, "aria-pressed": (id === "line") === !!line, disabled: active || !tileOk,
            onClick: () => {
              if ((id === "line") === !!line) return;
              host.pickViewPoint(null);
              if (id === "line") toLine();
              else setLine(null);
            },
          }, label))), "One position, or positions along a line"),
        !line && rows("Position (Å)", h("span", { className: "model-zone" },
          number("Probe x", posX, setPosX, { min: 0, max: extentX, step: 0.1, placeholder: "Centre" }),
          number("Probe y", posY, setPosY, { min: 0, max: extentY, step: 0.1, placeholder: "Centre" }),
          // Picking works only with the Process form open on the potential's view.
          !done && h("button", {
            className: "secondary", "aria-pressed": picking, disabled: active || !tileOk, title: "Click on the potential to place the probe",
            onClick: () => host.pickViewPoint(picking ? null : key),
          }, "Pick")), "Measured from the lower left of the tiled cell"),
        line && rows("From (Å)", h("span", { className: "model-zone" },
          number("Line from x", line.x0, (v) => setLine((l) => ({ ...l, x0: v })), { min: 0, max: extentX, step: 0.1 }),
          number("Line from y", line.y0, (v) => setLine((l) => ({ ...l, y0: v })), { min: 0, max: extentY, step: 0.1 }),
          !done && h("button", {
            className: "secondary", "aria-pressed": pickingLine, disabled: active || !tileOk, title: "Press on the potential for the start, drag to the end",
            onClick: () => host.pickViewPoint(pickingLine ? null : lKey),
          }, "Pick")), "Measured from the lower left of the tiled cell"),
        line && rows("To (Å)", h("span", { className: "model-zone" },
          number("Line to x", line.x1, (v) => setLine((l) => ({ ...l, x1: v })), { min: 0, max: extentX, step: 0.1 }),
          number("Line to y", line.y1, (v) => setLine((l) => ({ ...l, y1: v })), { min: 0, max: extentY, step: 0.1 }))),
        line && rows("Step (Å)", number("Line step", line.step, (v) => setLine((l) => ({ ...l, step: v })), { min: 0, step: 0.05 })),
        line && along && rows("Positions", along.length),
        !line && sites && rows("Site", h("select", {
          className: "cell-input", style: { width: 170 }, value: site, disabled: active || !tileOk, "aria-label": "Site",
          onChange: (e) => {
            if (!e.target.value) return;
            const [x, y] = siteAt(e.target.value);
            setPosX(num(x, 2));
            setPosY(num(y, 2));
          },
        },
        h("option", { value: "" }, "—"),
        Object.keys(sites).sort().map((l) => h("option", { key: l, value: l }, l))), "The atom column nearest the centre"),
        rows("Thickness", h("span", { className: "model-zone" },
          every === null && h("span", { className: "muted small" }, "Exit"),
          h("button", {
            className: "secondary", "aria-pressed": every !== null, disabled: active || slices < 2, title: "Keep the pattern every n slices",
            onClick: () => setEvery(every === null ? String(Math.max(1, Math.floor(slices / 10))) : null),
          }, "Range")), "The pattern at the exit only, or after planes through the thickness"),
        every !== null && rows("Every (slices)", number("Slices between planes", every, setEvery, { min: 1, max: Math.floor(slices / 2), step: 1 })),
        planes !== null && rows("Planes", planes),
        rows("Largest angle (mrad)", number("Largest angle", angle, setAngle, { min: 0, max: limit ?? undefined, step: 1, placeholder: limit ? String(limit) : "" }),
          "Up to the sampling's limit"),
        rows("Potential", potentialLabel(s.potential), "The potential this run is made from"),
        active && rows("Progress", `${Math.round((job.progress ?? 0) * 100)}%${job.message ? ` · ${job.message}` : ""}`)),
      done && initial?.ctf && ctfs && !ctfs.some((c) => c.id === initial.ctf) && ctfId !== initial.ctf &&
        h("p", { className: "model-warning small" }, "Its CTF was deleted: choose one"),
      why && h("p", { className: "model-warning small" }, why),
      !tileOk && h("p", { className: "model-warning small" }, `Tiling: 1–${MAX_TILE}`),
      !positionOk && h("p", { className: "model-warning small" }, `Position: within ${extentX.toFixed(1)} × ${extentY.toFixed(1)} Å`),
      !lineOk && h("p", { className: "model-warning small" },
        along && along.length > MAX_LINE_POINTS ? `Line: ${along.length} positions, at most ${MAX_LINE_POINTS}`
          : along && along.length < 2 ? "Line: longer than one step" : `Line: within ${extentX.toFixed(1)} × ${extentY.toFixed(1)} Å`),
      !angleOk && h("p", { className: "model-warning small" }, `Largest angle: up to ${limit} mrad`),
      !everyOk && h("p", { className: "model-warning small" }, `Every: 1 to ${Math.floor(slices / 2)} slices`),
      ctfs && !ctfs.length && h("p", { className: "model-warning small" }, "Add a CTF to the project: it forms the probe"),
      engine && !engine.installed && h("p", { className: "model-warning small" }, "Install abTEM first"),
      error && h("p", { className: "model-warning small" }, error),
      active
        ? h("button", { className: "secondary", disabled: !job.id, onClick: () => host.cancelJob(job.id) }, "Cancel")
        : done
          // An older project's CBED run item: only a copy (the new one-object form can't be swapped in).
          ? editButtons({ update: target.plugin.item === "cbed" ? undefined : () => run(target.id), copy: () => run(null), cancel: done, valid: valid && !!engine?.installed })
          : h("button", { className: "primary", disabled: !valid || !engine?.installed, onClick: () => run() }, "Run CBED"));
  }

  /** The CBED run of an edited object: the form on its potential, with the run's settings. */
  function CbedEdit({ d, done }) {
    const potential = host.useDataset(d.parent_id);
    if (!potential) return h("p", { className: "model-warning small" }, "Its potential isn't open");
    return h(CbedSection, { d: potential, initial: d.plugin.settings, done, target: d });
  }

  const cbedRows = (s) => [
    s.ctf_title && infoRow("Probe", s.ctf_title),
    infoRow("Tiling", s.tile.join(" × ")),
    s.line
      ? infoRow("Line", `${s.line.start.map((x) => num(x, 3)).join(", ")} → ${s.line.end.map((x) => num(x, 3)).join(", ")} Å, every ${num(s.line.step, 3)} Å`)
      : infoRow("Position", s.position.map((x) => num(x, 3)).join(", ") + " Å"),
    infoRow("Largest angle", `${num(s.max_angle, 3)} mrad`),
    infoRow("Thickness", s.thickness_step ? `Every ${s.thickness_step} slices` : "Exit"),
  ];

  /** The mean pattern of a pixelated run's 4D-STEM data: an image under it. */
  function PacbedSection({ d }) {
    const { busy, error, go } = useRequest(() => host.request(`${API}/patterns/${d.id}/pacbed`, { method: "POST" }));
    return h("div", { className: "engine-form model-form" },
      error && h("p", { className: "model-warning small" }, error),
      h("button", { className: "primary", disabled: busy, onClick: () => go() }, busy ? "Averaging…" : "Compute PACBED"));
  }

  /** What a CBED run was made with. */
  function CbedInfo({ d }) {
    const s = d.plugin.settings;
    const c = s.ctf_settings ?? {};
    return h("div", { className: "run-info" },
      h("dl", { className: "props" },
        rows("Energy", `${s.energy_kv} kV`),
        rows("Convergence", `${s.semiangle} mrad`),
        rows("Defocus", `${s.defocus} Å`),
        rows("Cs", `${s.cs_um} µm`),
        c.c5_mm ? rows("C5", `${c.c5_mm} mm`) : null,
        c.astigmatism ? rows("Astigmatism", `${c.astigmatism} Å at ${c.astigmatism_angle}°`) : null,
        s.ctf_title && rows("Probe", s.ctf_title, "The CTF it was formed by, as it was then"),
        rows("Position", s.position.map((x) => `${num(x, 3)} Å`).join(", ")),
        rows("Tiling", s.tile.join(" × ")),
        rows("Cell", s.extent.map((x) => x.toFixed(1)).join(" × ") + " Å"),
        rows("Potential", potentialLabel(s.potential)),
        rows("Grid", s.gpts.join(" × ")),
        rows("Pattern", `${s.pattern_shape.join(" × ")} · 0–${num(s.max_angle, 3)} mrad · ${s.angular_sampling.map((x) => num(x, 3)).join(" × ")} mrad per pixel`),
        s.thickness_step && rows("Thickness", `every ${s.thickness_step} slices · ${s.sweep[0].values.length} planes`),
        s.configs > 0 && rows("Configs", s.configs),
        rows("abTEM", s.abtem),
        rows("Folder", s.run)));
  }

  host.addProcess({
    id: "diffraction", title: "Diffraction", tip: "The diffraction patterns of this run's exit wave", section: "Simulation",
    applies: (d) => d.plugin?.id === "abtem" && d.plugin.item === "run" && d.plugin.settings?.result === "hrtem",
    render: (d) => h(SaedSection, { key: d.id, d }),
  });

  host.addProcess({
    id: "cbed", title: "CBED", tip: "A probe through this potential: its convergent-beam pattern", section: "Simulation",
    applies: (d) => d.plugin?.id === "abtem" && d.plugin.label === "Potential",
    render: (d) => h(CbedSection, { key: d.id, d }),
  });

  host.addViewRect({
    id: "cbed-probe", process: "cbed", label: "Probe", key: probeKey, point: true,
    applies: (d) => d.plugin?.id === "abtem" && d.plugin.label === "Potential",
  });
  // Probe positions along a line: an arrow, a dot at each position.
  host.addViewRect({
    id: "cbed-line", process: "cbed", label: "Line", key: lineKey, line: true,
    points: (d) => lineMarks.get(lineKey(d)) ?? [],
    applies: (d) => d.plugin?.id === "abtem" && d.plugin.label === "Potential",
  });

  host.addProcess({
    id: "pacbed", title: "PACBED", tip: "The mean of this run's patterns over every scan position", section: "Simulation",
    applies: (d) => d.plugin?.id === "abtem" && d.plugin.label === "4D-STEM",
    render: (d) => h(PacbedSection, { key: d.id, d }),
  });

  host.addInfoSection({
    id: "saed",
    applies: (d) => d.plugin?.id === "abtem" && d.plugin.settings?.result === "saed",
    render: (d) => h(ParamsSection, { locked: saedRows(d.plugin.settings), form: (done) => h(SaedEdit, { d, done }) }),
  });

  host.addInfoSection({
    id: "cbed",
    // A CBED pattern (since 2026-12-10 the run itself), or an older project's CBED run item.
    applies: (d) => d.plugin?.id === "abtem" && d.plugin.settings?.result === "cbed",
    render: (d) => h(ParamsSection, { locked: cbedRows(d.plugin.settings), form: (done) => h(CbedEdit, { d, done }) }),
  });

  // Older projects only: a CBED run item above its pattern.
  host.addItemView({
    item: "cbed",
    label: "CBED",
    render: (d) => h(CbedInfo, { key: d.id, d }),
  });

  /** Linear or log10 intensity of a diffraction pattern (it opens on log). */
  function ScaleControl({ d }) {
    const log = host.useImageLog(d);
    return h("div", { className: "segmented", role: "group", "aria-label": "Scale" },
      [["linear", "Linear"], ["log", "Log"]].map(([id, label]) => h("button", {
        key: id, className: (id === "log") === log ? "active" : undefined, "aria-pressed": (id === "log") === log,
        title: id === "log" ? "log10 of the intensity" : undefined,
        onClick: () => host.setImageLog(d.id, id === "log"),
      }, label)));
  }

  host.addViewerControl({
    id: "pattern-scale",
    applies: (d) => d.plugin?.id === "abtem" && d.plugin.log === true,
    render: (d) => h(ScaleControl, { key: d.id, d }),
  });
}
