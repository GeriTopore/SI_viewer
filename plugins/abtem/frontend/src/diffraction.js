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

export function activateDiffraction(host, { useProjectCtfs, CtfChoice, potentialLabel }) {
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
    const go = async () => {
      setBusy(true);
      setError(null);
      try {
        const { file, dataset_id } = await make();
        host.showFile(file, dataset_id);
      } catch (e) {
        setError(e.message);
      } finally {
        setBusy(false);
      }
    };
    return { busy, error, go };
  }

  /** The patterns of an HRTEM run's exit wave: a new SAED image (a stack through its thickness range) under the run. */
  function SaedSection({ d }) {
    const s = d.plugin.settings;
    const limit = limitOf(s.energy_kv, s.potential.sampling);
    const [angle, setAngle] = React.useState(String(limit));
    const [block, setBlock] = React.useState(false);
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
      h("button", { className: "primary", disabled: busy || !valid, onClick: go }, busy ? "Computing…" : "Diffract"));
  }

  /** A probe formed by a CTF of the project, through a Potential: a CBED run. */
  function CbedSection({ d }) {
    const s = d.plugin.settings;
    const ctfs = useProjectCtfs(d.file_id, d.id);
    const [ctfId, setCtfId] = React.useState(undefined);
    const [angle, setAngle] = React.useState("");
    const [tileX, setTileX] = React.useState("1");
    const [tileY, setTileY] = React.useState("1");
    const [posX, setPosX] = React.useState("");
    const [posY, setPosY] = React.useState("");
    const [every, setEvery] = React.useState(null);
    const [engine, setEngine] = React.useState(null);
    const [job, setJob] = React.useState(null);
    const [error, setError] = React.useState(null);
    const mounted = React.useRef(true);
    const active = job?.status === "queued" || job?.status === "running";

    React.useEffect(() => {
      if (ctfId === undefined && ctfs) setCtfId(ctfs[0]?.id ?? null);
    }, [ctfs, ctfId]);

    const finish = React.useCallback((done) => {
      if (!mounted.current) return;
      setJob(done);
      if (done.status === "failed") setError(done.error);
      if (done.status === "done" && done.result?.file) host.showFile(done.result.file, done.result.dataset_id);
    }, []);

    React.useEffect(() => {
      mounted.current = true;
      let stale = false;
      host.request(`${API}/engine`).then((e) => { if (!stale) setEngine(e); }).catch((e) => { if (!stale) setError(e.message); });
      host.request(`${API}/potentials/${d.id}/cbed`)
        .then((r) => {
          if (!stale && r.job) host.followJob(r.job, (j) => { if (mounted.current) setJob(j); }).then(finish).catch((e) => setError(e.message));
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
    const placed = posX.trim() !== "" || posY.trim() !== "";
    const [px, py] = [Number(posX), Number(posY)];
    const positionOk = !placed || (tileOk && posX.trim() !== "" && posY.trim() !== "" && px >= 0 && px <= extentX && py >= 0 && py <= extentY);
    const max = Number(angle);
    const angleOk = angle.trim() === "" || (max > 0 && (limit === null || max <= limit));
    const { slices } = s;
    const everyN = Number(every);
    const everyOk = every === null || (Number.isInteger(everyN) && everyN >= 1 && 2 * everyN <= slices);
    const planes = every !== null && everyOk ? Math.floor(slices / everyN) : null;
    const valid = !!chosen && !why && tileOk && positionOk && angleOk && everyOk;
    const run = async () => {
      setError(null);
      try {
        finish(await host.runJob(`${API}/potentials/${d.id}/cbed`, {
          ctf: ctfId, tile: [tx, ty], position: placed ? [px, py] : null, thickness_step: every === null ? null : everyN,
          max_angle: angle.trim() === "" ? null : max,
        }, (j) => { if (mounted.current) setJob(j); }));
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
        rows("Position (Å)", h("span", { className: "model-zone" },
          number("Probe x", posX, setPosX, { min: 0, max: extentX, step: 0.1, placeholder: "Centre" }),
          number("Probe y", posY, setPosY, { min: 0, max: extentY, step: 0.1, placeholder: "Centre" })), "Measured from the lower left of the tiled cell"),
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
      why && h("p", { className: "model-warning small" }, why),
      !tileOk && h("p", { className: "model-warning small" }, `Tiling: 1–${MAX_TILE}`),
      !positionOk && h("p", { className: "model-warning small" }, `Position: within ${extentX.toFixed(1)} × ${extentY.toFixed(1)} Å`),
      !angleOk && h("p", { className: "model-warning small" }, `Largest angle: up to ${limit} mrad`),
      !everyOk && h("p", { className: "model-warning small" }, `Every: 1 to ${Math.floor(slices / 2)} slices`),
      ctfs && !ctfs.length && h("p", { className: "model-warning small" }, "Add a CTF to the project: it forms the probe"),
      engine && !engine.installed && h("p", { className: "model-warning small" }, "Install abTEM first"),
      error && h("p", { className: "model-warning small" }, error),
      active
        ? h("button", { className: "secondary", disabled: !job.id, onClick: () => host.cancelJob(job.id) }, "Cancel")
        : h("button", { className: "primary", disabled: !valid || !engine?.installed, onClick: run }, "Run CBED"));
  }

  /** The mean pattern of a pixelated run's 4D-STEM data: an image under it. */
  function PacbedSection({ d }) {
    const { busy, error, go } = useRequest(() => host.request(`${API}/patterns/${d.id}/pacbed`, { method: "POST" }));
    return h("div", { className: "engine-form model-form" },
      error && h("p", { className: "model-warning small" }, error),
      h("button", { className: "primary", disabled: busy, onClick: go }, busy ? "Averaging…" : "Compute PACBED"));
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

  host.addProcess({
    id: "pacbed", title: "PACBED", tip: "The mean of this run's patterns over every scan position", section: "Simulation",
    applies: (d) => d.plugin?.id === "abtem" && d.plugin.label === "4D-STEM",
    render: (d) => h(PacbedSection, { key: d.id, d }),
  });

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
