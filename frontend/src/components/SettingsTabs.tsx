import { Fragment, useCallback, useEffect, useState, type ReactNode } from "react";
import { api, type MpStatus } from "../api/client";
import { usePlugins } from "../plugins/host";
import { GB, gb, useSettings } from "../state/settings";
import { ACCENTS, CONTRAST_CLIP, IMAGE_COLORMAPS, useUi, type ThemeChoice } from "../state/ui";
import { colormapGradient } from "../viewer/colormaps";
import { CheckIcon } from "./Icons";
import { MaterialsProjectKey } from "./MaterialsProjectSearch";

// What a simulation uses while it runs, as a multiple of its result (measured
// on a wavefunction with frozen phonons: 4.8 GB for 2.25 GB).
const RUN_MEMORY = 2;

type Info = NonNullable<ReturnType<typeof useSettings.getState>["info"]>;

/** What the computer has, rounded: whole GB from 10 up, else one decimal. */
const about = (bytes: number) => `${+(bytes / GB).toFixed(bytes >= 9.95 * GB ? 0 : 1)} GB`;

export function Performance() {
  const { info, resultSize, change } = useSettings();
  if (!info) return null;
  const { values: v, system: s } = info;
  const total = Math.max(1, Math.round(s.memory.total / GB));
  const tooLarge = resultSize !== null && resultSize > v.simulation_gb * GB;
  return (
    <>
      <MemoryBar values={v} memory={s.memory} />
      <Row label="Memory for open data" tip="Larger files are read from disk as needed" value={v.memory_gb}
        min={1} max={total} onChange={(memory_gb) => change({ memory_gb })} />
      <Row label="Largest simulation result" tip="A run uses about twice this in memory" value={v.simulation_gb}
        min={1} max={total} onChange={(simulation_gb) => change({ simulation_gb })}
        note={resultSize !== null && <span className={tooLarge ? "settings-warning" : "muted"}>This run: {gb(resultSize)}, {tooLarge ? "too large" : "fits"}</span>} />
      <Row label="In-situ frame cache" tip="Per series, for those opened from now on" value={v.frame_cache_gb}
        min={0.5} max={Math.max(1, Math.floor(total / 4))} step={0.5} onChange={(frame_cache_gb) => change({ frame_cache_gb })} />
      <Row label="Processor threads" tip="For simulations and processing" value={v.threads} unit={`of ${s.cpus}`} whole
        min={1} max={s.cpus} onChange={(threads) => change({ threads })} />
      <p className="settings-system">
        <span>{s.cores ? `${s.cores} cores, ` : ""}{s.cpus} threads</span>
        {s.graphics && <span>{s.graphics.name.replace(/^NVIDIA (GeForce )?/, "")} {about(s.graphics.memory)}, not used</span>}
        <span>Disk {s.disk.name} {about(s.disk.free)} free of {about(s.disk.total)}</span>
      </p>
    </>
  );
}

/** The computer's memory: what is used now, what the limits let the app add, and what is left. */
function MemoryBar({ values: v, memory: m }: { values: Info["values"]; memory: Info["system"]["memory"] }) {
  const asked = (v.memory_gb + RUN_MEMORY * v.simulation_gb + v.frame_cache_gb) * GB;
  const available = m.free + m.app; // the app's own data counts towards its limits
  const more = Math.max(0, asked - m.app);
  const over = asked > available;
  const parts = [
    { key: "mem-others", label: "Other programs", bytes: Math.max(0, m.total - available) },
    { key: "mem-app", label: "SI Viewer", bytes: m.app },
    { key: over ? "mem-over" : "mem-more", label: "SI Viewer may add", bytes: more },
    { key: "mem-free", label: "Left free", bytes: Math.max(0, m.free - more) },
  ];
  return (
    <div className="settings-memory">
      <div className="settings-memory-title"><span>Memory</span><span>{about(m.total)}</span></div>
      <div className="settings-bar" aria-hidden>
        {parts.slice(0, 3).map((p) => (
          <i key={p.key} className={p.key} style={{ width: `${(100 * p.bytes) / m.total}%` }} />
        ))}
      </div>
      <dl>
        {parts.map((p) => (
          <div key={p.key}><dt className={p.key}>{p.label}</dt><dd>{about(p.bytes)}</dd></div>
        ))}
      </dl>
      {over && <p className="settings-warning" role="status">The limits allow {gb(asked)} of memory; {gb(available)} is available</p>}
    </div>
  );
}

/** A setting: a slider, and its value to type. */
function Row({ label, tip, note, value, unit = "GB", whole, min, max, step = 1, onChange }: {
  label: string; tip: string; note?: ReactNode; value: number; unit?: string; whole?: boolean;
  min: number; max: number; step?: number; onChange: (value: number) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null); // while typing
  const take = (text: string, clamp: boolean) => {
    const n = whole ? Math.round(Number(text)) : Number(text);
    if (text.trim() === "" || !Number.isFinite(n)) return;
    const fits = Math.min(max, Math.max(min, n));
    if (fits !== value && (clamp || fits === n)) onChange(fits);
  };
  return (
    <div className="settings-row" title={tip}>
      <span>{label}{note && <small>{note}</small>}</span>
      <input type="range" aria-label={label} min={min} max={max} step={step} value={value} aria-valuetext={`${value} ${unit}`}
        onChange={(e) => onChange(Number(e.target.value))} />
      <input type="number" className="cell-input" aria-label={`${label}, ${unit}`} min={min} max={max} step={step} value={draft ?? value}
        onChange={(e) => { setDraft(e.target.value); take(e.target.value, false); }}
        onBlur={() => { if (draft !== null) take(draft, true); setDraft(null); }}
        onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()} />
      <span className="muted">{unit}</span>
    </div>
  );
}

/** A setting with a control of its own. */
function Line({ label, tip, children }: { label: string; tip?: string; children: ReactNode }) {
  return (
    <div className="settings-line" title={tip}>
      <span>{label}</span>
      <div>{children}</div>
    </div>
  );
}

const THEMES: { id: ThemeChoice; label: string }[] = [
  { id: "system", label: "Same as system" },
  { id: "light", label: "Light" },
  { id: "dark", label: "Dark" },
];

/** Kept in the browser: the theme is needed before the first paint. */
export function Display() {
  const { themeChoice, setTheme, accent, setAccent, imageColormap, setImageColormap, contrastClip, setContrastClip } = useUi();
  return (
    <>
      <Line label="Theme">
        <div className="segmented" role="group" aria-label="Theme">
          {THEMES.map((t) => (
            <button key={t.id} className={t.id === themeChoice ? "active" : undefined} aria-pressed={t.id === themeChoice}
              onClick={() => setTheme(t.id)}>
              {t.label}
            </button>
          ))}
        </div>
      </Line>
      <Line label="Accent colour">
        {ACCENTS.map((a) => (
          <button key={a} className="accent-swatch" data-accent={a} title={a[0].toUpperCase() + a.slice(1)}
            aria-label={`${a} accent`} aria-pressed={a === accent} onClick={() => setAccent(a)}>
            {a === accent && <CheckIcon />}
          </button>
        ))}
      </Line>
      <Line label="Colormap of new images" tip="Images already shown keep theirs">
        <span className="colormap-swatch" style={{ background: colormapGradient(imageColormap) }} />
        <select aria-label="Colormap of new images" value={imageColormap} onChange={(e) => setImageColormap(e.target.value)}>
          {IMAGE_COLORMAPS.map((c) => <option key={c}>{c}</option>)}
        </select>
      </Line>
      <Row label="Clipped by auto contrast" tip="Share of the pixels, at each end" value={contrastClip} unit="%"
        min={CONTRAST_CLIP.min} max={CONTRAST_CLIP.max} step={0.1} onChange={setContrastClip} />
    </>
  );
}

export function Files() {
  const { info, change } = useSettings();
  const lastDir = useUi((s) => s.lastDir);
  if (!info) return null;
  const v = info.values;
  return (
    <>
      <Line label="Open starts in">
        {lastDir && lastDir !== v.start_folder && (
          <button className="link-button" title={lastDir} onClick={() => change({ start_folder: lastDir })}>Use last folder</button>
        )}
        <Folder label="Open starts in" value={v.start_folder} placeholder="Last folder used"
          onChange={(start_folder) => change({ start_folder })} />
      </Line>
      <Line label="Downloaded structures" tip="Those downloaded before stay where they are">
        <Folder label="Downloaded structures" value={v.structures_folder} placeholder="~/.si-viewer/structures"
          onChange={(structures_folder) => change({ structures_folder })} />
      </Line>
      <Line label="Ask before closing unsaved results" tip="Results that are in no saved analysis">
        <input type="checkbox" aria-label="Ask before closing unsaved results" checked={v.confirm_close}
          onChange={(e) => change({ confirm_close: e.target.checked })} />
      </Line>
    </>
  );
}

/** A folder's path, typed (empty: the default); the backend checks it. */
function Folder({ label, value, placeholder, onChange }: {
  label: string; value: string | null; placeholder: string; onChange: (path: string | null) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null); // while typing
  return (
    <input type="text" className="fb-path" aria-label={label} title={value ?? undefined} placeholder={placeholder}
      spellCheck={false} value={draft ?? value ?? ""} onChange={(e) => setDraft(e.target.value)}
      onBlur={() => {
        const path = draft?.trim() || null;
        if (draft !== null && path !== value) onChange(path);
        setDraft(null);
      }}
      onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()} />
  );
}

const KEY_FROM = { environment: "From MP_API_KEY", saved: "Key saved" };

export function Connections() {
  const [status, setStatus] = useState<MpStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const run = useCallback(async (call?: () => Promise<unknown>) => {
    setBusy(true);
    try {
      await call?.();
      setStatus(await api.mpStatus());
      useSettings.setState({ error: null });
    } catch (e) {
      useSettings.setState({ error: (e as Error).message });
    }
    setBusy(false);
  }, []);
  useEffect(() => void run(), [run]);
  if (!status) return null;
  return (
    <>
      <Line label="Materials Project" tip="For crystal structures">
        <span className="muted">{busy ? "Checking…" : status.key ? KEY_FROM[status.key] : "No key"}</span>
        {status.key === "saved" && (
          <button className="secondary" disabled={busy} onClick={() => void run(api.mpForgetKey)}>Forget key</button>
        )}
      </Line>
      {status.key === null && <MaterialsProjectKey busy={busy} onSave={(save) => void run(save)} />}
    </>
  );
}

const PLUGIN_STATUS = { active: "Active", failed: "Failed", incompatible: "Incompatible" };

export function Plugins() {
  const { plugins, settings } = usePlugins();
  if (!plugins.length) return <p className="muted small">No plugins installed</p>;
  return (
    <>
      {plugins.map((p) => (
        <div key={p.id} className="settings-plugin">
          <h3>{p.name} <span className="muted">{p.version}</span></h3>
          {p.status !== "active" && <p className="settings-warning">{PLUGIN_STATUS[p.status]}: {p.error}</p>}
          {settings.filter((s) => s.plugin === p.id).map((s, i) => <Fragment key={i}>{s.render()}</Fragment>)}
        </div>
      ))}
    </>
  );
}

export function About() {
  const info = useSettings((s) => s.info);
  const plugins = usePlugins((s) => s.plugins);
  const [copied, setCopied] = useState<string | null>(null);
  if (!info) return null;
  const s = info.system;
  const software: [string, string][] = [
    ...Object.entries(s.versions),
    ["python", s.python],
    ...plugins.map((p): [string, string] => [
      `${p.name} plugin`, `${p.version ?? ""}${p.status === "active" ? "" : ` ${PLUGIN_STATUS[p.status].toLowerCase()}`}`,
    ]),
    ["system", s.os],
  ];
  // Nothing of the user's: no paths, names or keys.
  const report = [
    ...software.map(([name, version]) => `${name} ${version}`),
    `${s.cpus} threads, ${about(s.memory.total)} memory, ${s.graphics?.name ?? "no NVIDIA card"}`,
    navigator.userAgent,
  ].join("\n");
  const copy = () => navigator.clipboard.writeText(report).then(() => setCopied("Copied"), () => setCopied("Could not copy"));
  return (
    <>
      <dl className="props">
        {software.map(([name, version]) => (
          <Fragment key={name}><dt>{name}</dt><dd>{version}</dd></Fragment>
        ))}
      </dl>
      <div className="rebin-actions">
        <span className="muted small" role="status">{copied}</span>
        <button className="secondary" onClick={() => void copy()}>Copy system information</button>
      </div>
    </>
  );
}
