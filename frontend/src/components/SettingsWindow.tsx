import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { GB, gb, useSettings } from "../state/settings";
import { CloseIcon } from "./Icons";

// What a simulation uses while it runs, as a multiple of its result (measured
// on a wavefunction with frozen phonons: 4.8 GB for 2.25 GB).
const RUN_MEMORY = 2;

type Info = NonNullable<ReturnType<typeof useSettings.getState>["info"]>;

/** What the computer has, rounded: whole GB from 10 up, else one decimal. */
const about = (bytes: number) => `${+(bytes / GB).toFixed(bytes >= 9.95 * GB ? 0 : 1)} GB`;

/** Gear button in the top bar, and the window it opens. */
export function SettingsButton() {
  const { open, setOpen, load } = useSettings();
  useEffect(() => void load(), [load]); // the plugins' limits
  return (
    <>
      <button className="theme-toggle" onClick={() => setOpen(true)} title="Settings" aria-label="Settings">
        <GearIcon />
      </button>
      {open && <SettingsWindow onClose={() => setOpen(false)} />}
    </>
  );
}

function SettingsWindow({ onClose }: { onClose: () => void }) {
  const { info, error, resultSize, change, reset } = useSettings();
  // A modal <dialog>: the browser keeps the keyboard focus in it, gives it
  // back on closing, and closes it with Escape.
  const dialog = useRef<HTMLDialogElement>(null);
  useLayoutEffect(() => {
    const el = dialog.current!;
    el.showModal();
    return () => el.close();
  }, []);

  return (
    <dialog ref={dialog} className="modal-backdrop settings-dialog" aria-label="Settings" onCancel={onClose}
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal settings-window">
        <header>
          <h2>Settings</h2>
          <button className="icon-button" title="Close" aria-label="Close" onClick={onClose}><CloseIcon /></button>
        </header>
        {error && <div className="fb-error" role="alert">{error}</div>}
        {info && <Performance info={info} resultSize={resultSize} change={change} />}
        <div className="rebin-actions">
          <button className="secondary" onClick={() => void reset()} disabled={!info}>Reset to defaults</button>
        </div>
      </div>
    </dialog>
  );
}

function Performance({ info: { values: v, system: s }, resultSize, change }: {
  info: Info;
  resultSize: number | null;
  change: ReturnType<typeof useSettings.getState>["change"];
}) {
  const total = Math.max(1, Math.round(s.memory.total / GB));
  const tooLarge = resultSize !== null && resultSize > v.simulation_gb * GB;
  return (
    <section>
      <h3>Performance</h3>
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
    </section>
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
  label: string; tip: string; note?: React.ReactNode; value: number; unit?: string; whole?: boolean;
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

const GearIcon = () => (
  <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round" aria-hidden>
    <path d="M6.9 1.5h2.2l.4 1.9 1.2.7 1.9-.6 1.1 1.9-1.5 1.3v1.4l1.5 1.3-1.1 1.9-1.9-.6-1.2.7-.4 1.9H6.9l-.4-1.9-1.2-.7-1.9.6-1.1-1.9 1.5-1.3V6.7L2.3 5.4l1.1-1.9 1.9.6 1.2-.7z" transform="translate(0 .6)" />
    <circle cx="8" cy="8" r="2" />
  </svg>
);
