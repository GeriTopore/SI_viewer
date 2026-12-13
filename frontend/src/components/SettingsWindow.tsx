import { useEffect, useLayoutEffect, useRef, type ComponentType } from "react";
import type { AppSettings } from "../api/client";
import { useSettings, type SettingsTab } from "../state/settings";
import { CONTRAST_CLIP, useUi } from "../state/ui";
import { CloseIcon } from "./Icons";
import { About, Connections, Display, Files, Performance, Plugins } from "./SettingsTabs";

const defaults = (...keys: (keyof AppSettings)[]) => () => void useSettings.getState().reset(keys);

const TABS: { id: SettingsTab; label: string; Body: ComponentType; reset?: () => void }[] = [
  {
    id: "performance", label: "Performance", Body: Performance,
    reset: defaults("memory_gb", "simulation_gb", "threads", "frame_cache_gb"),
  },
  {
    id: "display", label: "Display", Body: Display,
    reset: () => {
      const { setTheme, setAccent, setImageColormap, setContrastClip } = useUi.getState();
      setTheme("system");
      setAccent("blue");
      setImageColormap("gray");
      setContrastClip(CONTRAST_CLIP.initial);
    },
  },
  { id: "files", label: "Files", Body: Files, reset: defaults("start_folder", "structures_folder", "confirm_close") },
  { id: "connections", label: "Connections", Body: Connections },
  { id: "plugins", label: "Plugins", Body: Plugins },
  { id: "about", label: "About", Body: About },
];

/** Gear button in the top bar, and the window it opens. */
export function SettingsButton() {
  const { open, setOpen, load } = useSettings();
  useEffect(() => void load(), [load]); // used outside the window too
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
  const { error, tab } = useSettings();
  // A modal <dialog>: the browser keeps the keyboard focus in it, gives it
  // back on closing, and closes it with Escape.
  const dialog = useRef<HTMLDialogElement>(null);
  useLayoutEffect(() => {
    const el = dialog.current!;
    el.showModal();
    return () => el.close();
  }, []);
  const { Body, reset } = TABS.find((t) => t.id === tab)!;

  return (
    <dialog ref={dialog} className="modal-backdrop settings-dialog" aria-label="Settings" onCancel={onClose}
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal settings-window">
        <header>
          <h2>Settings</h2>
          <button className="icon-button" title="Close" aria-label="Close" onClick={onClose}><CloseIcon /></button>
        </header>
        <div className="panel-tabs" role="tablist">
          {TABS.map((t) => (
            <button key={t.id} role="tab" aria-selected={t.id === tab} className={t.id === tab ? "active" : undefined}
              onClick={() => useSettings.setState({ tab: t.id, error: null })}>
              {t.label}
            </button>
          ))}
        </div>
        {error && <div className="fb-error" role="alert">{error}</div>}
        <div className="settings-tab" role="tabpanel"><Body /></div>
        {reset && (
          <div className="rebin-actions">
            <button className="secondary" onClick={reset}>Reset to defaults</button>
          </div>
        )}
      </div>
    </dialog>
  );
}

const GearIcon = () => (
  <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round" aria-hidden>
    <path d="M6.9 1.5h2.2l.4 1.9 1.2.7 1.9-.6 1.1 1.9-1.5 1.3v1.4l1.5 1.3-1.1 1.9-1.9-.6-1.2.7-.4 1.9H6.9l-.4-1.9-1.2-.7-1.9.6-1.1-1.9 1.5-1.3V6.7L2.3 5.4l1.1-1.9 1.9.6 1.2-.7z" transform="translate(0 .6)" />
    <circle cx="8" cy="8" r="2" />
  </svg>
);
