import { useEffect, useRef, useState, type FormEvent } from "react";
import { api, ApiError, type MpMaterial, type MpStatus } from "../api/client";
import { CloseIcon } from "./Icons";

const hull = (e: number | null) => (e === null ? "–" : e < 0.0005 ? "Stable" : e.toFixed(3));

/** The user's API key, typed in. ``onSave`` is given what sends it to the
 * backend: it is read from the form once, never kept in the app's state. */
export function MaterialsProjectKey({ busy, onSave }: { busy: boolean; onSave: (save: () => Promise<void>) => void }) {
  const submit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const form = e.currentTarget;
    const key = String(new FormData(form).get("key") ?? "");
    if (!key.trim()) return;
    onSave(async () => {
      await api.mpSaveKey(key);
      form.reset();
    });
  };
  return (
    <form className="mp-key" onSubmit={submit}>
      <label htmlFor="mp-key">API key</label>
      <input id="mp-key" name="key" type="password" className="fb-path" autoComplete="off" spellCheck={false} />
      <button className="secondary" type="submit" disabled={busy}>
        Save key
      </button>
      <a className="small" href="https://next-gen.materialsproject.org/api" target="_blank" rel="noreferrer">
        Get a key
      </a>
    </form>
  );
}

/** Search of the Materials Project, in the file browser's place: the chosen
 * structure is downloaded as a .cif on the backend's disk, and its path given
 * to ``onPick``. Without a search: the structures downloaded before. */
export function MaterialsProjectSearch({ onPick, onBack, onClose }: {
  onPick: (path: string) => void;
  onBack: () => void;
  onClose: () => void;
}) {
  const [status, setStatus] = useState<MpStatus | null>(null);
  const [askKey, setAskKey] = useState(false);
  const [text, setText] = useState("");
  const [found, setFound] = useState<{ results: MpMaterial[]; total: number } | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const closed = useRef(false);

  /** Run ``call``, showing what goes wrong; a key that is missing or rejected is asked for. */
  const run = async (label: string, call: () => Promise<void>) => {
    setBusy(label);
    setError(null);
    try {
      await call();
    } catch (e) {
      if (closed.current) return;
      setError((e as Error).message);
      if (e instanceof ApiError && e.status === 409 && status?.key !== "environment") setAskKey(true);
    }
    if (!closed.current) setBusy(null);
  };

  const refresh = async () => {
    const s = await api.mpStatus();
    if (closed.current) return;
    setStatus(s);
    setAskKey(s.key === null);
  };

  useEffect(() => {
    closed.current = false;
    void run("Loading…", refresh);
    return () => {
      closed.current = true;
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const search = (e: FormEvent) => {
    e.preventDefault();
    setSelected(null);
    if (!text.trim()) {
      setFound(null);
      return;
    }
    void run("Searching…", async () => {
      const r = await api.mpSearch(text);
      if (!closed.current) setFound(r);
    });
  };

  const downloaded = new Map((status?.downloaded ?? []).map((d) => [d.material_id, d.path]));
  const rows: Partial<MpMaterial>[] = found ? found.results : (status?.downloaded ?? []);

  const open = (id: string | null) => {
    if (!id || busy) return;
    const path = downloaded.get(id);
    if (path) return onPick(path);
    void run("Downloading…", async () => {
      const r = await api.mpDownload(id);
      if (!closed.current) onPick(r.path);
    });
  };

  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal file-browser" role="dialog" aria-label="Materials Project">
        <header className="fb-header">
          <form className="mp-form" onSubmit={search}>
            <input
              className="fb-path"
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="SrTiO3, Sr-Ti-O or mp-149"
              title="Formula, elements or Materials Project ID"
              aria-label="Formula, elements or Materials Project ID"
              spellCheck={false}
              autoFocus
            />
            <button className="primary" type="submit" disabled={!!busy || askKey}>
              Search
            </button>
          </form>
          <button className="icon-button" title="Close" onClick={onClose}>
            <CloseIcon />
          </button>
        </header>

        {error && <div className="fb-error" role="alert">{error}</div>}

        {askKey && (
          <MaterialsProjectKey
            busy={!!busy}
            onSave={(save) =>
              void run("Checking…", async () => {
                await save();
                await refresh();
              })
            }
          />
        )}

        <div className="mp-results">
          {rows.length > 0 ? (
            <table className="mp-table">
              <thead>
                <tr>
                  <th>{found ? "Formula" : "Downloaded"}</th>
                  <th>Space group</th>
                  {found && <th title="In the primitive cell">Atoms</th>}
                  {found && <th title="Energy above the hull (eV/atom)">Above hull</th>}
                  <th>ID</th>
                  {found && <th />}
                </tr>
              </thead>
              <tbody>
                {rows.map((m) => (
                  <tr
                    key={m.material_id}
                    className={selected === m.material_id ? "selected" : undefined}
                    tabIndex={0}
                    aria-selected={selected === m.material_id}
                    onClick={() => setSelected(m.material_id!)}
                    onDoubleClick={() => open(m.material_id!)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") open(m.material_id!);
                      else if (e.key === " ") {
                        e.preventDefault();
                        setSelected(m.material_id!);
                      }
                    }}
                  >
                    <td>{m.formula}</td>
                    <td>{m.spacegroup ? `${m.spacegroup.symbol} (${m.spacegroup.number})` : "–"}</td>
                    {found && <td>{m.atoms ?? "–"}</td>}
                    {found && <td>{hull(m.energy_above_hull ?? null)}</td>}
                    <td className="muted">{m.material_id}</td>
                    {found && (
                      <td className="muted">
                        {[m.theoretical && "Theoretical", downloaded.has(m.material_id!) && "Downloaded"].filter(Boolean).join(", ")}
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            !busy && <p className="muted fb-empty">{found ? "Nothing found" : "No downloaded structures"}</p>
          )}
        </div>

        <footer className="fb-footer">
          <span className="muted small">
            {found && found.total > found.results.length && `${found.results.length} of ${found.total} · `}
            Calculated cells: typically 1–3% too large
          </span>
          <div className="fb-actions">
            {status?.key === "saved" && !askKey && (
              <button className="link-button" disabled={!!busy} onClick={() => void run("Forgetting…", async () => {
                await api.mpForgetKey();
                await refresh();
              })}>
                Forget key
              </button>
            )}
            <button className="secondary" onClick={onBack}>
              Files
            </button>
            <button className="primary" disabled={!selected || !!busy} onClick={() => open(selected)}>
              {busy ?? "Open"}
            </button>
          </div>
        </footer>
      </div>
    </div>
  );
}
