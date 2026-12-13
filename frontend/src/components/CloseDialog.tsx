import { useEffect } from "react";
import { create } from "zustand";
import { api } from "../api/client";
import { useDatasets } from "../state/datasets";
import { useSettings } from "../state/settings";

interface Closing {
  ids: string[];
  name: string;
  lost: string[];
}
const useClosing = create<{ closing: Closing | null }>(() => ({ closing: null }));

const SHOWN = 8;

const closeFiles = async (ids: string[]) => {
  for (const id of ids) await useDatasets.getState().closeFile(id);
};

/** Close files (``name``: theirs, or their experiment's): at once, or after
 * confirming when results in no saved analysis would be lost. */
export async function askClose(ids: string[], name: string) {
  if (useSettings.getState().info?.values.confirm_close !== false) {
    try {
      const lost = (await Promise.all(ids.map(api.unsaved))).flat();
      if (lost.length) return useClosing.setState({ closing: { ids, name, lost } });
    } catch (e) {
      useDatasets.setState({ errors: [(e as Error).message] });
      return;
    }
  }
  await closeFiles(ids);
}

/** Confirms closing files together with their unsaved results. */
export function CloseDialog() {
  const closing = useClosing((s) => s.closing);
  const cancel = () => useClosing.setState({ closing: null });
  useEffect(() => {
    if (!closing) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && cancel();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [closing]);
  if (!closing) return null;
  const { ids, name, lost } = closing;
  const confirm = () => {
    cancel();
    void closeFiles(ids);
  };
  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && cancel()}>
      <div className="modal confirm-dialog" role="alertdialog" aria-label={`Close ${name}`}>
        <h2>Close {name}?</h2>
        <div className="rebin-warning" role="note">
          {lost.length > 1 ? `${lost.length} results are not saved:` : "This result is not saved:"}
          <ul>
            {lost.slice(0, SHOWN).map((title, i) => (
              <li key={i}>{title}</li>
            ))}
            {lost.length > SHOWN && <li>and {lost.length - SHOWN} more</li>}
          </ul>
        </div>
        <div className="rebin-actions">
          <button className="secondary" onClick={cancel} autoFocus>
            Cancel
          </button>
          <button className="primary danger" onClick={confirm}>
            Close without saving
          </button>
        </div>
      </div>
    </div>
  );
}
