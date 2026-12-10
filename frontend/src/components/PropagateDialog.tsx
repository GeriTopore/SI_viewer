import { Fragment, useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { api, type DatasetSummary, type PropagationParam, type PropagationStep } from "../api/client";
import { useLayers } from "../state/layers";
import { durationLabel, propagate } from "../state/propagation";

type Values = Record<string, Record<string, number | string | null>>;

/** Confirm propagating ``d``'s change: what is redone, in order, how long it
 * should take, and the settings the new grid changes (current → new,
 * editable). Propagating runs as a job (the Jobs flap). */
export function PropagateDialog({
  d,
  onClose,
  onSkip,
}: {
  d: DatasetSummary;
  onClose: () => void;
  /** The steps left out (with what is made from them). */
  onSkip?: (ids: Set<string>) => void;
}) {
  const [plan, setPlan] = useState<{ steps: PropagationStep[]; seconds: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  // The new settings, as suggested until edited.
  const [values, setValues] = useState<Values>({});
  // Unticked: not redone, nor anything under it.
  const [skipped, setSkipped] = useState<Set<string>>(new Set());
  useEffect(() => onSkip?.(skipped), [skipped, onSkip]);

  useEffect(() => {
    let live = true;
    api.propagation(d.id).then(
      (p) => {
        if (!live) return;
        setPlan(p);
        setValues(Object.fromEntries(p.steps.map((s) => [s.id, Object.fromEntries(s.params.map((x) => [x.name, x.new]))])));
      },
      (e) => live && setError((e as Error).message),
    );
    return () => {
      live = false;
    };
  }, [d.id]);
  // While it is open the rest of the app is blurred, the Datasets pane (its
  // path drawn red) left clear above it.
  useEffect(() => {
    document.body.classList.add("propagating");
    return () => document.body.classList.remove("propagating");
  }, []);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const setValue = (step: string, p: PropagationParam, raw: string) => {
    const n = Number(raw);
    const v = raw.trim() === "" || !Number.isFinite(n) ? p.new : p.integer ? Math.round(n) : n;
    setValues((cur) => ({ ...cur, [step]: { ...cur[step], [p.name]: v } }));
  };
  const run = () => {
    onClose();
    propagate(d, values, [...skipped].filter((id) => !held.has(id))).catch((e) => useLayers.getState().notify(`Propagation failed: ${(e as Error).message}`));
  };
  // Under an unticked step (steps come after their source): left out of date too.
  const held = new Set<string>();
  for (const s of plan?.steps ?? []) if (skipped.has(s.source) || held.has(s.source)) held.add(s.id);
  const left = (s: PropagationStep) => !!s.reason || skipped.has(s.id) || held.has(s.id);
  const redone = plan?.steps.filter((s) => !left(s)) ?? [];
  const toggle = (id: string) =>
    setSkipped((cur) => {
      const next = new Set(cur);
      if (!next.delete(id)) next.add(id);
      return next;
    });
  // Nested as made: each step under the step it is made from.
  const nested: { s: PropagationStep; depth: number }[] = [];
  if (plan) {
    const ids = new Set(plan.steps.map((s) => s.id));
    const under = new Map<string, PropagationStep[]>();
    for (const s of plan.steps) {
      const key = ids.has(s.source) ? s.source : "";
      under.set(key, [...(under.get(key) ?? []), s]);
    }
    const walk = (key: string, depth: number) => {
      for (const s of under.get(key) ?? []) {
        nested.push({ s, depth });
        walk(s.id, depth + 1);
      }
    };
    walk("", 0);
  }
  const show = (v: number | string | null) => (typeof v === "number" ? String(+v.toFixed(4)) : v ?? "—");

  return createPortal(
    <div className="modal-backdrop propagate-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal rebin-dialog propagate-dialog" role="dialog" aria-label={`Propagate ${d.title}`}>
        <h2>Propagate</h2>
        <p className="muted small rebin-subtitle">{d.title}</p>
        {plan && (
          <table className="rebin-table propagate-table">
            <tbody>
              {nested.map(({ s, depth }) => (
                <Fragment key={s.id}>
                  <tr
                    className={left(s) ? "propagate-skipped" : undefined}
                    title={s.reason ?? (held.has(s.id) ? `${s.source_title} isn't redone` : `From ${s.source_title}`)}
                  >
                    <td className="propagate-tick">
                      <input
                        type="checkbox"
                        checked={!left(s)}
                        disabled={!!s.reason || held.has(s.id)}
                        onChange={() => toggle(s.id)}
                        aria-label={`Redo ${s.process}: ${s.title}`}
                      />
                    </td>
                    <td className="propagate-process" style={{ paddingLeft: 4 + depth * 16 }}>
                      {depth > 0 && <span className="propagate-branch">↳</span>}
                      {s.process}
                    </td>
                    <td className="propagate-target">{s.title}</td>
                    <td className="num">{left(s) ? "not redone" : durationLabel(s.seconds)}</td>
                  </tr>
                  {!left(s) && s.params.length > 0 && (
                    <tr className="propagate-params-row">
                      <td />
                      <td colSpan={3} style={{ paddingLeft: 4 + depth * 16 }}>
                        <table className="propagate-params">
                          <thead>
                            <tr>
                              <th />
                              <th className="num">Current</th>
                              <th className="num">New</th>
                            </tr>
                          </thead>
                          <tbody>
                            {s.params.map((p) => (
                              <tr key={p.name} className={p.check ? "propagate-check" : undefined} title={p.rule ?? "Check this setting"}>
                                <td>
                                  {p.label}
                                  {p.unit && <span className="muted"> ({p.unit})</span>}
                                </td>
                                <td className="num">{show(p.current)}</td>
                                <td className="num">
                                  {typeof p.new === "number" ? (
                                    <input
                                      type="number"
                                      className="cell-input"
                                      step={p.integer ? 1 : "any"}
                                      defaultValue={show(p.new)}
                                      onChange={(e) => setValue(s.id, p, e.target.value)}
                                      aria-label={`${p.label}, new`}
                                    />
                                  ) : (
                                    show(p.new)
                                  )}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </td>
                    </tr>
                  )}
                </Fragment>
              ))}
            </tbody>
            <tfoot>
              <tr>
                <td />
                <td colSpan={2}>Total</td>
                <td className="num">{durationLabel(redone.reduce((t, s) => t + s.seconds, 0))}</td>
              </tr>
            </tfoot>
          </table>
        )}
        {!plan && !error && <p className="muted small">…</p>}
        {error && <p className="field-error">{error}</p>}
        <div className="rebin-actions">
          <button className="secondary" onClick={onClose}>
            Cancel
          </button>
          <button className="primary" onClick={run} disabled={!redone.length}>
            Propagate
          </button>
        </div>
      </div>
    </div>,
    document.body,
  );
}
