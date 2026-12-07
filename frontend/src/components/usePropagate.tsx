import { useState } from "react";
import type { DatasetSummary } from "../api/client";
import { madeFrom, propagationOf } from "../state/propagation";
import { PropagateDialog } from "./PropagateDialog";

/** Propagating changes in a view of the datasets (the Datasets pane, its
 * focus view): the triangles, the path drawn red while one is hovered or its
 * dialog is open (its ticked steps), and the dialog. */
export function usePropagate(all: DatasetSummary[]) {
  const [hoverRoot, setHoverRoot] = useState<string | null>(null);
  const [propagating, setPropagating] = useState<DatasetSummary | null>(null);
  // The dialog's unticked steps: they and what is made from them aren't drawn red.
  const [skipped, setSkipped] = useState<Set<string>>(new Set());
  const prop = propagationOf(all);
  const shownRoot = propagating?.id ?? hoverRoot;
  const affected = shownRoot ? prop.affected.get(shownRoot) : undefined;
  const below = propagating && skipped.size ? new Set([...skipped, ...madeFrom(all, skipped)]) : undefined;
  /** What would be redone now (drawn red), if anything. */
  const downstream = affected && below ? new Set([...affected].filter((id) => !below.has(id))) : affected;

  const button = (d: DatasetSummary) =>
    prop.roots.has(d.id) ? (
      <button
        className="propagate-button"
        title="Propagate the change"
        aria-label={`Propagate the change of ${d.title}`}
        onClick={(e) => {
          e.stopPropagation();
          setHoverRoot(null);
          setPropagating(d);
        }}
        onDoubleClick={(e) => e.stopPropagation()}
        onMouseEnter={() => setHoverRoot(d.id)}
        onMouseLeave={() => setHoverRoot(null)}
        onFocus={() => setHoverRoot(d.id)}
        onBlur={() => setHoverRoot(null)}
        onKeyDown={(e) => e.stopPropagation()}
      >
        <PropagateIcon />
      </button>
    ) : null;
  const dialog = propagating ? (
    <PropagateDialog d={propagating} onClose={() => setPropagating(null)} onSkip={setSkipped} />
  ) : null;
  return { prop, downstream, button, dialog };
}

/** A yellow triangle with a right-angled arrow: a change that can be propagated downstream. */
export function PropagateIcon() {
  return (
    // The arrow (↳) is centred on the triangle's centroid (9, 11.3).
    <svg viewBox="0 0 18 18" width="18" height="18" aria-hidden fill="none" strokeLinecap="round" strokeLinejoin="round">
      <path className="propagate-triangle" d="M9 2 16.8 15.6H1.2Z" strokeWidth="1.5" />
      <path className="propagate-arrow" d="M6.9 8.4V12.6H11.6M10 11 11.6 12.6 10 14.2" strokeWidth="1.5" />
    </svg>
  );
}
