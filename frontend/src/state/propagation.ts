import type { DatasetSummary, FileSummary, JobSummary } from "../api/client";
import { useDatasets } from "./datasets";
import { useLayers } from "./layers";
import { runJob } from "./strain";

/** Where changes can be propagated, and what each would redo (by id). */
export interface Propagation {
  /** Datasets whose change hasn't been propagated: the ones with the triangle. */
  roots: Set<string>;
  /** Each root's datasets to redo: its out-of-date ones and all made from them. */
  affected: Map<string, Set<string>>;
  /** Every dataset some root would redo (shown as out of date). */
  outOfDate: Set<string>;
}

/** Out of date (the backend says, or its source's revision moved on since). */
const isStale = (d: DatasetSummary, byId: Map<string, DatasetSummary>) => {
  if (d.stale) return true;
  const src = d.made_from ? byId.get(d.made_from.id) : undefined;
  return !!src && src.revision !== d.made_from!.rev;
};

/** The propagations of ``all`` (as ``Session.propagation`` lists them). */
export function propagationOf(all: DatasetSummary[]): Propagation {
  const byId = new Map(all.map((d) => [d.id, d]));
  const children = new Map<string, DatasetSummary[]>();
  for (const d of all) {
    if (d.made_from && byId.has(d.made_from.id)) {
      const list = children.get(d.made_from.id) ?? [];
      list.push(d);
      children.set(d.made_from.id, list);
    }
  }
  const stale = all.filter((d) => isStale(d, byId));
  const staleIds = new Set(stale.map((d) => d.id));
  const roots = new Set(stale.map((d) => d.made_from!.id).filter((id) => !staleIds.has(id)));
  const affected = new Map<string, Set<string>>();
  const outOfDate = new Set<string>();
  for (const root of roots) {
    const seen = new Set<string>();
    const queue = (children.get(root) ?? []).filter((d) => staleIds.has(d.id));
    while (queue.length) {
      const d = queue.shift()!;
      if (seen.has(d.id)) continue;
      seen.add(d.id);
      outOfDate.add(d.id);
      queue.push(...(children.get(d.id) ?? []));
    }
    affected.set(root, seen);
  }
  return { roots, affected, outOfDate };
}

/** Every dataset made (directly or not) from one of ``ids``. */
export function madeFrom(all: DatasetSummary[], ids: Iterable<string>): Set<string> {
  const out = new Set<string>();
  let front = new Set(ids);
  while (front.size) {
    const next = new Set<string>();
    for (const d of all) {
      if (d.made_from && front.has(d.made_from.id) && !out.has(d.id)) {
        out.add(d.id);
        next.add(d.id);
      }
    }
    front = next;
  }
  return out;
}

/** Propagate ``d``'s change (a job, followed in the Jobs flap), with
 * ``params`` ({dataset id: {name: value}}) instead of the suggested settings,
 * leaving out ``skip`` (and what is made from them: left out of date);
 * ``setJob`` at each step. */
export async function propagate(
  d: DatasetSummary,
  params: Record<string, Record<string, number | string | null>> = {},
  skip: string[] = [],
  setJob: (job: JobSummary) => void = () => undefined,
) {
  const job = await runJob(`/api/datasets/${d.id}/propagate`, { params, skip }, setJob);
  if (job.status !== "done" || !job.result) {
    if (job.status === "failed") throw new Error(job.error ?? "Propagation failed");
    return;
  }
  const result = job.result as unknown as { file: FileSummary; failed: { title: string; reason: string }[] };
  useDatasets.getState().replaceFile(result.file);
  if (result.failed.length) {
    useLayers.getState().notify(`Not redone: ${result.failed.map((f) => `${f.title} (${f.reason})`).join("; ")}`);
  }
}

/** An estimated duration: "< 1 s", "≈ 12 s", "≈ 3 min". */
export function durationLabel(seconds: number): string {
  if (seconds < 1) return "< 1 s";
  if (seconds < 90) return `≈ ${Math.round(seconds)} s`;
  return `≈ ${Math.round(seconds / 60)} min`;
}
