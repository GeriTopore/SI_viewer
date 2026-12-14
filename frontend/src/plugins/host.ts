import React, { useEffect, useMemo, type ReactNode } from "react";
import { create } from "zustand";
import { api, followJob, request, type DatasetSummary, type FileSummary, type JobSummary } from "../api/client";
import type { PaneTab } from "../components/BottomPane";
import { allDatasets, objectLabels, useDatasets, useUnlisted } from "../state/datasets";
import { logShown, useDisplay } from "../state/display";
import { useLayers } from "../state/layers";
import { GB, gb, useSettings } from "../state/settings";
import { useUi, type BottomTab, type BrowserPick } from "../state/ui";
import { useViewRects, type PluginViewRect, type ViewRect } from "./viewRects";
import { useImagePreviews, type ImagePreview } from "./imagePreviews";
import { ContextMenu, type MenuItem } from "../components/ContextMenu";
import { pluginIcons } from "../components/ProcessIcons";
import { openProcess } from "../components/ProcessLink";

/** A process a plugin adds to the Process tab. */
export interface PluginProcess {
  id: string;
  title: string;
  tip: string;
  section?: string;
  summary?: string | null;
  /** Its tile's picture: SVG content in a 48 × 48 box, stroked in the text
   * colour (``var(--accent)`` for what it makes), as the core's processes. */
  icon?: () => ReactNode;
  applies: (d: DatasetSummary) => boolean;
  render: (d: DatasetSummary) => ReactNode;
}

/** A tab a plugin adds to the pane under the image. */
export interface PluginBottomTab {
  id: string;
  label: string;
  applies: (d: DatasetSummary) => boolean;
  render: (d: DatasetSummary) => ReactNode;
}

/** Controls a plugin adds to a bar under the viewer (where a stack's slider
 * and projections are) while the dataset focused in it is one they apply to. */
export interface PluginViewerControl {
  id: string;
  applies: (d: DatasetSummary) => boolean;
  render: (d: DatasetSummary) => ReactNode;
}

/** A button a plugin adds to the top bar. */
export interface PluginCommand {
  id: string;
  label: string;
  title?: string;
  run: () => Promise<void> | void;
}

/** What the Process tab shows for a plugin's project with nothing selected. */
export interface PluginProjectPanel {
  type: string;
  render: (file: FileSummary) => ReactNode;
}

/** How the middle column shows a plugin's tree item: one tab. */
export interface PluginItemView {
  item: string;
  label: string;
  render: (d: DatasetSummary) => ReactNode;
}

export interface PluginInfo {
  id: string;
  name: string;
  version: string | null;
  status: "active" | "failed" | "incompatible";
  error: string | null;
  frontend: string | null;
}

/** A section of the Info tab for some datasets, after the dataset's own rows. */
export interface PluginInfoSection {
  id: string;
  applies: (d: DatasetSummary) => boolean;
  render: (d: DatasetSummary) => ReactNode;
  /** What the section is about (default ``d.id``): kept open while another dataset of it is in view (a CTF's PSF). */
  key?: (d: DatasetSummary) => string;
}

/** What a plugin's ``activate(host)`` is given. */
export interface PluginHost {
  /** The app's React: a plugin must not bundle its own. */
  React: typeof React;
  /** The app's menu at (x, y): ``{x, y, items: [{label, title?, onSelect?, disabled?}], onClose}``. */
  ContextMenu: typeof ContextMenu;
  addProcess: (process: PluginProcess) => void;
  addBottomTab: (tab: PluginBottomTab) => void;
  addViewerControl: (control: PluginViewerControl) => void;
  addCommand: (command: PluginCommand) => void;
  addProjectPanel: (panel: PluginProjectPanel) => void;
  addItemView: (view: PluginItemView) => void;
  /** Shown under the plugin's name in the Settings window. */
  addSettings: (render: () => ReactNode) => void;
  addInfoSection: (section: PluginInfoSection) => void;
  /** Entries for the right-click menu of a dataset's row ([] for none), before the app's. */
  addDatasetMenu: (items: (d: DatasetSummary) => MenuItem[]) => void;
  /** Show a short message. */
  notify: (message: string) => void;
  /** Keep the datasets ``test`` picks out of the dataset pane (shown through another, e.g. a CTF's PSF). */
  addUnlisted: (test: (d: DatasetSummary) => boolean) => void;
  /** List this plugin's datasets with ``label`` each as an object of its own
   * in the Datasets pane (with its badge), never grouped by type. */
  addObjectLabel: (label: string) => void;
  /** Ask for a file or a new folder in the file browser (null: cancelled). */
  pickPath: (pick: Omit<BrowserPick, "resolve">) => Promise<string | null>;
  /** Show ``file`` (added if new) and, if given, one of its datasets. */
  showFile: (file: FileSummary, datasetId?: string, tab?: "process" | "info") => void;
  /** Show these datasets together in the viewer (images of different
   * sizes side by side), the first focused. */
  showDatasets: (ids: string[]) => void;
  /** The datasets the viewer shows. */
  useSelection: () => string[];
  /** Take a file's new summary (e.g. after a plugin changed it), changing nothing shown. */
  updateFile: (file: FileSummary) => void;
  request: typeof request;
  /** POST ``body`` to a route that starts a job, and follow it to its end. */
  runJob: (path: string, body: unknown, onUpdate?: (job: JobSummary) => void) => Promise<JobSummary>;
  /** Follow a job already started (for example, after a page reload). */
  followJob: (job: JobSummary, onUpdate?: (job: JobSummary) => void) => Promise<JobSummary>;
  cancelJob: (id: string) => Promise<JobSummary>;
  /** A rectangle drawn on the views of some datasets (while one of the
   * plugin's processes is shown), moved and resized there. */
  addViewRect: (rect: PluginViewRect) => void;
  /** A rectangle's value (data pixels of its view), or null: not drawn. */
  useViewRect: (key: string) => ViewRect | null;
  getViewRect: (key: string) => ViewRect | null;
  setViewRect: (key: string, rect: ViewRect | null) => void;
  /** Place point ``key`` (a ``point`` view rect) by clicks on its view; null: stop. */
  pickViewPoint: (key: string | null) => void;
  /** The point being placed by clicks (a hook), or null. */
  useViewPick: () => string | null;
  /** Show ``preview`` in place of the image dataset ``id`` in the viewer
   * (or beside it, ``compare``); null: the image again. */
  setImagePreview: (id: string, preview: ImagePreview | null) => void;
  /** The frame the viewer shows of stack ``id`` (a hook; 0 before it is shown):
   * a stack's preview is of that frame. */
  useShownFrame: (id: string) => number;
  /** Show frame ``index`` of stack ``id`` in its viewer. */
  showFrame: (id: string, index: number) => void;
  /** Open process ``id`` (the core's, e.g. "dpc", or a plugin's full id) in the Process tab. */
  openProcess: (id: string) => void;
  /** A dataset by id (a hook; undefined if not open). */
  useDataset: (id: string | undefined) => DatasetSummary | undefined;
  /** Whether image or stack ``d`` is shown as log10 (a hook): as switched,
   * else its ``plugin.log``. */
  useImageLog: (d: DatasetSummary) => boolean;
  /** Show ``id`` as log10 or linear; its contrast is redone. */
  setImageLog: (id: string, log: boolean) => void;
  /** The threads to compute with, and whether a simulation's result of ``bytes``
   * (null: not known) is ``tooLarge`` for the Settings window, which shows its
   * size; ``note(what)``: the warning, with a button that opens the window. */
  useResources: (bytes: number | null) => { threads: number; tooLarge: boolean; note: (what: string) => ReactNode };
}

function useResources(bytes: number | null) {
  const values = useSettings((s) => s.info?.values);
  useEffect(() => {
    useSettings.setState({ resultSize: bytes });
    return () => useSettings.setState({ resultSize: null });
  }, [bytes]);
  const limit = (values?.simulation_gb ?? 2) * GB;
  return {
    threads: values?.threads ?? Math.max(1, (navigator.hardwareConcurrency || 4) - 2),
    tooLarge: bytes !== null && bytes > limit,
    note: (what: string) => React.createElement("p", { className: "model-warning small" },
      `${gb(bytes ?? 0)} of ${what}; limit ${gb(limit)} `,
      React.createElement("button", { className: "link-button process-link", onClick: () => useSettings.getState().setOpen(true, "performance") }, "Change…")),
  };
}

interface PluginsState {
  plugins: PluginInfo[];
  processes: PluginProcess[];
  bottomTabs: PluginBottomTab[];
  viewerControls: PluginViewerControl[];
  commands: PluginCommand[];
  projectPanels: (PluginProjectPanel & { plugin: string })[];
  itemViews: (PluginItemView & { plugin: string })[];
  viewRects: PluginViewRect[];
  settings: { plugin: string; render: () => ReactNode }[];
  infoSections: PluginInfoSection[];
  datasetMenus: ((d: DatasetSummary) => MenuItem[])[];
}

export const usePlugins = create<PluginsState>(() => ({
  plugins: [], processes: [], bottomTabs: [], viewerControls: [], commands: [], projectPanels: [], itemViews: [], viewRects: [], settings: [],
  infoSections: [], datasetMenus: [],
}));

const pickPath = (pick: Omit<BrowserPick, "resolve">) =>
  new Promise<string | null>((resolve) => {
    useUi.setState({ browserOpen: true, browserMode: "pick", browserPick: { ...pick, resolve } });
  });

function showFile(file: FileSummary, datasetId?: string, tab: "process" | "info" = "process") {
  const store = useDatasets.getState();
  const known = store.files.some((f) => f.id === file.id);
  store.adoptFiles(known ? store.files.map((f) => (f.id === file.id ? file : f)) : [...store.files, file]);
  useDatasets.getState().enterWorkspace(file.id);
  const d = datasetId ? file.datasets.find((x) => x.id === datasetId) : undefined;
  if (d) useDatasets.getState().showOnly(d);
  useUi.getState().setRightTab(tab);
}

function showDatasets(ids: string[]) {
  const store = useDatasets.getState();
  const all = allDatasets(store.files);
  const shown = ids.map((id) => all.find((d) => d.id === id)).filter((d): d is DatasetSummary => !!d);
  if (!shown.length) return;
  store.showOnly(shown[0]);
  for (const d of shown.slice(1)) useDatasets.getState().addToSelection(d);
  useDatasets.getState().setFocus(shown[0].id);
}

/** Run a plugin's command; what goes wrong is shown as a message. */
export async function runCommand(command: PluginCommand) {
  try {
    await command.run();
  } catch (e) {
    useLayers.getState().notify(`${command.label.replace(/…$/, "")}: ${(e as Error).message}`);
  }
}

async function runJob(path: string, body: unknown, onUpdate?: (job: JobSummary) => void) {
  const job = await request<JobSummary>(path, { method: "POST", body: JSON.stringify(body) });
  if (job.file) useDatasets.getState().replaceFile(job.file);
  return followPluginJob(job, onUpdate);
}

/** Follow a job to its end; a result naming a file updates that file. */
async function followPluginJob(started: JobSummary, onUpdate?: (job: JobSummary) => void) {
  const job = await followJob(started, onUpdate, 200);
  const file = (job.result as { file?: FileSummary } | null | undefined)?.file;
  if (file) useDatasets.getState().replaceFile(file);
  return job;
}

/** Loads each active plugin's frontend. One that fails adds nothing. */
export async function loadPlugins() {
  let plugins: PluginInfo[];
  try {
    plugins = await request<PluginInfo[]>("/api/plugins");
  } catch (e) {
    console.error("Could not list the plugins", e);
    return;
  }
  usePlugins.setState({ plugins });
  for (const plugin of plugins) {
    if (plugin.status !== "active" || !plugin.frontend) continue;
    const processes: PluginProcess[] = [];
    const bottomTabs: PluginBottomTab[] = [];
    const viewerControls: PluginViewerControl[] = [];
    const commands: PluginCommand[] = [];
    const projectPanels: PluginsState["projectPanels"] = [];
    const itemViews: PluginsState["itemViews"] = [];
    const infoSections: PluginInfoSection[] = [];
    const datasetMenus: PluginsState["datasetMenus"] = [];
    const viewRects: PluginViewRect[] = [];
    const settings: PluginsState["settings"] = [];
    try {
      const module = await import(/* @vite-ignore */ plugin.frontend);
      await module.activate({
        React,
        ContextMenu,
        addProcess: (p: PluginProcess) => {
          const id = `plugin:${plugin.id}:${p.id}`;
          if (p.icon) pluginIcons.set(id, p.icon);
          processes.push({ ...p, id });
        },
        addBottomTab: (t: PluginBottomTab) => bottomTabs.push({ ...t, id: `plugin:${plugin.id}:${t.id}` }),
        addViewerControl: (c: PluginViewerControl) => viewerControls.push({ ...c, id: `plugin:${plugin.id}:${c.id}` }),
        addCommand: (c: PluginCommand) => commands.push({ ...c, id: `plugin:${plugin.id}:${c.id}` }),
        addProjectPanel: (p: PluginProjectPanel) => projectPanels.push({ ...p, plugin: plugin.id }),
        addItemView: (v: PluginItemView) => itemViews.push({ ...v, plugin: plugin.id }),
        addSettings: (render: () => ReactNode) => settings.push({ plugin: plugin.id, render }),
        addInfoSection: (s: PluginInfoSection) => infoSections.push({ ...s, id: `plugin:${plugin.id}:${s.id}` }),
        addDatasetMenu: (items) => datasetMenus.push(items),
        notify: (message) => useLayers.getState().notify(message),
        addUnlisted: (test) => useUnlisted.setState((s) => ({ tests: [...s.tests, test] })),
        addObjectLabel: (label: string) => objectLabels.add(label),
        pickPath,
        showFile,
        showDatasets,
        useSelection: () => useDatasets((s) => s.selection),
        updateFile: (file) => useDatasets.getState().replaceFile(file),
        request,
        runJob,
        followJob: followPluginJob,
        cancelJob: api.cancelJob,
        addViewRect: (r: PluginViewRect) => viewRects.push({
          ...r, id: `plugin:${plugin.id}:${r.id}`, process: r.process && `plugin:${plugin.id}:${r.process}`,
        }),
        useViewRect: (key) => useViewRects((s) => s.rects[key] ?? null),
        getViewRect: (key) => useViewRects.getState().rects[key] ?? null,
        setViewRect: (key, rect) => useViewRects.getState().set(key, rect),
        pickViewPoint: (key) => useViewRects.getState().pick(key),
        useViewPick: () => useViewRects((s) => s.picking),
        setImagePreview: (id, preview) => useImagePreviews.getState().set(id, preview),
        useResources,
        useShownFrame: (id) => useImagePreviews((s) => s.shownFrame[id] ?? 0),
        showFrame: (id, index) => useImagePreviews.getState().requestFrame(id, index),
        openProcess: (id) => openProcess(id),
        useDataset: (id) => useDatasets((s) => (id ? allDatasets(s.files).find((d) => d.id === id) : undefined)),
        useImageLog: (d) => useDisplay((s) => logShown(s.imageLog, d)),
        setImageLog: (id, log) => {
          useDisplay.getState().setImageLog(id, log);
          // Its display starts afresh for the new values (contrast redone; its first colormap).
          useDisplay.setState((s) => ({
            display: Object.fromEntries(Object.entries(s.display).filter(([k]) => k !== id && !k.startsWith(`${id}:`))),
          }));
        },
      } satisfies PluginHost);
    } catch (e) {
      console.error(`Plugin ${plugin.id} failed to load`, e);
      continue;
    }
    usePlugins.setState((s) => ({
      processes: [...s.processes, ...processes],
      bottomTabs: [...s.bottomTabs, ...bottomTabs],
      viewerControls: [...s.viewerControls, ...viewerControls],
      commands: [...s.commands, ...commands],
      projectPanels: [...s.projectPanels, ...projectPanels],
      itemViews: [...s.itemViews, ...itemViews],
      viewRects: [...s.viewRects, ...viewRects],
      settings: [...s.settings, ...settings],
      infoSections: [...s.infoSections, ...infoSections],
      datasetMenus: [...s.datasetMenus, ...datasetMenus],
    }));
  }
}

/** The Process tab's content for the plugin project being viewed, if any. */
export function usePluginProjectPanel(): ReactNode {
  const panels = usePlugins((s) => s.projectPanels);
  const file = useDatasets((s) => s.files.find((f) => f.id === s.active));
  if (!file?.plugin) return null;
  const { id, type } = file.plugin;
  return panels.find((p) => p.plugin === id && p.type === type)?.render(file) ?? null;
}

/** The plugins' processes that apply to ``d``. */
export function usePluginProcesses(d: DatasetSummary) {
  const processes = usePlugins((s) => s.processes);
  return processes
    .filter((p) => p.applies(d))
    .map(({ id, title, tip, section, summary, render }) => ({ id, title, tip, section, summary, body: render(d) }));
}

/** The plugins' viewer controls for ``d`` (the dataset focused in a viewer). */
export function usePluginViewerControls(d: DatasetSummary | undefined): ReactNode[] {
  const controls = usePlugins((s) => s.viewerControls);
  if (!d) return [];
  return controls.filter((c) => c.applies(d)).map((c) => React.createElement(React.Fragment, { key: c.id }, c.render(d)));
}

/** The plugins' bottom tabs for the focused dataset. */
export function usePluginTabs(): PaneTab[] {
  const tabs = usePlugins((s) => s.bottomTabs);
  const files = useDatasets((s) => s.files);
  const focusId = useDatasets((s) => s.focusId);
  const focused = useMemo(
    () => (tabs.length && focusId ? allDatasets(files).find((d) => d.id === focusId) : undefined),
    [tabs.length, files, focusId],
  );
  if (!focused) return [];
  return tabs
    .filter((t) => t.applies(focused))
    .map((t) => ({ id: t.id as BottomTab, label: t.label, content: t.render(focused) }));
}
