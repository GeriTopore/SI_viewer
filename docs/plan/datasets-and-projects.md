# Plan: Datasets, saving and projects

Part of [the plan](../PLAN.md). Sections keep their numbers from it.

### 4.8 Saving and shortcuts (M7, done)
- **Datasets** (right-click → Save as…, or Save in the Info tab;
  `processing/export.py`):
  - Images and maps: TIFF (32-bit float, calibrated), `.hspy`, CSV.
  - Stacks: TIFF stack, `.hspy`.
  - Spectra: EMSA/MSA, CSV, `.hspy`.
  - Spectrum images: `.hspy`.
  - Data is saved as shown, filters applied. A spectrum image is saved as
    loaded (rebinned, if it was); its processing settings go into the
    metadata (`Processing.si_viewer`), as applying them would need a
    processed copy of the cube.
  - "All maps (.zip)" saves every element map of a file as TIFFs.
  - Velox/exSpy dates like 14.10.2014 are made ISO for the EMSA writer.
- **In the browser:**
  - **Save PNG** under the image saves the whole image as shown (layers,
    colours, contrast) at full resolution with a scale bar. Small scans are
    enlarged by a whole factor to about 1024 px.
  - Overlays → Show (single image; remembered, off at first): the marks
    drawn over the image (regions with their labels, lines, columns, a 3D
    view's slab, …) saved with it as shown, sized as on screen relative to
    the image (`viewer/overlaySnapshot.ts`: the on-screen overlay SVG with
    its styles inlined, mapped to image pixels).
  - A single image can carry axes and, if drawn with a colour map (e.g.
    strain), a colour bar (2026-11-28; `snapshot.ts: decorate`):
    - Colour bar: beside the right, left, top or bottom edge, as long as
      that edge, beyond the axis on that side; width and distance in output
      pixels; the map's colour map, contrast and gamma.
    - Axes: the calibrated x below and y on the left, with the units.
    - Each has a font, a number of ticks (evenly from end to end) and
      decimals (empty: automatic). Strain maps (`isFractionMap`) offer
      Percent: the colour bar's values × 100, its units "%".
    - Titles and units, typed or automatic: the axes' names and units
      (`format.ts: axisTitles`), the values' from HyperSpy's Signal.quantity
      ("Shift (px)" → Shift, px; strain and other maps of a set by their own
      title; `valueTitle`, the summary's `signal_quantity`).
    - Margins: background (white, black, none) and text colour.
    - The dialog: at least 560 px tall (or the window's height), the
      options scrolling beside a preview level with their middle, each
      section folded by its heading (remembered).
    - The dialog's choices are kept when it is closed (stored at once);
      the scale bar length and titles are kept per image while the app is
      open.
  - The spectrum plot saves CSV (every series shown) and PNG.
  - The quantification table and line profiles save as CSV.
- **Keyboard shortcuts** (`?` or the ? button lists them):
  - Tools: C, R, E, P, L, H.
  - View: F to fit, 1 for 1:1, ⌘/Ctrl S to save the PNG.
  - Panes: [ and ] fold the side panes; T switches the bottom tab.
  - Stacks: Home and End for the first and last frame.
  - Existing keys: arrows, Delete, Esc, Space-drag and ⌘/Ctrl O.
- The window title names the dataset in focus.

### 4.14 Experiments: a folder opened together (done)

GMS saves one acquisition as several files in one folder (survey, ADF, the
EELS spectrum images). *Open all in folder* opens them as one experiment,
listed under the folder's name by role (Survey, scan images, EELS LL, EELS
HL, EDS, others), with the experiment's EELS spectrum images linked on opening
(a dual EELS pair by DM's sibling ids, else ones of the same scan and DM
spectrum imaging run). An in-situ spectrum image's ADF series opens with it,
so it is not opened again. Opening files one by one links nothing.

The survey image (DM keyword "Survey") is a **Survey** dataset showing the
rectangles GMS drew on it: where the spectrum image was taken and the spatial
drift reference (`io/dm_experiment.py`, from the survey's
`DocumentObjectList`).

### 4.16 Dataset pane as a tree; one list of fitted maps (M14, done)

**M14a — The dataset pane is a tree** (built). Everything made from a dataset is
listed under it, indented with tree lines, to any depth: a background-removed
spectrum image under its source, and the window maps, exponent map, fitted
maps and deconvolved spectra made from *it* under it, not beside the source's
own. Today these are flat groups by type per file, so the maps of a
background-removed subset can't be told from the source's.
- **Applies to every result that becomes a dataset:** computed, window,
  fitted and composition maps, background-removed and deconvolved spectra
  (and their maps), thickness, ZLP shift, aligned averages.
- **Parent:** `parent_id` (and `derived_from`), which the backend already
  sets; the tree is built from it in the frontend. Check that every result
  has one (window maps of a background-removed spectrum image point at it,
  not at its source).
- **Behaviour:** a node folds with its children; same-type siblings still
  fold into a type group inside their parent; deleting or closing a node
  takes its subtree (as `_remove_tree` does); ↑/↓ walk the visible rows.
- **Experiments** stay the top level (experiment → files by role → datasets
  → results).
- **Built:** `layoutTree` in `state/datasets.ts` (per file: the children of
  each dataset by `parent_id`, else `derived_from`, within the file; each
  level gets link boxes and type groups); `DatasetList.tsx` renders a
  dataset's results right after it, one level in, with tree lines (large
  icons: a full-width row of narrower cards). A chevron before the title
  folds a dataset's results (`foldedNodes` in the ui store, this session
  only); a type group nested in a dataset saves its folding under the
  parent's id. ↑/↓ skip rows hidden by either. Every result the backend
  makes already has its parent (window maps on a background-removed SI
  point at it).

**M14b — One list of fitted maps, with an at% switch** (built). A per-pixel fit (EELS
model, and EDS) gives one map per element, not a *Map* list plus an *at%*
list. A *Counts | at%* switch (on the group's header, and in the viewer
toolbar when such a map is shown) says which quantity the maps show; it
applies to all the maps of that fit at once.
- **Backend:** each fitted map keeps both arrays (intensity and at%) and
  serves the one asked for; `origin "composition"` goes. The summary says
  which quantities a map has and which is shown; switching bumps the
  revision so contrast is redone.
- **Display, profiles and export** use the quantity shown; the title and
  units follow ("Cu (fit)" / "Cu at%").
- **Built:** `Dataset.quantities` / `quantity` (`FIT_QUANTITIES`),
  `Session.set_fit_quantity`, `PUT …/fit-quantity {quantity}` on the
  spectrum image; a refit keeps showing at% if it was shown. Fitted maps get
  their own type group, *Fit*; `FitQuantitySwitch.tsx` sits on its header
  and in the viewer toolbar. Maps without at% (excluded elements) stay on
  counts.

### Line scans cut from a spectrum image (built)

*Generate LineScan*, from the right-click menu of a line (on the image, with
any tool, or on its name in the Line profile tab), makes a line scan along it, listed under the spectrum image (`origin "line-scan"`):
positions sampled as the profile is (about one per pixel along the line,
bilinear between pixel centres, so at any angle), each spectrum the mean
across the line's width; a "Distance" axis in the scan's units. The
spectrum images linked to it are cut along the same line and their line
scans linked. Made once from the loaded data (filters not applied).
`processing/line_scan.py`, `Session.add_line_scans`, `POST
…/line-scan {line: {x0, y0, x1, y1, width}, name, with_linked}`.

**Clicks in the dataset pane** (changed after M22): a click shows just
that dataset, so what the processes work on is plain; shift-click adds an
image, stack or column result to the view or takes it out (a spectrum
image or spectrum becomes the view); ⌘/Ctrl-click adds or takes out
anything. A member of the linked EELS group in the view is only focused.
Results added by a process (e.g. a thickness map) still join the view.

### 4.18 One workspace per loaded dataset (M16, done)

Each top-level entry of the dataset pane (a file, an experiment, or the files
of a linked EELS box) is a workspace. The one being viewed is tinted in the
pane; the others are dimmed. A click on anything in another workspace (a
row, or its name) only enters it: what it showed when it was left comes back
(the datasets shown, the one being edited, the tab under the image and its
split, the right-hand tab); one never entered shows its first dataset. Then
clicks act as usual. Nothing else in another workspace responds (folding,
×, renaming, right-click menus, colours, dragging, keys): any click on it,
wherever, only enters it. Hovering over it lights up its name only. ↑/↓ stay
in the workspace. Showing a dataset from code (a file
just opened, a new result) moves to its workspace, saving the one left.
Cursors, regions, lines, FFT boxes, contrast and zoom were already kept per
dataset. `active` and `workspaces` in `state/datasets.ts`; `DatasetList.tsx`.

### 4.19 Undo a deletion (M17, done)

⌘/Ctrl Z brings back the last thing deleted; each deletion says it can be
undone ("Deleted Fe Kα · ⌘/Ctrl Z to undo"), and undoing says what came back.
- **Datasets** (window maps, thickness, ZLP shift, fitted maps, background-
  removed and deconvolved spectra with everything made from them): the
  backend keeps the last 20 deletions (`Session.undoable`) and puts the
  datasets back in their places (`POST /api/undo/{token}`; the token comes
  with `DELETE /api/datasets/{id}`). A computed element map comes back by
  re-ticking its element (it is listed after the others). Closing the file
  drops its deletions.
- **Regions, line profiles, FFT boxes** (deleted with × or the Delete key; a
  click that draws nothing is not a deletion): kept in the browser and put
  back in their places.
- Not undone: other changes (rebinning, alignment, closing a file). No redo.
- `state/undo.ts`, `deleteRois` / `deleteLine` / `deleteBox`; tests in
  `tests/test_undo.py`.

### 4.20 Saving an analysis as a project (M18)

An analysis (the dataset tree, how each result was made, and what the views
showed) saved as one HDF5 project file that the app reopens and that HyperSpy
reads in a notebook.

**Decisions.**
- *Raw data is referenced by default; embedding is an option* (Save as…:
  "Embed raw data", for files that fit; in-situ series are always
  referenced). A reference keeps the path absolute and relative to the
  project, and a fingerprint (size, modification time, hash of the first
  MBs).
- *Opens in HyperSpy:* every stored signal is an `.hspy`-style group (written
  with rosettasciio), so `h5py`/`hs.load` can read them; the app's own
  information is in attributes and JSON next to them.
- *Changed raw data* (fingerprint mismatch: expected only after an
  accidental overwrite): the project opens with a warning naming the files;
  stored arrays are kept as saved; results rebuilt from settings are rebuilt
  from the current file and marked "made from changed data".

**What is saved.**
- *Recipes for everything:* each node of the tree with its parent, origin and
  settings (window, filters, background options, line spec, thickness
  options, …). Cheap ones are rebuilt on load: window and element maps,
  filters, LineScans, background removal, thickness, time scans.
- *Arrays where rebuilding is slow or impossible:* per-pixel fits, aligned
  sums, deconvolution, drift correction (shifts and average), anything made
  from imported shifts; stored compressed and used while the fingerprint
  matches.
- *Operations that change loaded data:* an ordered, structured log per
  dataset (rebin factors, ZLP alignment options, in-situ binning, stack
  rebin, applied alignment), replayed on the raw data at load. Today these
  are labels (`rebinned`); they become records.
- *The views:* regions, profile lines, energy marks, FFT boxes, contrast and
  colour maps, layers, each dataset's workspace (M16), the selection. Not
  undo history.
- *Format details:* `schema_version` and app/library versions on the root;
  written to a temporary file and renamed (HDF5 does not reclaim rewritten
  space); no pickles.

```
analysis.siv (HDF5)
├─ attrs: schema_version, versions, saved
├─ raw/<file_id>     attrs: paths, fingerprint     [data only if embedded]
├─ datasets/<id>     attrs: origin, parent_id, title, recipe (JSON), ops (JSON)
│   └─ signal/       .hspy group (stored arrays only)
└─ ui/               JSON: regions, lines, marks, display, layers, workspaces
```

**Sharing (Save as… levels).**

| Save as… | Contains | For |
|---|---|---|
| Link raw data | recipes, operation log, views; small arrays | yourself, with the data |
| Include results | the above + every dataset's current data stored | sharing without the raw data |
| Include raw data | the above + the raw files embedded | a full handover |

"Include results" lets the datasets to store be ticked (all by default) and
shows the size; an in-situ series stores what was made from it (the frame or
range shown, aligned sums, time scans), never the series. Opened without the
raw data, everything stored works and can be built on; what needs the raw
files (undoing an in-place step, frame browsing) is marked "raw data not
included" and its actions disabled, until the raw data is found next to the
project (then relinked).

**Opening.** Raw files are found by the relative path, then the absolute
one, then a *Locate…* dialog (finding one also searches its folder for the
others); fingerprints are checked; operations replayed; recipes rebuilt;
stored arrays loaded; the views restored.

**In place or as a new dataset (M18a, done).** Built as below: an *In
place | New dataset* switch (remembered per operation in the browser) in the
Rebin dialog (not for in-situ series, which are binned as they are read),
Zero-loss alignment and Align frames' Apply. New datasets: origins
"rebinned", "zlp-aligned" (linked as their sources are; the ZLP shift map
under the new low loss), "aligned" (its average under it); deletable.
Operations are recorded on ``Dataset.ops`` ({"op": "rebin" | "rebin-series"
| "zlp-align" | "align" | "unalign", …}); copies carry ``copied_at``.

Originally planned: Every operation that changes
loaded data gets the choice: *Rebin*, *Zero-loss alignment*, *Align frames*
(Apply), stack and in-situ *Rebin*. "In place" works as now; "New dataset"
leaves the source as it is and adds the result under it (`origin` e.g.
"rebinned", "zlp-aligned", "aligned", with its recipe), so it is an ordinary
node of the tree, saved and deleted like the others. The default is in place
(as now); the choice is remembered per operation.

**Save and open (M18b, done).** *Save analysis…* (⇧⌘S) and *Open
analysis…* (⇧⌘O) in the toolbar, through the file browser (a name to save
as; an existing file asks to be replaced; opening closes what is open).
`POST /api/project/save {path, views, overwrite}` and `POST
/api/project/open {path}` (`si_viewer/project.py`). The project is a `.hspy`
(HDF5; `hs.load` gives the stored results): raw files referenced (absolute
path, path relative to the project, fingerprint: size, mtime, SHA-1 of the
first MB); every dataset's settings and `ops` (with a global `seq`) as JSON
in the `si_viewer` group, with the views (the frontend stores' state about
the open data). Opening opens the raw files again with their saved ids,
replays the operations in order, puts the settings back and loads the
stored datasets.

Deviation from the plan: every dataset not loaded from a raw file (maps,
fits, background-removed spectra, LineScans, copies, …) is stored as an
array rather than rebuilt from its recipe (its settings are saved with it);
so is the frame range an in-situ series showed. Opening is all or nothing:
raw data not found (next to the project, then where it was) is an error
before anything is closed; a changed fingerprint is a warning. Not yet:
saving and opening as jobs (with progress), per-pixel fit models, the
LineScan exploded view's energy marks (component state).

**Include results (M18c, done).** The save dialog chooses *Link raw data*
or *Include results*, each with the size it would store (before
compression; `GET /api/project/estimate`). Include results also stores the
datasets loaded from raw files as they are now (an aligned stack: as loaded
and aligned; an in-situ series: the frame or range shown, never the
series). Opening: a stored file whose raw data can't be found, or whose
fingerprint changed, is opened from the stored data (`raw_missing`, tagged
"no raw data" in the tree, with a warning); it can be worked on, and its data
is stored again at any level. Its in-situ series becomes a plain spectrum
image (no frames to browse). Not done: ticking which datasets to store.

**Include raw data and Locate (M18d, done).** A third level, *Include raw
data*, embeds each raw file's bytes (`si_viewer/raw/<file id>`); in-situ
series are never embedded (their frames are separate files): their results
are stored instead. Opening prefers the raw file on disk when it is
unchanged, else the embedded copy (written to a cache folder in the system's
temporary folder, reused while it is there; the file is tagged "embedded"),
else the stored data. A file opened from its embedded copy keeps its
original path as its reference and is embedded again whenever it is saved.
Raw files that are neither found, embedded nor stored are asked for before
anything opens (`POST /api/project/check`): the file browser shows *Locate
<name>*, the file picked is used (`locations`, file id -> path), and the
others are also looked for in its folder.

**One workspace per analysis.** Save analysis saves the workspace shown
(an experiment, or a file with the files linked to it; the only one if
nothing is shown), with the files its datasets are linked to or made from
(`file_ids` on save and estimate); the views saved are that workspace's.
The name offered is "<workspace> analysis.hspy". Opening adds the analysis
next to what is open and shows it (per-dataset view state merged in); it is
refused while any of its files is open ("… is already open: close it
first").

Not done (set aside): ticking which datasets to store; autosave and export
as a folder of `.hspy` files (later).

**Phases.**
1. M18a: in place / new dataset; operations recorded as structured data.
2. M18b: save and open: referenced raw data, recipes, the operation log, the
   views; HyperSpy-readable groups.
3. M18c: the "Include results" level (opening without the raw data);
   fingerprint checks and the changed-data warning.
4. M18d: embedding raw data; the *Locate…* dialog.
5. Later: autosave / recovery; export as a folder of `.hspy` files.

### 4.26c Propagating changes downstream (built: EELS and 4D-STEM, `ui-features`)

When a dataset's data changes (rebin, ZLP alignment or energy shift in place,
a re-run with new settings, a new calibration), what was made from it is
**out of date** rather than remade on the spot; propagating redoes it from
the new data on request, with its pixel settings following the new grid.

- **Any dataset** made from another (not a file's own) records its source
  then (`Dataset.made_from`: revision, size, each axis' size and scale), on
  being added (`session._Datasets`) and whenever it is recomputed
  (`Dataset.on_replace`). Out of date: the source's revision is another, or,
  for a process made in calibrated units (`Process.calibrated`: polar
  patterns), its calibration changed (`Session.is_stale`; the file summary
  sends each dataset's `stale`). Sources in an in-situ series aren't tracked.
- **Registry** (`si_viewer/propagation.py`): a `Process` per origin gives the
  redo, its label, an estimate rate (s per MB), its source when not the
  parent, whether it is `calibrated`, `cannot` (why not, before trying),
  `applies` (when one origin covers several kinds) and `follows` (remade by
  its source's redo: not a step of its own). A dataset whose origin has no
  process is listed "No automatic redo" and left out of date. Core
  processes: `propagators/eels.py` (background removal and its exponent map,
  window and element maps, thickness, rebinned copies) and
  `propagators/fourd.py` (polar transform, virtual images, disk detection
  and the Bragg vector map, lattice fit, strain maps, orientation maps).
- **Plugins** register the same way, e.g. the abTEM plugin's runs:
  `from si_viewer.propagation import Param, Process, register` then
  `register(Process("abtem-run", "HRTEM run", redo, params=…))`;
  `redo(session, dataset, values)` remakes the dataset in place
  (`replace_signal`) from `session.datasets[dataset.made_from["id"]]`, raising
  `ValueError` (a message) when it can't. `Process.changed(dataset, source)`
  marks it out of date when the source changed without a new revision
  (settings of a source redrawn in place).
- **abTEM (built, `abtem-plugin`):** HRTEM images (single, or stacks over a
  swept CTF and the run's thickness range) made with a CTF have that CTF as
  their source. Editing the CTF redraws it in
  place (its view is kept), and they are out of date while their
  `ctf_settings` differ from its settings; the redo applies the CTF as it
  is now to the run's exit wave and saves the project. A CTF for another
  energy, or an aperture beyond the sampling, is listed with why. Opening an analysis records each dataset's source as it is now known
  (`settle_opened`), so images saved with their run as the source follow
  their CTF.
- **Current vs new** (`Process.params`): the settings in the source's pixels
  as `Param`s (kind `length`, `x`, `y`, `area`, `intensity`, or `check`: no
  rule; `space` signal or navigation; integer, odd, minimum). The rebin
  factor of each axis is found from the grid (size ÷ f with the pixel × f;
  a crop or calibration alone is 1), against the nearest source not itself
  redone (`Session._unchanged_ancestor`; a table like the Bragg vectors is on
  its source's pattern grid, `propagation.grid_of`). Suggestions: lengths and
  positions ÷ f, areas ÷ f², summed intensities × f; rounded, odd, clamped
  (then marked to check); unequal binning of x and y is marked too.
- **Energy shifts:** ZLP alignment or a shift in place adds the shift to each
  out-of-date dataset (`made_from["shift"]`); redoing moves its windows and
  threshold with it.
- **API:** `GET /api/datasets/{id}/propagation` (steps in order, each with
  estimate, reason and `params` current → new), `POST
  /api/datasets/{id}/propagate` `{params: {dataset id: {name: value}},
  skip: [dataset id]}` (a job; the suggestions where not given; a skipped
  one is left out of date with what is made from it; `{file, done,
  failed}`). Each redo's
  time is kept (`timing`) for the next estimate.
- **Saved analyses** keep whether each was out of date (`settle_opened`).
- **Datasets pane** (`state/propagation.ts`, `PropagateDialog.tsx`): an
  outlined yellow triangle with a red arrow before the changed dataset's
  chevron; hovering it (and while its dialog is open) draws the branches of
  what would be redone red; out-of-date rows are dimmed. The dialog (the app
  blurred behind it but the Datasets pane) lists each redo with its
  estimate, nested under the redo it is made from (an orientation map under
  its polar transform), each with a checkbox: unticked, it and what is
  under it are left (and drawn grey); under each its settings current →
  new, editable; Propagate runs the job.
- **Focus view** (Shift F over the pane, `ProcessTree.tsx`): the same
  triangle on the card, dimmed out-of-date cards and the red path (bars
  from the parent to each node on it); the dialog sits to the right of
  the tree, which stays clear. Both use `usePropagate`.
- **Orientation maps** sit under the polar patterns they matched in the
  Datasets pane (`layoutTree`; their `parent_id` stays the 4D data).
- **Older results:** polar patterns made before their record was saved are
  redone with the settings `polar_scan` wrote into their metadata.
- **Tests:** `test_propagation.py` (EELS chain, energy shift, failed steps,
  rebinned copies, saved analyses, 4D Q rebin with suggested and edited
  settings, calibration change, a plugin's process, an unregistered one).
- **Next:** images and stacks (drift correction, masks), the atomic-column
  processes (picks, cells, neighbourhoods), centring results (beam shifts,
  origin map), DPC, digital dark fields; time binning of in-situ series.

### 4.28 Structures from the Materials Project (built)

A crystal structure is found online and saved as a `.cif`, which then opens
like any other: the 3D view, templates, orientation maps and the abTEM plugin
have no code of their own for it.

- **In the app:** *Materials Project…* in the file browser (Open…, and where
  a `.cif` is picked, as in abTEM's *Load structure*). A formula (`SrTiO3`,
  `*` for any element), elements (`Sr-Ti-O`: exactly these; `Sr, Ti`: among
  others) or an ID (`mp-149`). The most stable first, 200 at most. With
  nothing searched: the structures downloaded before.
- **The API is called directly** (`io/materials_project.py`, `requests`), not
  through `mp-api` as py4DSTEM does: that brings about 30 packages (pymatgen,
  pyarrow, pandas, boto3) and needs Python 3.12, for one search and one
  download.
- **Symmetry:** the API gives plain atoms, in a primitive cell.
  `structure.symmetric_cif` finds the symmetry with spglib (with the
  Materials Project's own tolerance) and writes the conventional cell, the
  space group with its operations and one atom per site. Without them
  orix would take the crystal as P1. Sites shared between elements are refused.
- **The key** is the user's: `MP_API_KEY`, else `~/.si-viewer/materials_project.key`
  (plain text, readable by its user only) on the backend's machine, so the
  remote one with `si-viewer remote`. Saved once the Materials Project
  accepts it; sent only there (redirects are not followed), never back to the
  browser nor in a message.
- **Offline:** files are kept in `~/.si-viewer/structures/` and used again,
  with no key or network. One is never downloaded over (an analysis may be
  linked to it): delete it to get a newer version.
- **Data:** entries for non-commercial use only are left out (`license=BY-C`,
  the API's default). ID, database version, licence and citation are comments
  in the `.cif`. The cells are calculated, typically 1–3% too large (more
  between the layers of layered crystals).
- **Tests:** `test_materials_project.py`, with the API replaced.

### 4.29 Settings window (built)

The gear in the top bar: six tabs, each with its own *Reset to defaults* where
it has settings.

- **Performance:** a bar of the computer's memory shows what other programs and
  SI Viewer use now, what the limits let SI Viewer add and what is left; it
  follows the sliders, and turns red when the limits allow more than there is.
  Below the settings: processors, graphics card, disk.
- **Its limits:** memory for open data (4 GB), the largest simulation
  result (2 GB), processor threads (all but two) and the in-situ frame cache
  (1.5 GB a series). Used at once for what is opened or started next; a run
  under way keeps what it started with.
- **Display:** theme (*Same as system* follows it while the app is open), the
  accent colour (blue, teal, green, violet or pink: `[data-accent]` in
  `styles.css`; not red or orange, which are warnings and the user's marks; data
  colours, like a spectrum's blue, don't change with it), the colormap images start in (those without one of their own; images already shown
  keep theirs) and the share of pixels auto contrast clips (0.5 %). Kept in the
  browser (`state/ui.ts`), as the theme is needed before the first paint.
- **Files:** where *Open* starts (else the last folder used), where downloaded
  structures go (those downloaded before aren't moved, nor listed from the new
  folder), and asking before closing unsaved results. A folder must exist when it
  is set.
- **Unsaved results** (`Session.unsaved`): those made in the app that are in no
  analysis saved or opened. A change to one saved before isn't noticed, and
  closing the browser or stopping the app doesn't ask.
- **Connections:** whether there is a Materials Project key and where it comes
  from, entering and forgetting it. The key itself is never sent to the browser.
- **Plugins:** each one's version and what goes wrong with it, and what it adds
  with `host.addSettings(render)`: abTEM's install, versions and repair.
- **About:** versions, and *Copy system information* (versions, processors,
  memory, graphics card, browser; no paths, names or keys).
- **Kept** in `~/.si-viewer/settings.json` (`settings.py`; all but Display), only
  what was changed, as the browser's storage is lost with the port.
  `--in-memory` wins for its run and isn't saved.
- **The computer** (`system.py`) is the backend's. In a cluster job its
  processors (affinity, `NCPUS`, `SLURM_CPUS_PER_TASK`) and memory (cgroup).
- **Threads** are those of the abTEM worker, disk detection, pattern
  background and Dask (so HyperSpy's lazy work).
- **Plugins** read `ctx.threads` and `ctx.max_result_bytes`; their frontend
  `host.useResources(bytes)`, which also gives the size of the result shown to
  the window (*This run: 2.25 GB, too large*).
- A simulation uses about twice its result in memory (measured: 4.8 GB for
  2.25 GB), which the memory bar counts.
- The window is a modal `<dialog>`, so the browser keeps the keyboard focus in
  it. Values are typed or set with the slider; one out of range becomes the
  nearest allowed.
- Not offered: text size (the browser's zoom), how the FFT opens (it keeps what
  was last used), the GPU (not used yet), limits that protect accuracy or
  stability (4096 pixels a side), and what belongs to one process (slice
  thickness).
- **Tests:** `test_settings.py`.
