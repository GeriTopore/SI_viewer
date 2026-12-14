# abTEM plugin: organisation and rollout (draft, 2026-11-23)

Status: Phases 0 to 2 built (plugin host, simulation projects, structure viewer
and models). Phases 3 onwards are proposals. Remaining unknowns are marked
**check**.

Interactive session: the `si-viewer-abtem` configuration in `.claude/launch.json`
(http://localhost:8767). It uses `plugins/abtem/.venv`, which adds the plugin and
ASE on top of the `si-viewer` environment and leaves that environment unchanged.
Test project (from 2026-11-24): `examples/abtem/Si simulation/`, from
`examples/abtem/Si.cif` (diamond, a = 5.431 Å), with a [110] 2×2×5 model whose
dumbbells (1.36 Å) show in the projected potential. Tested on 8767 and left open.
The earlier STO project is `examples/abtem/STO simulation/`.
`examples/abtem` stays out of commits.

Plugin tests: `plugins/abtem/.venv/bin/python -m pytest -c plugins/abtem/pyproject.toml --rootdir plugins/abtem plugins/abtem/tests`.

## 1. Findings

### abTEM 1.0.11 (released 2026-10-22)

- GPL-3.0-or-later, Python >= 3.11, on PyPI and conda-forge.
- Workflow: ASE `Atoms` → `Potential` (optionally `FrozenPhonons`) →
  `PlaneWave` or `Probe` → `multislice` or `scan` with detectors → measurements
  (`Images`, `DiffractionPatterns`, line profiles, polar measurements).
- Modes: HRTEM, SAED, CBED, PACBED, PED, STEM, 4D-STEM, PRISM, core loss,
  partial coherence, Bloch waves. DFT potentials need GPAW.
- Computation is Dask-based, in batches by probe position and phonon
  configuration. Results save to Zarr.
- GPU: NVIDIA through CuPy. On Apple silicon, an experimental Metal path through
  PyTorch, with fallback to NumPy for unsupported operations.

### What this means for SI Viewer

| Finding | Consequence |
|---|---|
| abTEM requires `zarr>=3.1`. The `si-viewer` env has zarr 2.18.7, and rosettasciio's `zspy` extra requires `zarr<3`. | Installing abTEM into the main env upgrades zarr to 3.x and breaks that extra. SI Viewer's own code doesn't use zarr or `.zspy`, but HyperSpy's reader would be affected. |
| `JobManager` runs one job at a time (`jobs.py`). | A long simulation in it would block every other process in the app. |
| Jobs cancel only when they next call `job.report`. | A thread inside a Dask chunk can't be stopped promptly. A process can be killed. |
| abTEM adds about 14 packages, including distributed, pandas and ASE. | Base installs should not carry them. |
| Routers, right-hand tabs and processes are hard-coded (`app.py`, `RightPanel.tsx`, `ProcessPanel.tsx`). | The core needs a small plugin host first. |
| The SPA route in `app.py` catches every remaining path. | Plugin routes and assets must be mounted before it. |
| The dataset pane already groups files under an **experiment**. | A simulation project can be the same kind of top-level entry. |
| `FileEntry` assumes a raw file: projects fingerprint and reference `entry.path`. | A simulation project needs its own entry type, with no raw file. |
| Project save keeps a fixed list of dataset fields (`FIELDS` in `project.py`). | Plugin data needs a field of its own, or a save would silently drop it. |
| `Dataset` requires a HyperSpy signal, and `MainView` picks its view by `kind`. | Structures need a non-signal item kind and a registered view. |
| kemstem and mask processes accept any calibrated `image` dataset. | Simulated images get them with no changes, if stored as ordinary images in Å. |
| HyperSpy, exSpy, rosettasciio, kemstem and abTEM are all GPL-3. | The plugin split doesn't avoid the GPL question. The open licence decision covers both. |

## 2. Recommended organisation

### One repository, two installable packages, two environments

```
SI_viewer/
  backend/si_viewer/
    plugins.py              # discovery, manifest, isolation of failures
  frontend/src/plugins/     # plugin host and the API given to plugins
  plugins/abtem/
    pyproject.toml          # distribution: si-viewer-abtem
    src/si_viewer_abtem/
      plugin.py             # runs in the SI Viewer env: routes, jobs, import
      project.py            # simulation projects
      protocol.py           # request/result schema (standard library only)
      worker/               # runs in the abTEM env; never imports si_viewer
    frontend/               # builds to an ES module inside the package
    tests/
```

- `pip install si-viewer` stays free of abTEM.
- `pip install si-viewer-abtem` adds the thin UI and API part, plus ASE for
  structures, with no abTEM dependency.
- `si-viewer plugin setup abtem` creates a dedicated env with a pinned abTEM and
  records its path.

**Why not a separate repository yet.** The plugin API will change often while
the first plugin is built. In one repo, a core change and its plugin change are
one commit and share one CI run. The package boundary is enforced from day one
(the plugin imports only the public plugin API), so `git subtree split` can move
it to `si-viewer-abtem` with its history once the API is stable or if someone
else starts maintaining it.

### Run abTEM in a worker process

```
Browser ── REST ── SI Viewer process ── JSON lines (stdin/stdout) ── abTEM worker
                        ▲                                                │
                        └────────── npy + JSON manifest in the run folder ┘
```

- The dependency clash disappears, and each side can upgrade alone.
- Cancel kills the process. Crashes and out-of-memory stay out of the viewer.
- Simulations run beside normal jobs without blocking them.
- The same protocol can later run over SSH, which fits the planned remote work.
- Results are `.npy` plus axes and settings in JSON, so 4D data can be
  memory-mapped and neither side needs the other's Zarr version.

### Plugin API added to the core

Backend, through the entry-point group `si_viewer.plugins`:

- `manifest`: id, name, version, required core API version, frontend entry.
- `register(ctx)`: adds a router under `/api/plugins/<id>`.
- Built in Phase 0:
  - `ctx.add_router(router)`, served under `/api/plugins/<id>`.
  - `ctx.add_dataset(parent, signal, title, settings)`: results as normal
    datasets.
  - `ctx.submit_process(...)`: a job lane for worker processes, shown in the
    existing jobs flap with progress and cancel.
  - `Dataset.plugin`: plugin-owned settings, saved in analysis files.
  - `GET /api/plugins`: what is installed, and its status.
  - A plugin that fails to load is logged and skipped. The base app still starts.
  - `SI_VIEWER_PLUGINS`: extra plugin modules, for development.
- Built in Phase 1:
  - `ctx.add_project(path, type, label)`: a top-level entry in the dataset pane
    for a folder, saved and reopened by the normal analysis code.
  - `ctx.add_item(entry, item, label, title, ...)`: tree items that aren't data
    (`DatasetKind.ITEM`, with a 1×1 placeholder signal so the base app keeps them).
  - `ctx.save_project(entry)`: writes `<folder>/<folder>.hspy`, keeping its views.

Frontend:

- The plugin's ES module is loaded with a dynamic `import()`, and its
  `activate(host)` receives the app's React and the plugin API, so there is one
  copy of React.
- Built in Phase 0: processes and bottom tabs.
- Built in Phase 1: top-bar commands, a project's Process panel, item views, and
  picking a file or new folder in the file browser.
- The plugin's frontend is one plain ES module so far. Phase 2 adds a build step
  for Three.js.
- It reuses exported viewer parts and CSS classes, per the UI conventions.

## 3. Simulation projects

With the plugin installed, the user can create a **simulation project**. It works
like any other data in the app: same three panes, nothing separate.

### On disk

```
STO simulation/
  STO simulation.hspy       # the normal analysis file: tree, views, results
  structures/SrTiO3.cif     # as loaded
  models/*.extxyz           # oriented supercells
  runs/<id>/
    settings.json           # everything needed to repeat the run
    manifest.json           # outputs, axes, abTEM and library versions
    *.npy
```

- The folder is needed because runs can be large and are written while they
  compute. The analysis file is rewritten whole on each save.
- A finished run is on disk at once, so it survives a server restart even if the
  project wasn't saved.
- The `.hspy` still opens in HyperSpy.
- **Without the plugin**, the base app opens the project's images and analyses.
  Structures and runs show as unavailable, and are kept unchanged on save.

### Dataset pane (left)

```
▾ STO simulation
  ▾ SrTiO3                       structure
    ▾ [001] 10×10×20             oriented model
      ▾ HAADF, 300 kV            run
          HAADF                  image
          ▾ Columns              existing kemstem items
              Sublattice A
```

Click, shift-click, rename, delete and undo behave as for other datasets.

### Middle pane

- A new project shows nothing.
- Loading a structure brings up the **Structure** tab. With no image in view, it
  fills the middle column.
- With a simulated image in view, Structure is a normal bottom tab beside
  Histogram and Line profile, so the image and the model can be compared or split.

### Process tab (right)

No separate Simulate tab. The plugin adds a **Simulation** section to the Process
tab, and the highlighted item decides what is offered, as it does now:

| Highlighted | Processes |
|---|---|
| Empty project | Load structure |
| Structure | Orientation and supercell |
| Oriented model | Potential, then HRTEM, diffraction, STEM, 4D-STEM |
| Run | Its settings, re-run, change one setting as a new run |
| Simulated image | Source size, noise and other post-processing, plus **all existing image processes**: filters, masks, Fourier filtering, atomic columns, sublattices, neighbourhoods, lattice displacements |
| 4D result | Virtual detectors, DPC/iDPC |

Tunable steps stay guided: settings, a live preview in the viewer, and the heavy
part as a cancellable job with its estimated memory and size shown first.

### Parameters on the Info tab (planned 2026-12-10)

The Process tab makes new objects; the **Info** tab shows and edits the one
selected. User's decisions: abTEM objects only (core datasets unchanged);
children of an updated object are marked out of date (redone with the
existing propagate step, nothing starts by itself); Potentials and Models
show their parameters read-only (a different potential is a new one).

- Core: `host.addInfoSection({id, applies, render})`, drawn in the Inspector
  after the dataset's own rows, before Axes.
- Plugin: one *Parameters* section component, locked by default (values as
  text); *Edit* turns them into the same inputs the creating form uses;
  *Update* sends them and redoes the object **in place** (same dataset id,
  new revision, so whatever was made from it is out of date); *Cancel*
  restores them. A job shows its progress and can be cancelled (the old
  data is kept until the new is complete).
- CTF: its form moves from the Process tab to the Info tab (it already
  edits in place, `PUT /ctfs/{id}`); the Process tab keeps *New CTF*.
- *Create copy* (user, 2026-12-10): beside Update, a new object of the
  edited parameters, the original unchanged; on objects without Update
  (Potential, Model) the only way to change one.
- Phase A (built 2026-12-10): core `addInfoSection`; plugin `ParamsSection`
  and `editButtons`; the CTF's form on its Info tab (live preview while
  edited, not saved; Update saves; Create copy is a new CTF; Cancel or
  leaving draws it as it was); Potential (`PotentialSection` with
  `initial`) and Model (`CreateModel` with `initial`): rows, Create copy.
  An old CTF saved before CTFs were complex becomes complex on its first
  redraw, a new revision: its PSF goes out of date even after Cancel.
- Update is **copy then swap** (user, 2026-12-10, replacing per-object
  redos): the creating form makes a copy by its usual route (a job for
  runs), then `POST /items/{id}/replace?by={copy}` (`replace.swap`) moves
  the copy's data, settings, title and backing into the original (same id,
  new revision); the copy's own children replace the original's of the same
  kind and label when there is exactly one (a run's pattern), else are added
  under it (several: e.g. images of other CTFs); swapped ones are restamped,
  the rest of the original's children are out of date. The copy is removed,
  and the original's run folder deleted unless a run or a backing file still
  uses it. The frontend swaps in the job's promise, so an Update finishing
  after the user moved on still lands.
- Forms with Update and Create copy (`initial`, `done`, `target` props, an
  Info section each): HRTEM runs, Wavefunctions, Apply-CTF images (index.js);
  STEM runs, detector images (one per Update), *Source size and noise*
  results (stem.js); SAED, CBED runs (diffraction.js). No section: PACBED,
  CBED patterns, Segments stacks.
- Still to do: registered redos so that *Propagate* acts on an out-of-date
  child (until then a child is remade with its own Edit); the middle-column
  item views that only list a run's settings (Run, CBED) could go.

## 4. Structure viewer (.cif)

A **Structure** tab in the bottom pane of the middle column, with the usual
split, drag and focus behaviour.

### Display

- Three.js with instanced spheres, loaded only when the tab first opens, so
  large supercells stay interactive. It is not added to the base app.
- **Orthographic by default**, so atomic columns line up down a zone axis.
  Perspective is a toggle.
- Atoms by element colour and radius, unit-cell box, a/b/c axis triad, element
  legend with show/hide, optional bonds.
- Repeats n × m × k, atom size, background following the app theme.
- Hover: element, fractional and Cartesian position, occupancy.
- Mixed sites (for example A-site solid solutions) drawn as split-colour atoms.
- PNG export.

### Zone axes

- Buttons for [100], [010], [001], [110], [101], [011], [111].
- A typed [uvw] field. Hexagonal cells also accept four-index [uvtw].
- The view direction is computed through the real lattice, u**a** + v**b** +
  w**c**, so non-orthogonal cells are correct.
- The in-plane direction is settable, with a readout of the current nearest
  low-index zone axis and the angle from it.
- Shortcuts work only while the tab has focus, because keys such as `1`, `C` and
  the arrows are already global: `Z` jumps to the [uvw] field, `A`/`B`/`C` look
  down each axis, arrows tilt by 1°, Shift+arrows by 5°, `R` resets.

### Core and data

- `BottomTab` is a closed type today, so it gains a `plugin:<id>:<tab>` form, as
  `eels:<id>` already does for linked spectra.
- Parsing uses ASE's CIF reader, including symmetry expansion. No custom parser.
- The original CIF is kept in the project's `structures/` folder.

### Link to simulation

- *Create model* builds the oriented, orthogonal supercell for the chosen zone
  axis with ASE/abTEM (`orthogonalize_cell`) and shows its strain, since some
  orientations need a large cell or a small distortion to be periodic. The model
  appears under the structure in the dataset pane.
- **Check:** how mixed occupancy reaches the potential. The viewer can show it,
  but a simulation needs an explicit choice, such as a random supercell.

## 5. Rollout

Each phase ends with something usable.

### Phase 0: feasibility and plugin host (built)

- Plugin host, and a test plugin in `backend/tests/plugin_fixture` with a process,
  a bottom tab and a worker job.
- abTEM 1.0.11 tested in a throwaway env on the M3 Max, with SrTiO3 (3×3×5,
  235² grid, 16² probe positions, 4 threads): 4.4 s, 0.44 GB peak.
- What the test showed, for Phase 3 onwards:
  - Detector angles beyond the simulated maximum fail only after the run starts,
    so the app must check them first.
  - Progress is too coarse by default (4 tasks). `max_batch=8` gave 99.
  - A hard kill of the process group stopped a run in about 4 ms.
  - `.npy` output reads correctly in the main env.
  - abTEM's axes are (x, y). SI Viewer's images are (y, x), so results need
    transposing.
- **Check:** the Metal path was not tested (it needs PyTorch).

### Phase 1: simulation projects (built)

- *New simulation…* in the top bar makes the project folder and its entry.
- *Load structure…* reads a `.cif` with ASE, copies it into `structures/`, adds it
  to the tree and saves. The Structure tab shows its formula, space group, cell
  and composition, including mixed sites. XYZ and POSCAR are not read yet.
- Save analysis writes into the project's folder without asking.
- Checked in the app: a restart, opening and saving in the base app (structures
  show "Needs the abtem plugin"), and reopening with the plugin.
- A moved project folder still opens.

### Phase 2: structure viewer

- 2a (built): the Structure tab, orthographic 3D view (Three.js, built with
  `npm --prefix plugins/abtem/frontend run build`), cell, a/b/c axes, element
  legend with show/hide, hover readout, reset.
- 2b (built): zone-axis buttons, typed [uvw] and [uvtw], nearest zone axis and
  its angle, tilt, in-plane rotation and shortcuts while the view has focus: `A`,
  `B`, `C`, `Z`, `R`, arrows (1°, Shift 5°), `Q`/`E` (rotate). Checked on STO [001],
  [110] and [111]. The [uvtw] maths is checked numerically, not yet on a real
  hexagonal CIF.
- 2c (built): repeats up to 20 per axis (50,000 atoms), atom size, bonds (closer
  than a tolerance × the sum of covalent radii, default 1.05; no metal–metal bonds
  when a non-metal is present), mixed sites as viewer-facing wedges with vacancies
  in grey and clashing colours separated, transparent PNG export.
- Large structures (built): `read_cif` takes the atoms directly from a CIF that
  lists every one (no symmetry but the identity, full occupancy), since ASE
  compares each site with all the others; any other CIF still goes through ASE, so
  large ones with mixed sites stay slow. The last four are kept in memory. The
  view has one mesh per kind of site, not per site. Checked on a twisted SrTiO3
  bilayer of 41,605 atoms: about 3 s to add, 0.4 s to draw.
- 2d (built): *Create model* in the Process tab. The form doesn't follow the view.
  z is [uvw]; x and y are the shortest perpendicular lattice directions, with y
  nearest the viewer's up. Built with ASE in the plugin's environment, because
  abTEM's `orthogonalize_cell` isn't available there. Up to 1% strain, reported.
  Mixed sites are filled at random from a seed with exact counts per site, and
  vacancies removed. Models are stored as `models/*.extxyz`, up to 50,000 atoms.
  STO [001], [110] and [111] models ran through abTEM 1.0.11 multislice.
  *From view*, beside the zone axis field, imports only the view's zone axis.
  Repeats default to 1 × 1 × 1 of
  the orthogonal cell (for STO [112]: 5.52 × 6.76 × 9.57 Å, 6 unit cells, 30 atoms).
- Built one change at a time, each left running at localhost:8767 for the user
  to try before the next.
- **Done when:** zone axes are checked against known projections on STO. Low
  symmetry is set aside. [uvtw] needs a hexagonal CIF to check.

### Phase 3: worker and potential

- 3a (built): an *abTEM* process on models shows the install's status and
  installs abTEM 1.0.11 into its own environment (`~/.si-viewer/abtem-env`, about
  600 MB; `SI_VIEWER_ABTEM_ENV` overrides it) as a cancellable job. An interrupted
  install doesn't count, and a folder the app didn't make is never replaced. The
  worker (`worker/main.py`) runs in that environment.
- 3b (built): a *Potential* process on models: sampling, slice thickness,
  Lobato or Kirkland, infinite or finite projection, with the grid and slice
  count. *Build potential* runs in the worker and adds a **Potential** object
  under the model: a stack of slices along z (each integrated through its slice,
  V·Å), oriented as the beam view (x right, y up; the image's y axis counts from
  the top). It opens on *Projected*, the stack's Sum, which equals abTEM's
  projected potential exactly; there is no separate projected object. Masks and
  kemstem need a single image, so they aren't offered on a Potential.
  Grid sizes are rounded up to ones with no prime factor above 7, which compute
  faster (1269 → 1280: about 30%); runs use the grid their potential was made with.
  New settings add a Potential; the same settings reuse it. Limits: 4096 pixels
  per side, and the largest result in Settings (2 GB unless changed) of slices.
- Frozen phonons (built): a Potential setting (abTEM `FrozenPhonons`: 0 or 1
  configurations is off, up to 64; σ in Å per direction, default 0.1; seed). The
  Potential stack is the mean over configurations (built one at a time). Runs on
  it keep one wave per configuration, never an averaged wave: `exit_wave.npy` is
  [config, x, y] (and `wave.npy` [config, plane, x, y]); without phonons they stay
  [x, y] and [plane, x, y]. Intensities are averaged: the worker's `image` forms an
  image per leading-axis configuration and averages them (inside each, a focal
  series averages over defocus). The exit wave's Amplitude and Phase datasets are
  the first configuration's (titled "(config 1)"), a Wavefunction's Intensity the
  mean over configurations and its Phase the first's. A tiled wavefunction tiles
  the displaced atoms, so every tile moves independently.
- Object hierarchy: Structure → Model → Potential → run (HRTEM) → its images.
  Objects have their own type (badge) and keep their data kind's processes, except
  those they hide (a Potential hides *Align frames* and *Rebin*). Potentials and
  HRTEM runs made before this change stay in their old place as plain images.
- 3c (deferred, decided 2026-11-23): cost estimate of memory, result size and
  time, shown before a run. To be built after the simulation modes, with the time
  calibrated by a short benchmark on the machine.
- 3d: runs written to the project (built with HRTEM, Phase 4).

### Phase 4: HRTEM

- 4a (built): an *HRTEM* process on Potentials: energy, defocus (positive is
  underfocus, abTEM's convention), Cs, a Scherzer button and an optional objective
  aperture. A run appears under its Potential with the image (Intensity) and the
  exit wave's Amplitude and Phase. Runs are written to
  `runs/<id>/` (`exit_wave.npy`, `image.npy`, `settings.json`, `manifest.json`)
  only when finished. The lens was checked against an independent Fourier
  calculation (difference under 1e-5) and the exit phase against σV.
- 4b (built): CTFs applied to runs, following the HRTEM quickstart and the
  CTF and partial coherence walkthroughs. An *HRTEM* run takes one of the
  project's CTFs (and so its energy) or none; it keeps the exit wave
  (Amplitude, Phase) and adds the **Image** the CTF forms
  (`exit_wave.apply_ctf(ctf).intensity()`). *Apply CTF* on a run adds the
  image of another CTF at the same energy without repeating multislice; each
  image keeps a snapshot of its CTF. The CTF form gained *Crossover* (aperture
  at the first zero) and *From Cc, ΔE* (focal spread √2·Cc·ΔE/E, Cc 1.2 mm and
  ΔE 0.35 eV by default). Runs made before keep their lens in the run.
- 4c (built for HRTEM): focal spread as abTEM's quasi-coherent envelope, or as
  an incoherent focal series (Gaussian, σ = δ/√2, 7 defocus values within
  ±1.5σ, `reduce_ensemble`), from the partial coherence tutorial. The angular
  spread stays an envelope. Checked on Si [110] at Scherzer with the aperture
  at the crossover: dark dumbbells; mean intensity 0.977 (envelope) and 0.998
  (focal series). Still to do: probes, and source size for STEM.
- 4d (built, then folded into sweeps): the separate *Thickness series* and
  *Defocus series* objects are gone. A Δf range is a CTF sweep (4e). Thickness
  is a **Range** of the HRTEM run (`thickness_step`: the exit wave kept every
  *n* slices, `exit_planes`, the incident wave not kept): `runs/<id>/exit_waves.npy`
  ([plane, x, y] or [config, plane, x, y]), the run's `sweep` = [{param
  "thickness", name t, units Å, values}], and Exit wave Amplitude and Phase as
  stacks along t (opening on the last plane). Apply CTF on such a run makes
  one stack whose axes are the run's (t) then the CTF's, C order. Projects
  saved with the old series still open: the items are plain, without
  processes. Checked: last plane = plain HRTEM exit wave; code in `runs.py`,
  `plugin.py`, worker `hrtem`/`images`, `tests/test_thickness.py`.
- 4e (built, sweeps milestone 1): a CTF can sweep Δf, Cs, C5, C12, φ12,
  aperture, focal and angular spread (*Range*: from, to, step; every
  combination, ≤ 100). The CTF becomes a stack of its 2D CTFs; Apply CTF on an
  HRTEM run gives an image stack with the same combinations (worker `images`),
  redone when the CTF changes. Stacks are flat (C order, last parameter
  fastest) with `plugin.stack.sweep` = [{param, name, units, values}]; the
  viewer shows a slider per parameter. Not yet: profile/probe tabs use the base
  values (STEM: 4g).
  Each frame is auto-contrasted as a slider moves (Auto can be switched off).
  Code: `ctfs.py`, `plugin.py`, `tests/test_sweep.py`, `StackView.tsx` (SweepSliders).
  **Custom values:** every *Range* has *Steps* (from, to, step) or *Values* (a
  typed list, used in increasing order, each once): {start, stop, step} or
  {values} (`ctfs.sweep_of`). Thickness (HRTEM, CBED) too: `thickness_step` or
  `thickness_slices` (`runs.ThicknessRange`). Unevenly spaced values have no
  step, so the stack's axis counts the frames; sliders, labels and titles show
  the values. The forms share `sweep.js` (`RangeCell`, `useThickness`): swept,
  a setting's boxes are over *Steps | Values*, the number of values and ×.
- 4f (built, sweeps milestone 2): *Grid* on a sweep stack shows a panel per
  value of one or two axes (Columns, Rows; the others stay on their sliders),
  at most 64 panels, each auto-contrasted or with *Same contrast*. *Extract*
  (and the image menu) makes the shown combination an image under the stack,
  titled by its values (core: a sweep's one-frame crop is an image,
  `session_reshape._crop_frames`; plain stacks keep a stack of one). Code:
  `StackView.tsx`, `ViewerGrid` `columns`, `tests/test_ptycho.py`.
  Next: value vs parameter plots and potential parameters (4).
- 4g (built, sweeps milestone 3): STEM. A STEM run with a swept CTF scans once
  per combination (worker `stem`, `lenses`; the scan sampling is the widest
  probe's). With PRISM the plane waves (the widest probe's) go through each
  phonon configuration once and every lens is summed from them; on the GPU the
  matrix is built in place and summed in batches of up to 256 positions
  (30 nm SrTiO3, 480² grid, 21 defoci × 576 positions: 63 s per configuration).
  Saved: `polar.npy` [combination, x, y, radial] and `segments.npy`
  [combination, x, y, ring, segment] (without a sweep the old layouts), run
  settings `sweep` = the CTF's axes, and every detector image (with the run,
  Generate image, segments) a sweep stack over them; the size limit counts the
  combinations. Not for a pixelated detector, nor a swept focal/angular spread
  (a STEM probe doesn't use them). Generate image takes a range on `inner`
  and/or `outer` (axes after the run's), post-processing a range on `source_size`
  and/or `dose` (axes after the input's); post-processing a stack processes each
  frame (noise seed + 7919 · frame). Code: `stem.py`, `worker/stem.py`,
  `stem.js`, `tests/test_stem.py`.
  **Interrupt and resume** (2026-12-14): a run with a sweep is in the project
  from its start, in `runs/<id>` with its `request.json` and
  `plugin["run"]` = {state: queued | running | interrupted, frames: [phonon
  configurations done of each combination], configs, seconds per scan, error,
  job}; that key is gone once it is finished. The worker (`"resumable"` in the
  request) goes configuration by configuration and, in each, lens by lens, and
  saves each lens's running sum after every scan
  (`pieces/<lens>-<configurations>.npy`, renamed into place): what is there
  isn't computed again, so an interruption costs the current scan, and the
  phonon seeds make the result the uninterrupted one's. A `lock` file lets one
  process at a time compute a run. Routes `POST /stems/{id}/interrupt`,
  `/resume` and `/catch-up` (after the app was closed during it: its images up
  to what the folder holds). Images made meanwhile (Generate image; a
  segmented run's stack by itself) have empty (NaN) frames for the scans not
  begun, and are redrawn after every scan. The row's icon, its right-click
  entries (core `host.addDatasetMenu`), the Info tab's *Run* section and the
  job list interrupt or resume. Not for single scans or pixelated detectors.
  Core: `submit_process(on_message, on_end, resumable)`, `Job.changes`.
  **Segment stack:** a segmented run makes one *Segments* stack ("Segments
  1 × 4, 0–20 mrad") instead of an image per segment: frames
  [combination …, segment], the segment axis last (`param` "segment", with
  `labels` "A", "B", … or "1A", "2B"; sliders, grid, Extract show the labels).
  With 4 segments per ring its `Detector` record is the layout:
  `frame_segments` (the segments of each frame, ring × 4 + k), `frame_titles`,
  `rotation`, `mirror`. *Source size and noise* makes a Segments stack under
  it (record and labels kept; its own sweep axes go before the segment axis;
  not processed again); no *Apply to all* (the stack is one image). The core
  DPC takes the stack's frames as inputs (`id#k`, `plan/phase-imaging.md`
  4.26d). Segment images of older projects (label *Segment*) open and make
  their DPC as before. A **Segments** tab under the viewer draws the detector
  (the STEM form's schematic, the bright-field disc from the stack's
  `segmented.semiangle`); clicking a segment shows its frame (other axes kept;
  host `showFrame`, `useShownFrame`), the one shown highlighted, and a
  *DPC / iDPC* button opens that process (host `openProcess`). Source size and
  noise previews a stack's shown frame (Compare works on stacks).
  *Source size and noise* applies only to images the simulation made: its
  result (`result` "stem-image-processed", `from` its source) is a plain
  image or stack under that image (badge Image/Stack; processing it again is
  refused, as a second dose would add noise to counts). Detector images
  (BF … HAADF, Detector) are objects of their own in the tree
  (`addObjectLabel`), as is a Segments stack. (Older segment images' results
  stay beside them under the run with their Segment badge, one set for DPC.)
- Validation against a published or abTEM tutorial result.
- Wavefunction (built): a *Wavefunction* process on Potentials sends a plane wave
  or probe (convergence, defocus, Cs, position) through the potential, tiled
  laterally with `CrystalPotential`, with `exit_planes=1`. The result is a
  **Wavefunction** under the Potential with Intensity and Phase stacks of
  slices + 1 planes (plane 1 is the incident wave) and the complex wave in
  `runs/<id>/wave.npy`. A plane wave's incident pixels are 1; a probe's incident
  total is 1. Phase has no Mean or Sum. Probes default to a cell of at least 20 Å.
- CTF (built: creation and visualisation): **CTF** items in the project (*New
  CTF* on any simulation object, or with nothing selected; *Copy as new CTF*).
  Settings: energy, defocus (Scherzer), Cs, C5, astigmatism C12 and angle,
  aperture, focal spread and angular spread (abTEM's quasi-coherent envelopes,
  1/e widths), range and, with astigmatism, the profiles' direction. A CTF is
  an image dataset at the project's top level: the 2D CTF (256², kx right and
  ky down in 1/Å from the centre, so readouts are exact; red–blue colormap)
  shown in the viewer like any image, with processes that mean nothing for it
  hidden. Its *CTF profile* bottom tab shows abTEM's profiles (CTF with its
  envelopes and aperture, and each of those) in 1/Å or mrad, with point
  resolution and information limit (envelopes at exp(-2)) marked, and Scherzer
  defocus, crossover angle, point resolution and information limit. Edits
  redraw the profile at once, the image after 0.2 s (`PUT …?save=false`,
  same revision so contrast stays), and are saved 1.5 s after the last. The
  core gained plugin datasets with no parent and a plugin-chosen first
  colormap. Computed by a long-running worker (`main.py serve`,
  `engine.Service`): abTEM imports once (~2 s), then each CTF takes ~10 ms; it
  restarts if it stops. Works round abTEM 1.0.11's `to_diffraction_patterns`
  ignoring `gpts` by setting the grid first. Checked: the profile equals
  −sin χ to 1e-4. Next: apply a CTF to HRTEM runs and exit waves.
- Cross-section: the core's (2026-12-11, user: universal over one-off). The
  plugin's stacks through depth (Potential, wave Intensity and Phase: stack
  axis "z") are depth stacks, so they get the core *Cross-section* tab that
  ptychography slices have (2D mean section by default, 3D view; see
  `docs/plan/phase-imaging.md` §4.27b). The plugin's own tab, its
  `POST /stacks/{id}/section`, the host's line / contrast / PNG entries and
  the core's fixed profile lines were removed. Not carried over: thickness
  sweeps (stack axis "t") have no cross-section now. Wave and HRTEM phase
  outputs start in the phase colormap.

### Phase 5: diffraction

- Built. Patterns are images in 1/Å from the undeflected beam, oriented and
  calibrated as the pixelated detector's 4D-STEM patterns (`stem.set_k_axes`:
  kx to the right, ky up, zero at the centre pixel; the beam energy recorded,
  and the convergence angle for CBED); intensities are the share of the beam.
  Titles carry the angular range and mrad per pixel. They open on a log scale
  (core `plugin.log`, a Linear/Log switch in the viewer): log10, contrast from
  the frame's brightest down 4 decades, each frame of a t stack on its own; a
  frame with nothing above 10⁻¹⁰ (a vacuum slice) shows black.
- *Diffraction* (SAED) on an HRTEM run (`POST /runs/{id}/diffraction`): the
  patterns of the saved exit wave(s) as abTEM's `diffraction_patterns`
  (|FFT|², served worker command `diffraction`), out to a largest angle
  (default and limit: the sampling's, rounded down), the direct beam blocked
  or not; intensities averaged over frozen phonon configurations. An image
  under the run (label *SAED*); with a thickness range a stack along t
  (the run's sweep axes, opening on the last plane).
- *CBED* on a Potential (job, `POST /potentials/{id}/cbed`): a probe formed by
  a CTF of the project (energy, aperture, defocus, Cs, C5, C12; a CTF with a
  sweep or no aperture is refused) at a position (default the cell's centre)
  through the potential (optionally tiled), the pattern at the exit or after
  every n slices, out to a largest angle; frozen phonons averaged. One *CBED*
  object under the potential (since 2026-12-10, user: a run made nothing
  else): the pattern itself, a stack along t with a range, holding the run's
  settings and its folder (`patterns.npy`, `settings.json`, `manifest.json`
  in `runs/<id>`). Projects from before keep a CBED run item with the
  pattern under it (not converted; Update on such a run is refused as
  another kind, Create copy makes the new form).
  The position is also a *Probe* marker on the potential's view (one cell:
  the position modulo the cell; a core `point` view rect): *Pick* places it
  by clicks (or a drag) there, in the middle tile; *Site* puts it on the
  model's atom column of a kind ("Mo", "2 S", from `/structures/{model}/atoms`)
  nearest the tiled cell's centre.
- *Probe positions along a line* (planned 2026-12-10, user; CBED first, then
  the Wavefunction's probe):
  - Position is *Point* or *Line*. A line is `{start: [x, y], end: [x, y],
    step}` in Å on the tiled cell (the frame `position` uses); the
    positions are start + k·step along it, k = 0…⌊length/step⌋ (the end
    only when the length is a whole number of steps), at most
    `MAX_LINE_POINTS` (64). The backend computes them (one source of truth)
    and stores `line` in the settings (`position` null).
  - In the viewer: a `line` kind of plugin view rect (core `viewRects.tsx`,
    beside `point`): drawn as an arrow start → end with a dot at each
    position (the spec gives them, `points(d)` in data px); while picked,
    a press sets the start and dragging sets the end. Drawn on the
    potential's one-cell view in the middle tile, as the Pick point is
    (shortcut: a typed line longer than the cell is clipped there).
  - CBED result: one CBED object, a stack with sweep axes position
    (`param: "position"`, name `s`, Å along the line) and thickness when
    both, flat C order [s, t] (worker array [config, plane, position, kx,
    ky] → mean over configs → [position, plane, kx, ky]); size checked as
    patterns × positions × planes.
  - Wavefunction (built): `WaveSettings.line` (a probe only); the worker
    scans the line's positions (`CustomScan`) and saves `wave.npy` as
    [position, plane, x, y] (after any config axis); Intensity and Phase
    are sweep stacks over s then depth z (plane 0 the incident wave),
    opening on the last frame; size checked × positions. Each position is
    shown with its probe at the centre of the (periodic) tiled cell, rolled
    by whole pixels (user, 2026-12-11), so the frames along s don't move;
    `wave.npy` keeps the waves as computed. The form has the
    same *Point / Line* switch (typed: its point has no Pick either).
    `ProbeLine`, `line_positions`, `position_axis` live in `runs.py`.
  - Built and checked (2026-12-11): CBED and Wavefunction lines on 8768 in
    MoS2 features (an 8-position CBED line; a 4-position probe line, 64
    frames s × z, 8 s); real abTEM: each line position equals a
    single-position run (wave and intensity scale).
- *Example: probe channelling in Si [110]* (2026-12-11, user; after the
  abTEM-legacy notebook `probe_propagation_Si.ipynb`), project
  `examples/abtem/Si channelling`: model [110] × (2, 2, 132), 15.4 × 10.9 ×
  1014 Å; potential 0.05 Å, 0.384 Å slices, Kirkland, no phonons; probe 200
  kV, 10 mrad, Δf 450 Å, Cs 1 mm on a Si column, kept at every slice (2642
  planes). The Cross-section tab (2D, a thin slab through the column) shows
  the probe channelling. Differs from the notebook: 0.05 Å sampling (under 2 GB), no
  focal spread. Not built: intensity vs depth on chosen columns.
- *PACBED* on a pixelated run's 4D-STEM data (`POST /patterns/{id}/pacbed`):
  the mean over every scan position, computed in the plugin from the lazily
  loaded patterns, an image under it (label *PACBED*) with the same calibration.
- Checked: SAED equals abTEM's own patterns of the same exit wave; the
  brightest spots of Si [001] with the direct beam blocked sit at 220,
  |g| = 2√2/a.
- Later: a non-square cell keeps its two k samplings (no `interpolate("uniform")`);
  CBED with a swept CTF.

### Phase 6: STEM imaging and quantification

- Built (following the STEM quickstart and the scan and detect walkthrough):
  *STEM* on a Potential (job): probe (energy, convergence, defocus, Cs),
  lateral tiling (cell ≥ 20 Å by default, scan stays over the model's cell),
  scan region as fractions of the cell, scan sampling (Nyquist by default;
  a *Nyquist* button writes the probe's Nyquist sampling into the field, as
  the scan and detect walkthrough's `probe.aperture.nyquist_sampling`),
  radial bin, detectors: a list the user builds (as the 4D-STEM aperture
  groups), starting empty; *+ Detector ▾* adds BF 0–α, ABF α/2–α, ADF
  α–max, MAADF 50–120, HAADF 90–200 mrad or a Custom one named by the user;
  double-click renames, × removes; angles not typed follow the convergence;
  outer angles clipped to the simulated maximum and refused before running
  if beyond it. The list is kept per potential while the page is open. The
  host passes plugins the app's `ContextMenu`. *Add detector* on a run uses
  the same list and menu: the run's detectors first, as they are (`GET
  /stems/{id}/detectors`: those its images are of now, so one deleted is
  gone; the menu marks the presets it has), then the ones to add, integrated
  together with *Add detector(s)*; the run stays selected. The run's Info
  lists the same.
  A `FlexibleAnnularDetector` keeps the polar data (`runs/<id>/polar.npy`)
  out to the sampling's limit (the antialias angle), so the STEM process sets
  no detectors (since 2026-12-09; the form shows the range kept,
  *Scattering kept 0–N mrad*): a run is the **STEM** object alone, and its
  *Generate image* process (the detector list with presets, as *Add detector*
  was) integrates any annuli within it from the saved data
  (`integrate_radial`), an image each under the run. The run route still
  takes `detectors` (made with the run) for scripts.
  **Detector** (2026-12-09): *Annular* (the flexible one above), *Segmented*,
  or *Pixelated* (4D-STEM, below). Segmented
  (`SegmentedDetector`): the annulus *Inner*–*Outer* (mrad; outer empty =
  the probe's convergence) cut into *Rings* (1–8) and *Segments* per ring
  (1–32), segment A from *Rotation* (°) counter-clockwise from +kx (abTEM
  bins φ = atan2(ky, kx) − rotation; ky up, as the images show y). Starts as
  one ring of four quadrants over the bright-field disc (as for DPC). A
  schematic under the settings draws the segments (A, B, … or 1A, 1B, … with
  more rings; alternate tints), the bright-field disc (dashed) and the
  sampling's limit (dotted, when close; else in its caption), redrawn as the
  settings change. A segmented run keeps `segments.npy` ([x, y, ring,
  segment]; no polar data, so no *Generate image*) and makes one stack of its
  segments under the run, ring by ring (4g, badge *Segments*; the frames'
  titles "Segment 1A 15–27.5 mrad, 30–90°"), blurred by the CTF's source
  size like annular images; *Source size and noise* works on it. Checked: the
  worker's segmented scan on Si [110] (1 × 4, 5–40 mrad at 20 mrad: 94 % of
  the beam in the four segments; each image = its segment). With 4 segments
  per ring, the stack carries the detector record (`Detector.frame_segments`
  = ring × 4 + k per frame, `rotation` θ = −(rotation + 45°) mod 360,
  `mirror` true), so the core *DPC / iDPC* process takes its frames as it
  takes Velox quadrants (`plan/phase-imaging.md` 4.26d). Checked on Si STEM (1 × 4,
  0–44.5 mrad): least curl gave 315.6° mirrored against the recorded 315°.
  **Pixelated** (2026-12-09, `PixelatedDetector(max_angle)`; *Largest angle*,
  empty = the sampling's limit): the worker saves the patterns
  ([x, y, kx, ky]); when the cell isn't square abTEM's
  `interpolate("uniform")` makes the pattern pixels square (the 4D-STEM
  tools take one scale). The plugin writes them as `patterns.hspy` in the
  run folder: [y, x | ky, kx], rows from the top as the run's images (ky up
  on screen, so pattern and image directions agree), k in 1/Å with 0 at the
  undeflected beam, beam energy and convergence recorded. A "4D-STEM 0–X
  mrad" object (badge *4D-STEM*) under the run loads it lazily and has the
  core 4D-STEM view and processes. Saved analyses link to the file
  (core `Dataset.backing`; stored instead once the data is changed in the
  app). The run summary shows the pattern size and mrad per pixel; the size
  limit (2 GB) counts the patterns. Checked on the MoS2 walkthrough
  (`examples/abtem/MoS2 scan and detect`): patterns identical to abTEM's
  `PixelatedDetector(max_angle=200)` after `interpolate("uniform")`
  (7 × 11 × 156 × 155, 5 s).
  **Run on** (2026-12-13): *Processor* (default) or *GPU* (an NVIDIA card), for
  every detector, phonons and PRISM; shown when there is a card. The choice
  stays for all potentials while the page is open, and a run's Info says *Run
  on GPU*. Set up once in Settings › Plugins (or a model's *abTEM*): *Set up
  GPU* adds CuPy and NVIDIA's libraries (`engine.GPU_PACKAGES`, 1.2 GB) to
  abTEM's environment (`POST /engine/gpu`, `setup_env.py gpu`), lays out
  NVIDIA's compiler in its `cuda` folder as numba looks for it (`CUDA_HOME`),
  and tries a small scan on the card (`gpu-ping`) before writing
  `.gpu-ready`. If it fails, abTEM goes on computing on the processor. Needs
  driver 580 or later. Tried on Windows only; the Linux layout is untested.
  The worker (`stem.py` `_multislice`) takes one phonon configuration at a
  time and puts as many positions in a batch as fit the card, at most 64. Its
  memory is limited to 90% of what is free (`GPU_SHARE`): past it Windows
  goes on in the computer's memory, many times slower. A batch that doesn't
  fit is halved; a run that can't fit is refused before it starts
  (`gpu_bytes`). On an RTX 3060 Ti, SrTiO3 39 Å thick: 5 ms per position at
  640² (processor: 129 ms), 26 ms at 1280² (1.0 s), 0.13 to 0.2 s at 2560²
  (4.5 s); HAADF within 0.04% of the processor's. The *Speed* row is hidden
  on the GPU: it is measured on the processor. HRTEM, wavefunctions and
  potentials still run on the processor.
  **Algorithm** (2026-12-12): *Multislice* (default) or *PRISM*, chosen for
  each run, for every detector. PRISM (`worker/stem.py` `_prism`, abTEM's
  `SMatrix`) takes the probe's plane waves through the potential once, then
  adds them up for each position (aberrations enter there). Not a default or
  an app setting: it wins only when the positions clearly outnumber the plane
  waves (≈ π(α/λ)² × the tiled area), which one cell of a tiled model rarely
  does. The form estimates this (*Plane waves*, *Speed*: a position costs
  about 1/8 of a plane wave) and says in Multislice when PRISM would be
  faster. At *Interpolation* 1 (default) the result is multislice's
  (≤ 1e-5 of the largest value, phonons and aberrations included; a test
  checks it). Interpolation f uses 1/f² of the waves in a window of 1/f of
  the cell: faster, but with a 16 Å window the worst HAADF pixel (60–100 mrad)
  was 57–94 % off; the grid must divide by f. The matrix is held in memory
  (`prism_bytes`; 6 GB for 31 Å at 20 mrad, 0.06 Å): a run needing more than
  is free is refused (`ctx.free_memory`). Built and reduced in batches here
  rather than by `SMatrix.scan`, which computes all phonon configurations at
  once (4.1 GB against 0.6 GB for four of them) and shows no progress.
  *Source size and noise* on an image tiles it (x × y repeats of the periodic scan,
  `Images.tile`), interpolates, blurs (Gaussian σ, Å) and adds Poisson
  noise (dose e⁻/Å², typed e.g. `1e6`) as a new image. Each setting has a
  slider beside its box (dose on a log scale); as they change, a preview
  (`POST /stem-images/{id}/preview`: the same steps, not kept) replaces the
  image in the viewer, or sits beside it with *Compare*
  (`host.setImagePreview`). With no seed typed, one random seed drawn when
  the form opens is used for the preview and for Apply, so the image made
  has the noise previewed. *Apply to all (N)* (on a detector image of a
  run, not a post-processed one) makes the same for every detector image of
  the run (`POST /stem-images/{id}/post-all`, saved once; `GET …/siblings`
  lists them); with a dose each gets its own seed (seed + 0, 1, 2, …; this
  image's the one previewed), so the detectors' noise is independent.
  Frozen phonons averaged. Code in
  `stem.py`, `worker/stem.py`, `frontend/src/stem.js`. Checked: integration
  from the polar data = `AnnularDetector` (≤ 2.4e-7); Si [110] HAADF peaks
  within 0.11 Å of the projected columns.
- Scan area on the potential (built 2026-12-07): while *STEM* is open, the
  scan region is a red translucent rectangle on the potential's view, moved
  (drag inside) and resized (edges, corners) there, kept within the cell; it
  and the *Scan from/to* fields follow each other (fractions, 3 decimals; y
  counted from the bottom, as the view shows y up). Core: the plugin host's
  `addViewRect`, `useViewRect`, `getViewRect`, `setViewRect`
  (`frontend/src/plugins/viewRects.tsx`), drawn and dragged in
  `LayeredViewer` (single view and the base panel of the grid). Kept in the
  browser only: a page reload starts again from the whole cell.
  *Periodic unit* sets the scan to the smallest area that tiles the cell,
  0 to 1/kx × 1/ky, as the scan and detect walkthrough scans one MoS₂ cell
  of a 5 × 3 model (`end=[1/5, 1/3]`, `endpoint=False`). kx, ky are the
  largest k for which a shift of the model by its length / k along x (or
  y) takes every atom onto one of the same element (`models.periods`, `GET
  /potentials/{id}/periods`); this finds centrings the orthogonal cell
  misses (Si [110]: 4 × 2 for a 2 × 2 model, 3.84 × 5.43 Å). Randomly
  filled sites give 1 × 1.
- Probe from a CTF (built 2026-12-07): STEM's probe is a CTF of the project
  with an aperture (*Probe*, as HRTEM's CTF), its energy, aperture as the
  convergence, defocus, Cs, C5 and twofold astigmatism (`StemSettings.ctf`;
  the run keeps `ctf_settings`); scan settings stay in STEM. The scan uses
  the coherent probe; the CTF's source size then blurs every detector image
  (abTEM's `Images.gaussian_filter`, as the quickstart; the run's
  `source_size`, applied to detectors added later too), while the polar data
  stays coherent. The focal spread is not applied to the scan. A CTF's probe in vacuum (the worker's `probe`) is a
  **PSF** image under the CTF (`POST /ctfs/{id}/psf`: made on first use,
  redrawn in place, by the Probe tab live and by the CTF when it saves), in
  the main viewer: |ψ|² (coherent) or the effective point spread function
  (averaged over the focal spread as the HRTEM focal series, 7 defoci
  within ±1.5σ, then blurred by the CTF's new *Source size*, σ Å). With a
  CTF or its PSF focused, a bar under the viewer (where a stack's slider
  is) has *CTF / PSF / Both* (what it shows; Both is the grid, side by
  side: host `showDatasets`, `useSelection`, `addViewerControl`); it draws
  the PSF. The PSF has no row of its own in the dataset pane (user,
  2026-12-10: one line per CTF; core `host.addUnlisted`, the CTF's row is
  highlighted while its PSF is shown, and the PSF's Info tab shows the CTF's
  parameters). The **Probe** tab (on the CTF and on its PSF) has *Coherent /
  Effective* (the PSF image's form), the radial profiles of both, FWHM and
  d50 (coherent → effective). The PSF's contrast is redone each time it is
  redrawn (`plugin.recontrast`: the core's contrast version then includes
  `data_rev`). The CTF image is complex (abTEM's `to_diffraction_patterns`)
  and the coherent PSF is the probe's complex wave ψ (Σ|ψ|² = 1), both drawn
  as the CTF walkthrough shows them: phase as colour (`phase`), magnitude as
  brightness (core 4.26e); the effective PSF stays an intensity (`inferno`). Grid: ~10
  pixels across 0.51 λ/α, 4 × its radius wide (10–400 Å, ≤ 1024²); the
  image is the middle 3 × d50, binned to ≤ 256². Checked: 300 kV, 33 mrad,
  Δf 54.3 Å, Cs 10 µm gives FWHM 0.30 Å, d50 0.64 Å, the same on 20–80 Å
  grids. Images made with a CTF are out of date only when settings that
  form them change (not its range, profile angle, Cc, ΔE or source size).
- Still to do (not now): a tiled run without frozen phonons repeats the
  stored Potential's slices (as the wavefunction run's `CrystalPotential`)
  instead of rebuilding the larger potential from the model's atoms
  (`worker/main.py` `_potential`); with phonons it keeps rebuilding, so each
  repeat has its own displacements.
- Still to do: run kemstem on simulated STEM images and check against the
  model's atom positions in the app.

### Phase 7: 4D-STEM and DPC

- Pixelated and segmented detectors, memory-mapped 4D results, virtual detectors.
- Segmented output feeds the existing DPC/iDPC process.

### Phase 8: compare with experiment

- Match calibration, compare a simulated and a measured image across workspaces,
  fit thickness and defocus from a simulated series.

### Phase 9: advanced, as needed

- PRISM (built, see Phase 6), core-loss EELS maps (feeding the EELS tools), remote runs over SSH,
  NVIDIA GPU (STEM: built, see Phase 6), DFT potentials via GPAW.

## 6. Decisions for the user

1. **Project on disk (decided 2026-11-23):** a folder holding the analysis file,
   structures and runs.
2. **Repository:** one repo with a separate package (recommended), or a separate
   repo now.
3. **Worker env:** a dedicated env (recommended), or abTEM in the main env with
   zarr upgraded.
4. **Structure viewer without abTEM:** the plugin's thin part depends on ASE, so
   CIF viewing works without the abTEM env or a worker (recommended). ASE is not
   part of the zarr clash. The alternative is parsing in the worker, which makes
   every CIF view depend on the full abTEM install.
5. **First simulation mode:** HRTEM is the simplest path. STEM could come first
   since it is closest to the current atomic-resolution work.
6. **Before core changes:** the working tree holds a large uncommitted change
   touching the files the plugin host edits (`app.py`, `ProcessPanel.tsx`), so
   it should be committed first.
7. **Licence:** still open, and it now also covers the plugin.
8. **Test structures (decided 2026-11-23):** STO in `examples/abtem`. Low-symmetry
   structures are set aside.
