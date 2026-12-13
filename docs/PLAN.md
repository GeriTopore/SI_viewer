# SI Viewer — architecture and first-draft plan

A desktop-feeling app for browsing STEM data (images, image stacks, EDX/EELS
spectrum images) and processing EDX spectra with HyperSpy + exSpy.
EDX on ThermoFisher Velox `.emd` comes first; EELS later.

## 1. What the example data tells us

`0016-20261105_1651_13.0_Mx_HAADF.emd` (60 MB, Spectra 300 kV, Velox 3.27):

| Item | Type | Shape |
|---|---|---|
| EDS spectrum image | `EDSTEMSpectrum` | 256 × 256 × 4096 (uint16, 512 MB dense), 122 frames |
| Sum spectrum | `EDSTEMSpectrum` | 4096 |
| HAADF | `Signal2D` | 256 × 256 (+ a 122-frame stack acquired with the SI) |
| Velox element maps (Bi, C, Mn, O, Ti, Cu, Fe) | `Signal2D` | 256 × 256 |

Elements stored in the file: C, O, Ti, Mn, Fe, Cu, Bi. Pixel size: 0.0306 nm.
Energy axis: 5 eV/channel, offset -0.48 keV.

**Load blocker found:** `hs.load()` fails with "not a supported EMD file".
This Velox version writes `{"format": "VeloxLite", "version": "13"}`, and
RosettaSciIO 0.14 only accepts `Velox` / `DevelopersKit`
(`rsciio/emd/_api.py::is_EMD_Velox`). If the check also accepts `VeloxLite`,
the existing `FeiEMDReader` loads everything correctly. The app ships a small
loader shim that does this. It also tests whether rsciio 0.15 already fixes it,
and the issue should be reported upstream.

Measured timings (hyperspy env, this Mac):

| Operation | Time |
|---|---|
| Lazy open, all signals | 3.8 s |
| Full SI load into RAM | 2.1 s |
| Sum spectrum over a 30 × 30 ROI | 1.6 ms |
| Energy-window map (40 channels) | 3 ms |
| Whole-SI sum | 108 ms |
| `create_model` + `fit` on the sum spectrum (7 elements) | 1.7 s |
| Line-intensity maps for the full SI (no background) | 0.17 s |

Takeaway: keep the SI in RAM on the backend and send only small results
(spectra, maps, profiles) to the frontend. Cursor and ROI updates then fit
easily inside one animation frame. Only per-pixel model fitting needs a
background job.

## 2. Architecture (recommended)

```
┌──────────── Frontend (React + TypeScript, Vite) ────────────┐
│ Dataset list │ Image/Navigator view │ Spectrum plot │ Panels │
│  WebGL2 image renderer + SVG overlay (cursor, ROIs, lines)   │
│  uPlot spectrum/profile plots, Zustand state                 │
└──────────────┬───────────────────────────┬───────────────────┘
       REST (JSON commands,         WebSocket (cursor/ROI stream,
       binary array payloads)       job progress)
┌──────────────┴───────────────────────────┴───────────────────┐
│ Backend (Python, FastAPI + uvicorn, same process as HyperSpy) │
│  Session: open files → signals (lazy until selected)          │
│  io/emd.py (VeloxLite shim) · processing/ (rois, maps,        │
│  eds_fit, quant, profiles) · jobs (thread pool + cancel)      │
└───────────────────────────────────────────────────────────────┘
```

Why this stack:
- **Python backend in-process with HyperSpy.** All exSpy features (models,
  background windows, calibration, quantification, PCA) are available directly.
  No reimplementation.
- **Web frontend.** A modern, responsive UI. WebGL keeps image contrast and
  colormap changes on the GPU, with no round trip. uPlot draws 4096-point
  spectra at 60 fps, where Plotly feels sluggish.
- **Binary transport.** Images and spectra travel as raw `Float32Array`
  buffers with a small JSON header (shape, axes, units), not as JSON lists.
- **Desktop wrapper later.** The app first runs as `si-viewer` and opens the
  browser at `localhost`. Then it is wrapped with **pywebview**: one Python
  process, a native window, and native file and folder dialogs. Tauri or
  Electron can be considered if it is ever distributed widely.

Alternatives considered: PyQt + pyqtgraph is fast and single-language, but
harder to make look modern and polished. Panel/Bokeh and Jupyter widgets feel
clunky for this kind of interaction. napari is image-centric and awkward for
spectra.

## 3. Repository layout

See [AGENTS.md](../AGENTS.md).

## 4. Features — first draft

Each feature area has its own file under `plan/`:

| § | Section | File |
|---|---|---|
| 4.1 | Loading and dataset list | [plan/viewer.md](plan/viewer.md) |
| 4.2 | Visualisation | [plan/viewer.md](plan/viewer.md) |
| 4.3 | Cursor and area spectra (SI) | [plan/viewer.md](plan/viewer.md) |
| 4.4 | Element maps from the periodic table (M3, prioritised) | [plan/edx.md](plan/edx.md) |
| 4.5 | Pre-processing tab and FFT (M5, done) | [plan/preprocessing.md](plan/preprocessing.md) |
| 4.6 | EDX fitting and quantification (exSpy) | [plan/edx.md](plan/edx.md) |
| 4.7 | Line profiles (M6, done) | [plan/viewer.md](plan/viewer.md) |
| 4.8 | Saving and shortcuts (M7, done) | [plan/datasets-and-projects.md](plan/datasets-and-projects.md) |
| 4.10 | Drift correction of image stacks (M9, planned) | [plan/preprocessing.md](plan/preprocessing.md) |
| 4.11 | EELS spectrum images (M10, in progress) | [plan/eels.md](plan/eels.md) |
| 4.12 | Grid and merged views, split bottom pane (M11, done) | [plan/viewer.md](plan/viewer.md) |
| 4.13 | In-situ EELS series (M12, in progress) | [plan/eels.md](plan/eels.md) |
| 4.14 | Experiments: a folder opened together (done) | [plan/datasets-and-projects.md](plan/datasets-and-projects.md) |
| 4.15 | EELS element maps by model fitting (M13, in progress) | [plan/eels.md](plan/eels.md) |
| 4.16 | Dataset pane as a tree; one list of fitted maps (M14, done) | [plan/datasets-and-projects.md](plan/datasets-and-projects.md) |
| 4.17 | Grid panels arranged by hand (M15, done) | [plan/viewer.md](plan/viewer.md) |
| 4.18 | One workspace per loaded dataset (M16, done) | [plan/datasets-and-projects.md](plan/datasets-and-projects.md) |
| 4.19 | Undo a deletion (M17, done) | [plan/datasets-and-projects.md](plan/datasets-and-projects.md) |
| 4.20 | Saving an analysis as a project (M18) | [plan/datasets-and-projects.md](plan/datasets-and-projects.md) |
| 4.21 | Decomposition of spectrum images: PCA (M19), then BSS and diffusion maps | [plan/decomposition-and-fitting.md](plan/decomposition-and-fitting.md) |
| 4.22 | Focus mode (M20, done) | [plan/viewer.md](plan/viewer.md) |
| 4.23 | Curve fitting (M21, planned) | [plan/decomposition-and-fitting.md](plan/decomposition-and-fitting.md) |
| 4.24 | Background jobs flap (built) | [plan/viewer.md](plan/viewer.md) |
| 4.25 | Atomic-resolution images with kemstem (M22, in progress) | [plan/atomic.md](plan/atomic.md) |
| 4.25b | Masks from images (general) | [plan/preprocessing.md](plan/preprocessing.md) |
| 4.26 | Showing and analysing column results (design, M22e onwards) | [plan/atomic.md](plan/atomic.md) |
| 4.26b | Process pane split (built) | [plan/viewer.md](plan/viewer.md) |
| 4.26c | Propagating changes downstream (built: EELS and 4D-STEM, `ui-features`) | [plan/datasets-and-projects.md](plan/datasets-and-projects.md) |
| 4.26d | DPC / iDPC from any segmented detector (built, `abtem-plugin`) | [plan/phase-imaging.md](plan/phase-imaging.md) |
| 4.26e | Complex images: phase as colour, magnitude as brightness (built, `abtem-plugin`) | [plan/viewer.md](plan/viewer.md) |
| 4.27 | Ideas from ptycho-quant-analysis (not planned yet) | [plan/phase-imaging.md](plan/phase-imaging.md) |
| 4.27b | Ptycho objects and the 3D view (built, `ui-features`) | [plan/phase-imaging.md](plan/phase-imaging.md) |
| 4.27c | Ideas from tomviz for Ptycho data (not planned yet) | [plan/phase-imaging.md](plan/phase-imaging.md) |
| 4.28 | Structures from the Materials Project (built) | [plan/datasets-and-projects.md](plan/datasets-and-projects.md) |
| 4.29 | Settings window (built) | [plan/datasets-and-projects.md](plan/datasets-and-projects.md) |
| — | Line scans cut from a spectrum image (built) | [plan/datasets-and-projects.md](plan/datasets-and-projects.md) |

### 4.9 Later (not in the first draft)
PCA/NMF denoising (`decomposition`), drift correction of EDS spectrum images (applying
the HAADF stack's shifts to the EDS frames, see 4.10), batch processing
recipes across files, and saved sessions.

**Per-frame EDS from Velox `.emd`.** The EDS spectrum stream keeps every
frame (e.g. 122 frames of 256 × 256 × 4096); RosettaSciIO reads a frame
range summed (`first_frame`, `last_frame`, ~0.1 s) or every frame lazily
(`sum_frames=False`). Treated as an in-situ series (§4.13), with the same
UI: the frame slider and frame ranges, time scans, and the aligned sum with
the simultaneous HAADF stack's shifts; frames read from the stream on
demand (single frames are sparse, ~0.2 counts per pixel).

## 6. Milestones

| # | Deliverable | Status |
|---|---|---|
| M0 | Repo scaffold, `environment.yml`, `load_emd` with the VeloxLite shim and pytest on the example file, FastAPI skeleton, Vite app shell, `si-viewer` command | Done |
| M1 | Dataset list and loading; image and stack viewer; SI navigator + sum spectrum; manual axis calibration | Done |
| M2 | Point cursor, area ROIs, energy-span maps, X-ray line markers, periodic table | Done |
| M3 | Element maps from the periodic table: ticking an element computes its map (window + background) into the dataset pane, unticking removes it, maps can be deleted from the pane (unticking the element); map options (background, width, binning) | Done |
| M4 | Background (windows + model), model fit + calibration, quantification, per-pixel fitted maps as a job | Done |
| M5 | Pre-processing tab (right side): non-destructive filters (Gaussian/median/box blur) for images and maps; binning and spectral smoothing for spectrum images; live FFT of the viewer with d-spacing readout | Done |
| M6 | Line profiles for images and SIs (intensity and element profiles) | Done |
| M7 | Export, keyboard shortcuts, polish | Done |
| M8 | pywebview desktop window and installers (deferred until the features are complete) | |
| M9 | Drift correction of image stacks with rigidregistration, as a guided workflow in the viewer: Frames + Fourier mask (M9a, done), Peak finding + Shift matrices (M9b, done), Result + Apply (M9c, done), extras (M9d) | In progress |
| M10 | EELS: line scans and `.dm5` (M10a), EDS or EELS detection (M10b), low-/core-loss pairs (M10c), ZLP alignment, thickness and deconvolution (M10d), background removal and edge maps (M10e) | In progress (M10a–c done; M10d: thickness, ZLP alignment and deconvolution built) |
| M11 | Grid / Merged views for images and maps (M11a, done), split pane under the image (M11b, done) | Done |
| M12 | In-situ EELS series from `.dm4` + `.raw`: reader (M12a), frame browsing (M12b), time scans (M12c), sum frames with drift correction (M12e) | In progress (M12a–c done) |
| M13 | EELS element maps by fitting edges with cross-sections: edges in the periodic table (M13a), fit one spectrum (M13b), per-pixel maps (M13c) | In progress |
| M14 | Dataset pane as a tree of datasets and their results (M14a); one list of fitted maps with a Counts / at% switch (M14b) | Done |
| M15 | Grid panels arranged by hand: drag by the top edge into a row or a new row; PNG export follows | Done |
| M16 | One workspace per loaded dataset: entering one brings back what it showed | Done |
| M17 | Undo a deletion (⌘/Ctrl Z): datasets, regions, line profiles, FFT boxes | Done |
| M18 | Save and open an analysis (HDF5 project, HyperSpy-readable): in place / new dataset for operations (M18a), save and open (M18b), stored arrays and checks (M18c), embedding and relinking (M18d) | Done (choosing which datasets to store set aside) |
| M19 | Decomposition of spectrum images: PCA with denoising (M19a), blind source separation (M19b), diffusion maps (M19c) | In progress |
| M20 | Focus mode (Shift F) over a blurred interface: the spectrum pane with the right-hand pane and a navigator flap; the datasets pane as a processing tree (§4.22) | Done |
| M21 | Curve fitting with HyperSpy's `Model1D`: model on one spectrum (M21a), placing peaks and twins (M21b), every pixel (M21c), optimizers, losses and linear fitting (M21d), expression and pattern components, stored models (M21e), SAMFire and big data (M21f) (§4.23) | In progress (M21a, M21b but excluded windows, M21c but line scans and per-pixel active components) |
| M22 | Atomic-resolution images with kemstem: FFT peaks (M22a), Fourier filtering and strain (M22b), local wave fitting (M22c), columns and sublattices (M22d), neighbourhoods and measurements (M22e), periodic lattice displacements (M22f) (§4.25) | In progress (M22a, M22b done) |

## 7. Verification
- **Backend:** pytest against the example `.emd`: signal kinds and shapes,
  that the ROI sum equals a NumPy reference, that fit intensities are within
  tolerance of `get_lines_intensity`, and that the profile length matches the
  geometry.
- **Performance tests:** cursor spectrum under 10 ms; window maps for the
  256 × 256 × 4096 SI under 50 ms.
- **Frontend:** component tests (Vitest) plus a scripted run in a browser:
  load the example, move the cursor, draw an ROI, fit, draw a profile.
