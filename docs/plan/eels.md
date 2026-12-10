# Plan: EELS

Part of [the plan](../PLAN.md). Sections keep their numbers from it.

### 4.11 EELS spectrum images (M10, in progress)

**Example data** (`examples/`):

| File | Navigation | Energy | Notes |
|---|---|---|---|
| `STEM SI_EELS Spectrum Image_summed.dm4` | 120 × 120 | 3456 ch, 362–673 eV (0.09 eV) | Core loss only. GIF Continuum K3 HR, 300 kV, α 2.68 / β 55.41 mrad. A "Summed" image of a parent SI's frames (drift-aligned in GMS). `SI.Acquisition` has the date, start/end time and the survey image's ID and rectangle. |
| `CuZn_EELS_mapping_tutorial.hspy` | 40 × 50 | 162 ch, 700–1988 eV (8 eV) | Core loss only (Cu, Zn L edges), 200 kV. |
| `LSMO_linescan.hspy` + `LSMO_linescan_low_loss.hspy` | line scan, 40 points (3.2 nm) | 586 ch, 428.5–721 eV / 1024 ch, −50–461.5 eV | A core-loss / low-loss pair. Titles end in "(high-loss)" / "(low-loss)" (from the original .dm3 names). No date or time, no role marker. |
| `STEM SI_EELS HL SI_summed.dm4` + `STEM SI_EELS LL SI_summed.dm4` | 96 × 415 | 3456 ch each (550 MB each) | A dual-EELS pair, 300 kV. The low loss's zero-loss peak is at −3.15 eV. The tags `EELS.Acquisition.Is dual acquire low-loss` (1 / 0) and `Dual acquire sibling.Unique Image ID` (the other file's `Processing…Parent.Unique Image ID`) tie them together. |

All of them have `signal_type = "EELS"` in their metadata, so HyperSpy loads
them as `EELSSpectrum`.

**Where we are.**
- `.dm3`, `.dm4` and `.hspy` already open.
- The 2D EELS SIs get the generic SI viewer (navigator, spectra, ROIs,
  profiles). EDS features stay off because they need `signal_type` EDS.
- Line scans (1D navigation) are classed as "other" and can't be viewed.
- `.dm5` isn't read by RosettaSciIO 0.15 (open issue
  hyperspy/rosettasciio#315).

**M10a: reading.**
- **Line-scan SIs:** a spectrum image with one navigation axis. The
  navigator is an image of energy (x) against position (y), as GMS shows
  them. Click a row for its spectrum, or drag over rows to sum them.
- **`.dm5`:** a reader of our own in `si_viewer/io/dm5.py` (DM5 is HDF5),
  like the VeloxLite shim. It sets the calibrations, puts the DM tags in
  `original_metadata` and maps them to `metadata` the way RosettaSciIO's DM
  reader does. Needs a sample file. Add `.dm5` to the supported suffixes and
  `.gitignore`.
- **EELS SIs in memory:** load them into RAM under `SI_IN_MEMORY_LIMIT`, as
  EDS SIs are. The .dm4 opens lazily today.
- **Tests:** `conftest.py` finds files in `examples/`, with one fixture per
  file (skipped when missing). Check each EELS example's kind, shape, energy
  calibration and signal type.

**M10b: EDS or EELS.** Each SI and spectrum gets a `technique` (EDS, EELS or
unknown), from, in order:
1. `metadata.Signal.signal_type` (EDS_TEM / EDS_SEM / EELS), set by the
   Velox, DM and hspy readers;
2. the DM tag `Meta Data.Signal`;
3. the energy axis: named "Energy loss" → EELS; in keV from about 0 → EDS.

When it's unknown, or the guess is wrong, a *Signal type* choice in the
Info tab sets it (`set_signal_type`, so exSpy's class follows).

The technique decides what is offered:
- **EDS only:** X-ray lines, periodic-table maps, the Quantify tab, the
  maps computed on opening.
- **EELS only:** the EELS tools (M10d).
- **Both:** navigator, ROIs, spectra, profiles, filters, rebinning, export.

**M10c: low loss and core loss.** No role guessing: a role comes from the
file's metadata when it has a marker, else the user says.
- **Role:** every EELS SI is *low loss* or *core loss*, with a `role_source`:
  - `metadata`: DM's `EELS.Acquisition.Is dual acquire low-loss` tag (1: low
    loss, 0: core loss);
  - `user`: the LL / HL switch on the *Loss* row of the Info tab, beside
    where the role came from;
  - `default`: no marker, so core loss.

  The dataset list tags them LL / HL. Switching the signal type to EELS reads
  the metadata role again; leaving EELS clears it. Only tags are read, never
  spectra. A low loss is what unlocks the low-loss tools (M10d).
- **Link groups:** linked SIs form a group of two or more. A group has at
  most one low loss, and any number of core losses (a dual acquisition plus
  more core-loss ranges). Roles don't decide whether SIs can be linked, only
  the scan. They need:
  - the same navigation shape and scale (within 1 %, same units);
  - the same beam energy, where both give one.
- **Linking is the user's call:** nothing is linked automatically. Opening a
  file only reads each EELS SI's role (no names, DM tags or IDs are matched),
  however well two SIs seem to fit. Right-click → *Link with…* lists every
  compatible SI (its role, and whether it's in another group); picking one
  moves this SI into that SI's group (or makes a group of the two).
  *Unlink* leaves the group (a group of one dissolves). A group that would
  get a second low loss is refused. Switching a member to LL is refused too
  when the group has one.
- **Viewer:**
  - The pane under the image gets one tab per group member, including the
    shown one: *Low loss*, and *Core loss* (or its energy range, e.g.
    "430–1640 eV", when there are several core losses). Each has its own
    energy axis, at the same cursor and ROIs. The tabs keep their ids when
    another member is shown, so the split stays. They show one at a time
    or two side by side (the split
    pane). A line scan's image follows the focused tab.
  - Unlinked SIs keep the single *Spectrum* tab. Any member can be viewed alone.
- **Processing:** rebinning and spatial filters apply to every member of a
  group, so their pixels keep matching. Rebinning uses the same factors for
  all, energy included; a factor too large for any member rebins none.
- **Backend:** `Session.eels_groups` maps a group id to its members, and
  `Dataset.eels_group` says which group a dataset is in. The summary gets
  `eels: {role, role_source, linked, beam_energy, convergence_angle,
  collection_angle}`: `linked` has the other members' ids (low loss first,
  then core losses by energy offset), and the angles come from the metadata
  and are editable in the Info tab, since thickness and deconvolution use
  them. API: `GET …/eels-partners` (link candidates: `{id, title, file_id,
  role, group}`), `PUT …/eels-partner` `{partner_id}` (join its group; null:
  leave), `PUT …/eels-role` `{role}`. Each returns `files`. Rebin, filters and
  signal-type changes return the other members as `partners` and
  `partner_files`.

**M10d: EELS analysis, in progress** (an EELS section in the Process tab). Each step runs
as a job with progress, and its results are new datasets under the SI, like
the fitted maps.
All of these use the low loss of the SI's link group (the one marked or
read as low loss, M10c); they're disabled, with the reason, when the group
has none.
- **Zero-loss alignment** (built): a *Zero-loss alignment* section in the
  Process tab, after Rebin (disabled, "No low loss in its group", otherwise).
  exSpy's `align_zero_loss_peak` on the group's low loss with every linked core
  loss of the same scan as `also_align`, with `calibrate` always on (the peak
  ends up at 0 eV; the core losses' axes move by the same amount, and each is
  cropped on its own axis). Run as a job (progress by phase, cancel); the
  steps are exSpy's, taken apart to keep the shifts.
  - **Options:** *Sub-pixel* (default; cross-correlation within ±3 eV of the
    peak) and *Crop* (default; else the emptied channels are 0).
  - **Overwrites, like Rebin:** the loaded data of the low loss and its core
    losses is replaced (the file is unchanged), with the warning "Overwrites
    the loaded data; the file is unchanged." Not reversible in the app. Each
    gets a `zlp_aligned` entry ("sub-pixel, cropped"), shown as *ZLP aligned*
    in the Info tab. Running it again is allowed (shifts ~0).
  - **Remade:** window maps, thickness and background-removed spectra follow
    the axis (their windows and a fixed threshold move by the mean shift, so
    they stay on the same features; one that leaves the energy range is
    removed); a ZLP shift is removed on rebinning.
  - **Result:** a dataset under the low loss (`origin "zlp-shift"`, "ZLP
    shift", eV): an image for a 2D scan, a profile for a line scan. Replaced
    by a later alignment; deletable.
  - API: `POST …/zlp-alignment {options}` (job; any member of the group;
    400 not EELS / no low loss, 422 bad options). Result `{file,
    partner_files, dataset_id, aligned, shift}`.
- **Thickness** (built): a *Thickness* section in the Process tab, for an
  EELS spectrum image or line scan that is a low loss or linked to one
  (disabled, "No low loss in its group", otherwise). It always works on the
  group's low loss. exSpy's `estimate_thickness`, run on chunks as a job
  (progress, cancel).
  - **Threshold:** *Auto* (default; `estimate_elastic_scattering_threshold` at
    every pixel, with a *Search window*, 10 eV; the `tol` it takes over all
    pixels is found first, so chunking changes nothing; pixels with no
    inflexion get NaN) or *Fixed* (one energy, typed or dragged, snapped to a
    channel). With *Show on spectrum* it is a vertical line on the low-loss
    plot: its own plot or the *Low loss* tab. In Auto it sits at the estimate
    for the summed spectrum; dragging it, in either mode, switches to Fixed.
  - **Output:** t/λ, or *Absolute (nm)* from a typed mean free path or from a
    density (exSpy's Iakoubovskii λ and angular correction, from the beam
    energy and angles in the metadata; Apply is disabled, with the missing
    ones named, if any is absent).
  - **Result:** a dataset under the low loss (`origin "thickness"`, titled "t/λ"
    or "Thickness (nm)"): an image for a 2D scan, a profile along the scan
    (a 1D spectrum dataset on the position axis) for a line scan. Its summary
    has `thickness: {source_id, threshold: "auto" | number, window, output,
    mean_free_path, density, units}`. One per low loss: running again replaces
    it (same id, new revision), and the section shows its settings. It is
    deletable, recomputed when the low loss is rebinned or filtered (removed
    if the settings no longer fit), and removed with its source, when the
    source stops being a low loss or EELS, or when the file closes.
  - **Processed data:** like the maps, it uses the filtered data: spectral
    smoothing on the spectra, the spatial filter on the finished map.
  - API: `POST …/thickness/threshold {window}` (the Auto estimate for the
    summed spectrum), `POST …/thickness {options}` (job; any member of the
    group).
- **Plural-scattering deconvolution** (built): a *Deconvolution* section in
  the Process tab for EELS spectrum images and line scans, always with the
  group's low loss (for a background-removed spectrum image, its source's).
  - **Methods:** *Fourier-log* (the low loss only; optionally keeping the
    zero-loss peak), *Fourier-ratio* (background-removed spectra only; FWHM
    typed or that of the summed low loss' zero-loss peak; power-law
    extrapolation on or off) and *Richardson–Lucy* (iterations; PSF the low
    loss, or its zero-loss peak to sharpen; not on background-removed
    spectra, nor the low loss by itself). A method that doesn't fit the
    dataset is disabled, with the reason.
  - **Zero-loss peak:** the low loss up to a threshold, Auto (per pixel, as
    for the thickness; the summed spectrum's where a pixel has none) or Fixed.
  - **Preview:** with *Show on spectrum*, the deconvolved spectrum of the sum,
    the cursor and each region is drawn dashed over the original (its own
    plot or the linked tab), with the threshold and FWHM used.
  - **Result:** a new spectrum image under the source (`origin
    "deconvolved"`, "<source> (Fourier-ratio)"), with its settings to change
    and *Re-run*. A snapshot: later changes to the source leave it as it is.
    Deletable.
  - Fourier-log and Fourier-ratio are exSpy's (equal to its own calls); the
    power-law extrapolation is done per spectrum, so one with no counts at
    its end doesn't stop the rest. Richardson–Lucy is our own (FFT, every
    pixel at once, PSF normalised so the counts keep their scale).
  - API: `POST …/deconvolution/preview {options, selections}`, `POST
    …/deconvolution {options}` (job), `PUT …/deconvolution` (re-run).

**M10e: background removal** (EELS only; spectrum images, line scans and
single spectra). A *Background removal* section in the Process tab.
- **Two windows on the spectrum:** a *Background* window (the fit range,
  before the edge) and a *Signal* window (the range kept). Both are drawn as
  labelled bands, moved and resized by dragging like energy windows, and
  typed in the section. The background window must end at or before the
  signal window starts.
- **Model:** power law (default), exponential, polynomial (with its order)
  or offset; *Fast* (the closed-form estimate, instant) or *Full*
  (least-squares fit at every pixel).
- **Preview:** each spectrum on the plot (sum, cursor, regions) gets its
  fitted background as a dashed curve over both windows; a *Subtracted*
  toggle shows the remainders over the signal window instead.
- **Apply** runs as a job and saves a new SI under the source: just the
  signal window, background subtracted, titled by its signal window
  ("635–680 eV, bg removed"; it can be renamed). Several removals (one per edge) give several SIs.
  - For the power law its exponent *r* is saved as a map under the new SI,
    to show where the fit fails.
  - Selecting the new SI shows its settings; changing them and *Re-run*
    replaces it in place.
  - Rebinning the source recomputes its background-removed SIs.
- **Log fit** (power law and exponential): *Fast | Log | Full*; Log is a
  linear least-squares fit of ln I to ln E (or E), every pixel at once;
  channels without counts are left out.
- **LBA** (spectrum images and line scans): each background-window channel
  is smoothed across the scan by a Gaussian (FWHM in px), each pixel's
  window scaled back to its own mean, then fitted; the fit is subtracted from
  the raw spectrum. The cursor's preview uses its neighbourhood's LBA.

**M10e: later.**
- Edge maps from the periodic table using exSpy's EELS edges (the EELS
  version of M3).
- `EELSModel` fitting with the low loss for quantification.
- Spike removal.

**Verification on the examples.**
- **Detection:** all the EELS files are classed EELS; the Velox `.emd` SI
  is classed EDS.
- **Dual-EELS .dm4 pair:** the roles come out low loss / core loss from the
  metadata, without reading a spectrum. Opening them links nothing; *Link
  with…* does.
- **LSMO pair:** opening links nothing; link it by hand. Both are core loss
  until the low loss is marked by hand. Its thickness map and Fourier-ratio result
  equal exSpy's own calls on the same signals.
- **LSMO line scan:** it is viewable, with spectra at single points and
  over ranges of rows.
- **CuZn and the older .dm4:** core loss (by default) with nothing linked;
  *Link with…* offers nothing; the EELS tools that need a low loss are
  disabled, with the reason given.

**Open questions.**
- EDS tests: the only `.emd` in `examples/` is a HAADF stack. Which EDS SI
  `.emd` should the tests use?
- A `.dm5` sample.

### 4.13 In-situ EELS series (M12, in progress)

Gatan in-situ acquisitions (GMS 3.61 and later) save, per detector, a `.dm4`
plus the frames in `.raw` chunks (`<name>.raw`, `<name>.raw_1`, …). A
`.dm5` is only written if saved by hand, so the `.dm4` must be enough.

**What the `.dm4` holds** (`ImageTags.Insitu`):
- `Raw File Format Info`: `Dimensions/Data0…` (Data0 = x, Data1 = y,
  Data2 = energy), `Data Type` (DM type code), `Data Size (bytes)`,
  `Frame Size (bytes)`, `Calibrations/dim-N` (origin, scale, unit).
- `Recorded`: `# Frames`, `Duration (s)`, `Experiment Start Time`, and
  `Sync/Per Frame/Time Since Start (ns)`, a 64-bit time per frame stored as
  pairs of 32-bit words (low, high). HyperSpy gives it as a list (a dict with
  "[i]" keys, sorted as text, is also handled). The times are when each frame
  was finished: 18.4 s for the first, exactly `Duration` for the last.
- The tag group is `In-situ` in the raw tag dict (`Insitu` as an attribute).
- Type codes are DM's (2 float32, 6 uint8, 10 uint16, …; as RosettaSciIO).
- Its own image is one frame and is not used.

**`.raw` layout:** frames back to back across the chunks (a frame can
straddle two files); within a frame the DM order, Data0 fastest, i.e. a
NumPy array of shape (Data2, Data1, Data0) = (E, y, x) for a spectrum image
and (y, x) for an image. Checked on `InSitu (3)` (100 × 100 × 3456, float32,
208 frames, 28.75 GB in 3 chunks): the energy-summed frame matches the
simultaneous ADF (400 × 400, 4× finer sampling of the same field).
Unconfirmed on a non-square scan.

**Read costs** (USB exFAT drive, about 40 MB/s): a whole frame 3.6 s; one
pixel's spectrum in a frame 3.9 s (one read per energy plane); a 100-channel
window map 0.1 s; one pass over the series about 12 min. So the unit of
reading is the whole frame, and anything over all frames is one pass.

**M12a — Reader.** `io/insitu.py`: recognise an in-situ `.dm4` (the
`Insitu` tag plus `.raw*` beside it); a lazy dask array with one chunk per
frame (one sequential read per frame, across chunk boundaries); the time
axis from the per-frame times (else duration ÷ frames); fewer complete
frames than recorded (an aborted run) are used, with a note. Opening the
SI's `.dm4` also opens the simultaneous ADF as a stack in the same file
entry. Tests on small synthetic `.raw` sets (non-square, a straddling frame,
a truncated last frame) and on `examples/InSitu (3)` when present.
Done. Layout: (Time, y, x, E) for the SI, (Time, y, x) for an image series;
`metadata.Insitu` holds `frames`, `recorded_frames`, exact `frame_times_s`,
`time_source`, `note`. The Time axis is uniform (first time, mean spacing).
The SI was first its own dataset kind (`insitu_si`) that could not be loaded
whole; M12b made it a dataset holding one frame (see below). The ADF series is
an ordinary stack. A chunk file
shorter than the first, followed by another, ends the stream (a copy in
progress), unless the files already cover every recorded frame.

**M12b — Frame browsing.** Done. The series is shown one frame at a time:
the current frame is read whole into memory and is an ordinary spectrum image
to every existing tool; neighbouring frames are read ahead into a small cache.
A frame slider (frame, time in s) with Frame / Mean / Sum over a frame range;
the ADF frame at the same time as navigator.

- *Design.* The series is ONE dataset (a row in the list, kind
  `spectrum_image`, badge "IS EELS"/"IS LL"/"IS HL") whose signal is the
  frame held, in memory, with the frame's axes and metadata (no `Insitu`
  tags). `Dataset.insitu` is an `InsituSeries` (`insitu_series.py`): the lazy
  series signal, the frame cache, the read-ahead and the `ViewState` (frame, or
  mean/sum of frames a…b). `DatasetKind.INSITU_SI` is gone; summaries carry
  `insitu` (frames, times, sizes, `view`). Before the first use the signal is
  a lazy placeholder of frame 0; `materialise()` reads that frame (one read,
  never the series). A new frame swaps the signal in with `Dataset.refresh_data`:
  same id and revision (so filters, windows, cursor, regions, contrast and zoom
  stay), `data_rev` bumped (clients refetch: `dataVersion` includes it,
  `contrastVersion` does not), caches replaced. Energy-window maps (and
  computed element maps) are remade for the new data, also without a new
  revision; fits are removed. Results that are snapshots of a frame stay as
  made: background removal is titled "… (frame 37)" and redoing it takes the
  frame shown now; thickness and ZLP shift are not retitled.
- *Reading.* The unit is the whole frame, via the dask graph of M12a, in the
  calling thread (request threadpool or job). `FrameCache`: LRU bounded by
  bytes (`FRAME_CACHE_BYTES` = 1.5 GB), cached frames read-only (shared with
  the view). After a frame is shown, frames n+1 and n−1 are read on a single
  background thread; tasks of an earlier frame not yet started are dropped; a
  frame being read is waited for, not read twice. A range reduction reads the
  frames (cache hits are used, the others are not cached) and is the only
  multi-frame read.
- *API.* `PUT /api/datasets/{id}/insitu/frame {frame}` → `{dataset, file}`
  (416 out of range); `POST /api/datasets/{id}/insitu/reduce {mode, start, end}`
  → job "insitu-reduce", progress "Frame 12 of 40", cancellable, result
  `{file, dataset_id}`; `GET /api/datasets/{id}/insitu/adf` → the ADF image of
  the view. `/navigators` lists the ADF (source id `insitu-adf`) first when the
  file has an ADF stack with the series' frame count whose frame is the scan
  or an integer multiple of it with the same field of view (here 4×); a
  Mean/Sum view gets the ADF mean/sum over the same range (computed in the job
  and memoised).
- *Sub-scan navigators.* Gatan's ADF is acquired k× finer than the SI scan
  (400² against 100²). Any image k× finer over the same field (±1 %; `subscan.py`,
  `/navigators` `factor` and `dataset_id`) is a navigator at its own resolution
  and calibration, not binned. The view works in navigator pixels but cursor,
  regions and spectra stay in SI pixels: `views/si/scan.ts` divides pointer
  positions by k and multiplies the overlay transform by k (a k × k box per SI
  pixel), and maps drawn over it are stretched k× (`Frame.bin = k`).
- *UI.* Frame bar under the navigator (`InsituFrameBar`): slider 1…N with
  "37 / 208 · 128.4 s", Frame / Mean / Sum. The slider reads on release (a
  click or key: after 150 ms), one request at a time, the latest frame wins;
  the last frame stays until the new one arrives, with "Reading frame 37…".
  Mean/Sum: From / To and Apply, with a progress bar and Cancel; the result
  becomes the view. A chip on the navigator names what is held. ←/→ (⇧ ten) and
  Home/End step the frames; in a series the cursor is nudged with ⌥←/⌥→.
  Contrast is kept from frame to frame. The Info tab has an "In-situ series"
  section (frames and the missing-frames note, time span, frame time, duration,
  start, frame size, raw files and size). The list's shape column is short
  ("208×100×100|3456") and ellipsizes before the title does.
- *Rebin.* A series is rebinned as a series: the dialog adds a *Time* row
  (frames per new frame). Every frame read from then on is binned as it is
  read (y, x, energy in summed blocks, remainder cropped; time: the sum of
  that many recorded frames, at their mean time); the binning stacks. The
  view becomes the binned frame where it started (a range becomes one frame).
  The ADF navigator keeps its resolution (the sub-scan factor grows) and its
  frames are binned in time the same way. Linked series get the same factors.
- *Disabled on a frame.* Zero-loss alignment (the next frame would undo it).
  Everything else works on the frame: spectra, regions, line profiles, energy
  windows and maps, spatial/spectral filters, background removal, thickness
  (set the role to low loss), FFT, Save (file named with the frame), plot export.
- *Not done.* Thickness / ZLP-shift titles don't name their frame; a
  background-removed result is not remade when the frame changes.

**M12c — Time scans.** Done. Right-click the image of a series: *Time scan
at the cursor (x, y[, n×n])* and *Time scan of <region>* for each region under
the pointer. A job (progress in the frame bar's ring, cancel by clicking it)
reads every frame (of the current time binning) and makes a line scan under
the series: row k is the mean spectrum of the cursor's block or the region in
frame k, on a "Time" axis (s; first frame's time, median interval; the frame
times are kept in the metadata). Linked series on the same scan get one too,
linked in turn. `POST …/insitu/time-scan {pixel | region, name}`.
Line scans (from profiles or over time) can be rebinned along both axes.

(The earlier M12c time-series job and M12d Time tab were dropped.)

**M12e — Aligned sum.** Done for series with a simultaneous ADF (and for
imported shifts). Process tab *Aligned sum* on an in-situ SI:
- *Shifts:* the alignment applied to the ADF stack (Align frames), taken
  automatically: each frame's shift is minus its drift, divided by the
  sub-scan factor k (ADF px per scan px); or a `.npy` file (frames, 2): the
  (x, y) shift that aligns each frame, in ADF or scan pixels, NaN leaving a
  frame out (shape, frame count, finiteness and size are checked; the check
  shows frames used, the largest shift and the area kept). Aligned stacks
  export their shifts in this format (*Shifts (.npy)*).
- *Applying them:* rigidregistration's `generateShiftedImage` is 2D only
  and keeps the modulus, so `processing/insitu_align.py` does the same
  Fourier shift for a whole frame (every energy channel), keeping the real
  part (integer shifts give the package's result exactly). The package is
  not changed.
- *The job:* every recorded frame read once (binned in y, x, E as the series
  is; not in time), shifted, **summed** (counts, not a mean), cropped to the
  area every frame covers (the package's `crop_image`). Progress in the
  section and the frame bar's ring; the result is a new SI under the series
  (`origin "aligned-sum"`, deletable), calibrated and offset to the crop.
- *Next:* series without an ADF: align a stack of virtual images instead.

**Later:** in-situ low-/core-loss pairs; an optional local copy or
spectrum-major conversion for fast spectra over time; `.dm5`; in-situ
4D-STEM.

### 4.15 EELS element maps by model fitting (M13, in progress)

Element maps of an EELS spectrum image from a fit of its edges with computed
cross-sections (exSpy's `EELSModel`), not from window integration. The
workflow is the one of the HyperSpy tutorials
(`~/Documents/Dev/Hyperspy_Workshop_2025/EELS`): `add_elements` → microscope
parameters → `create_model(low_loss=…, GOS=…)` → `smart_fit` on a spectrum,
check it → (optionally the onset, the fine structure) →
`multifit(kind="smart")` → the edges' `intensity` as maps.

**The model.** A power-law background plus one `EELSCLEdge` per subshell of
each element inside the energy range; an element's subshells are tied to its
first (L2 and L1 follow L3), so each element has one intensity. It needs the
beam energy and the convergence and collection angles (Info tab). With a low
loss in the link group, the model is convolved with it (plural scattering).
The intensities are already divided by the cross-sections, so their ratios
are atomic ratios.

- **Cross-sections:** *DFT* (default; Segger, Guzzinati & Kohl), *Dirac* or
  *Hydrogenic* (K and L only). The DFT and Dirac tables are files exSpy
  downloads once from Zenodo into pooch's cache.
- **Fine structure:** not fitted by default. *Fine structure (spline)* turns
  on exSpy's spline over a typed width (30 eV) after each onset.
- **Onset:** the database's, or typed per element (as the tutorial does for
  O K at 524 eV).
- **Fit range:** the whole spectrum, or typed limits.
- **Background window:** off by default (exSpy's `smart_fit`: the background
  over the range up to the first edge, refitted with each edge). On, a window
  of the user's (default: the range's start to 3 eV before the first edge;
  typed, or dragged as a hatched band on the spectrum while the Quantify
  panel is open): the background components are fitted over it alone with
  the edges switched off (`disable_edges`, `set_signal_range`, `fit`), then
  fixed while the edges are fitted over the whole range, for one spectrum and
  for every pixel (`multifit`). Options `bg_lo`, `bg_hi`; tested equal to
  those exSpy steps.
- **Shown with the Quantify tab only:** the fits (EDS and EELS, also the fit
  at the cursor), the background window and the elements' markers (X-ray
  lines, edge onsets) are drawn only while the Quantify tab is open; the
  element hovered in the periodic table is still previewed anywhere.

**M13a — Edges in the periodic table.** The *Elements* button on EELS
spectra, spectrum images and line scans. Elements without an edge inside the
energy range are disabled; hovering previews the onsets on the spectrum;
ticked elements keep labelled markers ("Mn L₃"). Each dataset has its own
elements (`Sample.elements`; summary `edges: {elements, subshells}`).
`PUT …/eels-elements {elements}`.

**M13b — Fit one spectrum.** Quantify tab, for EELS: the sum, the cursor or a
region. *Fit* draws the model, the background and each element's edges on the
spectrum (as the EDS fit) and lists each element's intensity, its error, at%
and onset, with the residual (its size relative to the signal) and the
background's exponent. Typing an onset refits. `POST …/eels-fit {source,
options}`. Several spectra (the whole, the cursor, regions) can be ticked
and are fitted together; each fit is drawn over its spectrum while that is
shown, the table lists one (picked by name) and the CSV all of them.
Built (`processing/eels_model.py`, `api/eels_fit.py`,
`components/EelsFitPanel.tsx`, `state/eelsFit.ts`); both paths are tested
equal to exSpy's own calls.

**M13c — Maps.** *Fit every pixel* runs `multifit(kind="smart")` as a job
(about 10 ms a pixel without a low loss, 30 ms with one; progress, cancel),
with the settings of the single fit. Result: a fitted map per element with
a Counts / at% switch, as the EDS fitted maps (`origin "fitted"`; removed when the spectrum image is rebinned, filtered or
re-aligned). 2D scans only. `POST …/eels-fit-maps {options}`. The fit of every
pixel is kept on the spectrum image (`Dataset.pixel_fits`, while its data is
unchanged; summary `pixel_fit`): with *Show fit* the spectrum view draws the
fit at the cursor (the cursor's block added up) instead of the single fit.
`GET …/eels-pixel-fit?x&y&size`.

**Later.** A linear per-pixel solve (onsets and exponent from the summed fit;
40 spectra in 0.05 s) and an LCPL background; LBA; profiles for line scans;
elements shared by a link group and quantification across core-loss ranges;
Gaussians in the fine structure; the per-pixel fit uses the loaded data
(filters are not applied; the single fit uses the processed spectrum); a
fit is not cleared when an in-situ frame changes.
