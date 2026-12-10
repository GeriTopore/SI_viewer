# Plan: Pre-processing, drift correction and masks

Part of [the plan](../PLAN.md). Sections keep their numbers from it.

### 4.5 Pre-processing tab and FFT (M5, done)

The **Process** tab on the right (before Quantify) processes the data in
view. Filters are non-destructive: they are stored with the dataset and
applied whenever its data is read, so the loaded data is never changed and a
filter can be changed or removed at any time
(`PUT /api/datasets/{id}/filters`, `processing/filters.py`).

- **What the tab works on:**
  - With a spectrum image in the viewer, always that spectrum image,
    whichever maps are overlaid or focused.
  - With a map of a spectrum image shown alone, its spectrum image.
  - Otherwise, the focused dataset.
- **Spectrum images:** Gaussian or mean spatial filter, and Gaussian or
  Savitzky–Golay smoothing along energy. The processing is global: everything
  made from the spectrum image uses the processed data.
  - It reaches cursor and region spectra, the total-counts and energy-window
    navigators, and every element map, including maps added later from the
    periodic table.
  - It also reaches single-spectrum fits, per-pixel fitted maps and
    composition maps.
  - Computed maps are remade when the processing changes. Per-pixel fit
    results are removed and need fitting again.
  - Maps of a spectrum image have no filters of their own; the backend
    refuses them.
- **How the processed data is computed** (no processed copy of the cube):
  - Only linear spatial filters are offered. Summing the filtered image over
    any pixels equals a weighted sum of the raw spectra; the weights are the
    filter's transpose, with scipy's reflecting edges (`spatial_weights`).
    Only pixels near a region's edge need extra work.
  - A weighted sum of the channels of smoothed spectra is a weighted sum of
    the raw channels (`spectral_adjoint`). Window maps and the per-pixel
    fit's solve matrix absorb the smoothing that way.
  - Tests check pixel and region spectra and window maps, edges included,
    against a brute-force processed cube.
- **Images and stacks** (not maps of a spectrum image): Gaussian (σ), median
  or mean (box) filter.
  - NaN pixels (masked composition) stay NaN and don't spread.
  - Stacks are filtered frame by frame.
  - "Apply to all maps" copies a filter between maps loaded from a file.
- **Spectra:** spectral smoothing, also used by their fits.
- **Rebin** (destructive) is in the tab and the dataset context menu. It is
  offered for spectrum images only, and always takes the whole scan. The
  spectrum image is binned by the chosen factors. The file's images and stacks
  on the same scan grid (e.g. the HAADF) get the same x/y binning, so they
  still line up as navigators. Computed maps are recomputed and per-pixel fit
  results are removed. Single maps, images, stacks and spectra can't be
  rebinned on their own.
- Each dataset has a `filter_rev`, bumped on every change. The frontend keys
  its frame, spectrum and thumbnail caches on `revision.filter_rev`, and redoes
  auto contrast when the version changes. A filter change doesn't reset the
  view, cursor or regions.
- Later: Wiener / FFT band-pass filters, and PCA denoising.

**FFT panel.** The top of the right column shows the power spectrum of the
viewer's active layer.
- It transforms the visible part of the image, so zooming in gives a local
  FFT: the centred square, up to 2048 px. Mean removal and a Hann window come
  first, then zero-padding to a power of two, then a radix-2 FFT in a Web
  Worker.
- The display is log power, max-pooled to the canvas so isolated spots stay
  visible, with ×1–×8 zoom on the centre.
- Hovering gives the spatial frequency |k| (Å⁻¹ for length calibrations,
  else the image's units⁻¹ or px⁻¹), the spacing d = 1/|k| (Å) and the
  direction. A ring marks |k|. The
  idle readout gives the Nyquist spacing (2 × pixel size). Checked against
  NumPy on the synthetic atomic image: d = 1.969 Å.

### 4.10 Drift correction of image stacks (M9, planned)

Registering and averaging HAADF (and other STEM) image stacks with the
**rigidregistration** package (Savitzky et al., Ultramicroscopy 2018; local
copy at `~/Documents/Dev/rigidRegistration`). Only image stacks for now; EDS
spectrum images come later.

**How the package works:**
1. The FFT of every frame is taken (Hann-windowed, mean removed). A Fourier
   mask weights the trustworthy frequencies; `n` is the cutoff (features
   smaller than ~n px are ignored).
2. Every pair of frames is cross-correlated (N(N−1)/2 pairs), giving the
   shift matrices Xᵢⱼ, Yᵢⱼ. Maxima are found by brightest pixel, a Gaussian
   fit (subpixel, robust to unit-cell jumps) or centre of mass.
3. Wrong shifts are found from transitivity (shift i→j + j→k must equal
   i→k) or from nearest-neighbour jumps in the matrix, then corrected along
   good paths.
4. Each frame's shift is the mean of its row. Frames are shifted in Fourier
   space (subpixel), averaged, and cropped to the area every frame covers.

Measured here without pyfftw (NumPy FFT):
- the Nb₃Cl₈ sample (27 × 512²) takes 2 s;
- the CdSe sample (21 × 1024²) takes 5 s;
- the HAADF stack of the example `.emd` (122 × 256²) takes 7 s. Its drift is
  about ±1.5 px.

Pairs grow as N², so large stacks (100 × 1024²) take minutes. pyfftw (up to
20× faster) is optional.

**Integration:**
- Install the package editable from the local copy
  (`pip install -e ~/Documents/Dev/rigidRegistration`, listed in
  `environment.yml`), with pyfftw from conda-forge for speed.
- `processing/registration.py` wraps `imstack`.
  - It converts the frame axis: the package uses (x, y, frame), with frames
    last.
  - It runs headless: matplotlib uses the Agg backend, and nothing is
    printed.
  - It reports progress and handles cancel by swapping the package's `tqdm`
    for an adapter that reports to the job (and raises `Cancelled`).
- Registration runs as a job (like per-pixel fitting): the FFTs, then the pair
  correlations (progress), outliers, correction, then shifting and
  averaging.
- **Non-destructive, like the filters.** The stack keeps its frames, and the
  alignment is stored with it: per-frame shifts, bad frames, parameters and
  crop.
  - Frames are shifted (Fourier shift) and cropped when read, so the slider,
    projections, FFT and line profiles all see aligned frames.
  - An *Original / Aligned* switch shows either. Removing the alignment
    restores the original.
  - The cropped average is added to the file as a new image dataset
    ("HAADF (aligned average)").

**Guided workflow: the user decides at every step.** Nothing runs the whole
pipeline in one go. Each step shows its diagnostics in the viewer, the user
sets that step's parameters while watching them update, and moves on only
when satisfied. These are the notebook's steps (QuickWalkThrough /
DetailedWalkThrough), drawn by the app's own viewers instead of matplotlib:

1. **Frames.** (Removed as a step: the stack viewer already shows the frames
   and their FFT. The frame range is set in the Fourier mask step; bad frames
   in the Shift matrices step, or with *Mark bad* in the Result step.)
2. **Fourier mask.** Three panels for a chosen pair of frames (i, j), as
   `show_Fourier_mask` draws them, updating live as the mask changes:
   - the FFT of frame i with the mask overlaid in colour;
   - the masked FFT;
   - the cross-correlation of i and j.

   Choose the mask type (bandpass, Hann/lowpass, Gaussian, Hamming,
   Blackman, none; elliptical Gaussian later) and the cutoff n. The cutoff
   is drawn as a ring on the FFT, with its spacing in Å.
   - *Compare n* shows the cross-correlation for a row of n values side by
     side, as the notebook's loop over n does.
3. **Peak finding.** The cross-correlation of the pair, zoomed on its
   maximum, with the peaks found marked and the chosen one crossed.
   - Choose: brightest pixel, Gaussian fit or centre of mass, and the
     correlation type (cross, mutual or phase).
   - Gaussian fit: number of peaks, σ guess and window radius, with the
     data/fit cut-outs side by side, as `show_Gaussian_fit` shows them.
   - The pair can be changed at any time; mismatched pairs are the cases to
     check.
4. **Shift matrices.** *Compute shifts* runs all N(N−1)/2 correlations as a
   job, with progress and cancel. It shows Xᵢⱼ and Yᵢⱼ as heatmaps:
   - a diverging colormap with a colour bar;
   - hovering shows i, j and the shift;
   - clicking a cell opens that pair's cross-correlation and peak (step 3's
     view), so a suspicious entry can be checked directly.
5. **Outliers and correction.**
   - Choose the outlier method: transitivity (threshold, max paths) or
     nearest neighbours (max shift).
   - Choose how far off the diagonal to use, the frame range and the bad
     frames.
   - Masked entries are overlaid on the matrices live.
   - *Correct* fills them along good paths and shows the corrected
     matrices beside the originals.
6. **Result.**
   - The drift trajectory (x and y shift against frame, bad frames marked).
   - The cropped average beside its FFT; compare it with a single frame's
     FFT to check information was gained, not blurred.
   - The crop region drawn on a frame.
   - *Back* to any step to change something; *Apply* stores the alignment on
     the stack (non-destructive) and adds the average as a new image dataset.

**UI arrangement:**
- **Alignment workspace in the viewer.**
  - *Align frames…* (Process tab, or right-click a stack) switches the main
    viewer to a workspace for that stack.
  - A stepper at the top: Fourier mask → Peak finding → Shift matrices (with
    outliers) → Result. It has Back / Next and shows which steps
    are done; later steps unlock once earlier ones are done.
  - The panels of the current step fill the viewer: images in the app's
    WebGL image view (zoom, contrast, hover readout), plots in uPlot, and
    matrices as heatmaps.
  - *Close* returns to the normal viewer; the workspace's state is kept until
    the stack is closed.
- **Parameters in the Process tab.** Its *Align frames* section shows the
  controls of the current step, simple ones first and the rest under
  *Advanced*.
  - The pair (i, j) used for previews is chosen there, or by clicking a
    matrix cell.
- **Processing order in the Process tab:** ① *Align frames* (stacks),
  ② *Rebin* (spectrum images), ③ *Filters*, each shown only when it applies.
- **After Apply:**
  - The stack shows aligned frames, with an *Original / Aligned* switch.
  - The *Alignment* tab under the image keeps the trajectory and summary.
  - *Align frames…* reopens the workspace with the stored parameters, to
    refine them.

**Backend:**
- A registration session per stack, held in memory: the `imstack` object
  with its FFTs, shift matrices and masks.
- Each step's parameters are applied to the session, and the previews come
  back as float32 arrays like every other frame.
- Preview requests (mask, one pair's correlation, peak fit, outlier mask,
  correction) are fast; only *Compute shifts* and the final shift-and-average
  run as jobs.
- Memory: the package keeps complex128 FFTs of every frame (122 × 256² is
  128 MB; 100 × 1024² would be 1.6 GB). Large stacks warn first, and may use
  complex64 or a cropped region.

**Rollout:**
1. **M9a: workspace, Frames and Fourier mask** (done).
   - Done: `processing/registration.py`, `api/registration.py`, and
     `AlignmentWorkspace` + `AlignSection` in the frontend.
   - Cross-correlation previews come from the session's own FFTs
     (`imstack.fftstack`), so they match what the registration will use.
   - Layout after review:
     - Steps 1–2 show the frame in the viewer, which feeds the FFT panel
       (log power) instead of extra FFT views.
     - The mask is drawn on the FFT panel (`viewer/fourierMask.ts`, the
       package's formulas in terms of frequency), with its cutoff ring and a
       *Mask* show/hide toggle.
     - The masked-FFT view and the per-frame intensity plot were dropped, and
       the diagnostic panels have no readout bar.
   - FFTW's wisdom is kept in `~/.cache/si-viewer`.
   - Install the package (editable) and write the headless wrapper
     (progress, cancel, Agg backend).
   - The registration session API.
   - The workspace shell with the stepper, and steps 1–2 with live mask
     previews and *Compare n*.
2. **M9b: Peak finding and Shift matrices** (done).
   - Previews run the package's own methods on a stand-in object with its
     own FFTW plan. They never touch the `imstack` that the shift job uses,
     and they give the job's numbers exactly (tested to 1e-5 px for pixel,
     Gaussian fit and centre of mass).
   - For i > j the preview analyses (j, i) and mirrors it, as the package
     fills the lower triangle by negation.
   - The Gaussian fit's candidates are the package's n brightest pixels
     (often neighbours on one ridge), each shown with its cut-out and fit.
   - Matrices use a diverging RdBu colormap with a symmetric range.
   - After review, the outlier masking moved into the Shift matrices step
     (steps 4 and 5 merged).
     - The mask (outliers, pairs too far off the diagonal, bad frames) is
       drawn over both matrices as dark cells, with a *Mask* toggle to hide
       it.
     - Its settings are in the Process tab: transitivity threshold and
       paths, or the neighbour check's maximum shift, and the off-diagonal
       limit.
     - It uses the package's `get_outliers` / `get_outliers_NN`,
       `mask_off_diagonal`, `set_bad_images` and `refine_mask`, and updates
       live (0.2 s for 122 frames).
     - The steps are now Frames, Fourier mask, Peak finding, Shift matrices
       and Result.
   - Correction also happens in step 4, and re-runs live when the mask
     changes.
     - Masked shifts are filled from paths of good pairs (the package's
       `make_corrected_Rij`), and each frame's shift is the mean of its row
       (`get_imshifts`).
     - The step shows the measured Δx/Δy (mask overlaid) above the corrected
       ones (same colour range), with a 2D drift plot centred below.
     - The drift plot shows each frame's position relative to the mean,
       shaded from the first frame to the last, with equal axes (Å when
       calibrated) and a net drift arrow.
     - The correction loop is the package's, with two safety changes. Rounds
       that fill nothing double the paths at once, where the package waits
       until its 1000th round. Paths through frames that don't exist (its
       generator overruns small stacks) are skipped. Past 640 paths per pair
       it stops with an error naming the frames, where the package would
       loop forever (e.g. a group of frames with no good pair to the rest).
   - Reproducing the DetailedWalkThrough notebook on Nb₃Cl₈ led to these
     changes. With them the app gives the notebook's shift matrices (to
     4e-6 px), outlier mask and drift exactly; this is tested.
     - The elliptical Gaussian mask (`makeFourierMask_eg`: n1, n2, θ in
       degrees) was added. Its cutoff is drawn as a rotated ellipse on the
       FFT panel.
     - Frames are normalised to 0–1 before registration, as the notebooks
       do (uint16 / 2¹⁶; floats by their maximum). The Gaussian peak fit
       depends on the data scale, and raw counts changed some pair shifts by
       tens of pixels.
     - The correction wraps path indices that run past the stack's ends, as
       NumPy does in the package, instead of dropping those paths. They are
       still valid chains of pairs, and the package relies on them near the
       first frames.
     - The notebook's hand edits of single mask entries aren't supported
       yet; on this data they don't change the drift.
   - The Result step (M9c) shifts, averages and applies.
   - Step 3 (pair cross-correlation, peaks, Gaussian-fit cut-outs).
   - Step 4 (the *Compute shifts* job, interactive Xᵢⱼ/Yᵢⱼ heatmaps, click
     a cell to inspect the pair).
3. **M9c: Result and Apply.** (Outliers were merged into step 4 in M9b.)
   - Step 5, Result (done):
     - The good frames shifted into register as the package's
       `get_averaged_image` does (Fourier shift of the loaded data), with a
       slider (← / →) to scroll through them.
     - By default they are cropped to a square: the largest one centred in
       the area every frame covers (the package's `crop_image` rectangle).
     - *Original* shows the frames as loaded, with that square drawn where
       it falls on each frame (square + the frame's drift).
     - Below, the average of the aligned frames, cropped the same way; it
       feeds the FFT panel.
     - Tested against the package on the notebook's Nb3Cl8 run (average
       and crop) and on a synthetic stack (crop size, the square's place
       on each frame).
   - Apply (done):
     - Stores the alignment with the stack and shows it: while *Aligned* is
       on, the stack's data is the aligned stack (kept frames, cropped to
       the square, image offsets moved to its corner), so the slider,
       projections, line profiles, FFT, export and thumbnails all use it.
       The loaded frames are kept; *Original / Aligned* under the image
       switches (bumping `filter_rev` so views refetch).
     - The average is added after the stack as an image
       ("… (aligned average)"); applying again replaces it.
     - The *Alignment* tab under the stack shows the drift plot and how
       the correction was made; the Process tab summarises it, with
       *Remove alignment* (restores the loaded frames, removes the average).
     - The registration keeps working on the loaded frames, so
       *Align frames…* refines an applied alignment. Rebinning the scan
       removes the alignment first (its shifts are in the old pixels).
   - Tests: a synthetic stack with known shifts (under 0.2 px), and the
     sample stacks.
4. **M9d: extras.**
   - The dual mask (two-pass registration) and the clipping dimension
     (elliptical masks are done).
   - Editing single entries or blocks of the outlier mask by hand, as the
     notebook does (done: *Edit mask* in the matrices; edits are stored per
     pair, applied to both triangles, and kept with the applied alignment).
   - Apply the shifts to other stacks of the same scan.
   - Save the shifts (CSV) and a report (PNG/PDF of the steps): done. CSV
     of shifts and drift in px and Å; 2-page PDF: settings, drift, average
     + FFT; matrices measured/corrected.

### 4.25b Masks from images (general)

- A **Masks** process (General section) on any 2D image, or on an image made
  from it (chosen with *From*: a Bragg-filtered grating, an amplitude, a PLD
  difference, …).
- Settings: Gaussian smoothing, keep above / below / between thresholds
  (dragged on a histogram of a sample of the smoothed values, typed, or
  Otsu's), invert, clean-up (opening then closing, scikit-image), and a
  smallest area for regions and holes.
- Each mask is a dataset (origin "mask", 0/1, the image's calibration) under
  the image it was made from, titled "Mask", "Mask 2", …; listed in the
  process to select (its settings come back), *Update* in place, rename or
  delete. Saved with analyses. Shown in its own colour, so overlays stay
  apart.
- Used by: *Sublattices → By mask*: one sublattice of the columns in the
  mask (any mask of the file the image's size), added next to the
  sublattices there are (the next free letter); a column can then be in
  more than one.
- Later: combining masks (and / or / not), masks from drawn regions, and
  masks in other processes (region spectra, quantification, vacuum).
- Backend: `processing/masks.py`, `api/masks.py`
  (`POST /api/datasets/{id}/mask/values`, `POST /api/datasets/{id}/mask`),
  `POST …/atomic/columns/sublattices/mask`.
