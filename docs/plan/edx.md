# Plan: EDX

Part of [the plan](../PLAN.md). Sections keep their numbers from it.

### 4.4 Element maps from the periodic table (M3, prioritised)

Adding an element in the periodic table creates its map from the spectrum
image, and that map appears in the dataset pane like any other.

- **Computing a map:** a map is the net counts of the element's analysis line
  at every pixel. The analysis line is exSpy's choice, as already used for the
  marker label.
  - The counts are integrated over a window of the line ± 1 FWHM. The FWHM is
    taken from the detector's Mn Kα resolution.
  - The background is subtracted using exSpy's background windows on either
    side of the peak (`estimate_background_windows`, then
    `get_lines_intensity(background_windows=…)`).
  - This is fast enough (tens of ms for the example scan) that a map appears as
    soon as the element is ticked.
- **Map options** (per spectrum image, at the foot of the periodic table):
  - background subtraction on/off;
  - integration width in FWHM units;
  - spatial binning (1×, 2×, 4×), because raw EDS maps are sparse.

  Changing an option recomputes all of that spectrum image's computed maps.
- **The table and the maps stay in sync:**
  - Ticking an element adds a computed map, listed with the maps, in the
    element's colour, and marked as computed to tell it apart from a map
    loaded from the file.
  - Unticking an element removes its computed map.
  - **Raw data only:** when a file has an EDS spectrum image, its maps are
    computed from the raw spectrum stream as the file opens, one for each
    element recorded in the file.
    - Velox's stored maps are not listed: they are processed (quantified to
      weight fractions and usually blurred, e.g. σ = 1.7).
    - Files with maps but no spectrum image still show their maps.
- **Deleting maps from the dataset pane:** each map gets a × button, and the
  Delete key removes the focused map.
  - Deleting a map also unticks its element, which removes that element's
    computed map and its line markers.
  - Maps loaded from the file are only removed from the app; the file on disk
    is never changed.
- **Backend:**
  - Computed maps are registered in the session as datasets of the spectrum
    image's file, flagged with `origin: "computed"` and their line and windows.
  - Setting a spectrum image's elements creates or removes its computed maps
    and returns the updated file listing.
  - A delete endpoint removes any map dataset.

### 4.6 EDX fitting and quantification (exSpy)

**Decisions for M4:**
- **Two phases.**
  - Phase 1: fit one spectrum (all pixels, cursor, a region, or a standalone
    spectrum) and quantify it.
  - Phase 2: per-pixel fitted and quantified maps, as a background job.
- **Placement:** the right-hand column becomes tabs, **Info | Quantify**, with
  **Pre-process** joining in M5. Fit curves are drawn on the existing spectrum
  plot.
- **k-factors:** an editable k-factor per line, defaulting to 1.0 and flagged
  "uncalibrated" until real values are entered. Named presets are saved in the
  browser. Velox files don't store k-factors (Velox uses an ionisation
  cross-section model).
- **Fitting defaults**, tested on exSpy's `EDS_TEM_FePt_nanoparticles`:
  - ignore everything below 0.5 keV (the noise peak);
  - `fit_background()` first, then `fit(bounded=True)` so intensities can't
    go negative;
  - `calibrate_energy_axis("resolution")` and
    `calibrate_xray_lines("energy", bound=10)`, then refit.

  On FePt (with Cu from the grid added) this gives positive intensities for
  every line, with a residual of about 9% of the signal. The unbounded default
  fit returned negative Fe intensities.
- **Test data:** exSpy's FePt spectrum (good counts) for fitting tests; the
  example `.emd` for spectrum-image plumbing.
- **Phase 2 (per-pixel maps):** the summed spectrum is fitted once to fix the
  line positions, widths and minor-line ratios. Each pixel is then solved for
  the line amplitudes and a Legendre-polynomial background by linear least
  squares, as chunked matrix products: 0.2 s for 256×256 × 4096 channels.
  Being linear, the per-pixel intensities add up to the summed fit.
  - It runs as a background job with progress and cancel.
  - The output is a fitted map per element, plus optional at% composition maps
    using the k-factors, with a minimum-counts mask (default 5) so vacuum and
    film pixels aren't read as 100% of one element.

- **Element selection:** a periodic table picker. Elements found in the file
  metadata are pre-selected. Hovering an element previews its X-ray lines on
  the spectrum (from `exspy.misc.elements.elements_db`). Individual lines
  (`Ka`, `La`, `Ma`, …) can be turned on or off.
- **Microscope parameters:** beam energy, energy resolution (Mn Kα), tilt,
  azimuth/elevation and live time. They are pre-filled from metadata and
  editable.
- **Background:**
  - Window method: `estimate_background_windows` and
    `estimate_integration_windows` show the windows as draggable bands, then
    `get_lines_intensity(background_windows=…)` is run.
  - Model method: `create_model(auto_background=True)` with a selectable
    polynomial order (`add_polynomial_background`), then `fit_background`.
- **Model fit:** `create_model` → `fit` → optionally
  `calibrate_energy_axis('offset' | 'resolution' | 'scale')` and
  `calibrate_xray_lines('energy' | 'width' | 'sub_weight')`. Show the fit, the
  separate components, the background and the residual. Show line intensities
  in a table.
- **Quantification:** `quantification(method='CL' | 'zeta' | 'cross_section')`
  with an editable k-factor table saved as presets, and optional absorption
  correction (thickness/density). The result is at% / wt% for the spectrum.
- **Mapping (SI):**
  - Line-intensity maps by windows, which is fast.
  - Per-pixel model fit as a background job with progress and cancel, with an
    optional rebin first.
  - Quantified composition maps, with a vacuum mask (`vacuum_mask`).
- Results export (M7, done): CSV for spectra and tables, TIFF/PNG for maps,
  and `.hspy` for signals (see 4.8).
