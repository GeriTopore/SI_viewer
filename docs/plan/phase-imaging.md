# Plan: DPC and ptychography

Part of [the plan](../PLAN.md). Sections keep their numbers from it.

### 4.26d DPC / iDPC from any segmented detector (built, `abtem-plugin`)

One DPC / iDPC process for experiment and simulation. It reads only the
standard detector record on each image:

- `Acquisition_instrument.TEM.Detector.segments` (which segments were summed;
  quadrant = segment % 4) picks the A–D inputs.
- `Detector.rotation` (°) and `Detector.mirror` give the recorded
  orientation. Without them, a Velox file's
  `CustomProperties.DetectorRotation` is used, not mirrored.
- `GET /datasets/{id}/dpc` returns `recorded: {theta, mirror}`. The process
  starts from it, and *Recorded* sets both. *Auto* (least curl) is unchanged.
- The abTEM plugin writes this record on the images of a 4-segment run (see
  `ABTEM_PLUGIN_PLAN.md`), so simulated quadrants go through the same code
  as Velox ones.
- DPC and iDPC go under the inputs' common parent (a simulation's run);
  named "DPC · <processing>" when the inputs share a title tail after " · ".
- Segment sets (`session.made_alike`, `datasets.ts: madeAlike`): one level's
  segment images made alike (origin, a plugin's post-processing without the
  seed) are linked in the Datasets pane, and the DPC choice prefers the
  clicked image's set. Post-processed abTEM images keep the detector record.
- A segment stack (the abTEM plugin's "Segments": frames along its last axis
  are the segments, any other axes combinations) records
  `Detector.frame_segments` (the segments of each frame) and `frame_titles`
  instead of `segments`. Its frames are the inputs, written `<id>#<k>`
  (`k` = index along the segment axis): `get_dpc` on the stack (or a DPC made
  from it) lists them as candidates and chooses A–D by quadrant (first ring
  by default). The data of segment k is its frames over all the other axes:
  an image, or a stack over the combinations. The outputs go under the stack;
  for a stack the core copies `plugin.stack` minus the segment axis onto them,
  so the sliders stay. Axes may carry `labels`.
- Test: `test_recorded_orientation_from_the_detector_record`,
  `test_dpc_from_the_frames_of_a_segment_stack`.

### 4.27 Ideas from ptycho-quant-analysis (not planned yet)

Noted from github.com/hexane360/ptycho-quant-analysis (notebooks on ZnMgSe,
MgCr₂O₄ and Pb₂MgWO₆ ptychography phase stacks; `util/peaks.py`,
`index.py`, `plot.py`, `filter.py`, `io.py`). None of this is scheduled.

1. **Integrated site intensity** (`integrate_peaks`): the sum of an image
   within a radius of each site, each pixel going to its nearest site only.
   A column value computed on any image the size of the columns' image (the
   image itself, EDS/EELS element maps, a PLD difference, each frame of a
   stack), giving per-column composition. scipy only.
2. **More fit outputs**: the integrated Gaussian volume (2π·A·σ₁·σ₂; our
   "intensity" is amplitude + offset), ellipticity from σ₁ and σ₂, reduced χ²
   per column (colour and filter bad fits), and the residual image (image −
   fitted Gaussians) as a dataset.
3. **Lattice indexing and unit-cell sites**: each column's (row, col) in the
   lattice, then sites at fractional coordinates of a chosen supercell.
   - Theirs: lattice directions from a sinogram FFT, rows and columns by a
     shortest-path graph (networkx), grid slicing for the supercell
     (`construct_grid_points`).
   - Ours would start from the FFT basis (PLD's `lattice_basis`) or the
     lattice vectors picked in Neighbourhoods, rounding positions in that
     basis and propagating through neighbours to cope with distortion.
   - Gains: sites with no visible column (empty interstitials, e.g. 16c),
     sublattices by crystallography ("By unit cell"), per-cell differences
     (B1 − B2) and bonds along grid neighbours. Matches the unticked
     "define initial lattice/sublattice through unit vectors".
4. **Voronoi cell maps** (`plot_voronoi`): site values drawn as filled
   cells capped at a radius; a "Cells" shape in the Layers tab's nested
   properties, optionally saved as an image (part of "measurements as
   maps").
5. **Depth in stacks** (multislice ptychography): contrast (std) per slice
   to choose a range, the mean over that range, and site values per slice
   at fixed positions shown with the frame slider (needs 1).
6. **Smaller items**:
   - column finding by normalised cross-correlation with a Gaussian
     template (`match_template`; a threshold in correlation, −1 to 1)
     — **built**: *Find → Method: Template correlation* (template σ,
     correlation threshold; blur, background σ and distance as for local
     maxima), checked against a direct scikit-image call. On
     `iDPC_BTFMO_test.tif` (σ 3.5, blur 1.5, distance 8, 0.4) it finds 4094
     columns; fitted (window 11), intensity separates the A columns, the
     other two sublattices overlap (still to do);
   - plane (linear ramp) removal, optionally within a mask;
   - fit options: maximum shift, circular window, background term; a
     Lorentzian model (lmfit);
   - sublattices by pairs (dumbbells closer than a distance, ordered by
     intensity);
   - readers for ptychography reconstructions (fold_slice `.mat`, phaser
     `.h5`: complex objects → phase and amplitude stacks).

### 4.27b Ptycho objects and the 3D view (built, `ui-features`)

Multislice ptychography reconstructions come as ImageJ TIFF z-stacks: slices
through the sample thickness (`examples/ptycho/tSTO_raw_rolled.tif`: 30 ×
575 × 575, 0.83 nm between slices, 0.0195 nm pixels).

- **Detection** (`session.is_ptycho`): a stack whose stack axis the reader
  names "depth" (ImageJ's Z) is a Ptycho object: `Dataset.ptycho`, saved with
  the analysis, badge "Ptycho". ImageJ time series (T) stay plain stacks.
  Datasets made from one by `copy_as` (crop to a region, rebin as a copy,
  PCA denoise, aligned frames) are Ptycho too while they are still stacks.
- **By hand** (`Session.set_data_type`, `PUT /api/datasets/{id}/type`): 3D data
  whose file doesn't say what it is (a bare TIFF, e.g. PtyRAD's `objp_zstack`)
  can be a Stack, a Ptycho object or a Spectrum image (the stack axis is the
  energy): Info tab, Type, "Change…". `Dataset.data_types` lists the choices,
  empty where the type is known. The values stay as they are; the change is an
  entry in `Dataset.ops`, so a saved analysis replays it. To or from a Spectrum
  image is refused once something was made from the data; copies can only be
  Stack or Ptycho.
- **Units** (`io.imagej_units`): the ImageJ description's `unit=` (e.g. nm,
  "micron" → µm) is given to the width, height and depth axes the reader left
  without units.
- **Colormap**: inferno to start (`initialColormap`).
- **Slices**: the stack view as for any stack (slider, Mean, Sum).
- **Cropping along the stack** (any stack, Ptycho or not): Crop beside
  Frame / Mean / Sum turns the frame slider into the in-situ series' range
  slider: the band of frames kept, a limit at each end dragged on its own
  (unlike in-situ, not about the knob), and the knob (the frame shown), which
  stays within them (arrow keys, Home and End too). Right-clicking the image
  offers "Crop <title> to frames a–b": `POST /api/datasets/{id}/crop` with
  `frames: [first, last]` (0-based), also with a rectangle `region`; the stack
  axis keeps its scale, its offset moves to the first frame kept; a Ptycho
  stays Ptycho.
- **3D tab** (bottom pane, first tab): the region drawn on the slices (the
  bounds of the selected region, else the last one shown; followed once still
  for 350 ms), so a few unit cells show at full resolution; with no region,
  the whole slices. Zooming the slice view doesn't change it.
  `GET /api/datasets/{id}/volume?x0&y0&x1&y1` returns the
  frames as shown (filters applied) cut to that region, binned so no side is
  over 256 px. `volume3d/scene.ts` ray-marches it in WebGL2 (a float 3D
  texture, orthographic or perspective camera), in the slice view's contrast, gamma and
  colormap (live), with the shown slice outlined.
  - Modes: Volume (default; front-to-back compositing, Opacity), MIP, Mean
    (the average along the ray: a projection).
  - Threshold (0–0.95 of the slice view's contrast range; its floor is the
    slice view's lower limit): below it, transparent. Starts at 0.
  - Depth: the depth axis scaled ×0.05–1 (multislice depth is far coarser
    than the pixel). Starts at ×0.05.
  - The sliders (Threshold, Depth, Slab, at, Angle, Opacity) are in a
    Settings panel over the view's top right, folded at first and
    see-through until pointed at (the main viewer's Layers panel's classes);
    the buttons stay to its left, wrapping when it is open.
  - Box / Slice: show or hide the box's outline (with the slab's planes) and
    the blue outline of the slice shown above.
  - Save PNG: the view as shown, rendered up to 2400 px on its long side
    ("<title> 3D.png").
  - Kept per dataset (`state/volume3d.ts`, saved with an analysis as
    `volume3d.byId`): every setting and the camera where the user left it
    (kept as a drag or zoom ends; null once Reset or a preset fits the box
    again) come back when the 3D tab is shown again, after another dataset
    or tab, or when the analysis is opened.
  - Ortho / Perspective: parallel rays (default) or rays from the eye
    (30° field of view; nearer is larger). Switching keeps the view's
    direction and its size on screen at the target.
  - Views: xz (along y: x across), yz (along x: y across), xy (down the
    depth, the image as in the slice view), Slab (along the slab's normal).
    The depth is vertical, slice 0 at the top. The view opens oblique (no
    button; Reset returns to it until a view is chosen). Analyses saved with
    the earlier Side / Beam open as Slab / xy.
  - Slab: clip between two planes parallel to the depth: a thickness, a
    position ("at") and an Angle (−90°–90° in 0.1° steps, also with the
    arrow keys; counter-clockwise from the image's x as the slices show it)
    about the depth axis, for cross-sections in any direction. The Slab view
    looks along the slab's normal and turns with it.
    While set, the slab is drawn on the slices too (its two bounds dashed
    across the region, a faint band between). `volume3d/slab.ts` holds the
    geometry shared by the scene and the 2D overlay.
  - Every slider's value is a box to type in (Enter or leaving it applies;
    Escape drops it; empty gives the default, or All for the slab). Values
    are clamped to the slider's range; an angle outside ±90° is the same
    slab turned by a half turn. Choosing Slab with no slab set sets a
    0.4 nm slab and Mean: through a whole region ~17 columns
    overlap on every ray and the view saturates; through ~one row each
    column is a separate streak along the depth (checked in numpy).
- **Depth stacks and the 2D cross-section** (2026-12-11, user: one feature
  for every stack through the thickness, not one per technique):
  - Any stack whose axis is named "depth" or "z" (`Dataset.is_depth_stack`,
    summary `depth`; ptycho slices, abTEM potentials and wave planes) gets
    the tab, now *Cross-section* (was *3D*). `ptycho` stays for the badge
    and colormap only.
  - A **2D / 3D** switch, 2D first (kept per dataset, `volume3d.dims`). 3D
    is the view above, unchanged. 2D is a mean projection: the region (the
    same one) averaged along the view, xz (along y), yz (along x) or Slab
    (along the slab's normal), within the slab when one is set: distance
    across × depth at full resolution (`POST /api/datasets/{id}/depth-section`,
    `processing/depth_section.py`: every pixel in the slab binned by its
    distance across, one pixel apart). The view and slab are shared with 3D
    (the Settings panel shows Slab, at, Angle in 2D).
  - While the slab or view changes, the section follows: one request at a
    time, the latest sent as soon as the last returns (~0.1 s for a thin
    slab through the 2642-plane Si wave), each new section auto-contrasted
    (the viewer's 0.5 % clip; colormap and gamma kept; limits set by hand
    are held, Auto and Min–max as in the viewer, `plan/viewer.md` §4.2).
  - 2D has its own contrast (the viewer's controls, `volume3d.sectionDisplay`)
    and Linear / Log, a depth axis (Å shown as nm past 10 nm), a scale bar,
    the viewer's readout bar (position, value, zoom, Fit, Save PNG with the
    viewer's dialog; columns or rows repeated so the PNG has the view's
    shape, at most 4096 px a side). Stretched to the pane; the wheel zooms,
    dragging pans, a double-click fits.
  - The 3D volume averages consecutive frames to at most 512 (`zbin`): a
    wave kept at 2642 planes is 441 slices in 3D.

### 4.27c Ideas from tomviz for Ptycho data (not planned yet)

From tomviz (github.com/OpenChemistry/tomviz, docs 3.1: its visualisations,
volume-rendering options and operators), the parts that fit multislice
ptychography stacks. Set aside on 2026-12-08; estimates are rough.

1. **Ortho view**: the xy slice with xz and yz cross-sections beside it
   (as in published multislice figures), through a point clicked (or two
   lines dragged) on the slice; each cross-section a slab with a thickness
   and Mean or Max (tomviz: Slice with Direction, Slice Thickness,
   Aggregation, Link Slices). ~3–4 h.
2. **Shading in Volume mode**: gradient-based lighting in the ray-marcher, a
   Flat / Shaded toggle and a strength (tomviz: lighting presets, ambient,
   diffuse, specular). Columns read as solid rods. ~1–2 h.
3. **Opacity presets**: Gaussian (a band of values: one kind of column,
   e.g. Sr vs Ti), Linear, Linear with cutoff (our threshold); centre and
   width over the histogram (tomviz: transfer-function opacity presets).
   ~1–2 h.
4. **Isosurface**: marching cubes in the backend (scikit-image), a lit mesh
   in the 3D tab: each column a tube, changes in shape along the depth
   (channelling, dopants) visible (tomviz: Contour). ~2–3 h.
5. **Depth profile at a column**: right-click a column on the slice, the
   value along the depth averaged over a small disk, as a plot (tomviz:
   Ruler, Plot). ~1–2 h.

Smaller: Min and Sum modes beside MIP / Mean (tomviz blending Min, Additive;
~20 min); exploded view, the stack as slabs with gaps (~1–2 h); rotation or
slice-sweep movie export (~2 h); box outline with axis ticks and units
(~1 h); 3D Gaussian or median filter including along the depth (~1 h).
Not for this data: segmentation and pore analysis, registration, molecules.


- The backend holds signals as NumPy arrays in RAM after selection and uses
  lazy (dask) only for files too large for memory.
- Cursor and ROI requests go over the WebSocket. The frontend sends the latest
  position only (it drops intermediate positions), and the backend answers in
  under 10 ms for typical SIs.
- Anything over about 200 ms runs as a job: it does not block the UI, shows
  progress, and can be cancelled. HyperSpy calls run in a worker thread so the
  event loop stays free.
- Contrast, colormap and zoom are entirely client-side (WebGL), so they need
  no network call.
- Responses are cached by key (dataset, ROI geometry, energy window).
