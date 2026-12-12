# Plan: Atomic-resolution images

Part of [the plan](../PLAN.md). Sections keep their numbers from it.

### 4.25 Atomic-resolution images with kemstem (M22, in progress)

Quantification of atomic-resolution STEM images with
[kemstem](https://github.com/noahschnitzer/kemstem) (Kourkoutis group;
local clone `~/Documents/Dev/kemstem`, v0.0.6). The package is plain
functions on NumPy arrays: points are `(n, 2)` arrays in `(y, x)` pixels,
images are 2D float arrays normalised to 0–1, and FFTs are complex and
centred. As with HyperSpy, the backend calls kemstem and writes only glue.
kemstem's matplotlib helpers (`select_peaks`, `plot_*`) are not used: the
viewer draws the same things itself.

**Workflows** (from the example notebooks):
1. **Fourier filtering and strain** (notebook 1):
   - pick FFT peaks, then refine them with 2D Gaussians (`refine_peaks_gf`);
   - `fourier_filter` gives the amplitude and the grating;
   - `phaselock` or `gpa` gives the phase;
   - `phase_to_strain` gives ε∥ and ε⊥ from one peak, and
     `calculate_strain_tensor` gives εxx, εyy, εxy and ω from two;
   - local wave fitting (`fit_grating`) gives spacing and rotation maps.
2. **Domain mapping** (notebook 1b): the filtered amplitudes of several
   peaks, each overlaid on the image in its own colour.
3. **Site by site** (notebook 2):
   - find columns (`find_columns`) and refine them with 2D Gaussians
     (`refine_columns`);
   - split the sublattices by intensity;
   - pair correlations (`get_neighborhood`) clustered with k-means
     (`cluster_neighbors`) to choose lattice vectors;
   - per-site vectors to neighbours (`get_vector_to_neighbors`) give bond
     lengths and angles, shown as sites, bonds or polygons;
   - chains of connected columns (`get_connected_columns`) give line
     profiles.
4. **Periodic lattice displacements** (notebook 3):
   - damp the superlattice peaks (`damp_peaks_circle`, with the backgrounds
     of the refined peaks) to get an undistorted reference image;
   - fit the columns in both images with the same pre-processing;
   - `measure_displacements` gives the displacements, drawn as triangles
     coloured by direction.

**Where it lives.** Processes of their own in the Process tab of an image
(not a map of a spectrum image), each with its own tile and icon, in the
tab's **kemstem** section (the tab is split into sections when it has
processes from more than one; the rest are under "General" for now; a
section header folds it):
**Fourier filtering** (FFT peaks, then filtering, phase and strain; M22a–c),
**Atomic columns** (finding and fitting columns; M22d) and **Sublattices**
(splitting the fitted columns, in several ways), with the measurements
built on them to follow. Each has its parameters and a preview
in the viewer. Results go into the dataset tree under the image, each with
its own badge, so they show in the processing tree and are saved with
projects.

**Data model.**
- *FFT peaks* are stored as spatial frequencies (cycles/px, y and x). The
  same peaks can then be drawn on the FFT panel at any zoom and converted to
  kemstem's FFT pixels of the full image.
- *Columns*: a new dataset kind, a point set over its image. It holds a
  per-site table:
  - y, x;
  - the Gaussian parameters (amplitude, σ₁, σ₂, angle, offset), and
    intensity = amplitude + offset;
  - fit failed;
  - the sublattice label;
  - and any measured value.

  It is drawn as an overlay on its image. It has an Info table, exports to
  CSV, and is saved in projects.
- *Maps* (amplitude, phase, strain, spacing, rotation, rasterised site
  values) are ordinary image datasets.
  - Phase uses a cyclic colormap; strain and rotation use the diverging map
    centred on 0 (`viewer/diverging.ts`).
  - The coarsening length is drawn as a circle in the corner of the viewer
    (`coarsening_length`).
- Pixel sizes come from the image's axes: spacings in Å, displacements in
  pm, angles in °.

**Viewer work** (new, frontend only):
- Peak markers on the FFT panel. Clicking adds a peak, with "Add the
  conjugate" (−k) as an option, and right-click deletes one. The peaks are
  numbered, with |k|, d and direction as in the hover readout. The filter's
  Gaussian (σ) or the damping circles (radius) are drawn around them.
- A point layer for thousands of columns, drawn on a canvas or WebGL rather
  than SVG:
  - markers coloured by label or by a value, with the colormap and contrast
    of the existing controls;
  - click to select and show the site's row;
  - add or delete columns by hand; lasso or click to relabel.
- Bonds (lines from a site to a neighbour) and polygons (unit cells,
  octahedra) coloured by a value.
- Displacement triangles: area ∝ |d|^p, coloured by angle, with a colour
  wheel legend (`vector_to_color`) and pm scale triangles.
- The fit check: the data patch, the fit and the residual of one column
  (or one wave-fit patch) at the clicked position. It replaces the
  notebooks' `plot_fit_comparison` and `test_fit` figures.
- The neighbourhood plot in the bottom pane: a scatter of the vectors to the
  k nearest neighbours, with the k-means cluster centres. Clicking a cluster
  sets v₁, v₂ or a nearest-neighbour vector.

**Glue and jobs.**
- `refine_columns` (and `refine_peaks_gf`) are serial `curve_fit` loops,
  about 1–3 ms per column, so 5000 columns take about 10 s. It runs as a job
  in chunks of about 256 columns, which gives progress and lets Cancel work
  between chunks.
- `fit_grating` runs its own process pool and reports no progress, so it is
  one job with an indeterminate bar. The test fit at the cursor is
  instantaneous.
- Inputs are normalised (`normalize`) and optionally pre-blurred
  (Gaussian σ). The same pre-processing is used for every image in a
  comparison (notebook 3).
- kemstem's `coarsening_length` uses `shape[0]`, and `fit_grating`'s
  interpolation assumes a square image. Its phases and strains are right on
  non-square images since October 2026.
- kemstem is installed editable from the local clone (`environment.yml`:
  `-e ../kemstem`; commit `d83042a` or later, the version number doesn't
  change), with `cmocean`; scikit-learn and scikit-image were
  already present.
- **Licence:** kemstem is GPL-3.0. SI Viewer can only bundle it, for example
  in the M8 installers, under a GPL-compatible licence. Decide before
  packaging.

**Stages.**
- **M22a: FFT peaks (done).**
  - kemstem's three example images are in the Examples menu (only when its
    clone is installed). They are calibrated as in the notebooks: 0.0184
    nm/px, the double perovskite uncalibrated. They are the test data for
    M22.
  - "Fourier filtering" in the Process tab of an image (`AtomicSection`,
    `state/atomic.ts`; first called "Atomic resolution"). While it is open, the FFT panel transforms the
    whole image (its centred square, up to 2048 px) instead of the view.
  - Picking: a click on the FFT adds a peak (with its conjugate, −k, when
    ticked) and a right-click deletes the nearest. Each peak is a numbered
    ring, with a dot where it was refined. Peaks are kept as cycles per
    image pixel, so they survive zooming and re-binning.
  - The FFT panel's peaks, filter tint and whole-image FFT apply only while
    the FFT is of the section's image. Viewer layers carry their dataset id,
    published with the FFT's image. With the FFT of another layer (e.g. a
    strain map) or another dataset, the panel is as usual.
  - A magnifier can follow the pointer (`components/Loupe.tsx`): a square
    to its right, or to its left near the window's edge, with a crosshair
    at the pointer.
    - Each has its own toggle (magnifying-glass button). The image
      viewers' sits in the layer toolbar, the FFT's beside "View in main
      window". Both are off whenever the app starts.
    - M toggles the one under the mouse.
    - FFT: a 92 px square of 23 × 23 FFT pixels at full resolution (the
      panel max-pools them), with the peaks' rings. No tooltip while it, or
      peak picking, is on.
    - Image viewers (images, stacks, spectrum-image navigators): a 140 px
      square, drawn by a second WebGL renderer from the same layers at 4×
      the view's zoom. It shows every visible layer in its own display, but
      not the overlays (regions, lines).
    - In a grid, the panels share it (`useLoupeLink`). The panel under the
      pointer publishes the data point, and every other panel of the grid
      magnifies the same point beside where it falls in its own view, when
      that point is in sight. All go when the pointer leaves.
  - The table gives each peak's d (Å or px) and direction. Peaks are kept
    per image (in this browser, and in saved analyses).
  - Refine: `POST /api/datasets/{id}/atomic/fft-peaks` (`processing/atomic.py`)
    runs kemstem on the filtered image's FFT, `log(1 + |F|)` blurred by σ
    (as in the notebooks):
    - `refine_peaks_gf`: Gaussian fits, also returning amplitude, background
      and widths;
    - or `refine_peaks_com`: centre of mass;
    - window (odd) and edge handling (none, Hann, periodic + smooth) are
      options;
    - peaks too close to the edge, and failed fits, stay as clicked and are
      marked ✕.
  - Checks:
    - From the same start, the result equals kemstem's own calls.
    - On the strain example, from browser clicks: (983.1, 1205.0) and
      (823.0, 982.1) FFT px; d = 1.905 and 1.923 Å.
    - The film/substrate peak is doubled, so the first converges to the
      side nearer the click; the notebook's start gives 1201.3.
    - kemstem's tqdm bars are silenced (`TQDM_DISABLE`).
- **M22b: Fourier filtering and strain (done).**
  - In the Atomic section, under the peaks:
    - Each peak has a "Use" box. Ticked peaks get the chosen maps:
      amplitude, grating, phase, strain ε∥/ε⊥.
    - "Strain tensor" uses the two ticked peaks and gives εxx, εyy, εxy
      and ωxy.
    - Settings: σ (with kemstem's coarsening length in Å and px), lock-in
      (σ, empty = 2σ) or GPA, and an optional outlier limit |ε| (kemstem's
      `mask_threshold`).
    - "Make maps" runs a job (`POST /api/datasets/{id}/atomic/fourier`)
      with progress per peak.
  - The maps (origin "atomic", badge in amber) go under the image, titled
    e.g. "Phase g1" or "εxx (g1, g2)".
    - Each records how it was made (`atomic`: output, peaks, frequencies,
      σ, method, coarsening), shown in its tooltip and saved in projects.
    - Making them again replaces the same output and peaks in place. They
      can be deleted.
    - The most telling map is shown when done.
  - Display:
    - Phase is drawn as kemstem's `plot_phase` draws it:
      - cmocean's `phase` colormap (sampled from cmocean, 33 stops) over
        0–2π;
      - black 1 px contours: for each of its angles a (0, 2π/3, 4π/3), the
        zero of sin(φ − a) where cos(φ − a) < 0, i.e. φ = a + π.
      - The contours are found in the browser by marching squares over the
        map's own pixels; a cell with a masked corner is skipped, as
        matplotlib's contour does. They are drawn over the map in the
        merged and grid views and hidden with the annotations (eye).
      - Checked side by side with `plot_phase` of the same map on the
        strain example: same colours, lines and dislocation cores.
    - Strains and rotation use the diverging map, symmetric about 0.
    - Each peak's amplitude gets its own colour, so overlaying them
      (Merged) is the domain map of notebook 1b.
  - Glue (`processing/atomic.fourier_maps`):
    - kemstem's `fourier_filter`, then `phaselock`/`gpa`,
      `phase_to_strain` and `calculate_strain_tensor`.
    - Peaks are given as the FFT array's pixels (zero at N // 2), for the
      filter, the references and the strain. kemstem before October 2026
      (`d45681c`) counted from N / 2 for the last two; with it odd-sized
      images would get a false strain, so it is refused.
    - ε⊥ is the local rotation of the planes in radians. Maps made with
      the older kemstem have half of it.
    - The tensor is asked for along the image's axes (`basis="image"`;
      kemstem's own default is now along g1).
  - Checks:
    - Equal to the notebook's calls on a 512² crop.
    - A lattice stretched 1 % along x on a non-square image gives εxx 1 %,
      the rest 0.
    - GPA phase in 0–2π.
    - Collinear peaks are refused.
    - In the browser on the strain example, εxx separates film and
      substrate and shows each misfit dislocation as a dipole.
  - The filter on the FFT panel:
    - While the section is open, the FFT is tinted orange by the filter.
      The tint is kemstem's Gaussians of σ round each peak used, summed and
      capped at 1, as the alignment's mask is drawn.
    - It follows σ and the "Use" boxes.
    - A "Filter" toggle sits beside "View in main window" rather than in
      the header. The header then keeps its layout, and the FFT doesn't
      move between clicks while peaks are picked.
  - The coarsening length is drawn as kemstem's `coarsening_marker` draws
    it:
    - a white disc edged in black, of the coarsening radius in image px
      (scaling with zoom);
    - centred at 95 % of the image's width and height (bottom right, with
      matshow's axes);
    - over every Fourier-filtered map. With several maps merged, one marker
      at the largest radius.
    - Hidden with the annotations (eye).
- **M22c: Local wave fitting.**
  - Patch size and step.
  - The test fit at the cursor.
  - The `fit_grating` job, giving spacing (Å) and rotation (°) maps and a
    coarsening length of max(filter, patch, step).
  - Strain against the mean, a typed value, or a region's mean (an existing
    image region, e.g. the substrate). A spacing histogram (histogram tab)
    helps choose the reference.
- **M22d: Columns (finding and fitting done; editing by hand to come).**
  - "Atomic columns" in the Process tab of an image (`ColumnsSection`,
    `state/columns.ts`).
  - **Find:** blur σ, distance and threshold (notebook 2's 0.5, 4, 0.1).
    `POST …/atomic/columns/find` runs kemstem's `find_columns` on the image
    normalised and blurred.
    - The found columns are the "Column guesses" layer (dots). They are
      kept in this browser only, since they are found again in a moment
      (4405 columns in 0.07 s on the double perovskite).
  - **Fit:**
    - Window (odd, default 7). "Test one" fits the found column nearest the
      view's centre (`…/columns/test`) and shows the data, the fit and the
      residual with its σs and intensity.
    - "Fit N columns" runs kemstem's `refine_columns` on the same prepared
      image as a job (`…/columns/refine`), in steps of 256 columns for
      progress and Cancel. All 4405 take about 8 s.
  - **The Columns dataset** (kind "other", origin "atomic", badge "Columns")
    sits under the image.
    - Its table has one row per column: y, x (kemstem's pixels), amplitude,
      σ₁, σ₂, angle, offset, intensity = amplitude + offset, failed.
    - A failed fit keeps its column's place and has no parameters.
    - Fitting again replaces it in place. It is saved in analyses, and
      `GET …/atomic/columns` returns it.
  - Clicking it shows its image (the selection becomes the image, the
    focus the Columns). The fitted columns are the "Fitted columns" layer
    (§4.26): dots, failed fits as rings, shown whenever the image is. They
    are drawn as SVG paths in image coordinates, sized from the distance,
    the zoom and the layer's size.
  - Checks: equal to kemstem's calls on a crop with notebook 2's settings;
    the endpoints; saved and reopened in an analysis.
  - To come: adding and deleting columns by hand on the image, and a table
    of the columns in the Info tab.
  - Later: fitting in parallel on a process pool kept warm in the server.
    The fits are independent and already sent in batches, which would go
    to the workers.
    - Measured on the double perovskite (4405 columns, 14 cores):
      - serial: 9.2 s;
      - threads: 12.5–13.6 s (slower: `curve_fit`'s overhead is Python);
      - 4 fresh processes: 4.7 s;
      - 8–12 warm processes: 1.85 s (about 1.8 s to start them).
    - Results are identical.
    - The same pool would serve `fit_grating` (M22c) and could later split
      per-pixel curve fitting.
  - **Sublattices (split by a value done; relabelling by hand, masks and
    unit vectors to come).**
    - The **Sublattices** process (after Atomic columns; "Fit the atomic
      columns first" until there are some). "By value": a value (any of
      the colour-by values), how
      many (2–6), and its histogram with draggable thresholds, the bars in
      each sublattice's colour, with the counts.
    - Thresholds start at even quantiles. "k-means" puts them half-way
      between scikit-learn's k-means centres (`POST /api/atomic/kmeans`).
    - "Split" (`PUT …/atomic/columns/sublattices`) makes one dataset per
      sublattice under the Columns in the tree: "Sublattice A", "Sublattice
      B" … from the largest value, kind "other", holding its columns' rows.
      - They replace earlier ones. "Clear" removes them, and so does
        fitting the columns again.
      - Each column's label is not stored: `GET …/atomic/columns` works it
        out from the sublattices under the Columns, as a "sublattice" field
        (null for none). So deleting a sublattice (or undoing that), or
        renaming it, just works: its columns go to "No sublattice".
      - Clicking one in the tree shows its image and selects its layer.
    - Once split, the layer list keeps "Fitted columns" (all of them,
      every step stays reachable; it starts hidden then) and adds one
      layer per sublattice above it ("No sublattice" too if any columns
      have none). Clicking Columns in the tree selects "Fitted columns". Each has
      its own show/hide, colour, size and colour-by with its own limits, as
      the notebook plots A and B with their own ranges. The hover readout
      names the sublattice.
    - On the double perovskite, k-means puts the intensity threshold at
      0.51, in the gap between the B (≈ 0.27) and A (≈ 0.72) peaks. The
      notebook uses 0.45.
    - To come, with one label field for all of them:
      - relabelling by hand (the linked selection, §4.26);
      - splitting by a mask from Fourier filtering (the region each column
        falls in);
      - sublattices from unit vectors: index each column on the lattice
        and label it by its position in the basis.
- **M22e: Neighbourhoods and measurements (neighbourhoods, clusters,
  lattice vectors and bonds done).**
  - The **Neighbourhoods** process (kemstem section, after Sublattices):
    - An image can have several neighbourhoods (for analyses of different
      sublattices or combinations of them: tilts, displacements …). They
      are listed in the process; clicking one selects it. The selected one
      can be renamed in place or deleted (×), and the plot shows it.
    - From (all columns or a sublattice), To (the same choices) and
      Neighbours (k, default 20). "Add" runs kemstem's `get_neighborhood`
      (`POST …/atomic/neighbourhood`, on the origins). The result is a new
      dataset under the Columns, not a sublattice, since it may join two
      (`atomic.origins`, `atomic.neighbours`). It holds the k × m vectors
      [dy, dx] px. Its name defaults to "Neighbourhood A → all" (or
      "B → A"; "… 2" when taken).
    - "Update" makes the selected one again with the form's settings
      (`replace`): in place, its name kept, its clusters and bonds gone.
      Selecting one puts its settings in the form. It goes when its
      origins or neighbours do (a sublattice deleted or split again).
    - Clusters, lattice vectors and bond settings are kept per
      neighbourhood.
    - Clusters (default 30): kemstem's `cluster_neighbors` (k-means). The
      centres are kept in the dataset's `atomic`.
    - Lattice vectors v₁, v₂ … (named; add or remove). Each is typed, or
      picked: ⌖ arms it, and a click on a cluster in the plot sets it and
      moves on to the next unset one.
    - Within (px, default 3) and "Measure bonds": kemstem's
      `get_vector_to_neighbors` from each origin per vector (`POST
      …/atomic/bonds`). Each vector gives a "Bonds v₁" dataset under the
      neighbourhood: a table of origin row, dy, dx, length (px) and angle
      (° from +x, y down). It is replaced in place by name. The summary
      shows each one's mean length and how many origins have no
      neighbour.
  - The **Neighbourhood** tab in the pane under the image (whenever the
    image has a neighbourhood):
    - The vectors as faint dots (as kemstem's plot), x right and y down as
      in the image, equal scales, px. The wheel zooms; a double-click
      resets.
    - The clusters as rings; hovering one reads its vector. The picked
      vectors show as arrows from the origin.
    - It shows the selected neighbourhood, else the last made. A menu in
      its header switches between the image's neighbourhoods (selecting
      in the process too), and so does clicking one, or its bonds, in the
      dataset pane.
  - Bonds are layers ("Bonds v₁ (A → all)"): lines from each origin along
    its vector, coloured by length in inferno to start (or plain, or by
    angle). They have the same
    contrast toolbar and Histogram tab as the column layers, and size and
    opacity.
  - Removed with what they were made from: fitting again or splitting
    again removes the neighbourhoods (and those whose neighbours were a
    replaced sublattice).
  - Checked on the double perovskite (Sublattice A → all, 20, 30
    clusters):
    - the clusters picked give v₁ (−1.85, 21.73) and v₂ (−21.13, −1.62),
      the notebook's hard-coded guesses;
    - the v₂ bond lengths are longer in the substrate than in the film,
      as in the notebook.
  - To come:
    - polygons (from vectors to the other sublattice, e.g. B → A's four);
    - a hover readout of bonds;
    - linked views (§4.26).
  - Rasterised maps (`aggregate_points` with a σ, or `interpolate_points`).
  - Lattice indexing (`index_lattice`).
  - Line profiles along a chain of n columns, extrapolated by a fraction
    (`extrapolate_point_pair`), in the profile pane.
- **Cage of the k nearest neighbours.** For origins that move different
  ways (O columns with octahedral tilts), picked clusters split in two; the
  cage is instead each origin's k nearest neighbours (*Cage → The k
  nearest*). A cage is kept only when its shape (the neighbours about their
  centre, in order round it) is within the threshold of the usual one and
  the origin is inside it, so edges and missing neighbours drop out but
  large displacements stay. On `iDPC_BTFMO_test.tif`, C → A with k = 4,
  8 px: median 58.7 pm, largest 119.7 pm (mostly along y, alternating
  rows), 362 of 1299 left out.
- **Sublattices by position in cell.** For structures whose sublattices
  overlap in intensity (e.g. `iDPC_BTFMO_test.tif`).
  - A reference sublattice (e.g. the brightest columns, split by value)
    and two of its lattice vectors (picked in a neighbourhood) make a cell;
    every column is placed in it: its offset from the nearest reference
    column in fractions of the vectors, wrapped to [−½, ½)
    (`…/atomic/columns/cell`).
  - The *Cell* tab under the image plots them (px, the cell outlined and
    repeated a quarter beyond its edges); clicks add sites of the chosen
    sublattice (several sites may make one, e.g. (½, ±0.4)), a click on a
    site removes it.
  - *Split*: each column to the nearest site within a radius (px, the cell
    repeating), the sites' sublattices replacing those there were
    (`…/atomic/columns/sublattices/cell`).
  - *Sites as: Clusters* (instead of circles): each site takes the dense,
    connected groups of columns that come within its reach (px) — scikit-
    learn's DBSCAN on the columns' places in px, the cell tiled 3 × 3 so
    groups across its edges stay whole; columns ``link`` px apart at most,
    groups of ``smallest group`` or more — however far they stretch (a
    tilt streak, both lobes of a site displaced up and down). A group two
    sites share goes to the nearer; groups no site takes (and scattered
    columns) are left out and reported with their place and size (an
    unpicked site). *Preview* (`…/columns/cell/fit`) colours the Cell plot
    by site and marks the unclaimed groups; Split uses the same.
    - A Gaussian per site (fitted ellipses, EM) was tried first: a broad,
      nearly flat streak gives a wide spread, and strays a gap away then
      fall inside its cut-off (11 of 20 on the iDPC crop at 3σ); trimming
      the fit makes it collapse. Density follows the gap instead.
    - iDPC crop (737 columns; v₁ (−0.4, 46.9), v₂ (71.3, −1.0) px; sites
      (0, 0), (0, ½), (½, ½); reach 8, link 4, smallest 5): A 262, B 207,
      C 248, 20 left out — the groups at (½, 0) (7 and 5 columns) and a
      few scattered; circles of 16 px gave C 197 with 71 left out.
  - On `iDPC_BTFMO_test.tif` (template σ 3.5, blur 1.5, distance 8,
    correlation 0.4; window 11; reference = brightest of a 3-way intensity
    split; v₁ (−0.1, 45.9), v₂ (70.5, −1.4) px; sites (0, 0), (0, ½),
    (½, ±0.4); 10 px): A 1404, B 1142, C 1299 of 4094.
  - Later: keep the reference's neighbourhoods when splitting (the
    lattice vectors and sites are kept with the analysis, §4.26b).
- **Cages (B-site displacement, from the BTFMO polarisation notebook).**
  - *Find* takes a background σ: a broad Gaussian subtracted first (the
    notebook's σ 3 − σ 75), so only the brightest columns (A sites) are
    found.
  - In a neighbourhood's plot, clusters are picked into a *cage* (e.g. the
    origin, right, down and the corner between them; or the four A sites
    diagonal to a B site); its centre is marked.
  - *Add centres as columns*: for each origin, the mean of the neighbours
    nearest origin + each picked cluster (`get_vector_to_neighbors`,
    threshold) gives a new guess; the new guesses go to the Atomic columns
    process (drawn in their sublattice's colour) and *Fit and add* fits only
    them (`…/atomic/columns/append`), adding them after the Columns' own,
    which keep their fit and everything made from them. The new ones are a
    sublattice of their own; when there were none, the old columns become A
    first, and neighbourhoods of all of them become of A (renamed).
  - *Measure displacement*: each origin less its cage centre,
    "Displacement" under the neighbourhood (a row per column, drawn as
    vectors like PLD).
  - Checked on the notebook's image: 1468 A sites, 1156 B sites added, B
    displacements median 2.7 px (the notebook's mean 2.8 px).
  - Later: polarisation (−displacement) as a vector option, smoothed
    vectors (`aggregate_points`), calibration from a typed field of view.
- **M22f: Periodic lattice displacements** (built; two display bugs open).
  - The "Lattice displacements" process (kemstem section).
  - Superlattice peaks picked by hand: on the FFT, a click adds a peak (and
    its conjugate) or toggles whether it is damped, a right-click removes
    one. They are listed (d, angle, Damp, refined) and *Refine* fits a 2D
    Gaussian to each on the blurred |F| (`refine_peaks_gf`, window and blur:
    the same fit damping uses), so the positions are checked before damping.
  - Automatic labelling is hidden from the UI (2026-11-24) until it works
    better; `detectPeaks` and `/atomic/pld/detect` stay. It found the FFT's
    peaks (prominence over the blurred log |F|, a MAD noise floor), the
    lattice from the strongest (the smallest cell indexing them all), indexed
    each peak and grouped the off-lattice ones into families by their offset
    q (q₁, q₂ … by strength).
  - Damp them (`refine_peaks_gf` on |F| for the backgrounds,
    `damp_peaks_circle`, radius): "PLD reference" and "PLD difference" under
    the image.
  - The columns fitted again in the reference from their fitted positions,
    then `measure_displacements` (threshold): "Displacements" under the
    Columns (dy, dx, magnitude, angle).
  - Drawn as vectors (triangles as kemstem's `plot_displaced_site`, arrows
    or lines; length ∝ √|d|, |d| or equal; coloured by direction on a
    circular map or by magnitude), set in the Layers tab's nested
    properties.
  - Open: no hover readout for displacements; grid panels black when items
    are shown without their image.
- **Later:**
  - per-frame analysis of stacks and in-situ series (columns or strain over
    time);
  - columns on spectrum-image navigators (site-resolved spectra summed over
    each sublattice);
  - export of the overlays as PNG.

**Tests.**
- The backend glue is checked against direct kemstem calls on crops of
  kemstem's example images (`example_notebooks/data`: the two HAADF `.tif`s
  and the NSMO one). The tests are skipped when the clone is missing.
- Crops are small (256²) so the tests stay fast. No long jobs in browser
  tests.

### 4.26 Showing and analysing column results (design, M22e onwards)

The column analysis grows quickly: found and fitted columns, then
sublattices, bonds (lengths, angles), polygons (unit cells, octahedra) and
displacements. Each comes with values to read on the image, compare and
classify. The approach: **the results are data, with shapes drawn from the
data, not pictures**, and every view of them is linked.

**Data: one site table, everything else refers to its rows.**
- *Sites*, the Columns table (§4.25, M22d), hold the position, the fit
  parameters, intensity, and a **sublattice label** column.
  - Classifying sublattices makes a dataset per sublattice under the
    Columns, holding its rows (the label of each site is worked out from
    them).
  - Labels are edited by hand by relabelling selected sites.
- *Bonds*: site pairs (i → j) and the lattice vector they were found with
  (v₁, v₂ or a nearest-neighbour vector, from `get_vector_to_neighbors`).
  Each bond has a length (Å) and an angle (°).
- *Polygons*: ordered lists of sites, such as unit cells or BO₆ octahedra
  (the A sites round a B site). Each has values such as area, the value of
  its centre site (as `plot_scalar_polygons`) or a distortion.
- *Displacements* (PLD, M22f): a vector per site.
- Each set is a dataset in the tree under the Columns, e.g. "Bonds A–A
  (v₁)" or "Octahedra B". They are saved with analyses and shown in the
  processing tree.
- Values are columns of these tables, so a new measurement adds a column,
  not a new kind of object.

**Selection: the items are shown like any other result (done).**
- Clicking Columns, a sublattice, a neighbourhood or bonds in the dataset
  pane adds it to the view (highlighted there). Clicking it again removes
  it, as for images and maps. They go with images, not with a spectrum
  image or stack.
- Each is drawn over the image it came from. The image is added under it
  when it isn't highlighted itself; it is then drawn, but has no panel of
  its own.
- **Grid**: a panel per item, with its image under it. Highlighted images
  keep their own panels, which show the Atomic columns process's guesses.
- **Merged**: the image is drawn once, with every item a layer over it
  (bonds under dots).
- **Layers tab**: what the highlighted part of the viewer draws.
  - Merged: everything.
  - Grid: the active panel's contents. An item's panel lists the image
    under it (its own show/hide and opacity, `bg:<item>`) and the item; an
    image's panel lists it and its guesses.
- The toolbar and Histogram tab edit an item coloured by a value, or the
  image under it once its row is clicked. The Process tab shows the
  image's processes.
- A neighbourhood draws its origin columns (the plot is in its tab).
- Replaces the earlier automatic layers, which drew every result of an
  image whenever it was shown.

**Display: shape layers in the Layers panel, beside the image layers.**
- Each set is drawn as a shape layer: sites as dots, bonds as lines,
  polygons as filled outlines, displacements as triangles.
- The order runs bottom to top: image layers → polygons → bonds → sites →
  arrows.
- Per layer:
  - visible and opacity;
  - **colour by**: one colour, sublattice, or any value through a colormap.
    The value range uses the same contrast histogram as images (drag,
    right-click to type, the symmetric lock), so bond lengths and site
    strains behave like strain maps.
  - **subset**: e.g. only sublattice A, or only v₂ bonds;
  - **size** (dot radius, line width), scaled with zoom so a whole image
    stays readable.
- Hovering a site, bond or polygon shows its row of values in the readout,
  as hovering a pixel shows its value.
- The eye hides them with the other annotations. The magnifier and grid
  views show them like any overlay.

**Values as maps.**
- Any value of sites or bonds can be turned into an ordinary image dataset
  with kemstem's `aggregate_points` (Gaussian-weighted, σ) or
  `interpolate_points`.
- That image then has the histogram, profiles, grid view, magnifier,
  contrast lock and export. It can be compared beside strain maps from
  Fourier filtering.
- Shape layers are for exact, site-by-site reading; maps are for overviews
  and comparisons.

**Analysis: linked views in the pane under the image.**
- **Histogram** of any value, coloured by sublattice, with draggable
  thresholds that assign sublattices (notebook 2's intensity split).
  k-means on a value is the automatic option.
- **Scatter** of a value against another (e.g. intensity against σ, to
  separate sublattices).
  - The neighbourhood plot (`get_neighborhood`, clustered with
    `cluster_neighbors`) is a scatter too. Clicking a cluster sets a lattice
    vector (v₁, v₂, a nearest neighbour) for the bonds.
- **Table**: sortable, one row per site, bond or polygon.
- **Linked selection** is what makes this manageable:
  - a range dragged in a histogram, a box or lasso in a scatter, rows in
    the table, or a lasso on the image all select the same items;
  - every view then highlights them;
  - the selection can be relabelled (a sublattice), deleted (wrong
    columns), or its statistics shown.
- **Profiles** along a chain of connected columns (`get_connected_columns`)
  go in the line-profile pane.

**Performance.**
- Sites, bonds and polygons are drawn as SVG paths in image coordinates (as
  the columns are now), which is fine to a few tens of thousands.
- Larger sets and filled polygons move to a canvas or WebGL layer.
- A spatial index (grid buckets) serves hover, lasso and nearest-site
  lookups.

**Order of work.**
1. The generic shape layer, starting with sites: in the Layers panel,
   colour by sublattice or value with the contrast histogram, subset and
   size, and the hover readout of a site's row.
   *Started:* the column guesses and the fitted columns are two layers
   in the list, as dots. Each has show/hide, opacity and colour, and the
   guesses can be removed. Failed fits show as rings.
   *Done:* colour the fitted columns by a value (intensity, amplitude,
   offset, σ₁, σ₂, σ max/min, angle), chosen in their layer row.
   Selecting the layer gives the contrast toolbar and the Histogram tab
   its values: limits, colormap, gamma. The column under the pointer is
   ringed and its values shown beside it, found through a grid index.
   The magnifier draws the overlays too.
   Each column layer has a dot size slider (×0.5–4) in its row. Size
   and colour-by are in the Layers tab only; the panel over the image
   keeps show/hide, colour and opacity.
   *Still to do:* subsets.
2. Linked views: the site table and histogram with linked selection, and
   relabelling the selection. Splitting by thresholds is done (M22d).
3. Bonds (M22e): the neighbourhood scatter, lattice vectors, and bond
   lengths and angles as a bond layer, reusing the histogram, scatter and
   table. *Done* (the scatter in its own Neighbourhood tab; no linked
   selection yet).
4. Polygons, values turned into maps, and profiles along column chains.
5. Displacement triangles (M22f) as a layer of the same kind.

**Open decisions.**
- Shape layers in the image's Layers panel (preferred: one list of
  everything drawn) or in a separate overlay list. The panel now also has
  its own **Layers** tab in the right column, so shape layers would be
  reachable there as well as over the image.
- Bonds and polygons as datasets in the tree (preferred: visible, saved as
  everything else) or as layers that belong to the Columns dataset (a
  shorter tree).
