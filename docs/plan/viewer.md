# Plan: Viewer, views and layout

Part of [the plan](../PLAN.md). Sections keep their numbers from it.

### 4.1 Loading and dataset list
- Open files or a whole folder: a server-side file browser at first, native
  dialogs once in pywebview. Drag and drop works where the path is available.
- Each file expands into its signals, with a badge for each kind: **Image**,
  **Stack**, **Spectrum**, **SI**. Velox element maps sit under an "Element
  maps" subgroup.
- Files open lazily; a signal is materialised only when selected. Memory use is
  shown, and datasets can be closed to free RAM.
- Up/down arrow keys switch datasets. Each dataset keeps its own view state
  (zoom, contrast, ROIs).
- Metadata inspector: microscope, beam energy, detector, dwell time, frames.

### 4.2 Visualisation
- **Image view:** pan/zoom (wheel, drag), fit-to-window, pixel readout in
  calibrated units, colormaps (gray, inferno, viridis, …), contrast from a
  histogram with percentile auto-scaling, gamma, and a scale bar.
- **Stacks:** a slider bar under the image, dragged to scrub through the frames,
  with a frame number readout (no playback). Neighbouring frames are prefetched
  so scrubbing stays smooth. Sum or mean projection is available as an option.
- **SI layout:** navigator image on top, with a tabbed pane under it:
  **Spectrum** and **Line profile**. The navigator can be the simultaneous
  HAADF, the SI total counts, or any energy-window or element map.
  - Drawing or dragging a profile line switches to the profile tab.
    Picking the cursor or region tools brings back the spectrum.
  - Image and stack views get the same pane for line profiles only, once the
    line tool is picked or a line exists.
  - The **Histogram** tab is always there (also with no regions), so every
    image and map has a pane under it.
- **Resizable panes:** drag the gaps beside the side panes to set their
  widths, and the bar between the image and the pane below to set its
  height. Double-click a handle to reset it. Sizes and the active tab are
  remembered in the browser.
- **Spectrum plot:** log/linear y, zoom/pan, auto-range, an energy readout
  under the mouse, and overlay of several spectra with a colour per ROI.
- **Composite maps:** RGB/CMY overlay of up to 3 to 6 element maps on the HAADF.
- **Layers tab** (right column, after Quantify):
  - The main viewer's layer list, as in the panel floating over the image:
    visibility, colour, opacity (merged view) and remove. Clicking a layer
    edits its contrast.
  - It is there even with a single image, when the floating panel isn't
    shown.
  - Both edit the same layer state (`LayersPanelProps`, published by the
    first viewer mounted through `state/layersTab.ts`).
  - The column results' shape layers (§4.26) go in it too.
- **Contrast histogram** (toolbar above the image):
  - Dragging a limit line sets that limit. The lines are grabbed within
    5 px, or a quarter of the window's width if narrower, so a narrow
    window can still be moved. Dragging between the lines moves the window,
    keeping its width. Dragging elsewhere does nothing. The cursor shows
    which (resize, grab).
  - Right-click opens a small popover to type Min and Max, with "Symmetric
    about 0". Locked symmetric, there is one ± field; dragging a line sets
    ±|value|; dragging between the lines does nothing; Auto and Min–max are
    made symmetric; "±" shows between the limits.
  - **Auto and Min–max are toggles** (one at a time, off at first, kept in the
    browser): with one on, every image gets those limits each time it changes
    (a stack's frame, an in-situ series, another dataset). One setting for the
    whole app (`ui.contrastMode`). Off, limits stay as they are.
  - Limits set by hand switch it off for that image only
    (`DisplayParams.held`, saved with the project); pressing a toggle there
    picks it up again.
  - Views through images of different ranges (a sweep, a PCA's maps, 4D-STEM
    patterns and virtual images, an energy window's map, the cross-section)
    have Auto on from the start (`DisplayParams.follows`) and can be switched
    off one by one. The FFT has a toggle of its own.
  - The rule is `contrastModeOf` and the limits `limitsOf`
    (`viewer/contrast.ts`); views apply them through `autoContrast`
    (`views/useImageDisplay.ts`), the toolbar only sets the toggle.
  - The lock is part of the layer's display (`DisplayParams.symmetric`).
    Maps drawn with the diverging map (strain, rotation) start locked.

### 4.3 Cursor and area spectra (SI)
- **Point cursor:** a draggable crosshair, nudged with arrow keys. Optional
  n × n binning around the cursor helps with noisy data. The spectrum updates
  live over the WebSocket, coalesced to one in-flight request at a time.
- **Area ROIs:** rectangle, ellipse and polygon. Each gives the sum or mean
  spectrum. Several ROIs can be on screen at once, each colour-coded on both the
  image and the spectrum, and each can be renamed, hidden or deleted.
- **Reverse direction:** drag an energy span on the spectrum and the navigator
  shows the map of that window live.
- Any ROI spectrum can be sent to the EDX panel as the active spectrum for
  fitting.

### 4.7 Line profiles (M6, done)
- **Line tool** on every image view: the ╱ button beside Pan on images and
  stacks, or in the spectrum-image navigator's tools.
  - Drag to draw a line; Shift snaps the angle to 15°.
  - Drag an endpoint or the line itself to change it. Delete removes the
    selected line.
  - Each line shows its length in calibrated units, and its width as a band
    when the width is over 1 px.
  - Lines belong to their view and are cleared when the data is rebinned.
- **Profiles** are computed in the browser from the frames already shown, so
  they update live while dragging, with no network calls (`viewer/profile.ts`).
  - About one sample per pixel along the line, bilinear between pixel
    centres. Each sample is the mean across the line's width.
  - Masked (NaN) pixels and samples off the image are left out.
- **Profile panel** (the Line profile tab under the image), one series per
  visible layer and line.
  - Overlaying element maps (computed, fitted or composition) gives element
    or composition profiles beside the HAADF. No distance × energy cube is
    needed: maps and window sums are linear in the counts.
  - Maps use their element colour. The base image is grey, on its own
    right-hand axis.
  - Further lines are dashed.
  - Options: per-line width and visibility, Normalise (max = 1) and CSV
    export.
  - Hovering the plot marks the position on the lines.
- **Spectrum along the line** (spectrum images): click the profile for the
  spectrum at that point, or drag for a stretch of it.
  - The spectrum is summed over the line's band (a point covers 1 px along
    the line) and drawn in the line's colour on the spectrum plot.
  - The pick is kept as fractions of the line, so it follows the line when it
    moves.

### 4.12 Grid and merged views, split bottom pane (M11, done)

For every kind of data: the images in the viewer can be shown **merged**
(one composite, as overlays work now) or as a **grid** (one panel each).
The pane under the image can be split to show two of its tabs side by side.

**M11a: Grid / Merged switch.**
- **The switch:** a *Merged | Grid* toggle in the viewer toolbar, plus a
  shortcut (G).
  - The default follows the content: **merged** for element maps over a
    spectrum image (as now), **grid** for several plain images (ADF, BF,
    DPC… from one `.emd`).
  - Once the user picks a mode, it is remembered for that kind of view
    (spectrum image, images).
- **What can be shown together:**
  - The selection rules relax. Several plain images can now be selected
    together (⌘-click), which today is refused ("Images can only be
    overlaid on a spectrum image").
  - Merged needs the same pixel size, as overlays do now. Grid accepts mixed
    sizes.
  - Stacks and line scans stay on their own, as now.
- **Grid layout:**
  - One panel per layer: the SI navigator (ADF or total counts) first, then
    the maps or images in selection order.
  - Columns are chosen to make the panels as large as possible for their
    aspect ratio.
  - Each panel shows its name and value readout; only the first shows a
    scale bar.
- **Linked panels:**
  - Panels of the same pixel size share pan and zoom (one view transform),
    so zooming one zooms all.
  - The SI cursor, ROIs and profile lines are drawn on every panel, and can
    be moved or drawn from any of them.
  - Mixed sizes pan and zoom independently.
- **Contrast:** each panel keeps its own display settings (contrast,
  colormap or element colour, as in merged). Clicking a panel makes it the
  one the toolbar edits (the "editing" chip, as for layers now).
- **Profiles:** the Line profile tab plots every panel's profile, as it does
  for layers.
- **Save PNG:** saves the grid as shown, with a label per panel, or the
  composite in merged mode.
- **Implementation:**
  - A `ViewerGrid` built from the same `ViewLayer` list that
    `LayeredViewer` builds, so both modes share loading, contrast and
    profiles.
  - `ImageView` gains an optional shared view transform from the display
    store, so linked panels stay in step.
- **Maps for EELS (and EDS) from energy windows:**
  - Shift-drag on the spectrum makes an energy window: a map dataset under
    the SI (e.g. "640–660 eV") that joins the view and can join the grid or
    the composite like an element map. Windows are edited by dragging their
    edges or inside, and deleted with Delete or the right-click menu.
  - The grey *main window* (the whole range by default) is the *Virtual
    image* navigator: the SI summed over it. It can be resized and moved but
    not deleted; double-click it to get the whole range back.
  - Background-subtracted EELS edge maps come with M10e.

**M11b: split bottom pane.**
- Any two tabs of the pane under the image (Spectrum, Line profile, and
  later Low loss / Core loss) can be shown side by side or stacked, with a
  draggable divider.
- Two ways to split:
  - a *Split* button in the tab bar, which puts the next tab beside (or
    below, in the last used orientation) the current one;
  - dragging a tab onto the pane, with the target half highlighted while
    dragging, as editors do: the left or right third makes two columns with
    the tab on that side; on the middle third, the upper or lower half makes
    two rows.
- Dragging a tab back onto the tab bar, or *Unsplit*, returns to one tab.
- The split, its orientation and each orientation's divider position are
  remembered.
- Each half keeps its own controls (axis zoom, Linear/Log, legend).
- The *focused* half (the one last clicked) is the one the T key cycles and
  the line-scan image follows (low/core-loss tab).

**Order:** after M10c. Linked low/core-loss pairs then gain the split pane.

### 4.17 Grid panels arranged by hand (M15, done)

In the Grid view, a panel is moved by dragging the strip along its top edge
(a grip shows on hover). A bar shows where it lands: left or right of another
panel (into that row), or above or below it (a new row). Panels in a row share
its width and the rows share the height; images fit their panels. The
arrangement is kept per view for the session (`gridLayouts` in the ui
store); panels added later join the last row, removed ones leave it. *Reset
layout* goes back to the automatic grid, whose short last row keeps the
column width. *Save PNG* lays the figure out in the same rows (a shorter row
centred). `components/ViewerGrid.tsx`, `figureLayout` in `viewer/snapshot.ts`.

**Swipe** (a before/after or image comparison slider): a panel dropped onto
the middle of another (an outline over it shows) joins it in one cell, the
target on the left. The images are stacked at one pan and zoom, each shown
between the dividers around it; dragging a divider shows more of one image
and less of its neighbour. A divider is fixed in the images (at a column of
them): panning and zooming move it with them, so each band keeps the same
part of the images; one panned out of the cell isn't drawn. Dropping a third panel (or another swipe) adds
another divider (evenly spread again). Only images of one pixel size swipe
(a notice otherwise). Each band is its image: clicking it edits that image,
its label sits at the band's left; the scale bar is the rightmost image's.
Right-click the swipe: *Split* (back to a panel each, where the swipe was if
the grid was arranged by hand, else the automatic grid); its images' own
right-click menus (regions) aren't offered there. Kept per view
(`gridSwipes` in the ui store: keys left to right and the dividers as
fractions of the images' width) and saved with an analysis; *Reset layout* splits
them too; *Save PNG* puts a swipe's images side by side. `SwipeCell` in
`components/ViewerGrid.tsx`.

### 4.22 Focus mode (M20, done)

As panes and tabs multiply, a way to work on one of them without the rest of
the interface around it: e.g. the spectrum tab while adjusting the
components of a curve fit one by one.

**The idea (the user's):** a button or shortcut that lifts the current pane
or tab out of the layout and shows it at about 80–90 % of the window, on top
of the interface, with everything behind it blurred and dimmed.

Built for two panes, the spectrum pane and the datasets pane; focus for
other panes or tied to a process is not planned.

**The spectrum pane (built).** *Shift F* (any view with a bottom pane)
lifts the bottom pane's active half (when split, only the half in use) over
the interface, blurred and dimmed behind it; the right-hand pane (FFT, Info,
Process, Quantify) comes up as a strip on the right (unless folded; `]`
folds it in focus too). On the left a handle pulls out the navigator image
in a flap (its layer toolbar and image; drag the cursor there, or the arrow
keys), sized to the image's shape (as tall as the window allows and as
wide as that needs, or narrower and shorter for a wide image; at least
220 px wide), centred on the tab, a folder tab reading "Navigator"; the pane narrows to make room and widens again when the flap
closes; whether the flap is open is remembered. Handles in the gaps beside
the pane resize the right-hand pane (at least 240 px) and the navigator's
flap (its most width; it keeps the image's shape); the pane takes the rest
(at least 320 px). Both widths are remembered; a double-click resets one.
In the flap the images are always merged (no grid, no Merged/Grid switch
or G), and a menu pinned to the image area's top-left corner (faint until
hovered; it does not move with pan or zoom) chooses the navigator, as the
Navigator menu above the viewer does. Shift F again, Esc (after
any open menu or dialog) or a click on the backdrop leaves. The panes are
the live ones, fixed in place by CSS (classes `focus-mode`, `focus-nav`,
`focus-right` on `<html>`), so zoom, cursor and edits carry over and
nothing is remounted; menus and dialogs stay above them. No focus button
(the shortcut only, as asked).

**The datasets pane (built).** *Shift F* with the pointer over the datasets
pane shows the processing of everything in the highlighted dataset's
workspace (its file, or the folder or link group it belongs to; not every
file loaded) as family trees over the blurred interface: each raw dataset
at the top of its own tree (several side by side; a file's name above its
trees when there are several files), branching down to everything made
from it (`parent_id` / `derived_from`), with the list's grouping (results of
one type are one node, folded, that opens into a list; link boxes as
separate nodes). Dragging with the left button pans the view. A node with children folds (a button on its line
down, "+n" when folded); *Collapse all* (only the raw data left) and
*Expand all* (groups opened too) in the header. The highlighted dataset is
outlined; titles take up to two lines. Right-click a dataset → *Show* (or
double-click it): focus mode closes and the main view shows it alone; or
*Rename…* (in place), *Export…* (the export dialog) and *Delete* (undoable
with ⌘Z), as in the list, focus mode staying open. Esc,
Shift F or a click on the backdrop leaves.

### 4.24 Background jobs flap (built)

A folder tab on the bottom edge at the left, just above the status bar
("▴ Jobs", the Navigator tab's look turned to poke up; a badge with the
number running), opens a drawer above it, the tab staying joined to the
drawer's top-left: every queued or running job with its progress bar, message and Cancel,
then the three latest to finish (done, with how long it took; failed, with
the error; cancelled), each with how long ago. It polls `GET /api/jobs`
(every 0.7 s while a job runs or the panel is open, else every 4 s; the
list leaves results out). Jobs record when they started and finished. When
a job finishes, the files are synced (`syncFiles`), so its results reach the
dataset list whichever panel started it.

### 4.26b Process pane split (built)

(2026-11-27: the list view was removed; the Process tab is tiles only,
unnumbered, every process with an icon.)

Multi-step analyses (columns → sublattices → neighbourhoods → cells, cages)
moved between processes and plots at every step. Now:
- Dragging a process's icon (its tile, or the open process's title) onto
  the Process tab splits it: the left / right third puts it beside, the
  middle above or below, the tab's own tiles in the other half, as the bottom pane's tabs split (same drop zones and
  divider; the share is remembered).
- The split-off process has its own title: its icon (dragged to move it
  to another side, or to swap in another process), the dataset it works on,
  a pin (default on: it stays on that dataset when another is clicked; off:
  it follows the tab's) and × to close it. Remembered per browser
  (`si-viewer.processSplit`).
- Working in a process (opening its tile, or a click in it) brings its plot
  forward in the pane under the image, when shown: Neighbourhoods →
  Neighbourhood, Sublattices → Cell.
- The right-hand pane's tabs shrink at narrow widths (they pushed it
  sideways).
- Links: where a section needs another process ("Fit the atomic columns
  first", "Make a mask", "pick lattice vectors in a neighbourhood", "Fit
  them" after adding cage centres, the empty Neighbourhood and Cell plots),
  the words open it: split off beside the one asking (pinned to its
  image), or, when asked from the split-off process, in the tab's own view
  (grid: opened; list: unfolded and scrolled to); one already showing is
  just brought forward (`components/ProcessLink.tsx`).
- Picks kept with the analysis: a neighbourhood's clusters setting,
  lattice vectors and cage settings, and the Columns' cell (reference,
  vectors, sites, radius) are kept on those datasets (`atomic.picks`,
  `PUT …/atomic/picks`), saved a moment after each change and read back
  for datasets the page has none for (`state/picks.ts`). They survive a
  reload and are saved with an analysis; the cell's columns are placed
  again on loading, so the Cell plot comes back by itself.

### 4.26e Complex images (built, `abtem-plugin`)

- A complex image or stack (HyperSpy `ComplexSignal2D`; summary `complex`) is
  drawn as abTEM shows waves and CTFs: its phase as the colour (`phase`
  colormap, −180°–180°) and its magnitude as the brightness, like a DPC image
  (`GET …/frame?parts=true`: phase in degrees and magnitude, (2, h, w);
  `fetchComplexFrame`). Every other tool (profiles, histograms, thumbnails,
  crops) reads its magnitude (`processing/frames._numpy`). Filters are not
  applied to the drawn phase.
