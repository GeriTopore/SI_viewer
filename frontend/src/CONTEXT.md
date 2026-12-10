# frontend/src — the app in the browser

One job: show the backend's datasets and drive its processing. No computation on
data here beyond display (contrast, colormaps, the live FFT).

## Read first

- The feature's plan section: the § row in `../../docs/PLAN.md`.
- The nearest existing feature, as a pattern. Thickness is a small complete one:
  `state/thickness.ts` → `components/ThicknessSection.tsx` → its entry in
  `components/ProcessPanel.tsx` (`canEstimateThickness(d) && { … }`).

Do NOT load: `api/client.ts` or `styles.css` whole (about 2,000 and 7,300 lines; grep
for the call or class), `state/datasets.ts` whole, other features' stores.

## How a feature is laid out

1. `api/client.ts`: its types and one entry in `api` per route. A job is started
   there and followed with `followJob()`.
2. `state/<feature>.ts`: a Zustand store (`use<Feature>`), its settings per dataset
   id (`byId`), a `can<Do>(d)` test, a `<feature>Problem()` that says why Apply
   can't run, and `run`/`cancel` for its job. Jobs are followed in the store, not
   the component, so they finish if the tab closes.
3. `components/<Feature>Section.tsx`: the settings, added to the list in
   `components/ProcessPanel.tsx` with `id`, `title`, a short `tip`, and `section`.
4. A tab under the image: a `BottomTab` in `state/ui.ts`.
5. State that belongs to the open data and must be saved with a project: its
   store and keys in `PARTS` in `state/project.ts`.

## Rules

- UI text is labels, values and data-loss warnings. Tooltips about 50 characters.
- New dialogs and inputs reuse existing classes (`rebin-dialog`, axes + `cell-input`, props rows).
- Tabs under a viewer show in both grid and single view; never gate one on `!grid`.
- Tunable processing is guided: one step at a time, its diagnostics drawn in the viewer.

## Check

`npm --prefix frontend run build` (type-checks, then writes `../backend/si_viewer/static/`)
passes, then the feature is tried in the browser on http://127.0.0.1:8765 with real
data. There are no frontend unit tests.
