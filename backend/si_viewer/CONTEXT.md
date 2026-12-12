# backend/si_viewer — the server: datasets, processing, routes

One job: hold the open datasets in memory and run HyperSpy/exSpy (and kemstem,
pyxem, rigidregistration) on them for the frontend.

## Read first

- The feature's plan section: the § row in `../../docs/PLAN.md`.
- The nearest existing feature, as a pattern. Thickness is a small complete one:
  `processing/thickness.py` → `session_spectra.py` (`compute_thickness`,
  `set_thickness`) → `api/thickness.py` → `propagators/eels.py` → `../tests/test_thickness.py`.

Do NOT load: `session.py` whole (about 1,450 lines; `graphify query` or grep for the method),
other techniques' `session_*.py`, `static/` (built frontend).

## How a feature is laid out

1. `processing/<feature>.py`: the computation on signals or arrays. A pydantic
   `<Feature>Options` model, `check_options()` that raises `ValueError`, and long work in
   chunks with a `report(fraction, message)` callback. No FastAPI, no `Session`.
2. `session_<technique>.py`: the mixin that `Session` inherits. Finds the source
   dataset, calls `processing`, and adds or replaces the result `Dataset`
   (`origin="<feature>"`, `parent_id=` its source).
3. `api/<feature>.py`: an `APIRouter`. Checks the request (`HTTPException` 400/422),
   runs anything slow as a `Job` (`jobs.py`: `job.report()` also cancels), returns the
   changed file summary. Included in `app.py`.
4. A new field on `Dataset` that must survive save/open goes in `project.py` `FIELDS`.
5. A result that can be redone when its source changes registers a `Process` in
   `propagators/` (see `propagation.py`).

## Rules

- Processing calls the library's own method; new code is glue around it.
- Coordinates: navigation pixels, x right, y down (`processing/regions.py`).
- On Windows a file open in the app can't be moved or deleted, so `io/release.py` reads small ones
  into RAM at opening and lets go of them. Read files through `io.load_file`, not `hs.load`.
- Data on the wire is binary `Float32Array` (`array_response` in `api/datasets.py`), not JSON lists.

## Check

`pytest backend/tests/test_<feature>.py` passes, with, where possible, a test that
compares the result with the library called directly. Tests needing data skip without it; in a
worktree set `SI_VIEWER_EXAMPLES` to the main checkout's `examples/`.
