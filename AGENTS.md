# SI Viewer — where things live

A browser GUI for STEM data (images, stacks, EDX/EELS spectrum images, in-situ
series, 4D-STEM, ptychography) over HyperSpy/exSpy. FastAPI backend in the same
process as HyperSpy; React + TypeScript frontend served by it.

## Layout

| Path | What it is |
|---|---|
| `backend/si_viewer/session.py` | Dataset registry; `session_<technique>.py` hold each technique's methods (`Session` inherits them) |
| `backend/si_viewer/api/` | FastAPI routes, one file per feature |
| `backend/si_viewer/processing/` | Computation, one file per method; calls HyperSpy/exSpy, kemstem, pyxem |
| `backend/si_viewer/io/` | Readers: Velox `.emd` (VeloxLite shim), DM experiments, in-situ, py4DSTEM |
| `backend/si_viewer/propagation.py`, `propagators/` | Redoing derived datasets when their source changes |
| `backend/si_viewer/plugins.py` | Plugin host (discovery, manifest, `register(ctx)`) |
| `backend/tests/` | pytest, `test_<feature>.py` |
| `frontend/src/state/` | Zustand stores, one per feature |
| `frontend/src/components/` | Panes, sections and overlays |
| `frontend/src/viewer/`, `views/` | Image rendering (colormaps, contrast, FFT worker) and view layouts |
| `frontend/src/structure3d/`, `volume3d/` | 3D structure and volume views |
| `plugins/abtem/` | abTEM simulation plugin (own venv, own frontend bundle) |
| `docs/PLAN.md` | Architecture, milestones, and the index of feature plans in `docs/plan/` |
| `examples/` | Local test data, not committed |

## Go to

| Task | Read first |
|---|---|
| A feature's design or status | the § row in `docs/PLAN.md` → its `docs/plan/<area>.md` |
| Backend code (processing, session, routes) | `backend/si_viewer/CONTEXT.md` |
| Frontend code (stores, panes) | `frontend/src/CONTEXT.md` |
| 4D-STEM | `docs/4DSTEM_PLAN.md` |
| abTEM plugin | `plugins/abtem/CONTEXT.md` |
| Running remotely (SSH, cluster) | `docs/REMOTE_PLAN.md` |
| Where code for X lives, or what a change touches | `graphify query "<question>"` (see `CLAUDE.md`) |

## Commands (from the repo root)

- Run: `si-viewer --no-browser` → http://127.0.0.1:8765 (`.claude/launch.json`: `si-viewer`)
- Build the frontend into `backend/si_viewer/static/`: `npm --prefix frontend run build`
- Tests: `pytest -n 6 --dist worksteal` (all, in parallel), `pytest <file>` (one); frontend: `npm --prefix frontend test`; abTEM plugin: see `plugins/abtem/CONTEXT.md`

## Test data

- Curve fitting: the TiO Ti L2,3 PCA_4 `.hspy` in `examples/`; no new synthetic data.
- Ptycho / 3D: `examples/ptycho/tSTO_raw_rolled analysis.hspy`; never overwrite it.
- abTEM: `examples/abtem/MoS2 features/`, port 8767; keep it to one pipeline.

