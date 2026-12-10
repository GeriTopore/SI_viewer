# plugins/abtem — multislice simulations (abTEM) as an SI Viewer plugin

One job: simulation projects (structures → models → potentials → runs) whose
results open in the viewer like measured data. Design and phases:
`../../docs/ABTEM_PLUGIN_PLAN.md`.

## Three parts, two Python environments

| Part | Path | Runs in | Imports |
|---|---|---|---|
| Plugin (routes, project tree) | `src/si_viewer_abtem/plugin.py` + settings modules | the app (`si-viewer` env) | `si_viewer`, ASE; never abTEM |
| Worker (the simulations) | `src/si_viewer_abtem/worker/` | abTEM's own env (`engine.py`: `SI_VIEWER_ABTEM_ENV`, default `~/.si-viewer/abtem-env`) | abTEM; never `si_viewer` |
| Frontend (plain JS, three.js) | `frontend/src/` → built to `src/si_viewer_abtem/frontend/` | the browser | the core host, `../../frontend/src/plugins/host.ts` |

- The plugin reaches the core only through `PluginContext` (`../../backend/si_viewer/plugins.py`).
  Its `manifest` and `register(ctx)` are in `plugin.py`; routes live under `/api/plugins/abtem`.
- The plugin talks to the worker through `engine.call(command, request)`: one JSON line
  each way. A new simulation is a function in `worker/main.py` added to `COMMANDS`,
  plus a pydantic settings model on the plugin side (`runs.py`, `ctfs.py`, `stem.py`).
- A project is a folder: `<name>.hspy`, `structures/`, `models/`, `runs/`. A run computes
  in `runs/.tmp-<id>` and is renamed when it finishes (`runs.py`).

## Read first

The plan section for the phase, then the settings module and the worker function
for the same simulation. Do NOT load `plugin.py` whole (grep for the route) or
`frontend/src/index.js` whole.

## Commands (from the repo root)

- Tests: `plugins/abtem/.venv/bin/python -m pytest -c plugins/abtem/pyproject.toml --rootdir plugins/abtem plugins/abtem/tests`
- Frontend build: `npm --prefix plugins/abtem/frontend run build`; its tests (Node's runner): `npm --prefix plugins/abtem/frontend test`
- Interactive: the `si-viewer-abtem` launch configuration, http://localhost:8767, on
  `examples/abtem/MoS2 features/` (one pipeline; add a feature only while testing it).

## Check

Plugin tests pass, then the feature runs once end to end on 8767 and its result
opens in the viewer. `examples/abtem/` is never committed.
