"""The abTEM plugin: simulation projects and their structures.

A project is a folder::

    <name>/
      <name>.hspy        the analysis file (tree, views, results)
      structures/        structures as loaded
      models/            oriented supercells made from them
      runs/              simulation runs
"""

from __future__ import annotations

import atexit
import base64
import json
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Literal

import numpy as np

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from si_viewer import propagation
from si_viewer.plugins import PluginContext, PluginManifest
from si_viewer.session import classify

from . import __version__, engine
from .models import build_model, model_atoms, model_summary, preview, write_model
from .potentials import (
    HIDDEN_PROCESSES, MAX_GPTS, STACK_NAMES, UNITS, PotentialSettings, configs_of, grid, normalized,
    stack_bytes, title_of, to_signal, to_stack,
)
from .runs import (
    ANGSTROM_PER_UM, HrtemSettings, ImageSettings, WaveSettings, clear_unfinished, exit_planes_of, finish_run, max_semiangle,
    line_positions, new_run, position_axis, thickness_axis,
)
from .ctfs import (
    PSF_POINTS, CtfSettings, combinations, psf_signal, set_sweep_axis, stack_of, sweep_axes, sweep_stack,
    title_of as ctf_title, to_signal as ctf_signal, worker_request as ctf_request,
)
from .diffraction import CBED_KIND, register as register_diffraction
from .replace import swap
from .structures import StructureError, read_structure, structure_atoms

manifest = PluginManifest(
    id="abtem", name="abTEM", version=__version__, frontend=Path(__file__).parent / "frontend",
)
PROJECT_TYPE = "simulation"
ITEM_STRUCTURE = "structure"
ITEM_MODEL = "model"
RESULT_POTENTIAL = "potential"
POTENTIAL_KIND = "potential"
LABEL_POTENTIAL = "Potential"
ITEM_RUN = "run"
HRTEM_KIND = "hrtem"
ITEM_CTF = "ctf"
LABEL_CTF = "CTF"
LABEL_IMAGE = "Image"
IMAGE_QUANTITY = "Intensity (incident beam = 1)"
# Images of every combination of a sweep are one request to the long-running worker.
IMAGES_TIMEOUT = 600
CTF_COLORMAP = "phase"
# A wave's phase (Wavefunction, HRTEM exit wave) is circular: cmocean's phase map.
PHASE_COLORMAP = "phase"
# Image processes that mean nothing for a transfer function.
CTF_HIDDEN_PROCESSES = [
    "rebin", "filters", "mask", "fourier", "columns", "sublattices", "neighbourhoods", "pld", "pca", "curvefit", "align",
]
# A CTF's probe in vacuum as an image under it (coherent or effective).
LABEL_PSF = "PSF"
PSF_COLORMAP = "inferno"
ITEM_WAVE = "wavefunction"
WAVE_KIND = "wavefunction"
MAX_TILE = 64
# A wave's planes through depth; they open on the exit plane. A sum of phases means nothing.
WAVE_INTENSITY_STACK = {"frame": "Plane", "frames": "planes", "sum": "Sum", "start": "last", "planes": True}
WAVE_PHASE_STACK = {**WAVE_INTENSITY_STACK, "projections": False}


class PathBody(BaseModel):
    path: str


class PsfBody(BaseModel):
    """Which form of a CTF's probe its PSF image shows, and (while the CTF is
    being edited) the settings to form it from."""

    form: Literal["coherent", "effective"] = "effective"
    settings: CtfSettings | None = None
    # Saved with the project (always when it is made).
    save: bool = True


class ModelBody(BaseModel):
    uvw: list[int] = Field(min_length=3, max_length=3)
    repeats: list[int] | None = Field(default=None, min_length=3, max_length=3)
    seed: int = Field(default=0, ge=0)


def _zone_name(uvw) -> str:
    return "[" + " ".join(str(x) for x in uvw) + "]" if any(abs(x) > 9 or x < 0 for x in uvw) else "[" + "".join(str(x) for x in uvw) + "]"


def add_model(ctx: PluginContext, entry, structure, uvw, repeats, seed: int = 0):
    """Build the model of ``structure`` along [uvw], write it to the project's
    ``models/`` folder and add it under the structure, saved."""
    source = entry.path / structure.plugin["settings"]["file"]
    model, info = build_model(source, uvw, repeats, seed)
    folder = entry.path / "models"
    folder.mkdir(exist_ok=True)
    nx, ny, nz = info["repeats"]
    zone = _zone_name(info["uvw"])
    target = _free_name(folder, f"{structure.title} {zone} {nx}x{ny}x{nz}.extxyz")
    write_model(model, target)
    settings = {
        **model_summary(model),
        "file": target.relative_to(entry.path).as_posix(),
        "structure": structure.id,
        "uvw": info["uvw"],
        "axes": info["axes"],
        "repeats": info["repeats"],
        "strain_percent": info["strain_percent"],
        "seed": seed if info["mixed"] else None,
    }
    ds = ctx.add_item(
        entry, ITEM_MODEL, "Model", f"{zone} {nx}×{ny}×{nz}", settings, f"{len(model)} atoms", parent=structure,
    )
    try:
        ctx.save_project(entry)
    except Exception:
        ctx.session._remove(ds)
        target.unlink(missing_ok=True)
        raise
    return ds


def create_project(ctx: PluginContext, path: str | Path):
    """A new, empty project in the folder ``path`` (made here). ValueError if
    it can't be: the folder is in use or its parent doesn't exist."""
    folder = Path(path).expanduser().resolve()
    if not folder.parent.is_dir():
        raise ValueError(f"The folder {folder.parent} does not exist")
    existed = folder.exists()
    if existed and (not folder.is_dir() or any(folder.iterdir())):
        raise ValueError(f"{folder.name} already exists: choose another name")
    (folder / "structures").mkdir(parents=True)
    (folder / "runs").mkdir()
    entry = ctx.add_project(folder, PROJECT_TYPE, folder.name)
    try:
        ctx.save_project(entry)
    except Exception:
        ctx.session.close_file(entry.id)
        shutil.rmtree(folder if not existed else folder / "structures", ignore_errors=True)
        if existed:
            shutil.rmtree(folder / "runs", ignore_errors=True)
        raise
    return entry


def _free_name(folder: Path, name: str) -> Path:
    """``folder/name``, numbered if that is taken."""
    target = folder / name
    stem, suffix = target.stem, target.suffix
    n = 2
    while target.exists():
        target = folder / f"{stem} {n}{suffix}"
        n += 1
    return target


def add_structure(ctx: PluginContext, entry, path: str | Path):
    """Read the CIF at ``path``, copy it into the project and add it to the
    tree, saved. StructureError (nothing changed) if it can't be read."""
    source = Path(path).expanduser()
    if not source.is_file():
        raise StructureError(f"File not found: {source}")
    info = read_structure(source)
    folder = entry.path / "structures"
    folder.mkdir(exist_ok=True)
    copy = _free_name(folder, source.name)
    shutil.copy2(source, copy)
    detail = f"{info['atoms']} atoms"
    settings = {**info, "file": copy.relative_to(entry.path).as_posix(), "source": str(source)}
    ds = ctx.add_item(entry, ITEM_STRUCTURE, "Structure", source.stem, settings, detail)
    try:
        ctx.save_project(entry)
    except Exception:
        ctx.session._remove(ds)
        copy.unlink(missing_ok=True)
        raise
    return ds


def register(ctx: PluginContext) -> None:
    router = APIRouter()

    def project(file_id: str):
        entry = ctx.session.files.get(file_id)
        if entry is None or not entry.plugin or entry.plugin.get("id") != manifest.id:
            raise HTTPException(404, f"Not a simulation project: {file_id}")
        return entry

    def item(dataset_id: str, *kinds: str):
        ds = ctx.session.datasets.get(dataset_id)
        if ds is None or not ds.plugin or ds.plugin.get("id") != manifest.id or ds.plugin.get("item") not in kinds:
            raise HTTPException(404, f"Not a {' or '.join(kinds)}: {dataset_id}")
        return ds

    def item_file(ds) -> Path:
        path = ctx.session.file_of(ds).path / ds.plugin["settings"]["file"]
        if not path.is_file():
            raise HTTPException(404, f"{ds.plugin['settings']['file']} is missing from the project")
        return path

    def install_job():
        """The install of abTEM under way, if any."""
        kind = f"{manifest.id}:{engine.INSTALL_KIND}"
        return next((j for j in ctx.app.state.jobs.jobs.values() if j.kind == kind and j.active), None)

    @router.get("/engine")
    def get_engine() -> dict:
        """Whether abTEM is installed, and the install under way."""
        job = install_job()
        return {**engine.status(), "gpu": engine.gpu(), "job": job.summary(with_result=False) if job else None}

    @router.post("/engine/install")
    def post_engine_install() -> dict:
        """Install abTEM into its own environment, as a job."""
        if install_job() is not None:
            raise HTTPException(409, "abTEM is already being installed")
        if engine.status()["installed"]:
            raise HTTPException(409, "abTEM is already installed")
        job = ctx.submit_process(engine.INSTALL_KIND, f"Install abTEM {engine.ABTEM_VERSION}", engine.setup_command())
        return job.summary()

    @router.post("/engine/gpu")
    def post_engine_gpu() -> dict:
        """Add what abTEM needs to compute on the GPU to its environment, as a job."""
        if install_job() is not None:
            raise HTTPException(409, "abTEM is being installed")
        if run_under_way():
            raise HTTPException(409, "Wait for the simulation to finish")
        if not engine.status()["installed"]:
            raise HTTPException(409, "Install abTEM first")
        gpu = engine.gpu()
        if gpu is None:
            raise HTTPException(409, "No NVIDIA GPU was found")
        if gpu["error"]:
            raise HTTPException(409, gpu["error"])
        if gpu["installed"]:
            raise HTTPException(409, "The GPU is already set up")
        service.close()  # its worker holds files of the environment
        job = ctx.submit_process(engine.INSTALL_KIND, "Set up the GPU for abTEM", engine.gpu_command())
        return job.summary()

    @router.post("/projects")
    def post_project(body: PathBody) -> dict:
        """Create a project in the new folder ``path``. Returns its file."""
        try:
            entry = create_project(ctx, body.path)
        except (ValueError, OSError) as e:
            raise HTTPException(422, str(e))
        return {"file": entry.summary(ctx.session)}

    @router.post("/projects/{file_id}/structures")
    def post_structure(file_id: str, body: PathBody) -> dict:
        """Add the CIF at ``path`` to the project. Returns its file and the new item."""
        entry = project(file_id)
        try:
            ds = add_structure(ctx, entry, body.path)
        except (StructureError, OSError) as e:
            raise HTTPException(422, str(e))
        return {"file": entry.summary(ctx.session), "dataset_id": ds.id}

    @router.get("/structures/{dataset_id}/atoms")
    def get_atoms(dataset_id: str) -> dict:
        """The atoms of a structure item, to draw (see ``structure_atoms``)."""
        ds = item(dataset_id, ITEM_STRUCTURE, ITEM_MODEL)
        path = item_file(ds)
        try:
            return model_atoms(path) if ds.plugin["item"] == ITEM_MODEL else structure_atoms(path)
        except StructureError as e:
            raise HTTPException(422, str(e))

    @router.post("/items/{dataset_id}/replace")
    def post_replace(dataset_id: str, by: str) -> dict:
        """Update in place: ``by``, a copy just made with other parameters,
        takes ``dataset_id``'s place (``replace.swap``). Returns the file."""
        old, new = ctx.session.datasets.get(dataset_id), ctx.session.datasets.get(by)
        if old is None or new is None:
            raise HTTPException(404, "Not open")
        try:
            swap(ctx.session, old, new)
        except ValueError as e:
            raise HTTPException(422, str(e))
        entry = ctx.session.file_of(old)
        ctx.save_project(entry)
        return {"file": entry.summary(ctx.session), "dataset_id": old.id}

    def potentials_of(model) -> list:
        return [
            d for d in ctx.session.siblings_in_file(model.file_id)
            if d.parent_id == model.id and d.plugin and d.plugin.get("label") == LABEL_POTENTIAL
        ]

    def potential_object(dataset_id: str):
        """A Potential (a stack of slices under its model)."""
        ds = ctx.session.datasets.get(dataset_id)
        if ds is None or not ds.plugin or ds.plugin.get("id") != manifest.id or ds.plugin.get("label") != LABEL_POTENTIAL:
            raise HTTPException(404, f"Not a potential: {dataset_id}")
        return ds

    def potential_job(model):
        """The potential being computed for ``model``, if any."""
        kind = f"{manifest.id}:{POTENTIAL_KIND}:{model.id}"
        return next((j for j in ctx.app.state.jobs.jobs.values() if j.kind == kind and j.active), None)

    @router.get("/models/{dataset_id}/potential")
    def get_potential(dataset_id: str) -> dict:
        """The model's potentials, and the one being built."""
        model = item(dataset_id, ITEM_MODEL)
        job = potential_job(model)
        return {
            "results": [{"dataset_id": d.id, "settings": d.plugin["settings"]["potential"]} for d in potentials_of(model)],
            "job": job.summary(with_result=False) if job else None,
            "max_gpts": MAX_GPTS,
        }

    @router.post("/models/{dataset_id}/potential")
    def post_potential(dataset_id: str, body: PotentialSettings) -> dict:
        """Build the potential's slices as a job. Its result is a Potential (a
        stack, whose Sum is the projected potential) under the model. The same
        settings again just give that Potential."""
        model = item(dataset_id, ITEM_MODEL)
        entry = ctx.session.file_of(model)
        wanted = body.model_dump()
        # Potentials made before frozen phonons have none of their settings.
        same = next((d for d in potentials_of(model) if normalized(d.plugin["settings"]["potential"]) == wanted), None)
        if same is not None:
            result = {"file": entry.summary(ctx.session), "dataset_id": same.id}
            return {"id": None, "status": "done", "progress": 1.0, "message": "", "error": None, "result": result}
        if not engine.status()["installed"]:
            raise HTTPException(409, "Install abTEM first")
        if potential_job(model) is not None:
            raise HTTPException(409, "This model's potential is already being computed")
        nx, ny, slices = grid(model.plugin["settings"]["cell"], body)
        if max(nx, ny) > MAX_GPTS:
            raise HTTPException(422, f"{nx} × {ny} pixels: the limit is {MAX_GPTS} per side")
        if stack_bytes(nx, ny, slices) > ctx.max_result_bytes:
            size = stack_bytes(nx, ny, slices) / 1024**3
            raise HTTPException(422, f"{nx} × {ny} × {slices} slices is {size:.1f} GB: the limit is {ctx.max_result_bytes / 1024**3:g} GB")

        folder = Path(tempfile.gettempdir()) / "si-viewer-abtem" / model.id
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        request = {
            **wanted,
            "gpts": [nx, ny],
            "model": str(item_file(model)),
            "output": str(folder / "slices.npy"),
            "workers": ctx.threads,
        }
        (folder / "request.json").write_text(json.dumps(request), encoding="utf-8")

        def on_result(result: dict) -> dict:
            try:
                current = ctx.session.datasets.get(model.id)
                if current is None:
                    raise ValueError("The model was deleted while its potential was computed")
                array = np.load(result["path"])
                title = title_of(body)
                thickness = result["slice_thickness"][0]
                settings = {
                    "result": RESULT_POTENTIAL,
                    "potential": wanted,
                    "model": model.id,
                    "gpts": result["shape"][1:],
                    "sampling_xy": result["sampling"],
                    "slices": result["shape"][0],
                    "slice_thickness": thickness,
                    "units": UNITS,
                    "abtem": result["abtem"],
                }
                made = ctx.add_dataset(
                    current, to_stack(array, result["sampling"], thickness, title), title, settings,
                    label=LABEL_POTENTIAL, stack=STACK_NAMES, hidden_processes=HIDDEN_PROCESSES,
                )
                ctx.save_project(entry)
                return {"file": entry.summary(ctx.session), "dataset_id": made.id}
            finally:
                shutil.rmtree(folder, ignore_errors=True)

        job = ctx.submit_process(
            f"{POTENTIAL_KIND}:{model.id}",
            f"Potential of {model.title}",
            [str(engine.python_path()), "-I", str(engine.WORKER), "potential", str(folder / "request.json")],
            on_result,
        )
        return job.summary()

    def hrtem_job(potential=None):
        """The HRTEM run under way on ``potential`` (or on any)."""
        kind = f"{manifest.id}:{HRTEM_KIND}:"
        if potential is not None:
            kind += potential.id
        return next(
            (j for j in ctx.app.state.jobs.jobs.values() if j.active and (j.kind == kind or (potential is None and j.kind.startswith(kind)))),
            None,
        )

    service = engine.Service()
    atexit.register(service.close)

    def evaluate_ctf(body: CtfSettings, image: bool = True) -> dict:
        """``body``'s CTF from abTEM: its profiles, landmarks and (if
        ``image``) 2D form."""
        if not engine.status()["installed"]:
            raise HTTPException(409, "Install abTEM first")
        # shortcut: a swept CTF's profiles, PSF and probe (draw_psf, /ctfs/probe) are of its base settings, the
        # sweep ignored; sweep them per combination when a sweep of the Probe tab is wanted.
        try:
            return service.call("ctf", {**ctf_request(body), **({} if image else {"image_points": 0})})
        except engine.ServiceError as e:
            raise HTTPException(502, str(e))

    def ctf_image(body: CtfSettings, title: str) -> tuple:
        """The image of ``body``'s CTF and its plugin ``stack`` (none unless
        swept): with a sweep, a stack of the CTF's image of every combination."""
        axes = sweep_axes(body)
        if not axes:
            return ctf_signal(evaluate_ctf(body), title), None
        # shortcut: one worker call per combination (100 at most, each quick); one worker command for all of them if that is slow.
        return stack_of([ctf_signal(evaluate_ctf(c), title) for c in combinations(body)], axes), sweep_stack(axes)

    def ctf_object(dataset_id: str):
        """A CTF (an image of the 2D CTF)."""
        ds = ctx.session.datasets.get(dataset_id)
        if ds is None or not ds.plugin or ds.plugin.get("id") != manifest.id or ds.plugin.get("label") != LABEL_CTF:
            raise HTTPException(404, f"Not a CTF: {dataset_id}")
        return ds

    @router.post("/projects/{file_id}/ctfs")
    def post_ctf(file_id: str, body: CtfSettings) -> dict:
        """A new CTF in the project, with ``body``'s settings: an image of the
        2D CTF. Returns its file and the new dataset."""
        entry = project(file_id)
        title = ctf_title(body)
        signal, stack = ctf_image(body, title)
        ds = ctx.add_dataset(
            None, signal, title, {"result": ITEM_CTF, **body.model_dump()},
            label=LABEL_CTF, stack=stack, hidden_processes=CTF_HIDDEN_PROCESSES, entry=entry, colormap=CTF_COLORMAP,
        )
        try:
            ctx.save_project(entry)
        except Exception:
            ctx.session._remove(ds)
            raise
        return {"file": entry.summary(ctx.session), "dataset_id": ds.id}

    @router.put("/ctfs/{dataset_id}")
    def put_ctf(dataset_id: str, body: CtfSettings, save: bool = True) -> dict:
        """Change a CTF's settings and redraw its image (saved with the
        project unless ``save`` is false). Returns its file."""
        ds = ctf_object(dataset_id)
        signal, stack = ctf_image(body, ds.title)
        # An image becomes a stack or back, has other combinations, or (saved before CTFs were complex) another type.
        if signal.data.shape != ds.signal.data.shape or signal.data.dtype != ds.signal.data.dtype:
            ds.replace_signal(signal)
            ds.kind = classify(signal)
        else:
            ds.refresh_data(signal)
        plugin = {k: v for k, v in ds.plugin.items() if k != "stack"}
        ds.plugin = {
            **plugin, "settings": {"result": ITEM_CTF, **body.model_dump()}, "hidden_processes": CTF_HIDDEN_PROCESSES,
            **({"stack": stack} if stack else {}),
        }
        # Its PSF follows when saved (the Probe tab redraws it live; left as it was without an aperture).
        psf = psf_of(ds)
        if save and psf is not None and body.semiangle is not None:
            try:
                draw_psf(ds, body, psf.plugin["settings"]["form"])
            except HTTPException:
                pass
        entry = ctx.session.file_of(ds)
        if save:
            ctx.save_project(entry)
        return {"file": entry.summary(ctx.session)}

    def psf_of(ctf):
        """The CTF's PSF image (under it), if made."""
        return next((
            d for d in ctx.session.siblings_in_file(ctf.file_id)
            if d.parent_id == ctf.id and d.plugin and d.plugin.get("label") == LABEL_PSF
        ), None)

    def draw_psf(ctf, s: CtfSettings, form: str) -> tuple:
        """The probe ``s``'s lens forms, as ``ctf``'s PSF image in ``form``
        (coherent |ψ|², or the effective PSF): made under the CTF or redrawn
        in place. Returns the image and the worker's result (profiles, sizes)."""
        if s.semiangle is None:
            raise HTTPException(422, "A probe needs an aperture")
        if not engine.status()["installed"]:
            raise HTTPException(409, "Install abTEM first")
        try:
            result = service.call("probe", {**ctf_request(s), "probe_points": PSF_POINTS})
        except engine.ServiceError as e:
            raise HTTPException(502, str(e))
        title = f"PSF ({form})"
        settings = {"result": LABEL_PSF.lower(), "ctf": ctf.id, "form": form, "ctf_settings": s.model_dump(), "sizes": result["sizes"]}
        psf = psf_of(ctf)
        signal = psf_signal(result, form, title)
        # The coherent probe is a complex wave (phase as colour), the effective one an intensity.
        colormap = CTF_COLORMAP if form == "coherent" else PSF_COLORMAP
        if psf is None:
            psf = ctx.add_dataset(
                ctf, signal, title, settings,
                label=LABEL_PSF, hidden_processes=CTF_HIDDEN_PROCESSES, colormap=colormap,
            )
        elif signal.data.dtype != psf.signal.data.dtype:
            # Another form (wave ↔ intensity): a new revision, so it is drawn afresh.
            psf.replace_signal(signal)
        else:
            # Redrawn in place: its view is kept (a renamed title too).
            psf.refresh_data(signal)
        # Its contrast is redone each time it is redrawn.
        psf.plugin = {**psf.plugin, "settings": settings, "recontrast": True, "colormap": colormap}
        return psf, result

    @router.post("/ctfs/{dataset_id}/psf")
    def post_psf(dataset_id: str, body: PsfBody) -> dict:
        """The CTF's PSF image in ``form`` (made if it isn't), from ``settings``
        (those being edited) or the CTF's own; saved. Returns its file, the
        image, and the probe's radial profiles and sizes."""
        ctf = ctf_object(dataset_id)
        s = body.settings or ctf_settings_of(ctf)
        made = psf_of(ctf) is None
        psf, result = draw_psf(ctf, s, body.form)
        entry = ctx.session.file_of(ctf)
        if made or body.save:
            ctx.save_project(entry)
        keep = ("radial", "sizes", "sampling", "image_sampling", "shape", "extent", "wavelength")
        return {"file": entry.summary(ctx.session), "dataset_id": psf.id, **{k: result[k] for k in keep}}

    @router.post("/ctfs/evaluate")
    def post_ctf_evaluate(body: CtfSettings, image: bool = True) -> dict:
        """``body``'s CTF from abTEM: its profiles, landmarks and (if ``image``) 2D form."""
        return evaluate_ctf(body, image)

    @router.post("/ctfs/probe")
    def post_ctf_probe(body: CtfSettings) -> dict:
        """The probe ``body``'s lens forms (its aperture needed): the coherent
        |ψ|² and the effective point spread function (focal spread and source
        size), their radial profiles and sizes (see the worker's ``probe``)."""
        if body.semiangle is None:
            raise HTTPException(422, "A probe needs an aperture")
        if not engine.status()["installed"]:
            raise HTTPException(409, "Install abTEM first")
        try:
            return service.call("probe", ctf_request(body))
        except engine.ServiceError as e:
            raise HTTPException(502, str(e))

    def run_under_way() -> bool:
        """Whether any run is writing to a temporary run folder."""
        kinds = tuple(f"{manifest.id}:{kind}:" for kind in (HRTEM_KIND, WAVE_KIND, "stem", CBED_KIND))
        return any(j.active and j.kind.startswith(kinds) for j in ctx.app.state.jobs.jobs.values())

    def wave_job(potential):
        """The wavefunction being propagated through ``potential``, if any."""
        kind = f"{manifest.id}:{WAVE_KIND}:{potential.id}"
        return next((j for j in ctx.app.state.jobs.jobs.values() if j.kind == kind and j.active), None)

    @router.get("/potentials/{dataset_id}/wavefunction")
    def get_wavefunction(dataset_id: str) -> dict:
        """The wavefunction under way on the potential, if any."""
        job = wave_job(potential_object(dataset_id))
        return {"job": job.summary(with_result=False) if job else None}

    @router.post("/potentials/{dataset_id}/wavefunction")
    def post_wavefunction(dataset_id: str, body: WaveSettings) -> dict:
        """Send a plane wave or probe through the potential, as a job. Its
        result is a Wavefunction under the potential, with its intensity and
        phase as stacks through depth; the complex wave stays in the run."""
        source = potential_object(dataset_id)
        model = item(source.plugin["settings"]["model"], ITEM_MODEL)
        entry = ctx.session.file_of(source)
        if not engine.status()["installed"]:
            raise HTTPException(409, "Install abTEM first")
        if wave_job(source) is not None:
            raise HTTPException(409, "This potential already has a wavefunction under way")
        potential_settings = normalized(source.plugin["settings"]["potential"])
        configs = configs_of(potential_settings)
        if not all(1 <= n <= MAX_TILE for n in body.tile):
            raise HTTPException(422, f"Tiling: 1 to {MAX_TILE} per side")
        probe = body.beam == "probe"
        limit = max_semiangle(body.energy_kv, potential_settings["sampling"])
        if probe and body.semiangle > limit:
            raise HTTPException(422, f"Convergence: the sampling allows up to {limit:.0f} mrad")
        nx, ny = (n * t for n, t in zip(source.plugin["settings"]["gpts"], body.tile))
        planes = source.plugin["settings"]["slices"] + 1
        if max(nx, ny) > MAX_GPTS:
            raise HTTPException(422, f"{nx} × {ny} pixels: the limit is {MAX_GPTS} per side")
        # A probe at each position along a line (Å on the tiled cell).
        positions, distances = None, []
        if body.line is not None:
            if not probe:
                raise HTTPException(422, "A line of positions needs a probe")
            try:
                positions, distances = line_positions(body.line)
            except ValueError as e:
                raise HTTPException(422, str(e))
            extent = [n * p for n, p in zip((nx, ny), source.plugin["settings"]["sampling_xy"])]
            if not all(0 <= p <= e for xy in positions for p, e in zip(xy, extent)):
                raise HTTPException(422, f"Line: within {extent[0]:.1f} × {extent[1]:.1f} Å")
        # Complex values, two floats per pixel of each plane (of each frozen phonon configuration, each position).
        wave_bytes = 2 * stack_bytes(nx, ny, planes) * (configs or 1) * (len(positions) if positions else 1)
        if wave_bytes > ctx.max_result_bytes:
            size = wave_bytes / 1024**3
            shape = f"{nx} × {ny} × {planes} planes" + (f" × {configs} configs" if configs else "") + (
                f" × {len(positions)} positions" if positions else "")
            raise HTTPException(422, f"{shape} is {size:.1f} GB: the limit is {ctx.max_result_bytes / 1024**3:g} GB")

        if not run_under_way():
            clear_unfinished(entry.path)
        run_id, folder = new_run(entry.path)
        wanted = {**body.model_dump(), "potential": potential_settings}
        request = {
            **potential_settings,
            "gpts": source.plugin["settings"]["gpts"],
            "model": str(item_file(model)),
            "folder": str(folder),
            "beam": body.beam,
            "energy": body.energy_kv * 1e3,
            "semiangle": body.semiangle,
            "defocus": body.defocus,
            "cs": body.cs_um * ANGSTROM_PER_UM,
            "tile": body.tile,
            "position": None if positions else body.position,
            # Along a line: a probe at each, the wave kept as [position, plane, x, y].
            "positions": positions,
            "workers": ctx.threads,
        }
        (folder / "request.json").write_text(json.dumps(request), encoding="utf-8")
        title = (
            f"Probe {body.energy_kv:g} kV, {body.semiangle:g} mrad, Δf {body.defocus:g} Å"
            + (f", s 0–{distances[-1]:.4g} Å" if positions else "")
            if probe else f"Plane wave {body.energy_kv:g} kV"
        )

        def on_result(result: dict) -> dict:
            current = ctx.session.datasets.get(source.id)
            if current is None:
                shutil.rmtree(folder, ignore_errors=True)
                raise ValueError("The potential was deleted during the run")
            settings = {
                **wanted,
                "result": WAVE_KIND,
                "model": model.id,
                "potential_id": source.id,
                "run": f"runs/{run_id}",
                # wave.npy is [plane, x, y], or [config, plane, x, y] with frozen phonons; along a line
                # [position, plane, x, y] / [config, position, plane, x, y].
                "gpts": result["shape"][-2:],
                "planes": result["shape"][-3],
                "configs": result.get("configs", 0),
                "positions": len(positions) if positions else 0,
                "sampling_xy": result["sampling"],
                "extent": result["extent"],
                "slice_thickness": result["slice_thickness"],
                "position": result["position"],
                "intensity_scale": result["intensity_scale"],
                "abtem": result["abtem"],
            }
            final = finish_run(folder, run_id, wanted, {
                "mode": WAVE_KIND,
                "model": model.plugin["settings"]["file"],
                "outputs": {"wave": "wave.npy"},
                "axes": {
                    "order": (["config"] if settings["configs"] else []) + (["position"] if positions else []) + ["plane", "x", "y"],
                    "sampling": result["sampling"], "slice_thickness": result["slice_thickness"], "units": "Å",
                },
                **{k: settings[k] for k in ("gpts", "planes", "configs", "extent", "position", "intensity_scale", "abtem")},
            })
            wave = np.load(final / "wave.npy", mmap_mode="r")
            run = ctx.add_item(entry, ITEM_WAVE, "Wavefunction", title, settings, f"{settings['planes']} planes", parent=current)
            sampling, thickness = result["sampling"], result["slice_thickness"]
            quantity = "Intensity (share of the beam)" if probe else "Intensity (incident beam = 1)"
            if settings["configs"]:
                # The phase is of the first configuration; the intensity is the mean over all of them.
                phase = np.angle(wave[0])
                intensity = sum(np.abs(wave[i]) ** 2 for i in range(settings["configs"])) / settings["configs"]
                phase_name, intensity_name = "Wave phase (config 1)", f"Wave intensity (mean of {settings['configs']} configs)"
            else:
                phase, intensity = np.angle(wave), np.abs(wave) ** 2
                phase_name, intensity_name = "Wave phase", "Wave intensity"
            if positions:
                # Along a line each position is shown with its probe at the centre of the (periodic) tiled
                # cell, so the frames along s don't move: a roll of whole pixels.
                # shortcut: to the nearest pixel (≤ half a pixel off); a Fourier shift if sub-pixel matters.
                centre = [e / 2 for e in result["extent"]]
                phase, intensity = np.array(phase), np.array(intensity)
                for k, p in enumerate(positions):
                    shift = tuple(round((c - x) / s) for c, x, s in zip(centre, p, sampling))
                    phase[k] = np.roll(phase[k], shift, axis=(-2, -1))
                    intensity[k] = np.roll(intensity[k], shift, axis=(-2, -1))
            outputs = (
                (phase_name, phase, "Phase (rad)", "phase", "Phase", WAVE_PHASE_STACK),
                (intensity_name, intensity * result["intensity_scale"], quantity, "intensity", "Intensity", WAVE_INTENSITY_STACK),
            )
            # Along a line: [position, plane, x, y], a sweep stack over s, then depth z (plane 0: the incident wave).
            axes = position_axis(distances) + [{
                "param": "depth", "name": "z", "units": "Å", "values": [round(k * thickness, 6) for k in range(settings["planes"])],
            }] if positions else []
            made = None
            try:
                # Each is added directly under the run, so the last added is listed first.
                for name, data, label_quantity, output, label, names in outputs:
                    if axes:
                        signal = set_sweep_axis(to_stack(data.reshape(-1, *data.shape[-2:]), sampling, 1.0, name, label_quantity), axes)
                        names = {**sweep_stack(axes), "start": "last"}
                    else:
                        signal = to_stack(data, sampling, thickness, name, label_quantity)
                    made = ctx.add_dataset(
                        run, signal, name, {"result": f"{WAVE_KIND}-{output}", "run": run.id, "sweep": axes},
                        label=label, stack=names, hidden_processes=HIDDEN_PROCESSES,
                        colormap=PHASE_COLORMAP if output == "phase" else None,
                    )
                ctx.save_project(entry)
            except Exception:
                ctx.session._remove_tree(run)
                shutil.rmtree(final, ignore_errors=True)
                raise
            return {"file": entry.summary(ctx.session), "dataset_id": made.id}

        job = ctx.submit_process(
            f"{WAVE_KIND}:{source.id}",
            f"Wavefunction of {model.title}",
            [str(engine.python_path()), "-I", str(engine.WORKER), "wavefunction", str(folder / "request.json")],
            on_result,
        )
        return job.summary()

    def ctf_settings_of(ctf) -> CtfSettings:
        return CtfSettings(**{k: v for k, v in ctf.plugin["settings"].items() if k in CtfSettings.model_fields})

    def check_ctf_for(ctf, energy_kv: float, sampling: float) -> CtfSettings:
        """The CTF's settings, if it can form an image of a wave at ``energy_kv``
        sampled at ``sampling`` Å (else 422)."""
        s = ctf_settings_of(ctf)
        if abs(s.energy_kv - energy_kv) > 1e-6:
            raise HTTPException(422, f"{ctf.title} is for {s.energy_kv:g} kV; the run is {energy_kv:g} kV")
        limit = max_semiangle(energy_kv, sampling)
        for c in combinations(s):
            if c.semiangle is not None and c.semiangle > limit:
                raise HTTPException(422, f"{ctf.title}'s aperture is {c.semiangle:g} mrad; the sampling allows up to {limit:.0f} mrad")
        return s

    def swept_images(s: CtfSettings, request: dict, gpts, planes: int) -> tuple:
        """The image of every combination of ``s``'s sweep, of each of the
        ``planes`` (the run's thickness range; 1 without), as [plane ×
        combination, x, y] (the worker saves them as a file), and the worker's result."""
        combos = combinations(s)
        nx, ny = gpts
        n = planes * len(combos)
        if stack_bytes(nx, ny, n) > ctx.max_result_bytes:
            raise HTTPException(
                422, f"{nx} × {ny} × {n} images is {stack_bytes(nx, ny, n) / 1024**3:.1f} GB: "
                f"the limit is {ctx.max_result_bytes / 1024**3:g} GB",
            )
        folder = Path(tempfile.gettempdir()) / "si-viewer-abtem"
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / f"images-{uuid.uuid4().hex[:10]}.npy"
        try:
            result = service.call(
                "images", {**request, "ctfs": [ctf_request(c) for c in combos], "output": str(output)}, timeout=IMAGES_TIMEOUT,
            )
            return np.load(result["path"]), result
        finally:
            output.unlink(missing_ok=True)

    def form_image(run, ctf, coherence: str) -> tuple:
        """The image ``ctf`` forms of ``run``'s exit wave (as the HRTEM
        walkthrough: apply_ctf, then the intensity): its signal, title and
        settings. A stack if the run keeps its thickness range or the CTF
        sweeps: the run's axes first, then the CTF's."""
        settings = run.plugin["settings"]
        entry = ctx.session.file_of(run)
        s = check_ctf_for(ctf, settings["energy_kv"], settings["potential"]["sampling"])
        if coherence == "focal-series" and s.focal_spread == 0:
            coherence = "envelope"  # nothing to average over
        run_axes = settings.get("sweep") or []  # runs made before thickness ranges have none
        name = "exit_waves.npy" if run_axes else "exit_wave.npy"
        wave = entry.path / settings["run"] / name
        if not wave.is_file():
            raise HTTPException(404, f"{settings['run']}/{name} is missing from the project")
        axes = run_axes + sweep_axes(s)
        request = {
            **ctf_request(s), "wave": str(wave), "sampling": settings["sampling_xy"], "coherence": coherence, "planes": bool(run_axes),
        }
        try:
            if axes:
                array, result = swept_images(s, request, settings["gpts"][-2:], len(run_axes[0]["values"]) if run_axes else 1)
            else:
                result = service.call("image", request)
                array = np.frombuffer(base64.b64decode(result["image"]), np.float32).reshape(result["shape"])
        except engine.ServiceError as e:
            raise HTTPException(502, str(e))
        # With frozen phonons the exit wave has a wave per configuration; the image is their mean.
        configs = result.get("configs", 0)
        swept = " × ".join(f"{a['name']} {a['values'][0]:.4g} to {a['values'][-1]:.4g} {a['units']}" for a in axes)
        title = (
            f"Image · {ctf.title}, " + ", ".join(x for x in (None if s.sweep else f"Δf {s.defocus:g} Å", swept) if x)
            + (", focal series" if coherence == "focal-series" else "")
            + (f", {configs} phonon configs" if configs else "")
        )
        made = {"result": f"{HRTEM_KIND}-image", "run": run.id, "ctf": ctf.id, "ctf_settings": s.model_dump(),
                "coherence": coherence, "mean": result["mean"], "configs": configs, "sweep": axes}
        sampling = settings["sampling_xy"]
        signal = set_sweep_axis(to_stack(array, sampling, 1.0, title, IMAGE_QUANTITY), axes) if axes else to_signal(array, sampling, title, IMAGE_QUANTITY)
        return signal, title, made

    def add_image(run, ctf, coherence: str):
        """The image ``ctf`` forms of ``run``'s exit wave, added under the run
        (a stack of images if the CTF is swept)."""
        signal, title, settings = form_image(run, ctf, coherence)
        stack = sweep_stack(settings["sweep"]) if settings["sweep"] else None
        return ctx.add_dataset(
            run, signal, title, settings, label=LABEL_IMAGE, stack=stack, hidden_processes=HIDDEN_PROCESSES if stack else None,
        )

    def made_with_ctf(result: str):
        """Whether a dataset is a ``result`` of the plugin made with a CTF."""
        return lambda d: bool(
            d.plugin and d.plugin.get("id") == manifest.id and (d.plugin.get("settings") or {}).get("result") == result
            and (d.plugin.get("settings") or {}).get("ctf")
        )

    def run_of(session, d):
        run = session.datasets.get(d.plugin["settings"]["run"])
        if run is None:
            raise ValueError("Its run is gone")
        return run

    def ctf_cannot(session, d, ctf) -> str | None:
        """Why ``ctf`` as it is now can't form ``d`` again from its run."""
        try:
            settings = run_of(session, d).plugin["settings"]
            check_ctf_for(ctf, settings["energy_kv"], settings["potential"]["sampling"])
        except ValueError as e:
            return str(e)
        except HTTPException as e:
            return e.detail
        return None

    def redo_with_ctf(make):
        """A redo of a dataset made with a CTF: ``make(run, ctf, settings)``
        gives its new signal and settings; saved with the project."""
        def redo(session, d, values):
            try:
                signal, settings = make(run_of(session, d), session.datasets[d.made_from["id"]], d.plugin["settings"])
            except HTTPException as e:
                raise ValueError(e.detail)
            plugin = {**d.plugin, "settings": settings}
            if "sweep" in settings:  # an image: a stack when its CTF sweeps, else one image
                plugin = {k: v for k, v in plugin.items() if k not in ("stack", "hidden_processes")}
                if settings["sweep"]:
                    plugin = {**plugin, "stack": sweep_stack(settings["sweep"]), "hidden_processes": HIDDEN_PROCESSES}
            d.plugin = plugin
            d.replace_signal(signal)
            d.kind = classify(signal)
            ctx.save_project(session.file_of(d))
        return redo

    def remake_image(run, ctf, settings):
        signal, _, made = form_image(run, ctf, settings["coherence"])
        return signal, made

    # Settings that don't change an image: how the CTF is drawn, the helpers
    # that fill in the focal spread, and the probe's source.
    not_imaging = {"max_angle", "profile_angle", "cc_mm", "energy_spread", "source_size"}

    def ctf_changed(d, ctf) -> bool:
        """The CTF's settings that form an image are no longer those ``d`` was
        made with (a CTF is redrawn in place, keeping its revision and so its view)."""
        made = d.plugin["settings"]["ctf_settings"]
        try:
            made = CtfSettings(**{k: v for k, v in made.items() if k in CtfSettings.model_fields})
        except ValueError:  # pydantic's ValidationError: settings it can't read
            return False
        return ctf_settings_of(ctf).model_dump(exclude=not_imaging) != made.model_dump(exclude=not_imaging)

    # Images made with a CTF are out of date when the CTF changes, and redone from it.
    propagate_with_ctf = dict(
        origin=f"plugin:{manifest.id}", source=lambda d: d.plugin["settings"]["ctf"], cannot=ctf_cannot,
        changed=ctf_changed, rate=1.0,
    )
    propagation.register(propagation.Process(
        label="HRTEM image", redo=redo_with_ctf(remake_image), applies=made_with_ctf(f"{HRTEM_KIND}-image"),
        **propagate_with_ctf,
    ))

    @router.get("/projects/{file_id}/ctfs")
    def get_ctfs(file_id: str) -> list[dict]:
        """The project's CTFs: id, title and settings."""
        entry = project(file_id)
        return [
            {"id": d.id, "title": d.title, "settings": ctf_settings_of(d).model_dump()}
            for d in ctx.session.siblings_in_file(entry.id)
            if d.plugin and d.plugin.get("id") == manifest.id and d.plugin.get("label") == LABEL_CTF
        ]

    @router.post("/runs/{dataset_id}/images")
    def post_run_image(dataset_id: str, body: ImageSettings) -> dict:
        """Apply a CTF to an HRTEM run's exit wave: its image, added under the
        run and saved. Returns the file and the image."""
        run = item(dataset_id, ITEM_RUN)
        if run.plugin["settings"].get("result") != HRTEM_KIND:
            raise HTTPException(404, f"Not an HRTEM run: {dataset_id}")
        if not engine.status()["installed"]:
            raise HTTPException(409, "Install abTEM first")
        made = add_image(run, ctf_object(body.ctf), body.coherence)
        entry = ctx.session.file_of(run)
        try:
            ctx.save_project(entry)
        except Exception:
            ctx.session._remove(made)
            raise
        return {"file": entry.summary(ctx.session), "dataset_id": made.id}

    @router.get("/potentials/{dataset_id}/hrtem")
    def get_hrtem(dataset_id: str) -> dict:
        """The HRTEM run under way on the potential, if any."""
        job = hrtem_job(potential_object(dataset_id))
        return {"job": job.summary(with_result=False) if job else None}

    @router.post("/potentials/{dataset_id}/hrtem")
    def post_hrtem(dataset_id: str, body: HrtemSettings) -> dict:
        """Run a plane wave through the potential, as a job. Its result is a
        run under the potential holding the exit wave (with ``thickness_step``,
        the exit wave after every that many slices, as stacks through
        thickness) and, with a CTF, the image it forms."""
        source = potential_object(dataset_id)
        model = item(source.plugin["settings"]["model"], ITEM_MODEL)
        entry = ctx.session.file_of(source)
        if not engine.status()["installed"]:
            raise HTTPException(409, "Install abTEM first")
        if hrtem_job(source) is not None:
            raise HTTPException(409, "This potential already has an HRTEM run under way")
        potential_settings = normalized(source.plugin["settings"]["potential"])
        configs = configs_of(potential_settings)
        ctf = ctf_object(body.ctf) if body.ctf else None
        energy_kv = ctf_settings_of(ctf).energy_kv if ctf else body.energy_kv
        if ctf:
            check_ctf_for(ctf, energy_kv, potential_settings["sampling"])
        slices = source.plugin["settings"]["slices"]
        exit_planes = []
        if body.thickness_step:
            exit_planes = exit_planes_of(slices, body.thickness_step)
            if len(exit_planes) < 2:
                raise HTTPException(422, f"Every: 1 to {slices // 2} slices")
        # The exit wave of every frozen phonon configuration (and plane) is kept (complex).
        nx, ny = source.plugin["settings"]["gpts"]
        planes = max(len(exit_planes), 1)
        wave_bytes = 2 * stack_bytes(nx, ny, planes) * (configs or 1)
        if wave_bytes > ctx.max_result_bytes:
            shape = f"{nx} × {ny}" + (f" × {planes} planes" if exit_planes else "") + (f" × {configs} configs" if configs else "")
            raise HTTPException(422, f"{shape} is {wave_bytes / 1024**3:.1f} GB: the limit is {ctx.max_result_bytes / 1024**3:g} GB")

        if not run_under_way():
            clear_unfinished(entry.path)
        run_id, folder = new_run(entry.path)
        wanted = {"energy_kv": energy_kv, "potential": potential_settings, "thickness_step": body.thickness_step}
        request = {
            **potential_settings,
            "gpts": source.plugin["settings"]["gpts"],
            "model": str(item_file(model)),
            "folder": str(folder),
            "energy": energy_kv * 1e3,
            "exit_planes": exit_planes,
            "workers": ctx.threads,
        }
        (folder / "request.json").write_text(json.dumps(request), encoding="utf-8")
        title = f"HRTEM {energy_kv:g} kV"

        def on_result(result: dict) -> dict:
            current = ctx.session.datasets.get(source.id)
            if current is None:
                shutil.rmtree(folder, ignore_errors=True)
                raise ValueError("The potential was deleted during the run")
            # The thickness range (none without), the planes the run's images and stacks run along.
            axes = thickness_axis(result["thicknesses"])
            settings = {
                **wanted,
                "result": HRTEM_KIND,
                "model": model.id,
                "potential_id": source.id,
                "run": f"runs/{run_id}",
                # exit_wave.npy is [x, y], or [config, x, y] with frozen phonons; exit_waves.npy has a plane axis before x.
                "gpts": result["shape"][-2:],
                "configs": result.get("configs", 0),
                "sampling_xy": result["sampling"],
                "slices": result["slices"],
                "sweep": axes,
                "exit_intensity": result["exit_intensity"],
                "abtem": result["abtem"],
            }
            wave_name = "exit_waves.npy" if axes else "exit_wave.npy"
            final = finish_run(folder, run_id, wanted, {
                "mode": HRTEM_KIND,
                "model": model.plugin["settings"]["file"],
                "outputs": {"exit_waves" if axes else "exit_wave": wave_name},
                "axes": {
                    "order": (["config"] if settings["configs"] else []) + (["plane"] if axes else []) + ["x", "y"],
                    "sampling": result["sampling"], "units": "Å",
                    **({"thicknesses": axes[0]["values"]} if axes else {}),
                },
                **{k: settings[k] for k in ("gpts", "configs", "slices", "exit_intensity", "abtem")},
            })
            wave = np.load(final / wave_name, mmap_mode="r")
            run = ctx.add_item(entry, ITEM_RUN, "HRTEM", title, settings, f"{energy_kv:g} kV", parent=current)
            sampling = result["sampling"]
            # With frozen phonons, the amplitude and phase shown are of one wave, the first configuration's.
            suffix = " (config 1)" if settings["configs"] else ""
            wave = np.array(wave[0] if settings["configs"] else wave)
            outputs = (
                (f"Exit wave phase{suffix}", np.angle(wave), "Phase (rad)", "phase", "Phase"),
                (f"Exit wave amplitude{suffix}", np.abs(wave), "Amplitude", "amplitude", "Amplitude"),
            )
            made = None
            try:
                # Each is added directly under the run, so the last added is listed first.
                for name, data, quantity, output, label in outputs:
                    signal = set_sweep_axis(to_stack(data, sampling, 1.0, name, quantity), axes) if axes else to_signal(data, sampling, name, quantity)
                    made = ctx.add_dataset(
                        run, signal, name, {"result": f"{HRTEM_KIND}-{output}", "run": run.id}, label=label,
                        stack=sweep_stack(axes) if axes else None, hidden_processes=HIDDEN_PROCESSES if axes else None,
                        colormap=PHASE_COLORMAP if output == "phase" else None,
                    )
                current_ctf = ctx.session.datasets.get(ctf.id) if ctf else None
                if current_ctf is not None:
                    made = add_image(run, current_ctf, body.coherence)
                ctx.save_project(entry)
            except Exception:
                ctx.session._remove_tree(run)
                shutil.rmtree(final, ignore_errors=True)
                raise
            return {"file": entry.summary(ctx.session), "dataset_id": made.id}

        job = ctx.submit_process(
            f"{HRTEM_KIND}:{source.id}",
            f"HRTEM of {model.title}",
            [str(engine.python_path()), "-I", str(engine.WORKER), "hrtem", str(folder / "request.json")],
            on_result,
        )
        return job.summary()

    @router.post("/structures/{dataset_id}/model/preview")
    def post_model_preview(dataset_id: str, body: ModelBody) -> dict:
        """What a model along ``uvw`` would be, without making it."""
        ds = item(dataset_id, ITEM_STRUCTURE)
        try:
            return preview(item_file(ds), body.uvw, body.repeats)
        except StructureError as e:
            raise HTTPException(422, str(e))

    @router.post("/structures/{dataset_id}/models")
    def post_model(dataset_id: str, body: ModelBody) -> dict:
        """Make a model of the structure. Returns its file and the new item."""
        ds = item(dataset_id, ITEM_STRUCTURE)
        path = item_file(ds)
        entry = ctx.session.file_of(ds)
        try:
            repeats = body.repeats or preview(path, body.uvw)["repeats"]
            made = add_model(ctx, entry, ds, body.uvw, repeats, body.seed)
        except (StructureError, OSError) as e:
            raise HTTPException(422, str(e))
        return {"file": entry.summary(ctx.session), "dataset_id": made.id}

    from .stem import register as register_stem  # noqa: E402
    register_stem(ctx, router, service, potential_object, item, item_file, run_under_way, ctf_object, ctf_settings_of)
    register_diffraction(ctx, router, service, potential_object, item, item_file, run_under_way, ctf_object, ctf_settings_of)
    ctx.add_router(router)
