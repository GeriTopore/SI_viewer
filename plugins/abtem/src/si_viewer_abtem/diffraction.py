"""Diffraction patterns: selected-area (SAED) patterns of an HRTEM run's exit
wave, convergent-beam (CBED) runs of a probe through a Potential, and the mean
pattern (PACBED) of a pixelated STEM run's 4D-STEM data.

Patterns are shown as 4D-STEM patterns are (see ``stem.patterns_signal``): an
image in 1/Å from the undeflected beam, kx to the right and ky up.

``register`` adds the routes; ``plugin.py`` calls it with what it shares.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import uuid
from pathlib import Path

import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel, Field

from . import engine
from .ctfs import ANGSTROM_PER_MM, set_sweep_axis
from .potentials import MAX_GPTS, MAX_STACK_BYTES, configs_of, normalized
from .runs import (  # noqa: F401 - ProbeLine, line_positions, MAX_LINE_POINTS: kept importable from here
    ANGSTROM_PER_UM, MAX_LINE_POINTS, ProbeLine, clear_unfinished, exit_planes_of, finish_run, line_positions, max_semiangle,
    new_run, position_axis, thickness_axis,
)
from .stem import MAX_TILE, QUANTITY, RESULT_PATTERNS, add_signal, pattern_shape, set_k_axes

CBED_KIND = "cbed"  # also the result of a CBED pattern (before: a "cbed" run item, its pattern "cbed-pattern")
LABEL_CBED = "CBED"
LABEL_SAED = "SAED"
LABEL_PACBED = "PACBED"
RESULT_SAED = "saed"
RESULT_PACBED = "pacbed"
PATTERNS_NPY = "patterns.npy"
# The patterns of every plane of a thickness range are one request to the long-running worker.
DIFFRACTION_TIMEOUT = 600


class SaedSettings(BaseModel):
    """The patterns of an HRTEM run's exit wave: out to ``max_angle`` mrad
    (None: the sampling's limit), the direct beam masked or not."""

    max_angle: float | None = Field(None, gt=0, le=1000)
    block_direct: bool = False


class CbedSettings(BaseModel):
    """A probe formed by a CTF of the project, at ``position`` (Å on the tiled
    cell; None: its centre), or at each position along ``line``, through the
    potential. With ``thickness_step``, the pattern is kept after every that
    many slices."""

    ctf: str
    position: list[float] | None = Field(None, min_length=2, max_length=2)
    line: ProbeLine | None = None
    tile: list[int] = Field(default=[1, 1], min_length=2, max_length=2)
    thickness_step: int | None = Field(None, ge=1)  # slices
    max_angle: float | None = Field(None, gt=0, le=1000)  # mrad; None: the sampling's limit


def pattern_signal(array, k_sampling, energy_kv: float, title: str, convergence: float | None = None):
    """Patterns from the worker's abTEM array ([kx, ky], or [plane, kx, ky]:
    a stack), in 1/Å from the undeflected beam, kx to the right and ky up as
    4D-STEM patterns (see ``stem.patterns_signal``). Beam energy (and the
    ``convergence`` angle, mrad) recorded."""
    import hyperspy.api as hs

    # shortcut: a non-square cell keeps its two k samplings (no ``interpolate("uniform")`` as the 4D-STEM runs have), so a spot stays one pixel.
    data = np.ascontiguousarray(np.asarray(array, np.float32).swapaxes(-1, -2)[..., ::-1, :])
    signal = hs.signals.Signal2D(data)
    set_k_axes(*signal.axes_manager.signal_axes, data.shape[-2:], k_sampling)
    signal.metadata.General.title = title
    signal.metadata.set_item("Signal.quantity", QUANTITY)
    signal.metadata.set_item("Acquisition_instrument.TEM.beam_energy", float(energy_kv))
    if convergence is not None:
        signal.metadata.set_item("Acquisition_instrument.TEM.convergence_angle", float(convergence))
    return signal


def default_angle(energy_kv: float, sampling: float) -> float:
    """The sampling's limit (mrad), rounded down to a number worth typing."""
    return math.floor(max_semiangle(energy_kv, sampling) * 100) / 100


def angle_title(name: str, max_angle: float, angular_sampling) -> str:
    return f"{name} 0–{max_angle:g} mrad, {max(angular_sampling):.3g} mrad/px"


def register(ctx, router, service, potential_object, item, item_file, run_under_way, ctf_object, ctf_settings_of) -> None:
    """The diffraction routes (the arguments are as ``stem.register``'s)."""
    manifest = ctx.manifest

    def cbed_job(potential):
        """The CBED run under way on ``potential``, if any."""
        kind = f"{manifest.id}:{CBED_KIND}:{potential.id}"
        return next((j for j in ctx.app.state.jobs.jobs.values() if j.kind == kind and j.active), None)

    def too_big(shape, frames: int) -> None:
        size = shape[0] * shape[1] * 4 * frames
        if size > MAX_STACK_BYTES:
            raise HTTPException(
                422, f"{shape[0]} × {shape[1]} × {frames} patterns is {size / 1024**3:.1f} GB: "
                f"the limit is {MAX_STACK_BYTES / 1024**3:.0f} GB",
            )

    def as_log(ds):
        """``ds`` (a diffraction pattern) shown as log10 until switched: its spots span decades."""
        ds.plugin = {**ds.plugin, "log": True}
        return ds

    def added(entry, parent, signal, title: str, settings: dict, label: str, axes: list[dict]):
        """``signal`` under ``parent``, saved with the project (removed again if that fails)."""
        made = as_log(add_signal(ctx, parent, signal, title, settings, label, axes))
        try:
            ctx.save_project(entry)
        except Exception:
            ctx.session._remove(made)
            raise
        return made

    @router.post("/runs/{dataset_id}/diffraction")
    def post_diffraction(dataset_id: str, body: SaedSettings) -> dict:
        """The diffraction patterns of an HRTEM run's exit wave (intensities
        averaged over frozen phonon configurations), added under the run and
        saved: an image, or with a thickness range a stack along it."""
        run = item(dataset_id, "run")
        s = run.plugin["settings"]
        if s.get("result") != "hrtem":
            raise HTTPException(404, f"Not an HRTEM run: {dataset_id}")
        if not engine.status()["installed"]:
            raise HTTPException(409, "Install abTEM first")
        limit = default_angle(s["energy_kv"], s["potential"]["sampling"])
        max_angle = body.max_angle or limit
        if max_angle > limit + 1e-9:
            raise HTTPException(422, f"Largest angle: the sampling allows up to {limit:g} mrad")
        entry = ctx.session.file_of(run)
        axes = s.get("sweep") or []
        name = "exit_waves.npy" if axes else "exit_wave.npy"
        wave = entry.path / s["run"] / name
        if not wave.is_file():
            raise HTTPException(404, f"{s['run']}/{name} is missing from the project")
        too_big(pattern_shape(s["energy_kv"], max_angle, s["gpts"][-2:], s["sampling_xy"]), len(axes[0]["values"]) if axes else 1)

        folder = Path(tempfile.gettempdir()) / "si-viewer-abtem"
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / f"diffraction-{uuid.uuid4().hex[:10]}.npy"
        try:
            result = service.call("diffraction", {
                "wave": str(wave), "planes": bool(axes), "sampling": s["sampling_xy"], "energy": s["energy_kv"] * 1e3,
                "max_angle": max_angle, "block_direct": body.block_direct, "output": str(output),
            }, timeout=DIFFRACTION_TIMEOUT)
            array = np.load(result["path"])
        except engine.ServiceError as e:
            raise HTTPException(502, str(e))
        finally:
            output.unlink(missing_ok=True)
        configs = result.get("configs", 0)
        title = angle_title(LABEL_SAED, max_angle, result["angular_sampling"]) + (", direct beam blocked" if body.block_direct else "") + (
            f", {configs} phonon configs" if configs else "")
        signal = pattern_signal(array, result["k_sampling"], s["energy_kv"], title)
        if axes:
            set_sweep_axis(signal, axes)
        made = added(entry, run, signal, title, {
            "result": RESULT_SAED, "run": run.id, "energy_kv": s["energy_kv"], "max_angle": max_angle, "block_direct": body.block_direct,
            "k_sampling": result["k_sampling"], "angular_sampling": result["angular_sampling"], "configs": configs,
        }, LABEL_SAED, axes)
        return {"file": entry.summary(ctx.session), "dataset_id": made.id}

    @router.get("/potentials/{dataset_id}/cbed")
    def get_cbed(dataset_id: str) -> dict:
        """The CBED run under way on the potential, if any."""
        job = cbed_job(potential_object(dataset_id))
        return {"job": job.summary(with_result=False) if job else None}

    @router.post("/potentials/{dataset_id}/cbed")
    def post_cbed(dataset_id: str, body: CbedSettings) -> dict:
        """A probe through the potential, as a job. Its result is a CBED run
        under the potential holding the pattern (with ``thickness_step``, the
        pattern after every that many slices, as a stack through thickness),
        and the pattern as an image under it."""
        source = potential_object(dataset_id)
        model = item(source.plugin["settings"]["model"], "model")
        entry = ctx.session.file_of(source)
        if not engine.status()["installed"]:
            raise HTTPException(409, "Install abTEM first")
        if cbed_job(source) is not None:
            raise HTTPException(409, "This potential already has a CBED run under way")
        ctf = ctf_object(body.ctf)
        lens = ctf_settings_of(ctf)
        if lens.sweep:  # shortcut: one pattern per combination (as STEM's lenses) when a swept CBED is wanted
            raise HTTPException(422, f"{ctf.title} has a sweep: not yet for CBED")
        if lens.semiangle is None:
            raise HTTPException(422, f"{ctf.title} has no aperture: a probe needs one")
        potential_settings = normalized(source.plugin["settings"]["potential"])
        configs = configs_of(potential_settings)
        sampling = potential_settings["sampling"]
        limit = max_semiangle(lens.energy_kv, sampling)
        if lens.semiangle > limit:
            raise HTTPException(422, f"Convergence: the sampling allows up to {limit:.0f} mrad")
        max_angle = body.max_angle or default_angle(lens.energy_kv, sampling)
        if max_angle > limit + 1e-9:
            raise HTTPException(422, f"Largest angle: the sampling allows up to {limit:.0f} mrad")
        if not all(1 <= n <= MAX_TILE for n in body.tile):
            raise HTTPException(422, f"Tiling: 1 to {MAX_TILE} per side")
        gpts = source.plugin["settings"]["gpts"]
        pixel = source.plugin["settings"]["sampling_xy"]
        tiled = [n * t for n, t in zip(gpts, body.tile)]
        if max(tiled) > MAX_GPTS:
            raise HTTPException(422, f"{tiled[0]} × {tiled[1]} pixels: the limit is {MAX_GPTS} per side")
        extent = [n * p for n, p in zip(tiled, pixel)]
        position, distances = body.position or [e / 2 for e in extent], None
        positions = [position]
        if body.line is not None:
            try:
                positions, distances = line_positions(body.line)
            except ValueError as e:
                raise HTTPException(422, str(e))
            position = None
        if not all(0 <= p <= e for xy in positions for p, e in zip(xy, extent)):
            raise HTTPException(422, f"Position: within {extent[0]:.1f} × {extent[1]:.1f} Å")
        slices = source.plugin["settings"]["slices"]
        exit_planes = []
        if body.thickness_step:
            exit_planes = exit_planes_of(slices, body.thickness_step)
            if len(exit_planes) < 2:
                raise HTTPException(422, f"Every: 1 to {slices // 2} slices")
        too_big(pattern_shape(lens.energy_kv, max_angle, tiled, pixel), max(len(exit_planes), 1) * len(positions))

        if not run_under_way():
            clear_unfinished(entry.path)
        run_id, folder = new_run(entry.path)
        wanted = {
            "energy_kv": lens.energy_kv, "semiangle": lens.semiangle, "defocus": lens.defocus, "cs_um": lens.cs_um,
            "ctf": ctf.id, "ctf_title": ctf.title, "ctf_settings": lens.model_dump(), "tile": body.tile, "position": position,
            "line": body.line.model_dump() if body.line else None,
            "max_angle": max_angle, "thickness_step": body.thickness_step, "potential": potential_settings,
        }
        request = {
            **potential_settings,
            "model": str(item_file(model)),
            "folder": str(folder),
            "energy": lens.energy_kv * 1e3,
            "semiangle": lens.semiangle,
            "defocus": lens.defocus,
            "cs": lens.cs_um * ANGSTROM_PER_UM,
            "c5": lens.c5_mm * ANGSTROM_PER_MM,
            "c12": lens.astigmatism,
            "phi12": math.radians(lens.astigmatism_angle),
            "tile": body.tile,
            "positions": positions,
            "exit_planes": exit_planes,
            "max_angle": max_angle,
            "workers": max(1, (os.cpu_count() or 2) - 2),
        }
        (folder / "request.json").write_text(json.dumps(request), encoding="utf-8")
        title = f"CBED {lens.energy_kv:g} kV, {lens.semiangle:g} mrad, Δf {lens.defocus:g} Å"

        def on_result(result: dict) -> dict:
            current = ctx.session.datasets.get(source.id)
            if current is None:
                shutil.rmtree(folder, ignore_errors=True)
                raise ValueError("The potential was deleted during the run")
            # The position along a line first, then the thickness: the stack's frames in C order.
            along = position_axis(distances) if distances else []
            axes = along + thickness_axis(result["thicknesses"])
            settings = {
                **wanted,
                "result": CBED_KIND,
                "model": model.id,
                "potential_id": source.id,
                "run": f"runs/{run_id}",
                # patterns.npy is [kx, ky], with [position, plane, …] before them along a line / with a thickness range.
                "gpts": result["gpts"],
                "pattern_shape": result["shape"][-2:],
                "configs": result["configs"],
                "k_sampling": result["k_sampling"],
                "angular_sampling": result["angular_sampling"],
                "extent": result["extent"],
                "slices": result["slices"],
                "sweep": axes,
                "abtem": result["abtem"],
            }
            final = finish_run(folder, run_id, wanted, {
                "mode": CBED_KIND,
                "model": model.plugin["settings"]["file"],
                "outputs": {"patterns": PATTERNS_NPY},
                "axes": {
                    "order": (["position"] if distances else []) + (["plane"] if result["thicknesses"] else []) + ["kx", "ky"],
                    "k_sampling": result["k_sampling"], "angular_sampling": result["angular_sampling"], "k_units": "1/Å",
                    **({"thicknesses": result["thicknesses"]} if result["thicknesses"] else {}),
                    **({"positions": positions} if distances else {}),
                },
                **{k: settings[k] for k in ("gpts", "pattern_shape", "configs", "slices", "abtem")},
            })
            # One object: the pattern itself holds the run's settings and folder (a run made
            # nothing else). Projects from before keep a CBED run item with the pattern under it.
            made = None
            try:
                patterns = np.load(final / PATTERNS_NPY)
                signal = pattern_signal(
                    patterns.reshape(-1, *patterns.shape[-2:]) if patterns.ndim > 3 else patterns, result["k_sampling"], lens.energy_kv,
                    f"{title} · 0–{max_angle:g} mrad", lens.semiangle,
                )
                if axes:
                    set_sweep_axis(signal, axes)
                made = as_log(add_signal(ctx, current, signal, signal.metadata.General.title, settings, LABEL_CBED, axes))
                ctx.save_project(entry)
            except Exception:
                if made is not None:
                    ctx.session._remove(made)
                shutil.rmtree(final, ignore_errors=True)
                raise
            return {"file": entry.summary(ctx.session), "dataset_id": made.id}

        job = ctx.submit_process(
            f"{CBED_KIND}:{source.id}",
            f"CBED of {model.title}",
            [str(engine.python_path()), "-I", str(engine.WORKER), "cbed", str(folder / "request.json")],
            on_result,
        )
        return job.summary()

    @router.post("/patterns/{dataset_id}/pacbed")
    def post_pacbed(dataset_id: str) -> dict:
        """The mean of a pixelated run's 4D-STEM patterns over every scan
        position (position-averaged CBED), an image under it, saved."""
        import hyperspy.api as hs

        cube = ctx.session.datasets.get(dataset_id)
        if cube is None or not cube.plugin or cube.plugin.get("id") != manifest.id or cube.plugin.get("settings", {}).get("result") != RESULT_PATTERNS:
            raise HTTPException(404, f"Not 4D-STEM data of a pixelated run: {dataset_id}")
        entry = ctx.session.file_of(cube)
        source = cube.signal
        data = source.data
        signal = hs.signals.Signal2D(np.asarray(data.mean(axis=tuple(range(data.ndim - 2))), np.float32))
        for new, old in zip(signal.axes_manager.signal_axes, source.axes_manager.signal_axes):
            new.name, new.units, new.scale, new.offset = old.name, old.units, old.scale, old.offset
        signal.metadata.set_item("Signal.quantity", QUANTITY)
        tem = source.metadata.get_item("Acquisition_instrument.TEM")
        if tem is not None:
            signal.metadata.set_item("Acquisition_instrument.TEM", tem.deepcopy())
        made = added(entry, cube, signal, LABEL_PACBED, {
            "result": RESULT_PACBED, "run": cube.plugin["settings"].get("run"), "from": cube.id,
        }, LABEL_PACBED, [])
        return {"file": entry.summary(ctx.session), "dataset_id": made.id}
