"""STEM imaging of a Potential: a probe scanned over it, annular detectors
integrated from its polar data afterwards (abTEM's FlexibleAnnularDetector),
and the post-processing the STEM quickstart applies to the images.

``register`` adds the routes; ``plugin.py`` calls it with what it shares.
"""

from __future__ import annotations

import base64
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
from fastapi import HTTPException, Response
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from . import engine
from .ctfs import ANGSTROM_PER_MM
from .models import periods, read_model
from .potentials import MAX_GPTS, to_signal
from .runs import ANGSTROM_PER_UM, clear_unfinished, finish_run, max_semiangle, new_run, wavelength

STEM_KIND = "stem"
ITEM_STEM = "stem"
LABEL_STEM = "STEM"
RESULT_IMAGE = "stem-image"
MAX_TILE = 64
QUANTITY = "Intensity (share of the beam)"
COUNTS = "Counts per pixel"
MIN_SAMPLING = 0.01  # Å
# Names that have a badge colour of their own; other detectors are "Detector".
KNOWN_LABELS = ("BF", "ABF", "ADF", "MAADF", "HAADF")
LABEL_DETECTOR = "Detector"
MAX_DETECTORS = 12
# A segmented detector's rings and segments per ring at most.
MAX_RINGS = 8
MAX_SEGMENTS = 32
LABEL_SEGMENT = "Segment"
LABEL_PIXELATED = "4D-STEM"
RESULT_PATTERNS = "stem-patterns"
PATTERNS_FILE = "patterns.hspy"
MAX_INTERPOLATION = 10


class Pixelated(BaseModel):
    """A pixelated detector (abTEM's PixelatedDetector): the diffraction
    pattern at every position, out to ``max_angle`` mrad."""

    max_angle: float = Field(gt=0, le=2000)


class Detector(BaseModel):
    """An annulus (mrad) to integrate the scattered beam over."""

    name: str = Field(min_length=1, max_length=24)
    inner: float = Field(ge=0, le=2000)
    outer: float = Field(gt=0, le=2000)

    @model_validator(mode="after")
    def _ordered(self):
        if self.inner >= self.outer:
            raise ValueError("The inner angle must be below the outer angle")
        return self


class Segmented(BaseModel):
    """A segmented detector (abTEM's SegmentedDetector): the annulus
    ``inner``–``outer`` (mrad) cut into ``rings`` radially and ``segments``
    azimuthally; segment k of a ring runs from ``rotation`` + k·360°/segments
    counter-clockwise from +kx (ky up, as the images show x and y)."""

    inner: float = Field(0.0, ge=0, le=2000)
    outer: float = Field(gt=0, le=2000)
    rings: int = Field(1, ge=1, le=MAX_RINGS)
    segments: int = Field(4, ge=1, le=MAX_SEGMENTS)
    rotation: float = Field(0.0, ge=-360, le=360)  # degrees

    @model_validator(mode="after")
    def _ordered(self):
        if self.inner >= self.outer:
            raise ValueError("The inner angle must be below the outer angle")
        return self

    def names(self) -> list[str]:
        """Each segment's name, ring by ring: A, B, C, … for one ring; with
        more, the ring's number first (1A, 1B, …, 2A, …)."""
        letters = [chr(ord("A") + k) if k < 26 else f"S{k + 1}" for k in range(self.segments)]
        return letters if self.rings == 1 else [f"{r + 1}{x}" for r in range(self.rings) for x in letters]

    def limits(self) -> list[dict]:
        """Each segment's region, ring by ring: inner and outer (mrad), from
        and to (degrees, counter-clockwise from +kx)."""
        dr = (self.outer - self.inner) / self.rings
        da = 360 / self.segments
        return [
            {"inner": self.inner + r * dr, "outer": self.inner + (r + 1) * dr,
             "from": (self.rotation + k * da) % 360, "to": (self.rotation + (k + 1) * da) % 360 or 360.0}
            for r in range(self.rings) for k in range(self.segments)
        ]


class StemSettings(BaseModel):
    """A probe scanned over a potential. ``start`` and ``end`` are fractions of
    the model's cell; the scan stays over that cell however much the potential
    is tiled. ``sampling`` (Å): None is the Nyquist sampling of the probe.
    ``ctf``: a CTF of the project whose lens forms the probe (its energy,
    aperture as the convergence, defocus, Cs, C5 and astigmatism), instead of
    the probe settings here."""

    ctf: str | None = None

    energy_kv: float = Field(300.0, ge=20, le=1000)
    semiangle: float = Field(20.0, gt=0, le=1000)  # mrad
    # abTEM's convention: positive defocus focuses into the specimen.
    defocus: float = Field(0.0, ge=-100000, le=100000)  # Å
    cs_um: float = Field(0.0, ge=-100000, le=100000)  # µm
    tile: list[int] = Field(default=[1, 1], min_length=2, max_length=2)
    start: list[float] = Field(default=[0.0, 0.0], min_length=2, max_length=2)
    end: list[float] = Field(default=[1.0, 1.0], min_length=2, max_length=2)
    sampling: float | None = Field(None, ge=MIN_SAMPLING, le=10)
    step: float = Field(1.0, ge=0.1, le=10)  # mrad per radial bin of the saved data
    # Images made with the run; usually none: a flexible annular detector keeps
    # the scattering to the sampling's limit, and images are generated from it
    # afterwards (Generate image, ``/stems/{id}/detectors``).
    detectors: list[Detector] = Field(default=[], max_length=MAX_DETECTORS)
    # The detector the probe is scanned with: annular (flexible: the
    # scattering kept), segmented (``segmented``: an image per segment) or
    # pixelated (``pixelated``: 4D-STEM data, a pattern per position).
    detector: Literal["annular", "segmented", "pixelated"] = "annular"
    segmented: Segmented | None = None
    pixelated: Pixelated | None = None
    # "prism": the probe's plane waves propagated once and added up for each
    # position (abTEM's SMatrix): the same result, faster when the positions
    # outnumber the plane waves. ``interpolation`` f uses 1/f² of the waves,
    # in a window of 1/f of the cell: faster, but approximate.
    algorithm: Literal["multislice", "prism"] = "multislice"
    interpolation: int = Field(1, ge=1, le=MAX_INTERPOLATION)
    # Computed on the processor, or the NVIDIA card: the same result.
    device: Literal["cpu", "gpu"] = "cpu"

    @model_validator(mode="after")
    def _interpolated(self):
        if self.interpolation > 1 and self.algorithm != "prism":
            raise ValueError("Interpolation is for PRISM")
        return self

    @model_validator(mode="after")
    def _detector(self):
        if self.detector == "segmented" and self.segmented is None:
            raise ValueError("A segmented detector needs its segments")
        if self.detector == "pixelated" and self.pixelated is None:
            raise ValueError("A pixelated detector needs its largest angle")
        return self


class AddDetector(BaseModel):
    name: str = Field("Detector", min_length=1, max_length=24)
    inner: float = Field(ge=0, le=2000)
    outer: float = Field(gt=0, le=2000)

    @model_validator(mode="after")
    def _ordered(self):
        if self.inner >= self.outer:
            raise ValueError("The inner angle must be below the outer angle")
        return self


class PostSettings(BaseModel):
    """What the STEM quickstart does to an image, in its order: tile it
    (``tile``: repeats along x and y; the scan is periodic), interpolate to
    ``interpolate`` Å, blur by the source size (Gaussian σ, Å), then Poisson
    noise at ``dose`` e⁻/Å². Each is off when None, 0 or 1 × 1."""

    tile: list[int] = Field(default=[1, 1], min_length=2, max_length=2)
    interpolate: float | None = Field(None, ge=0, le=10)
    source_size: float = Field(0.0, ge=0, le=10)
    dose: float | None = Field(None, ge=0, le=1e12)
    seed: int | None = Field(None, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def _something(self):
        if not all(1 <= n <= MAX_TILE for n in self.tile):
            raise ValueError(f"Tiling is 1 to {MAX_TILE} along each side")
        if not (self.tiled or self.interpolate or self.source_size or self.dose):
            raise ValueError("Choose tiling, interpolation, a source size or a dose")
        return self

    @property
    def tiled(self) -> bool:
        return self.tile != [1, 1]

    def label(self) -> str:
        """What was done, e.g. "3 × 3, 0.05 Å, σ 0.4 Å, 1e+06 e⁻/Å²"."""
        parts = [
            f"{self.tile[0]} × {self.tile[1]}" if self.tiled else None,
            f"{self.interpolate:g} Å" if self.interpolate else None,
            f"σ {self.source_size:g} Å" if self.source_size else None,
            f"{self.dose:g} e⁻/Å²" if self.dose else None,
        ]
        return ", ".join(p for p in parts if p)


def nyquist_sampling(energy_kv: float, semiangle: float) -> float:
    """abTEM's ``probe.aperture.nyquist_sampling`` (Å)."""
    return wavelength(energy_kv) * 1000 / (4 * semiangle)


def patterns_signal(array, scan_sampling, k_sampling, energy_kv: float, semiangle: float):
    """4D-STEM data from abTEM's patterns (``array``: [x, y, kx, ky], zero
    angle at index n // 2 of each k axis): [y, x | ky, kx] as the run's images
    show the scan (x to the right, y up: rows from the top) and patterns the
    same way round (ky up), so directions in the patterns and the images
    agree. The ky axis counts downwards, as a camera's rows; 0 is the
    undeflected beam. Beam energy and convergence angle recorded."""
    import hyperspy.api as hs

    data = np.ascontiguousarray(np.asarray(array, np.float32).transpose(1, 0, 3, 2)[::-1, :, ::-1, :])
    signal = hs.signals.Signal2D(data)
    nky, nkx = data.shape[2:]
    (x, y), (kx, ky) = signal.axes_manager.navigation_axes, signal.axes_manager.signal_axes
    x.name, x.units, x.scale, x.offset = "x", "Å", float(scan_sampling[0]), 0.0
    y.name, y.units, y.scale, y.offset = "y", "Å", float(scan_sampling[1]), 0.0
    kx.name, kx.units, kx.scale, kx.offset = "kx", "1/Å", float(k_sampling[0]), -(nkx // 2) * float(k_sampling[0])
    # Rows flipped: abTEM's zero (index n // 2) is now row n - 1 - n // 2.
    ky.name, ky.units, ky.scale, ky.offset = "ky", "1/Å", float(k_sampling[1]), -(nky - 1 - nky // 2) * float(k_sampling[1])
    signal.metadata.set_item("Signal.quantity", QUANTITY)
    signal.metadata.set_item("Acquisition_instrument.TEM.beam_energy", float(energy_kv))
    signal.metadata.set_item("Acquisition_instrument.TEM.convergence_angle", float(semiangle))
    return signal


def pattern_shape(energy_kv: float, max_angle: float, gpts, pixel) -> list[int]:
    """About the pixels of a pixelated detector's patterns (kx, ky) out to
    ``max_angle`` mrad, for a wave of ``gpts`` × ``pixel`` Å (the tiled
    potential): its angular sampling is λ / extent, made square at the
    coarser one."""
    step = max(wavelength(energy_kv) * 1000 / (n * p) for n, p in zip(gpts, pixel))
    n = 2 * int(max_angle // step) + 1
    return [n, n]


def prism_bytes(energy_kv: float, semiangle: float, gpts, pixel, interpolation: int) -> float:
    """About the memory PRISM needs for its matrix: the probe's plane waves
    (λ / extent apart, every ``interpolation``-th) on the grid cut to 2/3, as
    complex64; twice while its batches are joined, and interpolated once more
    for the parts two threads copy."""
    waves = math.pi * (semiangle / 1000 / wavelength(energy_kv)) ** 2 * math.prod(n * p for n, p in zip(gpts, pixel))
    return waves / interpolation**2 * math.prod(gpts) * 4 / 9 * 8 * (2 if interpolation == 1 else 3)


def gpu_bytes(gpts, slices: int, matrix: float = 0.0) -> float:
    """About the GPU memory a scan needs at least: the potential's slices
    (twice while they are built), or with them the waves of one position
    (the worker's GPU_FIXED + GPU_PER_POSITION), or PRISM's ``matrix``."""
    pixels = math.prod(gpts)
    potential = pixels * slices * 4
    return max(2.2 * potential, potential + max(pixels * 8 * 36, matrix))


def scan_gpts(extent: float, sampling: float) -> int:
    """Positions along a scan of ``extent`` Å at ``sampling`` Å (abTEM's GridScan)."""
    return max(1, math.ceil(round(extent / sampling, 9)))


def dpc_orientation(rotation: float) -> tuple[float, bool]:
    """The (θ, mirror) the DPC process rotates a four-quadrant detector's
    A − C, B − D into the image with, for abTEM's quadrants from ``rotation``°
    (counter-clockwise from +kx, ky up): A − C points along rotation + 45°,
    and the image's rows run down, so θ = −(rotation + 45°), mirrored.
    (The DPC process's curl fit finds the same on a scan of Si: 315.6°,
    mirrored, for 315°.)"""
    return (-(rotation + 45.0)) % 360.0, True


def record_quadrant(signal, index: int, rotation: float) -> None:
    """Record segment ``index`` (ring × 4 + quadrant) of a four-quadrant
    detector on ``signal`` as microscopes record theirs
    (``Acquisition_instrument.TEM.Detector``: name, segments, and the
    detector's orientation for DPC, ``rotation`` and ``mirror``)."""
    theta, mirror = dpc_orientation(rotation)
    signal.metadata.set_item("Acquisition_instrument.TEM.Detector.name", "Segmented (abTEM)")
    signal.metadata.set_item("Acquisition_instrument.TEM.Detector.segments", [int(index)])
    signal.metadata.set_item("Acquisition_instrument.TEM.Detector.rotation", float(theta))
    signal.metadata.set_item("Acquisition_instrument.TEM.Detector.mirror", bool(mirror))


def keep_detector(signal, source) -> None:
    """Copy ``source``'s detector record (``record_quadrant``) to ``signal``,
    a post-processed copy of it (same orientation), so it can make a DPC."""
    det = source.metadata.get_item("Acquisition_instrument.TEM.Detector")
    if det is not None:
        signal.metadata.set_item("Acquisition_instrument.TEM.Detector", det.deepcopy())


def label_of(name: str) -> str:
    return name if name in KNOWN_LABELS else LABEL_DETECTOR


def title_of(d: Detector | AddDetector) -> str:
    return f"{d.name} {d.inner:g}–{d.outer:g} mrad"


def _decode(result: dict) -> list[np.ndarray]:
    shape = result["shape"]
    return [np.frombuffer(base64.b64decode(x), np.float32).reshape(shape) for x in result["images"]]


def register(ctx, router, service, potential_object, item, item_file, run_under_way, ctf_object, ctf_settings_of) -> None:
    """The STEM routes. ``potential_object(id)``, ``item(id, *kinds)``,
    ``item_file(ds)`` and ``ctf_object(id)`` are the plugin's own lookups (404
    when it is not one); ``ctf_settings_of(ctf)`` its CtfSettings."""
    manifest = ctx.manifest

    def stem_job(potential=None):
        """The STEM run under way on ``potential`` (or on any)."""
        kind = f"{manifest.id}:{STEM_KIND}:"
        if potential is not None:
            kind += potential.id
        return next(
            (j for j in ctx.app.state.jobs.jobs.values() if j.active and (j.kind == kind or (potential is None and j.kind.startswith(kind)))),
            None,
        )

    def stem_object(dataset_id: str):
        ds = ctx.session.datasets.get(dataset_id)
        if ds is None or not ds.plugin or ds.plugin.get("id") != manifest.id or ds.plugin.get("item") != ITEM_STEM:
            raise HTTPException(404, f"Not a STEM run: {dataset_id}")
        return ds

    def plan(source, body: StemSettings) -> dict:
        """Check ``body`` against the potential it scans, before any run
        folder is made. HTTP 422 if it can't run. Returns the numbers the
        run needs: the cell, the scan's sampling and shape, the bins."""
        potential_settings = source.plugin["settings"]["potential"]
        if not all(1 <= n <= MAX_TILE for n in body.tile):
            raise HTTPException(422, f"Tiling: 1 to {MAX_TILE} per side")
        limit = max_semiangle(body.energy_kv, potential_settings["sampling"])
        if body.semiangle > limit:
            raise HTTPException(422, f"Convergence: the sampling allows up to {limit:.0f} mrad")
        if body.detector == "pixelated" and body.pixelated.max_angle > limit:
            raise HTTPException(422, f"Pixelated: {body.pixelated.max_angle:g} mrad; the sampling allows up to {limit:.0f} mrad")
        for d in body.detectors:
            if d.outer > limit:
                raise HTTPException(422, f"{d.name}: outer {d.outer:g} mrad; the sampling allows up to {limit:.0f} mrad")
        if body.detector == "segmented" and body.segmented.outer > limit:
            raise HTTPException(422, f"Segments: outer {body.segmented.outer:g} mrad; the sampling allows up to {limit:.0f} mrad")
        for s, e in zip(body.start, body.end):
            if not (0 <= s < e <= 1):
                raise HTTPException(422, "Scan region: 0 ≤ start < end ≤ 1 of the cell")
        gpts = source.plugin["settings"]["gpts"]
        pixel = source.plugin["settings"]["sampling_xy"]
        cell = [n * s for n, s in zip(gpts, pixel)]
        sampling = body.sampling or nyquist_sampling(body.energy_kv, body.semiangle)
        shape = [scan_gpts((e - s) * c, sampling) for s, e, c in zip(body.start, body.end, cell)]
        tiled = [n * t for n, t in zip(gpts, body.tile)]
        if max(tiled) > MAX_GPTS:
            raise HTTPException(422, f"{tiled[0]} × {tiled[1]} pixels: the limit is {MAX_GPTS} per side")
        if any(n % body.interpolation for n in tiled):
            raise HTTPException(
                422, f"Interpolation {body.interpolation}: the grid, {tiled[0]} × {tiled[1]}, must divide by it. Tile by a multiple of {body.interpolation}",
            )
        if body.device == "gpu":
            gpu = engine.gpu()
            if gpu is None or not gpu["installed"]:
                raise HTTPException(409, "Set up the GPU first: Settings › Plugins")
            matrix = prism_bytes(body.energy_kv, body.semiangle, tiled, pixel, body.interpolation) if body.algorithm == "prism" else 0.0
            needed, free = gpu_bytes(tiled, source.plugin["settings"]["slices"], matrix), engine.GPU_SHARE * gpu["free"]
            if needed > free:
                raise HTTPException(422, f"This needs about {needed / 1024**3:.1f} GB of GPU memory: {free / 1024**3:.1f} GB is free")
        elif body.algorithm == "prism":
            needed, free = prism_bytes(body.energy_kv, body.semiangle, tiled, pixel, body.interpolation), ctx.free_memory
            if needed > free:
                raise HTTPException(422, f"PRISM needs about {needed / 1024**3:.1f} GB of memory: {free / 1024**3:.1f} GB is free")
        # What the run keeps per position: the polar bins, the segments, or a pattern.
        if body.detector == "pixelated":
            window = [n // body.interpolation for n in tiled]
            pattern = pattern_shape(body.energy_kv, body.pixelated.max_angle, window, pixel)
            bins, what = pattern[0] * pattern[1], f"{pattern[0]} × {pattern[1]} patterns"
        else:
            bins = body.segmented.rings * body.segmented.segments if body.detector == "segmented" else int(limit // body.step)
            what = f"{bins} bins"
        polar = shape[0] * shape[1] * bins * 4
        if polar > ctx.max_result_bytes:
            raise HTTPException(
                422, f"{shape[0]} × {shape[1]} positions × {what} is {polar / 1024**3:.1f} GB: the limit is {ctx.max_result_bytes / 1024**3:g} GB",
            )
        return {"potential": potential_settings, "cell": cell, "sampling": sampling, "shape": shape, "limit": limit}

    def add_images(run, images, detectors, sampling) -> list:
        """The images of ``detectors`` (arrays [x, y] from abTEM) under
        ``run``, listed in the given order. Returns them in that order."""
        made = []
        blur = run.plugin["settings"].get("source_size") or 0.0
        # Each is added directly under the run, so the last added is listed first.
        for array, d in reversed(list(zip(images, detectors))):
            title = title_of(d)
            made.append(ctx.add_dataset(
                run, to_signal(array, sampling, title, QUANTITY), title,
                {"result": RESULT_IMAGE, "run": run.id, "detector": d.model_dump(), **({"source_size": blur} if blur else {})},
                label=label_of(d.name),
            ))
        return made[::-1]

    def add_segment_images(run, images, seg: Segmented, sampling) -> list:
        """A segmented run's images (arrays [x, y] from abTEM, one per segment,
        ring by ring) under ``run``, in that order: titled by segment and its
        region. Returns them in that order."""
        made = []
        blur = run.plugin["settings"].get("source_size") or 0.0
        regions = seg.limits()
        for i, (array, name, r) in reversed(list(enumerate(zip(images, seg.names(), regions)))):
            title = f"Segment {name} {r['inner']:g}–{r['outer']:g} mrad, {r['from']:g}–{r['to']:g}°"
            signal = to_signal(array, sampling, title, QUANTITY)
            if seg.segments == 4:
                # Quadrants: recorded as a microscope records its segments,
                # so the DPC process takes them as it takes measured ones.
                record_quadrant(signal, i, seg.rotation)
            made.append(ctx.add_dataset(
                run, signal, title,
                {"result": RESULT_IMAGE, "run": run.id, "segment": {"name": name, **r}, **({"source_size": blur} if blur else {})},
                label=LABEL_SEGMENT,
            ))
        return made[::-1]

    def pixelated_result(result, potential, entry, folder, run_id, model, wanted, title) -> dict:
        """A pixelated run's result: the run under ``potential`` and its 4D-STEM
        data under it, kept in the run's folder (``patterns.hspy``, which saved
        analyses link to) and loaded lazily."""
        import hyperspy.api as hs

        settings = {
            **wanted,
            "result": STEM_KIND,
            "model": model.id,
            "potential_id": potential.id,
            "run": f"runs/{run_id}",
            "gpts": result["shape"][:2],
            "tiled_gpts": result["gpts"],
            "scan_sampling": result["scan_sampling"],
            "scan_extent": result["scan_extent"],
            "positions": result["positions"],
            "abtem": result["abtem"],
            "pattern_shape": result["shape"][2:],
            "k_sampling": result["k_sampling"],
            "angular_sampling": result["angular_sampling"],
            "uniform": result["uniform"],
        }
        max_angle = wanted["pixelated"]["max_angle"]
        name = f"4D-STEM 0–{max_angle:g} mrad"
        raw = folder / "patterns.npy"
        signal = patterns_signal(np.load(raw, mmap_mode="r"), result["scan_sampling"], result["k_sampling"],
                                 wanted["energy_kv"], wanted["semiangle"])
        signal.metadata.General.title = name
        signal.save(folder / PATTERNS_FILE, overwrite=True)
        del signal
        raw.unlink()
        final = finish_run(folder, run_id, wanted, {
            "mode": STEM_KIND,
            "model": model.plugin["settings"]["file"],
            "outputs": {"patterns": PATTERNS_FILE},
            "axes": {
                "order": ["y (rows from the top)", "x", "ky (rows from the top)", "kx"],
                "sampling": result["scan_sampling"], "extent": result["scan_extent"], "units": "Å",
                "k_sampling": result["k_sampling"], "angular_sampling": result["angular_sampling"], "k_units": "1/Å",
                "uniform": result["uniform"],
            },
            **{k: settings[k] for k in ("gpts", "positions", "abtem", "pattern_shape")},
        })
        run = ctx.add_item(entry, ITEM_STEM, LABEL_STEM, title, settings, f"{wanted['energy_kv']:g} kV", parent=potential)
        try:
            made = ctx.add_dataset(
                run, hs.load(final / PATTERNS_FILE, lazy=True), name,
                {"result": RESULT_PATTERNS, "run": run.id, "pixelated": wanted["pixelated"]},
                label=LABEL_PIXELATED, backing=f"runs/{run_id}/{PATTERNS_FILE}",
            )
            ctx.save_project(entry)
        except Exception:
            ctx.session._remove_tree(run)
            shutil.rmtree(final, ignore_errors=True)
            raise
        return {"file": entry.summary(ctx.session), "dataset_id": made.id}

    @router.get("/potentials/{dataset_id}/stem")
    def get_stem(dataset_id: str) -> dict:
        """The STEM run under way on the potential, if any."""
        job = stem_job(potential_object(dataset_id))
        return {"job": job.summary(with_result=False) if job else None}

    @router.get("/potentials/{dataset_id}/periods")
    def get_periods(dataset_id: str) -> dict:
        """How many times the potential's model repeats along x and y
        (``periods``): a scan of 1/kx × 1/ky of the cell tiles into the rest."""
        source = potential_object(dataset_id)
        model = item(source.plugin["settings"]["model"], "model")
        return {"periods": periods(read_model(item_file(model)))}

    @router.post("/potentials/{dataset_id}/stem")
    def post_stem(dataset_id: str, body: StemSettings) -> dict:
        """Scan a probe over the potential with a flexible annular detector, as
        a job. Its result is a STEM run under the potential holding the polar
        data (to the sampling's limit) that every annulus is integrated from
        afterwards (Generate image); an image for each of ``detectors`` too,
        if any are given."""
        source = potential_object(dataset_id)
        model = item(source.plugin["settings"]["model"], "model")
        entry = ctx.session.file_of(source)
        if not engine.status()["installed"]:
            raise HTTPException(409, "Install abTEM first")
        if stem_job(source) is not None:
            raise HTTPException(409, "This potential already has a STEM run under way")
        # A CTF's lens forms the probe: its settings replace the probe's here.
        lens, record = {}, {}
        if body.ctf:
            ctf = ctf_object(body.ctf)
            s = ctf_settings_of(ctf)
            if s.sweep:
                raise HTTPException(422, f"{ctf.title} has a sweep: not yet for STEM")
            if s.semiangle is None:
                raise HTTPException(422, f"{ctf.title} has no aperture: a probe needs one")
            body = body.model_copy(update={"energy_kv": s.energy_kv, "semiangle": s.semiangle, "defocus": s.defocus, "cs_um": s.cs_um})
            # Its source size blurs every detector image (those added later too); the polar data stays coherent.
            lens = {
                "c5": s.c5_mm * ANGSTROM_PER_MM, "c12": s.astigmatism, "phi12": math.radians(s.astigmatism_angle),
                "source_size": s.source_size,
            }
            record = {"ctf_title": ctf.title, "ctf_settings": s.model_dump(), "source_size": s.source_size}
        numbers = plan(source, body)
        potential_settings = numbers["potential"]

        if not run_under_way():
            clear_unfinished(entry.path)
        run_id, folder = new_run(entry.path)
        wanted = {**body.model_dump(), **record, "sampling": numbers["sampling"], "potential": potential_settings}
        request = {
            **potential_settings,
            **lens,
            "gpts": source.plugin["settings"]["gpts"],
            "model": str(item_file(model)),
            "folder": str(folder),
            "energy": body.energy_kv * 1e3,
            "semiangle": body.semiangle,
            "defocus": body.defocus,
            "cs": body.cs_um * ANGSTROM_PER_UM,
            "tile": body.tile,
            "start": body.start,
            "end": body.end,
            "scan_sampling": numbers["sampling"],
            "step": body.step,
            "detectors": [d.model_dump() for d in body.detectors] if body.detector == "annular" else [],
            "detector": body.detector,
            "segmented": body.segmented.model_dump() if body.detector == "segmented" else None,
            "pixelated": body.pixelated.model_dump() if body.detector == "pixelated" else None,
            "algorithm": body.algorithm,
            "interpolation": body.interpolation,
            "device": body.device,
            "workers": ctx.threads,
        }
        (folder / "request.json").write_text(json.dumps(request), encoding="utf-8")
        title = f"STEM {body.energy_kv:g} kV, {body.semiangle:g} mrad, Δf {body.defocus:g} Å"
        if body.algorithm == "prism":
            title += ", PRISM" + (f" interpolation {body.interpolation}" if body.interpolation > 1 else "")

        def on_result(result: dict) -> dict:
            current = ctx.session.datasets.get(source.id)
            if current is None:
                shutil.rmtree(folder, ignore_errors=True)
                raise ValueError("The potential was deleted during the run")
            segmented = body.detector == "segmented"
            pixelated = body.detector == "pixelated"
            if pixelated:
                return pixelated_result(result, current, entry, folder, run_id, model, wanted, title)
            settings = {
                **wanted,
                "result": STEM_KIND,
                "model": model.id,
                "potential_id": source.id,
                "run": f"runs/{run_id}",
                "gpts": result["shape"][:2],
                "tiled_gpts": result["gpts"],
                "scan_sampling": result["scan_sampling"],
                "scan_extent": result["scan_extent"],
                "positions": result["positions"],
                "abtem": result["abtem"],
                # Annular: the polar data kept; segmented: the segments.
                **({} if segmented else {"bins": result["shape"][2], "step": result["step"], "max_angle": result["max_angle"]}),
            }
            images_file = folder / "images.npy"
            images = np.load(images_file) if images_file.exists() else []
            images_file.unlink(missing_ok=True)
            axes = (
                {"order": ["x", "y", "ring", "segment"], "segments": body.segmented.limits(), "angle_units": "mrad, degrees"}
                if segmented
                else {"order": ["x", "y", "radial"], "radial_step": result["step"], "radial_units": "mrad"}
            )
            final = finish_run(folder, run_id, wanted, {
                "mode": STEM_KIND,
                "model": model.plugin["settings"]["file"],
                "outputs": {"segments": "segments.npy"} if segmented else {"polar": "polar.npy"},
                "axes": {**axes, "sampling": result["scan_sampling"], "extent": result["scan_extent"], "units": "Å"},
                **{k: settings[k] for k in ("gpts", "bins", "max_angle", "positions", "abtem") if k in settings},
            })
            run = ctx.add_item(entry, ITEM_STEM, LABEL_STEM, title, settings, f"{body.energy_kv:g} kV", parent=current)
            try:
                # Shown: the last image made, else the run (to generate images from).
                made_images = (
                    add_segment_images(run, images, body.segmented, result["scan_sampling"]) if segmented
                    else add_images(run, images, body.detectors, result["scan_sampling"])
                )
                made = (made_images or [run])[-1]
                ctx.save_project(entry)
            except Exception:
                ctx.session._remove_tree(run)
                shutil.rmtree(final, ignore_errors=True)
                raise
            return {"file": entry.summary(ctx.session), "dataset_id": made.id}

        job = ctx.submit_process(
            f"{STEM_KIND}:{source.id}",
            f"STEM of {model.title}",
            [str(engine.python_path()), "-I", str(engine.WORKER), "stem", str(folder / "request.json")],
            on_result,
        )
        return job.summary()

    @router.get("/stems/{dataset_id}/detectors")
    def get_detectors(dataset_id: str) -> dict:
        """The detectors whose images are under the run now (one deleted is
        gone), in the order listed: {name, inner, outer, dataset_id}."""
        run = stem_object(dataset_id)
        images = [
            d for d in ctx.session.siblings_in_file(run.file_id)
            if d.parent_id == run.id and "detector" in ((d.plugin or {}).get("settings") or {})
        ]
        return {"detectors": [{**d.plugin["settings"]["detector"], "dataset_id": d.id} for d in images]}

    @router.post("/stems/{dataset_id}/detectors")
    def post_detector(dataset_id: str, body: AddDetector) -> dict:
        """An annulus integrated from the run's polar data: a new image under
        the run, saved. Returns the file and the image."""
        run = stem_object(dataset_id)
        settings = run.plugin["settings"]
        if "max_angle" not in settings:
            raise HTTPException(422, "A segmented run keeps its segments only: its images are made with it")
        if body.outer > settings["max_angle"]:
            raise HTTPException(422, f"Outer angle: the run holds up to {settings['max_angle']:.0f} mrad")
        entry = ctx.session.file_of(run)
        polar = entry.path / settings["run"] / "polar.npy"
        if not polar.is_file():
            raise HTTPException(404, f"{settings['run']}/polar.npy is missing from the project")
        if not engine.status()["installed"]:
            raise HTTPException(409, "Install abTEM first")
        try:
            result = service.call("stem-integrate", {
                "polar": str(polar), "step": settings["step"], "sampling": settings["scan_sampling"],
                "limits": [[body.inner, body.outer]], "source_size": settings.get("source_size", 0.0),
            })
        except engine.ServiceError as e:
            raise HTTPException(502, str(e))
        made = add_images(run, _decode(result), [body], settings["scan_sampling"])[0]
        try:
            ctx.save_project(entry)
        except Exception:
            ctx.session._remove(made)
            raise
        return {"file": entry.summary(ctx.session), "dataset_id": made.id}

    def stem_image(dataset_id: str):
        ds = ctx.session.datasets.get(dataset_id)
        if ds is None or not ds.plugin or ds.plugin.get("id") != manifest.id or ds.plugin.get("settings", {}).get("result") != RESULT_IMAGE:
            raise HTTPException(404, f"Not a STEM image: {dataset_id}")
        return ds

    def processed(ds, body: PostSettings) -> tuple[np.ndarray, list[float]]:
        """``ds`` as ``body`` processes it, by abTEM: the image (abTEM's [x, y])
        and its sampling (Å)."""
        if not engine.status()["installed"]:
            raise HTTPException(409, "Install abTEM first")
        axes = ds.signal.axes_manager.signal_axes
        sampling = [float(a.scale) for a in axes]
        # The stored image is [y (down), x]; abTEM's is [x, y].
        array = np.ascontiguousarray(np.flipud(np.asarray(ds.signal.data, np.float32)).T)
        # Its size once tiled and interpolated (abTEM rounds the same way).
        size = [
            math.ceil(n * t * (s / body.interpolate if body.interpolate else 1) - 1e-9)
            for n, t, s in zip(array.shape, body.tile, sampling)
        ]
        if max(size) > MAX_GPTS:
            raise HTTPException(422, f"{size[0]} × {size[1]} pixels: the limit is {MAX_GPTS} per side")
        with tempfile.TemporaryDirectory(prefix="si-viewer-stem-") as folder:
            path = Path(folder) / "image.npy"
            np.save(path, array)
            try:
                result = service.call("stem-post", {
                    "image": str(path), "sampling": sampling, "tile": body.tile,
                    "interpolate": body.interpolate or None, "source_size": body.source_size or None,
                    "dose": body.dose or None, "seed": body.seed,
                })
            except engine.ServiceError as e:
                raise HTTPException(502, str(e))
        return _decode(result)[0], result["sampling"]

    @router.post("/stem-images/{dataset_id}/preview")
    def preview_image_processing(dataset_id: str, body: PostSettings) -> Response:
        """What ``post`` would make of a STEM image, not kept: float32 bytes of
        the image as shown ([y (down), x]), its shape and sampling (Å, x and
        y) in the headers, as the core's arrays."""
        out, sampling = processed(stem_image(dataset_id), body)
        image = np.ascontiguousarray(np.flipud(np.asarray(out, np.float32).T), dtype="<f4")
        return Response(
            image.tobytes(),
            media_type="application/octet-stream",
            headers={
                "X-Array-Shape": ",".join(map(str, image.shape)),
                "X-Array-Meta": json.dumps({"sampling": [float(s) for s in sampling], "counts": bool(body.dose)}),
                "Cache-Control": "no-store",
            },
        )

    def detector_images(ds) -> list:
        """The detector images of ``ds``'s run (as the run made them or Add
        detector did; not post-processed ones), ``ds`` first if it is one."""
        mine = [
            x for x in ctx.session.datasets.values()
            if x.parent_id == ds.parent_id and x.plugin and x.plugin.get("id") == manifest.id
            and x.plugin.get("settings", {}).get("result") == RESULT_IMAGE and not x.plugin["settings"].get("from")
        ]
        order = {i: n for n, i in enumerate(ctx.session.file_of(ds).dataset_ids)}
        return sorted(mine, key=lambda x: (x.id != ds.id, order.get(x.id, 0)))

    @router.get("/stem-images/{dataset_id}/siblings")
    def image_siblings(dataset_id: str) -> dict:
        """The detector images of this image's run (``detector_images``); empty
        for a post-processed image."""
        ds = stem_image(dataset_id)
        if ds.plugin["settings"].get("from"):
            return {"images": []}
        return {"images": [{"id": x.id, "title": x.title} for x in detector_images(ds)]}

    @router.post("/stem-images/{dataset_id}/post-all")
    def post_all_images(dataset_id: str, body: PostSettings) -> dict:
        """``post`` for every detector image of this image's run, with the same
        settings: new images under the run, saved once. With a dose, each
        image's noise has its own seed (``seed`` + 0, 1, 2, … in the run's
        order, this image's ``seed`` itself) so the detectors' noise is
        independent. Returns the file and the images made (this image's first)."""
        ds = stem_image(dataset_id)
        if ds.plugin["settings"].get("from"):
            raise HTTPException(422, "A post-processed image: apply to its run's detector images from one of them")
        run = ctx.session.datasets.get(ds.parent_id)
        entry = ctx.session.file_of(ds)
        made = []
        try:
            for i, image in enumerate(detector_images(ds)):
                settings = body if body.seed is None or not body.dose else body.model_copy(update={"seed": (body.seed + i) % 2**31})
                out, sampling = processed(image, settings)
                title = f"{image.title} · {settings.label()}"
                signal = to_signal(out, sampling, title, COUNTS if settings.dose else image.signal.metadata.get_item("Signal.quantity", QUANTITY))
                keep_detector(signal, image.signal)
                made.append(ctx.add_dataset(
                    run, signal, title, {"result": RESULT_IMAGE, "run": image.plugin["settings"].get("run"), "from": image.id, "post": settings.model_dump()},
                    label=image.plugin.get("label"),
                ))
            ctx.save_project(entry)
        except Exception:
            for m in made:
                ctx.session._remove(m)
            raise
        return {"file": entry.summary(ctx.session), "dataset_ids": [m.id for m in made]}

    @router.post("/stem-images/{dataset_id}/post")
    def post_image_processing(dataset_id: str, body: PostSettings) -> dict:
        """A STEM image tiled, interpolated, blurred by the source size and
        given Poisson noise (the STEM quickstart's post-processing): a new
        image under the same run, saved. Returns the file and the image."""
        ds = stem_image(dataset_id)
        run = ctx.session.datasets.get(ds.parent_id)
        entry = ctx.session.file_of(ds)
        out, sampling = processed(ds, body)
        title = f"{ds.title} · {body.label()}"
        signal = to_signal(out, sampling, title, COUNTS if body.dose else ds.signal.metadata.get_item("Signal.quantity", QUANTITY))
        keep_detector(signal, ds.signal)
        made = ctx.add_dataset(
            run, signal, title, {"result": RESULT_IMAGE, "run": ds.plugin["settings"].get("run"), "from": ds.id, "post": body.model_dump()},
            label=ds.plugin.get("label"),
        )
        try:
            ctx.save_project(entry)
        except Exception:
            ctx.session._remove(made)
            raise
        return {"file": entry.summary(ctx.session), "dataset_id": made.id}
