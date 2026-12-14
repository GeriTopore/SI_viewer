"""STEM imaging of a Potential: a probe scanned over it, annular detectors
integrated from its polar data afterwards (abTEM's FlexibleAnnularDetector),
and the post-processing the STEM quickstart applies to the images.

``register`` adds the routes; ``plugin.py`` calls it with what it shares.
"""

from __future__ import annotations

import base64
import itertools
import json
import math
import shutil
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np
from fastapi import HTTPException, Response
from typing import Annotated, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from . import engine
from .ctfs import (
    ANGSTROM_PER_MM, MAX_COMBINATIONS, Sweep, SweepRange, SweepValues, axes_of, combinations, points, set_sweep_axis, span_text,
    sweep_axes, sweep_of, sweep_stack, sweep_values, value_count,
)
from .models import periods, read_model
from .potentials import HIDDEN_PROCESSES, MAX_GPTS, configs_of, stack_bytes, to_signal, to_stack
from .runs import ANGSTROM_PER_UM, clear_unfinished, finish_run, max_semiangle, new_run, wavelength, write_records

STEM_KIND = "stem"
ITEM_STEM = "stem"
LABEL_STEM = "STEM"
RESULT_IMAGE = "stem-image"
# An image processed from one (Source size and noise): a plain image after that.
RESULT_PROCESSED = "stem-image-processed"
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
LABEL_SEGMENTS = "Segments"
# Older runs made an image per segment: label "Segment" (processed ones beside them).
LABEL_SEGMENT = "Segment"
LABEL_PIXELATED = "4D-STEM"
RESULT_PATTERNS = "stem-patterns"
PATTERNS_FILE = "patterns.hspy"
MAX_INTERPOLATION = 10
GPU_PROPAGATION = 0.5 * 1024**3  # bytes: PRISM's plane waves under way on the GPU (measured)
# What Generate image and the post-processing can sweep, in the order of the stack's axes: (field, name, units).
DETECTOR_SWEEPS = (("inner", "Inner", "mrad"), ("outer", "Outer", "mrad"))
POST_SWEEPS = (("source_size", "σ", "Å"), ("dose", "Dose", "e⁻/Å²"))
MAX_DOSE = 1e12
MAX_SOURCE = 10.0  # Å
# The CTF settings a STEM probe doesn't use: sweeping them would make every image alike.
UNUSED_SWEEPS = {"focal_spread": "the focal spread", "angular_spread": "the angular spread"}


class DoseRange(SweepRange):
    """A range that can reach a dose (a CTF's go to 1e5)."""

    start: float = Field(ge=0, le=MAX_DOSE)
    stop: float = Field(ge=0, le=MAX_DOSE)
    step: float = Field(gt=0, le=MAX_DOSE)


class DoseValues(SweepValues):
    """Values that can reach a dose."""

    values: list[Annotated[float, Field(ge=0, le=MAX_DOSE)]] = Field(max_length=1000)


DoseSweep = sweep_of(DoseRange, DoseValues)


def check_sweep(sweep: dict[str, SweepRange | SweepValues], params: tuple, check) -> None:
    """Raise ValueError unless each setting of ``sweep`` (a field of ``params``)
    has two values or more, together at most MAX_COMBINATIONS combinations,
    and ``check({field: value})`` accepts every one."""
    if not sweep:
        return
    names = {param: name for param, name, _ in params}
    total = 1
    for param, r in sweep.items():
        if param not in names:
            raise ValueError(f"{param} can't be swept")
        if value_count(r) < 2:
            raise ValueError(f"{names[param]}: at least two values")
        total *= value_count(r)
    if total > MAX_COMBINATIONS:
        raise ValueError(f"{total} combinations: the limit is {MAX_COMBINATIONS}")
    for values in itertools.product(*(sweep_values(r) for r in sweep.values())):
        check(dict(zip(sweep, values)))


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
    """An annulus to generate an image of. ``sweep``: ranges or values of
    ``inner`` and/or ``outer``, whose every combination gives a frame (the
    angle given is then the first value)."""

    name: str = Field("Detector", min_length=1, max_length=24)
    inner: float = Field(ge=0, le=2000)
    outer: float = Field(gt=0, le=2000)
    sweep: dict[str, Sweep] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _ordered(self):
        if self.inner >= self.outer:
            raise ValueError("The inner angle must be below the outer angle")
        base = self.model_dump(exclude={"sweep"})

        def check(values: dict) -> None:
            try:
                AddDetector(**{**base, **values})
            except ValidationError as e:
                raise ValueError(f"{', '.join(f'{k} {v:g}' for k, v in values.items())}: {e.errors()[0]['msg']}") from None

        check_sweep(self.sweep, DETECTOR_SWEEPS, check)
        return self

    def axes(self) -> list[dict]:
        return axes_of(self.sweep, DETECTOR_SWEEPS)

    def limits(self) -> list[list[float]]:
        """[inner, outer] of every combination (one without a sweep)."""
        return [[p.get("inner", self.inner), p.get("outer", self.outer)] for p in points(self.axes())]


class PostSettings(BaseModel):
    """What the STEM quickstart does to an image, in its order: tile it
    (``tile``: repeats along x and y; the scan is periodic), interpolate to
    ``interpolate`` Å, blur by the source size (Gaussian σ, Å), then Poisson
    noise at ``dose`` e⁻/Å². Each is off when None, 0 or 1 × 1. ``sweep``:
    ranges of ``source_size`` and/or ``dose`` (instead of their value), whose
    every combination gives a frame."""

    tile: list[int] = Field(default=[1, 1], min_length=2, max_length=2)
    interpolate: float | None = Field(None, ge=0, le=10)
    source_size: float = Field(0.0, ge=0, le=MAX_SOURCE)
    dose: float | None = Field(None, ge=0, le=MAX_DOSE)
    seed: int | None = Field(None, ge=0, le=2**31 - 1)
    sweep: dict[str, DoseSweep] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _something(self):
        if not all(1 <= n <= MAX_TILE for n in self.tile):
            raise ValueError(f"Tiling is 1 to {MAX_TILE} along each side")
        if not (self.tiled or self.interpolate or self.source_size or self.dose or self.sweep):
            raise ValueError("Choose tiling, interpolation, a source size or a dose")
        top = {"source_size": MAX_SOURCE, "dose": MAX_DOSE}

        def check(values: dict) -> None:
            for param, v in values.items():
                if not 0 <= v <= top[param]:
                    raise ValueError(f"{param} {v:g}: 0 to {top[param]:g}")
                # A dose of 0 is no noise: that frame would stay an intensity among counts.
                if param == "dose" and v == 0:
                    raise ValueError("Dose: start above 0")

        check_sweep(self.sweep, POST_SWEEPS, check)
        return self

    @property
    def tiled(self) -> bool:
        return self.tile != [1, 1]

    @property
    def noisy(self) -> bool:
        return bool(self.dose) or "dose" in self.sweep

    def axes(self) -> list[dict]:
        return axes_of(self.sweep, POST_SWEEPS)

    def first(self) -> "PostSettings":
        """Without the sweep, each swept setting at its first value."""
        return self.model_copy(update={"sweep": {}, **{a["param"]: a["values"][0] for a in self.axes()}})

    def label(self) -> str:
        """What was done, e.g. "3 × 3, 0.05 Å, σ 0.4 Å, 1e+06 e⁻/Å²"; a
        swept setting by its range ("Dose 1e+04 to 5e+04 e⁻/Å²")."""
        swept = {a["param"]: f"{a['name']} {span_text(a['values'])} {a['units']}" for a in self.axes()}
        parts = [
            f"{self.tile[0]} × {self.tile[1]}" if self.tiled else None,
            f"{self.interpolate:g} Å" if self.interpolate else None,
            swept.get("source_size") or (f"σ {self.source_size:g} Å" if self.source_size else None),
            swept.get("dose") or (f"{self.dose:g} e⁻/Å²" if self.dose else None),
        ]
        return ", ".join(p for p in parts if p)


def nyquist_sampling(energy_kv: float, semiangle: float) -> float:
    """abTEM's ``probe.aperture.nyquist_sampling`` (Å)."""
    return wavelength(energy_kv) * 1000 / (4 * semiangle)


def set_k_axes(kx, ky, shape, k_sampling) -> None:
    """Calibrate the signal axes of patterns of ``shape`` (rows ky, columns
    kx) in 1/Å from the undeflected beam, abTEM's zero (index n // 2 of each
    k axis) with the ky rows flipped (see ``patterns_signal``)."""
    nky, nkx = shape
    kx.name, kx.units, kx.scale, kx.offset = "kx", "1/Å", float(k_sampling[0]), -(nkx // 2) * float(k_sampling[0])
    # Rows flipped: abTEM's zero (index n // 2) is now row n - 1 - n // 2.
    ky.name, ky.units, ky.scale, ky.offset = "ky", "1/Å", float(k_sampling[1]), -(nky - 1 - nky // 2) * float(k_sampling[1])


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
    (x, y), (kx, ky) = signal.axes_manager.navigation_axes, signal.axes_manager.signal_axes
    x.name, x.units, x.scale, x.offset = "x", "Å", float(scan_sampling[0]), 0.0
    y.name, y.units, y.scale, y.offset = "y", "Å", float(scan_sampling[1]), 0.0
    set_k_axes(kx, ky, data.shape[2:], k_sampling)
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


def prism_bytes(energy_kv: float, semiangle: float, gpts, pixel, interpolation: int, device: str = "cpu") -> float:
    """About the memory PRISM needs for its matrix: the probe's plane waves
    (λ / extent apart, every ``interpolation``-th) on the grid cut to 2/3, as
    complex64; twice while its batches are joined, and interpolated once more
    for the parts two threads copy. On the GPU it is built in place (and
    once more for the parts interpolated), beside the batch propagated."""
    waves = math.pi * (semiangle / 1000 / wavelength(energy_kv)) ** 2 * math.prod(n * p for n, p in zip(gpts, pixel))
    matrix = waves / interpolation**2 * math.prod(gpts) * 4 / 9 * 8
    if device == "gpu":
        return matrix * (1 if interpolation == 1 else 2) + GPU_PROPAGATION
    return matrix * (2 if interpolation == 1 else 3)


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


def segment_axis(seg: Segmented) -> dict:
    """The last axis of a segment stack: a frame per segment, ring by ring,
    labelled by the segment's name."""
    return {"param": "segment", "name": "Segment", "units": "", "values": list(range(seg.rings * seg.segments)), "labels": seg.names()}


def segment_titles(seg: Segmented) -> list[str]:
    return [f"Segment {n} {r['inner']:g}–{r['outer']:g} mrad, {r['from']:g}–{r['to']:g}°" for n, r in zip(seg.names(), seg.limits())]


def record_segments(signal, seg: Segmented) -> None:
    """Record the layout of a four-quadrant detector's segment stack on
    ``signal`` as microscopes record theirs
    (``Acquisition_instrument.TEM.Detector``: name, the segments of each frame
    along the stack's last axis (ring × 4 + quadrant) and their titles, and
    the detector's orientation for DPC, ``rotation`` and ``mirror``)."""
    theta, mirror = dpc_orientation(seg.rotation)
    base = "Acquisition_instrument.TEM.Detector"
    signal.metadata.set_item(f"{base}.name", "Segmented (abTEM)")
    signal.metadata.set_item(f"{base}.frame_segments", [[k] for k in range(seg.rings * seg.segments)])
    signal.metadata.set_item(f"{base}.frame_titles", segment_titles(seg))
    signal.metadata.set_item(f"{base}.rotation", float(theta))
    signal.metadata.set_item(f"{base}.mirror", bool(mirror))


def keep_detector(signal, source) -> None:
    """Copy ``source``'s detector record (``record_segments``) to ``signal``,
    a post-processed copy of it (same orientation), so it can make a DPC."""
    det = source.metadata.get_item("Acquisition_instrument.TEM.Detector")
    if det is not None:
        signal.metadata.set_item("Acquisition_instrument.TEM.Detector", det.deepcopy())


def label_of(name: str) -> str:
    return name if name in KNOWN_LABELS else LABEL_DETECTOR


def title_of(d: Detector | AddDetector) -> str:
    swept = {a["param"]: span_text(a['values']) for a in d.axes()} if isinstance(d, AddDetector) else {}
    if swept:  # e.g. "HAADF inner 50 to 90, outer 150 mrad"
        return f"{d.name} " + ", ".join(f"{p} {swept.get(p) or format(getattr(d, p), 'g')}" for p in ("inner", "outer")) + " mrad"
    return f"{d.name} {d.inner:g}–{d.outer:g} mrad"


def signal_of(array: np.ndarray, axes: list[dict], sampling, title: str, quantity: str):
    """An image from abTEM's [x, y] array, or, with a sweep's ``axes``, a
    stack from its [frame, x, y] array (frames in the axes' C order)."""
    if not axes:
        return to_signal(array, sampling, title, quantity)
    return set_sweep_axis(to_stack(array, sampling, 1.0, title, quantity), axes)


def add_signal(ctx, parent, signal, title: str, settings: dict, label: str | None, axes: list[dict]):
    """``signal`` (made by ``signal_of``) under ``parent``, a sweep stack if it has ``axes``."""
    return ctx.add_dataset(
        parent, signal, title, {**settings, "sweep": axes}, label=label,
        stack=sweep_stack(axes) if axes else None, hidden_processes=HIDDEN_PROCESSES if axes else None,
    )


def scan_settings(result: dict, segmented: bool) -> dict:
    """What a run's settings say of its data, from the worker's ``result`` (or
    ``scan.json``, the same, of a run still under way)."""
    return {
        "gpts": result["shape"][:2],
        "tiled_gpts": result["gpts"],
        **{k: result[k] for k in ("scan_sampling", "scan_extent", "positions", "abtem")},
        # Annular: the polar data kept; segmented: the segments.
        **({} if segmented else {"bins": result["shape"][2], "step": result["step"], "max_angle": result["max_angle"]}),
    }


def manifest_of(settings: dict, model_file: str) -> dict:
    """The manifest of an annular or segmented run with ``settings``."""
    if settings["detector"] == "segmented":
        outputs = {"segments": "segments.npy"}
        axes = {"order": ["x", "y", "ring", "segment"], "segments": Segmented(**settings["segmented"]).limits(), "angle_units": "mrad, degrees"}
    else:
        outputs = {"polar": "polar.npy"}
        axes = {"order": ["x", "y", "radial"], "radial_step": settings["step"], "radial_units": "mrad"}
    if settings["sweep"]:  # saved with a leading axis: one scan per combination of the CTF's sweep
        axes = {**axes, "order": ["combination", *axes["order"]], "sweep": settings["sweep"]}
    return {
        "mode": STEM_KIND,
        "model": model_file,
        "outputs": outputs,
        "axes": {**axes, "sampling": settings["scan_sampling"], "extent": settings["scan_extent"], "units": "Å"},
        **{k: settings[k] for k in ("gpts", "bins", "max_angle", "positions", "abtem") if k in settings},
    }


def pieces_done(folder: Path, frames: int) -> list[int]:
    """The phonon configurations an unfinished run has saved of each of its
    ``frames`` (the worker's ``pieces/<frame>-<configurations>.npy``)."""
    done = [0] * frames
    for path in (folder / "pieces").glob("*-*.npy"):
        k, n = (int(x) for x in path.stem.split("-"))
        done[k] = max(done[k], n)
    return done


def put_frames(image, arrays: list, frames: list[int]) -> None:
    """Draw ``arrays`` (one per detector combination or segment, each [frame,
    x, y] from abTEM) into the stack ``image`` at the run's ``frames``. One
    changed since (rebinned, cropped) is left as it is."""
    data = np.array(image.signal.data)
    if data.shape[1:] != arrays[0].shape[:0:-1]:
        return
    for i, a in enumerate(arrays):
        data[[k * len(arrays) + i for k in frames]] = np.flip(np.swapaxes(a, 1, 2), 1)
    signal = image.signal.deepcopy()
    signal.data = data
    image.refresh_data(signal)


def _decode(result: dict) -> list[np.ndarray]:
    shape = result["shape"]
    return [np.frombuffer(base64.b64decode(x), np.float32).reshape(shape) for x in result["images"]]


def register(ctx, router, service, potential_object, item, item_file, run_under_way, ctf_object, ctf_settings_of) -> None:
    """The STEM routes. ``potential_object(id)``, ``item(id, *kinds)``,
    ``item_file(ds)`` and ``ctf_object(id)`` are the plugin's own lookups (404
    when it is not one); ``ctf_settings_of(ctf)`` its CtfSettings."""
    manifest = ctx.manifest
    # One at a time draws an unfinished run's images: its job, or a request.
    drawing = threading.Lock()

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

    def plan(source, body: StemSettings, combos: int = 1) -> dict:
        """Check ``body`` against the potential it scans, before any run
        folder is made. HTTP 422 if it can't run. Returns the numbers the
        run needs: the cell, the scan's sampling and shape, the bins. A scan
        is made for each of ``combos`` probes (a CTF's sweep): its data is
        that many times as much."""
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
            matrix = prism_bytes(body.energy_kv, body.semiangle, tiled, pixel, body.interpolation, "gpu") if body.algorithm == "prism" else 0.0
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
        polar = shape[0] * shape[1] * bins * 4 * combos
        if polar > ctx.max_result_bytes:
            raise HTTPException(
                422, f"{shape[0]} × {shape[1]} positions × {what}{f' × {combos} combinations' if combos > 1 else ''} "
                f"is {polar / 1024**3:.1f} GB: the limit is {ctx.max_result_bytes / 1024**3:g} GB",
            )
        return {"potential": potential_settings, "cell": cell, "sampling": sampling, "shape": shape, "limit": limit}

    def add_images(run, images, detectors, sampling) -> list:
        """The images of ``detectors`` (arrays [x, y] from abTEM; [frame, x,
        y] for a run with a sweep, and a detector's own, frames in the axes'
        C order: the run's first) under ``run``, listed in the given order.
        Returns them in that order."""
        made = []
        blur = run.plugin["settings"].get("source_size") or 0.0
        run_axes = run.plugin["settings"].get("sweep") or []
        # Each is added directly under the run, so the last added is listed first.
        for array, d in reversed(list(zip(images, detectors))):
            title = title_of(d)
            axes = run_axes + (d.axes() if isinstance(d, AddDetector) else [])
            made.append(add_signal(
                ctx, run, signal_of(array, axes, sampling, title, QUANTITY), title,
                {"result": RESULT_IMAGE, "run": run.id, "detector": d.model_dump(), **({"source_size": blur} if blur else {})},
                label_of(d.name), axes,
            ))
        return made[::-1]

    def add_segment_stack(run, images, seg: Segmented, sampling):
        """A segmented run's images (``images``: [segment, x, y] from abTEM's
        arrays, ring by ring, with the run's combination axis after segment
        for a sweep) as one stack of its segments under ``run``: frames
        [combination, …, segment], the segment axis last."""
        blur = run.plugin["settings"].get("source_size") or 0.0
        axes = (run.plugin["settings"].get("sweep") or []) + [segment_axis(seg)]
        title = f"Segments {seg.rings} × {seg.segments}, {seg.inner:g}–{seg.outer:g} mrad"
        array = np.moveaxis(np.asarray(images), 0, -3).reshape(-1, *np.shape(images)[-2:])
        signal = signal_of(array, axes, sampling, title, QUANTITY)
        if seg.segments == 4:
            # Quadrants: recorded as a microscope records its segments, so the
            # DPC process takes them as it takes measured ones.
            record_segments(signal, seg)
        return add_signal(
            ctx, run, signal, title,
            {"result": RESULT_IMAGE, "run": run.id, "segmented": {**seg.model_dump(), "semiangle": run.plugin["settings"].get("semiangle")},
             **({"source_size": blur} if blur else {})},
            LABEL_SEGMENTS, axes,
        )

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

    # --- Runs with a sweep: in the project from their start, kept piece by piece, interrupted and resumed ---

    def set_run(run, **values) -> None:
        """Change what an unfinished ``run`` says of itself (``plugin["run"]``:
        ``state`` queued, running or interrupted; ``frames``, the phonon
        configurations done of each of its stack's frames, out of ``configs``;
        ``seconds`` per scan; ``error``, why it stopped; ``job``)."""
        if run.plugin.get("run"):
            run.plugin = {**run.plugin, "run": {**run.plugin["run"], **values}}

    def run_folder(run) -> Path:
        return ctx.session.file_of(run).path / run.plugin["settings"]["run"]

    def run_job(run):
        """The job computing ``run``, if one is."""
        job = ctx.app.state.jobs.jobs.get((run.plugin.get("run") or {}).get("job"))
        return job if job is not None and job.active else None

    def images_of(run) -> list:
        """The images the run's own data makes (not those processed from one)."""
        return [
            d for d in ctx.session.siblings_in_file(run.file_id)
            if d.parent_id == run.id and d.plugin and d.plugin.get("settings", {}).get("result") == RESULT_IMAGE
            and not d.plugin["settings"].get("from") and d.signal.data.ndim == 3
        ]

    def integrated(run, limits, frames: list[int] | None) -> list[np.ndarray]:
        """The run's images of ``limits`` ([inner, outer] each; None: its
        segments), each [frame, x, y]: of its ``frames`` as they are so far,
        or (None) of its finished data."""
        s = run.plugin["settings"]
        folder = run_folder(run)
        source = {"polar": str(folder / "polar.npy")} if frames is None else {"pieces": str(folder), "frames": frames}
        return _decode(service.call("stem-integrate", {
            **source, "segmented": limits is None, "step": s.get("step"), "sampling": s["scan_sampling"],
            "limits": limits or [], "source_size": s.get("source_size", 0.0),
        }))

    def limits_of(image) -> list | None:
        detector = image.plugin["settings"].get("detector")
        return AddDetector(**detector).limits() if detector else None

    def unfinished_frames(run) -> list[int]:
        return [k for k, n in enumerate(run.plugin["run"]["frames"]) if n]

    def redrawn(image) -> None:
        """Its contrast follows its data while the run goes on."""
        image.plugin = {**image.plugin, "recontrast": True}

    def blank(run, arrays: list) -> np.ndarray:
        """``arrays`` (one per detector combination or segment, [frame, x, y]
        of the frames begun) among all the run's frames, the others empty."""
        state = run.plugin["run"]
        out = np.full((len(state["frames"]), len(arrays), *arrays[0].shape[1:]), np.nan, np.float32)
        out[unfinished_frames(run)] = np.stack(arrays, axis=1)
        return out

    def catch_up(run) -> bool:
        """Bring an unfinished run and its images up to what its folder holds.
        Returns whether anything was new."""
        with drawing:
            state = run.plugin.get("run")
            folder = run_folder(run)
            if state is None:
                return False
            frames = pieces_done(folder, len(state["frames"]))
            new = [k for k, (n, old) in enumerate(zip(frames, state["frames"])) if n != old]
            if not new:
                return False
            s = run.plugin["settings"]
            segmented = s["detector"] == "segmented"
            scan = json.loads((folder / "scan.json").read_text(encoding="utf-8"))
            run.plugin = {**run.plugin, "settings": {**s, **scan_settings(scan, segmented)}}
            set_run(run, frames=frames)
            begun = [k for k in new if frames[k]]
            images = images_of(run)
            for image in images:
                put_frames(image, integrated(run, limits_of(image), begun), begun)
            if segmented and not images:
                stack = blank(run, integrated(run, None, unfinished_frames(run)))
                redrawn(add_segment_stack(run, np.moveaxis(stack, 1, 0), Segmented(**s["segmented"]), scan["scan_sampling"]))
            return True

    def launch(run, title: str, save: bool = False):
        """Compute ``run`` (from where it was), as a job. ``save``: the project too, once it has started."""
        entry, folder = ctx.session.file_of(run), run_folder(run)
        path = folder / "request.json"
        request = json.loads(path.read_text(encoding="utf-8"))
        # The project may have moved since.
        model = item(run.plugin["settings"]["model"], "model")
        request.update(folder=str(folder), model=str(item_file(model)), workers=ctx.threads)
        path.write_text(json.dumps(request), encoding="utf-8")
        before = sum(pieces_done(folder, len(run.plugin["run"]["frames"])))

        def on_message(job, message: dict) -> None:
            if ctx.session.datasets.get(run.id) is not run:  # deleted, or its project closed
                ctx.app.state.jobs.cancel(job.id)
                return
            if run.plugin["run"]["state"] == "queued":
                set_run(run, state="running")
                job.changes += 1
                if save:
                    ctx.save_project(entry)
            if "piece" in message:
                try:
                    catch_up(run)
                except Exception:  # only what is shown meanwhile: the run goes on, and draws all at its end
                    traceback.print_exc()
                done = sum(run.plugin["run"]["frames"]) - before
                if done > 0:
                    set_run(run, seconds=(time.time() - job.started) / done)
                job.changes += 1

        def on_end(job) -> None:
            set_run(run, state="interrupted", error=job.error)

        set_run(run, state="queued", error=None)
        job = ctx.submit_process(
            f"{STEM_KIND}:{run.parent_id}", title,
            [str(engine.python_path()), "-I", str(engine.WORKER), "stem", str(path)],
            lambda result: finish(run, model, result), on_message=on_message, on_end=on_end, resumable=True,
        )
        set_run(run, job=job.id)
        return job

    def finish(run, model, result: dict) -> dict:
        """``run`` has all its data: its images made of it, the project saved, the pieces removed."""
        if ctx.session.datasets.get(run.id) is not run:
            raise ValueError("The run was deleted while it was computed")
        entry, folder = ctx.session.file_of(run), run_folder(run)
        with drawing:
            s = run.plugin["settings"]
            segmented = s["detector"] == "segmented"
            s = {**s, **scan_settings(result, segmented)}
            run.plugin = {**run.plugin, "settings": s}
            write_records(folder, json.loads((folder / "settings.json").read_text(encoding="utf-8")), manifest_of(s, model.plugin["settings"]["file"]))
            images_file = folder / "images.npy"
            arrays = np.load(images_file) if images_file.exists() else []
            images, every = images_of(run), list(range(len(run.plugin["run"]["frames"])))
            for image in images:
                put_frames(image, list(arrays) if segmented else integrated(run, limits_of(image), None), every)
                image.plugin = {k: v for k, v in image.plugin.items() if k != "recontrast"}
            if not segmented:
                add_images(run, arrays, [Detector(**d) for d in s["detectors"]], s["scan_sampling"])
            elif not images:
                add_segment_stack(run, arrays, Segmented(**s["segmented"]), s["scan_sampling"])
            images_file.unlink(missing_ok=True)
            run.plugin = {k: v for k, v in run.plugin.items() if k != "run"}
        ctx.save_project(entry)
        # The saved project no longer needs them.
        shutil.rmtree(folder / "pieces", ignore_errors=True)
        for name in ("request.json", "scan.json", "lock"):
            (folder / name).unlink(missing_ok=True)
        made = images_of(run)
        return {"file": entry.summary(ctx.session), "dataset_id": made[-1].id if made else run.id}

    def unfinished(dataset_id: str):
        run = stem_object(dataset_id)
        if not run.plugin.get("run"):
            raise HTTPException(409, "This run is finished")
        return run

    @router.post("/stems/{dataset_id}/interrupt")
    def post_interrupt(dataset_id: str) -> dict:
        """Stop an unfinished run, keeping the scans it has done. Returns the file."""
        run = unfinished(dataset_id)
        job = run_job(run)
        if job is not None:
            ctx.app.state.jobs.cancel(job.id)
        set_run(run, state="interrupted")
        return {"file": ctx.session.file_of(run).summary(ctx.session)}

    @router.post("/stems/{dataset_id}/resume")
    def post_resume(dataset_id: str) -> dict:
        """Go on with an interrupted run: its job, and the file."""
        run = unfinished(dataset_id)
        if run_job(run) is not None:
            raise HTTPException(409, "This run is already under way")
        if not (run_folder(run) / "request.json").is_file():
            raise HTTPException(404, f"{run.plugin['settings']['run']} is missing from the project")
        if not engine.status()["installed"]:
            raise HTTPException(409, "Install abTEM first")
        if run.plugin["settings"].get("device") == "gpu" and not (engine.gpu() or {}).get("installed"):
            raise HTTPException(409, "Set up the GPU first: Settings › Plugins")
        job = launch(run, run.title)
        return {**job.summary(), "file": ctx.session.file_of(run).summary(ctx.session)}

    @router.post("/stems/{dataset_id}/catch-up")
    def post_catch_up(dataset_id: str) -> dict:
        """Bring a run that isn't under way up to what its folder holds (more
        than its project, if the app was closed during it). Returns the file
        if that changed it."""
        run = stem_object(dataset_id)
        try:
            changed = run_job(run) is None and catch_up(run)
        except engine.ServiceError as e:
            raise HTTPException(502, str(e))
        return {"file": ctx.session.file_of(run).summary(ctx.session) if changed else None}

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
        if any are given. With a CTF's sweep the run is in the project from
        its start (``file``), and can be interrupted and resumed."""
        source = potential_object(dataset_id)
        model = item(source.plugin["settings"]["model"], "model")
        entry = ctx.session.file_of(source)
        if not engine.status()["installed"]:
            raise HTTPException(409, "Install abTEM first")
        if stem_job(source) is not None:
            raise HTTPException(409, "This potential already has a STEM run under way")
        # A CTF's lens forms the probe: its settings replace the probe's here.
        # With a sweep, a scan is made for each combination (``lenses``); the
        # settings recorded are the first one's, the sweep's axes the run's.
        lens, record, run_axes, combos = {}, {}, [], []
        if body.ctf:
            ctf = ctf_object(body.ctf)
            s = ctf_settings_of(ctf)
            if s.sweep and body.detector == "pixelated":
                raise HTTPException(422, f"{ctf.title} has a sweep: not yet for a pixelated detector")
            if set(s.sweep) & set(UNUSED_SWEEPS):
                raise HTTPException(422, f"{ctf.title} sweeps {' and '.join(UNUSED_SWEEPS[p] for p in UNUSED_SWEEPS if p in s.sweep)}: a STEM probe doesn't use it")
            combos = combinations(s)
            if any(c.semiangle is None for c in combos):
                raise HTTPException(422, f"{ctf.title} has no aperture: a probe needs one")
            run_axes = sweep_axes(s)
            first = combos[0]
            body = body.model_copy(update={"energy_kv": s.energy_kv, "semiangle": first.semiangle, "defocus": first.defocus, "cs_um": first.cs_um})
            # Its source size blurs every detector image (those added later too); the polar data stays coherent.
            lens = {
                "c5": first.c5_mm * ANGSTROM_PER_MM, "c12": first.astigmatism, "phi12": math.radians(first.astigmatism_angle),
                "source_size": s.source_size,
            }
            record = {"ctf_title": ctf.title, "ctf_settings": s.model_dump(), "source_size": s.source_size}
        # Every probe scans at the sampling of the widest one.
        numbers = plan(source, body.model_copy(update={"semiangle": max(c.semiangle for c in combos)}) if run_axes else body, len(combos) if run_axes else 1)
        potential_settings = numbers["potential"]

        if not run_under_way():
            clear_unfinished(entry.path)
        run_id, folder = new_run(entry.path, keep=bool(run_axes))
        wanted = {**body.model_dump(), **record, "sampling": numbers["sampling"], "potential": potential_settings, "sweep": run_axes}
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
            # The probe of each combination of a CTF's sweep, in the sweep's order.
            **({"lenses": [{
                "semiangle": c.semiangle, "defocus": c.defocus, "cs": c.cs_um * ANGSTROM_PER_UM, "c5": c.c5_mm * ANGSTROM_PER_MM,
                "c12": c.astigmatism, "phi12": math.radians(c.astigmatism_angle),
            } for c in combos], "resumable": True} if run_axes else {}),
        }
        (folder / "request.json").write_text(json.dumps(request), encoding="utf-8")
        swept = " × ".join(f"{a['name']} {span_text(a['values'])} {a['units']}" for a in run_axes)
        title = f"STEM {body.energy_kv:g} kV, " + (swept or f"{body.semiangle:g} mrad, Δf {body.defocus:g} Å")
        if body.algorithm == "prism":
            title += ", PRISM" + (f" interpolation {body.interpolation}" if body.interpolation > 1 else "")

        if run_axes:
            (folder / "settings.json").write_text(json.dumps(wanted, indent=2), encoding="utf-8")
            shape, extent = numbers["shape"], [(e - s) * c for s, e, c in zip(body.start, body.end, numbers["cell"])]
            run = ctx.add_item(entry, ITEM_STEM, LABEL_STEM, title, {
                **wanted, "result": STEM_KIND, "model": model.id, "potential_id": source.id, "run": f"runs/{run_id}",
                # As planned; as computed once the first scan is done (``scan_settings``).
                "gpts": shape, "tiled_gpts": [n * t for n, t in zip(request["gpts"], body.tile)],
                "scan_sampling": [x / n for x, n in zip(extent, shape)], "scan_extent": extent, "positions": math.prod(shape),
            }, f"{body.energy_kv:g} kV", parent=source)
            run.plugin = {**run.plugin, "run": {"state": "queued", "frames": [0] * len(combos), "configs": configs_of(potential_settings) or 1}}
            job = launch(run, title, save=True)
            return {**job.summary(), "file": entry.summary(ctx.session)}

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
                **scan_settings(result, segmented),
            }
            images_file = folder / "images.npy"
            images = np.load(images_file) if images_file.exists() else []
            images_file.unlink(missing_ok=True)
            final = finish_run(folder, run_id, wanted, manifest_of(settings, model.plugin["settings"]["file"]))
            run = ctx.add_item(entry, ITEM_STEM, LABEL_STEM, title, settings, f"{body.energy_kv:g} kV", parent=current)
            try:
                # Shown: the last image made, else the run (to generate images from).
                made_images = (
                    [add_segment_stack(run, images, body.segmented, result["scan_sampling"])] if segmented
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
        if settings.get("detector") != "segmented" and run.plugin.get("run") and "max_angle" not in settings:
            raise HTTPException(409, "Its first scan isn't done yet")
        if "max_angle" not in settings:
            raise HTTPException(422, "A segmented run keeps its segments only: its images are made with it")
        limits = body.limits()
        if max(o for _, o in limits) > settings["max_angle"]:
            raise HTTPException(422, f"Outer angle: the run holds up to {settings['max_angle']:.0f} mrad")
        entry = ctx.session.file_of(run)
        with drawing:
            if run.plugin.get("run"):
                made = draw_unfinished(run, body)
                ctx.save_project(entry)
                return {"file": entry.summary(ctx.session), "dataset_id": made.id}
        polar = entry.path / settings["run"] / "polar.npy"
        if not polar.is_file():
            raise HTTPException(404, f"{settings['run']}/polar.npy is missing from the project")
        if not engine.status()["installed"]:
            raise HTTPException(409, "Install abTEM first")
        try:
            result = service.call("stem-integrate", {
                "polar": str(polar), "step": settings["step"], "sampling": settings["scan_sampling"],
                "limits": limits, "source_size": settings.get("source_size", 0.0),
            })
        except engine.ServiceError as e:
            raise HTTPException(502, str(e))
        # One image per [inner, outer], each [x, y] (or [combination, x, y]): the detector's combinations after the run's.
        array = np.stack(_decode(result), axis=-3) if body.sweep else _decode(result)[0]
        if body.sweep:
            array = array.reshape(-1, *array.shape[-2:])
        made = add_images(run, [array], [body], settings["scan_sampling"])[0]
        try:
            ctx.save_project(entry)
        except Exception:
            ctx.session._remove(made)
            raise
        return {"file": entry.summary(ctx.session), "dataset_id": made.id}

    def draw_unfinished(run, body: AddDetector):
        """An image of a run still under way (or interrupted): the frames it
        has begun, the mean of their phonon configurations so far; the rest
        are empty. It follows the run from then on (``catch_up``)."""
        try:
            stack = blank(run, integrated(run, body.limits(), unfinished_frames(run)))
        except engine.ServiceError as e:
            raise HTTPException(502, str(e))
        made = add_images(run, [stack.reshape(-1, *stack.shape[2:])], [body], run.plugin["settings"]["scan_sampling"])[0]
        redrawn(made)
        return made

    def stem_image(dataset_id: str):
        """An image a STEM run made (not one processed from it)."""
        ds = ctx.session.datasets.get(dataset_id)
        if ds is None or not ds.plugin or ds.plugin.get("id") != manifest.id or ds.plugin.get("settings", {}).get("result") not in (RESULT_IMAGE, RESULT_PROCESSED):
            raise HTTPException(404, f"Not a STEM image: {dataset_id}")
        # Processed images (older ones are RESULT_IMAGE with ``from``) are plain images.
        if ds.plugin["settings"].get("from"):
            raise HTTPException(422, "Already processed: process the image the simulation made")
        return ds

    def processed(ds, body: PostSettings, frame: int | None = None) -> tuple[np.ndarray, list[float]]:
        """``ds`` as ``body`` processes it, by abTEM: the image (abTEM's [x, y])
        and its sampling (Å); [frame, x, y] for a stack (each of its frames,
        for each combination of ``body``'s sweep, frames in that C order), or
        just its ``frame`` as an image."""
        if not engine.status()["installed"]:
            raise HTTPException(409, "Install abTEM first")
        axes = ds.signal.axes_manager.signal_axes
        sampling = [float(a.scale) for a in axes]
        data = np.asarray(ds.signal.data, np.float32)
        if frame is not None and data.ndim == 3:
            data = data[frame]
        # The stored image is [y (down), x]; abTEM's is [x, y].
        array = np.ascontiguousarray(np.swapaxes(np.flip(data, -2), -1, -2))
        # Its size once tiled and interpolated (abTEM rounds the same way).
        size = [
            math.ceil(n * t * (s / body.interpolate if body.interpolate else 1) - 1e-9)
            for n, t, s in zip(array.shape[-2:], body.tile, sampling)
        ]
        if max(size) > MAX_GPTS:
            raise HTTPException(422, f"{size[0]} × {size[1]} pixels: the limit is {MAX_GPTS} per side")
        variants = [{"source_size": p.get("source_size", body.source_size) or None, "dose": p.get("dose", body.dose) or None} for p in points(body.axes())]
        frames = (array.shape[0] if array.ndim == 3 else 1) * len(variants)
        if stack_bytes(size[0], size[1], frames) > ctx.max_result_bytes:
            raise HTTPException(
                422, f"{size[0]} × {size[1]} × {frames} images is {stack_bytes(size[0], size[1], frames) / 1024**3:.1f} GB: "
                f"the limit is {ctx.max_result_bytes / 1024**3:g} GB",
            )
        with tempfile.TemporaryDirectory(prefix="si-viewer-stem-") as folder:
            path = Path(folder) / "image.npy"
            np.save(path, array)
            try:
                result = service.call("stem-post", {
                    "image": str(path), "sampling": sampling, "tile": body.tile,
                    "interpolate": body.interpolate or None, "source_size": body.source_size or None,
                    "dose": body.dose or None, "seed": body.seed, **({"variants": variants} if body.sweep else {}),
                })
            except engine.ServiceError as e:
                raise HTTPException(502, str(e))
        return _decode(result)[0], result["sampling"]

    def post_made(ds, body: PostSettings):
        """``ds`` processed by ``body`` as a new image (not saved): a stack if
        ``ds`` is or ``body`` sweeps (``ds``'s axes, then ``body``'s), each of
        its frames processed. It is a plain image under ``ds`` (badge Image or
        Stack, not processed again by this): only an (older) segment image's
        stays beside it, under the run with its Segment badge, so that a
        processed set of segments stays one set (DPC). A Segments stack's is a
        Segments stack under it: ``body``'s axes before the segment axis."""
        out, sampling = processed(ds, body)
        own = (ds.plugin["settings"].get("sweep") or []) if ds.signal.data.ndim == 3 else []
        axes = own + body.axes()
        label = ds.plugin.get("label")
        if label == LABEL_SEGMENTS:
            # Frames came back [..., segment, variant]: the segment axis goes after the variants again.
            frame = out.shape[-2:]
            out = out.reshape(-1, len(own[-1]["values"]), len(points(body.axes())), *frame).swapaxes(1, 2).reshape(-1, *frame)
            axes = own[:-1] + body.axes() + own[-1:]
        title = f"{ds.title} · {body.label()}"
        signal = signal_of(out, axes, sampling, title, COUNTS if body.noisy else ds.signal.metadata.get_item("Signal.quantity", QUANTITY))
        keep_detector(signal, ds.signal)
        segment = label == LABEL_SEGMENT
        return add_signal(
            ctx, ctx.session.datasets.get(ds.parent_id) if segment else ds, signal, title,
            {"result": RESULT_PROCESSED, "run": ds.plugin["settings"].get("run"), "from": ds.id, "post": body.model_dump(),
             # A Segments stack's layout goes with it (its Segments tab draws the detector).
             **({"segmented": ds.plugin["settings"]["segmented"]} if "segmented" in ds.plugin["settings"] else {})},
            label if segment or label == LABEL_SEGMENTS else None, axes,
        )

    @router.post("/stem-images/{dataset_id}/preview")
    def preview_image_processing(dataset_id: str, body: PostSettings, frame: int = 0) -> Response:
        """What ``post`` would make of a STEM image, not kept: float32 bytes of
        the image as shown ([y (down), x]), its shape and sampling (Å, x and
        y) in the headers, as the core's arrays. Of one ``frame`` of a stack,
        and a sweep at its first values."""
        ds = stem_image(dataset_id)
        if ds.signal.data.ndim == 3 and not 0 <= frame < len(ds.signal.data):
            raise HTTPException(422, f"Frame {frame}: the image has {len(ds.signal.data)}")
        body = body.first()
        out, sampling = processed(ds, body, frame)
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
        detector did; not post-processed ones), ``ds`` first if it is one. A
        Segments stack stands alone."""
        if ds.plugin.get("label") == LABEL_SEGMENTS:
            return [ds]
        mine = [
            x for x in ctx.session.datasets.values()
            if x.parent_id == ds.parent_id and x.plugin and x.plugin.get("id") == manifest.id
            and x.plugin.get("settings", {}).get("result") == RESULT_IMAGE and not x.plugin["settings"].get("from")
        ]
        order = {i: n for n, i in enumerate(ctx.session.file_of(ds).dataset_ids)}
        return sorted(mine, key=lambda x: (x.id != ds.id, order.get(x.id, 0)))

    @router.get("/stem-images/{dataset_id}/siblings")
    def image_siblings(dataset_id: str) -> dict:
        """The detector images of this image's run (``detector_images``)."""
        ds = stem_image(dataset_id)
        return {"images": [{"id": x.id, "title": x.title} for x in detector_images(ds)]}

    @router.post("/stem-images/{dataset_id}/post-all")
    def post_all_images(dataset_id: str, body: PostSettings) -> dict:
        """``post`` for every detector image of this image's run, with the same
        settings: each a new image under its source (see ``post_made``), saved once. With a dose, each
        image's noise has its own seed (``seed`` + 0, 1, 2, … in the run's
        order, this image's ``seed`` itself) so the detectors' noise is
        independent. Returns the file and the images made (this image's first)."""
        ds = stem_image(dataset_id)
        entry = ctx.session.file_of(ds)
        made = []
        try:
            for i, image in enumerate(detector_images(ds)):
                settings = body if body.seed is None or not body.noisy else body.model_copy(update={"seed": (body.seed + i) % 2**31})
                made.append(post_made(image, settings))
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
        image under it (``post_made``), saved. Returns the file and the image."""
        ds = stem_image(dataset_id)
        entry = ctx.session.file_of(ds)
        made = post_made(ds, body)
        try:
            ctx.save_project(entry)
        except Exception:
            ctx.session._remove(made)
            raise
        return {"file": entry.summary(ctx.session), "dataset_id": made.id}
