"""Contrast transfer functions: their settings, and the request abTEM evaluates."""

from __future__ import annotations

import itertools
import math
from typing import Annotated, Union

from pydantic import BaseModel, Discriminator, Field, Tag, ValidationError, model_validator

ANGSTROM_PER_UM = 1e4
ANGSTROM_PER_MM = 1e7
PROFILE_POINTS = 600
IMAGE_POINTS = 256
# The settings a CTF can sweep, in the order of the stack's axes: (field, name, units).
SWEEP_PARAMS = (
    ("defocus", "Δf", "Å"), ("cs_um", "Cs", "µm"), ("c5_mm", "C5", "mm"), ("astigmatism", "C12", "Å"),
    ("astigmatism_angle", "φ12", "°"), ("semiangle", "Aperture", "mrad"), ("focal_spread", "Focal spread", "Å"),
    ("angular_spread", "Angular spread", "mrad"),
)
MAX_COMBINATIONS = 100


class SweepRange(BaseModel):
    """``start``, ``start + step``, … up to ``stop``."""

    start: float = Field(ge=-1e5, le=1e5)
    stop: float = Field(ge=-1e5, le=1e5)
    step: float = Field(gt=0, le=1e5)


class SweepValues(BaseModel):
    """Values chosen one by one, used in increasing order, each once."""

    values: list[Annotated[float, Field(ge=-1e5, le=1e5)]] = Field(max_length=1000)


def sweep_of(steps: type[BaseModel], values: type[BaseModel]):
    """The type of a swept setting: ``steps`` ({start, stop, step}) or
    ``values`` ({values}), told apart by its fields, so an error is about the one given."""
    def kind(r) -> str:
        return "values" if (r.get("values") if isinstance(r, dict) else getattr(r, "values", None)) is not None else "steps"

    return Annotated[Union[Annotated[steps, Tag("steps")], Annotated[values, Tag("values")]], Discriminator(kind)]


Sweep = sweep_of(SweepRange, SweepValues)


def value_count(r: SweepRange | SweepValues) -> int:
    if isinstance(r, SweepValues):
        return len(sweep_values(r))
    return math.floor((r.stop - r.start) / r.step + 1e-9) + 1


def sweep_values(r: SweepRange | SweepValues) -> list[float]:
    """``start``, ``start + step``, … up to ``stop`` (none if ``stop`` is
    before ``start``), or the values chosen, in increasing order."""
    if isinstance(r, SweepValues):
        return sorted({round(v, 6) for v in r.values})
    return [round(r.start + i * r.step, 6) for i in range(max(value_count(r), 0))]


def step_of(values: list[float]) -> float | None:
    """The step between evenly spaced ``values``; None if they aren't."""
    if len(values) < 2:
        return 1.0
    step = (values[-1] - values[0]) / (len(values) - 1)
    return round(step, 6) if all(abs(v - values[0] - i * step) <= 1e-3 * step + 1e-6 for i, v in enumerate(values)) else None


def span_text(values: list[float]) -> str:
    """``values`` in a title: "0 to 120", or each one if they are few and unevenly spaced."""
    if step_of(values) is None and len(values) <= 5:
        return ", ".join(f"{v:g}" for v in values)
    return f"{values[0]:g} to {values[-1]:g}"


class CtfSettings(BaseModel):
    """The objective lens, in microscope units. abTEM's conventions: positive
    defocus is underfocus (C10 = -defocus); C12 and its angle are the twofold
    astigmatism."""

    energy_kv: float = Field(300.0, ge=20, le=1000)
    defocus: float = Field(54.3, ge=-1e5, le=1e5)  # Å
    cs_um: float = Field(10.0, ge=-1e5, le=1e5)  # µm
    c5_mm: float = Field(0.0, ge=-1e3, le=1e3)  # mm
    astigmatism: float = Field(0.0, ge=0, le=1e4)  # Å (C12)
    astigmatism_angle: float = Field(0.0, ge=-360, le=360)  # degrees
    semiangle: float | None = Field(None, gt=0, le=1000)  # mrad; None: no aperture
    focal_spread: float = Field(0.0, ge=0, le=1e4)  # Å, 1/e width
    angular_spread: float = Field(0.0, ge=0, le=100)  # mrad, 1/e width
    # Kept to fill in the focal spread: δ = √2 Cc ΔE / E (the CTF walkthrough).
    cc_mm: float = Field(1.2, ge=0, le=100)  # mm
    energy_spread: float = Field(0.35, ge=0, le=10)  # eV, standard deviation
    # The probe's: the demagnified source, a Gaussian blur of its intensity (σ).
    source_size: float = Field(0.0, ge=0, le=100)  # Å
    max_angle: float = Field(40.0, gt=0, le=500)  # mrad shown
    profile_angle: float = Field(0.0, ge=-360, le=360)  # degrees: the profiles' direction
    # Settings swept over ranges or values: every combination is a CTF (see ``combinations``).
    sweep: dict[str, Sweep] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _sweep_is_possible(self):
        names = {param: name for param, name, _ in SWEEP_PARAMS}
        for param in self.sweep:
            if param not in names:
                raise ValueError(f"{param} can't be swept")
        total = 1
        for param, r in self.sweep.items():
            n = value_count(r)
            if n < 2:
                raise ValueError(f"{names[param]}: at least two values")
            total *= n
        if total > MAX_COMBINATIONS:
            raise ValueError(f"{total} combinations: the limit is {MAX_COMBINATIONS}")
        base = self.model_dump(exclude={"sweep"})
        for param, r in self.sweep.items():
            for value in sweep_values(r):
                try:
                    CtfSettings(**{**base, param: value})
                except ValidationError as e:
                    raise ValueError(f"{names[param]} {value:g}: {e.errors()[0]['msg']}") from None
        return self


def worker_request(s: CtfSettings) -> dict:
    """The settings in abTEM's units (eV, Å, rad, mrad)."""
    return {
        "energy": s.energy_kv * 1e3,
        "defocus": s.defocus,
        "cs": s.cs_um * ANGSTROM_PER_UM,
        "c5": s.c5_mm * ANGSTROM_PER_MM,
        "c12": s.astigmatism,
        "phi12": math.radians(s.astigmatism_angle),
        "semiangle": s.semiangle,
        "focal_spread": s.focal_spread,
        "angular_spread": s.angular_spread,
        "source_size": s.source_size,
        "max_angle": s.max_angle,
        "phi": math.radians(s.profile_angle),
        "profile_points": PROFILE_POINTS,
        "image_points": IMAGE_POINTS,
    }


def to_signal(result: dict, title: str):
    """The 2D CTF the worker returned ([kx, ky], zero frequency at index n/2)
    as an image in 1/Å from the centre: kx to the right and ky down, as a
    diffraction pattern, so every pixel reads its own (kx, ky)."""
    import base64

    import hyperspy.api as hs
    import numpy as np

    # Complex: drawn with its phase as the colour and its magnitude (aperture, envelopes) as the brightness.
    array = np.frombuffer(base64.b64decode(result["image"]), np.complex64).reshape(result["image_shape"])
    signal = hs.signals.ComplexSignal2D(np.ascontiguousarray(array.T))
    signal.metadata.General.title = title
    signal.metadata.set_item("Signal.quantity", "CTF")
    for axis, name, n, step in zip(signal.axes_manager.signal_axes, ("kx", "ky"), result["image_shape"], result["image_step"]):
        axis.name, axis.units, axis.scale, axis.offset = name, "1/Å", float(step), -float(step) * (n // 2)
    return signal


PSF_POINTS = 512  # the PSF image's largest side


def psf_signal(result: dict, form: str, title: str):
    """The probe the worker returned (``probe``: [x, y], centred) as an image
    in Å from its centre, oriented as the CTF's image (x to the right, y
    down), so directions in the two agree. The coherent probe is its complex
    wave ψ (Σ|ψ|² = 1, as abTEM's point spread functions); the effective one
    an intensity."""
    import base64

    import hyperspy.api as hs
    import numpy as np

    wave = form == "coherent"
    array = np.frombuffer(base64.b64decode(result["wave" if wave else form]), np.complex64 if wave else np.float32)
    array = np.ascontiguousarray(array.reshape(result["shape"]).T)
    signal = hs.signals.ComplexSignal2D(array) if wave else hs.signals.Signal2D(array)
    signal.metadata.General.title = title
    signal.metadata.set_item("Signal.quantity", "ψ" if wave else "Share of the beam per pixel")
    step = float(result["image_sampling"])
    for axis, name, n in zip(signal.axes_manager.signal_axes, ("x", "y"), result["shape"]):
        axis.name, axis.units, axis.scale, axis.offset = name, "Å", step, -step * (n // 2)
    return signal


def title_of(s: CtfSettings) -> str:
    return f"CTF {s.energy_kv:g} kV"


def axes_of(sweep: dict[str, SweepRange | SweepValues], params: tuple) -> list[dict]:
    """The swept settings among ``params`` ((field, name, units), in the
    stack's axis order): {param, name, units, values}."""
    return [
        {"param": param, "name": name, "units": units, "values": sweep_values(sweep[param])}
        for param, name, units in params if param in sweep
    ]


def sweep_axes(s: CtfSettings) -> list[dict]:
    """The swept settings, in ``SWEEP_PARAMS`` order: {param, name, units, values}."""
    return axes_of(s.sweep, SWEEP_PARAMS)


def points(axes: list[dict]) -> list[dict]:
    """Every combination of ``axes``' values (the last varies fastest) as
    {param: value}; ``[{}]`` with no axes."""
    return [dict(zip((a["param"] for a in axes), values)) for values in itertools.product(*(a["values"] for a in axes))]


def combinations(s: CtfSettings) -> list[CtfSettings]:
    """The CTF of every combination of the swept values (the last swept
    setting varies fastest), without the sweep; ``[s]`` if nothing is swept."""
    axes = sweep_axes(s)
    base = s.model_copy(update={"sweep": {}})
    return [
        base.model_copy(update={a["param"]: v for a, v in zip(axes, values)})
        for values in itertools.product(*(a["values"] for a in axes))
    ]


def sweep_stack(axes: list[dict]) -> dict:
    """The plugin's ``stack`` of a dataset made of a sweep's combinations (a
    run's thickness range, first, opens on its last plane)."""
    one = len(axes) == 1
    return {
        "frame": axes[0]["name"] if one else "Combination", "frames": "values" if one else "combinations",
        "sum": "Sum", "projections": False, "planes": True, "sweep": axes,
        **({"start": "last"} if axes[0]["param"] == "thickness" else {}),
    }


def set_sweep_axis(signal, axes: list[dict]):
    """``signal``'s navigation axis as the sweep's: with one setting, its name,
    units, step and first value; else, or if its values aren't evenly spaced
    (an axis has one step), the combination's number."""
    axis = signal.axes_manager.navigation_axes[0]
    step = step_of(axes[0]["values"]) if len(axes) == 1 else None
    if step is not None:
        axis.name, axis.units, axis.scale, axis.offset = axes[0]["name"], axes[0]["units"], step, axes[0]["values"][0]
    else:
        axis.name, axis.units, axis.scale, axis.offset = "Combination", "", 1.0, 0.0
    return signal


def stack_of(signals: list, axes: list[dict]):
    """Images made one per combination (same axes) as one stack."""
    import hyperspy.api as hs
    import numpy as np

    stack = type(signals[0])(np.stack([s.data for s in signals]))  # complex ones (a CTF) stay complex
    stack.metadata.General.title = signals[0].metadata.General.title
    stack.metadata.set_item("Signal.quantity", signals[0].metadata.Signal.quantity)
    for axis, first in zip(stack.axes_manager.signal_axes, signals[0].axes_manager.signal_axes):
        axis.name, axis.units, axis.scale, axis.offset = first.name, first.units, first.scale, first.offset
    return set_sweep_axis(stack, axes)
