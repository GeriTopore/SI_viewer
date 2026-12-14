"""Simulation runs: their settings, and their folders in a project.

A run is written to ``runs/.tmp-<id>`` while it computes, and becomes
``runs/<id>`` (with ``settings.json`` and ``manifest.json``) only when it has
finished, so a cancelled or failed run leaves no result behind. One that can be
resumed is in ``runs/<id>`` from its start, with what it has done so far.
"""

from __future__ import annotations

import json
import math
import shutil
import uuid
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

# Share of the Nyquist frequency abTEM keeps, to avoid aliasing.
ANTIALIAS = 2 / 3
ANGSTROM_PER_UM = 1e4
TMP_PREFIX = ".tmp-"


Coherence = Literal["envelope", "focal-series"]


class ThicknessRange(BaseModel):
    """The planes through the thickness a run keeps its result after: every
    ``thickness_step`` slices, or after each number of slices in
    ``thickness_slices``; with neither, only the exit."""

    thickness_step: int | None = Field(None, ge=1)
    thickness_slices: list[Annotated[int, Field(ge=1)]] | None = Field(None, max_length=10000)

    @model_validator(mode="after")
    def _one_kind(self):
        if self.thickness_step and self.thickness_slices is not None:
            raise ValueError("Thickness: a step or values, not both")
        return self

    def thickness(self) -> dict:
        """The range as a run's settings keep it."""
        values = None if self.thickness_slices is None else sorted(set(self.thickness_slices))
        return {"thickness_step": self.thickness_step, "thickness_slices": values}

    def exit_planes(self, slices: int) -> list[int]:
        """The slice indices kept in a potential of ``slices`` (none: only the
        exit). ValueError if they don't fit or are fewer than two."""
        if self.thickness_slices is not None:
            values = self.thickness()["thickness_slices"]
            if len(values) < 2 or values[-1] > slices:
                raise ValueError(f"Thickness: at least two values, 1 to {slices} slices")
            return [n - 1 for n in values]
        if not self.thickness_step:
            return []
        planes = exit_planes_of(slices, self.thickness_step)
        if len(planes) < 2:
            raise ValueError(f"Every: 1 to {slices // 2} slices")
        return planes


class HrtemSettings(ThicknessRange):
    """A plane wave through the potential the run is made from. With ``ctf``
    (a CTF of the project), its energy, and the image it forms is added. With
    a thickness range, the exit wave is kept after each of its planes."""

    energy_kv: float = Field(300.0, ge=20, le=1000)  # without a CTF
    ctf: str | None = None
    coherence: Coherence = "envelope"


class ImageSettings(BaseModel):
    """A CTF applied to a run's exit wave."""

    ctf: str
    coherence: Coherence = "envelope"


class ProbeLine(BaseModel):
    """Probe positions along a line (Å on the tiled cell): from ``start``
    towards ``end`` every ``step`` (``line_positions``)."""

    start: list[float] = Field(min_length=2, max_length=2)
    end: list[float] = Field(min_length=2, max_length=2)
    step: float = Field(gt=0)


MAX_LINE_POINTS = 64


def line_positions(line: ProbeLine) -> tuple[list[list[float]], list[float]]:
    """The positions along ``line`` (the start, then every step; the end only
    when the length is a whole number of steps) and their distances from the
    start (Å). ValueError if there would be fewer than 2 or more than
    ``MAX_LINE_POINTS``."""
    (x0, y0), (x1, y1) = line.start, line.end
    length = math.hypot(x1 - x0, y1 - y0)
    count = math.floor(length / line.step + 1e-9) + 1
    if count < 2:
        raise ValueError("Line: longer than one step")
    if count > MAX_LINE_POINTS:
        raise ValueError(f"Line: {count} positions, at most {MAX_LINE_POINTS}")
    distances = [k * line.step for k in range(count)]
    positions = [[x0 + (x1 - x0) * s / length, y0 + (y1 - y0) * s / length] for s in distances]
    return positions, distances


def position_axis(distances: list[float]) -> list[dict]:
    """Probe positions along a line as a sweep axis (s, Å from its start)."""
    return [{"param": "position", "name": "s", "units": "Å", "values": [round(s, 6) for s in distances]}]


class WaveSettings(BaseModel):
    """The beam sent through a potential, kept at every depth; a probe at
    ``position``, or at each position along ``line``."""

    beam: Literal["plane", "probe"] = "plane"
    energy_kv: float = Field(300.0, ge=20, le=1000)
    # The probe's; a plane wave has no lens before the specimen.
    semiangle: float = Field(20.0, gt=0, le=1000)  # mrad
    # abTEM's convention: positive defocus focuses into the specimen.
    defocus: float = Field(0.0, ge=-100000, le=100000)  # Å
    cs_um: float = Field(0.0, ge=-100000, le=100000)  # µm
    tile: list[int] = Field(default=[1, 1], min_length=2, max_length=2)
    position: list[float] | None = Field(None, min_length=2, max_length=2)  # Å; None: the centre
    line: ProbeLine | None = None


def exit_planes_of(slices: int, step: int) -> list[int]:
    """The slice indices a thickness range keeps: every ``step`` slices (those
    that fit; the incident wave is not one)."""
    return list(range(step - 1, slices, step))


def thickness_axis(thicknesses: list[float]) -> list[dict]:
    """A run's thickness range as a sweep axis (none without one)."""
    return [{"param": "thickness", "name": "t", "units": "Å", "values": [round(t, 6) for t in thicknesses]}] if thicknesses else []


def wavelength(energy_kv: float) -> float:
    """The relativistic electron wavelength (Å)."""
    return 12.398420 / math.sqrt(energy_kv * (2 * 510.99895 + energy_kv))


def max_semiangle(energy_kv: float, sampling: float) -> float:
    """The largest angle (mrad) the simulated wave holds."""
    return wavelength(energy_kv) / (2 * sampling) * ANTIALIAS * 1000


def new_run(project: Path, keep: bool = False) -> tuple[str, Path]:
    """A new run's id and its temporary folder (``keep``: its final one)."""
    run_id = uuid.uuid4().hex[:10]
    folder = project / "runs" / (run_id if keep else f"{TMP_PREFIX}{run_id}")
    folder.mkdir(parents=True)
    return run_id, folder


def clear_unfinished(project: Path) -> None:
    """Remove what cancelled or failed runs left."""
    runs = project / "runs"
    if runs.is_dir():
        for folder in runs.glob(f"{TMP_PREFIX}*"):
            shutil.rmtree(folder, ignore_errors=True)


def write_records(folder: Path, settings: dict, manifest: dict) -> None:
    (folder / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def finish_run(folder: Path, run_id: str, settings: dict, manifest: dict) -> Path:
    """Write the run's records and give it its final folder."""
    write_records(folder, settings, manifest)
    (folder / "request.json").unlink(missing_ok=True)
    final = folder.parent / run_id
    folder.rename(final)
    return final
