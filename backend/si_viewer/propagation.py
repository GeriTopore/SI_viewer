"""Propagating a change downstream: the processes that can be redone from
their source's new data, and how their settings follow the source's grid.

Every dataset made from another (``parent_id`` or ``derived_from``; not a
file's own) records its source as it was (``Dataset.made_from``): revision,
size and grid (each axis' size and scale). It is out of date when the
source's revision is another (or, for a ``Process`` with ``calibrated``,
when the source's calibration changed). ``Session.propagation`` lists what
redoing a change means, ``Session.propagate`` does it.

A process makes itself redoable by registering (``register(Process(…))``),
from the core or a plugin. Its ``params`` say which settings are in the
source's pixels (or channels), so that a rebin of the source can be followed:
lengths ÷ f, positions ÷ f, areas ÷ f², summed intensities × f…; the
propagation dialog shows them as current → new, editable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Literal

ParamKind = Literal["length", "x", "y", "area", "intensity", "check"]
Space = Literal["signal", "navigation"]


@dataclass
class Param:
    """A setting of a process that depends on its source's grid."""

    name: str  # the key its ``redo`` takes it back by
    label: str
    value: Any
    kind: ParamKind = "length"  # check: no rule; shown for the user to decide
    space: Space = "signal"  # which axes of the source it is in
    unit: str = "px"
    integer: bool = False
    odd: bool = False
    minimum: float | None = None


@dataclass
class Process:
    """A process whose result (datasets of ``origin``) can be redone."""

    origin: str
    label: str
    # Remake ``ds`` from its source's data now (Session, Dataset, {param name:
    # value} to use instead of its own). Raises ValueError when it can't be.
    redo: Callable[[Any, Any, dict], None]
    # Its grid-dependent settings (Dataset → [Param]); None: none.
    params: Callable[[Any], list[Param]] | None = None
    # Seconds per MB of source data, an estimate until a redo has been timed.
    rate: float = 0.01
    # Its source's id (Dataset → id); None: ``parent_id`` (or ``derived_from``).
    source: Callable[[Any], str | None] | None = None
    # Also out of date when the source's calibration changes (made in
    # calibrated units: 1/Å, nm, …), not only its data.
    calibrated: bool = False
    # Why it can't be redone from ``source`` as it is (Session, Dataset,
    # source → message or None), before trying.
    cannot: Callable[[Any, Any, Any], str | None] | None = None
    # ``origin`` alone doesn't say: whether this dataset is one (Dataset → bool).
    applies: Callable[[Any], bool] | None = None
    # Remade by its source's own redo (a map that comes with it): not a step
    # of its own; ``redo`` is only for when it is out of date alone.
    follows: bool = False
    # Also out of date when this says the source changed in a way its
    # revision doesn't show (Dataset, source → bool), e.g. settings of a
    # source redrawn in place.
    changed: Callable[[Any, Any], bool] | None = None


_REGISTRY: dict[str, list[Process]] = {}
_loaded = False


def register(process: Process) -> None:
    """Make a process's results redoable (core processes and plugins)."""
    _REGISTRY.setdefault(process.origin, []).insert(0, process)


def process_of(ds) -> Process | None:
    _load_builtin()
    for p in _REGISTRY.get(ds.origin, []):
        if p.applies is None or p.applies(ds):
            return p
    return None


def _load_builtin() -> None:
    global _loaded
    if not _loaded:
        _loaded = True
        from . import propagators  # noqa: F401  (registers the core processes)


def source_id(ds) -> str | None:
    """The dataset ``ds`` was made from."""
    p = process_of(ds)
    if p is not None and p.source is not None:
        return p.source(ds)
    return ds.parent_id or ds.derived_from


def _grid(signal) -> dict:
    am = signal.axes_manager
    axis = lambda a: [int(a.size), float(a.scale or 1.0)]  # noqa: E731
    # Natural order: x before y.
    return {"navigation": [axis(a) for a in am.navigation_axes], "signal": [axis(a) for a in am.signal_axes]}


def grid_of(ds) -> dict:
    """``ds``'s grid; a table without signal axes (Bragg vectors) is on its
    own source's pattern grid."""
    g = _grid(ds.signal)
    if not g["signal"] and ds.made_from and ds.made_from.get("grid"):
        g["signal"] = ds.made_from["grid"].get("signal", [])
    return g


def stamp(src) -> dict:
    """``Dataset.made_from`` of a dataset made from ``src`` as it is now."""
    return {"id": src.id, "rev": src.revision, "size": int(src.signal.data.nbytes), "shift": 0.0,
            "grid": grid_of(src)}


def calibration_changed(mf: dict, src) -> bool:
    before = mf.get("grid")
    if not before:
        return False
    now = grid_of(src)
    for space in ("navigation", "signal"):
        for (n0, s0), (n1, s1) in zip(before.get(space, []), now[space]):
            if n0 == n1 and not math.isclose(s0, s1, rel_tol=1e-6):
                return True
    return False


def factors(mf: dict, ref) -> dict[str, list[float]]:
    """How much coarser each axis of ``ref`` (the source, or the nearest
    source not itself redone) is than the grid ``mf`` recorded: a rebin by f
    makes an axis f × coarser (its size ÷ f, its pixel f × larger); a crop or
    a calibration alone leaves it at 1."""
    before = mf.get("grid") or {}
    now = grid_of(ref)
    out: dict[str, list[float]] = {}
    for space in ("navigation", "signal"):
        fs = []
        for k, (n1, s1) in enumerate(now[space]):
            old = before.get(space, [])
            if k >= len(old):
                fs.append(1.0)
                continue
            n0, s0 = old[k]
            by_size = n0 / n1 if n1 else 1.0
            by_scale = s1 / s0 if s0 else 1.0
            f = round(by_size)
            fs.append(float(f) if f >= 2 and math.isclose(by_scale, f, rel_tol=0.1) else 1.0)
        out[space] = fs
    return out


def _space_word(space: Space) -> str:
    return "pattern" if space == "signal" else "scan"


def suggest(p: Param, fs: dict[str, list[float]]) -> tuple[Any, str | None, bool]:
    """``p``'s new value for a source binned by ``fs`` (``factors``), why, and
    whether it needs checking (clamped, or no rule): (value, rule, check)."""
    axes = fs.get(p.space, [])
    if not axes or p.value is None:
        return p.value, None, p.kind == "check"
    if p.kind == "check":
        return p.value, None, any(f != 1 for f in axes)
    if p.kind == "x":
        f = axes[0]
    elif p.kind == "y":
        f = axes[1] if len(axes) > 1 else axes[0]
    else:
        f = math.sqrt(axes[0] * axes[1]) if len(axes) > 1 else axes[0]
    if p.kind == "intensity":
        f = math.prod(v for s in fs.values() for v in s)
    if f == 1:
        return p.value, None, False
    fl = f"{f:g}"
    if p.kind == "area":
        value, rule = p.value / (f * f), f"÷ {fl}²"
    elif p.kind == "intensity":
        value, rule = p.value * f, f"× {fl} (summed)"
    else:
        value, rule = p.value / f, f"÷ {fl}"
    check = False
    if p.integer or p.odd:
        value = round(value)
        if p.odd and value % 2 == 0:
            value += 1
    if p.minimum is not None and value < p.minimum:
        value, check = (math.ceil(p.minimum) if p.integer else p.minimum), True
    if not (p.integer or p.odd):
        value = round(value, 4)
    if len(axes) > 1 and axes[0] != axes[1] and p.kind in ("length", "area"):
        check = True  # binned unequally: a length isn't one number any more
    return value, f"{rule}: {_space_word(p.space)} binned ×{fl}", check


@dataclass
class ParamChange:
    name: str
    label: str
    unit: str
    current: Any
    new: Any
    rule: str | None
    check: bool = False
    integer: bool = False

    def summary(self) -> dict:
        plain = lambda v: v.item() if hasattr(v, "item") else v  # noqa: E731  (NumPy scalars)
        return {"name": self.name, "label": self.label, "unit": self.unit, "current": plain(self.current),
                "new": plain(self.new), "rule": self.rule, "check": bool(self.check), "integer": bool(self.integer)}


def param_changes(ds, ref) -> list[ParamChange]:
    """The settings of ``ds``'s process its source's new grid changes (or
    that need checking), current → suggested; ``ref``: see ``factors``."""
    p = process_of(ds)
    if p is None or p.params is None or not ds.made_from:
        return []
    fs = factors(ds.made_from, ref)
    out = []
    for prm in p.params(ds):
        new, rule, check = suggest(prm, fs)
        if new != prm.value or check:
            out.append(ParamChange(prm.name, prm.label, prm.unit, prm.value, new, rule, check, prm.integer or prm.odd))
    return out

