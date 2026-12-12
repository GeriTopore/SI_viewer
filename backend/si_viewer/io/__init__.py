"""File loading. :func:`load_file` dispatches on the file type."""

from __future__ import annotations

from pathlib import Path

from . import release
from .emd import load_emd

SUPPORTED_SUFFIXES = (
    ".emd", ".hspy", ".dm3", ".dm4", ".bcf", ".tif", ".tiff",
    # 4D-STEM: py4DSTEM (emdfile) .h5, Quantum Detectors Merlin, blockfiles.
    ".h5", ".hdf5", ".mib", ".blo",
    # Crystal structures (orix phases, for orientation and phase mapping).
    ".cif",
)


def load_file(path: str | Path, lazy: bool = True, in_ram: int = 0) -> list:
    """Load all signals in ``path`` as a list of HyperSpy signals (on
    Windows, in RAM if they fit beside the ``in_ram`` bytes of the files
    already open: see ``release``)."""
    path = Path(path)
    if not release.WINDOWS:
        return _load(path, lazy)
    with release.lock:
        before = release.handles()
        signals = _load(path, lazy)
        release.after_loading(path, signals, before, in_ram)
    return signals


def _load(path: Path, lazy: bool) -> list:
    if not path.is_file():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix == ".cif":
        from ..processing.structure import structure_signal

        return [structure_signal(path)]
    if suffix == ".emd":
        return load_emd(path, lazy=lazy)

    if suffix in (".h5", ".hdf5"):
        from .py4dstem import is_emdfile, load_py4dstem

        if is_emdfile(path):
            return [name_4d_axes(s) for s in load_py4dstem(path, lazy=lazy)]

    if suffix == ".dm4":
        from .insitu import load_insitu

        # An in-situ series (.dm4 + .raw): always lazy, one chunk per frame.
        series = load_insitu(path)
        if series is not None:
            return series

    import hyperspy.api as hs

    try:
        result = hs.load(str(path), lazy=lazy)
    except ValueError as e:
        if "multiple file readers" in str(e):
            raise ValueError(f"{path.name}: this kind of HDF5 file can't be read yet") from None
        raise
    signals = [name_4d_axes(s) for s in (result if isinstance(result, list) else [result])]
    if suffix in (".tif", ".tiff"):
        for s in signals:
            imagej_units(s)
    return signals


# ImageJ's spellings of a length unit, as HyperSpy writes them.
_IMAGEJ_UNITS = {"micron": "µm", "microns": "µm", "um": "µm", "\\u00B5m": "µm", "A": "Å", "angstrom": "Å"}


def imagej_units(signal):
    """An ImageJ TIFF's length unit (``unit=`` of its description, e.g. "nm")
    given to the axes the reader left without units: the pixel size and the
    slice spacing are both in it."""
    description = signal.original_metadata.get_item("ImageDescription")
    if not isinstance(description, str) or not description.startswith("ImageJ="):
        return signal
    fields = dict(line.split("=", 1) for line in description.splitlines() if "=" in line)
    unit = fields.get("unit", "").strip()
    if not unit or unit in ("pixel", "pixels", "inch"):
        return signal
    unit = _IMAGEJ_UNITS.get(unit, unit)
    for axis in signal.axes_manager._axes:
        if axis.name in ("width", "height", "depth") and str(axis.units) in ("", "<undefined>", "None"):
            axis.units = unit
    return signal


def name_4d_axes(signal):
    """A 4D-STEM signal (two scan and two diffraction axes) with its axes named
    x, y (scan) and kx, ky (pattern): readers name them inconsistently (a DM
    4D-STEM file's scan axes come as "<undefined>" and "z")."""
    am = signal.axes_manager
    if am.navigation_dimension == 2 and am.signal_dimension == 2:
        for axis, name in zip((*am.navigation_axes, *am.signal_axes), ("x", "y", "kx", "ky")):
            axis.name = name
    return signal
