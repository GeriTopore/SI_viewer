"""Windows only: not keeping the files that are open in the app locked.

Windows doesn't let a file be moved, renamed or deleted while a program has
it open, and data loaded lazily keeps its file open. So there a file small
enough to be read into RAM when it is first shown is read when it is opened,
and let go; a larger one, or one opened when the data in RAM have reached that
limit, is let go when it is closed in the app. Elsewhere nothing here does
anything.
"""

from __future__ import annotations

import gc
import mmap
import os
import sys
import threading
from pathlib import Path
from typing import Iterable

import numpy as np

WINDOWS = sys.platform == "win32"
# One file at a time is loaded and let go, so that the HDF5 handles new since
# the loading began are the loading's own.
lock = threading.Lock()


def _fits(signals, in_ram: int) -> bool:
    """Whether the app would read each of these into RAM when shown, and they
    fit there together with the ``in_ram`` bytes of the files already open."""
    from .. import session
    from ..processing import frames
    from . import py4dstem

    total = in_ram
    for s in signals:
        if s.metadata.has_item("Insitu"):
            return False  # a series: read a frame at a time
        dims = (s.axes_manager.navigation_dimension, s.axes_manager.signal_dimension)
        limit = {(1, 2): frames.STACK_IN_MEMORY_LIMIT, (2, 2): py4dstem.IN_MEMORY_LIMIT}.get(
            dims, session.SI_IN_MEMORY_LIMIT)
        if s.data.nbytes > limit:
            return False
        total += s.data.nbytes
    return total <= session.SI_IN_MEMORY_LIMIT


def handles() -> set[int]:
    """The HDF5 files open in this process."""
    import h5py

    return {fid.id for fid in h5py.h5f.get_obj_ids(h5py.h5f.OBJ_ALL, h5py.h5f.OBJ_FILE)}


def _let_go(path: Path, keep: set[int] = frozenset()) -> None:
    """Close this process's handles on ``path`` but those in ``keep``, which
    nothing uses any more: HDF5 ones are closed; the TIFF and DM readers' close
    with their objects, which refer to each other, so only once those are
    collected."""
    if path.suffix.lower() not in (".hspy", ".emd", ".h5", ".hdf5"):
        gc.collect()
    import h5py

    for fid in h5py.h5f.get_obj_ids(h5py.h5f.OBJ_ALL, h5py.h5f.OBJ_FILE):
        if fid.valid and fid.id not in keep and _of(h5py.File(fid).filename, path):
            h5py.File(fid).close()


def _of(file: str, path: Path) -> bool:
    """Whether ``file`` is ``path``, or in it (a plugin's project is a folder)."""
    file, path = (os.path.normcase(os.path.abspath(p)) for p in (file, path))
    return file == path or file.startswith(path + os.sep)


def after_loading(path: Path, signals: list, before: set[int], in_ram: int) -> None:
    """Read ``signals`` (just loaded from ``path``, used by nothing yet) into
    RAM and let go of the file, if they fit. ``before``: the ``handles`` open
    before the loading; another dataset may read this file through one."""
    if not _fits(signals, in_ram):
        return
    for s in signals:
        if getattr(s, "_lazy", False):
            try:
                s.compute(close_file=False, show_progressbar=False)
            except Exception:  # shown when its data are asked for, as elsewhere
                return
        if _mapped(s.data):
            s.data = np.array(s.data)
    _let_go(path, keep=before)


def _mapped(data) -> bool:
    """Whether an array is a view of a file mapped into memory (TIFF, DM)."""
    while data is not None and not isinstance(data, (np.memmap, mmap.mmap)):
        data = getattr(data, "base", None)
    return data is not None


def after_closing(path: Path, still_open: Iterable) -> None:
    """Let go of ``path``, whose datasets were just removed, unless one of the
    signals ``still_open`` reads from it."""
    if not WINDOWS:
        return
    from rsciio.utils.file import get_file_handle

    for s in still_open:
        if getattr(s, "_lazy", False):
            handle = get_file_handle(s.data, warn=False)
            if isinstance(name := getattr(handle, "filename", None), str) and _of(name, path):
                return
    with lock:
        _let_go(path)
