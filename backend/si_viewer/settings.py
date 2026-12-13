"""The app's settings, as the user set them in the Settings window (those of the
browser, like the theme, are kept there: ``frontend/src/state/ui.ts``).

Kept in ``FILE``, only what was changed, so that the defaults can improve. The
defaults hold until ``load`` (called when the server starts) reads it.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from pydantic import BaseModel, Field

from . import system

FILE = Path.home() / ".si-viewer" / "settings.json"
GB = 1024**3


class Settings(BaseModel):
    # Data up to this size is read into RAM when opened (stacks: a quarter of it).
    memory_gb: float = Field(4, ge=0.5, le=4096)
    # The largest result a simulation may keep.
    simulation_gb: float = Field(2, ge=0.5, le=4096)
    # Threads of simulations and processing; None: all but two.
    threads: int | None = Field(None, ge=1, le=1024)
    # Frames kept of each in-situ series.
    frame_cache_gb: float = Field(1.5, ge=0.5, le=4096)
    # Where Open starts; None: the last folder used.
    start_folder: str | None = None
    # Where downloaded structures go; None: ``~/.si-viewer/structures``.
    structures_folder: str | None = None
    # Ask before closing a file with results that are in no saved analysis.
    confirm_close: bool = True


FOLDERS = ("start_folder", "structures_folder")


current = Settings()
_saved: dict = {}


def threads() -> int:
    """The threads to compute with."""
    return current.threads or max(1, system.cpus() - 2)


def simulation_bytes() -> int:
    return int(current.simulation_gb * GB)


def set_in_memory_limit(nbytes: int) -> None:
    """Data up to ``nbytes`` (spectrum images, 4D-STEM, py4DSTEM cubes) is
    read into RAM when opened, larger stays lazy; stacks up to a quarter."""
    from . import session
    from .io import py4dstem
    from .processing import frames

    session.SI_IN_MEMORY_LIMIT = session.DIFFRACTION4D_IN_MEMORY_LIMIT = int(nbytes)
    py4dstem.IN_MEMORY_LIMIT = int(nbytes)
    frames.STACK_IN_MEMORY_LIMIT = int(nbytes) // 4


def use(settings: Settings) -> None:
    """Make ``settings`` the app's, for what is opened or started from now on."""
    global current
    import dask

    from . import insitu_series

    current = settings
    set_in_memory_limit(int(settings.memory_gb * GB))
    insitu_series.FRAME_CACHE_BYTES = int(settings.frame_cache_gb * GB)
    dask.config.set(num_workers=threads())


def load() -> None:
    """Use the saved settings. A file that can't be read is said, and not used."""
    global _saved
    try:
        saved = json.loads(FILE.read_text(encoding="utf-8"))
        settings = Settings(**saved)
        _saved = {k: v for k, v in saved.items() if k in Settings.model_fields}
    except FileNotFoundError:
        settings, _saved = Settings(), {}
    except (OSError, ValueError, TypeError) as e:
        print(f"WARNING: {FILE} can't be used, so the defaults are: {e}", file=sys.stderr)
        settings, _saved = Settings(), {}
    use(settings)


def change(patch: dict) -> None:
    """Use and save ``patch`` (None: the default again). ValueError if a value
    is out of range. What was set for this run only (``--in-memory``) isn't saved."""
    global _saved
    unknown = set(patch) - set(Settings.model_fields)
    if unknown:
        raise ValueError(f"No such setting: {', '.join(sorted(unknown))}")
    patch = {k: _folder(v) if k in FOLDERS and v is not None else v for k, v in patch.items()}
    checked = Settings(**{k: v for k, v in {**_saved, **patch}.items() if v is not None})
    saved = checked.model_dump(exclude_unset=True)
    _write(saved)
    _saved = saved
    use(current.model_copy(update={k: getattr(checked, k) for k in patch}))


def _folder(path: object) -> str:
    """``path`` in full. ValueError if it isn't a folder (checked only when it
    is set: one that has gone since must not make the file unusable)."""
    folder = Path(str(path)).expanduser()
    if not folder.is_absolute() or not folder.is_dir():
        raise ValueError(f"Not a folder: {path}")
    return str(folder)


def _write(saved: dict) -> None:
    FILE.parent.mkdir(parents=True, exist_ok=True)
    part = FILE.with_suffix(f".{os.getpid()}.part")
    part.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    os.replace(part, FILE)
