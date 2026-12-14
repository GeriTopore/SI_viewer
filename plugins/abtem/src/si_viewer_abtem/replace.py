"""Update in place: an object remade with other parameters as a copy (by the
route that makes it), then swapped into the original's place. The original
keeps its id, its place in the tree and what was made from it (out of date
now: its revision changes); the copy is removed."""

from __future__ import annotations

import shutil
from pathlib import Path

from si_viewer import propagation


def _kind(d, label: bool = True) -> tuple:
    """What a plugin dataset is: only the same kind is swapped in (its label
    can change with its settings, a detector image's HAADF → MAADF)."""
    p = d.plugin or {}
    return p.get("id"), p.get("item"), label and p.get("label"), (p.get("settings") or {}).get("result")


def _relinked(settings: dict, links: dict) -> dict:
    """``settings`` with references to the copy's datasets pointing at the originals (``links``: copy id → id)."""
    return {k: links.get(v, v) if isinstance(v, str) else v for k, v in settings.items()}


def _children(session, d) -> list:
    return [c for c in session.siblings(d) if c.parent_id == d.id]


def _run_folder(d) -> str | None:
    """The run folder (relative to the project) a run item's data lives in."""
    run = ((d.plugin or {}).get("settings") or {}).get("run")
    return run if isinstance(run, str) and run.startswith("runs/") else None


def swap(session, old, new) -> None:
    """Move ``new``'s data, settings and title into ``old``, and the children
    ``new`` was made with into ``old``'s of the same kind (or under ``old``);
    then remove ``new`` and the run folder ``old`` no longer uses. ValueError
    if they aren't the same kind of object in the same project."""
    if old.id == new.id or old.file_id != new.file_id or _kind(old, False) != _kind(new, False) or not (old.plugin or {}).get("id"):
        raise ValueError("Only a copy of the same kind of object, in the same project, can replace it")
    if old.plugin.get("run") or new.plugin.get("run"):
        raise ValueError("An unfinished run can't be replaced, nor replace another")
    ancestor = new
    while ancestor is not None:
        if ancestor.id == old.id:
            raise ValueError("An object can't be replaced by one made from it")
        ancestor = session.datasets.get(ancestor.parent_id) if ancestor.parent_id else None
    entry = session.file_of(old)
    old_folder = _run_folder(old)
    _move(session, old, new, {})
    session._remove(new)
    # Kept while anything still uses it: a run in it, or data loaded from a file in it.
    used = any(
        _run_folder(d) == old_folder or (d.backing or {}).get("file", "").startswith(f"{old_folder}/")
        for d in session.siblings_in_file(old.file_id)
    )
    if old_folder and not used:
        shutil.rmtree(Path(entry.path) / old_folder, ignore_errors=True)


def _move(session, old, new, links: dict) -> None:
    """``new`` (the copy, or one of its children) into ``old``, recursively.
    A child of the copy replaces the original's child of its kind when there
    is exactly one (several, e.g. images of other CTFs: none is), else it is
    added under ``old``."""
    links = {**links, new.id: old.id}
    settings = _relinked(dict((new.plugin or {}).get("settings") or {}), links)
    old.replace_signal(new.signal)  # a name the user gave it is kept
    old.kind = new.kind
    old.plugin = {**new.plugin, "settings": settings}
    old.backing = {**new.backing, "revision": old.revision, "data_rev": old.data_rev} if new.backing else None
    old.made_from = new.made_from
    if old.parent_id and old.made_from:
        old.made_from = propagation.stamp(session.datasets[old.parent_id])
    olds = _children(session, old)
    for child in _children(session, new):
        same = [c for c in olds if _kind(c) == _kind(child)]
        if len(same) == 1:
            olds.remove(same[0])
            _move(session, same[0], child, links)
            session._remove(child)
        else:
            child.parent_id = old.id
            child.plugin = {**child.plugin, "settings": _relinked(dict(child.plugin.get("settings") or {}), links)}
            if child.made_from:
                child.made_from = propagation.stamp(old)
