"""Update in place: a copy swapped into the original's place (``replace.swap``)."""

import hyperspy.api as hs
import numpy as np
import pytest

from si_viewer import propagation
from si_viewer.session import Session
from si_viewer_abtem.replace import swap


def _image(value: float):
    return hs.signals.Signal2D(np.full((4, 4), value, np.float32))


def _run(session, potential, value: float, folder: str):
    """A CBED-like run under ``potential`` (its data in ``folder``) with its pattern under it."""
    run = session.add_plugin_dataset(potential, _image(value), "abtem", f"Run {value}", {"result": "cbed", "run": folder}, label="CBED")
    run.plugin["item"] = "cbed"
    run.made_from = propagation.stamp(potential)
    pattern = session.add_plugin_dataset(run, _image(value + 1), "abtem", "Pattern", {"result": "cbed-pattern", "run": run.id}, label="CBED")
    pattern.made_from = propagation.stamp(run)
    return run, pattern


@pytest.fixture
def project(tmp_path):
    session = Session()
    entry = session.add_plugin_project(tmp_path, "abtem", "simulation")
    potential = session.add_plugin_dataset(None, _image(0), "abtem", "Potential", {"result": "potential"}, label="Potential", entry=entry)
    for name in ("old", "new"):
        (tmp_path / "runs" / name).mkdir(parents=True)
    return session, potential, tmp_path


def _out_of_date(session, d) -> bool:
    return d.made_from["rev"] != session.datasets[d.made_from["id"]].revision


def test_copy_takes_the_originals_place(project):
    session, potential, folder = project
    old, old_pattern = _run(session, potential, 1, "runs/old")
    made = session.add_plugin_dataset(old, _image(9), "abtem", "Made from the run", {"result": "other", "from": old.id})
    made.made_from = propagation.stamp(old)
    new, new_pattern = _run(session, potential, 5, "runs/new")
    revision = old.revision

    swap(session, old, new)

    assert new.id not in session.datasets and new_pattern.id not in session.datasets
    assert old.signal.data[0, 0] == 5 and old.title == "Run 5" and old.revision > revision
    assert old.plugin["settings"]["run"] == "runs/new" and not (folder / "runs" / "old").exists()
    # The pattern the copy made replaces the original's, linked to the original, up to date.
    assert old_pattern.signal.data[0, 0] == 6 and old_pattern.plugin["settings"]["run"] == old.id
    assert not _out_of_date(session, old_pattern) and not _out_of_date(session, old)
    # What was made from the original is out of date.
    assert made.parent_id == old.id and _out_of_date(session, made)


def test_a_name_the_user_gave_is_kept(project):
    session, potential, _ = project
    old, _ = _run(session, potential, 1, "runs/old")
    old.rename("Thick region")
    new, _ = _run(session, potential, 5, "runs/new")

    swap(session, old, new)

    assert old.title == "Thick region" and old.signal.data[0, 0] == 5


def test_several_of_a_kind_are_not_paired(project):
    session, potential, _ = project
    old, old_pattern = _run(session, potential, 1, "runs/old")
    second = session.add_plugin_dataset(old, _image(3), "abtem", "Pattern 2", {"result": "cbed-pattern", "run": old.id}, label="CBED")
    second.made_from = propagation.stamp(old)
    new, new_pattern = _run(session, potential, 5, "runs/new")

    swap(session, old, new)

    assert old_pattern.signal.data[0, 0] == 2 and _out_of_date(session, old_pattern)
    assert new_pattern.parent_id == old.id and new_pattern.plugin["settings"]["run"] == old.id
    assert not _out_of_date(session, new_pattern)


def test_a_run_folder_still_in_use_is_kept(project):
    session, potential, folder = project
    old, _ = _run(session, potential, 1, "runs/old")
    second = session.add_plugin_dataset(old, _image(3), "abtem", "Pattern 2", {"result": "cbed-pattern", "run": old.id}, label="CBED")
    third = session.add_plugin_dataset(old, _image(4), "abtem", "Pattern 3", {"result": "cbed-pattern", "run": old.id}, label="CBED")
    third.backing = {"file": "runs/old/patterns.npy"}
    new, _ = _run(session, potential, 5, "runs/new")

    swap(session, old, new)

    assert second.id in session.datasets and (folder / "runs" / "old").exists()


def test_only_the_same_kind(project):
    session, potential, _ = project
    old, old_pattern = _run(session, potential, 1, "runs/old")
    with pytest.raises(ValueError):
        swap(session, old, potential)
    with pytest.raises(ValueError):
        swap(session, old, old_pattern)
