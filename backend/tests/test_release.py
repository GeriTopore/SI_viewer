"""Files open in the app, or closed in it, can be moved and deleted (Windows
locks a file while a program has it open)."""

import hyperspy.api as hs
import numpy as np
import tifffile

from si_viewer import session as session_mod
from si_viewer.io import release
from si_viewer.jobs import JobManager
from si_viewer.processing import frames
from si_viewer.session import Session


def _files(folder):
    spectrum_image = hs.signals.Signal1D(np.arange(600, dtype=np.float32).reshape(4, 5, 30))
    spectrum_image.save(folder / "si.hspy")
    tifffile.imwrite(folder / "stack.tif", np.arange(2400, dtype=np.float32).reshape(6, 20, 20))
    return [(folder / "si.hspy", spectrum_image.data), (folder / "stack.tif", None)]


def test_an_open_file_can_be_moved_and_deleted(tmp_path):
    session = Session()
    for path, data in _files(tmp_path):
        entry = session.open_file(path)
        if release.WINDOWS:  # elsewhere the data stay lazy, and no file is locked
            assert not session.datasets[entry.dataset_ids[0]].lazy
        path.rename(tmp_path / f"moved{path.suffix}").unlink()
        if data is not None:
            ds = session.datasets[entry.dataset_ids[0]]
            ds.materialise()
            np.testing.assert_array_equal(ds.signal.data, data)


def test_a_large_file_stays_lazy_and_is_let_go_when_closed(tmp_path, monkeypatch):
    for module, name in ((session_mod, "SI_IN_MEMORY_LIMIT"), (frames, "STACK_IN_MEMORY_LIMIT")):
        monkeypatch.setattr(module, name, 0)
    session = Session()
    for path, _ in _files(tmp_path):
        entry = session.open_file(path)
        assert session.datasets[entry.dataset_ids[0]].lazy
        session.close_file(entry.id)
        path.unlink()


def test_opening_a_file_leaves_its_other_readers_working(tmp_path):
    """E.g. a plugin's result, read from its file, opened by itself too."""
    path, data = _files(tmp_path)[0]
    other = hs.load(path, lazy=True)
    Session().open_file(path)
    np.testing.assert_array_equal(other.data.compute(), data)
    other.data = None
    release.after_closing(path, [])


def test_files_are_read_at_opening_only_up_to_the_limit_together(tmp_path, monkeypatch):
    path, data = _files(tmp_path)[0]
    again = tmp_path / "again.hspy"
    again.write_bytes(path.read_bytes())
    monkeypatch.setattr(session_mod, "SI_IN_MEMORY_LIMIT", data.nbytes * 3 // 2)
    session = Session()
    entries = [session.open_file(p) for p in (path, again)]
    lazy = [session.datasets[e.dataset_ids[0]].lazy for e in entries]
    assert lazy == ([False, True] if release.WINDOWS else [True, True])
    session.close_file(entries[1].id)
    again.unlink()


def test_a_finished_job_lets_go_of_its_datasets(tmp_path, monkeypatch):
    monkeypatch.setattr(frames, "STACK_IN_MEMORY_LIMIT", 0)
    session = Session()
    jobs = JobManager(session.datasets)
    path, _ = _files(tmp_path)[1]
    entry = session.open_file(path)
    assert session.datasets[entry.dataset_ids[0]].lazy
    jobs.submit("t", "t", lambda job: {}, watch=[session.datasets[entry.dataset_ids[0]]])
    jobs._executor.submit(lambda: None).result(10)  # once the worker is done with it
    session.close_file(entry.id)
    path.unlink()


def test_a_closed_project_folder_is_let_go(tmp_path):
    """A plugin's project is a folder; its results stay in their files."""
    folder = tmp_path / "project"
    folder.mkdir()
    path, _ = _files(folder)[0]
    result = hs.load(path, lazy=True)
    release.after_closing(folder, [result])  # still shown
    result.data.sum().compute()
    release.after_closing(folder, [])
    path.unlink()
