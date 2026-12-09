"""A plugin's large result kept in a file of its project's folder: saved
analyses link to it while the data is unchanged (Dataset.backing)."""

import h5py
import hyperspy.api as hs
import numpy as np

from si_viewer.project import open_project, save_project
from si_viewer.session import DatasetKind, Session


def _project(tmp_path):
    folder = tmp_path / "Sim"
    (folder / "runs" / "r1").mkdir(parents=True)
    data = np.arange(3 * 4 * 5 * 6, dtype=np.float32).reshape(3, 4, 5, 6)
    s = hs.signals.Signal2D(data)
    s.axes_manager.signal_axes[0].scale = 0.1
    s.save(folder / "runs" / "r1" / "patterns.hspy")
    session = Session()
    entry = session.add_plugin_project(folder, "sim", "simulation")
    signal = hs.load(folder / "runs" / "r1" / "patterns.hspy", lazy=True)
    ds = session.add_plugin_dataset(None, signal, "sim", "Patterns", {"run": "r1"}, label="4D", entry=entry,
                                    backing="runs/r1/patterns.hspy")
    return session, entry, ds, data, folder


def test_saved_analysis_links_to_the_backing_file(tmp_path):
    session, entry, ds, data, folder = _project(tmp_path)
    assert ds.kind is DatasetKind.DIFFRACTION4D and ds.lazy
    ds.set_axis_calibration(0, scale=0.25)  # a scan axis: a calibration, not the data
    target = save_project(session, folder / "Sim.hspy", file_ids=[entry.id])
    with h5py.File(target, "r") as f:  # not stored
        assert not len(f.get("Experiments", {}))

    other = Session()
    _, warnings = open_project(other, target)
    assert not warnings
    again = other.datasets[ds.id]
    assert again.backing["file"] == "runs/r1/patterns.hspy" and again.lazy
    np.testing.assert_array_equal(np.asarray(again.signal.data), data)
    assert again.signal.axes_manager._axes[0].scale == 0.25
    assert again.signal.axes_manager.signal_axes[0].scale == 0.1


def test_changed_data_is_stored(tmp_path):
    session, entry, ds, data, folder = _project(tmp_path)
    ds.materialise()
    changed = ds.signal.deepcopy()
    changed.data = changed.data * 2
    ds.replace_signal(changed)
    target = save_project(session, folder / "Sim.hspy", file_ids=[entry.id])

    other = Session()
    open_project(other, target)
    again = other.datasets[ds.id]
    np.testing.assert_array_equal(np.asarray(again.signal.data), data * 2)
    assert again.backing is None
