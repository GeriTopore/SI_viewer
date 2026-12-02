"""Propagating a change downstream: what was made from a dataset is out of
date after its data changes, and is redone from the new data on request."""

import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from si_viewer.app import create_app

CUZN = {"background": [800, 920], "signal": [925, 1010]}


@pytest.fixture
def client():
    return TestClient(create_app())


def _wait(client, job, timeout=120):
    t0 = time.time()
    while job["status"] in ("queued", "running"):
        assert time.time() - t0 < timeout, "job did not finish"
        time.sleep(0.02)
        job = client.get(f"/api/jobs/{job['id']}").json()
    return job


def _open(client, path) -> dict:
    r = client.post("/api/files", json={"path": str(path)})
    assert r.status_code == 200, r.text
    return next(d for d in r.json()["datasets"] if d["kind"] == "spectrum_image")


def _background(client, si) -> str:
    job = _wait(client, client.post(f"/api/datasets/{si['id']}/background", json={"options": CUZN}).json())
    assert job["status"] == "done", job
    return job["result"]["dataset_id"]


def _window(client, ds_id, lo=940, hi=980) -> str:
    r = client.post(f"/api/datasets/{ds_id}/window-maps", json={"lo": lo, "hi": hi})
    assert r.status_code == 200, r.text
    return r.json()["dataset"]["id"]


def _ds(client, ds_id):
    return client.app.state.session.get_dataset(ds_id)


def test_rebin_leaves_the_chain_out_of_date_until_propagated(client, eels_cuzn):
    si = _open(client, eels_cuzn)
    bg = _background(client, si)
    wm = _window(client, bg)
    session = client.app.state.session
    assert not session.is_stale(_ds(client, bg)) and not session.is_stale(_ds(client, wm))
    assert client.get(f"/api/datasets/{si['id']}/propagation").json()["steps"] == []
    assert client.post(f"/api/datasets/{si['id']}/propagate").status_code == 409

    assert client.post(f"/api/datasets/{si['id']}/rebin", json={"factors": [2, 2, 1]}).status_code == 200
    # Nothing remade: the background-removed spectra are out of date, its map
    # is not (its own source didn't change) but is redone after it.
    assert _ds(client, bg).signal.axes_manager.navigation_shape == (40, 50)
    assert session.is_stale(_ds(client, bg)) and not session.is_stale(_ds(client, wm))
    plan = client.get(f"/api/datasets/{si['id']}/propagation").json()
    assert [s["id"] for s in plan["steps"]] == [bg, wm]
    assert [s["process"] for s in plan["steps"]] == ["Background removal", "Window map"]
    assert all(s["reason"] is None and s["seconds"] > 0 for s in plan["steps"]) and plan["seconds"] > 0

    job = _wait(client, client.post(f"/api/datasets/{si['id']}/propagate").json())
    assert job["status"] == "done" and job["result"]["done"] == [bg, wm] and not job["result"]["failed"], job
    assert _ds(client, bg).signal.axes_manager.navigation_shape == (20, 25)
    assert _ds(client, wm).signal.data.shape == (25, 20)
    assert not session.is_stale(_ds(client, bg)) and not session.is_stale(_ds(client, wm))
    assert _ds(client, bg).timing["seconds"] > 0
    # The same as making them from the rebinned data.
    again = _window(client, _background(client, client.get(f"/api/datasets/{si['id']}").json()))
    np.testing.assert_allclose(_ds(client, wm).signal.data, _ds(client, again).signal.data, rtol=1e-5, atol=1e-3)


def test_an_energy_shift_moves_the_windows_when_propagated(client, eels_cuzn):
    si = _open(client, eels_cuzn)
    wm = _window(client, si["id"])
    session = client.app.state.session
    session.shift_energy(session.get_dataset(si["id"]), 5.0)
    assert session.is_stale(_ds(client, wm)) and _ds(client, wm).made_from["shift"] == 5.0
    job = _wait(client, client.post(f"/api/datasets/{si['id']}/propagate").json())
    assert job["status"] == "done", job
    assert _ds(client, wm).window["lo"] == pytest.approx(945) and _ds(client, wm).window["hi"] == pytest.approx(985)
    assert _ds(client, wm).made_from["shift"] == 0.0


def test_a_step_that_cant_be_redone_stays_out_of_date_with_what_was_made_from_it(client, eels_cuzn):
    si = _open(client, eels_cuzn)
    bg = _background(client, si)
    wm = _window(client, bg)
    other = _window(client, si["id"], 1100, 1150)
    session = client.app.state.session
    assert client.post(f"/api/datasets/{si['id']}/rebin", json={"factors": [2, 2, 1]}).status_code == 200
    _ds(client, other).window = {**_ds(client, other).window, "lo": 5000, "hi": 5100}  # now outside the range
    steps = {s["id"]: s for s in client.get(f"/api/datasets/{si['id']}/propagation").json()["steps"]}
    assert "outside" in steps[other]["reason"] and steps[bg]["reason"] is None
    _ds(client, bg).background = {**_ds(client, bg).background, "signal": [3000, 3100]}  # fails when redone
    job = _wait(client, client.post(f"/api/datasets/{si['id']}/propagate").json())
    assert job["status"] == "done", job
    failed = {f["id"] for f in job["result"]["failed"]}
    assert bg in failed and other in failed and wm not in job["result"]["done"]
    assert session.is_stale(_ds(client, bg)) and session.is_stale(_ds(client, other))


def test_a_rebinned_copy_is_made_again_from_its_source(client, eels_cuzn):
    si = _open(client, eels_cuzn)
    r = client.post(f"/api/datasets/{si['id']}/rebin", json={"factors": [2, 2, 1], "in_place": False})
    assert r.status_code == 200, r.text
    copy = next(d["id"] for d in r.json()["file"]["datasets"] if d["origin"] == "rebinned")
    wm = _window(client, copy)
    assert client.post(f"/api/datasets/{si['id']}/rebin", json={"factors": [2, 2, 1]}).status_code == 200
    plan = client.get(f"/api/datasets/{si['id']}/propagation").json()["steps"]
    assert [s["id"] for s in plan] == [copy, wm]
    job = _wait(client, client.post(f"/api/datasets/{si['id']}/propagate").json())
    assert job["status"] == "done" and not job["result"]["failed"], job
    assert _ds(client, copy).signal.axes_manager.navigation_shape == (10, 12)  # 25 → 12: cropped
    assert _ds(client, wm).signal.data.shape == (12, 10)
    assert _ds(client, copy).ops == [_ds(client, copy).ops[0]] and _ds(client, copy).ops[0]["op"] == "rebin"


def test_out_of_date_is_kept_in_a_saved_analysis(client, eels_cuzn, tmp_path):
    si = _open(client, eels_cuzn)
    bg = _background(client, si)
    fresh = _window(client, si["id"])
    assert client.post(f"/api/datasets/{si['id']}/rebin", json={"factors": [2, 2, 1]}).status_code == 200
    assert client.app.state.session.is_stale(_ds(client, bg))
    fresh_job = _wait(client, client.post(f"/api/datasets/{si['id']}/propagate").json())
    assert fresh_job["status"] == "done"
    # Out of date again: a background re-run with another model leaves its window maps behind.
    wm = _window(client, bg)
    job = _wait(client, client.put(f"/api/datasets/{bg}/background", json={"options": {**CUZN, "model": "offset"}}).json())
    assert job["status"] == "done"
    assert client.app.state.session.is_stale(_ds(client, wm))
    saved = client.post("/api/project/save", json={"path": str(tmp_path / "an"), "views": {}}).json()["path"]

    other = TestClient(create_app())
    r = other.post("/api/project/open", json={"path": saved})
    assert r.status_code == 200, r.text
    session = other.app.state.session
    assert session.is_stale(session.get_dataset(wm))
    assert not session.is_stale(session.get_dataset(bg)) and not session.is_stale(session.get_dataset(fresh))
    assert [s["id"] for s in other.get(f"/api/datasets/{bg}/propagation").json()["steps"]] == [wm]


# ---------- 4D-STEM: settings in pattern pixels follow a rebin in Q ----------


def _cube_of(entry) -> str:
    return next(d["id"] for d in entry["datasets"] if d["kind"] == "4dstem")


def test_a_q_rebin_suggests_new_pixel_settings_and_redoes_the_4d_chain(client):
    cube = _cube_of(client.post("/api/examples/pyxem-strain").json())
    session = client.app.state.session
    job = _wait(client, client.post(f"/api/datasets/{cube}/4d/disks/run",
                                    json={"options": {"min_spacing": 8, "edge": 4}}).json())
    assert job["status"] == "done", job
    vectors = job["result"]["id"]
    bvm = next(d.id for d in session.datasets.values() if d.origin == "bragg-map")
    det = {"shape": "annulus", "cx": 128.0, "cy": 130.0, "r": 60.0, "r_inner": 20.0}
    virtual = client.post(f"/api/datasets/{cube}/4d/virtual/save", json={"detector": det}).json()["id"]
    job = _wait(client, client.post(f"/api/datasets/{cube}/4d/polar", json={"options": {"npt": 100}}).json())
    assert job["status"] == "done", job
    polar = job["result"]["id"]
    # Made from the data as it is: nothing out of date.
    assert not any(session.is_stale(d) for d in session.datasets.values())

    assert client.post(f"/api/datasets/{cube}/rebin", json={"factors": [1, 1, 2, 2]}).status_code == 200
    plan = {s["id"]: s for s in client.get(f"/api/datasets/{cube}/propagation").json()["steps"]}
    assert set(plan) == {vectors, virtual, polar}  # the map comes with its vectors
    new = lambda step: {p["name"]: (p["current"], p["new"]) for p in step["params"]}  # noqa: E731
    assert new(plan[vectors]) == {"min_spacing": (8, 4), "edge": (4, 2)}
    assert new(plan[virtual]) == {"cx": (128.0, 64.0), "cy": (130.0, 65.0), "r": (60.0, 30.0), "r_inner": (20.0, 10.0)}
    assert new(plan[polar]) == {"npt": (100, 50)}
    assert all("÷ 2" in p["rule"] for s in plan.values() for p in s["params"])

    # One setting changed in the dialog; the rest as suggested.
    job = _wait(client, client.post(f"/api/datasets/{cube}/propagate",
                                    json={"params": {vectors: {"min_spacing": 5}}}).json())
    assert job["status"] == "done" and not job["result"]["failed"], job
    assert _ds(client, vectors).disks["options"]["min_spacing"] == 5
    assert _ds(client, vectors).disks["options"]["edge"] == 2
    assert _ds(client, virtual).virtual["detector"]["r"] == 30.0
    assert _ds(client, virtual).signal.data.shape == (32, 32)
    assert _ds(client, polar).polar["options"]["npt"] == 50
    assert _ds(client, bvm).signal.data.shape == (256, 256)  # the map (×2 upsampled) of 128 × 128 patterns
    assert not any(session.is_stale(d) for d in session.datasets.values())


def test_a_calibration_change_leaves_what_is_made_in_calibrated_units_out_of_date(client):
    cube = _cube_of(client.post("/api/examples/pyxem-strain").json())
    session = client.app.state.session
    virtual = client.post(f"/api/datasets/{cube}/4d/virtual/save",
                          json={"detector": {"shape": "circle", "cx": 128, "cy": 128, "r": 20}}).json()["id"]
    polar = _wait(client, client.post(f"/api/datasets/{cube}/4d/polar", json={"options": {}}).json())["result"]["id"]
    for a in session.get_dataset(cube).signal.axes_manager.signal_axes:
        a.scale *= 2  # a new pixel size
    assert session.is_stale(_ds(client, polar)) and not session.is_stale(_ds(client, virtual))
    plan = client.get(f"/api/datasets/{cube}/propagation").json()["steps"]
    assert [s["id"] for s in plan] == [polar] and plan[0]["params"] == []  # the pixels didn't change


def test_a_process_registered_by_a_plugin_is_redone(client, eels_cuzn):
    from si_viewer import propagation
    from si_viewer.propagation import Param, Process

    redone = []

    def redo(session, d, values):
        redone.append(values)
        d.replace_signal(session.datasets[d.made_from["id"]].signal.sum(-1))

    propagation.register(Process("plugin-sum", "Plugin sum", redo, params=lambda d: [
        Param("radius", "Radius", 8.0, space="navigation")]))
    session = client.app.state.session
    si = session.get_dataset(_open(client, eels_cuzn)["id"])
    made = session.copy_as(si, "plugin-sum", "sum", signal=si.signal.sum(-1))
    assert not session.is_stale(made)
    assert client.post(f"/api/datasets/{si.id}/rebin", json={"factors": [2, 2, 1]}).status_code == 200
    (step,) = client.get(f"/api/datasets/{si.id}/propagation").json()["steps"]
    assert step["process"] == "Plugin sum" and step["params"][0]["new"] == 4.0
    job = _wait(client, client.post(f"/api/datasets/{si.id}/propagate").json())
    assert job["status"] == "done" and redone == [{"radius": 4.0}]
    assert made.signal.data.shape == (50 // 2, 40 // 2) and not session.is_stale(made)


def test_a_dataset_no_process_can_redo_is_listed_with_why(client):
    cube = _cube_of(client.post("/api/examples/pyxem-strain").json())
    session = client.app.state.session
    src = session.get_dataset(cube)
    other = session.copy_as(src, "something-new", "made by hand")
    assert client.post(f"/api/datasets/{cube}/rebin", json={"factors": [1, 1, 2, 2]}).status_code == 200
    (step,) = [s for s in client.get(f"/api/datasets/{cube}/propagation").json()["steps"] if s["id"] == other.id]
    assert step["reason"] and step["process"] == "something-new"
    job = _wait(client, client.post(f"/api/datasets/{cube}/propagate").json())
    assert other.id in {f["id"] for f in job["result"]["failed"]}


def test_polar_patterns_without_their_record_are_redone_from_their_metadata(client):
    # Polar patterns from an older analysis: no record, the settings in their metadata.
    cube = _cube_of(client.post("/api/examples/pyxem-strain").json())
    session = client.app.state.session
    polar = _wait(client, client.post(f"/api/datasets/{cube}/4d/polar", json={"options": {"npt": 100}}).json())["result"]["id"]
    _ds(client, polar).polar = None
    _ds(client, polar).signal.metadata.Processing.si_viewer.polar.npt = np.int64(100)  # as read from a file
    assert client.post(f"/api/datasets/{cube}/rebin", json={"factors": [1, 1, 2, 2]}).status_code == 200
    (step,) = client.get(f"/api/datasets/{cube}/propagation").json()["steps"]
    assert step["reason"] is None and [(c["current"], c["new"]) for c in step["params"]] == [(100, 50)]
    job = _wait(client, client.post(f"/api/datasets/{cube}/propagate").json())
    assert job["result"]["done"] == [polar], job
    assert _ds(client, polar).polar["options"]["npt"] == 50 and _ds(client, polar).polar["source"] == cube


def test_a_skipped_step_is_left_out_of_date_with_what_is_made_from_it(client, eels_cuzn):
    si = _open(client, eels_cuzn)
    bg = _background(client, si)
    wm = _window(client, bg)
    session = client.app.state.session
    assert client.post(f"/api/datasets/{si['id']}/rebin", json={"factors": [2, 2, 1]}).status_code == 200
    job = _wait(client, client.post(f"/api/datasets/{si['id']}/propagate", json={"skip": [wm]}).json())
    assert job["result"]["done"] == [bg] and not job["result"]["failed"], job
    assert not session.is_stale(_ds(client, bg)) and session.is_stale(_ds(client, wm))
    # The rest is propagated from where it was left later.
    assert [s["id"] for s in client.get(f"/api/datasets/{bg}/propagation").json()["steps"]] == [wm]
    # Skipping the first leaves everything below it too.
    assert client.post(f"/api/datasets/{si['id']}/rebin", json={"factors": [2, 2, 1]}).status_code == 200
    job = _wait(client, client.post(f"/api/datasets/{si['id']}/propagate", json={"skip": [bg]}).json())
    assert job["result"]["done"] == [] and session.is_stale(_ds(client, bg))


def test_a_result_made_without_its_settings_kept_is_listed_not_redone(client):
    # Polar patterns with no record of how they were made, in their metadata either.
    cube = _cube_of(client.post("/api/examples/pyxem-strain").json())
    session = client.app.state.session
    polar = _wait(client, client.post(f"/api/datasets/{cube}/4d/polar", json={"options": {}}).json())["result"]["id"]
    virtual = client.post(f"/api/datasets/{cube}/4d/virtual/save",
                          json={"detector": {"shape": "circle", "cx": 128, "cy": 128, "r": 20}}).json()["id"]
    _ds(client, polar).polar = None
    _ds(client, polar).signal.metadata.Processing.si_viewer.__delattr__("polar")
    assert client.post(f"/api/datasets/{cube}/rebin", json={"factors": [1, 1, 2, 2]}).status_code == 200
    r = client.get(f"/api/datasets/{cube}/propagation")
    assert r.status_code == 200, r.text
    steps = {s["id"]: s for s in r.json()["steps"]}
    assert "weren't kept" in steps[polar]["reason"] and steps[polar]["params"] == []
    assert steps[virtual]["reason"] is None
    job = _wait(client, client.post(f"/api/datasets/{cube}/propagate").json())
    assert job["status"] == "done", job
    assert job["result"]["done"] == [virtual] and [f["id"] for f in job["result"]["failed"]] == [polar]
    assert session.is_stale(_ds(client, polar)) and not session.is_stale(_ds(client, virtual))


def test_a_4d_rebin_and_what_it_left_out_of_date_are_kept_in_a_saved_analysis(client, tmp_path):
    cube = _cube_of(client.post("/api/examples/pyxem-strain").json())
    virtual = client.post(f"/api/datasets/{cube}/4d/virtual/save",
                          json={"detector": {"shape": "circle", "cx": 128, "cy": 128, "r": 20}}).json()["id"]
    assert client.post(f"/api/datasets/{cube}/rebin", json={"factors": [1, 1, 2, 2]}).status_code == 200
    saved = client.post("/api/project/save", json={"path": str(tmp_path / "an"), "views": {}}).json()["path"]

    other = TestClient(create_app())
    assert other.post("/api/project/open", json={"path": saved}).status_code == 200
    session = other.app.state.session
    assert session.get_dataset(cube).signal.data.shape[2:] == (128, 128)  # binned again on opening
    assert session.is_stale(session.get_dataset(virtual))
    (step,) = other.get(f"/api/datasets/{cube}/propagation").json()["steps"]
    assert {p["name"]: p["new"] for p in step["params"]}["r"] == 10.0
