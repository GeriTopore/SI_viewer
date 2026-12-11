"""Ptycho objects: stacks of slices through the sample thickness."""

import numpy as np
import pytest
import tifffile
from fastapi.testclient import TestClient

from si_viewer.app import create_app
from si_viewer.session import DatasetKind, Session


@pytest.fixture
def tiffs(tmp_path):
    rng = np.random.default_rng(0)
    stack = rng.random((6, 70, 50)).astype("float32")
    # As ImageJ (and the reconstruction's export) writes a z-stack.
    tifffile.imwrite(
        tmp_path / "slices.tif", stack, imagej=True, resolution=(50.0, 50.0),
        metadata={"axes": "ZYX", "spacing": 0.83, "unit": "nm"},
    )
    tifffile.imwrite(
        tmp_path / "series.tif", stack, imagej=True, resolution=(50.0, 50.0),
        metadata={"axes": "TYX", "finterval": 0.5, "unit": "nm"},
    )
    tifffile.imwrite(tmp_path / "plain.tif", stack)
    return tmp_path


def _open(session, path):
    return session.datasets[session.open_file(path).dataset_ids[0]]


def test_an_imagej_z_stack_is_ptycho(tiffs):
    session = Session()
    d = _open(session, tiffs / "slices.tif")
    assert d.kind is DatasetKind.STACK
    s = d.summary()
    assert s["ptycho"] is True
    depth, height, width = s["axes"]
    assert depth["name"] == "depth" and depth["scale"] == pytest.approx(0.83)
    assert {a["units"] for a in s["axes"]} == {"nm"}
    assert width["scale"] == pytest.approx(0.02)

    assert _open(session, tiffs / "series.tif").ptycho is False
    plain = _open(session, tiffs / "plain.tif")
    assert plain.ptycho is False
    assert all(a["units"] == "" for a in plain.summary()["axes"])


def test_the_volume_of_a_stack(tiffs):
    client = TestClient(create_app())
    session = client.app.state.session
    d = _open(session, tiffs / "slices.tif")
    r = client.get(f"/api/datasets/{d.id}/volume", params={"max_size": 32})
    assert r.status_code == 200
    # 70 px binned by 3 to fit 32.
    assert r.headers["X-Array-Shape"] == "6,23,16"
    assert '"bin": 3' in r.headers["X-Array-Meta"]
    arr = np.frombuffer(r.content, "<f4").reshape(6, 23, 16)
    data = np.asarray(d.signal.data)
    assert np.allclose(arr[2, 0, 0], data[2, :3, :3].mean(), rtol=1e-5)

    whole = client.get(f"/api/datasets/{d.id}/volume")
    assert whole.headers["X-Array-Shape"] == "6,70,50"

    # A region (the part of the slices in view), at full resolution.
    region = client.get(f"/api/datasets/{d.id}/volume", params={"x0": 10, "y0": 20, "x1": 30, "y1": 60})
    assert region.headers["X-Array-Shape"] == "6,40,20"
    arr = np.frombuffer(region.content, "<f4").reshape(6, 40, 20)
    assert np.allclose(arr, data[:, 20:60, 10:30])
    # Clipped to the frame; too small a region is refused.
    clipped = client.get(f"/api/datasets/{d.id}/volume", params={"x0": -5, "y0": 60, "x1": 90, "y1": 99})
    assert clipped.headers["X-Array-Shape"] == "6,10,50"
    assert client.get(f"/api/datasets/{d.id}/volume", params={"x0": 10, "x1": 11}).status_code == 422
    # Many frames: averaged in whole groups to at most max_depth.
    deep = client.get(f"/api/datasets/{d.id}/volume", params={"max_depth": 2})
    assert deep.status_code == 200 and '"zbin": 3' in deep.headers["X-Array-Meta"]
    arr = np.frombuffer(deep.content, "<f4").reshape(2, 70, 50)
    assert np.allclose(arr[1], data[3:6].mean(axis=0), rtol=1e-5)


def test_a_depth_stack_and_its_cross_section(tiffs):
    client = TestClient(create_app())
    session = client.app.state.session
    d = _open(session, tiffs / "slices.tif")
    assert d.summary()["depth"] is True
    assert _open(session, tiffs / "series.tif").summary()["depth"] is False
    data = np.asarray(d.signal.data)
    # xz over a region: the mean over its rows, at full resolution.
    r = client.post(f"/api/datasets/{d.id}/depth-section", json={"x0": 10, "y0": 20, "x1": 30, "y1": 60, "across": [1, 0]})
    assert r.status_code == 200 and r.headers["X-Array-Shape"] == "6,20"
    arr = np.frombuffer(r.content, "<f4").reshape(6, 20)
    assert np.allclose(arr, data[:, 20:60, 10:30].mean(axis=1), rtol=1e-5)
    # A slab missing the region is refused.
    miss = {"across": [1, 0], "slab": {"normal": [0, 1], "lo": 50, "hi": 60}}
    assert client.post(f"/api/datasets/{d.id}/depth-section", json=miss).status_code == 422


def test_a_cropped_ptycho_is_ptycho(tiffs):
    client = TestClient(create_app())
    session = client.app.state.session
    d = _open(session, tiffs / "slices.tif")
    region = {"kind": "rect", "x0": 5, "y0": 10, "x1": 25, "y1": 40}
    r = client.post(f"/api/datasets/{d.id}/crop", json={"region": region})
    assert r.status_code == 200, r.text
    made = session.get_dataset(r.json()["id"]).summary()
    assert made["ptycho"] is True and made["kind"] == "stack"
    assert made["navigation_shape"] == [6] and made["signal_shape"] == [20, 30]
    depth = made["axes"][0]
    assert depth["name"] == "depth" and depth["scale"] == pytest.approx(0.83) and depth["units"] == "nm"

    # A plain stack's crop stays a plain stack.
    plain = _open(session, tiffs / "plain.tif")
    cropped = client.post(f"/api/datasets/{plain.id}/crop", json={"region": region}).json()["id"]
    assert session.get_dataset(cropped).ptycho is False


def test_crop_a_stack_to_frames(tiffs):
    client = TestClient(create_app())
    session = client.app.state.session
    d = _open(session, tiffs / "slices.tif")
    data = np.asarray(d.signal.data)
    r = client.post(f"/api/datasets/{d.id}/crop", json={"frames": [1, 3]})
    assert r.status_code == 200, r.text
    made = session.get_dataset(r.json()["id"])
    np.testing.assert_array_equal(np.asarray(made.signal.data), data[1:4])
    s = made.summary()
    assert s["ptycho"] is True and s["navigation_shape"] == [3]
    depth = s["axes"][0]
    # The depth keeps its spacing; it starts at the first slice kept.
    assert depth["scale"] == pytest.approx(0.83) and depth["offset"] == pytest.approx(0.83)
    assert made.title.endswith("(frames 2–4)")

    # Frames and a rectangle together.
    region = {"kind": "rect", "x0": 5, "y0": 10, "x1": 25, "y1": 40}
    both = session.get_dataset(client.post(
        f"/api/datasets/{d.id}/crop", json={"frames": [4, 5], "region": region}).json()["id"])
    np.testing.assert_array_equal(np.asarray(both.signal.data), data[4:6, 10:40, 5:25])

    # Out of range, or not a stack.
    assert client.post(f"/api/datasets/{d.id}/crop", json={"frames": [2, 6]}).status_code == 422
    assert client.post(f"/api/datasets/{d.id}/crop", json={"frames": [0, 0], "lo": 1}).status_code == 422
    image = session.get_dataset(client.post(
        f"/api/datasets/{d.id}/crop", json={"frames": [0, 0]}).json()["id"])
    assert image.kind is DatasetKind.STACK  # one frame stays a stack of one


def test_one_combination_of_a_sweep_is_an_image(tiffs):
    client = TestClient(create_app())
    session = client.app.state.session
    d = _open(session, tiffs / "plain.tif")
    # 6 frames as a 2 × 3 sweep (C order: the last axis fastest).
    d.plugin = {"id": "test", "stack": {"sweep": [
        {"param": "a", "name": "t", "units": "Å", "values": [1.0, 2.0]},
        {"param": "b", "name": "Δf", "units": "Å", "values": [-10.0, 0.0, 10.0]},
    ]}}
    r = client.post(f"/api/datasets/{d.id}/crop", json={"frames": [5, 5]})
    assert r.status_code == 200, r.text
    made = session.get_dataset(r.json()["id"])
    assert made.kind is DatasetKind.IMAGE
    np.testing.assert_array_equal(np.asarray(made.signal.data), np.asarray(d.signal.data)[5])
    assert made.title.endswith("(t 2 Å · Δf 10 Å)")


def test_ptycho_is_kept_in_a_project(tiffs, tmp_path):
    from si_viewer.project import open_project, save_project

    session = Session()
    d = _open(session, tiffs / "slices.tif")
    saved = save_project(session, tmp_path / "p.hspy", level="results")
    other = Session()
    open_project(other, saved)
    assert other.datasets[d.id].ptycho is True
