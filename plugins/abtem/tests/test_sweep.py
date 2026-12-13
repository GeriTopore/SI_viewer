"""CTFs with parameter sweeps: a CTF and the HRTEM image it forms become stacks, one frame per combination."""

import base64
import stat
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import si_viewer_abtem.plugin as abtem
from si_viewer.app import create_app
from si_viewer.project import open_project
from si_viewer.session import DatasetKind, Session
from si_viewer_abtem import engine
from si_viewer_abtem.ctfs import (
    CtfSettings, SweepRange, combinations, span_text, step_of, sweep_axes, sweep_stack, sweep_values, worker_request,
)
from si_viewer_abtem.stem import AddDetector, PostSettings

from test_projects import STO
from test_thickness import _by_id, _ctf, _hrtem, _potential, _wait

# The CTF's image is filled with defocus + Cs (µm); an exit wave of 1 + 0.5i
# forms |ψ|² × 2 + defocus / 1000 + Cs (Å) / 1e8, with every CTF it is given.
FAKE_WORKER = r"""#!PYTHON
import base64, json, pathlib, sys
import numpy as np
if sys.argv[-1] == "ping":
    print(json.dumps({"result": {"abtem": "1.0.11"}}))
    sys.exit()


def image_of(wave, c):
    return (np.abs(wave) ** 2 * 2 + c["defocus"] / 1000 + c["cs"] / 1e8).astype(np.float32)


if sys.argv[-1] == "serve":
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        message = json.loads(line)
        request = message["request"]
        if message["command"] == "ctf":
            array = np.full((4, 4), request["defocus"] + request["cs"] / 1e4, np.complex64)
            out = {"image": base64.b64encode(array.tobytes()).decode(), "image_shape": [4, 4], "image_step": [0.1, 0.1]}
        elif message["command"] == "images":
            wave = np.load(request["wave"])
            images = np.stack([image_of(wave, {**request, **c}) for c in request["ctfs"]])
            np.save(request["output"], images)
            out = {"path": request["output"], "shape": list(images.shape), "configs": 0, "mean": float(images.mean())}
        else:
            image = image_of(np.load(request["wave"]), request)
            out = {"image": base64.b64encode(image.tobytes()).decode(), "shape": list(image.shape), "mean": float(image.mean())}
        print(json.dumps({"result": out}), flush=True)
    sys.exit()
request = json.load(open(sys.argv[-1]))
if sys.argv[-2] == "potential":
    np.save(request["output"], np.ones((6, 4, 3), np.float32))
    print(json.dumps({"result": {"path": request["output"], "shape": [6, 4, 3], "sampling": [0.1, 0.2], "slice_thickness": [1.0] * 6, "abtem": "1.0.11"}}))
    sys.exit()
assert sys.argv[-2] == "hrtem", sys.argv[-2]
wave = (1 + 0.5j) * np.ones((4, 3), np.complex64)
np.save(pathlib.Path(request["folder"]) / "exit_wave.npy", wave)
print(json.dumps({"result": {"shape": list(wave.shape), "configs": 0, "sampling": [0.1, 0.2], "slices": 6, "thicknesses": [], "exit_intensity": 1.25, "abtem": "1.0.11"}}))
"""

TWO = {"defocus": {"start": -20, "stop": 20, "step": 20}, "cs_um": {"start": 5, "stop": 10, "step": 5}}  # 3 × 2
ONE = {"defocus": {"start": 0, "stop": 30, "step": 10}}  # 4


@pytest.fixture
def setup(tmp_path, monkeypatch):
    env = tmp_path / "abtem-env"
    monkeypatch.setenv(engine.ENV_VAR, str(env))
    engine._checked.clear()
    python = engine.python_path(env)
    python.parent.mkdir(parents=True)
    python.write_text(FAKE_WORKER.replace("PYTHON", sys.executable))
    python.chmod(python.stat().st_mode | stat.S_IEXEC)
    (env / engine.READY).write_text("{}")
    client = TestClient(create_app(Session(), plugins=[abtem]))
    cif = tmp_path / "SrTiO3.cif"
    cif.write_text(STO)
    file = client.post("/api/plugins/abtem/projects", json={"path": str(tmp_path / "project")}).json()["file"]
    structure = client.post(f"/api/plugins/abtem/projects/{file['id']}/structures", json={"path": str(cif)}).json()["dataset_id"]
    model = client.post(f"/api/plugins/abtem/structures/{structure}/models", json={"uvw": [0, 0, 1], "repeats": [2, 2, 2]}).json()["dataset_id"]
    return client, model, tmp_path / "project", file["id"]


def _dataset(client, dataset_id):
    return next(d for f in client.get("/api/files").json() for d in f["datasets"] if d["id"] == dataset_id)


def test_sweep_values_axes_and_combinations():
    assert sweep_values(SweepRange(start=0, stop=1, step=0.1))[-1] == 1.0
    assert sweep_values(SweepRange(start=-20, stop=20, step=20)) == [-20, 0, 20]
    # Axes follow the parameter order, not the order they were given in.
    s = CtfSettings(sweep={"cs_um": {"start": 1, "stop": 3, "step": 1}, "defocus": {"start": 0, "stop": 10, "step": 10}})
    axes = sweep_axes(s)
    assert [(a["param"], a["name"], a["units"]) for a in axes] == [("defocus", "Δf", "Å"), ("cs_um", "Cs", "µm")]
    assert axes[1]["values"] == [1, 2, 3]
    # C order: the last swept setting varies fastest, and the combinations aren't swept.
    combos = combinations(s)
    assert [(c.defocus, c.cs_um) for c in combos] == [(0, 1), (0, 2), (0, 3), (10, 1), (10, 2), (10, 3)]
    assert all(c.sweep == {} and c.energy_kv == 300 for c in combos)
    assert combinations(CtfSettings(defocus=7)) == [CtfSettings(defocus=7)]
    assert sweep_axes(CtfSettings()) == []
    one = sweep_stack(sweep_axes(CtfSettings(sweep=ONE)))
    assert (one["frame"], one["frames"], one["projections"], one["planes"]) == ("Δf", "values", False, True)
    two = sweep_stack(axes)
    assert (two["frame"], two["frames"], two["sweep"]) == ("Combination", "combinations", axes)
    # The sweep isn't a setting of the worker's.
    assert "sweep" not in worker_request(s)


def test_custom_values():
    s = CtfSettings(sweep={"defocus": {"values": [20, 0, 5, 5.0000001, 20]}, "cs_um": {"start": 1, "stop": 2, "step": 1}})
    # In increasing order, each once; a range and values can be swept together, and are saved as given.
    assert [a["values"] for a in sweep_axes(s)] == [[0, 5, 20], [1, 2]]
    assert len(combinations(s)) == 6
    assert CtfSettings(**s.model_dump()) == s and s.model_dump()["sweep"]["cs_um"] == {"start": 1, "stop": 2, "step": 1}
    assert [step_of(v) for v in ([0, 5, 20], [0, 0.1, 0.2], [7])] == [None, 0.1, 1.0]
    assert [span_text(v) for v in ([0, 5, 20], [0, 10, 20], [0, 1, 2, 3, 4, 9])] == ["0, 5, 20", "0 to 20", "0 to 9"]
    assert span_text([10001, 10002, 10003]) == "10001 to 10003"  # large, close values stay apart


def test_custom_values_of_a_detector_and_a_dose():
    d = AddDetector(inner=50, outer=100, sweep={"outer": {"values": [100, 200, 120]}})
    assert d.limits() == [[50, 100], [50, 120], [50, 200]]
    with pytest.raises(ValidationError, match="outer 40"):
        AddDetector(inner=50, outer=100, sweep={"outer": {"values": [40, 200]}})
    # A dose goes beyond what a CTF's setting can (1e5).
    p = PostSettings(sweep={"dose": {"values": [1e4, 1e7, 1e6]}})
    assert p.axes()[0]["values"] == [1e4, 1e6, 1e7] and p.label() == "Dose 10000, 1e+06, 1e+07 e⁻/Å²"
    with pytest.raises(ValidationError, match="Dose: start above 0"):
        PostSettings(sweep={"dose": {"values": [0, 1e6]}})


def test_a_stack_of_custom_values_shows_them(setup):
    client, _, _, file_id = setup
    r = client.post(f"/api/plugins/abtem/projects/{file_id}/ctfs", json={"sweep": {"defocus": {"values": [0, 5, 20]}}})
    made = _dataset(client, r.json()["dataset_id"])
    assert made["plugin"]["stack"]["sweep"][0]["values"] == [0, 5, 20]
    # Uneven values have no step: the axis numbers the frames, never a wrong defocus.
    assert (made["axes"][0]["name"], made["axes"][0]["scale"], made["axes"][0]["units"]) == ("Combination", 1.0, "")


@pytest.mark.parametrize("bad, message", [
    ({"defocus": {"values": [5]}}, "Δf: at least two values"),
    ({"defocus": {"values": [5, 5]}}, "Δf: at least two values"),
    ({"defocus": {"values": []}}, "Δf: at least two values"),
    ({"defocus": {"values": list(range(101))}}, "101 combinations: the limit is 100"),
    ({"semiangle": {"values": [0, 10]}}, "Aperture 0"),
    ({"defocus": {"values": [0, 1e6]}}, "less than or equal to 100000"),
    ({"defocus": {"start": 0, "stop": 100, "step": 1}}, "101 combinations: the limit is 100"),
    ({"defocus": {"start": 0, "stop": 10, "step": 1}, "cs_um": {"start": 0, "stop": 10, "step": 1}}, "121 combinations"),
    ({"defocus": {"start": 0, "stop": 5, "step": 10}}, "Δf: at least two values"),
    ({"defocus": {"start": 10, "stop": 0, "step": 1}}, "Δf: at least two values"),
    ({"energy_kv": {"start": 100, "stop": 200, "step": 100}}, "energy_kv can't be swept"),
    ({"focal_spread": {"start": -10, "stop": 10, "step": 10}}, "Focal spread -10"),
    ({"semiangle": {"start": 0, "stop": 10, "step": 5}}, "Aperture 0"),
    ({"astigmatism": {"start": -1, "stop": 1, "step": 1}}, "C12 -1"),
    ({"defocus": {"start": 0, "stop": 1e6, "step": 10}}, "less than or equal to 100000"),
    ({"defocus": {"start": 0, "stop": 10, "step": 0}}, "greater than 0"),
])
def test_bad_sweeps(setup, bad, message):
    with pytest.raises(ValidationError, match=message):
        CtfSettings(sweep=bad)
    client, _, _, file_id = setup
    r = client.post(f"/api/plugins/abtem/projects/{file_id}/ctfs", json={"sweep": bad})
    assert r.status_code == 422 and message in r.text
    assert client.post("/api/plugins/abtem/ctfs/evaluate", json={"sweep": bad}).status_code == 422


def test_a_ctf_with_a_sweep_is_a_stack_and_back_to_an_image(setup):
    client, _, project, file_id = setup
    r = client.post(f"/api/plugins/abtem/projects/{file_id}/ctfs", json={"sweep": TWO, "defocus": 99})
    assert r.status_code == 200, r.text
    ds = next(d for d in r.json()["file"]["datasets"] if d["id"] == r.json()["dataset_id"])
    assert ds["kind"] == "stack" and ds["title"] == "CTF 300 kV" and ds["plugin"]["label"] == "CTF"
    stack = ds["plugin"]["stack"]
    assert stack["frame"] == "Combination" and stack["frames"] == "combinations" and stack["projections"] is False
    assert [(a["param"], a["values"]) for a in stack["sweep"]] == [("defocus", [-20, 0, 20]), ("cs_um", [5, 10])]
    assert {"filters", "mask", "columns"} <= set(ds["plugin"]["hidden_processes"])
    session = client.app.state.session
    signal = session.datasets[ds["id"]].signal
    # Frame k: the combination's own CTF, its kx and ky axes as a single CTF's.
    assert signal.data.shape == (6, 4, 4)
    np.testing.assert_allclose(signal.data[:, 0, 0], [d + c for d in (-20, 0, 20) for c in (5, 10)])
    kx = signal.axes_manager.signal_axes[0]
    assert (kx.name, kx.units, kx.scale) == ("kx", "1/Å", 0.1)
    assert signal.metadata.Signal.quantity == "CTF"
    # The settings keep the base values and the sweep.
    listed = client.get(f"/api/plugins/abtem/projects/{file_id}/ctfs").json()[0]["settings"]
    assert listed["defocus"] == 99 and listed["sweep"]["cs_um"] == {"start": 5, "stop": 10, "step": 5}

    # Changed to one swept setting: another number of frames, its axis the setting's.
    r = client.put(f"/api/plugins/abtem/ctfs/{ds['id']}", json={"sweep": ONE})
    assert r.status_code == 200, r.text
    after = _dataset(client, ds["id"])
    assert after["kind"] == "stack" and after["plugin"]["stack"]["frame"] == "Δf" and after["plugin"]["stack"]["frames"] == "values"
    axis = session.datasets[ds["id"]].signal.axes_manager.navigation_axes[0]
    assert (axis.name, axis.units, axis.scale, axis.offset) == ("Δf", "Å", 10.0, 0.0)
    assert session.datasets[ds["id"]].signal.data.shape == (4, 4, 4)

    again = Session()
    open_project(again, project / "project.hspy")
    kept = again.datasets[ds["id"]]
    assert kept.kind is DatasetKind.STACK and kept.plugin["stack"]["sweep"][0]["values"] == [0, 10, 20, 30]
    assert CtfSettings(**kept.plugin["settings"]).sweep["defocus"].step == 10

    # Other values, the same number of frames: redrawn in place, the view is kept.
    revision = after["revision"]
    client.put(f"/api/plugins/abtem/ctfs/{ds['id']}", json={"sweep": {"defocus": {"start": 5, "stop": 35, "step": 10}}})
    assert _dataset(client, ds["id"])["revision"] == revision
    assert session.datasets[ds["id"]].signal.data[0, 0, 0] == 5 + 10  # defocus + Cs (the default 10 µm)

    # The sweep removed: an image again.
    r = client.put(f"/api/plugins/abtem/ctfs/{ds['id']}", json={"defocus": 12})
    assert r.status_code == 200
    back = _dataset(client, ds["id"])
    assert back["kind"] == "image" and "stack" not in back["plugin"] and back["revision"] > revision
    assert back["plugin"]["settings"]["sweep"] == {}
    assert session.datasets[ds["id"]].signal.data.shape == (4, 4)
    np.testing.assert_allclose(session.datasets[ds["id"]].signal.data, 12 + 10)  # defocus + Cs (the default 10 µm)
    again = Session()
    open_project(again, project / "project.hspy")
    assert again.datasets[ds["id"]].kind is DatasetKind.IMAGE and "stack" not in again.datasets[ds["id"]].plugin


def test_a_swept_ctf_beyond_the_sampling_is_refused(setup):
    client, model, _, file_id = setup
    run = _hrtem(client, _potential(client, model))
    ctf = _ctf(client, file_id, semiangle=20, sweep={"semiangle": {"start": 100, "stop": 200, "step": 50}})
    r = client.post(f"/api/plugins/abtem/runs/{run}/images", json={"ctf": ctf})
    assert r.status_code == 422 and "150 mrad" in r.json()["detail"]


def test_an_image_from_a_swept_ctf_is_a_stack_of_every_combination(setup):
    client, model, project, file_id = setup
    run = _hrtem(client, _potential(client, model))
    ctf = _ctf(client, file_id, sweep=TWO)
    r = client.post(f"/api/plugins/abtem/runs/{run}/images", json={"ctf": ctf})
    assert r.status_code == 200, r.text
    image = next(d for d in r.json()["file"]["datasets"] if d["id"] == r.json()["dataset_id"])
    assert image["kind"] == "stack" and image["parent_id"] == run and image["plugin"]["label"] == "Image"
    assert image["title"] == "Image · CTF 300 kV, Δf -20 to 20 Å × Cs 5 to 10 µm"
    assert image["plugin"]["stack"]["frame"] == "Combination" and image["plugin"]["stack"]["sweep"][1]["param"] == "cs_um"
    assert {"align", "rebin"} <= set(image["plugin"]["hidden_processes"])
    settings = image["plugin"]["settings"]
    assert settings["sweep"] == image["plugin"]["stack"]["sweep"] and settings["ctf"] == ctf
    assert settings["ctf_settings"]["sweep"]["defocus"]["stop"] == 20
    session = client.app.state.session
    stack = session.datasets[image["id"]].signal
    assert stack.data.shape == (6, 3, 4)
    axis = stack.axes_manager.navigation_axes[0]
    assert (axis.name, axis.scale, axis.offset) == ("Combination", 1.0, 0.0)
    # The worker's temporary file is gone.
    assert not list((Path(tempfile.gettempdir()) / "si-viewer-abtem").glob("images-*.npy"))

    # Each frame is the image the combination's own (unswept) CTF forms.
    for k, (d, c) in enumerate((d, c) for d in (-20, 0, 20) for c in (5, 10)):
        single = _ctf(client, file_id, defocus=d, cs_um=c)
        one = client.post(f"/api/plugins/abtem/runs/{run}/images", json={"ctf": single}).json()["dataset_id"]
        np.testing.assert_allclose(stack.data[k], session.datasets[one].signal.data, rtol=1e-6)
        assert session.datasets[one].kind is DatasetKind.IMAGE and "stack" not in session.datasets[one].plugin

    again = Session()
    open_project(again, project / "project.hspy")
    assert again.datasets[image["id"]].kind is DatasetKind.STACK
    np.testing.assert_allclose(again.datasets[image["id"]].signal.data, stack.data)


def test_one_swept_setting_names_the_stack_axis(setup):
    client, model, _, file_id = setup
    run = _hrtem(client, _potential(client, model))
    ctf = _ctf(client, file_id, sweep={"cs_um": {"start": 10, "stop": 40, "step": 10}})
    image = client.post(f"/api/plugins/abtem/runs/{run}/images", json={"ctf": ctf}).json()["dataset_id"]
    assert client.app.state.session.datasets[image].title == "Image · CTF 300 kV, Cs 10 to 40 µm"
    axis = client.app.state.session.datasets[image].signal.axes_manager.navigation_axes[0]
    assert (axis.name, axis.units, axis.scale, axis.offset) == ("Cs", "µm", 10.0, 10.0)
    assert _dataset(client, image)["plugin"]["stack"]["frame"] == "Cs"


def test_a_run_with_a_swept_ctf_adds_the_stack(setup):
    client, model, _, file_id = setup
    ctf = _ctf(client, file_id, sweep=ONE)
    potential = _potential(client, model)
    done = _wait(client, client.post(f"/api/plugins/abtem/potentials/{potential}/hrtem", json={"ctf": ctf}).json())
    assert done["status"] == "done", done["error"]
    image = _by_id(done)[done["result"]["dataset_id"]]
    assert image["kind"] == "stack" and image["title"] == "Image · CTF 300 kV, Δf 0 to 30 Å"
    assert client.app.state.session.datasets[image["id"]].signal.data.shape == (4, 3, 4)


def test_a_swept_image_follows_its_ctfs_sweep(setup):
    client, model, project, file_id = setup
    run = _hrtem(client, _potential(client, model))
    ctf = _ctf(client, file_id, sweep=ONE)
    image = client.post(f"/api/plugins/abtem/runs/{run}/images", json={"ctf": ctf}).json()["dataset_id"]
    session = client.app.state.session
    made = session.datasets[image]
    settings = client.get(f"/api/plugins/abtem/projects/{file_id}/ctfs").json()[0]["settings"]
    assert not session.is_stale(made)

    def propagate():
        job = _wait(client, client.post(f"/api/datasets/{ctf}/propagate").json())
        assert job["status"] == "done", job["error"]

    # A sweep over other values makes it out of date; redone, it has the new frames.
    client.put(f"/api/plugins/abtem/ctfs/{ctf}", json={**settings, "sweep": {"defocus": {"start": 0, "stop": 20, "step": 10}}})
    assert session.is_stale(made)
    propagate()
    assert not session.is_stale(made) and made.signal.data.shape == (3, 3, 4)
    assert made.plugin["stack"]["sweep"][0]["values"] == [0, 10, 20] and made.plugin["settings"]["sweep"][0]["values"] == [0, 10, 20]
    np.testing.assert_allclose(made.signal.data[:, 0, 0], [2.501, 2.511, 2.521], rtol=1e-6)  # Cs 10 µm adds 0.001

    # The sweep removed: one image, no stack.
    client.put(f"/api/plugins/abtem/ctfs/{ctf}", json={**settings, "sweep": {}, "defocus": 10})
    assert session.is_stale(made)
    propagate()
    assert made.kind is DatasetKind.IMAGE and "stack" not in made.plugin and "hidden_processes" not in made.plugin
    assert made.signal.data.shape == (3, 4) and made.title == "Image · CTF 300 kV, Δf 10 Å" and made.plugin["settings"]["sweep"] == []
    np.testing.assert_allclose(made.signal.data, 2.511, rtol=1e-6)

    # Swept again: a stack, and saved so.
    client.put(f"/api/plugins/abtem/ctfs/{ctf}", json={**settings, "sweep": TWO})
    propagate()
    assert made.kind is DatasetKind.STACK and made.signal.data.shape == (6, 3, 4) and made.plugin["stack"]["frame"] == "Combination"
    again = Session()
    open_project(again, project / "project.hspy")
    assert again.datasets[image].kind is DatasetKind.STACK and again.datasets[image].plugin["stack"]["frame"] == "Combination"


def test_what_cannot_use_a_sweep_refuses(setup):
    client, model, _, file_id = setup
    potential = _potential(client, model)
    run = _hrtem(client, potential)
    ctf = _ctf(client, file_id, semiangle=20, sweep=ONE)
    stem = client.post(
        f"/api/plugins/abtem/potentials/{potential}/stem", json={"ctf": ctf, "detector": "pixelated", "pixelated": {"max_angle": 100}},
    )
    assert stem.status_code == 422 and stem.json()["detail"] == "CTF 300 kV has a sweep: not yet for a pixelated detector"
    # Nothing was made, and no run is left behind.
    assert len([p for p in (client.app.state.session.file_of(client.app.state.session.datasets[run]).path / "runs").iterdir()]) == 1


@pytest.mark.skipif(not engine.python_path(engine.DEFAULT_ENV).exists(), reason="abTEM isn't installed")
def test_real_abtem_images_match_one_image_per_ctf(tmp_path, monkeypatch):
    monkeypatch.setenv(engine.ENV_VAR, str(engine.DEFAULT_ENV))
    rng = np.random.default_rng(0)
    wave = np.exp(1j * rng.normal(0, 0.3, (24, 20))).astype(np.complex64)
    np.save(tmp_path / "wave.npy", wave)
    s = CtfSettings(
        energy_kv=200, semiangle=20, focal_spread=30,
        sweep={"defocus": {"start": -50, "stop": 0, "step": 50}, "cs_um": {"start": 0, "stop": 20, "step": 20}},
    )
    base = {**worker_request(s), "wave": str(tmp_path / "wave.npy"), "sampling": [0.2, 0.2]}
    service = engine.Service()
    try:
        for coherence in ("envelope", "focal-series"):
            request = {**base, "coherence": coherence}
            out = service.call("images", {**request, "ctfs": [worker_request(c) for c in combinations(s)], "output": str(tmp_path / "images.npy")})
            images = np.load(out["path"])
            assert images.shape == (4, 24, 20) and images.dtype == np.float32 and out["configs"] == 0
            for k, c in enumerate(combinations(s)):
                single = service.call("image", {**request, **worker_request(c)})
                frame = np.frombuffer(base64.b64decode(single["image"]), np.float32).reshape(single["shape"])
                np.testing.assert_allclose(images[k], frame, rtol=1e-5, atol=1e-6)
            assert not np.allclose(images[0], images[3])

            # A wave with planes: [plane × combination] frames, each the image of that plane with that CTF.
            stack = np.stack([wave, wave * np.exp(0.4j), wave[::-1] * 1.1]).astype(np.complex64)
            np.save(tmp_path / "waves.npy", stack)
            out = service.call("images", {
                **request, "wave": str(tmp_path / "waves.npy"), "planes": True,
                "ctfs": [worker_request(c) for c in combinations(s)], "output": str(tmp_path / "images.npy"),
            })
            images = np.load(out["path"])
            assert images.shape == (12, 24, 20)
            for p in range(3):
                np.save(tmp_path / "plane.npy", stack[p])
                for k, c in enumerate(combinations(s)):
                    single = service.call("image", {**request, **worker_request(c), "wave": str(tmp_path / "plane.npy")})
                    frame = np.frombuffer(base64.b64decode(single["image"]), np.float32).reshape(single["shape"])
                    np.testing.assert_allclose(images[p * 4 + k], frame, rtol=1e-5, atol=1e-6)
    finally:
        service.close()
