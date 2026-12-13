"""A thickness range on HRTEM runs (the exit wave kept every n slices), and the images CTFs form of it."""

import importlib.util
import json
import stat
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import si_viewer_abtem.plugin as abtem
from si_viewer import propagation, settings
from si_viewer.app import create_app
from si_viewer.project import open_project, save_project
from si_viewer.session import DatasetKind, Session
from si_viewer_abtem import engine
from si_viewer_abtem.potentials import to_stack
from si_viewer_abtem.runs import exit_planes_of, thickness_axis

from test_projects import STO

# A potential of 6 slices (1 Å each) on a 4 × 3 grid. With exit_planes, the
# k-th plane kept is (1 + 0.1 k) e^{0.2 i k} (the first configuration; the next
# ones are scaled), at the thickness (slice + 1) Å. The exit wave without them
# is 1 + 0.5i everywhere. An image of a wave is |ψ|² × 2 (× 3 for a focal
# series) + defocus / 1000 (the mean of intensities over configurations).
FAKE_WORKER = r"""#!PYTHON
import base64, json, pathlib, sys, time
import numpy as np
if sys.argv[-1] == "ping":
    print(json.dumps({"result": {"abtem": "1.0.11"}}))
    sys.exit()


def image_of(wave, request):
    factor = 3 if request["coherence"] == "focal-series" else 2
    image = np.abs(wave) ** 2 * factor
    image = image.mean(axis=0) if wave.ndim == 3 else image
    return (image + request["defocus"] / 1000).astype(np.float32)


if sys.argv[-1] == "serve":
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        message = json.loads(line)
        request = message["request"]
        if message["command"] == "ctf":
            array = np.zeros((4, 4), np.complex64)
            out = {"image": base64.b64encode(array.tobytes()).decode(), "image_shape": [4, 4], "image_step": [0.1, 0.1]}
        elif message["command"] == "images":
            wave = np.load(request["wave"])
            waves = [wave[..., p, :, :] for p in range(wave.shape[-3])] if request["planes"] else [wave]
            images = np.stack([image_of(w, {**request, **c}) for w in waves for c in request["ctfs"]])
            np.save(request["output"], images)
            out = {"path": request["output"], "shape": list(images.shape), "configs": 0, "mean": float(images.mean())}
        else:
            assert not request.get("planes")
            image = image_of(np.load(request["wave"]), request)
            out = {"image": base64.b64encode(image.tobytes()).decode(), "shape": list(image.shape), "configs": 0, "mean": float(image.mean())}
        print(json.dumps({"result": out}), flush=True)
    sys.exit()
request = json.load(open(sys.argv[-1]))
if sys.argv[-2] == "potential":
    np.save(request["output"], np.ones((6, 4, 3), np.float32))
    print(json.dumps({"result": {"path": request["output"], "shape": [6, 4, 3], "sampling": [0.1, 0.2], "slice_thickness": [1.0] * 6, "abtem": "1.0.11"}}))
    sys.exit()
assert sys.argv[-2] == "hrtem", sys.argv[-2]
folder = pathlib.Path(request["folder"])
(folder / "seen.json").write_text(json.dumps(request))
configs = request.get("phonon_configs") or 0
planes = request["exit_planes"]
if planes:
    one = np.stack([(1 + 0.1 * k) * np.exp(0.2j * k) * np.ones((4, 3)) for k in range(len(planes))]).astype(np.complex64)
    wave = np.stack([one * (c + 1) for c in range(configs)]) if configs else one
    np.save(folder / "exit_waves.npy", wave)
else:
    wave = (1 + 0.5j) * np.ones((4, 3), np.complex64)
    np.save(folder / "exit_wave.npy", wave)
print(json.dumps({"result": {
    "shape": list(wave.shape), "configs": configs, "sampling": [0.1, 0.2], "slices": 6, "exit_intensity": 1.25,
    "thicknesses": [float(p + 1) for p in planes], "abtem": "1.0.11",
}}))
"""


def _wait(client, job):
    jobs = client.app.state.jobs
    t0 = time.time()
    while jobs.jobs[job["id"]].active:
        assert time.time() - t0 < 20
        time.sleep(0.01)
    return client.get(f"/api/jobs/{job['id']}").json()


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


def _potential(client, model, **settings):
    built = _wait(client, client.post(f"/api/plugins/abtem/models/{model}/potential", json=settings).json())
    assert built["status"] == "done", built["error"]
    return built["result"]["dataset_id"]


def _ctf(client, file_id, **settings):
    return client.post(f"/api/plugins/abtem/projects/{file_id}/ctfs", json=settings).json()["dataset_id"]


def _by_id(done):
    return {d["id"]: d for d in done["result"]["file"]["datasets"]}


def _run_of(client, potential, **body):
    """The run an HRTEM job made (the job's result), and the datasets of its file."""
    done = _wait(client, client.post(f"/api/plugins/abtem/potentials/{potential}/hrtem", json=body).json())
    assert done["status"] == "done", done["error"]
    datasets = _by_id(done)
    return datasets[done["result"]["dataset_id"]]["parent_id"], datasets


def _hrtem(client, potential, **body):
    return _run_of(client, potential, **body)[0]


def _children(datasets, parent):
    return {d["plugin"]["label"]: d for d in datasets.values() if d["parent_id"] == parent}


def _axis(client, dataset_id):
    return client.app.state.session.datasets[dataset_id].signal.axes_manager.navigation_axes[0]


def _apply(client, run, ctf, **body):
    r = client.post(f"/api/plugins/abtem/runs/{run}/images", json={"ctf": ctf, **body})
    assert r.status_code == 200, r.text
    return r.json()["dataset_id"]


def test_planes_and_axis():
    assert exit_planes_of(6, 1) == [0, 1, 2, 3, 4, 5]
    assert exit_planes_of(6, 2) == [1, 3, 5]
    # Only the multiples of the step: even spacing, so the last slice may be left out.
    assert exit_planes_of(7, 3) == [2, 5]
    assert thickness_axis([]) == []
    assert thickness_axis([2.0, 4.0000001]) == [{"param": "thickness", "name": "t", "units": "Å", "values": [2.0, 4.0]}]


def test_the_worker_has_no_series_commands():
    spec = importlib.util.spec_from_file_location("abtem_worker_main_for_test", Path(engine.WORKER))
    main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main)
    assert "thickness_series" not in main.COMMANDS and "defocus_series" not in main.SERVED
    assert not Path(engine.WORKER).with_name("series.py").exists()


def test_the_series_routes_are_gone(setup):
    client, model, _, file_id = setup
    potential = _potential(client, model)
    run = _hrtem(client, potential)
    body = {"ctf": _ctf(client, file_id), "start": 0, "stop": 20, "step": 10}
    assert client.post(f"/api/plugins/abtem/potentials/{potential}/thickness-series", json={}).status_code in (404, 405)
    assert client.post(f"/api/plugins/abtem/runs/{run}/defocus-series", json=body).status_code in (404, 405)


@pytest.mark.parametrize("bad", [
    {"thickness_step": 0}, {"thickness_step": 1.5}, {"thickness_step": 4}, {"thickness_step": 7},
    {"thickness_slices": []}, {"thickness_slices": [3]}, {"thickness_slices": [3, 3]}, {"thickness_slices": [0, 3]},
    {"thickness_slices": [2, 7]}, {"thickness_slices": [1.5, 3]}, {"thickness_step": 2, "thickness_slices": [1, 3]},
])
def test_bad_thickness_steps(setup, bad):
    client, model, project, _ = setup
    potential = _potential(client, model)
    r = client.post(f"/api/plugins/abtem/potentials/{potential}/hrtem", json=bad)
    assert r.status_code == 422
    assert list((project / "runs").iterdir()) == []


def test_a_thickness_range_keeps_the_exit_waves(setup):
    client, model, project, _ = setup
    potential = _potential(client, model)
    run, datasets = _run_of(client, potential, thickness_step=2)
    settings = datasets[run]["plugin"]["settings"]
    assert settings["thickness_step"] == 2 and settings["gpts"] == [4, 3] and settings["slices"] == 6
    assert settings["sweep"] == [{"param": "thickness", "name": "t", "units": "Å", "values": [2.0, 4.0, 6.0]}]
    children = _children(datasets, run)
    assert set(children) == {"Amplitude", "Phase"}
    session = client.app.state.session
    amplitude, phase = (session.datasets[children[k]["id"]] for k in ("Amplitude", "Phase"))
    assert amplitude.kind is DatasetKind.STACK and amplitude.signal.data.shape == (3, 3, 4)  # [plane, y, x]
    np.testing.assert_allclose(amplitude.signal.data[:, 0, 0], [1, 1.1, 1.2], rtol=1e-5)
    np.testing.assert_allclose(phase.signal.data[:, 0, 0], [0, 0.2, 0.4], atol=1e-5)
    axis = _axis(client, amplitude.id)
    assert (axis.name, axis.units, axis.scale, axis.offset) == ("t", "Å", 2.0, 2.0)
    stack = amplitude.plugin["stack"]
    assert (stack["frame"], stack["start"], stack["planes"], stack["projections"]) == ("t", "last", True, False)
    assert stack["sweep"] == settings["sweep"] and {"align", "rebin"} <= set(amplitude.plugin["hidden_processes"])

    folder = project / settings["run"]
    assert {p.name for p in folder.iterdir()} == {"exit_waves.npy", "manifest.json", "settings.json", "seen.json"}
    assert json.loads((folder / "seen.json").read_text())["exit_planes"] == [1, 3, 5]
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["outputs"] == {"exit_waves": "exit_waves.npy"} and manifest["axes"]["order"] == ["plane", "x", "y"]
    assert manifest["axes"]["thicknesses"] == [2.0, 4.0, 6.0]
    assert np.load(folder / "exit_waves.npy").shape == (3, 4, 3)

    again = Session()
    open_project(again, project / "project.hspy")
    kept = again.datasets[amplitude.id]
    assert kept.kind is DatasetKind.STACK and kept.plugin["stack"]["start"] == "last"
    assert kept.signal.axes_manager.navigation_axes[0].name == "t"


def test_chosen_thicknesses_keep_those_exit_waves(setup):
    client, model, project, _ = setup
    potential = _potential(client, model)
    run, datasets = _run_of(client, potential, thickness_slices=[6, 1, 3])
    settings = datasets[run]["plugin"]["settings"]
    assert settings["thickness_slices"] == [1, 3, 6] and settings["thickness_step"] is None
    assert len(settings["sweep"][0]["values"]) == 3
    assert json.loads((project / settings["run"] / "seen.json").read_text())["exit_planes"] == [0, 2, 5]


def test_without_a_thickness_step_nothing_changes(setup):
    client, model, project, _ = setup
    potential = _potential(client, model)
    run, datasets = _run_of(client, potential)
    settings = datasets[run]["plugin"]["settings"]
    assert settings["thickness_step"] is None and settings["sweep"] == []
    assert all(d["kind"] == "image" for d in _children(datasets, run).values())
    folder = project / settings["run"]
    assert {p.name for p in folder.iterdir()} == {"exit_wave.npy", "manifest.json", "settings.json", "seen.json"}
    assert json.loads((folder / "seen.json").read_text())["exit_planes"] == []
    assert json.loads((folder / "manifest.json").read_text())["axes"]["order"] == ["x", "y"]


def test_apply_ctf_on_a_thickness_range_is_a_stack_through_thickness(setup):
    client, model, project, file_id = setup
    run = _hrtem(client, _potential(client, model), thickness_step=2)
    ctf = _ctf(client, file_id, defocus=30)
    image = _apply(client, run, ctf)
    session = client.app.state.session
    made = session.datasets[image]
    assert made.kind is DatasetKind.STACK and made.title == "Image · CTF 300 kV, Δf 30 Å, t 2 to 6 Å"
    np.testing.assert_allclose(made.signal.data[:, 0, 0], [2 * (1 + 0.1 * k) ** 2 + 0.03 for k in range(3)], rtol=1e-5)
    axis = made.signal.axes_manager.navigation_axes[0]
    assert (axis.name, axis.units, axis.scale, axis.offset) == ("t", "Å", 2.0, 2.0)
    stack = made.plugin["stack"]
    assert (stack["frame"], stack["start"]) == ("t", "last") and stack["sweep"][0]["values"] == [2.0, 4.0, 6.0]
    assert made.plugin["settings"]["sweep"] == stack["sweep"] and made.plugin["settings"]["ctf"] == ctf

    again = Session()
    open_project(again, project / "project.hspy")
    np.testing.assert_allclose(again.datasets[image].signal.data, made.signal.data)


def test_a_thickness_range_and_a_swept_ctf_make_a_t_by_defocus_stack(setup):
    client, model, _, file_id = setup
    run = _hrtem(client, _potential(client, model), thickness_step=2)
    ctf = _ctf(client, file_id, sweep={"defocus": {"start": -20, "stop": 20, "step": 20}})
    session = client.app.state.session
    made = session.datasets[_apply(client, run, ctf)]
    assert made.title == "Image · CTF 300 kV, t 2 to 6 Å × Δf -20 to 20 Å"
    stack = made.plugin["stack"]
    assert stack["frame"] == "Combination" and [a["param"] for a in stack["sweep"]] == ["thickness", "defocus"]
    assert made.signal.data.shape == (9, 3, 4)
    # C order, the last axis fastest: frame (t_i, Δf_j) is the plane i's image with defocus j.
    expected = [2 * (1 + 0.1 * i) ** 2 + d / 1000 for i in range(3) for d in (-20, 0, 20)]
    np.testing.assert_allclose(made.signal.data[:, 0, 0], expected, rtol=1e-5, atol=1e-6)
    axis = made.signal.axes_manager.navigation_axes[0]
    assert (axis.name, axis.scale, axis.offset) == ("Combination", 1.0, 0.0)


def test_a_run_made_with_a_ctf_and_a_thickness_range_adds_the_stack(setup):
    client, model, _, file_id = setup
    ctf = _ctf(client, file_id, focal_spread=20)
    run, datasets = _run_of(client, _potential(client, model), ctf=ctf, thickness_step=3, coherence="focal-series")
    image = _children(datasets, run)["Image"]
    assert image["kind"] == "stack" and image["title"] == "Image · CTF 300 kV, Δf 54.3 Å, t 3 to 6 Å, focal series"
    data = client.app.state.session.datasets[image["id"]].signal.data
    np.testing.assert_allclose(data[:, 0, 0], [3 * (1 + 0.1 * k) ** 2 + 0.0543 for k in range(2)], rtol=1e-5)


def test_frozen_phonons_show_the_first_configuration_and_average_intensities(setup):
    client, model, project, file_id = setup
    run, datasets = _run_of(client, _potential(client, model, phonon_configs=2), thickness_step=2)
    children = _children(datasets, run)
    assert children["Amplitude"]["title"].endswith("(config 1)")
    session = client.app.state.session
    np.testing.assert_allclose(session.datasets[children["Amplitude"]["id"]].signal.data[:, 0, 0], [1, 1.1, 1.2], rtol=1e-5)
    folder = project / datasets[run]["plugin"]["settings"]["run"]
    assert np.load(folder / "exit_waves.npy").shape == (2, 3, 4, 3)
    assert json.loads((folder / "manifest.json").read_text())["axes"]["order"] == ["config", "plane", "x", "y"]
    image = session.datasets[_apply(client, run, _ctf(client, file_id, defocus=0))]
    # (1² + 2²) / 2 = 2.5, × 2.
    np.testing.assert_allclose(image.signal.data[:, 0, 0], [5 * (1 + 0.1 * k) ** 2 for k in range(3)], rtol=1e-5)
    assert image.title.endswith("t 2 to 6 Å")


def test_too_many_images_are_refused(setup, monkeypatch):
    client, model, _, file_id = setup
    run = _hrtem(client, _potential(client, model), thickness_step=2)
    ctf = _ctf(client, file_id, sweep={"defocus": {"start": -20, "stop": 20, "step": 20}})
    monkeypatch.setattr(settings, "simulation_bytes", lambda: 4 * 3 * 4 * 8)  # 9 images of 4 × 3 pixels are more
    r = client.post(f"/api/plugins/abtem/runs/{run}/images", json={"ctf": ctf})
    assert r.status_code == 422 and "4 × 3 × 9 images" in r.json()["detail"]


def test_editing_a_ctf_puts_its_images_out_of_date_and_propagating_redoes_them(setup):
    client, model, project, file_id = setup
    potential = _potential(client, model)
    plain = _hrtem(client, potential)
    ranged = _hrtem(client, potential, thickness_step=2)
    ctf = _ctf(client, file_id, defocus=-20)
    image, stack = _apply(client, plain, ctf), _apply(client, ranged, ctf)
    session = client.app.state.session
    made = [session.datasets[image], session.datasets[stack]]
    settings = client.get(f"/api/plugins/abtem/projects/{file_id}/ctfs").json()[0]["settings"]
    # Redrawn with the same settings: nothing changes.
    assert client.put(f"/api/plugins/abtem/ctfs/{ctf}", json=settings).status_code == 200
    assert not any(session.is_stale(d) for d in made)

    assert client.put(f"/api/plugins/abtem/ctfs/{ctf}", json={**settings, "defocus": 50}).status_code == 200
    assert all(session.is_stale(d) for d in made)
    steps = client.get(f"/api/datasets/{ctf}/propagation").json()["steps"]
    assert {s["id"]: s["process"] for s in steps} == {image: "HRTEM image", stack: "HRTEM image"}
    assert all(s["reason"] is None for s in steps)
    job = _wait(client, client.post(f"/api/datasets/{ctf}/propagate").json())
    assert job["status"] == "done", job["error"]
    assert not any(session.is_stale(d) for d in made)
    assert made[0].title == "Image · CTF 300 kV, Δf 50 Å"
    assert made[1].title == "Image · CTF 300 kV, Δf 50 Å, t 2 to 6 Å" and made[1].signal.data.shape == (3, 3, 4)
    np.testing.assert_allclose(made[1].signal.data[:, 0, 0], [2 * (1 + 0.1 * k) ** 2 + 0.05 for k in range(3)], rtol=1e-5)
    assert made[1].plugin["stack"]["start"] == "last"
    again = Session()
    open_project(again, project / "project.hspy")
    assert again.datasets[stack].plugin["settings"]["ctf_settings"]["defocus"] == 50

    # The CTF now sweeps: the run's thickness axis stays first.
    client.put(f"/api/plugins/abtem/ctfs/{ctf}", json={**settings, "defocus": 50, "sweep": {"cs_um": {"start": 5, "stop": 10, "step": 5}}})
    job = _wait(client, client.post(f"/api/datasets/{ctf}/propagate").json())
    assert job["status"] == "done", job["error"]
    assert made[1].signal.data.shape == (6, 3, 4) and [a["param"] for a in made[1].plugin["stack"]["sweep"]] == ["thickness", "cs_um"]

    # A CTF for another energy can't form them again: listed with why, left out of date.
    client.put(f"/api/plugins/abtem/ctfs/{ctf}", json={**settings, "energy_kv": 80})
    steps = client.get(f"/api/datasets/{ctf}/propagation").json()["steps"]
    assert len(steps) == 2 and all("80 kV" in s["reason"] for s in steps)


def test_projects_saved_with_the_series_still_open_as_plain_objects(setup, tmp_path):
    client, model, project, file_id = setup
    potential = _potential(client, model)
    run = _hrtem(client, potential)
    ctf = _ctf(client, file_id)
    session = client.app.state.session
    entry = session.file_of(session.datasets[potential])
    # What the removed Thickness series and Defocus series saved.
    series = session.add_plugin_item(
        entry, "abtem", "series", "Thickness series", "Thickness series 300 kV", {"result": "thickness-series", "run": "runs/x", "planes": 3}, "3 planes",
        parent=session.datasets[potential],
    )
    amplitude = session.add_plugin_dataset(
        series, to_stack(np.ones((3, 4, 3)), [0.1, 0.2], 2.0, "Exit wave amplitude", "Amplitude"), "abtem", "Exit wave amplitude",
        {"result": "thickness-series-amplitude", "run": series.id}, "Amplitude",
        {"frame": "Thickness", "frames": "thicknesses", "sum": "Sum", "start": "last", "planes": True}, ["align", "rebin"],
    )
    defocus = session.add_plugin_dataset(
        session.datasets[run], to_stack(np.ones((3, 4, 3)), [0.1, 0.2], 20.0, "Defocus series", "Intensity"), "abtem", "Defocus series",
        {"result": "hrtem-defocus-series", "run": run, "ctf": ctf, "ctf_settings": {"defocus": -20}, "start": -100, "stop": -60, "step": 20},
        "Defocus series", {"frame": "Defocus", "frames": "defoci", "sum": "Sum", "planes": True}, ["align", "rebin"],
    )
    save_project(session, project / "project.hspy", {}, "link", [entry.id])

    other = TestClient(create_app(Session(), plugins=[abtem]))
    opened = other.app.state.session
    open_project(opened, project / "project.hspy")
    assert opened.datasets[series.id].kind is DatasetKind.ITEM and opened.datasets[amplitude.id].kind is DatasetKind.STACK
    old = opened.datasets[defocus.id]
    assert old.kind is DatasetKind.STACK and old.signal.data.shape == (3, 3, 4)
    # Plain stacks: no process redoes them, and editing the CTF leaves them as they are.
    assert propagation.process_of(old) is None and propagation.process_of(opened.datasets[amplitude.id]) is None
    settings = other.get(f"/api/plugins/abtem/projects/{file_id}/ctfs").json()[0]["settings"]
    assert other.put(f"/api/plugins/abtem/ctfs/{ctf}", json={**settings, "defocus": 50}).status_code == 200
    assert not opened.is_stale(old)
    assert other.get(f"/api/datasets/{ctf}/propagation").json()["steps"] == []


@pytest.mark.skipif(not engine.python_path(engine.DEFAULT_ENV).exists(), reason="abTEM isn't installed")
def test_real_abtem_keeps_the_exit_wave_at_the_planes(tmp_path):
    import subprocess

    import ase.io
    from ase.build import bulk

    atoms = bulk("Si", cubic=True)
    ase.io.write(tmp_path / "model.extxyz", atoms, format="extxyz")

    def hrtem(planes, configs=0):
        folder = tmp_path / f"run{len(planes)}{configs}"
        folder.mkdir()
        request = {
            "gpts": [28, 28], "slice_thickness": 1.0, "parametrization": "lobato", "projection": "infinite",
            "phonon_configs": configs, "phonon_sigma": 0.1, "phonon_seed": 0,
            "model": str(tmp_path / "model.extxyz"), "folder": str(folder), "energy": 200e3, "exit_planes": planes, "workers": 2,
        }
        (folder / "request.json").write_text(json.dumps(request))
        out = subprocess.run(
            [str(engine.python_path(engine.DEFAULT_ENV)), "-I", str(engine.WORKER), "hrtem", str(folder / "request.json")],
            capture_output=True, text=True, check=True,
        )
        result = json.loads(out.stdout.strip().splitlines()[-1])["result"]
        return result, np.load(folder / ("exit_waves.npy" if planes else "exit_wave.npy"))

    plain, wave = hrtem([])
    assert plain["thicknesses"] == [] and wave.shape == (28, 28) and plain["slices"] == 6
    kept, waves = hrtem([2, 5])
    assert waves.shape == (2, 28, 28) and kept["shape"] == [2, 28, 28]
    # The last plane is the exit wave; the planes are at (slice + 1) slice thicknesses.
    np.testing.assert_allclose(waves[-1], wave, rtol=1e-4, atol=1e-5)
    assert kept["thicknesses"][-1] == pytest.approx(atoms.cell[2, 2]) and kept["thicknesses"][0] == pytest.approx(atoms.cell[2, 2] / 2)
    assert kept["exit_intensity"] == pytest.approx(plain["exit_intensity"], rel=1e-4)
    # Frozen phonons keep a wave per configuration and plane.
    phonons, many = hrtem([2, 5], configs=2)
    assert many.shape == (2, 2, 28, 28) and phonons["configs"] == 2
