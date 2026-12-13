"""Diffraction: SAED of an HRTEM run's exit wave, CBED runs and the PACBED of 4D-STEM data
(the abTEM worker stood in for, but for the last test)."""

import base64
import json
import stat
import subprocess
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

import si_viewer_abtem.plugin as abtem
from si_viewer.app import create_app
from si_viewer.project import open_project
from si_viewer.session import DatasetKind, Session
from si_viewer_abtem import engine
from si_viewer_abtem.diffraction import default_angle
from si_viewer_abtem.stem import patterns_signal

from test_projects import STO
from test_thickness import _by_id, _ctf, _hrtem, _potential, _run_of, _wait

LIMIT = default_angle(300, 0.05)  # the potentials' sampling, 0.05 Å, at 300 kV (rounded down)

# A potential of 6 slices (1 Å) on a 4 × 3 grid of 0.1 × 0.2 Å pixels. Exit
# waves as test_thickness's. Patterns are 5 × 7 [kx, ky], at 0.05 × 0.04 1/Å and
# 1.0 × 0.8 mrad per pixel, and hold 10 kx + ky + 100 × (the mean intensity of
# the wave, over configurations) (the centre masked with ``block_direct``); a CBED
# pattern 10 kx + ky + 1000 × the plane's number. Requests are kept in ``seen.json``.
FAKE_WORKER = r"""#!PYTHON
import base64, json, pathlib, sys
import numpy as np
SEEN = pathlib.Path(sys.argv[0]).with_name("seen.json")
KX, KY = 5, 7
BASE = (10 * np.arange(KX)[:, None] + np.arange(KY)[None, :]).astype(np.float32)
if sys.argv[-1] == "ping":
    print(json.dumps({"result": {"abtem": "1.0.11"}}))
    sys.exit()
if sys.argv[-1] == "serve":
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        message = json.loads(line)
        request = message["request"]
        if message["command"] == "ctf":
            array = np.zeros((4, 4), np.complex64)
            out = {"image": base64.b64encode(array.tobytes()).decode(), "image_shape": [4, 4], "image_step": [0.1, 0.1]}
        else:
            assert message["command"] == "diffraction"
            SEEN.write_text(json.dumps(request))
            wave = np.load(request["wave"])
            frames = [wave[..., p, :, :] for p in range(wave.shape[-3])] if request["planes"] else [wave]
            configs = frames[0].shape[0] if frames[0].ndim == 3 else 0
            patterns = []
            for w in frames:
                pattern = BASE + 100 * np.float32((np.abs(w) ** 2).mean())
                if request["block_direct"]:
                    pattern[KX // 2, KY // 2] = 0
                patterns.append(pattern)
            result = np.stack(patterns) if request["planes"] else patterns[0]
            np.save(request["output"], result)
            out = {"path": request["output"], "shape": list(result.shape), "k_sampling": [0.05, 0.04], "angular_sampling": [1.0, 0.8], "configs": configs}
        print(json.dumps({"result": out}), flush=True)
    sys.exit()
request = json.load(open(sys.argv[-1]))
if sys.argv[-2] == "potential":
    np.save(request["output"], np.ones((6, 4, 3), np.float32))
    print(json.dumps({"result": {"path": request["output"], "shape": [6, 4, 3], "sampling": [0.1, 0.2], "slice_thickness": [1.0] * 6, "abtem": "1.0.11"}}))
    sys.exit()
folder = pathlib.Path(request["folder"])
SEEN.write_text(json.dumps(request))
planes = request.get("exit_planes") or []
if sys.argv[-2] == "cbed":
    tx, ty = request["tile"]
    array = np.stack([BASE + 1000 * k for k in range(len(planes))]) if planes else BASE
    count = len(request["positions"])
    if count > 1:  # [position, plane, kx, ky], 10000 × the position's number added
        array = np.stack([array + 10000 * n for n in range(count)])
    np.save(folder / "patterns.npy", array)
    print(json.dumps({"result": {
        "shape": list(array.shape), "configs": request.get("phonon_configs") or 0, "k_sampling": [0.05, 0.04], "angular_sampling": [1.0, 0.8],
        "gpts": [4 * tx, 3 * ty], "extent": [0.4 * tx, 0.6 * ty], "slices": 6, "thicknesses": [float(p + 1) for p in planes], "abtem": "1.0.11",
    }}))
    sys.exit()
if request.get("detector") == "pixelated":
    # [x, y, kx, ky] holding 1000x + 100y + 10kx + ky.
    x, y, kx, ky = np.meshgrid(np.arange(3), np.arange(2), np.arange(KX), np.arange(KY), indexing="ij")
    np.save(folder / "patterns.npy", (1000 * x + 100 * y + 10 * kx + ky).astype(np.float32))
    print(json.dumps({"result": {
        "shape": [3, 2, KX, KY], "scan_sampling": [0.2, 0.3], "scan_extent": [0.6, 0.6], "k_sampling": [0.05, 0.05],
        "angular_sampling": [1.0, 1.0], "raw_k_sampling": [0.05, 0.05], "uniform": False, "positions": 6, "gpts": [4, 3], "abtem": "1.0.11",
    }}))
    sys.exit()
assert sys.argv[-2] == "hrtem", sys.argv[-2]
configs = request.get("phonon_configs") or 0
if planes:
    one = np.stack([(1 + 0.1 * k) * np.exp(0.2j * k) * np.ones((4, 3)) for k in range(len(planes))]).astype(np.complex64)
    wave = np.stack([one * np.sqrt(c + 1) for c in range(configs)]) if configs else one
    np.save(folder / "exit_waves.npy", wave)
else:
    wave = (1 + 0.5j) * np.ones((4, 3), np.complex64)
    if configs:
        wave = np.stack([wave * np.sqrt(c + 1) for c in range(configs)]).astype(np.complex64)
    np.save(folder / "exit_wave.npy", wave)
print(json.dumps({"result": {
    "shape": list(wave.shape), "configs": configs, "sampling": [0.1, 0.2], "slices": 6, "exit_intensity": 1.25,
    "thicknesses": [float(p + 1) for p in planes], "abtem": "1.0.11",
}}))
"""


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
    return client, model, tmp_path / "project", file["id"], python.with_name("seen.json")


def _saed(client, run, **body):
    return client.post(f"/api/plugins/abtem/runs/{run}/diffraction", json=body)


def _made(client, r):
    assert r.status_code == 200, r.text
    return next(d for d in r.json()["file"]["datasets"] if d["id"] == r.json()["dataset_id"])


def test_saed_of_an_exit_wave_is_a_pattern_image(setup):
    client, model, project, _, seen = setup
    run = _hrtem(client, _potential(client, model))
    shown = _made(client, _saed(client, run))
    assert shown["parent_id"] == run and shown["plugin"]["label"] == "SAED" and shown["kind"] == "image"
    assert shown["plugin"]["log"] is True  # opens on log10 (its spots span decades)
    assert shown["title"] == f"SAED 0–{LIMIT:g} mrad, 1 mrad/px"
    request = json.loads(seen.read_text())
    assert request["max_angle"] == LIMIT and request["block_direct"] is False and request["planes"] is False
    assert request["energy"] == 300e3 and request["sampling"] == [0.1, 0.2] and request["wave"].endswith("exit_wave.npy")

    # As 4D-STEM patterns: kx to the right, ky up (rows from the top), 1/Å from the beam.
    session = client.app.state.session
    signal = session.datasets[shown["id"]].signal
    base = 10 * np.arange(5)[:, None] + np.arange(7)[None, :]
    expected = np.flipud(base.T).astype(np.float32) + 125
    np.testing.assert_allclose(signal.data, expected)
    kx, ky = signal.axes_manager.signal_axes
    assert (kx.name, ky.name, kx.units) == ("kx", "ky", "1/Å") and (kx.scale, ky.scale) == (0.05, 0.04)
    assert kx.offset == pytest.approx(-2 * 0.05) and ky.offset == pytest.approx(-3 * 0.04)
    assert signal.metadata.Acquisition_instrument.TEM.beam_energy == 300
    # The same calibration as the pixelated detector's patterns.
    reference = patterns_signal(np.zeros((1, 1, 5, 7)), [1, 1], [0.05, 0.04], 300, 20)
    for a, b in zip(signal.axes_manager.signal_axes, reference.axes_manager.signal_axes):
        assert (a.name, a.units, a.scale, a.offset, a.size) == (b.name, b.units, b.scale, b.offset, b.size)
    # Saved with the project.
    again = Session()
    open_project(again, project / "project.hspy")
    assert again.datasets[shown["id"]].kind is DatasetKind.IMAGE
    np.testing.assert_allclose(again.datasets[shown["id"]].signal.data, expected)


def test_saed_options_are_passed_and_the_largest_angle_validated(setup):
    client, model, _, _, seen = setup
    run = _hrtem(client, _potential(client, model))
    shown = _made(client, _saed(client, run, max_angle=60, block_direct=True))
    assert shown["title"] == "SAED 0–60 mrad, 1 mrad/px, direct beam blocked"
    request = json.loads(seen.read_text())
    assert request["max_angle"] == 60 and request["block_direct"] is True
    data = client.app.state.session.datasets[shown["id"]].signal.data
    assert data[3, 2] == 0  # the centre (kx index 2, ky index 3 from the bottom: row 7 - 1 - 3)
    for bad in ({"max_angle": 200}, {"max_angle": 0}, {"max_angle": -5}):
        assert _saed(client, run, **bad).status_code == 422
    assert f"{LIMIT:g} mrad" in _saed(client, run, max_angle=200).json()["detail"]
    assert _saed(client, run, max_angle=LIMIT).status_code == 200


def test_saed_needs_an_hrtem_run_and_abtem(setup, tmp_path, monkeypatch):
    client, model, _, _, _ = setup
    potential = _potential(client, model)
    run = _hrtem(client, potential)
    assert _saed(client, potential).status_code == 404
    monkeypatch.setenv(engine.ENV_VAR, str(tmp_path / "none"))
    assert _saed(client, run).status_code == 409


def test_saed_of_a_thickness_range_is_a_stack_along_t(setup):
    client, model, project, _, seen = setup
    run, datasets = _run_of(client, _potential(client, model), thickness_step=2)
    shown = _made(client, _saed(client, run))
    assert shown["kind"] == "stack" and shown["plugin"]["label"] == "SAED"
    assert json.loads(seen.read_text())["planes"] is True
    stack = shown["plugin"]["stack"]
    assert stack["frame"] == "t" and stack["start"] == "last" and stack["sweep"][0]["values"] == [2.0, 4.0, 6.0]
    signal = client.app.state.session.datasets[shown["id"]].signal
    assert signal.data.shape == (3, 7, 5)
    t = signal.axes_manager.navigation_axes[0]
    assert (t.name, t.units, t.scale, t.offset) == ("t", "Å", 2.0, 2.0)
    # Each plane's own wave: 100 × (1 + 0.1 k)² on top of the pattern.
    for k in range(3):
        assert signal.data[k, 6, 0] == pytest.approx(100 * (1 + 0.1 * k) ** 2)
    again = Session()
    open_project(again, project / "project.hspy")
    assert again.datasets[shown["id"]].kind is DatasetKind.STACK and again.datasets[shown["id"]].plugin["stack"]["start"] == "last"


def test_saed_averages_the_phonon_configurations(setup):
    client, model, _, _, seen = setup
    potential = _potential(client, model, phonon_configs=3)
    run = _hrtem(client, potential)
    shown = _made(client, _saed(client, run))
    assert shown["title"].endswith(", 3 phonon configs") and shown["plugin"]["settings"]["configs"] == 3
    # The worker was given every configuration's wave: [config, x, y].
    assert np.load(json.loads(seen.read_text())["wave"]).shape == (3, 4, 3)
    # The mean of |ψ|² = 1.25 × (1, 2, 3).
    assert client.app.state.session.datasets[shown["id"]].signal.data[6, 0] == pytest.approx(100 * 2.5)


def _cbed(client, potential, ctf, **body):
    return client.post(f"/api/plugins/abtem/potentials/{potential}/cbed", json={"ctf": ctf, **body})


def test_a_cbed_run_makes_a_pattern(setup):
    client, model, project, file_id, seen = setup
    potential = _potential(client, model)
    ctf = _ctf(client, file_id, energy_kv=200, defocus=30, cs_um=2, semiangle=20)
    job = _cbed(client, potential, ctf)
    assert job.status_code == 200, job.text
    assert client.get(f"/api/plugins/abtem/potentials/{potential}/cbed").json()["job"]["id"] == job.json()["id"]
    done = _wait(client, job.json())
    assert done["status"] == "done", done["error"]
    datasets = _by_id(done)
    # One object: the pattern, under the potential, holding the run's settings.
    shown = run = datasets[done["result"]["dataset_id"]]
    assert shown["parent_id"] == potential and not any(d["parent_id"] == shown["id"] for d in datasets.values())
    assert shown["plugin"]["log"] is True and shown["plugin"].get("item") is None
    assert shown["plugin"]["label"] == "CBED" and shown["kind"] == "image"
    assert shown["title"] == f"CBED 200 kV, 20 mrad, Δf 30 Å · 0–{default_angle(200, 0.05):g} mrad"
    assert client.get(f"/api/plugins/abtem/potentials/{potential}/cbed").json()["job"] is None

    request = json.loads(seen.read_text())
    assert len(request["gpts"]) == 2  # the potential's own grid: the worker needs it
    assert request["energy"] == 200e3 and request["semiangle"] == 20 and request["defocus"] == 30 and request["cs"] == 2e4
    assert request["tile"] == [1, 1] and request["exit_planes"] == [] and request["max_angle"] == default_angle(200, 0.05)
    assert request["positions"] == [pytest.approx([0.2, 0.3])]  # the cell's centre
    s = run["plugin"]["settings"]
    assert s["result"] == "cbed" and s["energy_kv"] == 200 and s["position"] == pytest.approx([0.2, 0.3]) and s["sweep"] == []
    assert s["ctf"] == ctf and s["pattern_shape"] == [5, 7] and s["k_sampling"] == [0.05, 0.04] and s["angular_sampling"] == [1.0, 0.8]

    folder = project / s["run"]
    assert sorted(p.name for p in folder.iterdir()) == ["manifest.json", "patterns.npy", "settings.json"]
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["mode"] == "cbed" and manifest["axes"]["order"] == ["kx", "ky"] and manifest["outputs"] == {"patterns": "patterns.npy"}

    session = client.app.state.session
    signal = session.datasets[shown["id"]].signal
    base = 10 * np.arange(5)[:, None] + np.arange(7)[None, :]
    np.testing.assert_allclose(signal.data, np.flipud(base.T))
    tem = signal.metadata.Acquisition_instrument.TEM
    assert tem.beam_energy == 200 and tem.convergence_angle == 20
    # Another run is refused while none is going; the run survives reopening the project.
    again = Session()
    open_project(again, project / "project.hspy")
    assert again.datasets[run["id"]].plugin["settings"]["result"] == "cbed" and again.datasets[shown["id"]].kind is DatasetKind.IMAGE
    # An HRTEM run is not a CBED run, nor the other way round.
    assert _saed(client, run["id"]).status_code == 404


def test_a_cbed_thickness_range_is_a_stack(setup):
    client, model, _, file_id, seen = setup
    potential = _potential(client, model)
    ctf = _ctf(client, file_id, semiangle=20)
    done = _wait(client, _cbed(client, potential, ctf, thickness_step=2, position=[0.1, 0.5], tile=[2, 1], max_angle=50).json())
    assert done["status"] == "done", done["error"]
    shown = _by_id(done)[done["result"]["dataset_id"]]
    request = json.loads(seen.read_text())
    assert request["exit_planes"] == [1, 3, 5] and request["positions"] == [[0.1, 0.5]] and request["tile"] == [2, 1] and request["max_angle"] == 50
    assert shown["kind"] == "stack" and shown["plugin"]["stack"]["start"] == "last" and shown["plugin"]["stack"]["frame"] == "t"
    signal = client.app.state.session.datasets[shown["id"]].signal
    assert signal.data.shape == (3, 7, 5) and signal.data[2, 6, 0] == 2000
    assert shown["plugin"]["settings"]["sweep"][0]["values"] == [2.0, 4.0, 6.0] and shown["plugin"]["settings"]["gpts"] == [8, 3]


def test_cbed_along_a_line_is_a_stack_over_position_and_thickness(setup):
    client, model, _, file_id, seen = setup
    potential = _potential(client, model)
    ctf = _ctf(client, file_id, semiangle=20)
    line = {"start": [0.1, 0.1], "end": [0.7, 0.1], "step": 0.2}
    done = _wait(client, _cbed(client, potential, ctf, thickness_step=2, line=line, tile=[2, 1]).json())
    assert done["status"] == "done", done["error"]
    shown = _by_id(done)[done["result"]["dataset_id"]]
    request = json.loads(seen.read_text())
    # The start, then every 0.2 Å: the end too (0.6 Å is three steps).
    assert request["positions"] == [pytest.approx([x, 0.1]) for x in (0.1, 0.3, 0.5, 0.7)]
    s = shown["plugin"]["settings"]
    assert s["position"] is None and s["line"] == line
    assert [a["name"] for a in s["sweep"]] == ["s", "t"] and s["sweep"][0]["values"] == pytest.approx([0, 0.2, 0.4, 0.6])
    signal = client.app.state.session.datasets[shown["id"]].signal
    # Frames in C order [position, thickness]: position 1, plane 2 is frame 5.
    assert signal.data.shape == (12, 7, 5) and signal.data[5, 6, 0] == 12000


@pytest.mark.parametrize("bad", [
    {"thickness_step": 0}, {"thickness_step": 4}, {"max_angle": 0}, {"max_angle": 500}, {"tile": [0, 1]}, {"tile": [65, 1]},
    {"position": [0.5, 0.1]}, {"position": [-0.1, 0.1]}, {"position": [0.1]}, {"ctf": "nope"},
    {"line": {"start": [0.1, 0.1], "end": [0.15, 0.1], "step": 0.2}},  # shorter than a step
    {"line": {"start": [0.0, 0.0], "end": [0.4, 0.6], "step": 0.001}},  # too many positions
    {"line": {"start": [0.1, 0.1], "end": [0.1, 0.9], "step": 0.2}},  # leaves the cell
    {"line": {"start": [0.1, 0.1], "end": [0.3, 0.1], "step": 0}},
])
def test_bad_cbed_settings(setup, bad):
    client, model, project, file_id, _ = setup
    potential = _potential(client, model)
    body = {"ctf": _ctf(client, file_id, semiangle=20), **bad}
    r = client.post(f"/api/plugins/abtem/potentials/{potential}/cbed", json=body)
    assert r.status_code in (404, 422)
    assert list((project / "runs").iterdir()) == []


def test_a_cbed_probe_needs_a_plain_ctf_with_an_aperture_the_sampling_holds(setup):
    client, model, project, file_id, _ = setup
    potential = _potential(client, model)
    swept = _ctf(client, file_id, semiangle=20, sweep={"defocus": {"start": 0, "stop": 20, "step": 10}})
    r = _cbed(client, potential, swept)
    assert r.status_code == 422 and r.json()["detail"] == "CTF 300 kV has a sweep: not yet for CBED"
    r = _cbed(client, potential, _ctf(client, file_id))
    assert r.status_code == 422 and "no aperture" in r.json()["detail"]
    r = _cbed(client, potential, _ctf(client, file_id, semiangle=200))
    assert r.status_code == 422 and "131 mrad" in r.json()["detail"]
    assert _cbed(client, potential, potential).status_code == 404
    assert list((project / "runs").iterdir()) == []


def test_one_cbed_run_at_a_time_and_a_failed_one_adds_nothing(setup, tmp_path, monkeypatch):
    client, model, project, file_id, _ = setup
    potential = _potential(client, model)
    ctf = _ctf(client, file_id, semiangle=20)
    before = len(client.get("/api/files").json()[0]["datasets"])
    first = _cbed(client, potential, ctf)
    assert first.status_code == 200
    _wait(client, first.json())
    assert len(client.get("/api/files").json()[0]["datasets"]) == before + 1
    monkeypatch.setenv(engine.ENV_VAR, str(tmp_path / "none"))
    assert _cbed(client, potential, ctf).status_code == 409


def _pacbed_cube(client, potential):
    done = _wait(client, client.post(
        f"/api/plugins/abtem/potentials/{potential}/stem", json={"detector": "pixelated", "pixelated": {"max_angle": 100}},
    ).json())
    assert done["status"] == "done", done["error"]
    return done["result"]["dataset_id"]


def test_pacbed_is_the_mean_pattern_of_the_4d_stem_data(setup):
    client, model, project, _, _ = setup
    cube = _pacbed_cube(client, _potential(client, model))
    r = client.post(f"/api/plugins/abtem/patterns/{cube}/pacbed")
    shown = _made(client, r)
    assert shown["plugin"]["log"] is True
    assert shown["parent_id"] == cube and shown["plugin"]["label"] == "PACBED" and shown["kind"] == "image" and shown["title"] == "PACBED"
    session = client.app.state.session
    signal, source = session.datasets[shown["id"]].signal, session.datasets[cube].signal
    # The mean over the 3 × 2 positions of 1000x + 100y + 10kx + ky, ky up.
    base = 1050 + 10 * np.arange(5)[:, None] + np.arange(7)[None, :]
    np.testing.assert_allclose(signal.data, np.flipud(base.T))
    for a, b in zip(signal.axes_manager.signal_axes, source.axes_manager.signal_axes):
        assert (a.name, a.units, a.scale, a.offset, a.size) == (b.name, b.units, b.scale, b.offset, b.size)
    assert signal.metadata.Acquisition_instrument.TEM.beam_energy == 300
    assert signal.metadata.Signal.quantity == "Intensity (share of the beam)"
    assert shown["plugin"]["settings"]["from"] == cube

    again = Session()
    open_project(again, project / "project.hspy")
    assert again.datasets[shown["id"]].kind is DatasetKind.IMAGE
    np.testing.assert_allclose(again.datasets[shown["id"]].signal.data, np.flipud(base.T))
    # Only 4D-STEM data of a pixelated run has one.
    assert client.post(f"/api/plugins/abtem/patterns/{shown['id']}/pacbed").status_code == 404
    assert client.post(f"/api/plugins/abtem/patterns/{cube}x/pacbed").status_code == 404


@pytest.mark.skipif(not engine.python_path(engine.DEFAULT_ENV).exists(), reason="abTEM isn't installed")
def test_real_abtem_saed_and_cbed_of_silicon(tmp_path, monkeypatch):
    import ase.build
    import ase.io

    monkeypatch.setenv(engine.ENV_VAR, str(engine.DEFAULT_ENV))
    a = 5.431
    atoms = ase.build.bulk("Si", cubic=True, a=a)
    ase.io.write(tmp_path / "si.xyz", atoms, format="extxyz")
    settings = {"sampling": 0.1, "gpts": [55, 55], "slice_thickness": 2.7, "parametrization": "lobato", "projection": "infinite"}

    def worker(command, **request):
        folder = tmp_path / f"{command}-{len(list(tmp_path.iterdir()))}"
        folder.mkdir()
        request = {**settings, "model": str(tmp_path / "si.xyz"), "folder": str(folder), "energy": 200e3, "workers": 2, **request}
        (folder / "request.json").write_text(json.dumps(request))
        out = subprocess.run(
            [str(engine.python_path()), "-I", str(engine.WORKER), command, str(folder / "request.json")], capture_output=True, text=True, check=True,
        ).stdout
        return folder, json.loads(out.strip().splitlines()[-1])["result"]

    # abTEM's own patterns of the exit wave of a plane wave through the same potential, in abTEM's environment.
    script = (
        "import abtem, numpy as np, ase.io\n"
        "abtem.config.set({'diagnostics.progress_bar': False})\n"
        f"atoms = ase.io.read({str(tmp_path / 'si.xyz')!r}, format='extxyz')\n"
        "potential = abtem.Potential(atoms, sampling=0.1, slice_thickness=2.7, parametrization='lobato', projection='infinite')\n"
        "waves = abtem.PlaneWave(energy=200e3).multislice(potential).compute()\n"
        f"np.save({str(tmp_path / 'own.npy')!r}, waves.diffraction_patterns(max_angle=60).array)\n"
        f"np.save({str(tmp_path / 'own-blocked.npy')!r}, waves.diffraction_patterns(max_angle=60, block_direct=True).array)\n"
    )
    subprocess.run([str(engine.python_path()), "-I", "-c", script], check=True)
    folder, hrtem = worker("hrtem")
    request = {
        "wave": str(folder / "exit_wave.npy"), "planes": False, "sampling": hrtem["sampling"], "energy": 200e3, "max_angle": 60,
        "block_direct": False, "output": str(tmp_path / "saed.npy"),
    }
    service = engine.Service()
    try:
        saed = service.call("diffraction", request)
        blocked = service.call("diffraction", {**request, "block_direct": True, "output": str(tmp_path / "blocked.npy")})
    finally:
        service.close()
    own = np.load(tmp_path / "own.npy")
    assert saed["configs"] == 0 and saed["shape"] == list(own.shape)
    np.testing.assert_allclose(np.load(saed["path"]), own, rtol=1e-4, atol=1e-7)
    own_blocked = np.load(tmp_path / "own-blocked.npy")
    np.testing.assert_allclose(np.load(blocked["path"]), own_blocked, rtol=1e-4, atol=1e-7)
    n = own.shape[0]
    assert own[n // 2, n // 2] > 0.5 and own_blocked[n // 2, n // 2] == 0

    # The brightest spots left sit at the 220 reflections, |g| = 2√2 / a, one pair of pixels each way.
    pattern = np.load(blocked["path"])
    kx, ky = saed["k_sampling"]
    brightest = np.argsort(pattern.ravel())[::-1][:4]
    for i in brightest:
        gx, gy = (i // n - n // 2) * kx, (i % n - n // 2) * ky
        assert np.hypot(gx, gy) == pytest.approx(2 * np.sqrt(2) / a, rel=0.02)
    assert {(i // n - n // 2, i % n - n // 2) for i in brightest} == {(2, 2), (2, -2), (-2, 2), (-2, -2)}

    # A probe through the same cell: a pattern at the same sampling, of (nearly) the whole beam; a range of
    # thickness keeps the pattern after each plane, the last being the whole thickness's.
    cell = float(atoms.cell.lengths()[0])
    probe = {"semiangle": 20, "defocus": 0, "cs": 0, "c5": 0, "c12": 0, "phi12": 0, "tile": [1, 1], "position": [cell / 2, cell / 2], "max_angle": 60}
    single_folder, single = worker("cbed", **probe, exit_planes=[])
    stack_folder, stack = worker("cbed", **probe, exit_planes=[0, 2])  # the cell is three slices thick
    assert single["shape"] == saed["shape"] and single["k_sampling"] == pytest.approx(saed["k_sampling"])
    assert stack["shape"] == [2, *saed["shape"]] and len(stack["thicknesses"]) == 2
    patterns = np.load(stack_folder / "patterns.npy")
    assert patterns.dtype == np.float32 and 0.95 < patterns.sum(axis=(1, 2)).max() <= 1.001
    np.testing.assert_allclose(patterns[-1], np.load(single_folder / "patterns.npy"), rtol=1e-4, atol=1e-7)
    # Along a line: [position, plane, kx, ky], the centre's patterns where the probe is at the centre.
    line_folder, line = worker("cbed", **{**probe, "positions": [[cell / 4, cell / 2], [cell / 2, cell / 2]]}, exit_planes=[0, 2])
    along = np.load(line_folder / "patterns.npy")
    assert line["shape"] == [2, 2, *saed["shape"]] and along.shape == (2, 2, *saed["shape"])
    np.testing.assert_allclose(along[1], patterns, rtol=1e-4, atol=1e-7)
