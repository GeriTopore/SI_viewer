"""STEM imaging, with a stand-in for the abTEM worker."""

import base64
import json
import math
import stat
import sys
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

import si_viewer_abtem.plugin as abtem
import si_viewer_abtem.stem as stem
from si_viewer import settings, system
from si_viewer.app import create_app
from si_viewer.project import open_project
from si_viewer.session import DatasetKind, Session
from si_viewer_abtem import engine
from si_viewer_abtem.runs import wavelength

from test_projects import STO

# The worker's scan: 3 × 2 positions, 131 bins of 1 mrad holding 1 + 10x + 100y
# each, so an annulus of n bins is n times that, and tests can tell which
# annulus and which orientation they got. It writes what it was asked to
# ``seen.json`` next to itself.
FAKE_WORKER = r"""#!{python}
import base64, json, pathlib, sys, time
import numpy as np
SEEN = pathlib.Path(sys.argv[0]).with_name("seen.json")
X, Y, BINS = 3, 2, 131


def polar():
    p = np.zeros((X, Y, BINS), np.float32)
    for x in range(X):
        for y in range(Y):
            p[x, y] = 1 + 10 * x + 100 * y
    return p


def encode(images):
    return {{"images": [base64.b64encode(i.astype(np.float32).tobytes()).decode() for i in images], "shape": list(images[0].shape)}}


if sys.argv[-1] == "ping":
    print(json.dumps({{"result": {{"abtem": "1.0.11"}}}}))
    sys.exit()
if sys.argv[-1] == "serve":
    print(json.dumps({{"ready": True}}), flush=True)
    for line in sys.stdin:
        message = json.loads(line)
        request = message["request"]
        SEEN.write_text(json.dumps(message))
        if message["command"] == "stem-integrate":
            p = np.load(request["polar"])
            out = encode([p[..., int(i):int(o)].sum(axis=-1) for i, o in request["limits"]])
        elif message["command"] == "ctf":
            array = np.zeros((4, 4), np.float32)
            out = {{"image": base64.b64encode(array.tobytes()).decode(), "image_shape": [4, 4], "image_step": [0.1, 0.1]}}
        elif message["command"] == "probe":
            # Coherent: 1 in the top row; effective: 2 (so tests tell them apart).
            one = np.zeros((4, 6), np.float32); one[:, 0] = 1
            enc = lambda a: base64.b64encode(a.tobytes()).decode()
            sizes = {{"fwhm": 0.5, "d50": 0.8}}
            out = {{"shape": [4, 6], "image_sampling": 0.1, "sampling": 0.05, "extent": 10.0, "wavelength": 0.02,
                    "coherent": enc(one), "effective": enc(2 * one), "radial": {{"coherent": [1, 0.5], "effective": [1, 0.6]}},
                    "sizes": {{"coherent": sizes, "effective": sizes}}, "request": request}}
        else:
            image = np.tile(np.load(request["image"]), request.get("tile") or [1, 1])
            out = {{**encode([image * 2]), "sampling": [s / 2 for s in request["sampling"]]}}
        print(json.dumps({{"result": out}}), flush=True)
    sys.exit()
request = json.load(open(sys.argv[-1]))
if sys.argv[-2] == "potential":
    np.save(request["output"], np.ones((2, 4, 3), np.float32))
    print(json.dumps({{"result": {{"path": request["output"], "shape": [2, 4, 3], "sampling": [0.1, 0.2], "slice_thickness": [1.0, 1.0], "abtem": "1.0.11"}}}}))
    sys.exit()
SEEN.write_text(json.dumps(request))
if request["energy"] == 99e3:
    sys.exit("worker failed on purpose")
if request["energy"] == 98e3:
    print(json.dumps({{"progress": 0.2, "message": "Scanning"}}), flush=True)
    time.sleep(30)
folder = pathlib.Path(request["folder"])
if request.get("detector") == "segmented":
    seg = request["segmented"]
    n = seg["rings"] * seg["segments"]
    # Segment k holds k + 1 everywhere (so tests can tell them apart).
    segments = np.stack([np.full((X, Y), k + 1, np.float32) for k in range(n)], axis=-1).reshape(X, Y, seg["rings"], seg["segments"])
    np.save(folder / "segments.npy", segments)
    np.save(folder / "images.npy", np.moveaxis(segments.reshape(X, Y, n), -1, 0))
    print(json.dumps({{"result": {{
        "shape": list(segments.shape), "scan_sampling": [0.2, 0.3], "scan_extent": [0.6, 0.6],
        "positions": X * Y, "gpts": [4, 3], "abtem": "1.0.11",
    }}}}))
    sys.exit()
if request.get("detector") == "pixelated":
    # [x, y, kx, ky] holding 1000x + 100y + 10kx + ky (so tests can tell axes and flips).
    KX, KY = 5, 7
    x, y, kx, ky = np.meshgrid(np.arange(X), np.arange(Y), np.arange(KX), np.arange(KY), indexing="ij")
    np.save(folder / "patterns.npy", (1000 * x + 100 * y + 10 * kx + ky).astype(np.float32))
    print(json.dumps({{"result": {{
        "shape": [X, Y, KX, KY], "scan_sampling": [0.2, 0.3], "scan_extent": [0.6, 0.6],
        "k_sampling": [0.05, 0.05], "angular_sampling": [1.0, 1.0], "raw_k_sampling": [0.05, 0.04], "uniform": True,
        "positions": X * Y, "gpts": [4, 3], "abtem": "1.0.11",
    }}}}))
    sys.exit()
p = polar()
np.save(folder / "polar.npy", p)
images = [p[..., int(d["inner"]):int(d["outer"])].sum(axis=-1) for d in request.get("detectors", [])]
if images:
    np.save(folder / "images.npy", np.stack(images))
print(json.dumps({{"result": {{
    "shape": [X, Y, BINS], "scan_sampling": [0.2, 0.3], "scan_extent": [0.6, 0.6], "step": 1.0, "max_angle": 131.0,
    "positions": X * Y, "gpts": [4, 3], "abtem": "1.0.11",
}}}}))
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
    python.write_text(FAKE_WORKER.format(python=sys.executable))
    python.chmod(python.stat().st_mode | stat.S_IEXEC)
    (env / engine.READY).write_text("{}")
    client = TestClient(create_app(Session(), plugins=[abtem]))
    cif = tmp_path / "SrTiO3.cif"
    cif.write_text(STO)
    file = client.post("/api/plugins/abtem/projects", json={"path": str(tmp_path / "project")}).json()["file"]
    structure = client.post(f"/api/plugins/abtem/projects/{file['id']}/structures", json={"path": str(cif)}).json()["dataset_id"]
    model = client.post(f"/api/plugins/abtem/structures/{structure}/models", json={"uvw": [0, 0, 1], "repeats": [2, 2, 2]}).json()["dataset_id"]
    built = _wait(client, client.post(f"/api/plugins/abtem/models/{model}/potential", json={}).json())
    return client, built["result"]["dataset_id"], tmp_path / "project", python.with_name("seen.json")


def _url(potential):
    return f"/api/plugins/abtem/potentials/{potential}/stem"


DETECTORS = [
    {"name": "BF", "inner": 0, "outer": 20},
    {"name": "ABF", "inner": 10, "outer": 20},
    {"name": "HAADF", "inner": 90, "outer": 130},
]


def _body(**extra):
    return {"detectors": DETECTORS, **extra}


def _run(client, potential, **extra):
    done = _wait(client, client.post(_url(potential), json=_body(**extra)).json())
    assert done["status"] == "done", done["error"]
    datasets = {d["id"]: d for d in done["result"]["file"]["datasets"]}
    run = next(d for d in datasets.values() if d["plugin"] and d["plugin"].get("item") == "stem")
    return done, datasets, run


@pytest.mark.parametrize("bad", [
    {"detectors": [{"name": "X", "inner": 20, "outer": 20}]},
    {"detectors": [{"name": "", "inner": 0, "outer": 20}]},
    {"detectors": [{"name": "X", "inner": -1, "outer": 20}]},
    {"semiangle": 0}, {"energy_kv": 1}, {"tile": [1]}, {"tile": [0, 1]}, {"tile": [65, 1]},
    {"sampling": 0.001}, {"step": 0}, {"start": [0.5, 0.0], "end": [0.5, 1.0]}, {"end": [1.5, 1.0]},
])
def test_bad_settings(setup, bad):
    client, potential, project, _ = setup
    r = client.post(_url(potential), json={"detectors": DETECTORS, **bad})
    assert r.status_code == 422
    assert list((project / "runs").iterdir()) == []


def test_detector_beyond_the_sampling_is_refused_before_a_run(setup):
    client, potential, project, seen = setup
    r = client.post(_url(potential), json=_body(detectors=[*DETECTORS, {"name": "HAADF 2", "inner": 90, "outer": 200}]))
    assert r.status_code == 422 and "HAADF 2" in r.json()["detail"] and "131 mrad" in r.json()["detail"]
    assert list((project / "runs").iterdir()) == []
    assert not seen.exists()


def test_a_run_without_detectors_then_images_generated(setup):
    client, potential, _, seen = setup
    done = _wait(client, client.post(_url(potential), json={}).json())
    assert done["status"] == "done", done["error"]
    datasets = {d["id"]: d for d in done["result"]["file"]["datasets"]}
    run = next(d for d in datasets.values() if d["plugin"] and d["plugin"].get("item") == "stem")
    # The run alone (shown), holding the polar data to the sampling's limit.
    assert done["result"]["dataset_id"] == run["id"]
    assert not [d for d in datasets.values() if d["parent_id"] == run["id"]]
    assert run["plugin"]["settings"]["detectors"] == [] and run["plugin"]["settings"]["max_angle"] == 131.0
    assert client.get(f"/api/plugins/abtem/stems/{run['id']}/detectors").json() == {"detectors": []}
    # Images generated from it afterwards.
    r = client.post(f"/api/plugins/abtem/stems/{run['id']}/detectors", json={"name": "HAADF", "inner": 90, "outer": 130})
    assert r.status_code == 200, r.text
    made = {d["id"]: d for d in r.json()["file"]["datasets"]}[r.json()["dataset_id"]]
    assert made["parent_id"] == run["id"] and made["title"] == "HAADF 90–130 mrad"
    assert [d["name"] for d in client.get(f"/api/plugins/abtem/stems/{run['id']}/detectors").json()["detectors"]] == ["HAADF"]


def test_a_segmented_run_makes_an_image_per_segment(setup):
    client, potential, project, seen = setup
    seg = {"inner": 10, "outer": 40, "rings": 2, "segments": 4, "rotation": 45}
    done = _wait(client, client.post(_url(potential), json={"detector": "segmented", "segmented": seg}).json())
    assert done["status"] == "done", done["error"]
    request = json.loads(seen.read_text())
    assert request["detector"] == "segmented" and request["segmented"] == seg and request["detectors"] == []
    datasets = {d["id"]: d for d in done["result"]["file"]["datasets"]}
    run = next(d for d in datasets.values() if d["plugin"] and d["plugin"].get("item") == "stem")
    s = run["plugin"]["settings"]
    assert s["detector"] == "segmented" and s["segmented"] == seg and "max_angle" not in s
    images = [d for d in datasets.values() if d["parent_id"] == run["id"]]
    # Ring by ring, A–D in each: listed in that order.
    order = [d for d in done["result"]["file"]["datasets"] if d["parent_id"] == run["id"]]
    assert [d["title"] for d in order][:5] == [
        "Segment 1A 10–25 mrad, 45–135°", "Segment 1B 10–25 mrad, 135–225°", "Segment 1C 10–25 mrad, 225–315°",
        "Segment 1D 10–25 mrad, 315–45°", "Segment 2A 25–40 mrad, 45–135°",
    ]
    assert len(images) == 8 and all(d["plugin"]["label"] == "Segment" for d in images)
    session = client.app.state.session
    # Segment k's image is the worker's k-th (it holds k + 1).
    assert [float(session.datasets[d["id"]].signal.data.mean()) for d in order] == [1, 2, 3, 4, 5, 6, 7, 8]
    folder = project / s["run"]
    assert (folder / "segments.npy").is_file() and not (folder / "polar.npy").exists()
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["outputs"] == {"segments": "segments.npy"} and len(manifest["axes"]["segments"]) == 8
    # No polar data to generate annuli from.
    r = client.post(f"/api/plugins/abtem/stems/{run['id']}/detectors", json={"name": "HAADF", "inner": 90, "outer": 130})
    assert r.status_code == 422

    # Four quadrants per ring: recorded as a microscope's segments, so the DPC
    # process finds them (the first ring's) and the detector's orientation:
    # A − C along 45° + 45° rotation, rows down: θ = −90° = 270°, mirrored.
    det = session.datasets[order[5]["id"]].signal.metadata.Acquisition_instrument.TEM.Detector
    assert list(det.segments) == [5] and det.rotation == 270 and det.mirror is True
    assert order[0]["detector"]["segments"] == [0]
    info = client.get(f"/api/datasets/{order[0]['id']}/dpc").json()
    assert info["choice"] == {k: order[i]["id"] for i, k in enumerate("ABCD")}
    assert info["recorded"] == {"theta": 270, "mirror": True}
    made = client.post("/api/dpc", json={"inputs": info["choice"], "theta": 270, "mirror": True})
    assert made.status_code == 200, made.text
    # DPC and iDPC under the run.
    ids = made.json()["ids"]
    assert session.datasets[ids["colour"]].parent_id == run["id"] and session.datasets[ids["idpc"]].parent_id == run["id"]
    assert session.datasets[ids["colour"]].title == "DPC"

    # Processed segment images keep the record: their own DPC, from them.
    r = client.post(f"/api/plugins/abtem/stem-images/{order[0]['id']}/post-all", json={"dose": 1e5, "seed": 3})
    assert r.status_code == 200, r.text
    noisy = r.json()["dataset_ids"]
    det = session.datasets[noisy[1]].signal.metadata.Acquisition_instrument.TEM.Detector
    assert list(det.segments) == [1] and det.rotation == 270 and det.mirror is True
    info = client.get(f"/api/datasets/{noisy[0]}/dpc").json()
    assert set(info["choice"].values()) <= set(noisy) and info["choice"]["A"] == noisy[0]
    # The first ring's quadrants, however the processed images are ordered.
    segments_of = {c["id"]: c["segments"] for c in info["candidates"]}
    assert [segments_of[info["choice"][k]] for k in "ABCD"] == [[0], [1], [2], [3]]
    again = client.post("/api/dpc", json={"inputs": info["choice"], "theta": 270, "mirror": True}).json()["ids"]
    assert again["colour"] != ids["colour"] and session.datasets[again["colour"]].parent_id == run["id"]
    assert session.datasets[again["idpc"]].title.startswith("iDPC · ")


def test_other_segment_counts_are_not_quadrants(setup):
    client, potential, _, _ = setup
    seg = {"inner": 10, "outer": 40, "rings": 1, "segments": 6}
    done = _wait(client, client.post(_url(potential), json={"detector": "segmented", "segmented": seg}).json())
    assert done["status"] == "done", done["error"]
    images = [d for d in done["result"]["file"]["datasets"] if d["title"].startswith("Segment")]
    assert len(images) == 6 and all(d["detector"] is None for d in images)


def test_a_pixelated_run_makes_4d_stem_data(setup):
    client, potential, project, seen = setup
    done = _wait(client, client.post(_url(potential), json={"detector": "pixelated", "pixelated": {"max_angle": 100}}).json())
    assert done["status"] == "done", done["error"]
    request = json.loads(seen.read_text())
    assert request["detector"] == "pixelated" and request["pixelated"] == {"max_angle": 100} and request["detectors"] == []
    datasets = {d["id"]: d for d in done["result"]["file"]["datasets"]}
    run = next(d for d in datasets.values() if d["plugin"] and d["plugin"].get("item") == "stem")
    s = run["plugin"]["settings"]
    assert s["detector"] == "pixelated" and s["pattern_shape"] == [5, 7] and s["k_sampling"] == [0.05, 0.05]
    cube = datasets[done["result"]["dataset_id"]]
    assert cube["parent_id"] == run["id"] and cube["kind"] == "4dstem" and cube["plugin"]["label"] == "4D-STEM"
    assert cube["title"] == "4D-STEM 0–100 mrad"

    # Kept in the run's folder (the raw .npy gone), loaded lazily.
    folder = project / s["run"]
    assert (folder / "patterns.hspy").is_file() and not (folder / "patterns.npy").exists()
    session = client.app.state.session
    ds = session.datasets[cube["id"]]
    assert ds.lazy and ds.backing["file"] == f"{s['run']}/patterns.hspy"
    # [y, x | ky, kx], rows from the top: abTEM's last y and last ky first.
    data = np.asarray(ds.signal.data)
    assert data.shape == (2, 3, 7, 5)
    assert data[0, 0, 0, 0] == 100 * 1 + 6 and data[1, 2, 6, 4] == 1000 * 2 + 10 * 4
    (x, y), (kx, ky) = ds.signal.axes_manager.navigation_axes, ds.signal.axes_manager.signal_axes
    assert (x.scale, y.scale, x.units) == (0.2, 0.3, "Å")
    assert kx.units == "1/Å" and kx.offset == pytest.approx(-2 * 0.05) and ky.offset == pytest.approx(-3 * 0.05)
    tem = ds.signal.metadata.Acquisition_instrument.TEM
    assert tem.beam_energy == 300 and tem.convergence_angle == 20

    # The saved analysis links to the patterns: reopened, the same data.
    other = Session()
    _, warnings = open_project(other, project / "project.hspy")
    assert not warnings
    again = other.datasets[cube["id"]]
    assert again.kind is DatasetKind.DIFFRACTION4D and again.lazy
    np.testing.assert_array_equal(np.asarray(again.signal.data), data)


@pytest.mark.parametrize("bad", [
    {"detector": "segmented"},
    {"detector": "segmented", "segmented": {"inner": 30, "outer": 20}},
    {"detector": "segmented", "segmented": {"outer": 200}},  # beyond the 131 mrad the sampling allows
    {"detector": "segmented", "segmented": {"outer": 40, "rings": 0}},
    {"detector": "segmented", "segmented": {"outer": 40, "segments": 33}},
    {"detector": "pixelated"},
    {"detector": "pixelated", "pixelated": {"max_angle": 0}},
    {"detector": "pixelated", "pixelated": {"max_angle": 200}},  # beyond the 131 mrad
])
def test_bad_segmented_settings(setup, bad):
    client, potential, project, _ = setup
    assert client.post(_url(potential), json=bad).status_code == 422
    assert list((project / "runs").iterdir()) == []


@pytest.mark.parametrize("bad, why", [
    ({"interpolation": 2}, "PRISM"),
    ({"algorithm": "prism", "interpolation": 0}, "greater"),
    ({"algorithm": "prism", "interpolation": 7}, "multiple of 7"),
])
def test_bad_prism_settings(setup, bad, why):
    client, potential, project, _ = setup
    r = client.post(_url(potential), json=bad)
    assert r.status_code == 422 and why in r.text
    assert list((project / "runs").iterdir()) == []


def test_prism_beyond_the_free_memory_is_refused(setup, monkeypatch):
    client, potential, project, _ = setup
    monkeypatch.setattr(system, "memory", lambda: {"free": 1})
    r = client.post(_url(potential), json={"algorithm": "prism"})
    assert r.status_code == 422 and "PRISM needs" in r.json()["detail"]
    assert list((project / "runs").iterdir()) == []
    assert _run(client, potential)[0]["status"] == "done"  # multislice doesn't hold the matrix


def test_the_algorithm_is_passed_and_kept(setup):
    client, potential, _, seen = setup
    _, _, run = _run(client, potential)
    assert json.loads(seen.read_text())["algorithm"] == "multislice" and "PRISM" not in run["title"]
    client.delete(f"/api/datasets/{run['id']}")
    _, _, run = _run(client, potential, algorithm="prism", tile=[2, 2], interpolation=2)
    request = json.loads(seen.read_text())
    assert request["algorithm"] == "prism" and request["interpolation"] == 2
    assert run["title"].endswith(", PRISM interpolation 2") and run["plugin"]["settings"]["algorithm"] == "prism"


@pytest.mark.skipif(not engine.python_path(engine.DEFAULT_ENV).exists(), reason="abTEM isn't installed")
def test_real_abtem_prism_is_the_same_as_multislice(tmp_path):
    import subprocess

    import ase.io
    from ase.build import bulk

    ase.io.write(tmp_path / "model.extxyz", bulk("Si", cubic=True) * (1, 1, 2), format="extxyz")
    detectors = {
        "annular": {"step": 2.0}, "segmented": {"segmented": {"inner": 5, "outer": 40, "rings": 2, "segments": 4, "rotation": 20}},
        "pixelated": {"pixelated": {"max_angle": 50}},
    }

    def scan(algorithm, detector, interpolation=1, configs=0):
        folder = tmp_path / f"{algorithm}-{detector}-{interpolation}-{configs}"
        folder.mkdir()
        request = {
            "gpts": [28, 28], "slice_thickness": 1.0, "parametrization": "lobato", "projection": "infinite",
            "phonon_configs": configs, "phonon_sigma": 0.1, "phonon_seed": 0, "model": str(tmp_path / "model.extxyz"),
            "folder": str(folder), "energy": 200e3, "semiangle": 20, "defocus": 40, "cs": 1e5, "c5": 1e7, "c12": 20, "phi12": 0.5,
            # Square when pixelated: making a 1 × 2 cell's pattern pixels square rounds either way.
            "tile": [2, 2] if detector == "pixelated" else [2, 4], "start": [0, 0], "end": [0.5, 1], "scan_sampling": 0.7, "detector": detector, **detectors[detector],
            "algorithm": algorithm, "interpolation": interpolation, "workers": 2,
        }
        (folder / "request.json").write_text(json.dumps(request))
        out = subprocess.run(
            [str(engine.python_path(engine.DEFAULT_ENV)), "-I", str(engine.WORKER), "stem", str(folder / "request.json")],
            capture_output=True, text=True,
        )
        assert out.returncode == 0, out.stderr
        lines = [json.loads(line) for line in out.stdout.strip().splitlines()]
        steps = [round(x["progress"], 6) for x in lines if "progress" in x]
        assert steps == sorted(steps) and steps[-1] <= 1
        file = {"annular": "polar.npy", "segmented": "segments.npy", "pixelated": "patterns.npy"}[detector]
        return lines[-1]["result"], np.load(folder / file)

    for detector, configs in (("annular", 2), ("segmented", 0), ("pixelated", 0), ("annular", 0)):
        wanted, expected = scan("multislice", detector, configs=configs)
        result, array = scan("prism", detector, configs=configs)
        assert result.keys() == wanted.keys() and result["shape"] == wanted["shape"] and array.shape[:2] == (4, 8)
        for key in ("scan_sampling", "step", "max_angle", "k_sampling", "angular_sampling"):
            assert result.get(key, 0) == pytest.approx(wanted.get(key, 0))
        np.testing.assert_allclose(array, expected, atol=1e-5 * expected.max())
    # Interpolated: the same scan, close but not equal (kept to a little less: its angles are coarser).
    _, array = scan("prism", "annular", interpolation=2)
    bins = array.shape[2]
    assert expected.shape[2] - 2 <= bins and array.sum() == pytest.approx(expected.sum(), rel=0.01)
    assert not np.allclose(array, expected[..., :bins], atol=1e-5 * expected.max())


def test_prism_bytes():
    # SrTiO3, 8 × 8 cells at 300 kV, 20 mrad: abTEM's matrix is 3.0 GB; f = 2 has a quarter of its waves.
    gpts, pixel = [528, 528], [31.24 / 528] * 2
    full = stem.prism_bytes(300, 20, gpts, pixel, 1)
    assert full / 1024**3 == pytest.approx(6.0, rel=0.05)
    assert stem.prism_bytes(300, 20, gpts, pixel, 2) == pytest.approx(full / 4 * 1.5)


def test_convergence_beyond_the_sampling_is_refused(setup):
    client, potential, project, _ = setup
    r = client.post(_url(potential), json=_body(semiangle=200))
    assert r.status_code == 422 and "131 mrad" in r.json()["detail"]
    assert list((project / "runs").iterdir()) == []


def test_too_much_polar_data_is_refused(setup, monkeypatch):
    client, potential, project, _ = setup
    monkeypatch.setattr(settings, "simulation_bytes", lambda: 1024)
    r = client.post(_url(potential), json=_body(sampling=0.01))
    assert r.status_code == 422 and "GB" in r.json()["detail"]
    assert list((project / "runs").iterdir()) == []


def test_run_is_saved_with_an_image_for_each_detector(setup):
    client, potential, project, seen = setup
    done, datasets, run = _run(client, potential, energy_kv=200, semiangle=25, defocus=10, tile=[2, 3], start=[0.0, 0.5], end=[0.5, 1.0])
    assert run["parent_id"] == potential and run["plugin"]["label"] == "STEM"
    assert run["title"] == "STEM 200 kV, 25 mrad, Δf 10 Å"

    request = json.loads(seen.read_text())
    assert request["energy"] == 200e3 and request["semiangle"] == 25 and request["defocus"] == 10
    assert request["tile"] == [2, 3] and request["start"] == [0.0, 0.5] and request["end"] == [0.5, 1.0]
    assert request["detectors"] == DETECTORS and request["step"] == 1.0
    # The Nyquist sampling of the probe, when none is asked for.
    nyquist = wavelength(200) * 1000 / (4 * 25)
    assert request["scan_sampling"] == pytest.approx(nyquist) and request["sampling"] == 0.05
    assert run["plugin"]["settings"]["sampling"] == pytest.approx(nyquist)

    images = [d for d in datasets.values() if d["parent_id"] == run["id"]]
    assert sorted(d["plugin"]["label"] for d in images) == ["ABF", "BF", "HAADF"]
    assert done["result"]["dataset_id"] == next(d["id"] for d in images if d["plugin"]["label"] == "HAADF")
    session = client.app.state.session
    haadf = next(d for d in images if d["plugin"]["label"] == "HAADF")
    assert haadf["title"] == "HAADF 90–130 mrad" and haadf["kind"] == "image"
    signal = session.datasets[haadf["id"]].signal
    assert [a.scale for a in signal.axes_manager.signal_axes] == [0.2, 0.3] and signal.axes_manager.signal_axes[0].units == "Å"
    # [x, y] with y up becomes rows from the top: 3 columns, 2 rows, 40 bins of 1 + 10x + 100y.
    assert signal.data.shape == (2, 3)
    for x in range(3):
        for y in range(2):
            assert signal.data[1 - y, x] == pytest.approx(40 * (1 + 10 * x + 100 * y))

    folder = project / run["plugin"]["settings"]["run"]
    assert sorted(p.name for p in folder.iterdir()) == ["manifest.json", "polar.npy", "settings.json"]
    assert np.load(folder / "polar.npy").shape == (3, 2, 131)
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["mode"] == "stem" and manifest["axes"]["order"] == ["x", "y", "radial"]
    assert manifest["axes"]["sampling"] == [0.2, 0.3] and manifest["axes"]["radial_step"] == 1.0


def test_a_ctfs_lens_forms_the_probe(setup):
    client, potential, _, seen = setup
    file_id = client.get("/api/files").json()[0]["id"]
    lens = {"energy_kv": 200, "semiangle": 25, "defocus": 30, "cs_um": 5, "c5_mm": 2, "astigmatism": 4, "astigmatism_angle": 90,
            "source_size": 0.4}
    ctf = client.post(f"/api/plugins/abtem/projects/{file_id}/ctfs", json=lens).json()["dataset_id"]
    # The CTF's lens replaces the probe settings sent.
    done, datasets, run = _run(client, potential, ctf=ctf, energy_kv=300, semiangle=10)
    sent = json.loads(seen.read_text())
    assert sent["energy"] == 200e3 and sent["semiangle"] == 25 and sent["defocus"] == 30 and sent["cs"] == 5e4
    assert sent["c5"] == pytest.approx(2e7) and sent["c12"] == 4 and sent["phi12"] == pytest.approx(math.pi / 2)
    settings = run["plugin"]["settings"]
    assert settings["ctf"] == ctf and settings["ctf_settings"]["c5_mm"] == 2 and settings["energy_kv"] == 200
    assert run["title"] == "STEM 200 kV, 25 mrad, Δf 30 Å"
    # Its source size blurs the detector images, and those added later.
    assert sent["source_size"] == 0.4 and settings["source_size"] == 0.4
    images = [d for d in datasets.values() if d["parent_id"] == run["id"]]
    assert images and all(d["plugin"]["settings"]["source_size"] == 0.4 for d in images)
    r = client.post(f"/api/plugins/abtem/stems/{run['id']}/detectors", json={"name": "ADF", "inner": 30, "outer": 100})
    assert r.status_code == 200 and json.loads(seen.read_text())["request"]["source_size"] == 0.4

    # A probe needs an aperture; the CTF must be the project's.
    open_ctf = client.post(f"/api/plugins/abtem/projects/{file_id}/ctfs", json={}).json()["dataset_id"]
    r = client.post(_url(potential), json=_body(ctf=open_ctf))
    assert r.status_code == 422 and "aperture" in r.json()["detail"]
    assert client.post(_url(potential), json=_body(ctf=potential)).status_code == 404


def test_the_probe_a_ctf_forms(setup):
    client, _, _, _ = setup
    r = client.post("/api/plugins/abtem/ctfs/probe", json={"semiangle": 20, "focal_spread": 10, "source_size": 0.4})
    assert r.status_code == 200, r.text
    request = r.json()["request"]
    assert request["semiangle"] == 20 and request["focal_spread"] == 10 and request["source_size"] == 0.4
    assert client.post("/api/plugins/abtem/ctfs/probe", json={}).status_code == 422  # no aperture


def test_a_ctfs_psf_is_an_image_under_it(setup):
    client, _, project, _ = setup
    file_id = client.get("/api/files").json()[0]["id"]
    made = client.post(f"/api/plugins/abtem/projects/{file_id}/ctfs", json={"semiangle": 20})
    ctf = made.json()["dataset_id"]
    assert {d["id"]: d for d in made.json()["file"]["datasets"]}[ctf]["plugin"]["colormap"] == "phase"
    url = f"/api/plugins/abtem/ctfs/{ctf}/psf"
    r = client.post(url, json={}).json()
    datasets = {d["id"]: d for d in r["file"]["datasets"]}
    psf = datasets[r["dataset_id"]]
    assert psf["parent_id"] == ctf and psf["plugin"]["label"] == "PSF" and psf["title"] == "PSF (effective)"
    assert psf["plugin"]["settings"]["form"] == "effective" and r["radial"]["effective"] == [1, 0.6]
    assert psf["plugin"]["recontrast"]  # its contrast is redone as it is redrawn
    session = client.app.state.session
    image = session.datasets[psf["id"]]
    # [x, y] from the worker, shown x to the right: 4 wide, 6 high; the top row is x's first column.
    assert image.signal.data.shape == (6, 4) and image.signal.data[0, 0] == 2 and image.signal.data[1, 0] == 0
    x = image.signal.axes_manager.signal_axes[0]
    assert (x.units, x.scale, x.offset) == ("Å", 0.1, pytest.approx(-0.2))

    # The other form: the same image, redrawn.
    r = client.post(url, json={"form": "coherent"}).json()
    assert r["dataset_id"] == psf["id"] and session.datasets[psf["id"]].signal.data[0, 0] == 1
    assert session.datasets[psf["id"]].title == "PSF (coherent)"
    # Editing the CTF redraws it, in the form it shows; the settings being edited can be sent.
    client.put(f"/api/plugins/abtem/ctfs/{ctf}?save=false", json={"semiangle": 20, "defocus": 77})
    assert session.datasets[psf["id"]].plugin["settings"]["ctf_settings"]["defocus"] == 54.3  # only when saved
    client.put(f"/api/plugins/abtem/ctfs/{ctf}", json={"semiangle": 20, "defocus": 77})
    assert session.datasets[psf["id"]].plugin["settings"]["ctf_settings"]["defocus"] == 77
    assert session.datasets[psf["id"]].plugin["settings"]["form"] == "coherent"
    client.post(url, json={"settings": {"semiangle": 20, "defocus": 12}})
    assert session.datasets[psf["id"]].plugin["settings"]["ctf_settings"]["defocus"] == 12
    # It isn't a CTF to choose, and one without an aperture has none.
    assert [c["id"] for c in client.get(f"/api/plugins/abtem/projects/{file_id}/ctfs").json()] == [ctf]
    other = client.post(f"/api/plugins/abtem/projects/{file_id}/ctfs", json={}).json()["dataset_id"]
    assert client.post(f"/api/plugins/abtem/ctfs/{other}/psf", json={}).status_code == 422


def test_periods_of_the_potentials_model(setup):
    client, potential, _, _ = setup
    # SrTiO3 [001], 2 × 2 cells: half of each side tiles the rest.
    assert client.get(f"/api/plugins/abtem/potentials/{potential}/periods").json() == {"periods": [2, 2]}
    assert client.get("/api/plugins/abtem/potentials/nope/periods").status_code == 404


def test_default_sampling_and_explicit_sampling(setup):
    client, potential, _, seen = setup
    _run(client, potential, sampling=0.4)
    assert json.loads(seen.read_text())["scan_sampling"] == 0.4


def test_add_detector_integrates_the_saved_polar_data(setup):
    client, potential, project, seen = setup
    _, datasets, run = _run(client, potential)
    r = client.post(f"/api/plugins/abtem/stems/{run['id']}/detectors", json={"name": "MAADF", "inner": 50, "outer": 100})
    assert r.status_code == 200, r.text
    added = {d["id"]: d for d in r.json()["file"]["datasets"]}[r.json()["dataset_id"]]
    assert added["parent_id"] == run["id"] and added["plugin"]["label"] == "MAADF" and added["title"] == "MAADF 50–100 mrad"
    sent = json.loads(seen.read_text())
    assert sent["command"] == "stem-integrate" and sent["request"]["limits"] == [[50, 100]]
    assert sent["request"]["step"] == 1.0 and sent["request"]["sampling"] == [0.2, 0.3]
    data = client.app.state.session.datasets[added["id"]].signal.data
    assert data[0, 0] == pytest.approx(50 * (1 + 100))  # x = 0, y = 1 is the top row

    # A name with no colour of its own is a plain detector.
    r = client.post(f"/api/plugins/abtem/stems/{run['id']}/detectors", json={"name": "Mine", "inner": 10, "outer": 30})
    added = {d["id"]: d for d in r.json()["file"]["datasets"]}[r.json()["dataset_id"]]
    assert added["plugin"]["label"] == "Detector" and added["title"] == "Mine 10–30 mrad"

    # The run's detectors: those its images are of now (not post-processed ones; a deleted one is gone).
    url = f"/api/plugins/abtem/stems/{run['id']}/detectors"
    listed = client.get(url).json()["detectors"]
    assert sorted((x["name"], x["inner"], x["outer"]) for x in listed) == sorted(
        [(x["name"], x["inner"], x["outer"]) for x in DETECTORS] + [("MAADF", 50, 100), ("Mine", 10, 30)])
    session = client.app.state.session
    bf = next(x["dataset_id"] for x in listed if x["name"] == "BF")
    assert client.post(f"/api/plugins/abtem/stem-images/{bf}/post", json={"source_size": 0.5}).status_code == 200
    session.delete_dataset(session.datasets[added["id"]])
    assert len(client.get(url).json()["detectors"]) == len(listed) - 1
    assert client.get(f"/api/plugins/abtem/stems/{potential}/detectors").status_code == 404


@pytest.mark.parametrize("bad", [
    {"inner": 50, "outer": 140}, {"inner": 60, "outer": 60}, {"inner": -1, "outer": 10}, {"inner": 0, "outer": 0},
])
def test_add_detector_beyond_the_data_is_refused(setup, bad):
    client, potential, _, _ = setup
    _, datasets, run = _run(client, potential)
    before = len(client.get("/api/files").json()[0]["datasets"])
    r = client.post(f"/api/plugins/abtem/stems/{run['id']}/detectors", json=bad)
    assert r.status_code == 422
    assert len(client.get("/api/files").json()[0]["datasets"]) == before


def test_add_detector_needs_a_stem_run(setup):
    client, potential, _, _ = setup
    assert client.post(f"/api/plugins/abtem/stems/{potential}/detectors", json={"inner": 1, "outer": 2}).status_code == 404


def test_post_processing_adds_an_image_under_the_run(setup):
    client, potential, project, seen = setup
    _, datasets, run = _run(client, potential)
    haadf = next(d for d in datasets.values() if d["parent_id"] == run["id"] and d["plugin"]["label"] == "HAADF")
    r = client.post(f"/api/plugins/abtem/stem-images/{haadf['id']}/post", json={"interpolate": 0.1, "source_size": 0.5, "dose": 1e5, "seed": 3})
    assert r.status_code == 200, r.text
    made = {d["id"]: d for d in r.json()["file"]["datasets"]}[r.json()["dataset_id"]]
    assert made["parent_id"] == run["id"] and made["plugin"]["label"] == "HAADF"
    assert made["title"] == "HAADF 90–130 mrad · 0.1 Å, σ 0.5 Å, 100000 e⁻/Å²"
    sent = json.loads(seen.read_text())["request"]
    assert sent["sampling"] == [0.2, 0.3] and sent["interpolate"] == 0.1 and sent["source_size"] == 0.5
    assert sent["dose"] == 1e5 and sent["seed"] == 3
    session = client.app.state.session
    # The worker doubles the [x, y] image; it comes back the way it went.
    np.testing.assert_allclose(session.datasets[made["id"]].signal.data, 2 * session.datasets[haadf["id"]].signal.data)
    assert [a.scale for a in session.datasets[made["id"]].signal.axes_manager.signal_axes] == [0.1, 0.15]
    assert made["plugin"]["settings"]["post"]["dose"] == 1e5


def test_post_processing_tiles_the_image(setup):
    client, potential, _, seen = setup
    _, datasets, run = _run(client, potential)
    haadf = next(d for d in datasets.values() if d["parent_id"] == run["id"] and d["plugin"]["label"] == "HAADF")
    r = client.post(f"/api/plugins/abtem/stem-images/{haadf['id']}/post", json={"tile": [2, 3], "source_size": 0.5})
    assert r.status_code == 200, r.text
    made = {d["id"]: d for d in r.json()["file"]["datasets"]}[r.json()["dataset_id"]]
    assert made["title"] == "HAADF 90–130 mrad · 2 × 3, σ 0.5 Å"
    assert json.loads(seen.read_text())["request"]["tile"] == [2, 3]
    session = client.app.state.session
    original = session.datasets[haadf["id"]].signal.data
    tiled = session.datasets[made["id"]].signal.data
    # Shown [y, x]: 3 times along y, 2 along x, the same pattern repeated.
    assert tiled.shape == (3 * original.shape[0], 2 * original.shape[1])
    np.testing.assert_allclose(tiled, 2 * np.tile(original, (3, 2)))


def test_apply_to_all_detectors_of_the_run(setup):
    client, potential, _, _ = setup
    _, datasets, run = _run(client, potential)
    images = [d for d in datasets.values() if d["parent_id"] == run["id"]]
    haadf = next(d for d in images if d["plugin"]["label"] == "HAADF")
    siblings = client.get(f"/api/plugins/abtem/stem-images/{haadf['id']}/siblings").json()["images"]
    assert {s["id"] for s in siblings} == {d["id"] for d in images} and siblings[0]["id"] == haadf["id"]

    r = client.post(f"/api/plugins/abtem/stem-images/{haadf['id']}/post-all", json={"tile": [2, 2], "dose": 1e5, "seed": 7})
    assert r.status_code == 200, r.text
    made = {d["id"]: d for d in r.json()["file"]["datasets"]}
    new = [made[i] for i in r.json()["dataset_ids"]]
    assert len(new) == len(images)
    # One per detector image, under the run, its own title; this image's first.
    assert [n["plugin"]["settings"]["from"] for n in new][0] == haadf["id"]
    assert {n["plugin"]["settings"]["from"] for n in new} == {d["id"] for d in images}
    assert all(n["parent_id"] == run["id"] and n["title"].endswith("· 2 × 2, 100000 e⁻/Å²") for n in new)
    # Independent noise: a seed each, this image's the one given.
    seeds = [n["plugin"]["settings"]["post"]["seed"] for n in new]
    assert seeds == list(range(7, 7 + len(new)))

    # A post-processed image has no siblings to apply to.
    post = new[0]["id"]
    assert client.get(f"/api/plugins/abtem/stem-images/{post}/siblings").json() == {"images": []}
    assert client.post(f"/api/plugins/abtem/stem-images/{post}/post-all", json={"source_size": 0.3}).status_code == 422
    # Siblings stay the detector images (not the ones just made).
    again = client.get(f"/api/plugins/abtem/stem-images/{haadf['id']}/siblings").json()["images"]
    assert len(again) == len(images)


def test_preview_is_the_processed_image_not_kept(setup):
    client, potential, _, _ = setup
    _, datasets, run = _run(client, potential)
    haadf = next(d for d in datasets.values() if d["parent_id"] == run["id"] and d["plugin"]["label"] == "HAADF")
    session = client.app.state.session
    before = len(session.datasets)
    body = {"tile": [2, 1], "dose": 1e6, "seed": 1}
    r = client.post(f"/api/plugins/abtem/stem-images/{haadf['id']}/preview", json=body)
    assert r.status_code == 200, r.text
    shape = [int(n) for n in r.headers["X-Array-Shape"].split(",")]
    meta = json.loads(r.headers["X-Array-Meta"])
    assert meta == {"sampling": [0.1, 0.15], "counts": True}
    preview = np.frombuffer(r.content, "<f4").reshape(shape)
    assert len(session.datasets) == before  # nothing made
    # As the applied image shows it.
    made = client.post(f"/api/plugins/abtem/stem-images/{haadf['id']}/post", json=body).json()["dataset_id"]
    np.testing.assert_allclose(preview, session.datasets[made].signal.data)


@pytest.mark.parametrize("bad", [
    {}, {"source_size": -1}, {"dose": -1}, {"interpolate": -0.1}, {"tile": [1, 1]}, {"tile": [0, 2]},
    {"tile": [65, 1]}, {"tile": [2]},
    # Too large once interpolated: 0.2 Å to 0.0001 Å.
    {"interpolate": 0.0001},
])
def test_post_processing_needs_a_step(setup, bad):
    client, potential, _, _ = setup
    _, datasets, run = _run(client, potential)
    image = next(d for d in datasets.values() if d["parent_id"] == run["id"])
    assert client.post(f"/api/plugins/abtem/stem-images/{image['id']}/post", json=bad).status_code == 422


def test_post_processing_needs_a_stem_image(setup):
    client, potential, _, _ = setup
    assert client.post(f"/api/plugins/abtem/stem-images/{potential}/post", json={"source_size": 0.3}).status_code == 404


def test_run_survives_reopening_the_project(setup):
    client, potential, project, _ = setup
    _, datasets, run = _run(client, potential)
    again = Session()
    open_project(again, project / "project.hspy")
    assert again.datasets[run["id"]].kind is DatasetKind.ITEM
    assert again.datasets[run["id"]].plugin["settings"]["max_angle"] == 131.0
    children = [d for d in again.datasets.values() if d.parent_id == run["id"]]
    assert sorted(d.plugin["label"] for d in children) == ["ABF", "BF", "HAADF"]
    assert all(d.kind is DatasetKind.IMAGE for d in children)

    # A detector can be added to the reopened run, from its polar data.
    reopened = TestClient(create_app(again, plugins=[abtem]))
    r = reopened.post(f"/api/plugins/abtem/stems/{run['id']}/detectors", json={"name": "ADF", "inner": 20, "outer": 60})
    assert r.status_code == 200, r.text


def test_failed_run_adds_nothing(setup):
    client, potential, project, _ = setup
    before = len(client.get("/api/files").json()[0]["datasets"])
    done = _wait(client, client.post(_url(potential), json=_body(energy_kv=99)).json())
    assert done["status"] == "failed" and "on purpose" in done["error"]
    assert len(client.get("/api/files").json()[0]["datasets"]) == before
    assert all(p.name.startswith(".tmp-") for p in (project / "runs").iterdir())


def test_one_run_at_a_time_on_a_potential(setup):
    client, potential, project, _ = setup
    job = client.post(_url(potential), json=_body(energy_kv=98)).json()
    assert client.post(_url(potential), json=_body()).status_code == 409
    assert client.get(_url(potential)).json()["job"]["id"] == job["id"]
    client.post(f"/api/jobs/{job['id']}/cancel")
    assert _wait(client, job)["status"] == "cancelled"


GPU = {"card": "NVIDIA GeForce RTX 3060 Ti", "driver": "621.01", "memory": 8 * 1024**3, "free": 7 * 1024**3, "installed": True, "error": None}


def test_run_on_the_gpu(setup, monkeypatch):
    client, potential, project, seen = setup
    monkeypatch.setattr(engine, "gpu", lambda: None)
    r = client.post(_url(potential), json=_body(device="gpu"))
    assert r.status_code == 409 and "Set up the GPU" in r.json()["detail"]
    monkeypatch.setattr(engine, "gpu", lambda: {**GPU, "installed": False})
    assert client.post(_url(potential), json=_body(device="gpu")).status_code == 409
    # Too little memory free on the card: refused before a run.
    monkeypatch.setattr(engine, "gpu", lambda: {**GPU, "free": 100})
    r = client.post(_url(potential), json=_body(device="gpu"))
    assert r.status_code == 422 and "GPU memory" in r.json()["detail"]
    assert list((project / "runs").iterdir()) == [] and not seen.exists()
    monkeypatch.setattr(engine, "gpu", lambda: GPU)
    _, _, run = _run(client, potential, device="gpu")
    assert json.loads(seen.read_text())["device"] == "gpu"
    assert run["plugin"]["settings"]["device"] == "gpu"
    _run(client, potential)
    assert json.loads(seen.read_text())["device"] == "cpu"


def test_gpu_batches_fit_the_card():
    import importlib.util

    spec = importlib.util.spec_from_file_location("worker_stem", engine.WORKER_DIR / "stem.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    free = int(6.7e9)
    for n in (640, 1280, 2560):
        batch = worker._gpu_batch(100_000, (n, n), free)
        assert 1 <= batch <= worker.GPU_BATCH
        assert (worker.GPU_FIXED + worker.GPU_PER_POSITION * batch) * n * n * 8 <= free
    assert worker._gpu_batch(100_000, (640, 640), free) == worker.GPU_BATCH
    assert worker._gpu_batch(100_000, (4096, 4096), free // 4) == 1  # never none
    assert worker._gpu_batch(40, (64, 64), free) == 2  # small scans still show progress
    # The least the app asks for holds one position.
    assert stem.gpu_bytes([640, 640], 0) >= (worker.GPU_FIXED + worker.GPU_PER_POSITION) * 640 * 640 * 8
