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
from si_viewer.plugins import PluginContext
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
        if message["command"] == "stem-integrate" and request.get("segmented"):
            p = np.stack([np.load(pathlib.Path(request["pieces"], "pieces", f"{{k:04d}}-0001.npy")) for k in request["frames"]])
            out = encode([p[..., r, s] for r in range(p.shape[-2]) for s in range(p.shape[-1])])
        elif message["command"] == "stem-integrate":
            p = np.load(request["polar"]) if "polar" in request else np.stack(
                [np.load(pathlib.Path(request["pieces"], "pieces", f"{{k:04d}}-0001.npy")) for k in request["frames"]])
            out = encode([p[..., int(i):int(o)].sum(axis=-1) for i, o in request["limits"]])
        elif message["command"] == "ctf":
            array = np.zeros((4, 4), np.complex64)
            out = {{"image": base64.b64encode(array.tobytes()).decode(), "image_shape": [4, 4], "image_step": [0.1, 0.1]}}
        elif message["command"] == "probe":
            # Coherent: 1 in the top row; effective: 2 (so tests tell them apart).
            one = np.zeros((4, 6), np.float32); one[:, 0] = 1
            enc = lambda a: base64.b64encode(a.tobytes()).decode()
            sizes = {{"fwhm": 0.5, "d50": 0.8}}
            out = {{"shape": [4, 6], "image_sampling": 0.1, "sampling": 0.05, "extent": 10.0, "wavelength": 0.02,
                    "coherent": enc(one), "effective": enc(2 * one), "wave": enc(one.astype(np.complex64)), "radial": {{"coherent": [1, 0.5], "effective": [1, 0.6]}},
                    "sizes": {{"coherent": sizes, "effective": sizes}}, "request": request}}
        else:
            # Doubled (tiled); a stack frame by frame, each variant (a sweep's combination) adding dose / 1e5 + σ.
            loaded = np.load(request["image"])
            variants = request.get("variants")
            frames = [np.tile(f, request.get("tile") or [1, 1]) * 2 + (v["dose"] or 0) / 1e5 + (v["source_size"] or 0)
                      for f in (loaded if loaded.ndim == 3 else loaded[None]) for v in (variants or [{{"dose": 0, "source_size": 0}}])]
            out = {{**encode([np.stack(frames) if loaded.ndim == 3 or variants else frames[0]]), "sampling": [s / 2 for s in request["sampling"]]}}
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
# With a sweep (``lenses``) the data have a leading axis: combination c holds (c + 1) times the single scan's.
sweep = "lenses" in request


def swept(a):
    return np.stack([(c + 1) * a for c in range(len(request["lenses"]))]) if sweep else a



def scans(a, **scan):
    # Each combination's scan kept as it is made, those kept before not made again. At 97 kV
    # the worker stops for good after two new ones, as long as some are left.
    if not request.get("resumable"):
        return
    (folder / "pieces").mkdir(exist_ok=True)
    (folder / "scan.json").write_text(json.dumps({{
        "shape": list(a.shape[1:]), "scan_sampling": [0.2, 0.3], "scan_extent": [0.6, 0.6], "positions": X * Y, "gpts": [4, 3], "abtem": "1.0.11", **scan}}))
    new = 0
    for c, one in enumerate(a):
        file = folder / "pieces" / f"{{c:04d}}-0001.npy"
        if file.exists():
            continue
        if new == 2 and request["energy"] == 97e3:
            time.sleep(60)
        np.save(file, one)
        new += 1
        print(json.dumps({{"progress": (c + 1) / len(a), "piece": [c, 1]}}), flush=True)


if request.get("detector") == "segmented":
    seg = request["segmented"]
    n = seg["rings"] * seg["segments"]
    # Segment k holds k + 1 everywhere (so tests can tell them apart).
    segments = np.stack([np.full((X, Y), k + 1, np.float32) for k in range(n)], axis=-1).reshape(X, Y, seg["rings"], seg["segments"])
    scans(swept(segments))
    np.save(folder / "segments.npy", swept(segments))
    np.save(folder / "images.npy", np.stack([swept(np.full((X, Y), k + 1, np.float32)) for k in range(n)]))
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
p = swept(polar())
scans(p, step=1.0, max_angle=131.0)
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


def test_a_segmented_run_makes_a_stack_of_its_segments(setup):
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
    # One stack under the run (shown): a frame per segment, ring by ring.
    (stack,) = [d for d in datasets.values() if d["parent_id"] == run["id"]]
    assert done["result"]["dataset_id"] == stack["id"]
    assert stack["title"] == "Segments 2 × 4, 10–40 mrad" and stack["plugin"]["label"] == "Segments" and stack["kind"] == "stack"
    (axis,) = stack["plugin"]["stack"]["sweep"]
    assert axis["param"] == "segment" and axis["values"] == list(range(8)) and axis["labels"] == ["1A", "1B", "1C", "1D", "2A", "2B", "2C", "2D"]
    session = client.app.state.session
    # Frame k is the worker's k-th segment (it holds k + 1).
    assert [float(f.mean()) for f in session.datasets[stack["id"]].signal.data] == [1, 2, 3, 4, 5, 6, 7, 8]
    folder = project / s["run"]
    assert (folder / "segments.npy").is_file() and not (folder / "polar.npy").exists()
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["outputs"] == {"segments": "segments.npy"} and len(manifest["axes"]["segments"]) == 8
    # No polar data to generate annuli from.
    r = client.post(f"/api/plugins/abtem/stems/{run['id']}/detectors", json={"name": "HAADF", "inner": 90, "outer": 130})
    assert r.status_code == 422

    # Four quadrants per ring: the layout recorded as a microscope records its
    # segments, so the DPC process finds them (the first ring's) and the
    # detector's orientation: A − C along 45° + 45° rotation, rows down: θ = −90° = 270°, mirrored.
    det = session.datasets[stack["id"]].signal.metadata.Acquisition_instrument.TEM.Detector
    assert [list(f) for f in det.frame_segments] == [[k] for k in range(8)] and det.rotation == 270 and det.mirror is True
    assert det.frame_titles[5] == "Segment 2B 25–40 mrad, 135–225°"
    assert stack["detector"]["frames"] == [[k] for k in range(8)]
    info = client.get(f"/api/datasets/{stack['id']}/dpc").json()
    assert [c["id"] for c in info["candidates"]] == [f"{stack['id']}#{k}" for k in range(8)]
    assert info["candidates"][0]["title"] == "Segment 1A 10–25 mrad, 45–135°"
    assert info["choice"] == {k: f"{stack['id']}#{i}" for i, k in enumerate("ABCD")}
    assert info["recorded"] == {"theta": 270, "mirror": True}
    made = client.post("/api/dpc", json={"inputs": info["choice"], "theta": 270, "mirror": True})
    assert made.status_code == 200, made.text
    # DPC and iDPC under the stack.
    ids = made.json()["ids"]
    assert session.datasets[ids["colour"]].parent_id == stack["id"] and session.datasets[ids["idpc"]].parent_id == stack["id"]
    assert session.datasets[ids["colour"]].title == "DPC" and session.datasets[ids["colour"]].kind is DatasetKind.IMAGE
    # The second ring, from its frames.
    second = {k: f"{stack['id']}#{i + 4}" for i, k in enumerate("ABCD")}
    assert client.post("/api/dpc", json={"inputs": second}).json()["ids"]["colour"] != ids["colour"]

    # Processed: a Segments stack under it, with the record; it is the only one to "apply to all" and is not processed again.
    assert client.get(f"/api/plugins/abtem/stem-images/{stack['id']}/siblings").json()["images"] == [{"id": stack["id"], "title": stack["title"]}]
    r = client.post(f"/api/plugins/abtem/stem-images/{stack['id']}/post-all", json={"dose": 1e5, "seed": 3})
    assert r.status_code == 200, r.text
    (noisy,) = r.json()["dataset_ids"]
    p = session.datasets[noisy]
    assert p.parent_id == stack["id"] and p.plugin["label"] == "Segments" and p.plugin["stack"]["sweep"] == stack["plugin"]["stack"]["sweep"]
    assert client.post(f"/api/plugins/abtem/stem-images/{noisy}/post", json={"dose": 1e5}).status_code == 422
    det = p.signal.metadata.Acquisition_instrument.TEM.Detector
    assert [list(f) for f in det.frame_segments] == [[k] for k in range(8)] and det.rotation == 270 and det.mirror is True
    info = client.get(f"/api/datasets/{noisy}/dpc").json()
    assert info["choice"] == {k: f"{noisy}#{i}" for i, k in enumerate("ABCD")}
    again = client.post("/api/dpc", json={"inputs": info["choice"], "theta": 270, "mirror": True}).json()["ids"]
    assert session.datasets[again["colour"]].parent_id == noisy and session.datasets[again["idpc"]].title.startswith("iDPC · ")

    # The post-processing's own sweep goes before the segment axis: frames [dose, segment].
    r = client.post(f"/api/plugins/abtem/stem-images/{stack['id']}/post", json={"sweep": {"dose": {"start": 1e5, "stop": 2e5, "step": 1e5}}})
    assert r.status_code == 200, r.text
    swept = session.datasets[r.json()["dataset_id"]]
    assert [a["param"] for a in swept.plugin["stack"]["sweep"]] == ["dose", "segment"] and swept.signal.data.shape[0] == 16
    original = session.datasets[stack["id"]].signal.data
    np.testing.assert_allclose(swept.signal.data, np.stack([2 * f + d for d in (1, 2) for f in original]))
    info = client.get(f"/api/datasets/{swept.id}/dpc").json()
    made = client.post("/api/dpc", json={"inputs": info["choice"]}).json()["ids"]
    out = session.datasets[made["idpc"]]
    assert out.kind is DatasetKind.STACK and out.signal.data.shape[0] == 2 and out.plugin["stack"]["sweep"][0]["param"] == "dose"

    # Reopened: the labels, and the layout the DPC choice is made from.
    reopened = Session()
    open_project(reopened, project / "project.hspy")
    assert reopened.datasets[stack["id"]].plugin["stack"]["sweep"][0]["labels"][5] == "2B"
    info = TestClient(create_app(reopened, plugins=[abtem])).get(f"/api/datasets/{swept.id}/dpc").json()
    assert info["choice"] == {k: f"{swept.id}#{i}" for i, k in enumerate("ABCD")}


def test_other_segment_counts_are_not_quadrants(setup):
    client, potential, _, _ = setup
    seg = {"inner": 10, "outer": 40, "rings": 1, "segments": 6}
    done = _wait(client, client.post(_url(potential), json={"detector": "segmented", "segmented": seg}).json())
    assert done["status"] == "done", done["error"]
    (stack,) = [d for d in done["result"]["file"]["datasets"] if d["plugin"] and d["plugin"].get("label") == "Segments"]
    assert stack["detector"] is None and stack["title"] == "Segments 1 × 6, 10–40 mrad"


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
    # The coherent probe is its complex wave ψ (phase as colour); the effective one an intensity.
    assert np.iscomplexobj(session.datasets[psf["id"]].signal.data) and psf["complex"] is False
    assert session.datasets[psf["id"]].plugin["colormap"] == "phase"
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


def test_post_processing_adds_a_plain_image_under_the_image(setup):
    client, potential, project, seen = setup
    _, datasets, run = _run(client, potential)
    haadf = next(d for d in datasets.values() if d["parent_id"] == run["id"] and d["plugin"]["label"] == "HAADF")
    r = client.post(f"/api/plugins/abtem/stem-images/{haadf['id']}/post", json={"interpolate": 0.1, "source_size": 0.5, "dose": 1e5, "seed": 3})
    assert r.status_code == 200, r.text
    made = {d["id"]: d for d in r.json()["file"]["datasets"]}[r.json()["dataset_id"]]
    # Under the image the simulation made, a plain image (no badge of its own, not processed again).
    assert made["parent_id"] == haadf["id"] and "label" not in made["plugin"]
    assert made["plugin"]["settings"]["result"] == "stem-image-processed"
    assert made["title"] == "HAADF 90–130 mrad · 0.1 Å, σ 0.5 Å, 100000 e⁻/Å²"
    again = client.post(f"/api/plugins/abtem/stem-images/{made['id']}/post", json={"dose": 1e5})
    assert again.status_code == 422 and "Already processed" in again.text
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
    # One per detector image, under that image, its own title; this image's first.
    assert [n["plugin"]["settings"]["from"] for n in new][0] == haadf["id"]
    assert {n["plugin"]["settings"]["from"] for n in new} == {d["id"] for d in images}
    assert all(n["parent_id"] == n["plugin"]["settings"]["from"] and n["title"].endswith("· 2 × 2, 100000 e⁻/Å²") for n in new)
    # Independent noise: a seed each, this image's the one given.
    seeds = [n["plugin"]["settings"]["post"]["seed"] for n in new]
    assert seeds == list(range(7, 7 + len(new)))

    # A post-processed image is a plain image: nothing to apply to.
    post = new[0]["id"]
    assert client.get(f"/api/plugins/abtem/stem-images/{post}/siblings").status_code == 422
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


def test_a_swept_ctf_with_prism_is_one_run(setup):
    client, potential, project, seen = setup
    _, _, run = _run(client, potential, ctf=_swept_ctf(client), algorithm="prism", tile=[2, 2])
    sent = json.loads(seen.read_text())
    assert sent["algorithm"] == "prism" and len(sent["lenses"]) == 6
    assert run["title"] == "STEM 200 kV, Δf 0 to 20 Å × Cs 5 to 10 µm, PRISM"
    assert np.load(project / run["plugin"]["settings"]["run"] / "polar.npy").shape[0] == 6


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
    assert worker._gpu_batch(worker.GPU_SUMS * worker.GPU_TASKS, (320, 320), free, worker.GPU_SUMS) == worker.GPU_SUMS
    # PRISM's matrix is there once on the GPU, twice on the processor.
    wide = (300, 30, (480, 480), (0.0489, 0.0489), 1)
    assert 3e9 < stem.prism_bytes(*wide, "gpu") - stem.GPU_PROPAGATION == pytest.approx(stem.prism_bytes(*wide) / 2)
    # The least the app asks for holds one position.
    assert stem.gpu_bytes([640, 640], 0) >= (worker.GPU_FIXED + worker.GPU_PER_POSITION) * 640 * 640 * 8


# --- Parameter sweeps (sweeps milestone 3) ---------------------------------------------------------------------------

SWEPT = {"defocus": {"start": 0, "stop": 20, "step": 10}, "cs_um": {"start": 5, "stop": 10, "step": 5}}  # 3 × 2 = 6, Cs fastest


def _swept_ctf(client, sweep=SWEPT, **lens):
    file_id = client.get("/api/files").json()[0]["id"]
    return client.post(f"/api/plugins/abtem/projects/{file_id}/ctfs", json={"energy_kv": 200, "semiangle": 25, "sweep": sweep, **lens}).json()["dataset_id"]


def _frames(client, dataset_id):
    """A stack's frames as shown ([y (down), x]), each as the worker's [x, y] single value at (x = 0, y = 1): the top row's first."""
    return client.app.state.session.datasets[dataset_id].signal.data


def test_a_swept_ctf_scans_every_combination(setup):
    client, potential, project, seen = setup
    ctf = _swept_ctf(client)
    done, datasets, run = _run(client, potential, ctf=ctf)
    sent = json.loads(seen.read_text())
    # A lens per combination, the last setting varying fastest; the scan's convergence is the first's.
    assert [(l["defocus"], l["cs"]) for l in sent["lenses"]] == [(f, c) for f in (0, 10, 20) for c in (5e4, 1e5)]
    assert all(l["semiangle"] == 25 and l["c5"] == 0 and l["c12"] == 0 for l in sent["lenses"])
    s = run["plugin"]["settings"]
    assert [a["param"] for a in s["sweep"]] == ["defocus", "cs_um"] and [len(a["values"]) for a in s["sweep"]] == [3, 2]
    assert s["ctf_settings"]["sweep"]["defocus"] == {"start": 0, "stop": 20, "step": 10} and s["gpts"] == [3, 2] and s["bins"] == 131
    assert run["title"] == "STEM 200 kV, Δf 0 to 20 Å × Cs 5 to 10 µm"
    folder = project / s["run"]
    assert np.load(folder / "polar.npy").shape == (6, 3, 2, 131)
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["axes"]["order"] == ["combination", "x", "y", "radial"] and manifest["axes"]["sweep"] == s["sweep"]

    # Every detector image is a stack of the combinations; frame k is that combination's image.
    images = [d for d in datasets.values() if d["parent_id"] == run["id"]]
    assert sorted(d["plugin"]["label"] for d in images) == ["ABF", "BF", "HAADF"]
    haadf = next(d for d in images if d["plugin"]["label"] == "HAADF")
    assert haadf["kind"] == "stack" and haadf["plugin"]["stack"]["sweep"] == s["sweep"] and haadf["plugin"]["stack"]["frame"] == "Combination"
    data = _frames(client, haadf["id"])
    assert data.shape == (6, 2, 3)
    for k in range(6):
        for x in range(3):
            for y in range(2):
                assert data[k, 1 - y, x] == pytest.approx((k + 1) * 40 * (1 + 10 * x + 100 * y))

    # Generate image afterwards: the same, from the saved polar data (which has the leading axis).
    r = client.post(f"/api/plugins/abtem/stems/{run['id']}/detectors", json={"name": "ADF", "inner": 30, "outer": 100})
    assert r.status_code == 200, r.text
    made = {d["id"]: d for d in r.json()["file"]["datasets"]}[r.json()["dataset_id"]]
    assert made["kind"] == "stack" and made["plugin"]["stack"]["sweep"] == s["sweep"] and made["title"] == "ADF 30–100 mrad"
    data = _frames(client, made["id"])
    assert [float(f[0, 0]) for f in data] == pytest.approx([(k + 1) * 70 * 101 for k in range(6)])
    # Its source size blurs them all (here the fake worker ignores it); the CTF's one is recorded.
    assert json.loads(seen.read_text())["request"]["polar"].endswith("polar.npy")


def test_a_swept_run_survives_reopening_the_project(setup):
    client, potential, project, _ = setup
    _, datasets, run = _run(client, potential, ctf=_swept_ctf(client))
    again = Session()
    open_project(again, project / "project.hspy")
    haadf = next(d for d in again.datasets.values() if d.parent_id == run["id"] and d.plugin["label"] == "HAADF")
    assert haadf.kind is DatasetKind.STACK and haadf.plugin["stack"]["sweep"] == run["plugin"]["settings"]["sweep"]
    reopened = TestClient(create_app(again, plugins=[abtem]))
    r = reopened.post(f"/api/plugins/abtem/stems/{run['id']}/detectors", json={"name": "ADF", "inner": 20, "outer": 60})
    assert r.status_code == 200 and again.datasets[r.json()["dataset_id"]].signal.data.shape == (6, 2, 3)


def test_a_swept_aperture_scans_at_the_widest_sampling(setup):
    client, potential, _, seen = setup
    ctf = _swept_ctf(client, sweep={"semiangle": {"start": 20, "stop": 30, "step": 10}}, semiangle=None)
    _, _, run = _run(client, potential, ctf=ctf)
    sent = json.loads(seen.read_text())
    assert [l["semiangle"] for l in sent["lenses"]] == [20, 30]
    assert sent["scan_sampling"] == pytest.approx(wavelength(200) * 1000 / (4 * 30))
    # A sweep reaching beyond what the sampling allows (131 mrad at 300 kV; 200 kV: less).
    wide = _swept_ctf(client, sweep={"semiangle": {"start": 20, "stop": 200, "step": 60}}, semiangle=None)
    r = client.post(_url(potential), json=_body(ctf=wide))
    assert r.status_code == 422 and "mrad" in r.json()["detail"]


def test_a_sweep_multiplies_the_size_and_cannot_be_pixelated_or_a_spread(setup, monkeypatch):
    client, potential, project, seen = setup
    ctf = _swept_ctf(client)
    # One combination's polar data is 4008 bytes here (2 × 3 positions × 167 bins): six are too much.
    monkeypatch.setattr(PluginContext, "max_result_bytes", 5000)
    single = _swept_ctf(client, sweep={})
    r = client.post(_url(potential), json={"ctf": single})
    assert r.status_code == 200, r.json()
    _wait(client, r.json())
    r = client.post(_url(potential), json={"ctf": ctf})
    assert r.status_code == 422 and "× 6 combinations" in r.json()["detail"] and "GB" in r.json()["detail"]
    monkeypatch.undo()
    r = client.post(_url(potential), json={"ctf": ctf, "detector": "pixelated", "pixelated": {"max_angle": 100}})
    assert r.status_code == 422 and r.json()["detail"] == "CTF 200 kV has a sweep: not yet for a pixelated detector"
    spread = _swept_ctf(client, sweep={"focal_spread": {"start": 0, "stop": 10, "step": 5}})
    r = client.post(_url(potential), json={"ctf": spread})
    assert r.status_code == 422 and "focal spread" in r.json()["detail"]


def test_a_swept_segmented_run_makes_a_stack_of_combination_and_segment(setup):
    client, potential, project, seen = setup
    seg = {"inner": 10, "outer": 40, "rings": 1, "segments": 4, "rotation": 45}
    done = _wait(client, client.post(_url(potential), json={"detector": "segmented", "segmented": seg, "ctf": _swept_ctf(client)}).json())
    assert done["status"] == "done", done["error"]
    datasets = {d["id"]: d for d in done["result"]["file"]["datasets"]}
    run = next(d for d in datasets.values() if d["plugin"] and d["plugin"].get("item") == "stem")
    folder = project / run["plugin"]["settings"]["run"]
    assert np.load(folder / "segments.npy").shape == (6, 3, 2, 1, 4)
    (stack,) = [d for d in done["result"]["file"]["datasets"] if d["parent_id"] == run["id"]]
    axes = run["plugin"]["settings"]["sweep"]
    sweep = stack["plugin"]["stack"]["sweep"]
    assert stack["kind"] == "stack" and sweep[:-1] == axes and sweep[-1]["param"] == "segment" and sweep[-1]["labels"] == list("ABCD")
    session = client.app.state.session
    # Frames [combination, segment]: combination c, segment k holds (c + 1)(k + 1).
    assert [float(f.mean()) for f in session.datasets[stack["id"]].signal.data] == [(c + 1) * (k + 1) for c in range(6) for k in range(4)]
    det = session.datasets[stack["id"]].signal.metadata.Acquisition_instrument.TEM.Detector
    assert [list(f) for f in det.frame_segments] == [[0], [1], [2], [3]] and det.rotation == 270 and det.mirror is True
    # DPC from the frames of each segment over the combinations (the core's): a stack under the segments', with the run's axes.
    info = client.get(f"/api/datasets/{stack['id']}/dpc").json()
    assert info["choice"] == {k: f"{stack['id']}#{i}" for i, k in enumerate("ABCD")}
    made = client.post("/api/dpc", json={"inputs": info["choice"], "theta": 270, "mirror": True})
    assert made.status_code == 200, made.text
    colour = session.datasets[made.json()["ids"]["colour"]]
    assert colour.signal.data.shape == (6, 2, 3) and colour.parent_id == stack["id"] and colour.plugin["stack"]["sweep"] == axes


def test_generate_image_can_sweep_the_inner_and_outer_angles(setup):
    client, potential, _, seen = setup
    _, datasets, run = _run(client, potential)
    url = f"/api/plugins/abtem/stems/{run['id']}/detectors"
    r = client.post(url, json={"name": "ADF", "inner": 10, "outer": 50, "sweep": {"inner": {"start": 10, "stop": 30, "step": 10}}})
    assert r.status_code == 200, r.text
    made = {d["id"]: d for d in r.json()["file"]["datasets"]}[r.json()["dataset_id"]]
    assert made["title"] == "ADF inner 10 to 30, outer 50 mrad" and made["parent_id"] == run["id"] and made["kind"] == "stack"
    axes = made["plugin"]["stack"]["sweep"]
    assert [(a["param"], a["name"], a["units"], a["values"]) for a in axes] == [("inner", "Inner", "mrad", [10, 20, 30])]
    assert made["plugin"]["stack"]["frame"] == "Inner"
    assert json.loads(seen.read_text())["request"]["limits"] == [[10, 50], [20, 50], [30, 50]]
    data = client.app.state.session.datasets[made["id"]].signal.data
    assert data.shape == (3, 2, 3) and [float(f[0, 0]) for f in data] == [(50 - i) * 101 for i in (10, 20, 30)]
    # The run's detectors list holds it, with its range.
    listed = client.get(url).json()["detectors"]
    assert next(d for d in listed if d["dataset_id"] == made["id"])["sweep"]["inner"]["stop"] == 30

    # Both: every combination (inner fastest last: outer varies fastest).
    r = client.post(url, json={"name": "Both", "inner": 10, "outer": 60, "sweep": {
        "inner": {"start": 10, "stop": 20, "step": 10}, "outer": {"start": 60, "stop": 80, "step": 10}}})
    assert r.status_code == 200, r.text
    assert json.loads(seen.read_text())["request"]["limits"] == [[10, 60], [10, 70], [10, 80], [20, 60], [20, 70], [20, 80]]
    both = client.app.state.session.datasets[r.json()["dataset_id"]]
    assert both.signal.data.shape == (6, 2, 3) and both.title == "Both inner 10 to 20, outer 60 to 80 mrad"
    assert [a["name"] for a in both.plugin["stack"]["sweep"]] == ["Inner", "Outer"]


@pytest.mark.parametrize("sweep", [
    {"inner": {"start": 10, "stop": 10, "step": 5}},  # one value
    {"inner": {"start": 10, "stop": 60, "step": 10}},  # 60 is not below the outer angle, 50
    {"outer": {"start": 100, "stop": 140, "step": 20}},  # beyond the 131 mrad the run holds (a 422 of the route)
    {"inner": {"start": 0, "stop": 50, "step": 0.5}},  # 101 combinations
    {"inner": {"start": 10, "stop": 20, "step": 0}},
    {"dose": {"start": 10, "stop": 20, "step": 5}},  # not a detector setting
])
def test_a_bad_detector_sweep_is_refused(setup, sweep):
    client, potential, _, _ = setup
    _, _, run = _run(client, potential)
    before = len(client.get("/api/files").json()[0]["datasets"])
    r = client.post(f"/api/plugins/abtem/stems/{run['id']}/detectors", json={"name": "X", "inner": 10, "outer": 50, "sweep": sweep})
    assert r.status_code == 422
    assert len(client.get("/api/files").json()[0]["datasets"]) == before


def test_a_detector_sweep_on_a_swept_run_adds_its_axis_after_the_runs(setup):
    client, potential, _, seen = setup
    _, _, run = _run(client, potential, ctf=_swept_ctf(client))
    r = client.post(f"/api/plugins/abtem/stems/{run['id']}/detectors", json={
        "name": "ADF", "inner": 10, "outer": 50, "sweep": {"inner": {"start": 10, "stop": 30, "step": 10}}})
    assert r.status_code == 200, r.text
    made = client.app.state.session.datasets[r.json()["dataset_id"]]
    assert [a["param"] for a in made.plugin["stack"]["sweep"]] == ["defocus", "cs_um", "inner"]
    # [combination, inner] C order: combination c, inner i: (c + 1) × (50 − i) × 101.
    data = made.signal.data
    assert data.shape == (18, 2, 3)
    assert [float(f[0, 0]) for f in data] == pytest.approx([(c + 1) * (50 - i) * 101 for c in range(6) for i in (10, 20, 30)])


def test_post_processing_sweeps_the_dose_and_the_source_size(setup):
    client, potential, _, seen = setup
    _, datasets, run = _run(client, potential)
    haadf = next(d for d in datasets.values() if d["parent_id"] == run["id"] and d["plugin"]["label"] == "HAADF")
    session = client.app.state.session
    url = f"/api/plugins/abtem/stem-images/{haadf['id']}/post"
    r = client.post(url, json={"seed": 3, "sweep": {"dose": {"start": 1e5, "stop": 3e5, "step": 1e5}}})
    assert r.status_code == 200, r.text
    made = {d["id"]: d for d in r.json()["file"]["datasets"]}[r.json()["dataset_id"]]
    assert made["kind"] == "stack" and made["parent_id"] == haadf["id"] and "label" not in made["plugin"]
    assert made["title"] == "HAADF 90–130 mrad · Dose 100000 to 300000 e⁻/Å²"
    assert [(a["param"], a["name"], a["units"]) for a in made["plugin"]["stack"]["sweep"]] == [("dose", "Dose", "e⁻/Å²")]
    sent = json.loads(seen.read_text())["request"]
    assert sent["variants"] == [{"source_size": None, "dose": d} for d in (1e5, 2e5, 3e5)] and sent["seed"] == 3
    original = session.datasets[haadf["id"]].signal.data
    out = session.datasets[made["id"]].signal
    assert out.data.shape == (3, *original.shape)
    # The fake worker doubles and adds dose / 1e5, so each frame is told by its dose.
    np.testing.assert_allclose(out.data, np.stack([2 * original + d for d in (1, 2, 3)]))
    assert out.metadata.Signal.quantity == "Counts per pixel" and made["plugin"]["settings"]["post"]["sweep"]["dose"]["step"] == 1e5

    # Both settings: the blur first (slower), then the dose.
    r = client.post(url, json={"sweep": {
        "dose": {"start": 1e5, "stop": 2e5, "step": 1e5}, "source_size": {"start": 0.5, "stop": 1.5, "step": 0.5}}})
    both = {d["id"]: d for d in r.json()["file"]["datasets"]}[r.json()["dataset_id"]]
    assert [a["param"] for a in both["plugin"]["stack"]["sweep"]] == ["source_size", "dose"]
    assert both["title"] == "HAADF 90–130 mrad · σ 0.5 to 1.5 Å, Dose 100000 to 200000 e⁻/Å²"
    variants = json.loads(seen.read_text())["request"]["variants"]
    assert [(v["source_size"], v["dose"]) for v in variants] == [(s, d) for s in (0.5, 1, 1.5) for d in (1e5, 2e5)]
    assert session.datasets[both["id"]].signal.data.shape == (6, *original.shape)
    # Its frames are told by σ + dose / 1e5: the fourth is σ 1, dose 2e5.
    np.testing.assert_allclose(session.datasets[both["id"]].signal.data[3], 2 * original + 1.0 + 2)

    # The preview of a sweep is its first values: one image (the fake worker adds nothing for a plain dose).
    r = client.post(f"/api/plugins/abtem/stem-images/{haadf['id']}/preview", json={"sweep": {"dose": {"start": 1e5, "stop": 3e5, "step": 1e5}}})
    assert r.status_code == 200 and r.headers["X-Array-Shape"] == ",".join(map(str, original.shape))
    assert json.loads(r.headers["X-Array-Meta"])["counts"] is True
    assert json.loads(seen.read_text())["request"]["dose"] == 1e5 and "variants" not in json.loads(seen.read_text())["request"]
    np.testing.assert_allclose(np.frombuffer(r.content, "<f4").reshape(original.shape), 2 * original)


@pytest.mark.parametrize("sweep", [
    {"dose": {"start": 1e5, "stop": 1e5, "step": 1}},  # one value
    {"dose": {"start": 0, "stop": 2e12, "step": 1e12}},  # beyond the dose allowed
    {"dose": {"start": 0, "stop": 1e5, "step": 5e4}},  # a dose of 0: no noise, an intensity among counts
    {"source_size": {"start": 0, "stop": 20, "step": 10}},  # beyond 10 Å
    {"dose": {"start": 0, "stop": 100, "step": 1}, "source_size": {"start": 0, "stop": 1, "step": 0.5}},  # 303 combinations
    {"interpolate": {"start": 0.1, "stop": 0.2, "step": 0.1}},  # not a post-processing setting to sweep
])
def test_a_bad_post_processing_sweep_is_refused(setup, sweep):
    client, potential, _, _ = setup
    _, datasets, run = _run(client, potential)
    image = next(d for d in datasets.values() if d["parent_id"] == run["id"])
    assert client.post(f"/api/plugins/abtem/stem-images/{image['id']}/post", json={"sweep": sweep}).status_code == 422


def test_post_processing_a_sweep_stack_processes_each_frame(setup):
    client, potential, _, seen = setup
    _, datasets, run = _run(client, potential, ctf=_swept_ctf(client))
    images = [d for d in datasets.values() if d["parent_id"] == run["id"]]
    haadf = next(d for d in images if d["plugin"]["label"] == "HAADF")
    session = client.app.state.session
    original = session.datasets[haadf["id"]].signal.data  # [6, y, x]
    axes = run["plugin"]["settings"]["sweep"]

    # No sweep of its own: each frame, the same axes.
    r = client.post(f"/api/plugins/abtem/stem-images/{haadf['id']}/post", json={"tile": [2, 1], "seed": 4})
    assert r.status_code == 200, r.text
    made = {d["id"]: d for d in r.json()["file"]["datasets"]}[r.json()["dataset_id"]]
    assert made["kind"] == "stack" and made["plugin"]["stack"]["sweep"] == axes and made["title"].endswith("· 2 × 1")
    assert "variants" not in json.loads(seen.read_text())["request"]
    out = session.datasets[made["id"]].signal.data
    # Tiled twice along x (columns), doubled, frame by frame.
    np.testing.assert_allclose(out, 2 * np.tile(original, (1, 1, 2)))

    # A dose range: the stack's frames, then the doses.
    r = client.post(f"/api/plugins/abtem/stem-images/{haadf['id']}/post", json={"seed": 4, "sweep": {"dose": {"start": 1e5, "stop": 2e5, "step": 1e5}}})
    assert r.status_code == 200, r.text
    made = {d["id"]: d for d in r.json()["file"]["datasets"]}[r.json()["dataset_id"]]
    assert [a["param"] for a in made["plugin"]["stack"]["sweep"]] == ["defocus", "cs_um", "dose"]
    out = session.datasets[made["id"]].signal.data
    assert out.shape == (12, *original.shape[1:])
    np.testing.assert_allclose(out, np.stack([2 * f + d for f in original for d in (1, 2)]))
    # A post-processed stack is a plain stack: not processed again (a second dose would add noise to counts).
    again = client.post(f"/api/plugins/abtem/stem-images/{made['id']}/post", json={"source_size": 0.5})
    assert again.status_code == 422

    # Apply to all: every detector image of the run (stacks), each its own seed.
    r = client.post(f"/api/plugins/abtem/stem-images/{haadf['id']}/post-all", json={"seed": 7, "sweep": {"dose": {"start": 1e5, "stop": 2e5, "step": 1e5}}})
    assert r.status_code == 200, r.text
    new = {d["id"]: d for d in r.json()["file"]["datasets"]}
    assert len(r.json()["dataset_ids"]) == len(images) == 3
    assert all(new[i]["kind"] == "stack" and new[i]["plugin"]["settings"]["post"]["seed"] == 7 + n for n, i in enumerate(r.json()["dataset_ids"]))
    # The preview: one frame of the stack, its first values.
    r = client.post(f"/api/plugins/abtem/stem-images/{haadf['id']}/preview?frame=2", json={"dose": 1e5})
    assert r.status_code == 200
    np.testing.assert_allclose(np.frombuffer(r.content, "<f4").reshape(original.shape[1:]), 2 * original[2])
    assert client.post(f"/api/plugins/abtem/stem-images/{haadf['id']}/preview?frame=6", json={"dose": 1e5}).status_code == 422


def test_a_post_processed_stack_is_limited_in_size(setup, monkeypatch):
    client, potential, _, _ = setup
    _, datasets, run = _run(client, potential)
    image = next(d for d in datasets.values() if d["parent_id"] == run["id"])
    monkeypatch.setattr(PluginContext, "max_result_bytes", 50)
    r = client.post(f"/api/plugins/abtem/stem-images/{image['id']}/post", json={"sweep": {"dose": {"start": 1e5, "stop": 5e5, "step": 1e5}}})
    assert r.status_code == 422 and "GB" in r.json()["detail"]


@pytest.mark.skipif(not engine.python_path(engine.DEFAULT_ENV).exists(), reason="abTEM isn't installed")
def test_real_abtem_swept_scan_matches_one_scan_per_combination(tmp_path, monkeypatch):
    import subprocess

    import ase.build
    import ase.io

    monkeypatch.setenv(engine.ENV_VAR, str(engine.DEFAULT_ENV))
    ase.io.write(tmp_path / "si.xyz", ase.build.bulk("Si", cubic=True), format="extxyz")

    def scan(name, **extra):
        folder = tmp_path / name
        folder.mkdir()
        request = {
            "model": str(tmp_path / "si.xyz"), "sampling": 0.1, "gpts": [56, 56], "slice_thickness": 2.7, "parametrization": "lobato", "projection": "infinite",
            "folder": str(folder), "energy": 200e3, "semiangle": 20, "defocus": 0, "cs": 0, "tile": [1, 1], "start": [0, 0],
            "end": [0.5, 0.5], "scan_sampling": 0.5, "step": 1.0, "detectors": [{"inner": 30, "outer": 80}], "detector": "annular",
            "workers": 2, **extra,
        }
        (folder / "request.json").write_text(json.dumps(request))
        out = subprocess.run(
            [str(engine.python_path()), "-I", str(engine.WORKER), "stem", str(folder / "request.json")], capture_output=True, text=True, check=True,
        ).stdout
        return folder, json.loads(out.strip().splitlines()[-1])["result"]

    lenses = [
        {"semiangle": 20, "defocus": 0, "cs": 0}, {"semiangle": 20, "defocus": 60, "cs": 0},
        {"semiangle": 25, "defocus": 60, "cs": 2e4, "c12": 5, "phi12": 0.3},
    ]
    folder, result = scan("swept", lenses=lenses)
    polar, images = np.load(folder / "polar.npy"), np.load(folder / "images.npy")
    assert polar.shape[0] == 3 and polar.shape[1:3] == (6, 6) and result["shape"] == list(polar.shape[1:])
    assert images.shape == (1, 3, 6, 6)
    # Segmented, with the source's blur: a leading combination axis on the segments and on each segment's images.
    seg = {"detector": "segmented", "segmented": {"inner": 10, "outer": 40, "rings": 1, "segments": 4, "rotation": 0}, "source_size": 0.3}
    folder_seg, result_seg = scan("seg", lenses=lenses, **seg)
    segments, seg_images = np.load(folder_seg / "segments.npy"), np.load(folder_seg / "images.npy")
    assert segments.shape == (3, 6, 6, 1, 4) and seg_images.shape == (4, 3, 6, 6) and result_seg["shape"] == [6, 6, 1, 4]
    single_seg, single_result = scan("single-seg", **lenses[2], **seg)
    # The scan's size, not the combinations' count: as a single scan's.
    assert result["scan_extent"] == result_seg["scan_extent"] == single_result["scan_extent"] == pytest.approx([2.7, 2.7], abs=0.3)
    np.testing.assert_allclose(segments[2], np.load(single_seg / "segments.npy"), rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(seg_images[:, 2], np.load(single_seg / "images.npy"), rtol=1e-5, atol=1e-7)

    service = engine.Service()
    try:
        integrated = service.call("stem-integrate", {
            "polar": str(folder / "polar.npy"), "step": 1.0, "sampling": result["scan_sampling"], "limits": [[30, 80]], "source_size": 0.0,
        })
        frames = np.frombuffer(base64.b64decode(integrated["images"][0]), np.float32).reshape(integrated["shape"])
        for k, lens in enumerate(lenses):
            single_folder, _ = scan(f"single{k}", **lens)
            np.testing.assert_allclose(polar[k], np.load(single_folder / "polar.npy"), rtol=1e-5, atol=1e-7)
            np.testing.assert_allclose(images[0, k], np.load(single_folder / "images.npy")[0], rtol=1e-5, atol=1e-7)
            np.testing.assert_allclose(frames[k], images[0, k], rtol=1e-5, atol=1e-7)
        assert not np.allclose(polar[0], polar[1])
        # PRISM takes the widest probe's plane waves through once for every lens: the same as multislice.
        prism_folder, _ = scan("prism", lenses=lenses, algorithm="prism", interpolation=1)
        np.testing.assert_allclose(np.load(prism_folder / "polar.npy"), polar, rtol=2e-3, atol=1e-6)

        # Post-processing a stack: each frame its own noise, the same for the same request, frame 0 as a single image's.
        stack = np.stack([images[0, 0]] * 3)
        np.save(tmp_path / "stack.npy", stack)
        np.save(tmp_path / "image.npy", stack[0])
        sampling = result["scan_sampling"]

        def post(path, **extra):
            out = service.call("stem-post", {
                "image": str(path), "sampling": sampling, "tile": [1, 1], "interpolate": None, "source_size": None, "dose": 1e5, "seed": 5, **extra,
            })
            return np.frombuffer(base64.b64decode(out["images"][0]), np.float32).reshape(out["shape"])

        noisy = post(tmp_path / "stack.npy")
        assert noisy.shape == stack.shape
        np.testing.assert_array_equal(noisy, post(tmp_path / "stack.npy"))
        np.testing.assert_array_equal(noisy[0], post(tmp_path / "image.npy"))
        assert not np.allclose(noisy[0], noisy[1]) and not np.allclose(noisy[1], noisy[2])
        # Variants: each frame once per variant (variants fastest), as the same image with that dose and its frame's seed.
        swept = post(tmp_path / "stack.npy", variants=[{"source_size": None, "dose": 1e4}, {"source_size": 0.3, "dose": 1e5}])
        assert swept.shape == (6, *stack.shape[1:])
        np.testing.assert_array_equal(swept[0], post(tmp_path / "image.npy", dose=1e4))
        np.testing.assert_array_equal(swept[3], post(tmp_path / "image.npy", seed=5 + 3 * 7919, source_size=0.3))
    finally:
        service.close()


# --- Runs with a sweep are interrupted and resumed ------------------------------------------------------------------


def _until(client, run_id, done):
    """The unfinished run once ``done`` of its scans are made."""
    t0 = time.time()
    while True:
        run = client.app.state.session.datasets[run_id]
        if sum(run.plugin["run"]["frames"]) >= done and run.plugin["run"]["state"] == "running":
            return run
        assert time.time() - t0 < 20, run.plugin["run"]
        time.sleep(0.01)


def _ended(client, job_id):
    t0 = time.time()
    while client.app.state.jobs.jobs[job_id].active:
        assert time.time() - t0 < 20
        time.sleep(0.01)
    return client.app.state.jobs.jobs[job_id]


def _start_slow(client, potential, **extra):
    """A run of 6 combinations at 97 kV (the worker stops after two new ones): its job and id."""
    r = client.post(_url(potential), json={"ctf": _swept_ctf(client, energy_kv=97), **extra})
    assert r.status_code == 200, r.text
    run = next(d for d in r.json()["file"]["datasets"] if (d["plugin"] or {}).get("item") == "stem")
    return r.json(), run


def _haadf(client, run_id):
    r = client.post(f"/api/plugins/abtem/stems/{run_id}/detectors", json={"name": "HAADF", "inner": 90, "outer": 130})
    assert r.status_code == 200, r.text
    return client.app.state.session.datasets[r.json()["dataset_id"]]


def test_a_swept_run_is_interrupted_resumed_and_finished(setup):
    client, potential, project, _ = setup
    job, run = _start_slow(client, potential)
    # In the project from its start, with its plan.
    assert job["resumable"] and run["parent_id"] == potential and run["plugin"]["run"]["frames"] == [0] * 6 and run["plugin"]["run"]["configs"] == 1
    stem_url = f"/api/plugins/abtem/stems/{run['id']}"
    live = _until(client, run["id"], 2)
    assert live.plugin["settings"]["max_angle"] == 131 and live.plugin["run"]["seconds"] > 0
    assert client.post(f"{stem_url}/resume").status_code == 409  # under way

    # An image made now: the frames done; the others are empty, and drawn as they are made.
    image = _haadf(client, run["id"])
    assert [float(f[0, 0]) for f in image.signal.data[:2]] == pytest.approx([40 * 101, 2 * 40 * 101]) and np.isnan(image.signal.data[2:]).all()
    assert image.plugin["recontrast"] and image.plugin["stack"]["sweep"] == run["plugin"]["settings"]["sweep"]

    r = client.post(f"{stem_url}/interrupt")
    shown = next(d for d in r.json()["file"]["datasets"] if d["id"] == run["id"])
    assert shown["plugin"]["run"]["state"] == "interrupted" and shown["plugin"]["run"]["frames"] == [1, 1, 0, 0, 0, 0]
    assert _ended(client, job["id"]).status == "cancelled"
    assert (project / run["plugin"]["settings"]["run"] / "request.json").is_file()

    rev = image.data_rev
    second = client.post(f"{stem_url}/resume").json()
    _until(client, run["id"], 4)
    client.post(f"{stem_url}/interrupt")
    _ended(client, second["id"])
    assert image.data_rev > rev and not np.isnan(image.signal.data[:4]).any() and np.isnan(image.signal.data[4:]).all()

    done = _wait(client, client.post(f"{stem_url}/resume").json())
    assert done["status"] == "done", done["error"]
    finished = client.app.state.session.datasets[run["id"]]
    folder = project / finished.plugin["settings"]["run"]
    assert "run" not in finished.plugin and "recontrast" not in image.plugin
    assert [float(f[0, 0]) for f in image.signal.data] == pytest.approx([(k + 1) * 40 * 101 for k in range(6)])
    assert sorted(x.name for x in folder.iterdir()) == ["manifest.json", "polar.npy", "settings.json"]
    assert json.loads((folder / "settings.json").read_text())["energy_kv"] == 97
    assert client.post(f"{stem_url}/resume").status_code == 409 and client.post(f"{stem_url}/interrupt").status_code == 409


def test_a_run_goes_on_after_the_app_was_closed(setup):
    client, potential, project, _ = setup
    job, run = _start_slow(client, potential)
    _until(client, run["id"], 1)
    _haadf(client, run["id"])  # saves the project
    _until(client, run["id"], 2)
    client.app.state.session.close_file(run["file_id"])
    client.app.state.jobs.cancel(job["id"])
    _ended(client, job["id"])

    again = Session()
    open_project(again, project / "project.hspy")
    reopened = TestClient(create_app(again, plugins=[abtem]))
    assert again.datasets[run["id"]].plugin["run"]["state"] == "interrupted"
    # What was done since the project was saved is found in the run's folder.
    again.datasets[run["id"]].plugin["run"]["frames"] = [1, 0, 0, 0, 0, 0]
    caught = reopened.post(f"/api/plugins/abtem/stems/{run['id']}/catch-up").json()
    assert caught["file"] and again.datasets[run["id"]].plugin["run"]["frames"] == [1, 1, 0, 0, 0, 0]
    assert reopened.post(f"/api/plugins/abtem/stems/{run['id']}/catch-up").json() == {"file": None}
    second = reopened.post(f"/api/plugins/abtem/stems/{run['id']}/resume").json()
    _until(reopened, run["id"], 4)
    reopened.post(f"/api/plugins/abtem/stems/{run['id']}/interrupt")
    _ended(reopened, second["id"])
    assert _wait(reopened, reopened.post(f"/api/plugins/abtem/stems/{run['id']}/resume").json())["status"] == "done"
    image = next(d for d in again.datasets.values() if d.parent_id == run["id"])
    assert [float(f[0, 0]) for f in image.signal.data] == pytest.approx([(k + 1) * 40 * 101 for k in range(6)])


def test_deleting_an_unfinished_run_stops_it_and_undo_brings_it_back_interrupted(setup):
    client, potential, project, _ = setup
    job, run = _start_slow(client, potential)
    live = _until(client, run["id"], 2)
    session = client.app.state.session
    token = session.delete_dataset(live)
    client.app.state.jobs.cancel(job["id"])
    _ended(client, job["id"])
    session.undo(token)
    assert session.datasets[run["id"]].plugin["run"]["state"] == "interrupted"
    assert (project / run["plugin"]["settings"]["run"] / "pieces").is_dir()


def test_a_failed_swept_run_can_be_resumed(setup):
    client, potential, _, _ = setup
    r = client.post(_url(potential), json={"ctf": _swept_ctf(client, energy_kv=99)}).json()
    assert _ended(client, r["id"]).status == "failed"
    run = next(d for d in client.app.state.session.datasets.values() if (d.plugin or {}).get("item") == "stem")
    assert run.plugin["run"]["state"] == "interrupted" and run.plugin["run"]["error"] == "worker failed on purpose"
    # Nothing done yet: no image, and no run in its place.
    assert client.post(f"/api/plugins/abtem/stems/{run.id}/detectors", json={"name": "BF", "inner": 0, "outer": 20}).status_code == 409


def test_a_segmented_runs_stack_fills_while_it_runs(setup):
    client, potential, _, _ = setup
    seg = {"inner": 10, "outer": 40, "rings": 2, "segments": 4, "rotation": 45}
    job, run = _start_slow(client, potential, detector="segmented", segmented=seg)
    _until(client, run["id"], 2)
    client.post(f"/api/plugins/abtem/stems/{run['id']}/interrupt")
    _ended(client, job["id"])
    stack = next(d for d in client.app.state.session.datasets.values() if d.parent_id == run["id"])
    n = 8
    assert stack.signal.data.shape[0] == 6 * n
    # Frames [combination, segment]: segment k of combination c holds (c + 1)(k + 1).
    assert [float(f[0, 0]) for f in stack.signal.data[: 2 * n]] == [(c + 1) * (k + 1) for c in range(2) for k in range(n)]
    assert np.isnan(stack.signal.data[2 * n:]).all()


def test_real_abtem_resumed_scan_is_the_whole_one(tmp_path):
    """Stopped after each scan and gone on with, a run's data is an uninterrupted one's."""
    import subprocess

    if not (engine.DEFAULT_ENV / engine.READY).is_file():
        pytest.skip("abTEM is not installed")
    import ase.io
    from ase.build import bulk

    ase.io.write(tmp_path / "model.extxyz", bulk("Si", cubic=True), format="extxyz")
    lens = {"semiangle": 20, "cs": 0, "c5": 0, "c12": 0, "phi12": 0}

    def request(name, algorithm, **extra):
        folder = tmp_path / f"{name}-{algorithm}"
        folder.mkdir()
        (folder / "request.json").write_text(json.dumps({
            "gpts": [28, 28], "slice_thickness": 1.0, "parametrization": "lobato", "projection": "infinite",
            "phonon_configs": 2, "phonon_sigma": 0.1, "phonon_seed": 0, "model": str(tmp_path / "model.extxyz"), "folder": str(folder),
            "energy": 200e3, "tile": [2, 2], "start": [0, 0], "end": [0.5, 0.5], "scan_sampling": 0.7, "detector": "annular", "step": 1,
            "algorithm": algorithm, "interpolation": 1, "workers": 1, "lenses": [{**lens, "defocus": 0}, {**lens, "defocus": 40}], **extra,
        }))
        return folder

    def compute(folder, pieces=None):
        """Run the worker, killed once it has made ``pieces`` more; those it made."""
        process = subprocess.Popen(
            [str(engine.python_path(engine.DEFAULT_ENV)), "-I", str(engine.WORKER), "stem", str(folder / "request.json")],
            stdout=subprocess.PIPE, text=True,
        )
        made = []
        for line in process.stdout:
            message = json.loads(line)
            if "piece" in message:
                made.append(message["piece"])
                if len(made) == pieces:
                    process.kill()
        process.stdout.close()
        assert process.wait() == 0 or pieces
        return made

    for algorithm in ("multislice", "prism"):
        whole, resumed = request("whole", algorithm), request("resumed", algorithm, resumable=True)
        compute(whole)
        # Scan by scan: every focus of a configuration, then the next one.
        assert compute(resumed, 1) == [[0, 1]] and compute(resumed, 2) == [[1, 1], [0, 2]] and compute(resumed) == [[1, 2]]
        np.testing.assert_allclose(np.load(resumed / "polar.npy"), np.load(whole / "polar.npy"), rtol=1e-4, atol=1e-9)
