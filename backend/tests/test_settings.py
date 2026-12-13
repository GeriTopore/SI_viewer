"""The Settings window's settings: kept, used, and what the computer has."""

import json

import pytest
from fastapi.testclient import TestClient

import si_viewer.settings as settings
from si_viewer import insitu_series, system
from si_viewer.app import create_app
from si_viewer.io import py4dstem
from si_viewer.processing import frames


@pytest.fixture
def client(tmp_path, monkeypatch):
    import dask

    monkeypatch.setattr(settings, "FILE", tmp_path / "folder" / "settings.json")
    monkeypatch.setattr(system, "graphics", lambda: None)
    monkeypatch.setattr(system, "cpus", lambda: 12)
    with dask.config.set():
        settings.load()
        yield TestClient(create_app(plugins=[]))
        settings.change(dict.fromkeys(settings.Settings.model_fields))
    dask.config.config.pop("num_workers", None)


def test_defaults_until_changed(client):
    r = client.get("/api/settings").json()
    assert r["values"] == {"memory_gb": 4, "simulation_gb": 2, "threads": 10, "frame_cache_gb": 1.5,
                           "start_folder": None, "structures_folder": None, "confirm_close": True}
    assert r["system"]["versions"]["hyperspy"] and r["system"]["python"] and r["system"]["os"]
    assert r["system"]["cpus"] == 12 and 0 < r["system"]["memory"]["free"] <= r["system"]["memory"]["total"]
    assert r["system"]["memory"]["app"] > 0 and r["system"]["disk"]["free"] > 0
    assert not settings.FILE.exists()


def test_changes_are_used_and_kept(client):
    import dask

    r = client.patch("/api/settings", json={"memory_gb": 16, "threads": 6, "frame_cache_gb": 3})
    assert r.status_code == 200 and r.json()["values"]["threads"] == 6
    assert client.patch("/api/settings", json={"simulation_gb": 14}).json()["values"]["memory_gb"] == 16
    assert py4dstem.IN_MEMORY_LIMIT == 16 << 30 and frames.STACK_IN_MEMORY_LIMIT == 4 << 30
    assert insitu_series.FrameCache(insitu_series.FRAME_CACHE_BYTES).max_bytes == 3 << 30
    assert settings.simulation_bytes() == 14 << 30 and settings.threads() == 6 == dask.config.get("num_workers")
    settings.use(settings.Settings())
    settings.load()  # the next start
    assert settings.current == settings.Settings(memory_gb=16, simulation_gb=14, threads=6, frame_cache_gb=3)


def test_null_gives_the_default(client):
    client.patch("/api/settings", json={"threads": 3, "memory_gb": 8})
    assert client.patch("/api/settings", json={"threads": None}).json()["values"]["threads"] == 10
    assert json.loads(settings.FILE.read_text()) == {"memory_gb": 8}
    assert client.patch("/api/settings", json={"memory_gb": None}).json()["values"]["memory_gb"] == 4
    assert json.loads(settings.FILE.read_text()) == {}


def test_folders_must_exist_when_set(client, tmp_path):
    from si_viewer.io import materials_project as mp

    for bad in ("nowhere", str(tmp_path / "gone"), ""):
        r = client.patch("/api/settings", json={"structures_folder": bad})
        assert r.status_code == 422 and "Not a folder" in r.json()["detail"]
    assert mp.structures_folder() == mp.FOLDER / "structures"
    folder = tmp_path / "cifs"
    folder.mkdir()
    r = client.patch("/api/settings", json={"structures_folder": str(folder), "memory_gb": 8, "confirm_close": False})
    assert r.json()["values"]["confirm_close"] is False
    assert mp.structures_folder() == folder
    folder.rmdir()
    settings.load()  # gone at the next start: the other settings still hold
    assert settings.current.memory_gb == 8


def test_unsaved_results(client, tmp_path):
    """What closing a file would lose: results, until they are in an analysis."""
    import hyperspy.api as hs
    import numpy as np

    hs.signals.Signal2D(np.random.default_rng(0).random((6, 16, 16))).save(tmp_path / "stack.hspy")
    f = client.post("/api/files", json={"path": str(tmp_path / "stack.hspy")}).json()
    unsaved = lambda file=f: client.get(f"/api/files/{file['id']}/unsaved").json()
    assert unsaved() == []
    crop = lambda: client.post(f"/api/datasets/{f['datasets'][0]['id']}/crop", json={"frames": [0, 2]})
    assert crop().status_code == 200
    assert len(unsaved()) == 1
    target = str(tmp_path / "analysis.hspy")
    assert client.post("/api/project/save", json={"path": target, "views": {}}).status_code == 200
    assert unsaved() == []
    crop()
    assert len(unsaved()) == 1  # only the new one
    client.delete(f"/api/files/{f['id']}")
    opened = client.post("/api/project/open", json={"path": target}).json()["files"][0]
    assert len(opened["datasets"]) == 2 and unsaved(opened) == []
    assert client.get("/api/files/none/unsaved").status_code == 404


@pytest.mark.parametrize("bad", [{"memory_gb": 0}, {"threads": 0}, {"threads": 2.5}, {"simulation_gb": 1e9}, {"colour": 1}])
def test_bad_values_change_nothing(client, bad):
    before = settings.current
    assert client.patch("/api/settings", json=bad).status_code == 422
    assert settings.current == before and not settings.FILE.exists()


@pytest.mark.parametrize("text", ["not json", "[1]", '{"memory_gb": -1}'])
def test_an_unusable_file_is_said_and_not_used(client, text, capsys):
    settings.FILE.parent.mkdir()
    settings.FILE.write_text(text)
    settings.load()
    assert settings.current == settings.Settings()
    assert "settings.json can't be used" in capsys.readouterr().err


def test_a_limit_for_one_run_is_not_saved(client):
    """``--in-memory 64``, then another setting changed in the window."""
    settings.use(settings.current.model_copy(update={"memory_gb": 64}))
    r = client.patch("/api/settings", json={"simulation_gb": 5})
    assert r.json()["values"]["memory_gb"] == 64
    assert json.loads(settings.FILE.read_text()) == {"simulation_gb": 5}


def test_processors_of_the_job(monkeypatch):
    monkeypatch.setattr(system.os, "sched_getaffinity", lambda pid: range(64), raising=False)
    for name in system.JOB_CPUS:
        monkeypatch.delenv(name, raising=False)
    assert system.cpus() == 64
    monkeypatch.setenv("NCPUS", "8")
    assert system.cpus() == 8
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "nonsense")
    assert system.cpus() == 8


@pytest.mark.parametrize("groups, folder, names", [
    ("0::/job/step\n", "job", ("memory.max", "memory.current")),
    ("5:cpu:/x\n4:memory:/job/step\n", "memory/job", ("memory.limit_in_bytes", "memory.usage_in_bytes")),
])
def test_memory_of_the_job(tmp_path, groups, folder, names):
    assert system._cgroup_memory(groups, tmp_path) is None
    (tmp_path / folder / "step").mkdir(parents=True)
    (tmp_path / folder / "step" / names[0]).write_text("max\n")
    for name, value in zip(names, (1000, 400)):
        (tmp_path / folder / name).write_text(f"{value}\n")
    assert system._cgroup_memory(groups, tmp_path) == (1000, 400)
