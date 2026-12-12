"""Structures from the Materials Project, its API replaced by canned answers."""

import io
import os
import sys

import numpy as np
import pytest
import requests
from ase.build import bulk
from ase.io import read
from ase.spacegroup import crystal
from diffpy.structure.parsers import p_cif
from fastapi.testclient import TestClient

from si_viewer.app import create_app
from si_viewer.io import materials_project as mp
from si_viewer.processing.structure import StructureError, phase_from_cif, symmetric_cif

KEY = "a-made-up-key"
ROOT = "/api/materials-project"


class Answer:
    def __init__(self, data=None, status=200, text=None):
        self.status_code = status
        self.body = {"data": data or [], "meta": {"total_doc": len(data or [])}}
        self.text = text

    def json(self):
        if self.text is not None:
            raise ValueError(self.text)
        return self.body


def _doc(material_id, formula, atoms, number, symbol):
    """A summary document, its structure as pymatgen writes one."""
    return {
        "material_id": material_id, "formula_pretty": formula, "nsites": len(atoms), "theoretical": False,
        "energy_above_hull": 0.0, "symmetry": {"number": number, "symbol": symbol, "symprec": 0.1},
        "builder_meta": {"database_version": "2026.11.1", "license": "BY-C"},
        "structure": {
            "lattice": {"matrix": atoms.cell.array.tolist()},
            "sites": [{"species": [{"element": s, "occu": 1}], "abc": f.tolist()}
                      for s, f in zip(atoms.get_chemical_symbols(), atoms.get_scaled_positions())],
        },
    }


SI = _doc("mp-149", "Si", bulk("Si"), 227, "Fd-3m")


@pytest.fixture
def api(monkeypatch, tmp_path):
    """The fake API: ``answer`` is what it gives (an exception is raised),
    ``asked`` the queries it got. The app's folder is a temporary one."""
    class Api:
        answer = Answer([SI])
        asked = []

    fake = Api()
    fake.asked = []

    def get(url, params, headers, timeout, allow_redirects):
        assert url.startswith("https://api.materialsproject.org/") and allow_redirects is False
        fake.asked.append((params, headers))
        if isinstance(fake.answer, Exception):
            raise fake.answer
        return fake.answer

    monkeypatch.setattr(mp.requests, "get", get)
    monkeypatch.setattr(mp, "FOLDER", tmp_path / "home")
    monkeypatch.delenv(mp.KEY_ENV, raising=False)
    return fake


@pytest.fixture
def client(api):
    return TestClient(create_app())


@pytest.fixture
def with_key(monkeypatch, client):
    monkeypatch.setenv(mp.KEY_ENV, KEY)
    return client


def test_key_is_saved_once_accepted(client, api, tmp_path):
    assert client.get(ROOT).json() == {"key": None, "downloaded": []}
    r = client.get(f"{ROOT}/search", params={"q": "Si"})
    assert r.status_code == 409 and "key is needed" in r.json()["detail"] and not api.asked
    file = tmp_path / "home/materials_project.key"

    api.answer = Answer(status=401)
    r = client.put(f"{ROOT}/key", json={"key": KEY})
    assert r.status_code == 409 and "rejected" in r.json()["detail"] and KEY not in r.text
    assert not file.exists()

    api.answer = Answer([SI])
    r = client.put(f"{ROOT}/key", json={"key": f" {KEY}\n"})
    assert r.status_code == 204 and file.read_text() == KEY
    if sys.platform != "win32":
        assert os.stat(file).st_mode & 0o777 == 0o600
    # Said to be there, never sent back.
    r = client.get(ROOT)
    assert r.json()["key"] == "saved" and KEY not in r.text
    assert client.get(f"{ROOT}/search", params={"q": "Si"}).status_code == 200
    assert api.asked[-1][1] == {"X-API-KEY": KEY}
    assert KEY not in str(api.asked[-1][0])

    assert client.delete(f"{ROOT}/key").status_code == 204
    assert client.get(ROOT).json()["key"] is None and not file.exists()


def test_environment_key_comes_first(with_key, api, tmp_path):
    (tmp_path / "home").mkdir()
    (tmp_path / "home/materials_project.key").write_text("another")
    assert with_key.get(ROOT).json()["key"] == "environment"
    with_key.get(f"{ROOT}/search", params={"q": "Si"})
    assert api.asked[-1][1] == {"X-API-KEY": KEY}


def test_key_that_cannot_be_sent(client, api):
    r = client.put(f"{ROOT}/key", json={"key": "two\nlines"})
    assert r.status_code == 422 and "lines" not in r.text and not api.asked


@pytest.mark.parametrize("text, query", [
    ("SrTiO3", {"formula": "SrTiO3"}),
    (" Ba(NO3)2 ", {"formula": "Ba(NO3)2"}),
    ("Sr*O3", {"formula": "Sr*O3"}),
    ("Ti-Sr-O", {"chemsys": "O-Sr-Ti"}),
    ("Ti, Sr", {"elements": "Sr,Ti"}),
    ("MP-149", {"material_ids": "mp-149"}),
])
def test_what_is_searched(with_key, api, text, query):
    r = with_key.get(f"{ROOT}/search", params={"q": text})
    assert r.status_code == 200
    asked = api.asked[-1][0]
    assert query.items() <= asked.items() and asked["license"] == "BY-C"
    assert len({"formula", "chemsys", "elements", "material_ids"} & set(asked)) == 1


@pytest.mark.parametrize("text", ["", "srtio3", "Xx2O3", "Sr-Foo", "-", "silicon"])
def test_not_a_search(with_key, api, text):
    r = with_key.get(f"{ROOT}/search", params={"q": text})
    assert r.status_code == 422 and r.json()["detail"].startswith("Not a ") and not api.asked


def test_results(with_key, api):
    r = with_key.get(f"{ROOT}/search", params={"q": "Si"}).json()
    assert r == {"total": 1, "results": [{
        "material_id": "mp-149", "formula": "Si", "spacegroup": {"number": 227, "symbol": "Fd-3m"},
        "atoms": 2, "energy_above_hull": 0.0, "theoretical": False,
    }]}
    api.answer = Answer([])
    assert with_key.get(f"{ROOT}/search", params={"q": "Si"}).json() == {"total": 0, "results": []}


@pytest.mark.parametrize("answer, status, said", [
    (requests.ConnectionError(KEY), 502, "can't be reached"),
    (requests.Timeout(KEY), 504, "in time"),
    (Answer(status=401), 409, "rejected the API key"),
    (Answer(status=403), 502, "refused the connection"),
    (Answer(status=429), 503, "Too many requests"),
    (Answer(status=302), 502, "302"),
    (Answer(status=500), 502, "500"),
    (Answer(text="<html>"), 502, "can't be read"),
])
def test_errors(with_key, api, answer, status, said):
    api.answer = answer
    for r in (with_key.get(f"{ROOT}/search", params={"q": "Si"}), with_key.post(f"{ROOT}/structures/mp-149")):
        assert r.status_code == status and said in r.json()["detail"] and KEY not in r.text


def test_download_opens_as_a_structure(with_key, api, tmp_path):
    r = with_key.post(f"{ROOT}/structures/mp-149")
    assert r.status_code == 200, r.text
    path = r.json()["path"]
    assert path == str(tmp_path / "home/structures/Si mp-149.cif")
    text = open(path).read()
    assert "mp-149, database 2026.11.1" in text and "Licence BY-C" in text and "doi:" in text and KEY not in text

    d = with_key.post("/api/files", json={"path": path}).json()["datasets"][0]
    s = d["structure"]
    assert d["title"] == "Si mp-149" and s["formula"] == "Si" and s["spacegroup"]["number"] == 227
    # The conventional cell of 8 atoms, from the primitive one of 2.
    assert s["cell"] == [5.43, 5.43, 5.43, 90.0, 90.0, 90.0] and s["composition"] == {"Si": 8.0}
    assert with_key.get(f"/api/datasets/{d['id']}/structure/atoms").status_code == 200

    # Offline, and without a key: the one downloaded before.
    api.answer = requests.ConnectionError()
    os.environ.pop(mp.KEY_ENV)
    assert with_key.get(ROOT).json() == {"key": None, "downloaded": [{
        "material_id": "mp-149", "formula": "Si", "spacegroup": {"number": 227, "symbol": "Fd-3m"}, "path": path,
    }]}
    assert with_key.post(f"{ROOT}/structures/mp-149").json()["path"] == path


def test_download_refused(with_key, api, tmp_path):
    api.answer = Answer([])
    assert with_key.post(f"{ROOT}/structures/mp-149").status_code == 404
    assert with_key.post(f"{ROOT}/structures/..%5Cmp-149").status_code == 422
    mixed = _doc("mp-1", "CuAu", bulk("Cu"), 225, "Fm-3m")
    mixed["structure"]["sites"][0]["species"] = [{"element": "Cu", "occu": 0.5}, {"element": "Au", "occu": 0.5}]
    api.answer = Answer([mixed])
    r = with_key.post(f"{ROOT}/structures/mp-1")
    assert r.status_code == 422 and "shared" in r.json()["detail"]
    api.answer = Answer([{"material_id": "mp-2", "formula_pretty": "Si"}])
    assert with_key.post(f"{ROOT}/structures/mp-2").status_code == 502
    assert not (tmp_path / "home/structures").exists()


CELLS = {
    "Fe": (229, bulk("Fe")),
    "Mg": (194, bulk("Mg")),
    "Si": (227, bulk("Si")),
    "SrTiO3": (221, crystal(["Sr", "Ti", "O"], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0)], spacegroup=221, cellpar=3.94)),
    "TiO2": (141, crystal(["Ti", "O"], [(0, 0, 0), (0, 0, .208)], spacegroup=141,
                          cellpar=[3.8, 3.8, 9.6, 90, 90, 90], primitive_cell=True)),
    "Al2O3": (167, crystal(["Al", "O"], [(0, 0, .352), (.306, 0, .25)], spacegroup=167,
                           cellpar=[4.81, 4.81, 13.12, 90, 90, 120], primitive_cell=True)),
    "ZnO": (186, crystal(["Zn", "O"], [(1 / 3, 2 / 3, 0), (1 / 3, 2 / 3, .38)], spacegroup=186,
                         cellpar=[3.25, 3.25, 5.2, 90, 90, 120])),
    "ZrO2": (14, crystal(["Zr", "O", "O"], [(.275, .04, .208), (.07, .33, .345), (.45, .757, .479)], spacegroup=14,
                         cellpar=[5.2, 5.25, 5.38, 90, 99.6, 90])),
    "CaSi": (2, crystal(["Ca", "Si"], [(.1, .2, .3), (.4, .15, .6)], spacegroup=2,
                        cellpar=[7.1, 7.7, 6.8, 90.1, 94, 103])),
}


@pytest.mark.parametrize("name", CELLS)
def test_symmetric_cif(name, tmp_path):
    """Both readers (orix for templates, ASE to draw and for abTEM) get the
    space group and the same crystal: every atom pair distance is kept."""
    number, atoms = CELLS[name]
    text = symmetric_cif(atoms.cell.array, atoms.get_scaled_positions(), atoms.get_chemical_symbols(), name)
    path = tmp_path / "x.cif"
    path.write_text(text)
    drawn = read(path)
    phase = phase_from_cif(text, name)
    assert phase.space_group.number == drawn.info["spacegroup"].no == number
    assert len(phase.structure) == len(drawn)
    assert drawn.get_volume() / len(drawn) == pytest.approx(atoms.get_volume() / len(atoms), rel=1e-4)

    # The same atoms in both, whatever the order (as read: orix's Phase
    # then gives the positions along axes of its own).
    for atom in p_cif.P_cif().parse(text):
        d = np.abs((drawn.get_scaled_positions() - atom.xyz + 0.5) % 1 - 0.5).max(axis=1)
        assert drawn.get_chemical_symbols()[int(d.argmin())] == atom.element and d.min() < 1e-4

    def distances(a):
        from ase.neighborlist import neighbor_list

        i, j, d = neighbor_list("ijd", a, 5.0)
        pairs = sorted((*sorted((a[p].symbol, a[q].symbol)), x) for p, q, x in zip(i, j, d.round(3)))
        return len(pairs) / len(a), np.mean([x for *_, x in pairs])

    assert distances(drawn) == pytest.approx(distances(atoms), rel=2e-3)


def test_symmetric_cif_keeps_every_atom():
    """Crystals distorted by about the tolerance: never a symmetry that the
    atoms only nearly have, which makes readers add or merge some."""
    perfect = CELLS["SrTiO3"][1]
    rng = np.random.default_rng(0)
    for _ in range(150):
        atoms = perfect.copy()
        shift = rng.normal(size=(len(atoms), 3))
        shift /= np.linalg.norm(shift, axis=1)[:, None]
        atoms.positions += shift * rng.uniform(0.03, 0.15)
        text = symmetric_cif(atoms.cell.array, atoms.get_scaled_positions(), atoms.get_chemical_symbols(), "x")
        symbols = read(io.StringIO(text), format="cif").get_chemical_symbols()
        assert symbols.count("Sr") == symbols.count("Ti") == symbols.count("O") / 3


def test_symmetric_cif_unknown_element():
    with pytest.raises(StructureError, match="Qq"):
        symmetric_cif(np.eye(3) * 4, [(0, 0, 0)], ["Qq"], "x")
