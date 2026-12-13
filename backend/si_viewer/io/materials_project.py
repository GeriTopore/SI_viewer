"""Crystal structures from the Materials Project (materialsproject.org).

Its REST API is called directly (one search, one download), and a structure is
saved as a ``.cif`` in ``structures_folder()``, opened like any other one. The
user's API key comes from ``MP_API_KEY`` or ``FOLDER/materials_project.key``
(readable by its user only): it is sent to the Materials Project and nowhere
else, and never put in a message.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import requests

from .. import settings
from ..processing.structure import StructureError, symmetric_cif

API = "https://api.materialsproject.org/materials/summary/"
KEY_ENV = "MP_API_KEY"
FOLDER = Path.home() / ".si-viewer"
# Most results listed, the most stable first.
LIMIT = 200
# Seconds to connect, and to wait for the answer.
TIMEOUT = (8, 30)

_ID = re.compile(r"(?:mp|mvc)-[a-z0-9]+", re.IGNORECASE)


class MaterialsProjectError(ValueError):
    """Why there is no answer, in plain English, with the HTTP ``status`` for it."""

    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.status = status


# ---------- the key ----------


def _key_file() -> Path:
    return FOLDER / "materials_project.key"


def _checked_key(key: str) -> str:
    key = key.strip()
    # Anything else can't be sent in a header (and would be quoted in the error).
    if not re.fullmatch(r"[!-~]+", key):
        raise MaterialsProjectError("This is not an API key")
    return key


def key_source() -> str | None:
    """Where the key comes from: "environment", "saved", or None without one."""
    if os.environ.get(KEY_ENV, "").strip():
        return "environment"
    return "saved" if _key_file().is_file() else None


def _key() -> str:
    source = key_source()
    if source is None:
        raise MaterialsProjectError("A Materials Project API key is needed", 409)
    return _checked_key(os.environ[KEY_ENV] if source == "environment" else _key_file().read_text(encoding="ascii", errors="replace"))


def save_key(key: str) -> None:
    """Save ``key`` once the Materials Project has accepted it."""
    key = _checked_key(key)
    _get({"material_ids": "mp-149", "_fields": "material_id"}, key)
    path = _key_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)  # the mode below is only for a new file
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="ascii") as f:
        f.write(key)


def forget_key() -> None:
    _key_file().unlink(missing_ok=True)


# ---------- the API ----------


def _get(params: dict, key: str | None = None) -> dict:
    """The answer to a query of the summary of each material."""
    key = key or _key()
    try:
        # Not redirected: the key would go along to the other address.
        r = requests.get(API, params={**params, "id_format": "legacy"}, headers={"X-API-KEY": key},
                         timeout=TIMEOUT, allow_redirects=False)
    except requests.Timeout:
        raise MaterialsProjectError("The Materials Project did not answer in time", 504) from None
    except requests.RequestException:
        raise MaterialsProjectError("The Materials Project can't be reached: no connection?", 502) from None
    if r.status_code == 401:
        raise MaterialsProjectError("The Materials Project rejected the API key", 409)
    if r.status_code == 403:  # not the key: a blocked address or network
        raise MaterialsProjectError("The Materials Project refused the connection", 502)
    if r.status_code == 429:
        raise MaterialsProjectError("Too many requests: try again in a moment", 503)
    if r.status_code in (400, 422):
        raise MaterialsProjectError("The Materials Project can't search for this")
    if r.status_code != 200:
        raise MaterialsProjectError(f"The Materials Project answered with an error ({r.status_code})", 502)
    try:
        answer = r.json()
    except ValueError:
        answer = None
    if not isinstance(answer, dict):
        raise MaterialsProjectError("The Materials Project's answer can't be read", 502)
    return answer


def _query(text: str) -> dict:
    """The query for what was typed: an id (mp-149), elements, exactly these
    (Sr-Ti-O) or among others (Sr, Ti), or a formula (SrTiO3; * is any element)."""
    from ase.data import atomic_numbers

    text = text.strip()
    if _ID.fullmatch(text):
        return {"material_ids": text.lower()}
    for separator, name in (("-", "chemsys"), (",", "elements")):
        if separator in text:
            elements = [e.strip() for e in text.split(separator) if e.strip()]
            if not elements or any(e not in atomic_numbers for e in elements):
                raise MaterialsProjectError(f"Not a list of elements: {text} (e.g. Sr{separator}Ti{separator}O)")
            return {name: separator.join(sorted(set(elements)))}
    formula = text.replace(" ", "")
    elements = re.findall(r"[A-Z][a-z]?", formula)
    if not re.fullmatch(r"(?:[A-Z][a-z]?|\*|[()]|\d+(?:\.\d+)?)+", formula) or any(
        e not in atomic_numbers for e in elements
    ):
        raise MaterialsProjectError(f"Not a formula: {text} (e.g. SrTiO3)")
    return {"formula": formula}


def search(text: str) -> dict:
    """The materials matching ``text`` (see ``_query``): ``results``, the most
    stable first, and ``total``, how many there are (``LIMIT`` are listed)."""
    # The default licence (BY-C) leaves out the data for non-commercial use only.
    answer = _get({
        **_query(text), "license": "BY-C", "deprecated": "false", "_limit": LIMIT, "_sort_fields": "energy_above_hull",
        "_fields": "material_id,formula_pretty,symmetry,nsites,energy_above_hull,theoretical",
    })
    results = []
    for doc in answer.get("data") or []:
        symmetry = doc.get("symmetry") or {}
        results.append({
            "material_id": doc["material_id"],
            "formula": doc.get("formula_pretty"),
            "spacegroup": {"number": symmetry["number"], "symbol": symmetry["symbol"]} if symmetry.get("number") else None,
            "atoms": doc.get("nsites"),
            "energy_above_hull": doc.get("energy_above_hull"),
            "theoretical": bool(doc.get("theoretical")),
        })
    return {"results": results, "total": (answer.get("meta") or {}).get("total_doc") or len(results)}


# ---------- the structures ----------


def structures_folder() -> Path:
    return Path(settings.current.structures_folder or FOLDER / "structures")


def downloaded() -> list[dict]:
    """The structures downloaded before, by formula."""
    found = []
    for path in sorted(structures_folder().glob("* m*-*.cif"), key=lambda p: p.name.lower()):
        head = path.read_text(encoding="ascii", errors="replace")
        tag = lambda name: (m.group(1).strip() if (m := re.search(rf"^{name}\s+'?([^'\n]*)'?\s*$", head, re.M)) else None)
        number = tag("_space_group_IT_number")
        formula, _, material_id = path.stem.rpartition(" ")
        found.append({
            "material_id": material_id,
            "formula": formula,
            "spacegroup": {"number": int(number), "symbol": tag("_space_group_name_H-M_alt")} if number else None,
            "path": str(path),
        })
    return found


def download(material_id: str) -> Path:
    """The ``.cif`` of ``material_id``: the one downloaded before if there is
    one (an analysis may be linked to it), else made from the Materials
    Project's structure."""
    if not _ID.fullmatch(material_id):
        raise MaterialsProjectError(f"Not a Materials Project id: {material_id}")
    material_id = material_id.lower()
    folder = structures_folder()
    known = next(folder.glob(f"* {material_id}.cif"), None)
    if known is not None:
        return known
    data = _get({"material_ids": material_id, "_fields": "material_id,formula_pretty,structure,symmetry,builder_meta"})
    if not data.get("data"):
        raise MaterialsProjectError(f"{material_id} is not in the Materials Project", 404)
    doc = data["data"][0]
    symmetry, build = doc.get("symmetry") or {}, doc.get("builder_meta") or {}
    formula = re.sub(r"[^A-Za-z0-9().]", "", doc.get("formula_pretty") or "") or "structure"
    try:
        sites = doc["structure"]["sites"]
        if any(len(s["species"]) != 1 or abs((s["species"][0].get("occu") or 1) - 1) > 1e-6 for s in sites):
            raise MaterialsProjectError(f"{material_id} has sites shared between elements, not supported yet")
        text = symmetric_cif(
            doc["structure"]["lattice"]["matrix"],
            [s["abc"] for s in sites],
            [s["species"][0]["element"] for s in sites],
            f"{formula} {material_id}",
            symprec=symmetry.get("symprec") or 0.1,
            comments=[
                f"Materials Project {material_id}, database {build.get('database_version') or 'version unknown'}",
                f"Licence {build.get('license') or 'BY-C'}: https://next-gen.materialsproject.org/about/terms",
                "Cite: A. Jain et al., APL Materials 1, 011002 (2013), doi:10.1063/1.4812323",
                "The cell is calculated (DFT), not measured",
            ],
        )
    except StructureError as e:
        raise MaterialsProjectError(str(e)) from None
    except (KeyError, TypeError, IndexError):
        raise MaterialsProjectError("The Materials Project's answer can't be read", 502) from None
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{formula} {material_id}.cif"
    part = path.with_suffix(".part")
    part.write_text(text, encoding="ascii", errors="replace")
    os.replace(part, path)
    return path
