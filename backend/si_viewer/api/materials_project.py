"""Finding crystal structures in the Materials Project (``io/materials_project.py``)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..io import materials_project as mp

router = APIRouter(prefix="/api/materials-project", tags=["materials project"])


class KeyBody(BaseModel):
    key: str


def _answer(call, *args):
    try:
        return call(*args)
    except mp.MaterialsProjectError as e:
        raise HTTPException(e.status, str(e))
    except OSError as e:
        raise HTTPException(422, f"Could not use {mp.FOLDER}: {e.strerror}")


@router.get("")
def status() -> dict:
    """``key``: where the API key comes from ("environment", "saved" or null),
    never the key; ``downloaded``: the structures usable offline."""
    return {"key": mp.key_source(), "downloaded": _answer(mp.downloaded)}


@router.put("/key", status_code=204)
def put_key(body: KeyBody) -> None:
    """Save the API key, if the Materials Project accepts it."""
    _answer(mp.save_key, body.key)


@router.delete("/key", status_code=204)
def delete_key() -> None:
    _answer(mp.forget_key)


@router.get("/search")
def search(q: str) -> dict:
    return _answer(mp.search, q)


@router.post("/structures/{material_id}")
def post_structure(material_id: str) -> dict:
    """Download a structure. Returns the ``path`` of its .cif, to open."""
    return {"path": str(_answer(mp.download, material_id))}
