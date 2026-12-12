"""The app's settings and what the computer has (``settings.py``, ``system.py``)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import ValidationError

from .. import settings, system

router = APIRouter(prefix="/api/settings", tags=["settings"])


def _save(call, *args) -> dict:
    try:
        call(*args)
    except ValidationError as e:
        raise HTTPException(422, "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()))
    except ValueError as e:
        raise HTTPException(422, str(e))
    except OSError as e:
        raise HTTPException(422, f"Could not save {settings.FILE}: {e.strerror}")
    return get_settings()


@router.get("")
def get_settings() -> dict:
    """``values`` (``threads``: as used, also when automatic) and the ``system``."""
    return {"values": {**settings.current.model_dump(), "threads": settings.threads()}, "system": system.info()}


@router.patch("")
def patch_settings(patch: dict[str, float | None]) -> dict:
    """Change these settings, from now on and for the next start."""
    return _save(settings.change, patch)


@router.delete("")
def reset_settings() -> dict:
    """Back to the defaults."""
    return _save(settings.reset)
