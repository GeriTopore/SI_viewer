"""DPC and iDPC images from the four quadrants of a segmented detector."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from ..session import _detector_info, made_alike
from .datasets import array_response

router = APIRouter(tags=["dpc"])


def _session(request: Request):
    return request.app.state.session


@router.get("/api/datasets/{dataset_id}/dpc")
def get_dpc(dataset_id: str, request: Request) -> dict:
    """What a DPC of the image ``dataset_id`` (a segment image or a DPC
    image) can be made from: ``candidates``, the images of the same size in
    its file or experiment with detector segments recorded (id, title,
    segments, quadrant, origin), and ``choice``, a letter -> id for each
    quadrant found (the images made the same way as this one first; a segment
    stack's frames, ids ``<id>#<k>``, are the candidates of its own), and
    ``settings`` of the DPC images made from that choice, if any."""
    from ..processing.dpc import LETTERS, quadrant

    session = _session(request)
    try:
        ds = session.get_dataset(dataset_id)
    except KeyError:
        raise HTTPException(404, f"Unknown dataset id: {dataset_id}")
    if ds.origin == "dpc" and ds.dpc and ds.dpc.get("source") == "4d":
        raise HTTPException(409, f"{ds.title} was made from 4D-STEM data (its DPC / iCOM process)")
    # The input this image stands for: a DPC image's A (``<id>`` or ``<id>#<k>``).
    own = ds.id
    if ds.origin == "dpc" and ds.dpc and ds.dpc["inputs"].get("A", "").partition("#")[0] in session.datasets:
        own = ds.dpc["inputs"]["A"]
        ds = session.datasets[own.partition("#")[0]]
    entry = session.file_of(ds)
    files = [entry] if entry.experiment_id is None else [
        f for f in session.files.values() if f.experiment_id == entry.experiment_id
    ]
    shape = tuple(ds.signal.data.shape)
    candidates = []
    own_det = _detector_info(ds.loaded_signal) or {}
    frames = own_det.get("frames")
    if frames:  # a segment stack: its frames along the segment axis
        titles = own_det["frame_titles"]
        for k, segments in enumerate(frames):
            try:
                q = quadrant(segments)
            except ValueError:
                continue
            candidates.append({
                "id": f"{ds.id}#{k}", "title": titles[k] if k < len(titles) else f"Segment {k + 1}", "segments": segments,
                "quadrant": LETTERS[q], "origin": ds.origin, "set": made_alike(ds),
            })
    for f in [] if frames else files:
        for i in f.dataset_ids:
            d = session.datasets[i]
            # Images for an image, stacks (with the same frames) for a stack.
            if d.kind is not ds.kind or tuple(d.signal.data.shape) != shape:
                continue
            det = _detector_info(d.loaded_signal)
            if det is None:
                continue
            try:
                q = quadrant(det["segments"])
            except ValueError:
                continue
            candidates.append({
                "id": d.id, "title": d.title, "segments": det["segments"], "quadrant": LETTERS[q], "origin": d.origin,
                "set": made_alike(d),
            })
    def ring_of(c: dict) -> int:
        return min(c["segments"]) // 4

    choice = {}
    for letter in LETTERS:
        options = [c for c in candidates if c["quadrant"] == letter]
        if not options:
            continue
        mine = [c for c in options if c["id"] == own]
        alike = [c for c in options if c["set"] == made_alike(ds)]
        # A detector of several rings: this image's ring (else the first).
        ring = min(ring_of(c) for c in (alike or options))
        ring = next((ring_of(c) for c in candidates if c["id"] == own), ring)
        same = [c for c in options if c["origin"] == ds.origin]
        pool = alike or same or options
        choice[letter] = (mine or [c for c in pool if ring_of(c) == ring] or pool)[0]["id"]
    settings = None
    if len(choice) == 4:
        for d in session.datasets.values():
            if d.origin == "dpc" and d.dpc and d.dpc.get("inputs") == choice:
                settings = {k: v for k, v in d.dpc.items() if k not in ("output",)}
                break
    return {"candidates": candidates, "choice": choice, "settings": settings, "recorded": _recorded_rotation(ds)}


def _recorded_rotation(ds) -> dict | None:
    """The detector's orientation recorded with the image: ``theta`` (degrees,
    0–360, as the DPC process rotates) and ``mirror``. From the detector
    record (``Acquisition_instrument.TEM.Detector.rotation`` and ``.mirror``,
    e.g. a simulation's, which knows it exactly), else a Velox file's
    DetectorRotation (the rotationalOffset Velox makes its iDPC with, no
    mirror). None if neither is recorded."""
    import math

    det = ds.loaded_signal.metadata.get_item("Acquisition_instrument.TEM.Detector")
    if det is not None and det.has_item("rotation"):
        try:
            return {"theta": round(float(det.rotation) % 360.0, 2), "mirror": bool(det.get_item("mirror", False))}
        except (TypeError, ValueError):
            pass
    value = ds.loaded_signal.original_metadata.get_item("CustomProperties.DetectorRotation.value")
    try:
        return {"theta": round(math.degrees(float(value)) % 360.0, 2), "mirror": False}
    except (TypeError, ValueError):
        return None


class Inputs(BaseModel):
    # The image of each quadrant: {"A": id, "B": id, "C": id, "D": id}.
    inputs: dict[str, str]
    normalise: bool = True


@router.post("/api/dpc/rotation")
def post_rotation(body: Inputs, request: Request) -> dict:
    """The detector's rotation (degrees) and mirror found from the four
    images: the ones leaving the least curl (``curl_ratio``: the curl left,
    relative to the divergence)."""
    try:
        return _session(request).dpc_rotation(body.inputs, body.normalise)
    except (KeyError, ValueError) as e:
        raise HTTPException(422, str(e).strip("'"))


class MakeBody(Inputs):
    theta: float = 0.0
    mirror: bool = False


@router.post("/api/dpc")
def post_dpc(body: MakeBody, request: Request) -> dict:
    """Make DPC x, DPC y and iDPC images from the four images (again, in
    place, if made from them before). Returns their ids and the files
    changed."""
    session = _session(request)
    try:
        made = session.make_dpc(body.inputs, body.normalise, body.theta, body.mirror)
    except (KeyError, ValueError) as e:
        raise HTTPException(422, str(e).strip("'"))
    files = dict.fromkeys(d.file_id for d in made)
    return {
        "ids": {d.dpc["output"]: d.id for d in made},  # colour, x, y, idpc
        "files": [session.files[f].summary(session) for f in files],
    }


@router.get("/api/datasets/{dataset_id}/dpc/frame")
def get_dpc_frame(
    dataset_id: str, request: Request, index: int = 0, projection: str | None = None, bin: int = 1,
):
    """A DPC object as shown: its direction (degrees) and magnitude, shape
    (2, h, w); of frame ``index`` of a DPC stack, or its ``projection``."""
    session = _session(request)
    try:
        ds = session.get_dataset(dataset_id)
        data = session.dpc_frame(ds, index, projection, max(1, bin))
    except KeyError:
        raise HTTPException(404, f"Unknown dataset id: {dataset_id}")
    except (ValueError, IndexError) as e:
        raise HTTPException(422, str(e))
    return array_response(data)


@router.get("/api/datasets/{dataset_id}/dpc/magnitude")
def get_magnitude(dataset_id: str, request: Request):
    """The magnitude of a DPC object's deflection (its brightness)."""
    session = _session(request)
    try:
        ds = session.get_dataset(dataset_id)
        data = session.dpc_magnitude(ds)
    except KeyError:
        raise HTTPException(404, f"Unknown dataset id: {dataset_id}")
    except ValueError as e:
        raise HTTPException(422, str(e))
    return array_response(data)
