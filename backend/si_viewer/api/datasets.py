"""Dataset summaries, metadata, display data and calibration."""

from __future__ import annotations

import json
from typing import Literal

import numpy as np
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel

from ..processing.frames import NotApplicable, bin2d, complex_frame, get_frame, get_spectrum, navigator_sources
from ..session import NotAvailable

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


def _dataset(request: Request, dataset_id: str):
    try:
        return request.app.state.session.get_dataset(dataset_id)
    except KeyError:
        raise HTTPException(404, f"Unknown dataset id: {dataset_id}")


def array_response(arr: np.ndarray, **meta) -> Response:
    """Raw little-endian float32 bytes; shape and extra info in headers."""
    arr = np.ascontiguousarray(arr, dtype="<f4")
    return Response(
        arr.tobytes(),
        media_type="application/octet-stream",
        headers={
            "X-Array-Shape": ",".join(map(str, arr.shape)),
            "X-Array-Meta": json.dumps(meta),
            "Cache-Control": "no-store",
        },
    )


@router.get("/{dataset_id}")
def get_dataset(dataset_id: str, request: Request) -> dict:
    return _dataset(request, dataset_id).summary()


@router.post("/{dataset_id}/load")
def load_dataset(dataset_id: str, request: Request) -> dict:
    """Load the dataset into RAM (spectrum images: makes cursor/ROI work fast)."""
    ds = _dataset(request, dataset_id)
    try:
        ds.materialise()
    except NotAvailable as e:
        raise HTTPException(400, str(e))
    return ds.summary()


@router.get("/{dataset_id}/frame")
def frame(
    dataset_id: str, request: Request, index: int = 0, projection: str | None = None,
    bin: int = 1, parts: bool = False,
) -> Response:
    """The 2D array shown for ``ds``; ``parts``: of complex data, its phase
    (degrees) and magnitude, (2, h, w), as drawn."""
    ds = _dataset(request, dataset_id)
    bin = 1 if ds.is_line_scan else max(1, min(bin, 64))
    try:
        if parts:
            arr = complex_frame(ds, index=index, projection=projection, bin=bin)
        else:
            arr = get_frame(ds, index=index, projection=projection, bin=bin)
    except NotApplicable as e:
        raise HTTPException(400, str(e))
    except IndexError as e:
        raise HTTPException(416, str(e))
    return array_response(arr, bin=bin, index=index, projection=projection)


def _region(ds, x0, y0, x1, y1) -> tuple[int, int, int, int]:
    """A stack's region [y0:y1, x0:x1] (px), clipped to its frames (default all of them)."""
    if ds.kind.value != "stack":
        raise HTTPException(400, "Only a stack has a volume")
    height, width = ds.signal.axes_manager.signal_shape[::-1]
    x0, x1 = max(0, x0 or 0), min(width, width if x1 is None else x1)
    y0, y1 = max(0, y0 or 0), min(height, height if y1 is None else y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise HTTPException(422, "The region is too small")
    return x0, y0, x1, y1


def _region_frames(ds, x0, y0, x1, y1) -> np.ndarray:
    """The stack's frames as shown (filters applied) cut to the region: [frame, row, column]."""
    if not ds.filter_spec.has_spatial:
        get_frame(ds, index=0)  # loads a lazy stack that fits in memory
        return np.asarray(ds.signal.data[:, y0:y1, x0:x1], np.float32)
    n = ds.signal.axes_manager.navigation_size
    return np.stack([get_frame(ds, index=i)[y0:y1, x0:x1] for i in range(n)])


@router.get("/{dataset_id}/volume")
def volume(
    dataset_id: str, request: Request, max_size: int = 256, max_depth: int = 512,
    x0: int | None = None, y0: int | None = None, x1: int | None = None, y1: int | None = None,
) -> Response:
    """A stack's frames as shown (filters applied), cut to [y0:y1, x0:x1] (px;
    default the whole frame) and binned so neither side is over ``max_size``
    and there are at most ``max_depth`` frames (``zbin`` consecutive frames
    averaged): (frames, height, width), for a 3D view."""
    ds = _dataset(request, dataset_id)
    x0, y0, x1, y1 = _region(ds, x0, y0, x1, y1)
    bin = max(1, -(-max(x1 - x0, y1 - y0) // max(16, min(max_size, 1024))))
    n = int(ds.signal.axes_manager.navigation_size)
    zbin = max(1, -(-n // max(1, max_depth)))
    # Whole bins from the region's corner: frames are binned from their own
    # corner, so a region not on the bin grid is cut first, then binned.
    frames = (get_frame(ds, index=i)[y0:y1, x0:x1] for i in range(n))
    arr = np.stack([bin2d(f, bin) for f in frames])
    if zbin > 1:
        # shortcut: the last few frames (n % zbin) are dropped, as a region's remainder is.
        arr = arr[: n // zbin * zbin].reshape(n // zbin, zbin, *arr.shape[1:]).mean(axis=1)
    return array_response(arr, bin=bin, zbin=zbin, x0=x0, y0=y0)


class SectionSlab(BaseModel):
    """Pixels with lo ≤ n·r ≤ hi kept: ``normal`` (along columns, along rows),
    r from the region's centre, in the axes' units."""

    normal: tuple[float, float]
    lo: float
    hi: float


class DepthSectionBody(BaseModel):
    x0: int | None = None
    y0: int | None = None
    x1: int | None = None
    y1: int | None = None
    # The section's direction across, a unit vector (along columns, along rows).
    across: tuple[float, float]
    slab: SectionSlab | None = None


@router.post("/{dataset_id}/depth-section")
def depth_section_route(dataset_id: str, body: DepthSectionBody, request: Request) -> Response:
    """A depth stack's region (in its slab) averaged along the direction
    perpendicular to ``across``: (frames, positions), at full resolution;
    ``step`` is the distance between positions."""
    from ..processing.depth_section import depth_section

    ds = _dataset(request, dataset_id)
    x0, y0, x1, y1 = _region(ds, body.x0, body.y0, body.x1, body.y1)
    sx, sy = (float(a.scale) for a in ds.signal.axes_manager.signal_axes)
    slab = body.slab and (*body.slab.normal, body.slab.lo, body.slab.hi)
    try:
        arr, step = depth_section(_region_frames(ds, x0, y0, x1, y1), (sx, sy), body.across, slab)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return array_response(arr, step=step)


@router.get("/{dataset_id}/spectrum")
def spectrum(dataset_id: str, request: Request) -> Response:
    try:
        arr = get_spectrum(_dataset(request, dataset_id))
    except NotApplicable as e:
        raise HTTPException(400, str(e))
    return array_response(arr)


@router.get("/{dataset_id}/navigators")
def navigators(dataset_id: str, request: Request) -> list[dict]:
    ds = _dataset(request, dataset_id)
    try:
        return navigator_sources(ds, request.app.state.session.siblings(ds))
    except NotApplicable as e:
        raise HTTPException(400, str(e))


class AxisCalibration(BaseModel):
    index: int
    scale: float | None = None
    offset: float | None = None
    units: str | None = None


@router.patch("/{dataset_id}/axes")
def calibrate_axes(dataset_id: str, body: list[AxisCalibration], request: Request) -> dict:
    ds = _dataset(request, dataset_id)
    n_axes = len(ds.signal.axes_manager._axes)
    for cal in body:
        if not 0 <= cal.index < n_axes:
            raise HTTPException(422, f"Axis index {cal.index} out of range")
        try:
            ds.set_axis_calibration(cal.index, cal.scale, cal.offset, cal.units)
        except ValueError as e:
            raise HTTPException(422, str(e))
    return ds.summary()


class TypeBody(BaseModel):
    type: Literal["stack", "ptycho", "spectrum_image"]


@router.put("/{dataset_id}/type")
def put_type(dataset_id: str, body: TypeBody, request: Request) -> dict:
    """Say what 3D data is, where the file doesn't (one of its
    ``data_types``). Returns the dataset and its file."""
    ds = _dataset(request, dataset_id)
    session = request.app.state.session
    try:
        session.set_data_type(ds, body.type)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"dataset": ds.summary(), "file": session.file_of(ds).summary(session)}


class TitleBody(BaseModel):
    title: str


@router.put("/{dataset_id}/title")
def rename_dataset(dataset_id: str, body: TitleBody, request: Request) -> dict:
    """Rename a dataset; the name is kept when its data is recomputed."""
    ds = _dataset(request, dataset_id)
    try:
        ds.rename(body.title)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return ds.summary()


class MicroscopeBody(BaseModel):
    beam_energy: float | None = None
    convergence_angle: float | None = None
    collection_angle: float | None = None


@router.patch("/{dataset_id}/microscope")
def set_microscope(dataset_id: str, body: MicroscopeBody, request: Request) -> dict:
    """Set an EELS dataset's beam energy (kV), convergence and collection
    angles (mrad), as its quantification needs."""
    ds = _dataset(request, dataset_id)
    try:
        ds.set_microscope(**body.model_dump())
    except ValueError as e:
        raise HTTPException(422, str(e))
    return ds.summary()


@router.get("/{dataset_id}/thumbnail")
def get_thumbnail(dataset_id: str, request: Request, size: int = 256) -> Response:
    dataset = _dataset(request, dataset_id)
    png = request.app.state.session.thumbnail(dataset, max(32, min(size, 512)))
    # Dataset ids are never reused, so the image can be cached indefinitely.
    return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=31536000, immutable"})


@router.get("/{dataset_id}/metadata")
def get_metadata(dataset_id: str, request: Request) -> dict:
    signal = _dataset(request, dataset_id).signal
    return {
        "metadata": jsonable(signal.metadata.as_dictionary()),
        "original_metadata": jsonable(signal.original_metadata.as_dictionary()),
    }


def jsonable(value):
    """Convert HyperSpy metadata (with NumPy scalars/arrays) to plain JSON types."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size <= 1024 else f"<array {value.shape} {value.dtype}>"
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


# ---------- propagating a change downstream ----------


@router.get("/{dataset_id}/propagation")
def propagation(dataset_id: str, request: Request) -> dict:
    """What propagating this dataset's change redoes, in order (see
    ``Session.propagation``), and the estimated seconds of it all."""
    steps = request.app.state.session.propagation(_dataset(request, dataset_id))
    return {"steps": steps, "seconds": sum(s["seconds"] for s in steps if not s["reason"])}


class PropagateBody(BaseModel):
    # Settings to redo with instead of the suggested ones: {dataset id: {name: value}}.
    params: dict[str, dict] = {}
    # Datasets not redone, with what is made from them.
    skip: list[str] = []


@router.post("/{dataset_id}/propagate")
def propagate(dataset_id: str, request: Request, body: PropagateBody | None = None) -> dict:
    """Redo everything made from this dataset that is out of date (a job),
    each with the settings its source's new grid suggests or ``params``.
    The job's result is ``{file, done, failed}``."""
    session = request.app.state.session
    ds = _dataset(request, dataset_id)
    if not session.propagation(ds):
        raise HTTPException(409, f"Nothing made from {ds.title} is out of date")
    params = body.params if body else {}
    skip = body.skip if body else []

    def run(job) -> dict:
        result = session.propagate(ds, params, lambda f, m: job.report(f, m), skip)
        return {"file": session.file_of(ds).summary(session), **result}

    return request.app.state.jobs.submit("propagate", f"Propagate {ds.title}", run).summary()
