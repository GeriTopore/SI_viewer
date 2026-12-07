"""4D-STEM: polar patterns, virtual images, Bragg vectors and their map,
the lattice fit and strain maps, and orientation maps, redone from their
source's new data. Disk detection, detectors and the lattice are in pattern
pixels (they follow a rebin in Q); strain regions in scan pixels."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..propagation import Param, Process, register

PER_ANGSTROM = {"1/Å": 1.0, "1/A": 1.0, "1/nm": 10.0}


def _request(session):
    """What the API helpers take a session from."""
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(session=session)))


def _http(fn, *args):
    """An API helper's HTTPException as a ValueError (a step that can't be redone)."""
    from fastapi import HTTPException

    try:
        return fn(*args)
    except HTTPException as e:
        raise ValueError(str(e.detail)) from None


def _scan_signal(cube, data, title, quantity="Intensity"):
    import hyperspy.api as hs

    signal = hs.signals.Signal2D(np.asarray(data, dtype=np.float32))
    for axis, src in zip(signal.axes_manager.signal_axes, cube.signal.axes_manager.navigation_axes):
        axis.name, axis.scale, axis.offset, axis.units = src.name, src.scale, src.offset, src.units
    signal.metadata.General.title = title
    signal.metadata.set_item("Signal.quantity", quantity)
    return signal


# ---------- polar patterns ----------


def _polar_options(d) -> dict | None:
    """``d``'s polar transform settings: its record, or (made before the
    record was kept) the ones ``polar_scan`` wrote into its metadata."""
    rec = (d.polar or {}).get("options")
    if rec:
        return rec
    md = d.signal.metadata.get_item("Processing.si_viewer.polar")
    if md is None:
        return None
    plain = lambda v: None if isinstance(v, str) and v == "_None_" else v.item() if hasattr(v, "item") else v  # noqa: E731
    return {k: plain(v) for k, v in md.as_dictionary().items()}


def _redo_polar(session, d, values) -> None:
    from ..processing.orientation import PolarOptions, polar_scan

    kept = _polar_options(d)
    if kept is None:
        raise ValueError(NO_POLAR_RECORD)
    cube = session.datasets[d.made_from["id"]]
    options = PolarOptions(**{**kept, **{k: v for k, v in values.items() if k == "npt"}})
    kx, ky = cube.signal.axes_manager.signal_axes
    per = PER_ANGSTROM.get(str(kx.units))
    if per is None:
        raise ValueError(f"{cube.title}'s patterns aren't calibrated (1/Å or 1/nm)")
    cal = cube.calibration or {}
    affine = cal.get("affine") if options.ellipse and cal.get("ring") else None
    polar = polar_scan(cube.signal, [(a.scale, a.offset, a.units) for a in (ky, kx)], affine, options, per, None)
    polar.metadata.General.title = d.title
    d.replace_signal(polar)
    d.polar = {"source": cube.id, **(d.polar or {}), "options": options.model_dump(),
               "axes": [{"scale": float(a.scale), "offset": float(a.offset), "units": str(a.units)} for a in (ky, kx)]}


NO_POLAR_RECORD = "Its polar transform settings weren't kept: make it again"
register(Process(
    "polar", "Polar transform", _redo_polar, rate=0.02, calibrated=True,
    params=lambda d: [Param("npt", "Radial points", o["npt"], unit="", integer=True, minimum=10)]
    if (o := _polar_options(d)) else [],
    cannot=lambda s, d, src: None if _polar_options(d) else NO_POLAR_RECORD,
))


# ---------- virtual images ----------


def _detector_params(det: dict) -> list[Param]:
    shape = det.get("shape", "circle")
    out: list[Param] = []
    if shape in ("circle", "annulus", "point"):
        out += [Param("cx", "Centre x", det["cx"], "x"), Param("cy", "Centre y", det["cy"], "y")]
    if shape in ("circle", "annulus", "apertures"):
        out.append(Param("r", "Radius", det["r"], minimum=0))
    if shape == "annulus":
        out.append(Param("r_inner", "Inner radius", det["r_inner"], minimum=0))
    if shape == "rectangle":
        out += [Param(k, label, det[k], kind) for k, label, kind in (
            ("x0", "Left", "x"), ("y0", "Top", "y"), ("x1", "Right", "x"), ("y1", "Bottom", "y"))]
    for i, a in enumerate(det.get("apertures") or []):
        out += [Param(f"apertures.{i}.x", f"Aperture {i + 1} x", a["x"], "x"),
                Param(f"apertures.{i}.y", f"Aperture {i + 1} y", a["y"], "y")]
        if a.get("r") is not None:
            out.append(Param(f"apertures.{i}.r", f"Aperture {i + 1} radius", a["r"], minimum=0))
    return out


def _with(det: dict, values: dict) -> dict:
    """``det`` with ``values`` ("cx", "apertures.0.x", …) set."""
    det = {**det, "apertures": [dict(a) for a in det.get("apertures") or []]}
    for name, v in values.items():
        parts = name.split(".")
        if parts[0] == "apertures" and len(parts) == 3:
            det["apertures"][int(parts[1])][parts[2]] = v
        elif name in det:
            det[name] = v
    return det


def _redo_virtual(session, d, values) -> None:
    from ..processing import fourd

    cube = session.datasets[d.made_from["id"]]
    if d.virtual.get("source") == "vectors":
        raise ValueError("A digital dark field: make it again from the new Bragg vectors")
    det = fourd.Detector(**_with(d.virtual["detector"], values))
    image = fourd.virtual_image(cube.signal.data, det, d.virtual["response"],
                                float(cube.signal.axes_manager.signal_axes[0].scale or 1.0))
    d.replace_signal(_scan_signal(cube, image, d.title))
    d.virtual = {**d.virtual, "detector": det.model_dump()}


register(Process(
    "virtual", "Virtual image", _redo_virtual, rate=0.005,
    params=lambda d: _detector_params(d.virtual["detector"]),
    cannot=lambda s, d, src: "A digital dark field: make it again from the new Bragg vectors"
    if d.virtual.get("source") == "vectors" else None,
))


# ---------- Bragg vectors and their map ----------


def _disk_params(d) -> list[Param]:
    o = d.disks["options"]
    out = []
    if o.get("template") == "disc" and o.get("radius"):
        out.append(Param("radius", "Disc radius", o["radius"], minimum=0.5))
    out += [Param("min_spacing", "Min. spacing", o["min_spacing"], integer=True, minimum=1),
            Param("edge", "Edge", o["edge"], integer=True, minimum=0)]
    return out


def _redo_disks(session, d, values) -> None:
    from ..api.fourd import _template
    from ..processing import disks
    from ..processing.disks import DiskOptions

    cube = session.datasets[d.made_from["id"]]
    opts = DiskOptions(**{**d.disks["options"], **values})
    template, info = _template(cube, opts)
    table = disks.find_all(cube.signal.data, template, opts, lambda f, m: None)
    bvm = disks.vector_map(table, tuple(cube.signal.data.shape[2:]), upsample=2)
    vectors = disks.to_vectors(table, cube.signal)
    ny, nx = cube.signal.data.shape[:2]
    session.set_bragg_vectors(cube, vectors, len(table),
                              {"options": opts.model_dump(), "template": info, "positions": int(ny * nx)}, bvm, upsample=2)
    session.remake_bragg_map(cube)


def _redo_bvm(session, d, values) -> None:
    vectors = session.datasets[d.made_from["id"]]
    session.remake_bragg_map(session.datasets[vectors.parent_id])


register(Process("disks", "Disk detection", _redo_disks, rate=0.05, params=_disk_params))
register(Process("bragg-map", "Bragg vector map", _redo_bvm, rate=0.001, follows=True))


# ---------- the lattice fit and strain maps ----------


def _lattice_params(d) -> list[Param]:
    lat = d.strain["lattice"]
    out = [Param("ox", "Origin x", lat["ox"], "x"), Param("oy", "Origin y", lat["oy"], "y")]
    for g in ("g1", "g2"):
        out += [Param(f"{g}x", f"{g} x", lat[f"{g}x"], "x"), Param(f"{g}y", f"{g} y", lat[f"{g}y"], "y")]
    out.append(Param("tolerance", "Tolerance", d.strain["options"]["tolerance"], minimum=0.01))
    return out


def _lattice_of(session, d):
    """The "Lattice fit" a strain dataset belongs to."""
    if d.strain.get("output") == "lattice":
        return d
    return next((x for x in session.datasets.values() if x.origin == "strain-fit"
                 and (x.strain or {}).get("output") == "lattice"
                 and x.strain.get("source_id") == d.strain.get("source_id")), d)


def _redo_lattice(session, d, values) -> None:
    from ..api.fourd import _centred_table, _strain_frame
    from ..processing import strain

    fit = _lattice_of(session, d)
    cube = session.datasets[fit.strain["source_id"]]
    lattice = strain.StrainLattice(**{**fit.strain["lattice"], **{k: v for k, v in values.items() if k != "tolerance"}})
    options = strain.FitOptions(**{**fit.strain["options"], **{k: v for k, v in values.items() if k == "tolerance"}})
    table, _ = _http(_centred_table, _request(session), cube)
    frame, how = _strain_frame(session, cube)
    ny, nx = cube.signal.data.shape[:2]
    result = strain.fit_lattice(table, (ny, nx), lattice, options, frame)
    session.set_strain_fit(cube, result, {"lattice": lattice.model_dump(), "options": options.model_dump(), "frame": how})


def _region_params(d) -> list[Param]:
    region = (d.strain.get("reference") or {}).get("region")
    if not region:
        return []
    if region["kind"] == "polygon":
        return [Param("region", "Reference region", "polygon", "check", "navigation")]
    return [Param(f"region.{k}", label, region[k], kind, "navigation") for k, label, kind in (
        ("x0", "Reference left", "x"), ("y0", "Reference top", "y"), ("x1", "Reference right", "x"),
        ("y1", "Reference bottom", "y"))]


def _redo_maps(session, d, values) -> None:
    from ..api.fourd import StrainReferenceBody, _strain_reference
    from ..processing import strain

    cube = session.datasets[d.strain["source_id"]]
    ref = d.strain.get("reference") or {}
    region = ref.get("region")
    if region is not None:
        region = {**region, **{k.split(".", 1)[1]: v for k, v in values.items() if k.startswith("region.")}}
    body = StrainReferenceBody(region=region, axes=d.strain.get("axes") or {})
    fit, data, basis, n, x_axis = _http(_strain_reference, _request(session), cube, body)
    from ..api.fourd import _reference_summary

    reference = _reference_summary(basis, n, x_axis)
    meta = {"reference": {**reference, "region": region}, "axes": body.axes.model_dump(),
            "fit": {k: fit.strain.get(k) for k in ("lattice", "options", "frame")}}
    session.set_strain_maps(cube, strain.strain_maps(data, basis, x_axis), meta)


_FIT_OUTPUTS = ("lattice", "count", "residual")
register(Process(
    "strain-fit", "Lattice fit", _redo_lattice, rate=0.02, params=_lattice_params,
    applies=lambda d: (d.strain or {}).get("output") == "lattice",
))
register(Process(
    "strain-fit", "Lattice fit", _redo_lattice, rate=0.02, follows=True,
    applies=lambda d: (d.strain or {}).get("output") in ("count", "residual"),
))
register(Process(
    "strain-fit", "Strain maps", _redo_maps, rate=0.005, params=_region_params,
    applies=lambda d: (d.strain or {}).get("output") not in _FIT_OUTPUTS,
))


# ---------- orientation maps ----------


def _map_of(session, d):
    rec = d.orientation or {}
    return d if rec.get("output") == "map" else session.datasets.get(rec.get("map_id"), d)


def _redo_omap(session, d, values) -> None:
    from ..api.orientation import _phase_set
    from ..processing import orientation
    from ..processing.orientation import MapOptions

    omap = _map_of(session, d)
    rec = omap.orientation
    polar = session.datasets.get(rec["polar"])
    data = session.datasets.get(omap.parent_id)
    if polar is None or data is None:
        raise ValueError("Its polar patterns are gone")
    phases = _http(_phase_set, _request(session), rec["templates"])
    options = MapOptions(**rec["options"])
    blocks = [orientation.match_scan(polar.signal, sim, options, lambda f, m: None) for _, sim, _ in phases]
    results = blocks[0] if len(blocks) == 1 else np.stack(blocks)
    keep = ("templates", "polar", "options", "phase", "phases")
    session.set_orientation_map(data, results, {k: rec[k] for k in keep if k in rec})


register(Process(
    "orientation-map", "Orientation map", _redo_omap, rate=0.012,
    source=lambda d: (d.orientation or {}).get("polar") or d.parent_id,
    applies=lambda d: (d.orientation or {}).get("output") == "map",
))
register(Process(
    "orientation-map", "Orientation map", _redo_omap, rate=0.012, follows=True,
    applies=lambda d: (d.orientation or {}).get("output") != "map",
))
