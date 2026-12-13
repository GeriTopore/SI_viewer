"""4D-STEM: DPC and centre of mass, virtual images, Bragg vectors and their map, the direct beam and centring, calibration, polar transforms, strain and orientation maps. ``Session`` inherits these (see ``session.py``)."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

# session.py imports this module once its own names are defined.
from . import session as _session
from .session import Dataset, DatasetKind, _detector_info, _new_id


class DpcInput(NamedTuple):
    """A quadrant's image for DPC: a dataset (an image, or a stack), or, as
    ``<id>#<k>``, segment ``k`` of a segment stack (``n`` segments along its
    last axis; its other axes are combinations): an image, or a stack of the
    combinations."""

    ds: Dataset
    k: int | None = None
    n: int = 1

    @property
    def ref(self) -> str:
        return self.ds.id if self.k is None else f"{self.ds.id}#{self.k}"

    @property
    def shape(self) -> tuple:
        shape = tuple(self.ds.signal.data.shape)
        if self.k is None:
            return shape
        return shape[1:] if shape[0] == self.n else (shape[0] // self.n, *shape[1:])

    def data(self) -> np.ndarray:
        self.ds.materialise()
        data = np.asarray(self.ds.signal.data, np.float64)
        if self.k is None:
            return data
        return data[self.k] if len(data) == self.n else data[self.k::self.n]


class FourDMixin:
    # ---------- orientation mapping: templates under their Structures ----------

    def add_templates(self, structure: Dataset, record: dict, title: str) -> Dataset:
        """A new "Templates" object under ``structure`` (its ``templates``
        record). Titles repeated get a number."""
        import hyperspy.api as hs

        with self._lock:
            taken = {d.title for d in self.siblings(structure) if d.parent_id == structure.id}
            name, k = title, 2
            while name in taken:
                name, k = f"{title} ({k})", k + 1
            signal = hs.signals.BaseSignal(np.zeros(1, dtype=np.uint8))
            signal.metadata.General.title = name
            ds = Dataset(
                id=_new_id(), file_id=structure.file_id, signal=signal, kind=DatasetKind.OTHER,
                origin="templates", parent_id=structure.id, templates=dict(record),
            )
            self.datasets[ds.id] = ds
            self.files[structure.file_id].dataset_ids.append(ds.id)
        return ds

    # ---------- DPC and iDPC from the quadrants of a segmented detector ----------

    def dpc_quadrants(self, inputs: dict[str, str]) -> dict[str, DpcInput]:
        """The four images ``inputs`` (letter -> dataset id, or ``<id>#<k>``
        for a segment stack's segment k) checked: images (or stacks) of one
        size, each summed from segments of the quadrant its letter stands for
        (A: 0, B: 1, C: 2, D: 3, from the segment numbers recorded at
        acquisition). ValueError otherwise."""
        from .processing.dpc import LETTERS, quadrant

        if sorted(inputs) != list(LETTERS):
            raise ValueError("Choose an image for each of A, B, C and D")
        out = {}
        for q, letter in enumerate(LETTERS):
            ident, _, k = inputs[letter].partition("#")
            ds = self.get_dataset(ident)
            if ds.kind not in (DatasetKind.IMAGE, DatasetKind.STACK):
                raise ValueError(f"{ds.title} is not an image or a stack")
            det = _detector_info(ds.loaded_signal)
            if det is None:
                raise ValueError(f"{ds.title} has no detector segments recorded")
            frames = det.get("frames") or []
            if k:
                if not 0 <= int(k) < len(frames) or ds.signal.data.shape[0] % len(frames):
                    raise ValueError(f"{ds.title} has no segment {k}")
                segments, item = frames[int(k)], DpcInput(ds, int(k), len(frames))
            else:
                segments, item = det["segments"], DpcInput(ds)
            found = quadrant(segments)
            if found != q:
                raise ValueError(
                    f"{ds.title} is segments {', '.join(map(str, segments))} (quadrant {LETTERS[found]}), not {letter}"
                )
            out[letter] = item
        if len({len(x.shape) for x in out.values()}) != 1:
            raise ValueError("The four must be all images or all stacks")
        if len({x.shape for x in out.values()}) != 1:
            raise ValueError("The four must be of one size (stacks: the same frames, all aligned or none)")
        return out

    @staticmethod
    def _dpc_arrays(q: dict[str, DpcInput]) -> list[np.ndarray]:
        """The data of the four quadrant images (or stacks), as shown."""
        return [q[k].data() for k in "ABCD"]

    def dpc_rotation(self, inputs: dict[str, str], normalise: bool = True) -> dict:
        """The rotation (and mirror) of the detector found from the data."""
        from .processing.dpc import differences, find_rotation

        dx, dy = differences(*self._dpc_arrays(self.dpc_quadrants(inputs)), normalise=normalise)
        if dx.ndim == 3:  # stacks: from their mean (the rotation is the same in every frame)
            dx, dy = dx.mean(axis=0), dy.mean(axis=0)
        return find_rotation(dx, dy)

    # ---------- 4D-STEM ----------

    def add_virtual_image(self, cube: Dataset, data: np.ndarray, detector: dict, response: str, title: str,
                          made: dict | None = None) -> Dataset:
        """A virtual image of 4D-STEM data (``data``: [y, x]) under it, with
        the scan's calibration and the detector it was made with (and
        ``made``: e.g. a digital dark field's source and weight); titled
        ``title`` ("… 2", … if taken). Returns it."""
        import hyperspy.api as hs

        if cube.kind is not DatasetKind.DIFFRACTION4D:
            raise ValueError(f"{cube.title} is not 4D-STEM data")
        if data.shape != tuple(cube.signal.data.shape[:2]):
            raise ValueError("The image's shape is not the scan's")
        signal = hs.signals.Signal2D(np.asarray(data, dtype=np.float32))
        for axis, src in zip(signal.axes_manager.signal_axes, cube.signal.axes_manager.navigation_axes):
            axis.name, axis.scale, axis.offset, axis.units = src.name, src.scale, src.offset, src.units
        signal.metadata.set_item("Signal.quantity", "Intensity")
        with self._lock:
            taken = {d.title for d in self.datasets.values() if d.parent_id == cube.id}
        if title in taken:
            title = next(f"{title} {i}" for i in range(2, 10000) if f"{title} {i}" not in taken)
        signal.metadata.General.title = title
        ds = Dataset(
            id=_new_id(), file_id=cube.file_id, signal=signal, kind=DatasetKind.IMAGE, origin="virtual",
            parent_id=cube.id, virtual={"source_id": cube.id, "detector": detector, "response": response, **(made or {})},
        )
        with self._lock:
            self.datasets[ds.id] = ds
            ids = self.files[cube.file_id].dataset_ids
            after = [i for i in ids if self.datasets[i].parent_id == cube.id]
            ids.insert(ids.index(after[-1] if after else cube.id) + 1, ds.id)
        return ds

    def set_bragg_vectors(self, cube: Dataset, vectors, count: int, info: dict, bvm: np.ndarray, upsample: int) -> Dataset:
        """The Bragg disks found in 4D-STEM data: "Bragg vectors" under it
        (pyxem ``DiffractionVectors``, ``processing.disks.to_vectors``; kind
        "other", origin "disks"; ``count`` disks) and its "Bragg vector map"
        image under that (origin "bragg-map", ``upsample`` × finer than the
        pattern). Made again in place. Returns the vectors."""
        import hyperspy.api as hs

        if cube.kind is not DatasetKind.DIFFRACTION4D:
            raise ValueError(f"{cube.title} is not 4D-STEM data")
        info = {**info, "source_id": cube.id, "count": int(count)}
        table_signal = vectors
        table_signal.metadata.General.title = "Bragg vectors"
        map_signal = hs.signals.Signal2D(np.asarray(bvm, dtype=np.float32))
        map_signal.metadata.General.title = "Bragg vector map"
        map_signal.metadata.set_item("Signal.quantity", "Disks")
        for axis, src in zip(map_signal.axes_manager.signal_axes, cube.signal.axes_manager.signal_axes):
            axis.name, axis.units = src.name, src.units
            axis.scale = src.scale / upsample
            axis.offset = src.offset - src.scale / 2 + src.scale / (2 * upsample)
        with self._lock:
            vectors = next((d for d in self.datasets.values() if d.origin == "disks" and d.parent_id == cube.id), None)
            bvm_ds = vectors and next(
                (d for d in self.datasets.values() if d.origin == "bragg-map" and d.parent_id == vectors.id), None
            )
        if vectors is not None:
            vectors.replace_signal(table_signal)
            vectors.disks = info
        else:
            vectors = Dataset(id=_new_id(), file_id=cube.file_id, signal=table_signal, kind=DatasetKind.OTHER,
                              origin="disks", parent_id=cube.id, disks=info)
            with self._lock:
                self.datasets[vectors.id] = vectors
                ids = self.files[cube.file_id].dataset_ids
                after = [i for i in ids if self.datasets[i].parent_id == cube.id]
                ids.insert(ids.index(after[-1] if after else cube.id) + 1, vectors.id)
        if bvm_ds is not None:
            bvm_ds.replace_signal(map_signal)
            bvm_ds.disks = info
        else:
            bvm_ds = Dataset(id=_new_id(), file_id=cube.file_id, signal=map_signal, kind=DatasetKind.IMAGE,
                             origin="bragg-map", parent_id=vectors.id, disks=info)
            with self._lock:
                self.datasets[bvm_ds.id] = bvm_ds
                ids = self.files[cube.file_id].dataset_ids
                ids.insert(ids.index(vectors.id) + 1, bvm_ds.id)
        return vectors

    def set_beam_shifts(self, cube: Dataset, shifts: np.ndarray, info: dict) -> list[Dataset]:
        """The direct beam found in 4D-STEM data: pyxem's shifts ([y, x, 2])
        as "Beam shift x" and "Beam shift y" images under it (origin
        "beam-shift", px, on the scan). Made again in place. Returns them."""
        import hyperspy.api as hs

        if cube.kind is not DatasetKind.DIFFRACTION4D:
            raise ValueError(f"{cube.title} is not 4D-STEM data")
        out = []
        for k, axis in enumerate(("x", "y")):
            signal = hs.signals.Signal2D(np.ascontiguousarray(shifts[..., k], dtype=np.float32))
            for a, src in zip(signal.axes_manager.signal_axes, cube.signal.axes_manager.navigation_axes):
                a.name, a.scale, a.offset, a.units = src.name, src.scale, src.offset, src.units
            signal.metadata.General.title = f"Beam shift {axis}"
            signal.metadata.set_item("Signal.quantity", "Shift (px)")
            beam = {**info, "source_id": cube.id, "axis": axis}
            with self._lock:
                earlier = next((d for d in self.datasets.values() if d.origin == "beam-shift"
                                and d.parent_id == cube.id and d.beam and d.beam.get("axis") == axis), None)
            if earlier is not None:
                earlier.replace_signal(signal)
                earlier.beam = beam
                out.append(earlier)
                continue
            ds = Dataset(id=_new_id(), file_id=cube.file_id, signal=signal, kind=DatasetKind.IMAGE,
                         origin="beam-shift", parent_id=cube.id, beam=beam)
            with self._lock:
                self.datasets[ds.id] = ds
                ids = self.files[cube.file_id].dataset_ids
                after = [i for i in ids if self.datasets[i].parent_id == cube.id]
                ids.insert(ids.index(after[-1] if after else cube.id) + 1, ds.id)
            out.append(ds)
        return out

    def beam_shifts_of(self, cube: Dataset) -> np.ndarray | None:
        """The shifts found for 4D-STEM data ([y, x, 2]), if its beam was found."""
        with self._lock:
            found = {d.beam["axis"]: d for d in self.datasets.values()
                     if d.origin == "beam-shift" and d.parent_id == cube.id and d.beam}
        if set(found) != {"x", "y"}:
            return None
        return np.stack([np.asarray(found["x"].signal.data), np.asarray(found["y"].signal.data)], axis=-1)

    def centre_patterns(self, cube: Dataset, shifts: np.ndarray, in_place: bool = True, report=None) -> Dataset:
        """Shift every pattern of 4D-STEM data by ``shifts`` so the beam is at
        the centre (``processing.centring.centre``): in place (a new revision;
        the file is unchanged), or as a copy under it (origin "centred").
        Returns the dataset centred. ValueError for data too big to hold."""
        from .processing.centring import centre

        if cube.kind is not DatasetKind.DIFFRACTION4D:
            raise ValueError(f"{cube.title} is not 4D-STEM data")
        if cube.lazy:
            if cube.signal.data.nbytes * 4 > _session.DIFFRACTION4D_IN_MEMORY_LIMIT:
                raise ValueError(f"{cube.title} is too big to centre in memory: bin it first")
            cube.materialise()
        if shifts.shape[:2] != tuple(cube.signal.data.shape[:2]):
            raise ValueError("The shifts are not on this scan (was it binned since?)")
        centred = centre(cube.signal, shifts, report)
        if not in_place:
            return self.copy_as(cube, "centred", f"{cube.title} (centred)", signal=centred)
        centred.metadata.General.title = cube.signal.metadata.General.title
        cube.replace_signal(centred)
        return cube

    def centre_axes(self, cube: Dataset, shifts: np.ndarray) -> tuple[float, float]:
        """Put the pattern axes' 0 on the beam (``shifts``' median over the
        scan) without moving any pattern: for data whose descan is negligible
        (no resampling). Returns where the 0 now is (x, y; pattern px, pixel
        i spanning [i, i + 1))."""
        from .processing.centring import beam_positions

        if cube.kind is not DatasetKind.DIFFRACTION4D:
            raise ValueError(f"{cube.title} is not 4D-STEM data")
        if shifts.shape[:2] != tuple(cube.signal.data.shape[:2]):
            raise ValueError("The shifts are not on this scan (was it binned since?)")
        h, w = cube.signal.data.shape[2:]
        bx, by = (float(v) for v in np.nanmedian(beam_positions(shifts, (h, w)).reshape(-1, 2), axis=0))
        axes = cube.signal.axes_manager
        kx, ky = axes.signal_axes
        # Index coordinates (pixel i centred on i): the axis value there is 0.
        for axis, at in ((kx, bx - 0.5), (ky, by - 0.5)):
            cube.set_axis_calibration(axes._axes.index(axis), offset=-at * axis.scale)
        return bx, by

    def polar_transform(self, cube: Dataset, options, in_place: bool = False, report=None) -> Dataset:
        """The polar transform of every pattern of 4D-STEM data
        (``processing.orientation.polar_scan``, pyxem's, with the
        calibration's ellipse when ``options.ellipse``): as a copy under it
        (origin "polar"), or in place (a new revision; the file is unchanged).
        Returns the dataset made. ValueError when the patterns aren't
        calibrated (1/Å or 1/nm) or the data is too big."""
        from .processing.orientation import polar_scan

        if cube.kind is not DatasetKind.DIFFRACTION4D:
            raise ValueError(f"{cube.title} is not 4D-STEM data")
        kx, ky = cube.signal.axes_manager.signal_axes
        per = {"1/Å": 1.0, "1/A": 1.0, "1/nm": 10.0}.get(str(kx.units))
        if per is None:
            raise ValueError("Calibrate the pattern's pixel size first (1/Å or 1/nm)")
        if cube.signal.metadata.get_item("Signal.signal_type") == "polar_diffraction":
            raise ValueError(f"{cube.title} is already a polar transform")
        if cube.lazy and cube.signal.data.nbytes > _session.DIFFRACTION4D_IN_MEMORY_LIMIT:
            raise ValueError(f"{cube.title} is too big to transform in memory: bin it first")
        cal = cube.calibration or {}
        affine = cal.get("affine") if options.ellipse and cal.get("ring") else None
        polar = polar_scan(cube.signal, [(a.scale, a.offset, a.units) for a in (ky, kx)], affine, options, per, report)
        record = {
            "source": None if in_place else cube.id,
            "axes": [{"scale": float(a.scale), "offset": float(a.offset), "units": str(a.units)} for a in (ky, kx)],
            "options": options.model_dump(),
        }
        if not in_place:
            made = self.copy_as(cube, "polar", f"{cube.title} (polar)", signal=polar)
            made.polar = record
            return made
        cube.replace_signal(polar)
        cube.polar = record
        return cube

    def calibrate_patterns(self, cube: Dataset, scale: float, units: str, ring: dict | None, info: dict) -> Dataset:
        """Calibrate 4D-STEM data's pattern axes: ``scale`` ``units`` per
        pixel, and 0 at ``ring``'s centre if given (pattern px, pixel i
        spanning [i, i + 1)), else the axes' offsets kept in the new units.
        The data isn't changed; the calibration is kept in ``calibration``.
        The ellipse kept (``set_ellipse``) is left as it is."""
        if cube.kind is not DatasetKind.DIFFRACTION4D:
            raise ValueError(f"{cube.title} is not 4D-STEM data")
        if not (np.isfinite(scale) and scale > 0):
            raise ValueError("The pixel size must be a positive number")
        axes = cube.signal.axes_manager.signal_axes  # [kx, ky]
        centre = (ring["cx"], ring["cy"]) if ring else None
        zeros = [
            (centre[k] - 0.5) if centre else (-axis.offset / axis.scale if axis.scale else 0.0)
            for k, axis in enumerate(axes)
        ]
        # What was calibrated before (the origin, the switches) is kept.
        old = cube.calibration or {}
        enabled = {**old.get("enabled", {}), "scale": True}
        cube.calibration = {**old, **info, "scale": float(scale), "units": units, "zero": zeros, "enabled": enabled}
        self.apply_calibration_axes(cube)
        self.remake_bragg_map(cube)
        return cube

    # ---------- the calibration of 4D-STEM data (py4DSTEM-style) ----------

    def origin_maps_of(self, cube: Dataset) -> dict[str, np.ndarray]:
        """The origin maps measured for 4D-STEM data: {"measured": [y, x, 2],
        "fitted": [y, x, 2]} (x, y pattern px; "fitted" when fitted)."""
        with self._lock:
            maps = [d for d in self.datasets.values()
                    if d.origin == "origin-map" and d.origin_map and d.origin_map.get("source_id") == cube.id]
        out = {}
        for kind in ("measured", "fitted"):
            parts = {d.origin_map["axis"]: d for d in maps if d.origin_map["kind"] == kind}
            if set(parts) == {"x", "y"}:
                out[kind] = np.stack([np.asarray(parts["x"].signal.data), np.asarray(parts["y"].signal.data)], axis=-1)
        return out

    def set_origin(self, cube: Dataset, measured: np.ndarray, fitted: np.ndarray | None, info: dict,
                   parent: Dataset | None = None) -> list[Dataset]:
        """The centring of 4D-STEM data: each scan position's origin (the
        direct beam: [y, x, 2] of x, y pattern px), as measured and as fitted
        (a descan plane; None: as measured), kept as "Origin x / y" and
        "Origin x / y (fit)" images (origin "origin-map") under ``parent``
        (the Bragg vector map when measured from the disks; else the data)
        and in its calibration (switched on). Made again in place (moved if
        the parent changed); the Bragg vector map is made again."""
        import hyperspy.api as hs

        if cube.kind is not DatasetKind.DIFFRACTION4D:
            raise ValueError(f"{cube.title} is not 4D-STEM data")
        parent = parent or cube
        wanted = [("measured", measured)] + ([("fitted", fitted)] if fitted is not None else [])
        with self._lock:
            old = [d for d in self.datasets.values()
                   if d.origin == "origin-map" and d.origin_map and d.origin_map.get("source_id") == cube.id]
        # Maps under another parent (measured from elsewhere before) go: made again under this one.
        for d in [d for d in old if d.parent_id != parent.id]:
            self._remove_tree(d)
        old = [d for d in old if d.parent_id == parent.id]
        out = []
        for kind, data in wanted:
            for k, axis in enumerate(("x", "y")):
                title = f"Origin {axis}" + (" (fit)" if kind == "fitted" else "")
                signal = hs.signals.Signal2D(np.ascontiguousarray(data[..., k], dtype=np.float32))
                for a, src in zip(signal.axes_manager.signal_axes, cube.signal.axes_manager.navigation_axes):
                    a.name, a.scale, a.offset, a.units = src.name, src.scale, src.offset, src.units
                signal.metadata.General.title = title
                signal.metadata.set_item("Signal.quantity", "Origin (px)")
                meta = {"axis": axis, "kind": kind, "source_id": cube.id}
                earlier = next((d for d in old if d.origin_map and d.origin_map.get("axis") == axis
                                and d.origin_map.get("kind") == kind), None)
                if earlier is not None:
                    earlier.replace_signal(signal)
                    earlier.origin_map = meta
                    out.append(earlier)
                    continue
                ds = Dataset(id=_new_id(), file_id=cube.file_id, signal=signal, kind=DatasetKind.IMAGE,
                             origin="origin-map", parent_id=parent.id, origin_map=meta)
                with self._lock:
                    self.datasets[ds.id] = ds
                    ids = self.files[cube.file_id].dataset_ids
                    after = [i for i in ids if self.datasets[i].parent_id == parent.id]
                    ids.insert(ids.index(after[-1] if after else parent.id) + 1, ds.id)
                out.append(ds)
        # Fitted maps no longer wanted (fitted "none" this time) go.
        if fitted is None:
            for d in old:
                if d.origin_map and d.origin_map.get("kind") == "fitted":
                    self._remove_tree(d)
        cal = cube.calibration or {}
        cube.calibration = {**cal, "origin": info, "enabled": {**cal.get("enabled", {}), "origin": True}}
        self.remake_bragg_map(cube)
        return out

    def set_ellipse(self, cube: Dataset, ring: dict) -> None:
        """Keep ``ring`` (an ellipse fitted: cx, cy, a, b, angle, radius,
        ellipticity; pattern px) in 4D-STEM data's calibration, with pyxem's
        affine making it circular, switched on: the Bragg vectors made
        circular (after the origin, before the rotation and pixel size); the
        Bragg vector map is made again."""
        from .processing import calibration

        if cube.kind is not DatasetKind.DIFFRACTION4D:
            raise ValueError(f"{cube.title} is not 4D-STEM data")
        if not (ring["a"] > 0 and ring["b"] > 0):
            raise ValueError("The ellipse's axes must be positive")
        cal = cube.calibration or {}
        cube.calibration = {**cal, "ring": dict(ring), "affine": calibration.affine_of(ring),
                            "enabled": {**cal.get("enabled", {}), "ellipse": True}}
        self.remake_bragg_map(cube)

    def set_qr_rotation(self, cube: Dataset, theta: float, mirror: bool, info: dict) -> None:
        """The rotation (degrees) and mirror turning 4D-STEM data's pattern
        axes into its scan's (py4DSTEM's QR rotation and flip, in
        ``processing.dpc.rotate``'s convention: y flipped, then rotated), kept
        in its calibration with how it was found (``info``) and switched on;
        the Bragg vector map is made again."""
        if cube.kind is not DatasetKind.DIFFRACTION4D:
            raise ValueError(f"{cube.title} is not 4D-STEM data")
        if not np.isfinite(theta):
            raise ValueError("The rotation must be a number")
        cal = cube.calibration or {}
        rotation = {**info, "theta": float(theta) % 360.0, "mirror": bool(mirror)}
        cube.calibration = {**cal, "rotation": rotation, "enabled": {**cal.get("enabled", {}), "rotation": True}}
        self.remake_bragg_map(cube)

    def set_strain_fit(self, cube: Dataset, result: dict, meta: dict) -> list[Dataset]:
        """The lattice fitted at every scan position of 4D-STEM data
        (``processing.strain.fit_lattice``'s ``result``): a "Lattice fit"
        stack (its components, calibrated pattern px) under the data's Bragg
        vectors, with "Indexed disks" and "Fit residual" under it, all on the
        scan's axes; ``meta`` kept in their ``strain``. Made again in place.
        Returns them (fit, count, residual)."""
        import hyperspy.api as hs

        from .processing.strain import FIT_COMPONENTS

        vectors = self.bragg_vectors_of(cube)
        if vectors is None:
            raise ValueError(f"The disks of {cube.title} haven't been found")
        with self._lock:
            earlier = {d.strain["output"]: d for d in self.datasets.values()
                       if d.origin == "strain-fit" and d.strain and d.strain.get("source_id") == cube.id}
        made: list[Dataset] = []
        for output, title, data, quantity in (
            ("lattice", "Lattice fit", result["fit"], "Lattice (px)"),
            ("count", "Indexed disks", result["count"], "Disks"),
            ("residual", "Fit residual", result["residual"], "RMS distance (px)"),
        ):
            signal = hs.signals.Signal2D(np.ascontiguousarray(data, dtype=np.float32))
            for axis, src in zip(signal.axes_manager.signal_axes, cube.signal.axes_manager.navigation_axes):
                axis.name, axis.scale, axis.offset, axis.units = src.name, src.scale, src.offset, src.units
            if output == "lattice":
                signal.axes_manager.navigation_axes[0].name = "component"
            signal.metadata.General.title = title
            signal.metadata.set_item("Signal.quantity", quantity)
            info = {**meta, "source_id": cube.id, "output": output,
                    **({"components": list(FIT_COMPONENTS)} if output == "lattice" else {})}
            parent = vectors if output == "lattice" else made[0]
            kind = DatasetKind.STACK if output == "lattice" else DatasetKind.IMAGE
            ds = earlier.get(output)
            if ds is not None:
                ds.replace_signal(signal)
                ds.strain = info
                made.append(ds)
                continue
            ds = Dataset(id=_new_id(), file_id=cube.file_id, signal=signal, kind=kind, origin="strain-fit",
                         parent_id=parent.id, strain=info)
            with self._lock:
                self.datasets[ds.id] = ds
                ids = self.files[cube.file_id].dataset_ids
                after = [i for i in ids if self.datasets[i].parent_id == parent.id and i != ds.id]
                ids.insert(ids.index(after[-1] if after else parent.id) + 1, ds.id)
            made.append(ds)
        return made

    def strain_fit_of(self, cube: Dataset) -> Dataset | None:
        """The "Lattice fit" of 4D-STEM data (``set_strain_fit``), if made."""
        with self._lock:
            return next((d for d in self.datasets.values() if d.origin == "strain-fit" and d.strain
                         and d.strain.get("source_id") == cube.id and d.strain.get("output") == "lattice"), None)

    def set_strain_maps(self, cube: Dataset, maps: dict[str, np.ndarray], meta: dict) -> list[Dataset]:
        """The strain maps of 4D-STEM data (``processing.strain.strain_maps``:
        εxx, εyy, εxy, ωxy) as images under its "Lattice fit", on the scan's
        axes, ``meta`` (the reference and axes) kept in their ``strain``. Made
        again in place. Returns them in ``STRAIN_OUTPUTS``' order."""
        import hyperspy.api as hs

        from .processing.strain import STRAIN_OUTPUTS

        fit = self.strain_fit_of(cube)
        if fit is None:
            raise ValueError(f"The lattice of {cube.title} hasn't been fitted")
        with self._lock:
            earlier = {d.strain["output"]: d for d in self.datasets.values()
                       if d.origin == "strain-fit" and d.strain and d.strain.get("source_id") == cube.id}
        made: list[Dataset] = []
        for output, title in STRAIN_OUTPUTS:
            signal = hs.signals.Signal2D(np.ascontiguousarray(maps[output], dtype=np.float32))
            for axis, src in zip(signal.axes_manager.signal_axes, cube.signal.axes_manager.navigation_axes):
                axis.name, axis.scale, axis.offset, axis.units = src.name, src.scale, src.offset, src.units
            signal.metadata.General.title = title
            signal.metadata.set_item("Signal.quantity", "Rotation (rad)" if output == "oxy" else "Strain")
            info = {**meta, "source_id": cube.id, "output": output}
            ds = earlier.get(output)
            if ds is not None:
                ds.replace_signal(signal)
                ds.strain = info
                made.append(ds)
                continue
            ds = Dataset(id=_new_id(), file_id=cube.file_id, signal=signal, kind=DatasetKind.IMAGE, origin="strain-fit",
                         parent_id=fit.id, strain=info)
            with self._lock:
                self.datasets[ds.id] = ds
                ids = self.files[cube.file_id].dataset_ids
                after = [i for i in ids if self.datasets[i].parent_id == fit.id and i != ds.id]
                ids.insert(ids.index(after[-1] if after else fit.id) + 1, ds.id)
            made.append(ds)
        return made

    def set_orientation_map(self, data: Dataset, results: np.ndarray, record: dict) -> Dataset:
        """The orientation map of ``data`` (4D-STEM data or polar patterns:
        ``processing.orientation.match_scan``'s ``results``, [y, x, n_best,
        4]) as an "Orientation map" under it (origin "orientation-map", kind
        "other", the results as its data), with its images under that: the
        correlation and the IPF colours along x, y and z (whose values are
        the correlation; colours from ``ipf_colours``). ``record``: what was
        matched (templates, polar, options, phase), kept in each one's
        ``orientation``. Made again in place for the same polar patterns and
        templates. Returns the map."""
        import hyperspy.api as hs

        from .processing.orientation import IPF_DIRECTIONS, best_phase, phase_blocks

        if data.kind is not DatasetKind.DIFFRACTION4D:
            raise ValueError(f"{data.title} is not 4D-STEM data")
        scan = data.signal.axes_manager.navigation_axes  # x, y
        same = lambda d: (d.orientation or {}).get("polar") == record["polar"] and (  # noqa: E731
            (d.orientation or {}).get("templates") == record["templates"])
        with self._lock:
            omap = next((d for d in self.datasets.values()
                         if d.origin == "orientation-map" and d.parent_id == data.id and same(d)), None)
        holder = hs.signals.BaseSignal(np.ascontiguousarray(results, dtype=np.float32))
        holder.metadata.General.title = f"Orientation map · {record['phase']}"
        info = {**record, "output": "map", "source_id": data.id}
        if omap is not None:
            omap.replace_signal(holder)
            omap.orientation = info
        else:
            omap = Dataset(id=_new_id(), file_id=data.file_id, signal=holder, kind=DatasetKind.OTHER,
                           origin="orientation-map", parent_id=data.id, orientation=info)
            with self._lock:
                self.datasets[omap.id] = omap
                ids = self.files[data.file_id].dataset_ids
                after = [i for i in ids if self.datasets[i].parent_id == data.id]
                ids.insert(ids.index(after[-1] if after else data.id) + 1, omap.id)
        # Several phases ([phases, y, x, n_best, 4]): each position's best phase.
        n_phases = phase_blocks(results).shape[0]
        which, picked = best_phase(results)
        corr = np.ascontiguousarray(picked[:, :, 0, 1], dtype=np.float32)
        with self._lock:
            earlier = {(d.orientation or {}).get("key"): d for d in self.datasets.values() if d.parent_id == omap.id}
        made = [omap]
        images = [("correlation", "Correlation")] + ([("phase", "Phase")] if n_phases > 1 else [])
        for key, title in images + [(f"ipf-{v}", f"IPF-{v}") for v in IPF_DIRECTIONS]:
            # The phase image holds each position's phase (0, 1, …), drawn in the phases' colours.
            value = corr.copy()
            if key.startswith("ipf") and n_phases > 1:
                # The IPF colours darkened by the correlation as a fraction of
                # its phase's best (phases correlate on different scales).
                for k in range(n_phases):
                    top = corr[which == k].max() if (which == k).any() else 0
                    if top > 0:
                        value[which == k] /= top
            signal = hs.signals.Signal2D(which.astype(np.float32) if key == "phase" else value)
            for axis, src in zip(signal.axes_manager.signal_axes, scan):
                axis.name, axis.scale, axis.offset, axis.units = src.name, src.scale, src.offset, src.units
            signal.metadata.General.title = title
            quantity = "Phase" if key == "phase" else (
                "Correlation (of its phase's best)" if key.startswith("ipf") and n_phases > 1 else "Correlation")
            signal.metadata.set_item("Signal.quantity", quantity)
            out = {**info, "output": "ipf" if key.startswith("ipf") else key, "key": key, "map_id": omap.id}
            if key.startswith("ipf"):
                out["direction"] = key[-1]
            ds = earlier.get(key)
            if ds is not None:
                ds.replace_signal(signal)
                ds.orientation = out
                continue
            ds = Dataset(id=_new_id(), file_id=data.file_id, signal=signal, kind=DatasetKind.IMAGE,
                         origin="orientation-map", parent_id=omap.id, orientation=out)
            with self._lock:
                self.datasets[ds.id] = ds
                ids = self.files[data.file_id].dataset_ids
                after = [i for i in ids if self.datasets[i].parent_id == omap.id and i != ds.id]
                ids.insert(ids.index(after[-1] if after else omap.id) + 1, ds.id)
        with self._lock:
            self.orientation_cache = {k: v for k, v in self.orientation_cache.items() if k[0] != omap.id}
        return omap

    def set_calibration_switches(self, cube: Dataset, enabled: dict | None = None, view: str | None = None) -> None:
        """Switch parts of 4D-STEM data's calibration on or off for its
        Bragg vectors ("origin", "ellipse", "scale", "rotation"), and whether
        its Bragg vector map is shown "raw" or "calibrated"; the map is made
        again."""
        cal = dict(cube.calibration or {})
        if enabled:
            cal["enabled"] = {**cal.get("enabled", {}), **{k: bool(v) for k, v in enabled.items()}}
        if view:
            cal["bvm"] = view
        cube.calibration = cal
        self.remake_bragg_map(cube)

    def vectors_table(self, cube: Dataset) -> np.ndarray | None:
        """4D-STEM data's Bragg vectors as a table (``processing.disks``'
        rows of scan y, x, ky, kx, score in pixels), kept until they change;
        None if its disks haven't been found."""
        from .processing import disks

        vectors = self.bragg_vectors_of(cube)
        if vectors is None:
            return None
        key = ("table", vectors.revision)
        table = vectors.cache.get(key)
        if table is None:
            table = disks.table_of(vectors.signal)
            vectors.cache.clear()
            vectors.cache[key] = table
        return table

    def centring_origins(self, cube: Dataset) -> np.ndarray | None:
        """Each scan position's origin ([y, x, 2] of x, y pattern px; fitted
        if it was) when the centring is switched on (Info tab), else None."""
        if not (cube.calibration or {}).get("enabled", {}).get("origin"):
            return None
        maps = self.origin_maps_of(cube)
        origins = maps.get("fitted", maps.get("measured"))
        if origins is None or origins.shape[:2] != tuple(cube.signal.data.shape[:2]):
            return None
        return origins

    def remake_bragg_map(self, cube: Dataset) -> Dataset | None:
        """Make 4D-STEM data's Bragg vector map again from its disks and its
        calibration (the parts switched on, or raw when its view is "raw").
        None if its disks haven't been found."""
        from .processing import disks

        table = self.vectors_table(cube)
        if table is None:
            return None
        cal = cube.calibration or {}
        on = cal.get("enabled", {})
        calibrated = cal.get("bvm", "calibrated") == "calibrated"
        origins = self.centring_origins(cube) if calibrated else None
        ring = cal.get("ring") if calibrated and on.get("ellipse") else None
        scale = cal.get("scale") if calibrated and on.get("scale") else None
        rotation = cal.get("rotation") if calibrated and on.get("rotation") else None
        shape = tuple(cube.signal.data.shape[2:])
        centre = (ring["cx"], ring["cy"]) if ring else (cal["ring"]["cx"], cal["ring"]["cy"]) if cal.get("ring") else None
        data, step, offset = disks.map_of(table, shape, origins, centre, ring, scale, rotation=rotation)
        raw = origins is None and ring is None and scale is None and rotation is None
        units = cal.get("units", "px") if scale else "px"
        info = {"view": "raw" if raw else "calibrated", "origin": origins is not None, "ellipse": ring is not None,
                "scale": scale is not None, "rotation": rotation is not None, "units": units}
        return self.set_bragg_map(cube, data, step, offset, units, info)

    @staticmethod
    def apply_calibration_axes(ds: Dataset) -> None:
        """Set 4D-STEM data's pattern axes from its ``calibration`` (after
        calibrating, or when an analysis is opened from the raw file)."""
        cal = ds.calibration
        if not cal or not cal.get("scale") or ds.kind is not DatasetKind.DIFFRACTION4D:
            return
        for axis, zero in zip(ds.signal.axes_manager.signal_axes, cal.get("zero") or [0.0, 0.0]):
            axis.scale, axis.units = cal["scale"], cal["units"]
            axis.offset = -cal["scale"] * zero

    def set_bragg_map(self, cube: Dataset, data: np.ndarray, scale: float, offset: float, units: str, info: dict) -> Dataset:
        """Make the Bragg vector map of 4D-STEM data again (its disks must
        have been found): ``data`` [ky, kx] with both axes at ``scale``
        ``units`` per pixel from ``offset``; ``info`` (how it was calibrated)
        kept as its ``disks["map"]``. Returns it."""
        import hyperspy.api as hs

        vectors = self.bragg_vectors_of(cube)
        if vectors is None:
            raise ValueError(f"The disks of {cube.title} haven't been found")
        with self._lock:
            bvm = next((d for d in self.datasets.values() if d.origin == "bragg-map" and d.parent_id == vectors.id), None)
        signal = hs.signals.Signal2D(np.asarray(data, dtype=np.float32))
        signal.metadata.General.title = "Bragg vector map"
        signal.metadata.set_item("Signal.quantity", "Disks")
        for axis, src in zip(signal.axes_manager.signal_axes, cube.signal.axes_manager.signal_axes):
            axis.name, axis.units, axis.scale, axis.offset = src.name, units, scale, offset
        disks = {**(vectors.disks or {}), "map": info}
        if bvm is None:
            bvm = Dataset(id=_new_id(), file_id=cube.file_id, signal=signal, kind=DatasetKind.IMAGE,
                          origin="bragg-map", parent_id=vectors.id, disks=disks)
            with self._lock:
                self.datasets[bvm.id] = bvm
                ids = self.files[cube.file_id].dataset_ids
                ids.insert(ids.index(vectors.id) + 1, bvm.id)
        else:
            bvm.replace_signal(signal)
            bvm.disks = disks
        return bvm

    def bragg_vectors_of(self, cube: Dataset) -> Dataset | None:
        """The Bragg vectors table of 4D-STEM data, if its disks were found."""
        with self._lock:
            return next((d for d in self.datasets.values() if d.origin == "disks" and d.parent_id == cube.id), None)

    def bragg_map_of(self, cube: Dataset) -> Dataset | None:
        """The Bragg vector map of 4D-STEM data, if its disks were found."""
        vectors = self.bragg_vectors_of(cube)
        with self._lock:
            return vectors and next(
                (d for d in self.datasets.values() if d.origin == "bragg-map" and d.parent_id == vectors.id), None
            )

    def subtract_background(self, cube: Dataset, data: np.ndarray, how: str, in_place: bool = True) -> Dataset:
        """4D-STEM data with its patterns' background subtracted (``data``:
        float32, the data's shape; ``how``: e.g. "median kernel 19 px"): in
        place (a new revision; the file is unchanged), or as a copy under it
        (origin "pattern-background"; "background" is EELS'). Returns the dataset changed."""
        if cube.kind is not DatasetKind.DIFFRACTION4D:
            raise ValueError(f"{cube.title} is not 4D-STEM data")
        if data.shape != tuple(cube.signal.data.shape):
            raise ValueError("The patterns are not the data's (was it binned since?)")
        signal = cube.signal._deepcopy_with_new_data(data)
        signal.metadata.set_item("Signal.background", how)
        if not in_place:
            return self.copy_as(cube, "pattern-background", f"{cube.title} (background subtracted)", signal=signal)
        signal.metadata.General.title = cube.signal.metadata.General.title
        cube.replace_signal(signal)
        return cube

    def mask_with_vectors(self, cube: Dataset, mask: np.ndarray, disk_r: float, in_place: bool = False) -> Dataset:
        """4D-STEM data times the mask of its Bragg vectors (``mask``: bool,
        the data's shape; pyxem's ``to_mask``, as its orientation mapping
        tutorial masks the data before matching): in place (a new revision),
        or as a copy under it (origin "vector-masked"). Returns the dataset
        changed."""
        if cube.kind is not DatasetKind.DIFFRACTION4D:
            raise ValueError(f"{cube.title} is not 4D-STEM data")
        if mask.shape != tuple(cube.signal.data.shape):
            raise ValueError("The Bragg vectors are not the data's (was it binned since?)")
        cube.materialise()
        data = np.asarray(cube.loaded_signal.data)
        signal = cube.loaded_signal._deepcopy_with_new_data(np.where(mask, data, 0).astype(data.dtype, copy=False))
        signal.metadata.set_item("Signal.vector_mask", f"discs of {disk_r:g} px at the Bragg vectors")
        if not in_place:
            return self.copy_as(cube, "vector-masked", f"{cube.title} (masked by its vectors)", signal=signal)
        signal.metadata.General.title = cube.signal.metadata.General.title
        cube.replace_signal(signal)
        return cube

    def repair_pixels(self, cube: Dataset, mask: np.ndarray, in_place: bool = True) -> Dataset:
        """Replace the detector pixels of ``mask`` in every pattern of 4D-STEM
        data by the mean of the 8 around them: in place (a new revision; the
        file is unchanged), or as a copy under it (origin "repaired"). Returns
        the dataset repaired. ValueError for data too big to hold in memory."""
        from .processing.fourd import repair

        if cube.kind is not DatasetKind.DIFFRACTION4D:
            raise ValueError(f"{cube.title} is not 4D-STEM data")
        if cube.lazy:
            if cube.signal.data.nbytes > _session.DIFFRACTION4D_IN_MEMORY_LIMIT:
                raise ValueError(f"{cube.title} is too big to repair in memory: bin it first")
            cube.materialise()
        target = cube if in_place else self.copy_as(cube, "repaired", f"{cube.title} (pixels repaired)")
        target.replace_signal(repair(target.signal, mask))
        return target

    @staticmethod
    def _dpc_template(a: DpcInput) -> tuple:
        """What DPC data of the quadrant image ``a`` is made as: (a signal of
        its shape, the dataset kind, the ``plugin`` record). A segment
        stack's frames give an image, or a stack of the other axes' values
        (those axes of its ``plugin.stack.sweep``, as sliders)."""
        if a.k is None:
            return a.ds.signal, a.ds.kind, None
        if len(a.shape) == 2:
            return a.ds.signal.inav[0], DatasetKind.IMAGE, None
        signal = a.ds.signal.inav[::a.n]
        stack = (a.ds.plugin or {}).get("stack") or {}
        sweep = (stack.get("sweep") or [])[:-1]
        axis = signal.axes_manager.navigation_axes[0]
        if len(sweep) == 1:
            values = sweep[0]["values"]
            axis.name, axis.units, axis.scale, axis.offset = sweep[0]["name"], sweep[0]["units"], round(values[1] - values[0], 6), values[0]
        else:
            axis.name, axis.units, axis.scale, axis.offset = "Combination", "", 1.0, 0.0
        plugin = None
        if sweep:
            names = {"frame": sweep[0]["name"], "frames": "values"} if len(sweep) == 1 else {"frame": "Combination", "frames": "combinations"}
            plugin = {
                "id": a.ds.plugin["id"], "settings": {}, "stack": {**stack, **names, "sweep": sweep},
                **({"hidden_processes": a.ds.plugin["hidden_processes"]} if a.ds.plugin.get("hidden_processes") else {}),
            }
        return signal, DatasetKind.STACK, plugin

    def make_dpc(
        self, inputs: dict[str, str], normalise: bool = True, theta: float = 0.0, mirror: bool = False,
    ) -> list[Dataset]:
        """Two objects next to the inputs: "DPC", the direction of the
        deflection (degrees, from A − C and B − D rotated into the image's
        frame, their means removed; shown in a circular colour map,
        brightness its magnitude) with
        "DPC x" and "DPC y" under it, and "iDPC", their integral. Made again
        in place if made from these inputs before. Returns them (DPC, x, y,
        iDPC). From four stacks: stacks, each frame from the same frames."""
        from .processing.dpc import differences, integrate, rotate

        q = self.dpc_quadrants(inputs)
        a = q["A"].ds
        template, kind, plugin = self._dpc_template(q["A"])
        gx, gy = rotate(*differences(*self._dpc_arrays(q), normalise=normalise), theta, mirror)
        # The mean deflection (segment gains, descan) is not the specimen's.
        gx = gx - gx.mean(axis=(-2, -1), keepdims=True)
        gy = gy - gy.mean(axis=(-2, -1), keepdims=True)
        phase = integrate(gx, gy)
        angle = np.degrees(np.arctan2(gy, gx))
        settings = {
            "inputs": {k: q[k].ref for k in "ABCD"}, "normalise": bool(normalise), "theta": float(theta),
            "mirror": bool(mirror),
        }
        with self._lock:
            earlier = {
                d.dpc["output"]: d for d in self.datasets.values()
                if d.origin == "dpc" and d.dpc and d.dpc.get("inputs") == settings["inputs"]
            }
        made: list[Dataset] = []
        colour_id = None
        # Under what the inputs were made from (a simulation's run), if all
        # four share it; named after how they were processed (the part of
        # their titles after " · ", if all share it).
        # A segment stack's frames: under the stack.
        parents = {x.ds.id if x.k is not None else x.ds.parent_id for x in q.values()}
        top = parents.pop() if len(parents) == 1 else None
        if top is not None and (top not in self.datasets or self.datasets[top].file_id != a.file_id):
            top = None
        titles = [x.ds.title for x in q.values()]
        tails = {t.split(" · ", 1)[1] if " · " in t else "" for t in titles}
        tail = tails.pop() if len(tails) == 1 else ""
        for output, title, data in (
            ("colour", "DPC", angle), ("x", "DPC x", gx), ("y", "DPC y", gy), ("idpc", "iDPC", phase),
        ):
            signal = template._deepcopy_with_new_data(np.ascontiguousarray(data, dtype=np.float32))
            if tail and output in ("colour", "idpc"):
                title = f"{title} · {tail}"
            signal.metadata.General.title = title
            for item in ("Acquisition_instrument.TEM.Detector", "General.original_title"):
                if signal.metadata.has_item(item):  # not a segment image
                    parent, name = item.rsplit(".", 1)
                    delattr(signal.metadata.get_item(parent), name)
            # x and y under the DPC object; DPC and iDPC beside the inputs.
            parent = colour_id if output in ("x", "y") else top
            ds = earlier.get(output)
            if ds is not None:
                ds.replace_signal(signal)
                ds.dpc = {**settings, "output": output}
                ds.parent_id, ds.derived_from, ds.plugin = parent, None, plugin
            else:
                ds = Dataset(
                    id=_new_id(), file_id=a.file_id, signal=signal, kind=kind, origin="dpc",
                    parent_id=parent, dpc={**settings, "output": output}, plugin=plugin,
                )
                with self._lock:
                    self.datasets[ds.id] = ds
                    ids = self.files[a.file_id].dataset_ids
                    # After the inputs in this file, then each after the one before.
                    prev = [m.id for m in made if m.id in ids]
                    at = ids.index(prev[-1]) if prev else max(ids.index(x.ds.id) for x in q.values() if x.ds.id in ids)
                    ids.insert(at + 1, ds.id)
            if output == "colour":
                colour_id = ds.id
            made.append(ds)
        return made

    def add_com_colour(self, cube: Dataset, rx: np.ndarray, ry: np.ndarray, title: str, settings: dict) -> Dataset:
        """A detector group's centre of mass kept as a colour image: a DPC
        object ``title`` under 4D-STEM data (its direction in a circular
        colour map, magnitude as brightness) with "COM x" and "COM y" (``rx``,
        ``ry``: [y, x], in the pattern's units) under it. A new one each time
        ("… 2", … if the title is taken). Returns the DPC object."""
        import hyperspy.api as hs

        if cube.kind is not DatasetKind.DIFFRACTION4D:
            raise ValueError(f"{cube.title} is not 4D-STEM data")
        units = str(cube.signal.axes_manager.signal_axes[0].units or "px")
        with self._lock:
            taken = {d.title for d in self.datasets.values() if d.parent_id == cube.id}
        if title in taken:
            title = next(f"{title} {i}" for i in range(2, 10000) if f"{title} {i}" not in taken)
        dpc = {**settings, "source": "4d", "cube": cube.id, "saved": True}
        made: list[Dataset] = []
        for output, name, data, quantity in (
            ("colour", title, np.degrees(np.arctan2(ry, rx)), "Direction (°)"),
            ("x", "COM x", rx, f"Centre-of-mass shift ({units})"),
            ("y", "COM y", ry, f"Centre-of-mass shift ({units})"),
        ):
            signal = hs.signals.Signal2D(np.ascontiguousarray(data, dtype=np.float32))
            for axis, src in zip(signal.axes_manager.signal_axes, cube.signal.axes_manager.navigation_axes):
                axis.name, axis.scale, axis.offset, axis.units = src.name, src.scale, src.offset, src.units
            signal.metadata.General.title = name
            signal.metadata.set_item("Signal.quantity", quantity)
            ds = Dataset(
                id=_new_id(), file_id=cube.file_id, signal=signal, kind=DatasetKind.IMAGE, origin="dpc",
                parent_id=made[0].id if made else cube.id, dpc={**dpc, "output": output},
            )
            with self._lock:
                self.datasets[ds.id] = ds
                ids = self.files[cube.file_id].dataset_ids
                if made:
                    at = ids.index(made[-1].id)
                else:
                    after = [i for i in ids if self.datasets[i].parent_id == cube.id]
                    at = ids.index(after[-1] if after else cube.id)
                ids.insert(at + 1, ds.id)
            made.append(ds)
        return made[0]

    def dpc_frame(self, ds: Dataset, index: int = 0, projection: str | None = None, bin: int = 1) -> np.ndarray:
        """A DPC object's direction (degrees) and magnitude as shown, (2, h,
        w): of the image, or of frame ``index`` of a stack (``projection``
        "mean"/"sum": of the mean deflection), mean-binned by ``bin``."""
        from .processing.frames import bin2d

        x, y = self._dpc_parts(ds)
        if x.ndim == 3:
            if projection in ("mean", "sum"):
                x, y = x.mean(axis=0), y.mean(axis=0)
            else:
                if not 0 <= index < len(x):
                    raise IndexError(f"Frame {index} out of range 0–{len(x) - 1}")
                x, y = x[index], y[index]
        x, y = bin2d(x, bin), bin2d(y, bin)
        return np.stack([np.degrees(np.arctan2(y, x)), np.sqrt(x * x + y * y)]).astype(np.float32)

    def _dpc_parts(self, ds: Dataset) -> tuple[np.ndarray, np.ndarray]:
        """The DPC x and DPC y under a DPC object."""
        if ds.origin != "dpc" or not ds.dpc or ds.dpc.get("output") != "colour":
            raise ValueError(f"{ds.title} is not a DPC image")
        parts = self._dpc_children(ds)
        if "x" not in parts or "y" not in parts:
            raise ValueError(f"{ds.title} has lost its x or y component")
        return np.asarray(parts["x"].signal.data, np.float32), np.asarray(parts["y"].signal.data, np.float32)

    def dpc_magnitude(self, ds: Dataset) -> np.ndarray:
        """The magnitude of the deflection of a DPC object, √(x² + y²), from
        the DPC x and DPC y under it."""
        x, y = self._dpc_parts(ds)
        return np.sqrt(x * x + y * y)

    def _dpc_children(self, ds: Dataset) -> dict[str, Dataset]:
        """The DPC x and DPC y under a DPC object."""
        return {
            d.dpc["output"]: d for d in self.datasets.values()
            if d.parent_id == ds.id and d.origin == "dpc" and d.dpc and d.dpc.get("output") in ("x", "y")
        }
