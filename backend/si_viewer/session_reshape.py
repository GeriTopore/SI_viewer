"""Cropping and rebinning. ``Session`` inherits these (see ``session.py``)."""

from __future__ import annotations

import numpy as np

from .insitu_series import InsituSeries, ViewState
from .processing.technique import apply_technique, detect_technique, technique_of

# session.py imports this module once its own names are defined.
from . import session as _session
from .session import (
    Dataset,
    DatasetKind,
    NotRebinnable,
    _defined,
    _new_id,
    _op,
    _rebin_in_place,
    si_cube,
)


def _unravel(sweep: list[dict], index: int) -> tuple:
    """A parameter sweep's flat frame index (C order) as one index per axis."""
    return np.unravel_index(index, [len(a["values"]) for a in sweep])


class ReshapeMixin:
    # ---------- cropping ----------

    def crop(
        self, ds: Dataset, region=None, lo: float | None = None, hi: float | None = None,
        frames: tuple[int, int] | None = None,
    ) -> Dataset:
        """A new spectrum image under ``ds``: its pixels in the rectangle
        ``region`` (a ``processing.regions.Region``; the pixels whose centres
        are inside, as for its spectrum) and/or its channels in the energy
        window lo–hi (HyperSpy's ``inav`` / ``isig``). A stack: its pixels in
        ``region`` and/or its ``frames`` (first, last; 0-based, both kept).
        Returns it."""
        from .processing.background import EnergyAxis
        from .processing.regions import region_mask

        if frames is not None and (ds.kind is not DatasetKind.STACK or ds.insitu is not None):
            raise ValueError(f"{ds.title} isn't a stack: it has no frames to crop to")
        if region is None and lo is None and hi is None and frames is None:
            raise ValueError("Give a region or an energy window to crop to")
        if ds.insitu is not None:
            return self._crop_series(ds, region, lo, hi)
        if ds.kind is DatasetKind.STACK and frames is not None:
            return self._crop_frames(ds, region, lo, hi, frames)
        if ds.kind in (DatasetKind.IMAGE, DatasetKind.STACK):
            return self._crop_image(ds, region, lo, hi)
        if ds.kind not in (DatasetKind.SPECTRUM_IMAGE, DatasetKind.SPECTRUM):
            raise ValueError(f"{ds.title} can't be cropped")
        if ds.kind is DatasetKind.SPECTRUM and region is not None:
            raise ValueError(f"{ds.title} is a spectrum: crop it to an energy window")
        ds.materialise()
        signal = ds.signal
        parts = []
        if region is not None:
            h, w = si_cube(ds).shape[:2]
            rows, cols = self._crop_box(region, h, w)
            if ds.is_line_scan:
                signal = signal.inav[cols.start:cols.stop]
                parts.append(f"{cols.start}–{cols.stop - 1}")
            else:
                signal = signal.inav[cols.start:cols.stop, rows.start:rows.stop]
                parts.append(f"x {cols.start}–{cols.stop - 1}, y {rows.start}–{rows.stop - 1}")
        if lo is not None or hi is not None:
            c0, c1 = self.energy_channels(ds, lo, hi)
            signal = signal.isig[c0:c1]
            axis = EnergyAxis.of(ds.signal)
            parts.append(
                f"{axis.offset + axis.scale * c0:g}–{axis.offset + axis.scale * (c1 - 1):g}"
                f"{' ' + axis.units if axis.units else ''}"
            )
        signal = signal.deepcopy()
        return self.copy_as(ds, "cropped", f"{ds.title} ({'; '.join(parts)})", signal=signal)

    @staticmethod
    def _crop_box(region, h: int, w: int) -> tuple[slice, slice]:
        """The rows and columns of a rectangle ``region`` (the pixels whose
        centres are inside, as for its spectrum) in an h × w image."""
        from .processing.regions import region_mask

        if region.kind != "rect":
            raise ValueError("Only a rectangle can be cropped to")
        rows, cols, _ = region_mask((h, w), region)
        if cols.stop - cols.start < 1 or rows.stop - rows.start < 1:
            raise ValueError("The region holds no pixels")
        return rows, cols

    def _crop_image(self, ds: Dataset, region, lo, hi) -> Dataset:
        """An image or stack cropped to a rectangle (a stack: every frame, as
        shown, i.e. aligned if it is), as a new dataset under it."""
        if region is None or lo is not None or hi is not None:
            raise ValueError(f"{ds.title} has no energy axis: crop it to a rectangle")
        h, w = ds.signal.data.shape[-2:]
        rows, cols = self._crop_box(region, h, w)
        signal = ds.signal.isig[cols.start:cols.stop, rows.start:rows.stop].deepcopy()
        title = f"{ds.title} (x {cols.start}–{cols.stop - 1}, y {rows.start}–{rows.stop - 1})"
        return self.copy_as(ds, "cropped", title, signal=signal)

    def _crop_frames(self, ds: Dataset, region, lo, hi, frames: tuple[int, int]) -> Dataset:
        """A stack's frames ``first``–``last`` (0-based, both kept; as shown,
        i.e. aligned if it is), also cropped to a rectangle ``region`` if
        given, as a new dataset under it. The stack axis keeps its calibration
        (its offset moves to the first frame kept)."""
        if lo is not None or hi is not None:
            raise ValueError(f"{ds.title} has no energy axis: crop it to a rectangle or frames")
        n = ds.signal.axes_manager.navigation_size
        first, last = sorted(int(f) for f in frames)
        if first < 0 or last >= n:
            raise ValueError(f"Frames {first + 1}–{last + 1} aren't all in {ds.title} (1–{n})")
        sweep = ((ds.plugin or {}).get("stack") or {}).get("sweep")
        if sweep and first == last:
            # One combination of a parameter sweep: an image, named by its values.
            signal = ds.signal.inav[first]
            parts = [" · ".join(
                f"{a['name']} {a['labels'][k] if a.get('labels') else format(a['values'][k], '.4g')} {a['units']}".strip()
                for a, k in zip(sweep, _unravel(sweep, first))
            )]
        else:
            signal = ds.signal.inav[first:last + 1]
            parts = [f"frames {first + 1}–{last + 1}"]
        if region is not None:
            h, w = ds.signal.data.shape[-2:]
            rows, cols = self._crop_box(region, h, w)
            signal = signal.isig[cols.start:cols.stop, rows.start:rows.stop]
            parts.append(f"x {cols.start}–{cols.stop - 1}, y {rows.start}–{rows.stop - 1}")
        # A sweep's title lists its ranges after a comma; one combination's says its values instead.
        title = ds.title.split(", ")[0] if sweep and first == last else ds.title
        return self.copy_as(ds, "cropped", f"{title} ({'; '.join(parts)})", signal=signal.deepcopy())

    def _crop_series(self, ds: Dataset, region, lo, hi) -> Dataset:
        """An in-situ series cropped to a rectangle and/or an energy window,
        every frame (its time kept): a new series of the same file, read and
        cropped a frame at a time, under it."""
        from .processing.technique import technique_of

        series = ds.insitu
        _, fy, fx, fe = series.binning
        h, w, n = series.frame_shape
        parts = []
        rows, cols, chans = slice(0, h), slice(0, w), slice(0, n)
        if region is not None:
            rows, cols = self._crop_box(region, h, w)
            parts.append(f"x {cols.start}–{cols.stop - 1}, y {rows.start}–{rows.stop - 1}")
        if lo is not None or hi is not None:
            c0, c1 = self.energy_channels(ds, lo, hi)
            chans = slice(c0, c1)
            axis = ds.signal.axes_manager.signal_axes[0]
            units = axis.units if isinstance(axis.units, str) and axis.units != "None" else ""
            parts.append(f"{axis.offset + axis.scale * c0:g}–{axis.offset + axis.scale * (c1 - 1):g}{' ' + units if units else ''}")
        # In the recorded frames (binning undone), within any crop it already has.
        base = series.crop or ((0, series.raw_frame_shape[0]), (0, series.raw_frame_shape[1]), (0, series.raw_frame_shape[2]))
        crop = tuple(
            (b[0] + s.start * f, b[0] + s.stop * f) for b, s, f in zip(base, (rows, cols, chans), (fy, fx, fe))
        )
        made = self.crop_series_raw(ds, crop, f"{ds.title} ({'; '.join(parts)})")
        if series.binning != (1, 1, 1, 1):
            made.insitu.set_binning(series.binning)
            title = made.title
            made.signal = made.insitu.placeholder()
            apply_technique(made.signal, technique_of(ds.signal))
            made.signal.metadata.General.title = title
        self.show_insitu_frame(made, min(series.view.start, made.insitu.n - 1))
        return made

    def crop_series_raw(self, src: Dataset, crop: tuple, title: str, ds_id: str | None = None) -> Dataset:
        """A series of ``src``'s file cropped to ``crop`` (rows, columns,
        channels of the recorded frames, as (start, stop) each), under ``src``
        (``ds_id``: the id it gets)."""
        from .insitu_series import InsituSeries
        from .processing.technique import technique_of

        series = InsituSeries(src.insitu.signal, crop=crop)
        signal = series.placeholder()
        apply_technique(signal, technique_of(src.signal))
        signal.metadata.General.title = title
        made = Dataset(
            id=ds_id or _new_id(), file_id=src.file_id, signal=signal, kind=DatasetKind.SPECTRUM_IMAGE,
            origin="cropped", parent_id=src.id, technique_source=src.technique_source, insitu=series,
            eels_role=src.eels_role, eels_role_source=src.eels_role_source,
        )
        with self._lock:
            self.datasets[made.id] = made
            ids = self.files[src.file_id].dataset_ids
            if made.id not in ids:
                ids.insert(ids.index(src.id) + 1, made.id)
        return made

    def rebin(
        self, si: Dataset, factors: list[int], with_linked: bool = True, time: int = 1, in_place: bool = True,
        with_scan: bool = True,
    ) -> list[Dataset]:
        """Rebin a spectrum image and everything recorded on its scan, in place.

        Only spectrum images can be rebinned, and always as a whole: the
        spectrum image by an integer factor along each axis, and the file's
        images and stacks on the same scan grid (e.g. the HAADF) by the same
        x and y factors, so they still line up. Computed element maps are
        recomputed at the new size and per-pixel fit results are removed. The
        rebinned data replaces the loaded data (the file on disk is not
        changed). ``factors`` follow the summary's axis order (array order: y,
        x, energy). Sizes that don't divide are cropped (HyperSpy's rebin).
        The EELS spectrum images linked to it (its group's low loss and core
        losses) are rebinned by the same factors, energy included, with the
        images on their scans; the factors are checked against every one of
        them before anything is rebinned. Returns the datasets
        rebinned, the spectrum image first, then its scan's images, then the
        linked ones and their images.

        An in-situ series is rebinned as a series (see ``_rebin_series``), and
        can also be binned along ``time`` (frames per binned frame). A line
        scan (positions or times × energy) is rebinned along both its axes,
        with the line scans linked to it. A stack is rebinned on its own (see
        ``_rebin_stack``).

        Not ``in_place``: ``si`` is left as it is and a copy of it is rebinned
        instead, a new dataset under it (``origin`` "rebinned"), without the
        images on its scan; ``with_linked``: the linked EELS spectrum images
        are copied and rebinned too, the copies linked to each other as the
        sources are (else it is on its own). In-situ series are rebinned in
        place only. ``with_scan``: the images on the scan are binned too (in
        place only).
        """
        if not in_place:
            if si.insitu is not None:
                raise ValueError(f"{si.title} is an in-situ series: it can only be rebinned in place")
            if si.kind not in (DatasetKind.SPECTRUM_IMAGE, DatasetKind.STACK, DatasetKind.DIFFRACTION4D):
                raise NotRebinnable(f"{si.title} can't be rebinned: only spectrum images, stacks and 4D-STEM data can")
            sources = [si] + (self._same_scan_linked(si) if with_linked and si.kind is DatasetKind.SPECTRUM_IMAGE else [])
            for d in sources:
                self._check_factors(d, factors)
            copies = []
            try:
                for d in sources:
                    copy = self.copy_as(d, "rebinned", f"{d.title} (rebinned)")
                    copies.append(copy)
                    self.rebin(copy, factors, with_linked=False, time=time, with_scan=False)
            except Exception:
                for c in copies:
                    self._remove(c)
                raise
            if len(copies) > 1:
                self._join(copies)
            return copies
        if si.kind is DatasetKind.STACK:
            if time != 1:
                raise ValueError(f"{si.title} has no time axis to rebin: only in-situ series do")
            return self._rebin_stack(si, factors)
        if si.kind is DatasetKind.DIFFRACTION4D:
            if time != 1:
                raise ValueError(f"{si.title} has no time axis to rebin: only in-situ series do")
            return self._rebin_4d(si, factors)
        if si.kind is not DatasetKind.SPECTRUM_IMAGE:
            raise NotRebinnable(f"{si.title} can't be rebinned: only spectrum images and stacks can")
        linked_all = self.linked_of(si) if with_linked else []
        if si.insitu is None:
            if time != 1:
                raise ValueError(f"{si.title} has no time axis to rebin: only in-situ series do")
            for d in linked_all:
                if d.insitu is not None:
                    raise NotRebinnable(f"{d.title} (linked) is an in-situ series: rebin it from the series instead")
        elif any(d.insitu is None for d in linked_all):
            raise NotRebinnable(f"{si.title} is linked to spectrum images that are not in-situ series: unlink them first")
        am = si.signal.axes_manager
        axes = list(am._axes)
        if len(factors) != len(axes):
            raise ValueError(f"Expected {len(axes)} factors, got {len(factors)}")
        for f, ax in zip(factors, axes):
            if not 1 <= f <= ax.size:
                raise ValueError(f"Factor for {ax.name or 'axis'} must be between 1 and {ax.size}")
        if si.insitu is not None and not 1 <= time <= si.insitu.n:
            raise ValueError(f"Factor for Time must be between 1 and {si.insitu.n}")
        if all(f == 1 for f in factors) and time == 1:
            raise ValueError("Choose a factor above 1 for at least one axis")

        # HyperSpy's scale is in natural order (x, y | energy).
        natural = am._get_axes_in_natural_order()
        scale = [factors[next(i for i, a in enumerate(axes) if a is ax)] for ax in natural]
        scan = tuple(am.navigation_shape)
        linked = self._same_scan_linked(si) if with_linked else []
        for d in linked:
            d_axes = list(d.signal.axes_manager._axes)
            if len(d_axes) != len(factors):
                raise ValueError(f"{d.title} (linked) has {len(d_axes)} axes, so it can't get the same binning")
            for f, ax in zip(factors, d_axes):
                if f > ax.size:
                    raise ValueError(
                        f"Factor for {ax.name or 'axis'} must be at most {ax.size} for {d.title} (linked)"
                    )
            if d.insitu is not None and time > d.insitu.n:
                raise ValueError(f"Factor for Time must be at most {d.insitu.n} for {d.title} (linked)")
        on_scan = [] if si.is_line_scan or not with_scan else [
            d for d in self.siblings_in_file(si.file_id)
            if d.origin == "file" and d.kind in (DatasetKind.IMAGE, DatasetKind.STACK)
            and tuple(d.loaded_signal.axes_manager.signal_shape) == scan
        ]

        si.materialise()
        for d in on_scan:
            self.remove_alignment(d)  # its shifts are in pixels of the old size
        if si.insitu is not None:
            self._rebin_series(si, scale, time)
        else:
            _rebin_in_place(si, scale)
        for d in on_scan:
            # Natural order: (frames |) x, y.
            _rebin_in_place(d, [1] * d.signal.axes_manager.navigation_dimension + scale[:2])

        self._drop_fits(si)
        for d in self.zlp_shift_maps(si):
            self._remove(d)  # made at the old size: refit or align again to update
        if si.insitu is not None:  # its maps follow the frame shown
            for m in self.computed_maps(si):
                new_map = self._make_map(si, m.element)
                if new_map is None:  # its line left the (rebinned) energy range
                    self._remove(m)
                else:
                    m.replace_signal(new_map)
            self._remake_window_maps(si)
        # Else what was made from it is out of date until the change is propagated.
        if si.origin == "background":
            for r in self._background_r_maps(si):
                self._remove(r)  # made at the old size: re-run from the source to update
        rebinned = [si, *on_scan]
        for d in linked:
            rebinned += self.rebin(d, factors, with_linked=False, time=time)
        return rebinned

    def _same_scan_linked(self, si: Dataset) -> list[Dataset]:
        """The EELS spectrum images linked to ``si`` still on its scan (the
        ones rebinned with it)."""
        scan = tuple(si.signal.axes_manager.navigation_shape)
        return [
            d for d in self.linked_of(si)
            if d.kind is DatasetKind.SPECTRUM_IMAGE and d.is_line_scan == si.is_line_scan
            and tuple(d.signal.axes_manager.navigation_shape) == scan  # else no longer the same scan
        ]

    # ---------- what 3D data is ----------

    def set_data_type(self, ds: Dataset, data_type: str) -> None:
        """Say by hand what 3D data is (one of ``ds.data_types``), where the
        file doesn't, e.g. a bare TIFF: a "stack" of images, a "ptycho" object
        (slices through the sample thickness) or a "spectrum_image" (the stack
        axis is the energy). The values stay as they are; only the axes' roles
        change."""
        now = ds.data_type
        if data_type not in ds.data_types:
            raise ValueError(f"{ds.title} can't be changed to {data_type.replace('_', ' ')}")
        if data_type == now:
            return
        if "spectrum_image" in (now, data_type):
            if any(ds.id in (d.parent_id, d.derived_from) for d in self.siblings(ds)):
                raise ValueError("delete what was made from it first")
            self._leave(ds)
            ds.eels_role = ds.eels_role_source = ds.technique_source = None
            ds.materialise()
            apply_technique(ds.signal, None)
            # HyperSpy's natural axis order: frame, x, y of a stack; x, y, energy of a spectrum image.
            signal_axes, nav_axes = ([0], [1, 2]) if data_type == "spectrum_image" else ([0, 1], [2])
            ds.replace_signal(ds.signal.transpose(signal_axes=signal_axes, navigation_axes=nav_axes, optimize=True))
            ds.kind = DatasetKind.SPECTRUM_IMAGE if data_type == "spectrum_image" else DatasetKind.STACK
            ds.filters = {}  # smoothing images isn't smoothing spectra
        ds.ptycho = data_type == "ptycho"
        am = ds.signal.axes_manager
        (axis,) = am.signal_axes if ds.kind is DatasetKind.SPECTRUM_IMAGE else am.navigation_axes
        if ds.ptycho:
            axis.name = "depth"
        elif str(axis.name).lower() in _session.DEPTH_AXIS_NAMES:
            axis.name = ""
        ds.ops.append(_op({"op": "type", "type": data_type}))
        self._view_changed(ds)

    @staticmethod
    def _check_factors(ds: Dataset, factors: list[int]) -> None:
        """ValueError unless ``factors`` has one factor per axis of ``ds``, each
        1…its size, one above 1."""
        axes = list(ds.loaded_signal.axes_manager._axes)
        if len(factors) != len(axes):
            raise ValueError(f"Expected {len(axes)} factors, got {len(factors)}")
        for f, ax in zip(factors, axes):
            if not 1 <= f <= ax.size:
                raise ValueError(f"Factor for {ax.name or 'axis'} must be between 1 and {ax.size}")
        if all(f == 1 for f in factors):
            raise ValueError("Choose a factor above 1 for at least one axis")

    def _rebin_stack(self, stack: Dataset, factors: list[int]) -> list[Dataset]:
        """Rebin a stack along its frames, y and x (``factors`` in the
        summary's axis order: frames, y, x) in place; sizes that don't divide
        are cropped. A drift correction (in pixels of the old size) is dropped
        with its average. The simultaneous ADF of an in-situ series keeps its
        frames, one per frame of the series."""
        am = stack.loaded_signal.axes_manager
        axes = list(am._axes)
        if len(factors) != len(axes):
            raise ValueError(f"Expected {len(axes)} factors, got {len(factors)}")
        for f, ax in zip(factors, axes):
            if not 1 <= f <= ax.size:
                raise ValueError(f"Factor for {ax.name or 'axis'} must be between 1 and {ax.size}")
        if all(f == 1 for f in factors):
            raise ValueError("Choose a factor above 1 for at least one axis")
        natural = am._get_axes_in_natural_order()
        scale = [factors[next(i for i, a in enumerate(axes) if a is ax)] for ax in natural]
        insitu_adf = stack.loaded_signal.metadata.get_item("Insitu.frames") is not None
        if insitu_adf and any(f > 1 for f, ax in zip(scale, natural) if ax.navigate):
            raise ValueError(
                f"{stack.title} is the simultaneous ADF of an in-situ series: its frames follow the series "
                "(rebin the series in time instead); x and y can be rebinned"
            )
        self.remove_alignment(stack)
        stack.materialise()
        _rebin_in_place(stack, scale)
        return [stack]

    def _rebin_4d(self, ds: Dataset, factors: list[int]) -> list[Dataset]:
        """Rebin 4D-STEM data in place: its scan (Bin R) and its patterns
        (Bin Q) by integer factors (``factors`` in the summary's axis order:
        y, x, ky, kx), summing; sizes that don't divide are cropped. Integer
        data becomes the smallest integer type that holds the sums (HyperSpy
        alone would make it 64-bit)."""
        self._check_factors(ds, factors)
        am = ds.loaded_signal.axes_manager
        axes = list(am._axes)
        natural = am._get_axes_in_natural_order()
        scale = [factors[next(i for i, a in enumerate(axes) if a is ax)] for ax in natural]
        dtype = ds.signal.data.dtype
        target = None
        if dtype.kind in "iu":
            info = np.iinfo(dtype)
            most = int(np.prod(factors)) * max(abs(int(info.max)), abs(int(info.min)))
            target = next(
                t for t in ((np.uint8, np.uint16, np.uint32, np.uint64) if dtype.kind == "u"
                            else (np.int8, np.int16, np.int32, np.int64))
                if np.iinfo(t).max >= most or t in (np.uint64, np.int64)
            )
            target = np.dtype(target) if np.dtype(target).itemsize >= dtype.itemsize else dtype
        # Cropped to whole bins first: HyperSpy interpolates otherwise.
        signal = ds.signal
        sizes = [ax.size // f * f for ax, f in zip(natural, scale)]
        if any(n != ax.size for n, ax in zip(sizes, natural)):
            nav = len(am.navigation_axes)
            signal = signal.inav[tuple(slice(0, n) for n in sizes[:nav])].isig[tuple(slice(0, n) for n in sizes[nav:])]
        rebinned = signal.rebin(scale=scale, dtype=target)
        if not getattr(rebinned, "_lazy", False) or rebinned.data.nbytes <= _session.DIFFRACTION4D_IN_MEMORY_LIMIT:
            if getattr(rebinned, "_lazy", False):
                rebinned.compute(show_progressbar=False)
        ds.replace_signal(rebinned)
        # What a saved analysis redoes on the raw data (summary order: y, x, ky, kx).
        ds.ops.append(_op({"op": "rebin-4d", "factors": [int(f) for f in factors]}))
        return [ds]

    @staticmethod
    def _rebin_series(ds: Dataset, scale: list[int], time: int) -> None:
        """Rebin an in-situ series by ``scale`` (natural order: x, y, E) and
        ``time``: every frame read from now on is binned (on top of any
        earlier binning), and ``ds`` holds the binned frame where its view
        started (a frame range becomes that one frame), with the axes HyperSpy's
        rebin gives the frame it held."""
        series = ds.insitu
        fx, fy, fe = scale
        ft0, fy0, fx0, fe0 = series.binning
        raw_start = series.view.start * ft0
        template = ds.signal.rebin(scale=scale) if any(f > 1 for f in scale) else ds.signal
        series.set_binning((ft0 * time, fy0 * fy, fx0 * fx, fe0 * fe))
        k = min(raw_start // series.binning[0], series.n - 1)
        data = series.read(k)
        with ds._load_lock:
            ds.replace_signal(series.fresh_signal(template, data))
            series.view = ViewState("frame", k, k)
        natural = ds.signal.axes_manager._get_axes_in_natural_order()
        label = ", ".join(
            [f"Time×{time}"] * (time > 1)
            + [f"{_defined(ax.name) or f'axis {i}'}×{f}" for i, (ax, f) in enumerate(zip(natural, scale)) if f > 1]
        )
        ds.rebinned.append(label)
        ds.ops.append(_op({"op": "rebin-series", "scale": [int(f) for f in scale], "time": int(time)}))
        series.schedule_ahead(k)
