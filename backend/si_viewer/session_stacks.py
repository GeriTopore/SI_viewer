"""Image stacks and in-situ series: drift correction, aligned sums, time scans and the frame or range a series shows. ``Session`` inherits these (see ``session.py``)."""

from __future__ import annotations

import numpy as np

from .insitu_series import InsituSeries, ViewState

# session.py imports this module once its own names are defined.
from .session import Dataset, DatasetKind, _new_id, _op, classify


class StacksMixin:
    # ---------- drift-corrected sum of an in-situ series ----------

    def alignment_source(self, ds: Dataset) -> dict:
        """What the aligned sum of the series ``ds`` can use: its frames, and
        its simultaneous ADF (sub-scan factor k: ADF pixels per scan pixel)
        with its applied alignment, if any."""
        from .insitu_series import adf_stack

        series = self.insitu_series(ds)
        found = adf_stack(ds, self.siblings(ds))
        adf = None
        if found is not None:
            stack, k = found
            a = stack.alignment
            adf = {
                "id": stack.id, "title": stack.title, "k": k, "aligned": a is not None,
                "frames": len(a["drift"]["frames"]) if a else 0,
            }
        return {"frames": series.n_raw, "adf": adf}

    def aligned_sum_shifts(
        self, ds: Dataset, source: str, raw: bytes | None = None, units: str = "adf",
    ) -> tuple[list[int], np.ndarray, str]:
        """(frames to sum, shifts (frames, 2): the (x, y) shift that aligns each
        recorded frame in pixels of the scan, a description). ``source``
        "adf": the alignment applied to the simultaneous ADF stack (its drift,
        divided by the sub-scan factor). "npy": the ``.npy`` file ``raw``,
        shifts in pixels of the ADF (``units`` "adf") or of the scan ("scan");
        frames whose shift is NaN are left out. ValueError (plain English)
        when they can't be used."""
        from .insitu_series import adf_stack
        from .processing.insitu_align import parse_shifts

        series = self.insitu_series(ds)
        n = series.n_raw
        found = adf_stack(ds, self.siblings(ds))
        if source == "adf":
            if found is None:
                raise ValueError(f"{ds.title} has no simultaneous ADF stack on its scan")
            stack, k = found
            a = stack.alignment
            if a is None:
                raise ValueError(f"Align {stack.title} first (Process tab, Align frames)")
            shifts = np.full((n, 2), np.nan)
            for f, x, y in zip(a["drift"]["frames"], a["drift"]["x"], a["drift"]["y"]):
                if 0 <= f < n:
                    shifts[f] = (-x / k, -y / k)  # the shift that aligns = minus the drift
            how = f"alignment of {stack.title} (÷{k}, its sub-scan)" if k > 1 else f"alignment of {stack.title}"
        elif source == "npy":
            if raw is None:
                raise ValueError("Choose a .npy file of shifts")
            shifts = parse_shifts(raw, n)
            k = 1
            if units == "adf":
                if found is None:
                    raise ValueError("There is no ADF stack to take the pixel size from: give the shifts in scan pixels")
                k = found[1]
                shifts = shifts / k
            how = f"imported shifts ({'ADF' if units == 'adf' else 'scan'} pixels{f', ÷{k}' if k > 1 else ''})"
        else:
            raise ValueError(f"Unknown source of shifts: {source}")
        frames = [int(f) for f in np.flatnonzero(~np.isnan(shifts).any(axis=1))]
        if len(frames) < 2:
            raise ValueError("At least two frames need a shift")
        h, w = series.frame_shape[:2]
        if np.abs(shifts[frames]).max() >= min(h, w):
            raise ValueError("A shift is as large as the scan: the shifts don't fit this series")
        return frames, shifts, how

    def compute_aligned_sum(self, ds: Dataset, frames: list[int], shifts: np.ndarray, report=lambda f, m=None: None):
        """(sum, crop): see ``processing.insitu_align.aligned_sum``; the
        recorded frames are read one at a time, binned in y, x and E as the
        series is."""
        from .processing.insitu_align import aligned_sum

        series = self.insitu_series(ds)
        return aligned_sum(series.read_recorded, frames, shifts, report)

    def add_aligned_sum(self, ds: Dataset, data: np.ndarray, crop, frames: list[int], how: str) -> Dataset:
        """Add the aligned sum ``data`` (from ``compute_aligned_sum``) of the
        series ``ds`` as a spectrum image under it: the scan cropped to
        ``crop`` (r0, r1, c0, c1), calibrated as the series."""
        r0, r1, c0, c1 = crop
        ds.materialise()
        signal = ds.signal.inav[c0:c1, r0:r1].deepcopy()  # natural order: x, y
        signal.data = data
        title = f"{ds.title} (aligned sum, {len(frames)} frames)"
        signal.metadata.General.title = title
        signal.metadata.set_item("Processing.si_viewer.aligned_sum", {
            "frames": [f + 1 for f in frames], "shifts": how, "crop_rows": [r0, r1], "crop_columns": [c0, c1],
        })
        out = Dataset(
            id=_new_id(), file_id=ds.file_id, signal=signal, kind=classify(signal), origin="aligned-sum",
            parent_id=ds.id, technique_source=ds.technique_source, eels_role=ds.eels_role,
            eels_role_source=ds.eels_role_source,
        )
        with self._lock:
            self.datasets[out.id] = out
            self.files[ds.file_id].dataset_ids.append(out.id)
        return out

    # ---------- time scans of an in-situ series ----------

    def time_scan_sources(self, ds: Dataset, with_linked: bool = True) -> list[Dataset]:
        """The in-situ series a time scan of ``ds`` is cut from: ``ds``, and the
        series linked to it on the same scan with the same frames."""
        series = self.insitu_series(ds)
        if ds.kind is not DatasetKind.SPECTRUM_IMAGE or ds.is_line_scan:
            raise ValueError(f"{ds.title} is not a series of 2D spectrum images")
        scan = series.frame_shape[:2]
        others = [
            d for d in (self.linked_of(ds) if with_linked else [])
            if d.insitu is not None and d.insitu.n == series.n and d.insitu.frame_shape[:2] == scan
        ]
        for d in (ds, *others):
            d.materialise()  # one frame: the time scan takes its axes and metadata
        return [ds, *others]

    @staticmethod
    def time_scan_pick(src: Dataset, pixel: tuple[int, int, int] | None, region):
        """The function taking a frame of ``src``'s series to the mean spectrum
        of the ``pixel`` block (x, y, size) or the ``region`` (a ``Region``),
        in scan pixels. ValueError if they hold no pixel of the scan."""
        from .processing.regions import pixel_spectrum, region_mask, region_spectrum

        h, w = src.insitu.frame_shape[:2]
        if pixel is not None:
            x, y, size = pixel
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError(f"Pixel ({x}, {y}) is outside the {w}×{h} scan")

            def pick(frame):
                total, n = pixel_spectrum(frame, x, y, size)
                return total / n
        else:
            if not region_mask((h, w), region)[2].any():
                raise ValueError("The region holds no pixel of the scan")

            def pick(frame):
                total, n = region_spectrum(frame, region)
                return total / n
        return pick

    def time_scan_spectra(self, src: Dataset, pixel, region, report=lambda f, m=None: None) -> np.ndarray:
        """The mean spectrum of the same pixels in every frame of ``src``'s
        series (frames, channels); see ``time_scan_pick``."""
        return src.insitu.spectra_over_time(self.time_scan_pick(src, pixel, region), report)

    def add_time_scans(self, made: list[tuple[Dataset, np.ndarray]], name: str, source: dict) -> list[Dataset]:
        """Add a line scan over time under each series of ``made`` ((series,
        spectra) from ``time_scan_spectra``), titled "<series> · <name>"; more
        than one are linked as their series are. Returns the new datasets."""
        from .processing.line_scan import time_scan_signal

        out = []
        for src, spectra in made:
            if src.id not in self.datasets:
                raise ValueError(f"{src.title} was closed while its frames were read")
            signal = time_scan_signal(src.signal, spectra, src.insitu.times, f"{src.title} · {name}", source)
            ds = Dataset(
                id=_new_id(), file_id=src.file_id, signal=signal, kind=classify(signal),
                origin="line-scan", parent_id=src.id, technique_source=src.technique_source,
                eels_role=src.eels_role, eels_role_source=src.eels_role_source,
            )
            with self._lock:
                self.datasets[ds.id] = ds
                self.files[src.file_id].dataset_ids.append(ds.id)
            out.append(ds)
        if len(out) > 1:
            self._join(out)
        return out

    # ---------- in-situ series: the frame (or frame range) a dataset holds ----------

    @staticmethod
    def insitu_series(ds: Dataset) -> InsituSeries:
        if ds.insitu is None:
            raise ValueError(f"{ds.title} is not an in-situ series")
        return ds.insitu

    def show_insitu_frame(self, ds: Dataset, k: int) -> Dataset:
        """Make ``ds`` hold frame ``k`` (0-based; one frame is read, or taken
        from the cache) and read its neighbours ahead. Raises IndexError for a
        frame outside the series."""
        series = self.insitu_series(ds)
        data = series.read(k)
        self._set_insitu_view(ds, data, ViewState("frame", k, k))
        series.schedule_ahead(k)
        return ds

    def apply_insitu_range(self, ds: Dataset, data: np.ndarray, mode: str, start: int, end: int) -> Dataset:
        """Make ``ds`` hold ``data``, the mean or sum of frames ``start``…``end``
        (from ``InsituSeries.reduce``)."""
        series = self.insitu_series(ds)
        self._set_insitu_view(ds, data, ViewState(mode if start != end else "frame", start, end))
        if start == end:
            series.schedule_ahead(start)
        else:
            series.cancel_ahead()
        return ds

    def _set_insitu_view(self, ds: Dataset, data: np.ndarray, state: ViewState) -> None:
        """Swap ``data`` into ``ds`` (same dataset, same revision: the filters,
        windows, cursor and contrast stay) and remake what follows the data:
        energy-window maps and computed element maps. Results that are
        snapshots of a frame (background removal, thickness, ZLP shift) are
        kept as they are made; fits are removed."""
        series = self.insitu_series(ds)
        with ds._load_lock:
            ds.refresh_data(series.fresh_signal(ds.signal, data))
            series.view = state
        if ds.kind is DatasetKind.SPECTRUM_IMAGE and not ds.is_line_scan:
            for m in self.computed_maps(ds):
                new_map = self._make_map(ds, m.element)
                if new_map is None:
                    self._remove(m)
                else:
                    m.refresh_data(new_map)
            self._remake_window_maps(ds, keep_display=True)
            self._drop_fits(ds)  # made from another frame: fit again to update

    # ---------- drift correction of stacks ----------

    def _averages(self, stack: Dataset) -> list[Dataset]:
        return [d for d in self.siblings(stack) if d.derived_from == stack.id and d.origin == "aligned-average"]

    @staticmethod
    def _view_changed(ds: Dataset) -> None:
        """The data read from ``ds`` changed: clients refetch (filter_rev),
        derived arrays are remade."""
        ds.filter_rev += 1
        ds.thumbnails.clear()
        ds.cache = {}

    def apply_alignment(self, stack: Dataset, applied: dict, in_place: bool = True) -> Dataset:
        """Store a drift correction with ``stack`` and show it: its frames
        are then the aligned ones (bad frames left out, cropped to the square
        inside every frame); the loaded frames are kept, to switch back.
        ``applied`` is ``RegistrationSession.applied()``. The average is added
        to the file as an image (replacing an earlier one) and returned.
        Not ``in_place``: the aligned frames become a new stack under
        ``stack`` (``origin`` "aligned"), with the average under it; ``stack``
        is left as it is."""
        from .processing.registration import aligned_signals

        if not in_place:
            aligned, mean = aligned_signals(
                stack.loaded_signal, applied["stack"], applied["average"], applied["info"]["square"],
            )
            new = self.copy_as(stack, "aligned", f"{stack.title} (aligned)", signal=aligned)
            new.ops.append(_op({"op": "align", "info": applied["info"]}))
            avg = Dataset(
                id=_new_id(), file_id=stack.file_id, signal=mean, kind=DatasetKind.IMAGE,
                origin="aligned-average", derived_from=new.id, parent_id=new.id,
            )
            with self._lock:
                self.datasets[avg.id] = avg
                ids = self.files[stack.file_id].dataset_ids
                ids.insert(ids.index(new.id) + 1, avg.id)
            return avg

        mean = self.restore_alignment(stack, applied)
        stack.ops.append(_op({"op": "align", "info": applied["info"]}))
        for d in self._averages(stack):
            self._remove(d)
        avg = Dataset(
            id=_new_id(), file_id=stack.file_id, signal=mean, kind=DatasetKind.IMAGE,
            origin="aligned-average", derived_from=stack.id,
        )
        with self._lock:
            self.datasets[avg.id] = avg
            ids = self.files[stack.file_id].dataset_ids
            ids.insert(ids.index(stack.id) + 1, avg.id)
        return avg

    def restore_alignment(self, stack: Dataset, applied: dict):
        """Show ``stack``'s frames aligned as ``applied`` (no op recorded, its
        average left as it is). Returns the average as a signal."""
        from .processing.registration import aligned_signals

        original = stack.loaded_signal
        aligned, mean = aligned_signals(original, applied["stack"], applied["average"], applied["info"]["square"])
        stack.original_signal = original
        stack.aligned_signal = aligned
        stack.alignment = applied["info"]
        stack.signal = aligned
        self._view_changed(stack)
        return mean

    def measured_shifts(self, stack: Dataset) -> list[Dataset]:
        """The drift-corrected stacks whose measured shifts ``stack`` can be
        aligned with: the same frames and frame size as loaded, in the same
        file or experiment (e.g. the HAADF recorded with the segments, for a
        DPC or iDPC stack made from them); a HAADF first."""
        if stack.kind is not DatasetKind.STACK:
            return []
        entry = self.file_of(stack)
        files = [entry] if entry.experiment_id is None else [
            f for f in self.files.values() if f.experiment_id == entry.experiment_id
        ]
        shape = tuple(stack.loaded_signal.data.shape)
        out = [
            d for f in files for d in (self.datasets[i] for i in f.dataset_ids)
            if d is not stack and d.kind is DatasetKind.STACK and d.alignment is not None
            and tuple(d.loaded_signal.data.shape) == shape
        ]
        return sorted(out, key=lambda d: "HAADF" not in d.title.upper())

    def align_from(self, stack: Dataset, source: Dataset) -> None:
        """Align ``stack`` with the shifts measured on ``source`` (see
        ``measured_shifts``): its frames shifted and cropped as ``source``'s.
        A DPC object: its DPC x and y aligned, its direction remade from them
        (a direction is not shifted itself); a DPC stack's data of either sign
        is shifted as such."""
        from .project import realigned

        if source not in self.measured_shifts(stack):
            raise ValueError(f"{source.title}'s shifts don't apply to {stack.title}")
        info = source.alignment
        signed = stack.origin == "dpc"
        if stack.origin == "dpc" and stack.dpc and stack.dpc.get("output") == "colour":
            parts = self._dpc_children(stack)
            for p in parts.values():
                if p.alignment is not None:
                    self.remove_alignment(p)
                self.restore_alignment(p, realigned(p, info, signed=True))
                p.ops.append(_op({"op": "align", "info": info}))
            x = np.asarray(parts["x"].signal.data, np.float64)
            y = np.asarray(parts["y"].signal.data, np.float64)
            angle = np.degrees(np.arctan2(y, x)).astype(np.float32)
            mean = np.degrees(np.arctan2(y.mean(axis=0), x.mean(axis=0))).astype(np.float32)
            if stack.alignment is not None:
                self.remove_alignment(stack)
            self.restore_alignment(stack, {"stack": angle, "average": mean, "info": info})
            stack.ops.append(_op({"op": "align", "info": info}))
            return
        if stack.alignment is not None:
            self.remove_alignment(stack)
        self.apply_alignment(stack, realigned(stack, info, signed=signed))

    def show_alignment(self, stack: Dataset, active: bool) -> None:
        """Show a stack's frames aligned or as loaded (a DPC object's DPC x
        and y with it)."""
        if stack.alignment is None:
            raise ValueError(f"{stack.title} has no alignment")
        target = stack.aligned_signal if active else stack.original_signal
        if stack.signal is not target:
            stack.signal = target
            self._view_changed(stack)
        if stack.origin == "dpc" and stack.dpc and stack.dpc.get("output") == "colour":
            for p in self._dpc_children(stack).values():
                if p.alignment is not None:
                    self.show_alignment(p, active)

    def remove_alignment(self, stack: Dataset) -> None:
        """Drop a stack's alignment (and its average): back to the frames as loaded."""
        if stack.alignment is None:
            return
        stack.signal = stack.original_signal
        stack.alignment = stack.aligned_signal = stack.original_signal = None
        stack.ops.append(_op({"op": "unalign"}))
        self._view_changed(stack)
        for d in self._averages(stack):
            self._remove(d)
        if stack.origin == "dpc" and stack.dpc and stack.dpc.get("output") == "colour":
            for p in self._dpc_children(stack).values():
                self.remove_alignment(p)
