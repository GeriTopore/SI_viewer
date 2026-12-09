"""EDS and EELS spectroscopy: linked EELS groups, element and window maps, background removal, deconvolution, thickness, zero-loss alignment, fits of every pixel, line scans and decomposition (PCA). ``Session`` inherits these (see ``session.py``)."""

from __future__ import annotations

import math
import numpy as np

from .processing.technique import apply_technique, detect_technique, technique_of

# session.py imports this module once its own names are defined.
from . import session as _session
from .session import (
    DECOMPOSITIONS,
    Dataset,
    DatasetKind,
    _defined,
    _new_id,
    _op,
    classify,
    si_cube,
    spectrum_normalisation,
)


class SpectraMixin:
    # ---------- linked EELS spectrum images (low loss / core losses) ----------

    def linked_of(self, ds: Dataset) -> list[Dataset]:
        """The EELS spectrum images linked to ``ds`` (low loss first, then core
        losses by energy offset); empty when it is not in a group."""
        with self._lock:
            return [self.datasets[i] for i in ds.eels_linked if i in self.datasets]

    def _set_role(self, ds: Dataset) -> None:
        """Read the role from the metadata (default: core loss). A dataset made
        from another (e.g. background removed) has no markers of its own."""
        from .processing.eels import role_of

        ds.eels_role, ds.eels_role_source = role_of(ds)
        if ds.eels_role is not None and ds.origin != "file":
            ds.eels_role, ds.eels_role_source = "core_loss", "default"

    def _refresh_group(self, group_id: str) -> None:
        """Order a group's members (low loss first, then by energy offset) and
        tell each one who the others are."""
        from .processing.eels import energy_offset

        members = [self.datasets[i] for i in self.eels_groups[group_id]]
        members.sort(key=lambda d: (d.eels_role != "low_loss", energy_offset(d.signal), d.id))
        self.eels_groups[group_id] = [d.id for d in members]
        for d in members:
            d.eels_group = group_id
            d.eels_linked = [o.id for o in members if o is not d]

    def _leave(self, ds: Dataset) -> list[Dataset]:
        """Take ``ds`` out of its group (a group of one dissolves). Returns the
        datasets that were linked to it."""
        with self._lock:
            others = self.linked_of(ds)
            gid, ds.eels_group, ds.eels_linked = ds.eels_group, None, []
            if gid is None:
                return others
            remaining = [i for i in self.eels_groups.get(gid, []) if i != ds.id and i in self.datasets]
            if len(remaining) < 2:
                self.eels_groups.pop(gid, None)
                for i in remaining:
                    self.datasets[i].eels_group, self.datasets[i].eels_linked = None, []
            else:
                self.eels_groups[gid] = remaining
                self._refresh_group(gid)
            return others

    @staticmethod
    def _check_group(members: list[Dataset]) -> None:
        """Raise ValueError unless ``members`` can be one group: all pairwise
        compatible and at most one low loss."""
        from itertools import combinations

        from .processing.eels import compatible

        low = [d for d in members if d.eels_role == "low_loss"]
        if len(low) > 1:
            raise ValueError(f"{low[0].title} and {low[1].title} are both low loss: a group has at most one")
        for a, b in combinations(members, 2):
            if not compatible(a, b):
                raise ValueError(
                    f"{a.title} and {b.title} can't be linked: they need the same scan size and "
                    "calibration (and beam energy)"
                )

    def _join(self, datasets: list[Dataset]) -> list[Dataset]:
        """Make ``datasets`` and everything linked to them one group. Raises
        ValueError (changing nothing) if that can't be a group. Returns the
        datasets in it."""
        with self._lock:
            members: list[Dataset] = []
            for d in datasets:
                for m in [d, *self.linked_of(d)]:
                    if m not in members:
                        members.append(m)
            self._check_group(members)
            for gid in {m.eels_group for m in members if m.eels_group}:
                self.eels_groups.pop(gid, None)
            gid = _new_id()
            self.eels_groups[gid] = [m.id for m in members]
            self._refresh_group(gid)
            return members

    def _set_new_roles(self, new: list[Dataset]) -> None:
        """Give the EELS spectrum images of a file just opened their roles.
        Nothing is linked: only the user links spectrum images."""
        from .processing.eels import is_eels_si

        for d in new:
            if is_eels_si(d):
                self._set_role(d)

    def link_candidates(self, ds: Dataset) -> list[Dataset]:
        """The spectrum images ``ds`` could be linked to (whether they are in
        a group or not)."""
        from .processing.eels import compatible

        with self._lock:
            return [o for o in self.datasets.values() if compatible(ds, o)]

    def set_eels_partner(self, ds: Dataset, partner: Dataset | None) -> list[Dataset]:
        """Put ``ds`` in ``partner``'s group (or a new group of the two),
        leaving the one it was in; with None, just leave its group. Raises
        ValueError (changing nothing) if they are not compatible or the group
        would get a second low loss. Returns the datasets whose links changed."""
        from .processing.eels import compatible

        with self._lock:
            if partner is None:
                return [ds, *self._leave(ds)]
            if ds.eels_group is not None and ds.eels_group == partner.eels_group:
                return [ds]
            if not compatible(ds, partner):
                raise ValueError(
                    f"{ds.title} and {partner.title} can't be linked: they need the same scan size and "
                    "calibration (and beam energy)"
                )
            target = [partner, *self.linked_of(partner)]
            self._check_group([*target, ds])
            changed = [ds, *self._leave(ds), *target]
            self._join([ds, partner])
            return list({d.id: d for d in changed}.values())

    def set_eels_role(self, ds: Dataset, role: str) -> list[Dataset]:
        """Say by hand that ``ds`` is a low loss or a core loss. Raises
        ValueError if its group already has another low loss. Returns the
        datasets whose summaries changed (its group)."""
        from .processing.eels import ROLES, is_eels_si

        if not is_eels_si(ds):
            raise ValueError(f"{ds.title} is not an EELS spectrum image")
        if role not in ROLES:
            raise ValueError(f"Unknown role: {role}")
        with self._lock:
            others = self.linked_of(ds)
            low = next((o for o in others if o.eels_role == "low_loss"), None)
            if role == "low_loss" and low is not None:
                raise ValueError(f"{low.title} is already the low loss of this group")
            ds.eels_role, ds.eels_role_source = role, "user"
            if ds.eels_group is not None:
                self._refresh_group(ds.eels_group)
            if role != "low_loss":
                for t in [*self.thickness_maps(ds), *self.zlp_shift_maps(ds)]:
                    self._remove(t)  # a thickness and a ZLP shift are of a low loss
            return [ds, *others]

    def _compute_initial_maps(self, si: Dataset) -> None:
        """Raw maps for the elements recorded with a spectrum image."""
        from .processing.xray import eds_info

        if si.signal.data.nbytes <= _session.SI_IN_MEMORY_LIMIT:
            si.materialise()  # all maps then come from one in-memory copy
        for element in eds_info(si.signal)["elements"]:
            self._add_computed_map(si, element)

    # ---------- element maps computed from spectrum images ----------

    def computed_maps(self, si: Dataset, element: str | None = None) -> list[Dataset]:
        with self._lock:
            return [
                d for d in self.siblings(si)
                if d.origin == "computed" and d.parent_id == si.id and (element is None or d.element == element)
            ]

    def _make_map(self, si: Dataset, element: str):
        """``element``'s map from ``si`` (None if it has no usable line)."""
        from .processing.element_maps import MapOptions, compute_map
        from .processing.filters import filter_image

        # The map of the processed spectrum image: smoothed spectra, then the
        # spatial filter on the map (they commute).
        signal = compute_map(si.signal, element, MapOptions(**si.map_options), si.filter_spec)
        if signal is not None and si.filter_spec.has_spatial:
            signal.data = filter_image(signal.data, si.filter_spec)
        return signal

    def _add_computed_map(self, si: Dataset, element: str) -> bool:
        signal = self._make_map(si, element)
        if signal is None:
            return False
        ds = Dataset(
            id=_new_id(), file_id=si.file_id, signal=signal, kind=DatasetKind.IMAGE,
            is_element_map=True, origin="computed", element=element, parent_id=si.id,
        )
        with self._lock:
            self.datasets[ds.id] = ds
            self.files[si.file_id].dataset_ids.append(ds.id)
        return True

    # ---------- energy-window maps ("Keep as map") ----------

    def window_maps(self, si: Dataset) -> list[Dataset]:
        with self._lock:
            return [d for d in self.siblings(si) if d.origin == "window" and d.parent_id == si.id]

    @staticmethod
    def _make_window_map(si: Dataset, lo: float, hi: float, title: str):
        """The map of the counts in [lo, hi] of ``si`` as processed (spectral and
        spatial filters applied, as for the viewer's energy map); None if the
        window is outside the spectrum's energy range."""
        from .processing.element_maps import scan_image
        from .processing.regions import processed_energy_map

        axis = si.signal.axes_manager.signal_axes[0]
        lo, hi = sorted((lo, hi))
        start, end = sorted((axis.offset, axis.offset + axis.scale * axis.size))
        if hi < start or lo > end:
            return None
        counts = processed_energy_map(si_cube(si), axis.offset, axis.scale, lo, hi, si.filter_spec)
        return scan_image(si.signal, counts, title)

    def add_window_map(self, si: Dataset, lo: float, hi: float, label: str | None = None) -> Dataset:
        """Keep the energy window [lo, hi] (the spectral axis' units) of a 2D
        spectrum image as an image dataset under it, named ``label`` or by its
        window, e.g. "640–660 eV". It follows the spectrum image's processing
        and rebinning (see ``rebin``, ``set_filters``) and is deleted with it.
        """
        from .processing.regions import window_label

        if si.kind is not DatasetKind.SPECTRUM_IMAGE or si.is_line_scan:
            raise ValueError(f"{si.title} is not a 2D spectrum image: only those have window maps")
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError("The window's limits must be numbers")
        lo, hi = sorted((float(lo), float(hi)))
        si.materialise()
        energy = si.signal.axes_manager.signal_axes[0]
        units = _defined(energy.units)
        title = (label or "").strip() or window_label(lo, hi, units, energy.scale)
        signal = self._make_window_map(si, lo, hi, title)
        if signal is None:
            raise ValueError(f"The window {window_label(lo, hi, units)} is outside the spectrum's energy range")
        ds = Dataset(
            id=_new_id(), file_id=si.file_id, signal=signal, kind=DatasetKind.IMAGE,
            origin="window", parent_id=si.id, window={"lo": lo, "hi": hi, "units": units},
        )
        with self._lock:
            self.datasets[ds.id] = ds
            self.files[si.file_id].dataset_ids.append(ds.id)
        return ds

    def set_window_map(self, m: Dataset, lo: float, hi: float) -> Dataset:
        """Move a window map to [lo, hi] (the spectral axis' units): same
        dataset, recomputed, new revision. A title that was the automatic name
        of the old window follows the new one; a label the user gave is kept."""
        from .processing.regions import window_label

        if m.origin != "window" or m.window is None:
            raise ValueError(f"{m.title} is not a window map")
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError("The window's limits must be numbers")
        si = self.get_dataset(m.parent_id)
        lo, hi = sorted((float(lo), float(hi)))
        si.materialise()
        energy = si.signal.axes_manager.signal_axes[0]
        units = _defined(energy.units)
        old = (m.window["lo"], m.window["hi"])
        automatic = {window_label(*old, units, energy.scale), window_label(*old, units)}
        title = window_label(lo, hi, units, energy.scale) if m.title in automatic else m.title
        signal = self._make_window_map(si, lo, hi, title)
        if signal is None:
            raise ValueError(f"The window {window_label(lo, hi, units)} is outside the spectrum's energy range")
        m.replace_signal(signal)
        m.window = {"lo": lo, "hi": hi, "units": units}
        return m

    def _remake_window_maps(self, si: Dataset, keep_display: bool = False) -> None:
        """Recompute ``si``'s window maps after its data or processing changed
        (a map whose window left the energy range is removed). ``keep_display``:
        the maps keep their revision (and so their contrast), see
        ``Dataset.refresh_data``."""
        for m in self.window_maps(si):
            signal = self._make_window_map(si, m.window["lo"], m.window["hi"], m.title)
            if signal is None:
                self._remove(m)
            elif keep_display:
                m.refresh_data(signal)
            else:
                m.replace_signal(signal)

    # ---------- background removal (EELS) ----------

    def background_sis(self, src: Dataset) -> list[Dataset]:
        """The background-removed spectra made from ``src``."""
        with self._lock:
            return [d for d in self.siblings(src) if d.origin == "background" and d.parent_id == src.id]

    def _background_r_maps(self, bg: Dataset) -> list[Dataset]:
        with self._lock:
            return [d for d in self.siblings(bg) if d.origin == "background-r" and d.parent_id == bg.id]

    @staticmethod
    def can_remove_background(ds: Dataset) -> bool:
        from .processing.technique import technique_of

        return ds.kind in (DatasetKind.SPECTRUM, DatasetKind.SPECTRUM_IMAGE) and technique_of(ds.signal) == "EELS"

    def compute_background(self, src: Dataset, options, report=lambda f: None):
        """(signal, r) of ``src``'s spectra cut to the signal window with the
        background subtracted (see ``processing.background.remove_background``).
        Nothing is added to the session. Raises ValueError for windows that
        don't fit the spectra."""
        from .processing.background import remove_background

        if not self.can_remove_background(src):
            raise ValueError("Background removal is for EELS spectra")
        src.materialise()
        return remove_background(src.signal, options, report)

    def _set_background_r(self, bg: Dataset, r: np.ndarray | None) -> None:
        """Give a background-removed 2D spectrum image the power-law exponent
        map ``r`` (None: none), keeping the map's dataset when it has one."""
        from .processing.element_maps import scan_image

        maps = self._background_r_maps(bg)
        if r is None or bg.kind is not DatasetKind.SPECTRUM_IMAGE or bg.is_line_scan:
            for m in maps:
                self._remove(m)
            return
        signal = scan_image(bg.signal, r, "r (power-law exponent)")
        if maps:
            maps[0].replace_signal(signal)
            return
        ds = Dataset(
            id=_new_id(), file_id=bg.file_id, signal=signal, kind=DatasetKind.IMAGE,
            origin="background-r", parent_id=bg.id,
        )
        with self._lock:
            self.datasets[ds.id] = ds
            self.files[bg.file_id].dataset_ids.append(ds.id)

    def add_background(self, src: Dataset, options, result) -> Dataset:
        """Add ``result`` (from ``compute_background``) as a spectra dataset
        under ``src``, titled by its signal window. It follows ``src``'s
        rebinning and is deleted with it, but is a spectrum image (or spectrum)
        like any other. A power-law exponent map comes with it."""
        from .processing.background import EnergyAxis, automatic_title

        signal, r = result
        # Made from one frame (or range) of an in-situ series: the title says which.
        frame = None if src.insitu is None else src.insitu.view.label()
        signal.metadata.General.title = automatic_title(options, EnergyAxis.of(signal)) + (f" ({frame})" if frame else "")
        ds = Dataset(
            id=_new_id(), file_id=src.file_id, signal=signal, kind=classify(signal),
            origin="background", parent_id=src.id, background=options.model_dump(),
            technique_source="metadata", source_frame=frame,
        )
        with self._lock:
            self.datasets[ds.id] = ds
            self.files[src.file_id].dataset_ids.append(ds.id)
        self._set_role(ds)
        self._set_background_r(ds, r)
        return ds

    def replace_background(self, bg: Dataset, options, result) -> Dataset:
        """Replace a background-removed dataset's data with ``result`` made with
        new ``options``: same dataset, new revision. A title that was the
        automatic name of the old signal window follows the new one."""
        from .processing.background import BackgroundOptions, EnergyAxis, automatic_title
        from .processing.regions import window_label

        if bg.origin != "background" or bg.background is None:
            raise ValueError(f"{bg.title} is not a background-removed spectrum")
        signal, r = result
        axis = EnergyAxis.of(signal)
        old = BackgroundOptions(**bg.background)
        automatic = {automatic_title(old, axis), f"{window_label(*old.signal, axis.units)}, bg removed"}
        if bg.source_frame:
            automatic |= {f"{t} ({bg.source_frame})" for t in automatic}
        src = self.datasets.get(bg.parent_id)
        frame = None if src is None or src.insitu is None else src.insitu.view.label()
        suffix = f" ({frame})" if frame else ""
        signal.metadata.General.title = automatic_title(options, axis) + suffix if bg.title in automatic else bg.title
        bg.source_frame = frame
        bg.replace_signal(signal)
        bg.background = options.model_dump()
        bg.rebinned = []
        self._set_background_r(bg, r)  # its window maps are out of date until propagated
        return bg

    def rerun_background(self, bg: Dataset, options=None, report=lambda f: None) -> Dataset:
        """Remake a background-removed dataset from its source, with ``options``
        or (None) the ones it has."""
        from .processing.background import BackgroundOptions

        src = self.get_dataset(bg.parent_id)
        options = options or BackgroundOptions(**bg.background)
        return self.replace_background(bg, options, self.compute_background(src, options, report))

    def _remake_backgrounds(self, src: Dataset) -> None:
        """Recompute ``src``'s background-removed spectra after its data changed
        (one whose windows no longer fit is removed)."""
        for bg in self.background_sis(src):
            try:
                self.rerun_background(bg)
            except ValueError:
                self._remove_tree(bg)

    # ---------- plural-scattering deconvolution (EELS) ----------

    def deconvolution_low_loss(self, ds: Dataset) -> Dataset | None:
        """The low loss ``ds`` is deconvolved with: its group's (itself if it
        is one); for spectra made from another spectrum image (background
        removed, deconvolved), the low loss of that one."""
        seen = set()
        with self._lock:
            while ds.origin in ("background", "deconvolved") and ds.parent_id in self.datasets and ds.id not in seen:
                seen.add(ds.id)
                ds = self.datasets[ds.parent_id]
        return self.low_loss_of(ds)

    def deconvolution_inputs(self, ds: Dataset, options) -> Dataset:
        """The low loss to deconvolve ``ds`` with by ``options``' method.
        Raises ValueError (in plain English) when the method isn't for ``ds``."""
        from .processing.eels import is_eels_si

        if not is_eels_si(ds):
            raise ValueError(f"{ds.title} is not an EELS spectrum image")
        ll = self.deconvolution_low_loss(ds)
        if ll is None:
            raise ValueError("No low loss in its group")
        if options.method == "fourier_log" and ds is not ll:
            raise ValueError("Fourier-log is for the low loss")
        if options.method == "fourier_ratio" and ds.origin != "background":
            raise ValueError("Remove the background first")
        if options.method == "richardson_lucy":
            if ds.origin == "background":
                raise ValueError("Richardson–Lucy is for spectra before background removal")
            if options.psf == "low_loss" and ds is ll:
                raise ValueError("The low loss can't be its own point-spread function: use its zero-loss peak")
        return ll

    def compute_deconvolution(self, ds: Dataset, options, report=lambda f, m=None: None):
        """``ds``'s spectra deconvolved (see ``processing.deconvolution``).
        Nothing is added to the session. Raises ValueError if they can't be."""
        from .processing.deconvolution import deconvolve

        ll = self.deconvolution_inputs(ds, options)
        ds.materialise()
        ll.materialise()
        return deconvolve(ds.signal, ll.signal, options, report)

    def deconvolved_sis(self, src: Dataset) -> list[Dataset]:
        """The deconvolved spectra made from ``src``."""
        with self._lock:
            return [d for d in self.siblings(src) if d.origin == "deconvolved" and d.parent_id == src.id]

    @staticmethod
    def _deconvolved_title(src_title: str, options, frame: str | None) -> str:
        from .processing.deconvolution import METHOD_NAMES

        return f"{src_title} ({METHOD_NAMES[options.method]})" + (f" ({frame})" if frame else "")

    def add_deconvolved(self, src: Dataset, options, signal) -> Dataset:
        """Add ``signal`` (from ``compute_deconvolution``) as a spectrum image
        under ``src``. It is made once: later changes to ``src`` leave it as
        it is (re-run it to update)."""
        frame = None if src.insitu is None else src.insitu.view.label()
        signal.metadata.General.title = self._deconvolved_title(src.title, options, frame)
        ll = self.deconvolution_low_loss(src)
        ds = Dataset(
            id=_new_id(), file_id=src.file_id, signal=signal, kind=classify(signal),
            origin="deconvolved", parent_id=src.id,
            deconvolution={**options.model_dump(), "low_loss_id": ll.id if ll else None},
            technique_source="metadata", source_frame=frame,
        )
        with self._lock:
            self.datasets[ds.id] = ds
            self.files[src.file_id].dataset_ids.append(ds.id)
        self._set_role(ds)
        return ds

    def add_line_scans(self, si: Dataset, line, name: str, with_linked: bool = True) -> list[Dataset]:
        """Cut a line scan from the 2D spectrum image ``si`` along ``line`` (a
        ``LineSpec`` in its scan's pixels; see processing/line_scan.py), titled
        "<si> · <name>" and listed under it. With ``with_linked``, the spectrum
        images linked to it are cut along the same line too and their line
        scans linked as they are. Made once from the loaded data (filters are
        not applied). Returns the new datasets, ``si``'s first. ValueError for
        a line that can't be cut."""
        from .processing.line_scan import line_scan_signal

        if si.kind is not DatasetKind.SPECTRUM_IMAGE or si.is_line_scan:
            raise ValueError(f"{si.title} is not a 2D spectrum image")
        sources = [si, *(self.linked_of(si) if with_linked else [])]
        signals = []
        for src in sources:
            src.materialise()
            signals.append(line_scan_signal(src.signal, line, f"{src.title} · {name}"))
        made = []
        for src, signal in zip(sources, signals):
            frame = None if src.insitu is None else src.insitu.view.label()
            ds = Dataset(
                id=_new_id(), file_id=src.file_id, signal=signal, kind=classify(signal),
                origin="line-scan", parent_id=src.id, technique_source=src.technique_source,
                eels_role=src.eels_role, eels_role_source=src.eels_role_source, source_frame=frame,
            )
            with self._lock:
                self.datasets[ds.id] = ds
                self.files[src.file_id].dataset_ids.append(ds.id)
            made.append(ds)
        if len(made) > 1:
            self._join(made)
        return made

    def replace_deconvolved(self, dd: Dataset, options, signal) -> Dataset:
        """Replace a deconvolved dataset's data with ``signal`` made with new
        ``options``: same dataset, new revision. An automatic title follows
        the method."""
        from .processing.deconvolution import DeconvolutionOptions

        if dd.origin != "deconvolved" or dd.deconvolution is None:
            raise ValueError(f"{dd.title} is not a deconvolved spectrum image")
        src = self.datasets.get(dd.parent_id)
        old = DeconvolutionOptions(**{k: v for k, v in dd.deconvolution.items() if k != "low_loss_id"})
        frame = None if src is None or src.insitu is None else src.insitu.view.label()
        automatic = src is not None and dd.title == self._deconvolved_title(src.title, old, dd.source_frame)
        signal.metadata.General.title = (
            self._deconvolved_title(src.title, options, frame) if automatic else dd.title
        )
        ll = None if src is None else self.deconvolution_low_loss(src)
        dd.source_frame = frame
        dd.replace_signal(signal)
        dd.deconvolution = {**options.model_dump(), "low_loss_id": ll.id if ll else None}
        dd.rebinned = []  # its window maps are out of date until propagated
        return dd

    # ---------- thickness of a low loss (EELS) ----------

    def low_loss_of(self, ds: Dataset) -> Dataset | None:
        """The low loss thickness is estimated from: ``ds`` if it is one, else
        the low loss of its link group (None if it has none, or is not an EELS
        spectrum image)."""
        from .processing.eels import is_eels_si

        if not is_eels_si(ds):
            return None
        if ds.eels_role == "low_loss":
            return ds
        return next((d for d in self.linked_of(ds) if d.eels_role == "low_loss"), None)

    def thickness_maps(self, ll: Dataset) -> list[Dataset]:
        """The thickness made from the low loss ``ll`` (at most one)."""
        with self._lock:
            return [d for d in self.siblings(ll) if d.origin == "thickness" and d.parent_id == ll.id]

    def estimate_threshold(self, ll: Dataset, window: float) -> float | None:
        """The automatic zero-loss threshold of the low loss ``ll``'s summed
        spectrum (as shown: spectrally smoothed), or None if there is none."""
        from .processing.frames import get_spectrum
        from .processing.thickness import estimate_threshold

        ll.materialise()
        return estimate_threshold(get_spectrum(ll), ll.signal, window)

    def compute_thickness(self, ll: Dataset, options, report=lambda f, m=None: None) -> np.ndarray:
        """The thickness of every pixel of the low loss ``ll`` (see
        ``processing.thickness.thickness_map``). Nothing is added to the
        session. Raises ValueError for options that don't fit the spectra."""
        from .processing.eels import is_eels_si
        from .processing.thickness import thickness_map

        if not is_eels_si(ll) or ll.eels_role != "low_loss":
            raise ValueError(f"{ll.title} is not an EELS low loss")
        ll.materialise()
        return thickness_map(ll.signal, options, ll.filter_spec, report)

    def set_thickness(self, ll: Dataset, options, data: np.ndarray) -> Dataset:
        """Save ``data`` (from ``compute_thickness``) as the thickness of the
        low loss ``ll``: a new dataset under it, or (it has one) that dataset
        with its data replaced: same id, new revision. It follows ``ll``'s
        rebinning and processing and is deleted with it."""
        from .processing.thickness import TITLES, result_signal

        signal = result_signal(ll.signal, data, options)
        units = _defined(ll.signal.axes_manager.signal_axes[0].units)
        info = {**options.model_dump(), "units": units}
        existing = self.thickness_maps(ll)
        for extra in existing[1:]:
            self._remove(extra)
        if existing:
            ds = existing[0]
            if ds.title not in TITLES:
                signal.metadata.General.title = ds.title  # a name the user gave is kept
            ds.replace_signal(signal)
            ds.kind = classify(signal)
            ds.thickness = info
            return ds
        ds = Dataset(
            id=_new_id(), file_id=ll.file_id, signal=signal, kind=classify(signal),
            origin="thickness", parent_id=ll.id, thickness=info,
        )
        with self._lock:
            self.datasets[ds.id] = ds
            self.files[ll.file_id].dataset_ids.append(ds.id)
        return ds

    def _remake_thickness(self, ll: Dataset, shift: float = 0.0) -> None:
        """Recompute the thickness of ``ll`` with the options it was made with,
        after its data or processing changed (one that no longer fits is
        removed). ``shift``: how far its energy axis was moved, which a fixed
        threshold follows."""
        from .processing.thickness import ThicknessOptions
        from .processing.zlp import round_energy

        for t in self.thickness_maps(ll):
            try:
                options = ThicknessOptions(**{k: v for k, v in t.thickness.items() if k != "units"})
                if not options.auto:
                    options.threshold = round_energy(options.threshold + shift)
                self.set_thickness(ll, options, self.compute_thickness(ll, options))
            except ValueError:
                self._remove(t)

    # ---------- zero-loss peak alignment (EELS) ----------

    def zlp_shift_maps(self, ll: Dataset) -> list[Dataset]:
        """The ZLP shift saved with the low loss ``ll`` (at most one)."""
        with self._lock:
            return [d for d in self.siblings(ll) if d.origin == "zlp-shift" and d.parent_id == ll.id]

    def zlp_followers(self, ll: Dataset) -> list[Dataset]:
        """The spectrum images aligned along with the low loss ``ll``: the EELS
        spectrum images linked to it, on its scan (a background-removed one
        whose source is aligned too is remade from it instead)."""
        from .processing.eels import is_eels_si

        linked = [
            d for d in self.linked_of(ll)
            if is_eels_si(d) and tuple(d.signal.axes_manager.navigation_shape) == tuple(ll.signal.axes_manager.navigation_shape)
        ]
        ids = {ll.id, *(d.id for d in linked)}
        return [d for d in linked if not (d.origin == "background" and d.parent_id in ids)]

    def compute_zlp_alignment(self, ll: Dataset, options, report=lambda f, m=None: None):
        """Align the zero-loss peak of the low loss ``ll`` and of its followers
        (see ``processing.zlp.align_zero_loss_peak``). Nothing in the session
        changes. Returns ``(datasets, originals, result)``: the datasets (the
        low loss first), the signals they had, and the aligned ones with the
        shifts. Raises ValueError if the low loss can't be aligned."""
        from .processing.eels import is_eels_si
        from .processing.zlp import align_zero_loss_peak

        if not is_eels_si(ll) or ll.eels_role != "low_loss":
            raise ValueError(f"{ll.title} is not an EELS low loss")
        datasets = [ll, *self.zlp_followers(ll)]
        for d in datasets:
            if d.insitu is not None:
                raise ValueError(f"{d.title} is a frame of an in-situ series and can't be aligned: the next frame would undo it")
        for d in datasets:
            d.materialise()
        originals = [d.signal for d in datasets]
        result = align_zero_loss_peak(originals[0], originals[1:], options, report)
        return datasets, originals, result

    def apply_zlp_alignment(self, datasets: list[Dataset], originals: list, result, options, in_place: bool = True) -> Dataset:
        """Replace the loaded data of ``datasets`` (from ``compute_zlp_alignment``)
        with the aligned ``result``, like a rebin: the file on disk is not
        changed. What was made from them is remade: energy windows, thickness
        and background-removed spectra follow the shift of the axis (a fixed
        threshold, a window), maps made at the old data are removed. The shifts
        are saved as the "ZLP shift" of the low loss (replacing an earlier
        one), which is returned. Raises ValueError, changing nothing, if a
        dataset was deleted or changed since."""
        ll = datasets[0]
        for d, signal in zip(datasets, originals):
            if self.datasets.get(d.id) is not d or d.signal is not signal:
                raise ValueError(f"{d.title} changed while its zero-loss peak was aligned")
        seq = next(_session._OP_SEQ)  # one operation on the whole group
        if not in_place:
            # The aligned spectra as new datasets under their sources, linked
            # as the sources are; the sources are left as they are.
            made = []
            for d, signal in zip(datasets, result.signals):
                new = self.copy_as(d, "zlp-aligned", f"{d.title} (ZLP aligned)", signal=signal)
                new.zlp_aligned.append(options.label)
                new.ops.append(_op({"op": "zlp-align", "options": options.model_dump()}, seq))
                made.append(new)
            if len(made) > 1:
                self._join(made)
            return self.set_zlp_shift(made[0], result.shifts)
        shift = result.mean_shift
        for d, signal in zip(datasets, result.signals):
            d.replace_signal(signal)
            d.kind = classify(signal)
            d.zlp_aligned.append(options.label)
            d.ops.append(_op({"op": "zlp-align", "options": options.model_dump()}, seq))
        for d in datasets:
            self._remake_after_zlp(d, shift)
        if ll.eels_group is not None:
            self._refresh_group(ll.eels_group)  # linked ones are ordered by their energy offset
        return self.set_zlp_shift(ll, result.shifts)

    def shift_energy(self, ds: Dataset, shift: float, in_place: bool = True, record: bool = True) -> Dataset:
        """ZLP alignment by hand: move the energy axis of the EELS spectrum
        image (or LineScan) ``ds`` by ``shift`` (its units; positive: the
        spectra move up), with what was made from it. Not ``in_place``: a
        shifted copy, a new dataset under ``ds`` (origin "zlp-aligned").
        Returns the dataset shifted. ``record``: add it to ``ops``."""
        import math

        from .processing.zlp import round_energy

        if ds.kind is not DatasetKind.SPECTRUM_IMAGE or technique_of(ds.loaded_signal) != "EELS":
            raise ValueError(f"{ds.title} is not an EELS spectrum image")
        if ds.insitu is not None:
            raise ValueError(f"{ds.title} is a frame of an in-situ series: the next frame would undo the shift")
        if not math.isfinite(shift) or shift == 0:
            raise ValueError("Enter a shift other than 0")
        label = f"shifted {round_energy(shift):+g} {ds.signal.axes_manager.signal_axes[0].units or ''}".strip()
        if not in_place:
            ds.materialise()
            target = self.copy_as(ds, "zlp-aligned", f"{ds.title} (shifted)")
        else:
            target = ds
        target.materialise()
        signal = target.signal
        signal.axes_manager.signal_axes[0].offset += shift
        target.replace_signal(signal)
        target.zlp_aligned.append(label)
        if record:
            target.ops.append(_op({"op": "energy-shift", "shift": shift}))
        if in_place:
            self._remake_after_zlp(target, shift)
        return target

    # ---------- PCA (M19a) ----------

    @staticmethod
    def can_decompose(ds: Dataset) -> bool:
        """An EELS or EDS spectrum image (or line scan) to decompose."""
        from .processing.technique import technique_of

        return ds.kind is DatasetKind.SPECTRUM_IMAGE and ds.insitu is None and technique_of(ds.signal) in ("EELS", "EDS")

    def pca_channels(self, ds: Dataset, lo: float | None, hi: float | None) -> tuple[int, int]:
        """The channels [c0, c1) of the energy window lo–hi of ``ds`` (the
        whole axis where not given). ValueError for fewer than 2 channels."""
        return self.energy_channels(ds, lo, hi)

    def energy_channels(self, ds: Dataset, lo: float | None, hi: float | None) -> tuple[int, int]:
        """The channels [c0, c1) of the energy window lo–hi of ``ds`` (the
        whole axis where not given). ValueError for fewer than 2 channels."""
        from .processing.background import EnergyAxis

        axis = EnergyAxis.of(ds.signal)
        c0 = 0 if lo is None else int(round((lo - axis.offset) / axis.scale))
        c1 = axis.size if hi is None else int(round((hi - axis.offset) / axis.scale)) + 1
        c0, c1 = max(0, min(c0, axis.size)), max(0, min(c1, axis.size))
        if c1 - c0 < 2:
            raise ValueError("The energy window must hold at least 2 channels")
        return c0, c1

    def make_pca(
        self, ds: Dataset, lo: float | None = None, hi: float | None = None, components: int = 32,
        poisson: bool = True, report=None, algorithm: str = "SVD", normalise: dict | None = None,
    ) -> Dataset:
        """Decompose the spectrum image ``ds`` over the energy window lo–hi
        with HyperSpy's ``decomposition`` (``algorithm``, one of
        ``DECOMPOSITIONS``; ``normalize_poissonian_noise`` if ``poisson``): a
        stack of the components' maps (loadings) under it, titled by the
        algorithm, with their spectra (factors) under that. Made again in place
        if ``ds`` was decomposed with the same algorithm before. Returns the
        stack."""
        import hyperspy.api as hs

        from .processing.background import EnergyAxis

        if not self.can_decompose(ds):
            raise ValueError(f"{ds.title} is not an EELS or EDS spectrum image")
        if algorithm not in DECOMPOSITIONS:
            raise ValueError(f"Unknown decomposition algorithm {algorithm!r}")
        name, centred = DECOMPOSITIONS[algorithm]
        # scikit-learn's centre the data: the mean is put back when denoising,
        # which can't be done after Poisson weighting. Normalised spectra are
        # not counts: no Poisson weighting either.
        poisson = bool(poisson) and not centred and not normalise
        c0, c1 = self.pca_channels(ds, lo, hi)
        ds.materialise()
        if report:
            report(0.05, "Decomposing")
        window = ds.signal.isig[c0:c1].deepcopy()
        window.change_dtype("float32")
        # Each spectrum normalised as on the plot (over its whole energy
        # range), undone when denoising: v' = (v - offset) / scale.
        norm_offset = norm_scale = None
        if normalise:
            norm_offset, norm_scale = spectrum_normalisation(ds.signal, normalise)
            window.data = (window.data - norm_offset[..., None]) / norm_scale[..., None]
        k = max(1, min(int(components), window.axes_manager.navigation_size, c1 - c0))
        extra = {
            "SVD": {"svd_solver": "randomized"},
            # Maximum likelihood PCA needs the noise variance: the counts'.
            "MLPCA": {"var_func": lambda x: np.maximum(x, 1)},
        }.get(algorithm, {})
        window.decomposition(
            normalize_poissonian_noise=poisson, algorithm=algorithm, output_dimension=k, print_info=False, **extra,
        )
        lr = window.learning_results
        h, w = si_cube(ds).shape[:2]
        loadings = np.ascontiguousarray(lr.loadings[:, :k].T.reshape(k, h, w), dtype=np.float32)
        factors = np.ascontiguousarray(lr.factors[:, :k].T, dtype=np.float32)
        # NMF and the online robust ones rank nothing by variance.
        ev = lr.explained_variance_ratio
        explained = [] if ev is None else np.asarray(ev)[:k]
        mean = None if lr.mean is None else np.asarray(lr.mean, np.float32).ravel()
        if mean is not None and mean.size != c1 - c0:
            mean = None
        del window, lr
        if report:
            report(0.95, "Making the components")
        axis = EnergyAxis.of(ds.signal)
        settings = {
            "source_id": ds.id, "window": [axis.offset + axis.scale * c0, axis.offset + axis.scale * (c1 - 1)],
            "channels": [c0, c1], "poisson": bool(poisson), "components": k,
            "explained": [float(v) for v in explained], "algorithm": algorithm, "name": name,
            "normalise": dict(normalise) if normalise else None,
        }
        comp_axis = {"name": "Component", "size": k, "offset": 1, "scale": 1, "units": "", "navigate": True}
        nav = [ax.get_axis_dictionary() for ax in ds.signal.axes_manager.navigation_axes[::-1]]  # array order
        for d in nav:
            d["navigate"] = False
        if ds.is_line_scan:
            nav = [{"name": "y", "size": 1, "offset": 0, "scale": 1, "units": nav[0].get("units", ""), "navigate": False}, *nav]
        maps = hs.signals.Signal2D(loadings, axes=[comp_axis, *nav])  # (k, 1, w) for a line scan
        maps.metadata.General.title = name
        energy = ds.signal.axes_manager.signal_axes[0].get_axis_dictionary()
        energy.update(offset=axis.offset + axis.scale * c0, size=c1 - c0, navigate=False)
        spectra = hs.signals.Signal1D(factors, axes=[comp_axis, energy])
        spectra.metadata.General.title = f"{name} factors"
        if mean is not None:
            spectra.metadata.set_item("Decomposition.mean", mean)
        if norm_offset is not None:
            spectra.metadata.set_item("Decomposition.norm_offset", norm_offset.astype(np.float32))
            spectra.metadata.set_item("Decomposition.norm_scale", norm_scale.astype(np.float32))

        with self._lock:
            earlier = {
                d.origin: d for d in self.datasets.values()
                if d.origin in ("pca", "pca-factors") and d.pca and d.pca.get("source_id") == ds.id
                and d.pca.get("algorithm", "SVD") == algorithm
            }
        made = {}
        for origin, signal, parent in (("pca", maps, ds.id), ("pca-factors", spectra, None)):
            parent = parent or made["pca"].id
            old = earlier.get(origin)
            if old is not None:
                old.replace_signal(signal)
                old.pca = dict(settings)
                made[origin] = old
                continue
            new = Dataset(
                id=_new_id(), file_id=ds.file_id, signal=signal, kind=classify(signal), origin=origin,
                parent_id=parent, pca=dict(settings),
            )
            with self._lock:
                self.datasets[new.id] = new
                ids = self.files[ds.file_id].dataset_ids
                ids.insert(ids.index(parent) + 1, new.id)
            made[origin] = new
        return made["pca"]

    def pca_factors(self, pca: Dataset) -> Dataset:
        """The "PCA factors" under a PCA stack."""
        if pca.origin != "pca" or not pca.pca:
            raise ValueError(f"{pca.title} is not a PCA")
        for d in self.datasets.values():
            if d.origin == "pca-factors" and d.parent_id == pca.id:
                return d
        raise ValueError(f"{pca.title} has lost its PCA factors")

    def denoise_pca(self, pca: Dataset, n: int) -> Dataset:
        """The spectrum image the PCA ``pca`` was made from, rebuilt from its
        first ``n`` components over its energy window (HyperSpy's
        ``get_decomposition_model`` of the stored loadings and factors): a new
        spectrum image under the source (or the one made with the same ``n``,
        remade)."""
        from hyperspy.learn import LearningResults

        factors = self.pca_factors(pca)
        source = self.get_dataset(pca.pca["source_id"])
        k = int(pca.pca["components"])
        n = max(1, min(int(n), k))
        c0, c1 = pca.pca["channels"]
        source.materialise()
        window = source.signal.isig[c0:c1]
        loadings = np.asarray(pca.signal.data, np.float32)
        if loadings.reshape(k, -1).shape[1] != window.axes_manager.navigation_size or factors.signal.data.shape[1] != c1 - c0:
            raise ValueError(f"{source.title} has changed since it was decomposed: decompose it again")
        window.learning_results.loadings = loadings.reshape(k, -1).T
        window.learning_results.factors = np.asarray(factors.signal.data, np.float32).T
        signal = window.get_decomposition_model(n)
        signal.change_dtype("float32")
        # The mean taken out by scikit-learn's algorithms, put back (HyperSpy
        # can't: it expects one per pixel).
        mean = factors.signal.metadata.get_item("Decomposition.mean")
        if mean is not None:
            signal.data += np.asarray(mean, np.float32)
        # Decomposed normalised: back to the spectra's own scale.
        offset = factors.signal.metadata.get_item("Decomposition.norm_offset")
        scale = factors.signal.metadata.get_item("Decomposition.norm_scale")
        if offset is not None and scale is not None:
            signal.data = signal.data * np.asarray(scale, np.float32)[..., None] + np.asarray(offset, np.float32)[..., None]
        signal.learning_results = LearningResults()  # the PCA keeps them, not the denoised SI
        title = f"{source.title} ({pca.pca.get('name', 'PCA')}, {n})"
        settings = {**pca.pca, "n": n}
        with self._lock:
            earlier = next((
                d for d in self.datasets.values()
                if d.origin == "pca-denoised" and d.pca and d.pca.get("source_id") == source.id and d.pca.get("n") == n
                and d.pca.get("algorithm", "SVD") == pca.pca.get("algorithm", "SVD")
            ), None)
        if earlier is not None:
            signal.metadata.General.title = title
            earlier.replace_signal(signal)
            earlier.pca = settings
            return earlier
        new = self.copy_as(source, "pca-denoised", title, signal=signal)
        new.pca = settings
        return new

    def _remake_after_zlp(self, d: Dataset, shift: float) -> None:
        """Recompute what was made from ``d`` after its data was aligned, with
        energies ``shift`` further along the axis than before."""
        from .processing.background import BackgroundOptions
        from .processing.zlp import round_energy

        self._drop_fits(d)  # made from the old data: fit again to update
        if d.insitu is None:
            # What was made from it is out of date until the change is
            # propagated; its energies then move with the axis.
            for c in self._made_children().get(d.id, []):
                c.made_from["shift"] = round_energy(c.made_from.get("shift", 0.0) + shift)
            return
        for m in self.computed_maps(d):
            new_map = self._make_map(d, m.element)
            if new_map is None:
                self._remove(m)
            else:
                m.replace_signal(new_map)
        for m in self.window_maps(d):
            try:
                self.set_window_map(m, round_energy(m.window["lo"] + shift), round_energy(m.window["hi"] + shift))
            except ValueError:  # the window left the energy range
                self._remove(m)
        for bg in self.background_sis(d):
            try:
                old = BackgroundOptions(**bg.background)
                moved = {k: [round_energy(v + shift) for v in getattr(old, k)] for k in ("background", "signal")}
                new = BackgroundOptions(**{**old.model_dump(), **moved})
                self.replace_background(bg, new, self.compute_background(d, new))
            except ValueError:  # its windows no longer fit
                self._remove_tree(bg)
        self._remake_thickness(d, shift)

    def set_zlp_shift(self, ll: Dataset, shifts: np.ndarray) -> Dataset:
        """Save ``shifts`` (eV, the shape of the scan) as the ZLP shift of the
        low loss ``ll``: a new dataset under it, or (it has one) that dataset
        with its data replaced: same id, new revision."""
        from .processing.zlp import shift_map_signal

        signal = shift_map_signal(ll.signal, shifts)
        existing = self.zlp_shift_maps(ll)
        for extra in existing[1:]:
            self._remove(extra)
        if existing:
            ds = existing[0]
            if ds.title != "ZLP shift":
                signal.metadata.General.title = ds.title  # a name the user gave is kept
            ds.replace_signal(signal)
            ds.kind = classify(signal)
            return ds
        ds = Dataset(
            id=_new_id(), file_id=ll.file_id, signal=signal, kind=classify(signal),
            origin="zlp-shift", parent_id=ll.id,
        )
        with self._lock:
            self.datasets[ds.id] = ds
            self.files[ll.file_id].dataset_ids.append(ds.id)
        return ds

    def set_elements(self, ds: Dataset, elements: list[str]) -> list[str]:
        """Set an EDS dataset's elements. For a spectrum image, newly added
        elements get a computed map and removed ones lose theirs (maps loaded
        from the file are kept). Returns warnings, e.g. elements without a line
        in the spectrum's range."""
        from .processing.xray import eds_info, set_elements

        old = set(eds_info(ds.signal)["elements"])
        set_elements(ds.signal, elements)
        new = set(elements)
        warnings = []
        if ds.kind is DatasetKind.SPECTRUM_IMAGE and not ds.is_line_scan:
            ds.materialise()
            for element in old - new:
                for m in self.computed_maps(ds, element):
                    self._remove(m)
            for element in sorted(new - old):
                if not self.computed_maps(ds, element) and not self._add_computed_map(ds, element):
                    warnings.append(f"{element}: no X-ray line in the spectrum's energy range, so no map")
        return warnings

    def set_eels_elements(self, ds: Dataset, elements: list[str]) -> None:
        """Set the elements of an EELS spectrum or spectrum image: the ones
        whose edges a model fit gets (see processing/eels_model.py)."""
        from .processing.eels_model import set_elements

        if ds.kind not in (DatasetKind.SPECTRUM, DatasetKind.SPECTRUM_IMAGE) or technique_of(ds.signal) != "EELS":
            raise ValueError(f"{ds.title} is not an EELS spectrum")
        for signal in dict.fromkeys(s for s in (ds.signal, ds.original_signal, ds.aligned_signal) if s is not None):
            set_elements(signal, elements)

    def eels_fit_low_loss(self, ds: Dataset) -> Dataset | None:
        """The low loss an EELS model of ``ds`` is convolved with: its group's
        (for spectra made from another spectrum image, that one's), on the
        same scan; None without one, or for the low loss itself."""
        ll = self.deconvolution_low_loss(ds)
        if ll is None or ll is ds:
            return None
        ll.materialise()
        same = tuple(ll.signal.axes_manager.navigation_shape) == tuple(ds.signal.axes_manager.navigation_shape)
        return ll if same else None

    def _curve_fit_maps(self, si: Dataset) -> list[Dataset]:
        """The results of ``si``'s curve fit of every pixel: its model (with
        the maps under it)."""
        return [
            d for d in self.siblings_in_file(si.file_id)
            if d.parent_id == si.id and d.origin in ("curve-model", "curve-fit")
        ]

    def _drop_fits(self, si: Dataset) -> bool:
        """Remove the results of fitting every pixel of ``si`` (made from data
        that has changed). Returns whether there were any."""
        old = [*self._fit_maps(si), *self._curve_fit_maps(si)]
        for d in old:
            if d.id in self.datasets:
                self._remove_tree(d)
        return bool(old)

    def set_curve_model(self, si: Dataset, model, spec: dict, maps: dict[str, np.ndarray]) -> Dataset:
        """Replace ``si``'s curve model: ``model`` (the fitted model at every
        pixel, a spectrum image) under ``si``, with ``maps`` (title → data:
        the reduced χ² and each parameter's) under it. ``spec``: the model per
        pixel. Returns the model's dataset."""
        from .processing.element_maps import scan_image

        for d in self._curve_fit_maps(si):
            if d.id in self.datasets:
                self._remove_tree(d)
        model.metadata.General.title = "Curve model"
        made = Dataset(
            id=_new_id(), file_id=si.file_id, signal=model, kind=DatasetKind.SPECTRUM_IMAGE,
            origin="curve-model", parent_id=si.id, curve_model={"source_id": si.id, "model": spec},
        )
        items = list(maps.items())
        chi, params = items[-1], items[:-1]
        children = [
            Dataset(
                id=_new_id(), file_id=si.file_id, signal=scan_image(si.signal, data, title), kind=DatasetKind.IMAGE,
                origin="curve-fit", parent_id=made.id,
            )
            for title, data in [chi, *params]
        ]
        with self._lock:
            for d in [made, *children]:
                self.datasets[d.id] = d
                self.files[si.file_id].dataset_ids.append(d.id)
        return made

    def curve_model_maps(self, model: Dataset) -> dict[str, np.ndarray]:
        """A curve model's maps by title."""
        return {
            d.title: np.asarray(d.signal.data)
            for d in self.siblings_in_file(model.file_id)
            if d.parent_id == model.id and d.origin == "curve-fit"
        }

    def _fit_maps(self, si: Dataset) -> list[Dataset]:
        return [d for d in self.siblings_in_file(si.file_id) if d.parent_id == si.id and d.origin == "fitted"]

    def set_fit_maps(self, si: Dataset, maps: list[tuple[str, dict[str, tuple[str, np.ndarray]]]]) -> None:
        """Replace ``si``'s per-pixel fit results with ``maps``: one per
        element, (element, {quantity: (title, data)}) with "counts" first. The
        quantity shown stays the one the old maps showed, where a map has it."""
        from .processing.element_maps import scan_image

        old = self._fit_maps(si)
        shown = "at%" if any(d.quantity == "at%" for d in old) else "counts"
        for d in old:
            self._remove(d)
        for element, by_quantity in maps:
            quantities = {q: scan_image(si.signal, data, title) for q, (title, data) in by_quantity.items()}
            quantity = shown if shown in quantities else "counts"
            ds = Dataset(
                id=_new_id(), file_id=si.file_id, signal=quantities[quantity], kind=DatasetKind.IMAGE,
                is_element_map=True, origin="fitted", element=element, parent_id=si.id,
                quantities=quantities, quantity=quantity,
            )
            with self._lock:
                self.datasets[ds.id] = ds
                self.files[si.file_id].dataset_ids.append(ds.id)

    def set_fit_quantity(self, si: Dataset, quantity: str) -> None:
        """Show ``quantity`` on every map of ``si``'s per-pixel fit that has it
        (a new revision, so contrast is redone). ValueError if none has it."""
        maps = [d for d in self._fit_maps(si) if quantity in d.quantities]
        if not maps:
            raise ValueError(f"{si.title} has no fitted maps in {quantity}")
        for d in maps:
            if d.quantity != quantity:
                d.quantity = quantity
                d.replace_signal(d.quantities[quantity])

    def set_map_options(self, si: Dataset, options: dict) -> None:
        """Change how ``si``'s element maps are computed and recompute them."""
        from .processing.element_maps import MapOptions

        si.map_options = MapOptions(**options).model_dump()
        si.materialise()
        for m in self.computed_maps(si):
            signal = self._make_map(si, m.element)
            if signal is not None:
                m.replace_signal(signal)
