"""In-memory registry of open files and the datasets (signals) they contain."""

from __future__ import annotations

import itertools
import json
import threading
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np

from .io import load_file, release
from .io.dm_experiment import is_survey, survey_regions
from .insitu_series import InsituSeries
from .io.insitu import insitu_summary, is_insitu_series
from .processing.technique import apply_technique, detect_technique, technique_of


class DatasetKind(str, Enum):
    IMAGE = "image"
    STACK = "stack"
    SPECTRUM = "spectrum"
    SPECTRUM_IMAGE = "spectrum_image"
    # A diffraction pattern at every scan position (two scan, two pattern axes).
    DIFFRACTION4D = "4dstem"
    OTHER = "other"
    # A plugin's tree item that isn't data (a structure): ``signal`` is a
    # 1×1 placeholder, and ``Dataset.plugin`` says what it is.
    ITEM = "item"


class NotAvailable(ValueError):
    """The operation isn't available for this dataset (yet)."""


def classify(signal) -> DatasetKind:
    from .processing.structure import is_structure

    if is_structure(signal):
        return DatasetKind.OTHER
    am = signal.axes_manager
    nav, sig = am.navigation_dimension, am.signal_dimension
    if sig == 2 and nav == 0:
        return DatasetKind.IMAGE
    if sig == 2 and nav == 1:
        return DatasetKind.STACK
    if sig == 1 and nav == 0:
        return DatasetKind.SPECTRUM
    # A line scan (one navigation axis) is a spectrum image of a single row.
    if sig == 1 and nav in (1, 2):
        return DatasetKind.SPECTRUM_IMAGE
    if sig == 2 and nav == 2:
        return DatasetKind.DIFFRACTION4D
    return DatasetKind.OTHER


def _is_element_map(signal, kind: DatasetKind) -> bool:
    """Velox element maps are images titled with an element symbol."""
    if kind is not DatasetKind.IMAGE:
        return False
    from exspy.material import elements

    return signal.metadata.General.get_item("title", "") in elements.keys()


# Stack axes that run through the sample thickness (see ``Dataset.is_depth_stack``).
DEPTH_AXIS_NAMES = ("depth", "z")


def is_ptycho(signal, kind: DatasetKind) -> bool:
    """A stack of slices through the sample thickness (e.g. a multislice
    ptychography reconstruction): an ImageJ z-stack, whose stack axis the
    reader names "depth"."""
    if kind is not DatasetKind.STACK:
        return False
    (axis,) = signal.axes_manager.navigation_axes
    return axis.name == "depth"


# Spectrum images up to this size are loaded into RAM when their file opens
# (raw maps are computed from them straight away); larger ones stay lazy.
SI_IN_MEMORY_LIMIT = 4 << 30
# 4D-STEM data up to this size is loaded into RAM when its file opens (every
# view of it reads the whole cube); larger data stays lazy.
DIFFRACTION4D_IN_MEMORY_LIMIT = 4 << 30

# What a map made by fitting every pixel can show: the fitted intensity, and
# the at% composition made from the maps of the fit.
FIT_QUANTITIES = ("counts", "at%")


class NotRebinnable(ValueError):
    """Rebinning was asked of a dataset that isn't a (2D) spectrum image."""


# Order of the operations recorded on datasets, across datasets: a saved
# project replays them in this order (see ``Dataset.ops``).
_OP_SEQ = itertools.count(1)


def _op(record: dict, seq: int | None = None) -> dict:
    """``record`` with its place in the order of operations."""
    return {**record, "seq": next(_OP_SEQ) if seq is None else seq}


def _rebin_in_place(dataset: Dataset, scale: list[int]) -> None:
    """HyperSpy rebin of ``dataset`` by ``scale`` (natural axis order),
    replacing its loaded data and recording what was binned."""
    if all(f == 1 for f in scale):
        return
    signal = dataset.signal.rebin(scale=scale)
    # Integer sums come back as uint64: keep uint32 when the counts fit.
    if signal.data.dtype == np.uint64 and not getattr(signal, "_lazy", False) and signal.data.max() < 2**32:
        signal.change_dtype("uint32")
    natural = dataset.signal.axes_manager._get_axes_in_natural_order()
    # e.g. "x×2, y×2": the binned axes, by name.
    label = ", ".join(
        f"{_defined(ax.name) or f'axis {i}'}×{f}" for i, (ax, f) in enumerate(zip(natural, scale)) if f > 1
    )
    dataset.replace_signal(signal)  # frees the unbinned data
    dataset.kind = classify(signal)
    dataset.rebinned.append(label)
    dataset.ops.append(_op({"op": "rebin", "scale": [int(f) for f in scale]}))


def _new_id() -> str:
    return uuid.uuid4().hex[:10]


def _defined(value) -> str:
    """Axis names/units are traits ``Undefined`` (or the string "None") when unset."""
    return value if isinstance(value, str) and value != "None" else ""


def _set_microscope(signal, params: dict) -> None:
    """exSpy's ``set_microscope_parameters`` (or the same metadata keys for a
    signal that isn't an EELS spectrum yet)."""
    if hasattr(signal, "set_microscope_parameters"):
        signal.set_microscope_parameters(**params)
        return
    paths = {
        "beam_energy": "Acquisition_instrument.TEM.beam_energy",
        "convergence_angle": "Acquisition_instrument.TEM.convergence_angle",
        "collection_angle": "Acquisition_instrument.TEM.Detector.EELS.collection_angle",
    }
    for k, v in params.items():
        signal.metadata.set_item(paths[k], v)


def si_cube(ds: "Dataset"):
    """A spectrum image's data as (height, width, channels). A line scan has
    one row: (1, positions, channels). A view of the loaded data, not a copy."""
    data = ds.signal.data
    return data[np.newaxis] if ds.is_line_scan else data


@dataclass
class Dataset:
    id: str
    file_id: str
    signal: object
    kind: DatasetKind
    is_element_map: bool = False
    # "file" (loaded), "computed" (an element map made from a spectrum image),
    # "fitted" (per-pixel fits), "window" (an energy-window map),
    # "background" (EELS spectra with the background removed), "background-r"
    # (the power-law exponent map of one), "thickness" (the thickness of an
    # EELS low loss: a map, or a profile for a line scan), "zlp-shift" (the
    # energy shift zero-loss alignment applied at every pixel of a low loss)
    # "deconvolved" (EELS spectra with plural scattering removed),
    # "line-scan" (spectra along a line of a spectrum image), "aligned-sum"
    # (the frames of an in-situ series registered and summed), or the result
    # of an operation run as a new dataset: "rebinned", "zlp-aligned" (with
    # its linked ones) or "aligned" (a stack's frames registered).
    origin: str = "file"
    # Element symbol of an element map (Velox maps: their title).
    element: str | None = None
    # Spectrum image a computed map was made from.
    parent_id: str | None = None
    # Window maps: the energy window {lo, hi, units} they sum (lo <= hi).
    window: dict | None = None
    # Background-removed EELS spectra ("background"): the options they were made
    # with (see processing/background.py), kept to re-run them.
    background: dict | None = None
    # Thickness of a low loss ("thickness"): the options it was made with (see
    # processing/thickness.py) and the energy units of the threshold.
    thickness: dict | None = None
    # Deconvolved EELS spectra ("deconvolved"): the options they were made
    # with (see processing/deconvolution.py) and the low loss used.
    deconvolution: dict | None = None
    # Fitted maps: the image of each quantity it has (see FIT_QUANTITIES) and
    # the one shown (``signal`` is that image).
    quantities: dict[str, object] = field(default_factory=dict, repr=False)
    quantity: str | None = None
    # EELS spectrum images: the fit of every pixel (see
    # processing/eels_model.PixelFits) and the data it was made from
    # (``data_version``); shown at the cursor while that is current.
    pixel_fits: object | None = field(default=None, repr=False)
    pixel_fits_version: tuple = ()
    # Curve fitting of every pixel (processing/curve_fit.PixelFits), likewise.
    curve_fits: object | None = field(default=None, repr=False)
    curve_fits_version: tuple = ()
    # A plugin's result: {"id": plugin id, "settings": {...}}; saved with projects.
    # ``run``, while it is unfinished: {"state": queued | running | interrupted, …}.
    plugin: dict | None = None
    # Bumped whenever the data is recomputed, so clients refresh caches.
    revision: int = 0
    # Bumped when the data is replaced by other data of the same kind (the next
    # frame of an in-situ series): clients refetch but keep their display
    # settings (contrast, zoom, cursor), unlike after a new revision.
    data_rev: int = 0
    # A plugin's large result kept in a file of its project's folder
    # ({"file": path relative to the folder, "revision", "data_rev"}): saved
    # analyses link to it instead of storing the data, while the data is still
    # what was loaded from it (the same revision and data_rev).
    backing: dict | None = None
    # In-situ series: the series this dataset is a view of. The dataset holds
    # one frame (or a reduction of a frame range) as an ordinary 2D spectrum
    # image (see insitu_series.py).
    insitu: InsituSeries | None = field(default=None, repr=False)
    # Background-removed spectra made from an in-situ frame: which one ("frame 37").
    source_frame: str | None = None
    # Spectrum images: how their computed element maps are made.
    map_options: dict = field(default_factory=dict)
    # Rebinning applied to the loaded data, e.g. ["x×2, y×2"] (oldest first).
    rebinned: list[str] = field(default_factory=list)
    # Zero-loss alignment applied to the loaded data, e.g. ["sub-pixel, cropped"]
    # (oldest first).
    zlp_aligned: list[str] = field(default_factory=list)
    # The operations that changed the loaded data, oldest first, as records
    # ({"op": "rebin", "scale": [...]}, {"op": "zlp-align", "options": {...}},
    # {"op": "align", ...}): what a saved project replays on the raw data.
    # ``rebinned`` / ``zlp_aligned`` are their labels.
    ops: list[dict] = field(default_factory=list)
    # A copy made by an operation run as a new dataset: how many of its
    # source's ``ops`` the source had then (its own ``ops`` follow).
    copied_at: int | None = None
    # Made from another dataset (see ``propagation``): its source then, {"id",
    # "rev" (the source's revision), "size" (its bytes), "grid" (each axis'
    # size and scale), "shift" (eV the source's energy axis moved since)}.
    # Out of date when the source's revision is another (``Session.is_stale``).
    made_from: dict | None = None
    # Its last redo: {"seconds", "size" (its source's bytes then)}.
    timing: dict | None = None
    # Called after its data is replaced (set by the session, see ``_Datasets``).
    on_replace: object | None = field(default=None, repr=False, compare=False)
    # Non-destructive filters applied when the data is read (see
    # processing/filters.py); filter_rev is bumped whenever they change.
    filters: dict = field(default_factory=dict)
    filter_rev: int = 0
    # Stacks: an applied drift correction (see Session.apply_alignment). While
    # it is shown, ``signal`` is the aligned stack and ``loaded_signal`` the
    # stack as loaded; ``alignment`` says how it was made.
    alignment: dict | None = None
    # Spectra: where the technique (EDS or EELS) came from, see
    # processing/technique.py; None when unknown.
    technique_source: str | None = None
    # EELS spectrum images: "low_loss" or "core_loss" and where that came from
    # ("metadata", "user" or "default", see processing/eels.py); the link group
    # (see Session.eels_groups) and, mirroring it, the others' ids (low loss
    # first, then core losses by energy offset).
    eels_role: str | None = None
    eels_role_source: str | None = None
    eels_group: str | None = None
    eels_linked: list[str] = field(default_factory=list)
    aligned_signal: object | None = field(default=None, repr=False)
    original_signal: object | None = field(default=None, repr=False)
    # A dataset made from another (e.g. a stack's aligned average).
    derived_from: str | None = None
    # A name the user gave (see ``rename``): kept when the data is recomputed.
    custom_title: str | None = None
    # The survey image of a spectrum imaging run: {"regions": the rectangles
    # GMS drew on it (see io/dm_experiment.py)}.
    survey: dict | None = None
    # A ptychography reconstruction's slices (see ``is_ptycho``; any depth
    # stack gets the cross-section and 3D view: ``is_depth_stack``).
    ptycho: bool = False
    # DPC images ("dpc"): how they were made: {"inputs": {"A": id, ...},
    # "normalise", "theta" (degrees), "mirror", "output": "x" |
    # "y" | "idpc"}.
    dpc: dict | None = None
    # PCA (M19a): "pca" (the components' maps, a stack), "pca-factors" (their
    # spectra) and "pca-denoised" (an SI rebuilt from the first n): {"source_id",
    # "window": [lo, hi] (energies), "channels": [c0, c1), "poisson",
    # "components", "explained": [...], and "n" for a denoised SI}.
    pca: dict | None = None
    # A curve model of every pixel (origin "curve-model", M21c): the fitted
    # model as a spectrum image, its maps under it. {"source_id", "model": the
    # model per pixel (processing/curve_fit.ModelSpec, dumped)}.
    curve_model: dict | None = None
    # Atomic-resolution maps (kemstem, M22; origin "atomic"): {"output"
    # (amplitude, grating, phase, strain-par, strain-perp, exx, eyy, exy,
    # oxy), "peaks": the FFT peaks' numbers, "freqs": their frequencies
    # (cycles/px), "sigma", "phase", "lock_sigma", "edge", "mask_threshold",
    # "coarsening" (image px)}.
    atomic: dict | None = None
    # A mask made from an image (origin "mask", processing/masks.py): 0/1
    # data; {"source_id", the MaskOptions it was made with, "fraction" of
    # the pixels in it}.
    mask: dict | None = None
    # A virtual image of 4D-STEM data (origin "virtual", processing/fourd.py):
    # {"source_id", "detector" (Detector fields, pattern pixels), "response"}.
    virtual: dict | None = None
    # Bragg disks found in 4D-STEM data (processing/disks.py): on the "Bragg
    # vectors" table (origin "disks": one row per disk, VECTOR_FIELDS) and its
    # "Bragg vector map" image (origin "bragg-map"): {"source_id", "options"
    # (DiskOptions), "template" ({"kind", "cx", "cy", "r"} pattern px),
    # "count", "positions" (scan positions)}.
    disks: dict | None = None
    # The direct beam found in 4D-STEM data (processing/centring.py): on its
    # "Beam shift x" / "Beam shift y" images (origin "beam-shift": pyxem's
    # shifts that centre each pattern, px): {"source_id", "axis" ("x"/"y"),
    # "options" (BeamOptions), "range" (each shift's min, max)}.
    beam: dict | None = None
    # 4D-STEM patterns calibrated (processing/calibration.py): {"scale" (per
    # px), "units", "ring" (the ellipse fitted: cx, cy, a, b, angle, rms,
    # radius, ellipticity; pattern px) or None, "affine" (pyxem's, making the
    # ring circular) or None, "how" ({"standard", "hkl", "d"} / {"camera_length",
    # "pixel", "kv"} / {"entered"})}. The pattern axes carry the scale, and 0
    # at the ring's centre when there is one; the data isn't resampled.
    calibration: dict | None = None
    # Each scan position's origin ("Origin x / y", "Origin x / y (fit)" of
    # 4D-STEM data; origin "origin-map", pattern px): {"axis", "kind"
    # ("measured" / "fitted"), "source_id"}.
    origin_map: dict | None = None
    # Strain from 4D-STEM Bragg vectors (processing/strain.py), on its results
    # (origin "strain-fit": the "Lattice fit" stack and its "Indexed disks" and
    # "Fit residual" maps): {"source_id" (the 4D data), "output" ("lattice",
    # "count", "residual"), "lattice" (O, g1, g2 picked on the Bragg vector
    # map), "options" (FitOptions), "frame" (the calibration applied:
    # "centred", "ellipse", "rotation"), "components" (the stack's frames)}.
    strain: dict | None = None
    # 4D-STEM data: orientation and phase mapping (pyxem), its results.
    orientation: dict | None = None
    # A Structure's templates (origin "templates", under the Structure):
    # {"name" (the phase), "templates" (how many), "options" (TemplateOptions)}.
    templates: dict | None = None
    # Polar patterns (a polar transform, pyxem's PolarDiffraction2D): what it
    # was made from: {"source" (the 4D-STEM data's id; None when made in
    # place), "axes" (the source's pattern axes then: [{scale, offset,
    # units}] for ky, kx), "options" (PolarOptions)}.
    polar: dict | None = None
    # Microscope parameters the user set (EELS: "beam_energy" kV,
    # "convergence_angle" and "collection_angle" mrad), kept over recomputes.
    microscope: dict | None = None
    thumbnails: dict[int, bytes] = field(default_factory=dict, repr=False)
    # Derived arrays (projections, sum spectra, …) keyed by name.
    cache: dict[str, object] = field(default_factory=dict, repr=False)
    _load_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def title(self) -> str:
        return self.custom_title or self.signal.metadata.General.get_item("title", "") or "untitled"

    def rename(self, title: str) -> None:
        """Give the dataset a name of the user's (also written into its
        metadata, so saved files carry it)."""
        title = " ".join(title.split())
        if not title:
            raise ValueError("Enter a name")
        if len(title) > 200:
            raise ValueError("The name is too long")
        self.custom_title = title
        for s in (self.signal, self.original_signal, self.aligned_signal):
            if s is not None:
                s.metadata.General.title = title

    @property
    def data_version(self) -> tuple:
        """Changes whenever the data is recomputed, replaced or filtered."""
        return (self.revision, self.data_rev, self.filter_rev)

    @property
    def current_pixel_fits(self):
        """The fit of every pixel, if made from the data as it is now."""
        return self.pixel_fits if self.pixel_fits_version == self.data_version else None

    @property
    def current_curve_fits(self):
        """The curve fit of every pixel, if made from the data as it is now."""
        return self.curve_fits if self.curve_fits_version == self.data_version else None

    @property
    def filter_spec(self):
        from .processing.filters import Filters

        return Filters(**self.filters)

    @property
    def loaded_signal(self):
        """The data as loaded (a stack's frames before any alignment)."""
        return self.original_signal if self.original_signal is not None else self.signal

    @property
    def structure_info(self) -> dict | None:
        """A crystal structure's (a CIF) formula, space group, cell and sites."""
        from .processing.structure import is_structure, structure_info

        if not is_structure(self.signal):
            return None
        if "structure" not in self.cache:
            self.cache["structure"] = structure_info(self.signal)
        return self.cache["structure"]

    @property
    def lazy(self) -> bool:
        return bool(getattr(self.signal, "_lazy", False))

    @property
    def is_line_scan(self) -> bool:
        """A spectrum image with one navigation axis (data: positions × channels)."""
        return self.kind is DatasetKind.SPECTRUM_IMAGE and self.signal.axes_manager.navigation_dimension == 1

    def materialise(self) -> None:
        """Load the data into RAM (no-op if already in memory)."""
        with self._load_lock:
            if self.insitu is not None:
                self.insitu.load_view(self)  # one frame, never the series
            elif self.lazy:
                self.signal.compute(close_file=False, show_progressbar=False)

    def set_axis_calibration(
        self, index: int, scale: float | None = None, offset: float | None = None,
        units: str | None = None,
    ) -> None:
        """Change the calibration of axis ``index`` (array order, as in ``summary``)."""
        axis = self.signal.axes_manager._axes[index]
        if scale is not None:
            if not scale > 0:
                raise ValueError("Scale must be positive")
            axis.scale = scale
        if offset is not None:
            axis.offset = offset
        if units is not None:
            axis.units = units

    def _keep_eels_elements(self, signal) -> None:
        """Give ``signal`` (about to replace this dataset's) the elements chosen
        for an EELS model fit, when it comes without any (another frame)."""
        from .processing.eels_model import set_elements

        elements = self.signal.metadata.get_item("Sample.elements", None)
        if not elements or technique_of(self.signal) != "EELS" or technique_of(signal) != "EELS":
            return
        if not signal.metadata.get_item("Sample.elements", None):
            set_elements(signal, list(elements))

    def set_microscope(self, **params: float | None) -> None:
        """Set EELS microscope parameters (beam_energy kV, convergence_angle
        and collection_angle mrad; None leaves one as it is) with exSpy's
        ``set_microscope_parameters``, on every version of the data."""
        params = {k: float(v) for k, v in params.items() if v is not None}
        for k, v in params.items():
            if k not in ("beam_energy", "convergence_angle", "collection_angle"):
                raise ValueError(f"Unknown microscope parameter {k}")
            if not (v > 0 and v < 1e4):
                raise ValueError(f"The {k.replace('_', ' ')} must be a positive number")
        self.microscope = {**(self.microscope or {}), **params}
        for s in (self.signal, self.original_signal, self.aligned_signal):
            if s is not None:
                _set_microscope(s, self.microscope)

    def replace_signal(self, signal) -> None:
        """Swap in recomputed data (new revision, caches cleared)."""
        if self.custom_title:
            signal.metadata.General.title = self.custom_title
        if self.microscope:
            _set_microscope(signal, self.microscope)
        self._keep_eels_elements(signal)
        self.signal = signal
        self.revision += 1
        self.pixel_fits = self.curve_fits = None  # made from the old data
        self.thumbnails.clear()
        self.cache = {}  # a new dict: a result still being computed from the old data lands in the old one
        if self.on_replace is not None:
            self.on_replace(self)

    def refresh_data(self, signal) -> None:
        """Swap in other data of the same kind (the next frame): the same
        revision, so clients keep their display settings, but a new ``data_rev``
        so they refetch."""
        if self.custom_title:
            signal.metadata.General.title = self.custom_title
        self._keep_eels_elements(signal)
        self.signal = signal
        self.data_rev += 1
        self.pixel_fits = self.curve_fits = None
        self.thumbnails = {}
        self.cache = {}

    def signal_quantity(self) -> str | None:
        """HyperSpy's ``Signal.quantity`` (what the values are), if set."""
        try:
            q = self.signal.metadata.get_item("Signal.quantity", None)
        except Exception:  # noqa: BLE001 - metadata of any shape
            return None
        return str(q) if q else None

    @property
    def data_type(self) -> str:
        """What the data is taken as: "ptycho", else its kind."""
        return "ptycho" if self.ptycho else self.kind.value

    @property
    def data_types(self) -> list[str]:
        """What the user can say this data is (see ``Session.set_data_type``):
        empty unless it is 3D data that could be more than one thing. A
        spectrum image the file itself says is EDS or EELS is not."""
        s = self.signal
        if self.plugin is not None or self.insitu is not None or self.alignment is not None:
            return []
        if s.metadata.get_item("Insitu.frames") is not None or s.data.dtype.kind not in "biuf":
            return []
        if self.kind is DatasetKind.STACK and (self.origin == "file" or self.copied_at is not None):
            return ["stack", "ptycho", *(["spectrum_image"] if self.origin == "file" else [])]
        if (self.kind is DatasetKind.SPECTRUM_IMAGE and self.origin == "file" and not self.is_line_scan
                and self.technique_source in (None, "user")):
            return ["stack", "ptycho", "spectrum_image"]
        return []

    @property
    def is_depth_stack(self) -> bool:
        """Slices or planes through the sample thickness (a ptychography
        reconstruction, a simulated potential or wave): a stack whose axis is
        named "depth" or "z". Shown with a cross-section and 3D view."""
        if self.ptycho:
            return True
        if self.kind is not DatasetKind.STACK:
            return False
        (axis,) = self.signal.axes_manager.navigation_axes
        return str(axis.name).lower() in DEPTH_AXIS_NAMES

    def summary(self) -> dict:
        from .processing.element_maps import MapOptions
        from .processing.eels import eels_info, microscope_info
        from .processing.eels_model import edges_info
        from .processing.technique import technique_of
        from .processing.xray import eds_info

        s = self.signal
        am = s.axes_manager
        eds = eds_info(s)
        is_spectrum = self.kind in (DatasetKind.SPECTRUM, DatasetKind.SPECTRUM_IMAGE)
        technique = technique_of(s) if is_spectrum else None
        if eds is not None and self.kind is DatasetKind.SPECTRUM_IMAGE:
            eds["map_options"] = MapOptions(**self.map_options).model_dump()
        return {
            "eds": eds,
            "technique": technique,
            "technique_source": self.technique_source if is_spectrum else None,
            "eels": eels_info(self),
            "edges": edges_info(s) if technique == "EELS" else None,
            "microscope": microscope_info(s) if technique == "EELS" else None,
            # Images of a segmented detector: the segments summed (from the
            # acquisition record), e.g. {"name": "DFS", "segments": [0, 4], ...}.
            "detector": _detector_info(self.loaded_signal),
            "origin": self.origin,
            "plugin": self.plugin,
            "element": self.element,
            "pixel_fit": self.current_pixel_fits is not None,
            # The curve fit of every pixel: the model it was made with.
            "curve_pixel_fit": (
                self.current_curve_fits.spec.model_dump() if self.current_curve_fits is not None else None
            ),
            "quantities": list(self.quantities),
            "quantity": self.quantity,
            # What the values are (HyperSpy's Signal.quantity, e.g. "Shift (px)").
            "signal_quantity": self.signal_quantity(),
            "parent_id": self.parent_id,
            "window": None if self.window is None else dict(self.window),
            "background": None if self.background is None else {
                "source_id": self.parent_id,
                **{k: list(v) if isinstance(v, (list, tuple)) else v for k, v in self.background.items()},
                "units": _defined(am.signal_axes[0].units),
            },
            "thickness": None if self.thickness is None else {"source_id": self.parent_id, **self.thickness},
            "deconvolution": None if self.deconvolution is None else {
                "source_id": self.parent_id,
                **self.deconvolution,
                "units": _defined(am.signal_axes[0].units),
            },
            "revision": self.revision,
            "data_rev": self.data_rev,
            # Its source and that source's revision when it was made: out of
            # date when the source's is another.
            "made_from": None if self.made_from is None else {
                "id": self.made_from["id"], "rev": self.made_from["rev"]},
            "source_frame": self.source_frame,
            "rebinned": list(self.rebinned),
            "zlp_aligned": list(self.zlp_aligned),
            "filters": self.filter_spec.model_dump(),
            "filter_rev": self.filter_rev,
            "alignment": None if self.alignment is None else {
                **self.alignment,
                "active": self.aligned_signal is not None and self.signal is self.aligned_signal,
                "loaded_frames": int(self.loaded_signal.axes_manager.navigation_size),
            },
            "derived_from": self.derived_from,
            "survey": self.survey,
            "ptycho": self.ptycho,
            "data_types": self.data_types,
            "depth": self.is_depth_stack,
            "dpc": self.dpc,
            "pca": self.pca,
            "curve_model": self.curve_model,
            "atomic": self.atomic,
            "mask": self.mask,
            "virtual": self.virtual,
            "disks": self.disks,
            "beam": self.beam,
            "calibration": self.calibration,
            "origin_map": self.origin_map,
            "strain": self.strain,
            "orientation": self.orientation,
            "templates": self.templates,
            "polar": self.polar,
            "beam_energy": _beam_energy(s) if self.kind is DatasetKind.DIFFRACTION4D else None,
            "structure": self.structure_info,
            "xray_line": s.metadata.get_item("Sample.xray_line_map.line"),
            "insitu": self.insitu.summary() if self.insitu is not None else insitu_summary(s),
            "id": self.id,
            "file_id": self.file_id,
            "title": self.title,
            "kind": self.kind.value,
            # Complex values: drawn with their phase as the colour, magnitude as the brightness.
            "complex": bool(np.issubdtype(s.data.dtype, np.complexfloating)),
            "line_scan": self.is_line_scan,
            "signal_type": s.metadata.Signal.get_item("signal_type", "") or "",
            "is_element_map": self.is_element_map,
            "navigation_shape": list(am.navigation_shape),
            "signal_shape": list(am.signal_shape),
            "dtype": str(s.data.dtype),
            "nbytes": int(s.data.nbytes),
            "lazy": self.lazy,
            "axes": [
                {
                    "name": _defined(ax.name),
                    "size": int(ax.size),
                    "scale": float(ax.scale),
                    "offset": float(ax.offset),
                    "units": _defined(ax.units),
                    "navigate": bool(ax.navigate),
                }
                for ax in am._axes
            ],
        }


@dataclass
class Experiment:
    """The files of one folder, opened together (``Session.open_folder``)."""

    id: str
    path: Path
    file_ids: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {"id": self.id, "name": self.path.name, "path": str(self.path)}


@dataclass
class FileEntry:
    id: str
    path: Path
    dataset_ids: list[str] = field(default_factory=list)
    # Shown instead of the file name (e.g. an example's title).
    label: str | None = None
    # The experiment (folder) it was opened in.
    experiment_id: str | None = None
    # Opened from a saved analysis without its raw file: its datasets are the
    # data stored in the analysis.
    raw_missing: bool = False
    # Its raw file's fingerprint when the analysis was saved (raw_missing).
    fingerprint: dict | None = None
    # Opened from a copy of the raw file embedded in a saved analysis (``path``
    # is that copy): where the raw file was ({"path", "fingerprint"}).
    saved_ref: dict | None = None
    # A plugin's project ({"id": plugin id, "type": ...}): ``path`` is its
    # folder, there is no raw file, and all its datasets are stored.
    plugin: dict | None = None

    def role(self, session: "Session") -> str | None:
        """What the file is in its experiment: "Survey", "ADF", "EELS LL",
        "EELS HL", "EDS", ... (None if it can't tell)."""
        from .io.dm_experiment import scan_signal_name
        from .processing.eels import is_eels_si

        loaded = [session.datasets[d] for d in self.dataset_ids if session.datasets[d].origin == "file"]
        for d in loaded:
            if d.survey is not None:
                return "Survey"
        for d in loaded:
            if is_eels_si(d):
                if d.eels_role_source == "default" and not d.eels_linked:
                    return "EELS"
                return "EELS LL" if d.eels_role == "low_loss" else "EELS HL"
        for d in loaded:
            if d.kind is DatasetKind.SPECTRUM_IMAGE and technique_of(d.signal):
                return technique_of(d.signal)
        for d in loaded:
            name = scan_signal_name(d.signal)
            if name:
                return name
        return None

    def summary(self, session: "Session") -> dict:
        experiment = session.experiments.get(self.experiment_id) if self.experiment_id else None
        return {
            "id": self.id,
            "path": str(self.path),
            "name": self.label or self.path.name,
            "raw_missing": self.raw_missing,
            "embedded": self.saved_ref is not None,
            "plugin": self.plugin,
            "experiment": experiment.summary() if experiment else None,
            "role": self.role(session) if experiment else None,
            # Each with whether it is out of date (made from data, or a
            # calibration, its source no longer has).
            "datasets": [{**session.datasets[d].summary(), "stale": session.is_stale(session.datasets[d])}
                         for d in self.dataset_ids],
        }


def _beam_energy(signal) -> float | None:
    """The accelerating voltage (kV) the file records, if any."""
    try:
        v = float(signal.metadata.get_item("Acquisition_instrument.TEM.beam_energy"))
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def _detector_info(signal) -> dict | None:
    """The detector segments an image was summed from, if recorded."""
    det = signal.metadata.get_item("Acquisition_instrument.TEM.Detector")
    if det is None or not (det.has_item("segments") or det.has_item("frame_segments")):
        return None
    segments = [int(x) for x in det.get_item("segments", [])]
    polarities = list(det.get_item("segment_polarities", [""] * len(segments)))
    info = {
        "name": str(det.get_item("name", "")),
        "segments": segments,
        "polarities": [str(x) for x in polarities],
        "label": signal.metadata.General.get_item("original_title"),
    }
    # A segment stack (a simulation's): the segments of each frame along its
    # last axis (every other axis is a combination) and their titles.
    if det.has_item("frame_segments"):
        info["frames"] = [[int(s) for s in f] for f in det.frame_segments]
        info["frame_titles"] = [str(t) for t in det.get_item("frame_titles", [])]
    return info


def made_alike(d) -> str:
    """How an image was made, as far as the images of one segmented
    detector's set share it: its origin, parent and a plugin's
    post-processing (without its noise seed). Segment images with the same
    key are one set (linked; one DPC)."""
    post = ((d.plugin or {}).get("settings") or {}).get("post")
    if isinstance(post, dict):
        post = {k: v for k, v in post.items() if k != "seed"}
    return json.dumps([d.origin, d.parent_id, post], sort_keys=True, default=str)


def spectrum_normalisation(signal, norm: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per spectrum (navigation shape) offset and scale normalising it as the
    spectrum plot does: ``mode`` "range" to 0–1 (minimum to maximum), "value"
    divided by its value at ``lo``, "mean" by its mean over ``lo``–``hi``. A
    spectrum whose reference is zero or less (or flat) is left as it is."""
    from .processing.background import EnergyAxis

    data = np.asarray(signal.data, np.float32)
    mode = norm.get("mode", "range")
    with np.errstate(all="ignore"):
        if mode == "range":
            lo, hi = np.nanmin(data, axis=-1), np.nanmax(data, axis=-1)
            ok = hi > lo
            return np.where(ok, lo, 0).astype(np.float32), np.where(ok, hi - lo, 1).astype(np.float32)
        axis = EnergyAxis.of(signal)
        n = data.shape[-1]
        at = lambda e: int(min(n - 1, max(0, round((float(e) - axis.offset) / axis.scale))))  # noqa: E731
        e0 = norm.get("lo")
        if e0 is None:
            raise ValueError("Normalisation needs an energy")
        e1 = e0 if mode == "value" else norm.get("hi", e0)
        c0, c1 = sorted((at(e0), at(e1)))
        ref = np.nanmean(data[..., c0:c1 + 1], axis=-1)
        ok = ref > 0
        return np.zeros(ref.shape, np.float32), np.where(ok, ref, 1).astype(np.float32)


# HyperSpy's decomposition algorithms: their name here, and whether they
# centre the data (scikit-learn's).
DECOMPOSITIONS: dict[str, tuple[str, bool]] = {
    "SVD": ("PCA", False),
    "MLPCA": ("MLPCA", False),
    "sklearn_pca": ("PCA", True),
    "NMF": ("NMF", False),
    "sparse_pca": ("Sparse PCA", True),
    "mini_batch_sparse_pca": ("Sparse PCA", True),
    "RPCA": ("RPCA", False),
    "ORPCA": ("ORPCA", False),
    "ORNMF": ("ORNMF", False),
}


class _Datasets(dict):
    """The session's datasets. One made from another (see
    ``propagation.source_id``) records that source as it is then
    (``made_from``), and again whenever it is recomputed (a rebinned copy
    only when redone from its source: rebinning it in place is not)."""

    def __setitem__(self, key, ds) -> None:
        from . import propagation

        super().__setitem__(key, ds)
        if ds.made_from is None and ds.origin != "file":
            src = self.get(propagation.source_id(ds))
            if src is not None and src is not ds and src.insitu is None:  # of a series: snapshots of a frame
                ds.made_from = propagation.stamp(src)
        ds.on_replace = self._restamp

    def _restamp(self, ds) -> None:
        from . import propagation

        if ds.made_from is None or ds.origin == "rebinned":
            return
        src = self.get(ds.made_from["id"])
        if src is not None:
            ds.made_from = propagation.stamp(src)


# Each technique's processes, in modules of their own (they import the names above).
from .session_spectra import SpectraMixin  # noqa: E402
from .session_fourd import FourDMixin  # noqa: E402
from .session_atomic import AtomicMixin  # noqa: E402
from .session_stacks import StacksMixin  # noqa: E402
from .session_reshape import ReshapeMixin  # noqa: E402


class Session(SpectraMixin, FourDMixin, AtomicMixin, StacksMixin, ReshapeMixin):
    def __init__(self) -> None:
        self.files: dict[str, FileEntry] = {}
        self.datasets: dict[str, Dataset] = _Datasets()
        # Link groups of EELS spectrum images (two or more, at most one low
        # loss): group id -> member dataset ids.
        self.eels_groups: dict[str, list[str]] = {}
        self.experiments: dict[str, Experiment] = {}
        # Deletions that can be undone, oldest first (see ``delete_dataset``).
        self.undoable: dict[str, dict] = {}
        # Datasets that are in an analysis file (saved, or opened from one).
        self.saved: set[str] = set()
        # Templates objects' simulations (diffsims), by id: (made with, simulation).
        self.template_sims: dict[str, tuple[dict, object]] = {}
        # Orientation maps' IPF colours, by (map id, direction).
        self.orientation_cache: dict[tuple[str, str], np.ndarray] = {}
        self._lock = threading.RLock()

    def open_file(self, path: str | Path, experiment_id: str | None = None) -> FileEntry:
        """Open ``path`` (an open file is not opened again). With
        ``experiment_id``, the file joins that experiment and its EELS
        spectrum images are linked with the experiment's."""
        path = Path(path).expanduser().resolve()
        experiment = None
        if experiment_id is not None:
            experiment = self.experiments.get(experiment_id)
            if experiment is None:
                raise KeyError(experiment_id)
        with self._lock:
            entry = next((e for e in self.files.values() if e.path == path), None)
            in_ram = sum(d.signal.data.nbytes for d in self.datasets.values() if not d.lazy)
        if entry is None:
            entry = self.open_signals(path, load_file(path, lazy=True, in_ram=in_ram))
        if experiment is not None and entry.experiment_id != experiment.id:
            with self._lock:
                self._leave_experiment(entry)
                entry.experiment_id = experiment.id
                experiment.file_ids.append(entry.id)
            self._link_experiment(entry, experiment)
        return entry

    # ---------- experiments (the files of one folder) ----------

    def open_folder(self, folder: str | Path) -> tuple[Experiment, list[Path]]:
        """Start an experiment of ``folder`` (the same one again if it is
        open). Returns it and the files to open into it, in order (an in-situ
        spectrum image's image series open with it, so they are left out)."""
        from .io import SUPPORTED_SUFFIXES
        from .io.insitu import insitu_companions

        folder = Path(folder).expanduser().resolve()
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        paths = sorted(
            p for p in folder.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in SUPPORTED_SUFFIXES
        )
        companions = {c for p in paths if p.suffix.lower() == ".dm4" for c in insitu_companions(p)}
        with self._lock:
            experiment = next((x for x in self.experiments.values() if x.path == folder), None)
            if experiment is None:
                experiment = Experiment(id=_new_id(), path=folder)
                self.experiments[experiment.id] = experiment
        return experiment, [p for p in paths if p not in companions]

    def _leave_experiment(self, entry: FileEntry) -> None:
        experiment = self.experiments.get(entry.experiment_id) if entry.experiment_id else None
        entry.experiment_id = None
        if experiment is None:
            return
        experiment.file_ids = [f for f in experiment.file_ids if f != entry.id]
        if not experiment.file_ids:
            self.experiments.pop(experiment.id, None)

    def _link_experiment(self, entry: FileEntry, experiment: Experiment) -> None:
        """Link the EELS spectrum images of ``entry`` with those of the other
        files of its experiment: a dual EELS pair (each names the other), or
        else ones of the same scan (and DM spectrum imaging run when both say)."""
        from .io.dm_experiment import dual_sibling_id, experiment_ids, unique_id
        from .processing.eels import compatible, is_eels_si

        def eels(file_id: str) -> list[Dataset]:
            f = self.files.get(file_id)
            ds = [self.datasets[d] for d in f.dataset_ids] if f else []
            return [d for d in ds if d.origin == "file" and is_eels_si(d)]

        def pairs(a: Dataset, b: Dataset) -> bool:
            if not compatible(a, b):
                return False
            ia, ib = unique_id(a.signal), unique_id(b.signal)
            if ia and ib and (dual_sibling_id(a.signal) == ib or dual_sibling_id(b.signal) == ia):
                return True
            ea, eb = set(experiment_ids(a.signal)), set(experiment_ids(b.signal))
            return not (ea and eb) or bool(ea & eb)

        mine = eels(entry.id)
        others = [d for f in experiment.file_ids if f != entry.id for d in eels(f)]
        for d in mine:
            for o in others:
                if d.eels_group is not None and d.eels_group == o.eels_group:
                    continue
                if pairs(d, o):
                    try:
                        self.set_eels_partner(d, o)
                    except ValueError:
                        pass  # e.g. two low losses: left for the user

    def open_example(self, example_id: str) -> FileEntry:
        """Open one of the bundled example datasets (see ``examples.py``)."""
        from .examples import get_example

        example = get_example(example_id)  # KeyError if unknown
        path = Path(f"example:{example_id}")
        with self._lock:
            for entry in self.files.values():
                if entry.path == path:
                    return entry
        return self.open_signals(path, example.load(), label=example.title)

    def open_signals(self, path: Path, signals: list, label: str | None = None) -> FileEntry:
        """Register loaded signals as one file entry (with raw element maps
        for EDS spectrum images)."""
        entry = FileEntry(id=_new_id(), path=path, label=label)
        datasets = []
        for i, signal in enumerate(signals):
            # e.g. TIFF files carry no title: name them after the file.
            if not signal.metadata.General.get_item("title", ""):
                signal.metadata.General.title = (
                    path.stem if len(signals) == 1 else f"{path.stem} [{i}]"
                )
            # An in-situ series (far too big to load) is shown one frame at a
            # time: its dataset holds the frame, as an ordinary spectrum image.
            series = None
            if is_insitu_series(signal):
                series = InsituSeries(signal)
                signal = series.placeholder()
            kind = classify(signal)
            is_map = _is_element_map(signal, kind)
            technique, source = detect_technique(signal)
            if source in ("dm_tag", "energy_axis"):
                apply_technique(signal, technique)  # exSpy's class follows
            datasets.append(
                Dataset(
                    id=_new_id(),
                    file_id=entry.id,
                    signal=signal,
                    kind=kind,
                    is_element_map=is_map,
                    element=signal.metadata.General.title if is_map else None,
                    technique_source=source,
                    insitu=series,
                    survey={"regions": survey_regions(signal)}
                    if kind is DatasetKind.IMAGE and is_survey(signal) else None,
                    ptycho=is_ptycho(signal, kind),
                )
            )
        for d in datasets:
            if d.kind is DatasetKind.DIFFRACTION4D and d.lazy and d.signal.data.nbytes <= DIFFRACTION4D_IN_MEMORY_LIMIT:
                d.materialise()
        # Element maps stored by Velox are processed (quantified, often
        # filtered). When the file has an EDS spectrum image, raw net-count maps
        # are computed from its spectrum stream instead.
        eds_sis = [
            d for d in datasets
            if d.kind is DatasetKind.SPECTRUM_IMAGE and not d.is_line_scan  # no maps of a line scan
            and technique_of(d.signal) == "EDS"
        ]
        if eds_sis:
            datasets = [d for d in datasets if not d.is_element_map]
        with self._lock:
            self.files[entry.id] = entry
            for ds in datasets:
                self.datasets[ds.id] = ds
                entry.dataset_ids.append(ds.id)
        for si in eds_sis:
            self._compute_initial_maps(si)
        self._set_new_roles(datasets)
        return entry

    def unsaved(self, file_id: str) -> list[str]:
        """Titles of the file's results that closing it would lose: in no saved
        analysis (a plugin keeps its own). Changes to one since aren't noticed."""
        with self._lock:
            made = [self.datasets[i] for i in self.files[file_id].dataset_ids]
            return [d.title for d in made
                    if d.origin != "file" and not d.origin.startswith("plugin:") and d.id not in self.saved]

    def close_file(self, file_id: str) -> None:
        with self._lock:
            entry = self.files.pop(file_id)
            for token in [t for t, u in self.undoable.items() if u["file_id"] == file_id]:
                del self.undoable[token]
            self._leave_experiment(entry)
            for ds_id in entry.dataset_ids:
                ds = self.datasets.get(ds_id)
                if ds is not None:
                    self._leave(ds)
                    if ds.insitu is not None:
                        ds.insitu.close()
                self.datasets.pop(ds_id, None)
                ds = None
            still_open = [s for d in self.datasets.values()
                          for s in (d.signal, d.original_signal, d.aligned_signal) if s is not None]
        release.after_closing(Path(entry.path), still_open)

    def get_dataset(self, dataset_id: str) -> Dataset:
        with self._lock:
            return self.datasets[dataset_id]

    def file_of(self, dataset: Dataset) -> FileEntry:
        return self.files[dataset.file_id]

    def _remove(self, dataset: Dataset) -> None:
        with self._lock:
            self._leave(dataset)
            self.datasets.pop(dataset.id, None)
            ids = self.files[dataset.file_id].dataset_ids
            if dataset.id in ids:
                ids.remove(dataset.id)

    def _remove_tree(self, dataset: Dataset) -> None:
        """Remove ``dataset`` and everything made from it (its maps, and so on)."""
        for child in [d for d in self.siblings(dataset) if d.parent_id == dataset.id]:
            self._remove_tree(child)
        self._remove(dataset)

    # ---------- operations run as a new dataset ----------

    def add_plugin_dataset(
        self, parent: Dataset | None, signal, plugin_id: str, title: str, settings: dict | None = None,
        label: str | None = None, stack: dict | None = None, hidden_processes: list[str] | None = None,
        entry: FileEntry | None = None, colormap: str | None = None, backing: str | None = None,
    ) -> Dataset:
        """A plugin's result as a new dataset under ``parent`` (or, with no
        parent, last in ``entry``), ``origin`` ``plugin:<id>``, with the
        settings it was made with. ``label`` names its object type (its badge);
        it keeps the processes of its data kind, but for ``hidden_processes``.
        ``stack``: what a stack's frames and projections are called ({"frame",
        "frames", "sum", "initial"}). ``colormap``: the one it is first shown in.
        ``backing``: the file (relative to the project's folder) ``signal``
        was loaded from, linked by saved analyses instead of storing the data
        (``Dataset.backing``)."""
        if parent is None and entry is None:
            raise ValueError("A plugin dataset needs a parent or a file")
        signal.metadata.General.title = title
        plugin = {"id": plugin_id, "settings": settings or {}}
        for key, value in (
            ("label", label), ("stack", stack), ("hidden_processes", hidden_processes), ("colormap", colormap),
        ):
            if value:
                plugin[key] = value
        file_id = parent.file_id if parent is not None else entry.id
        ds = Dataset(
            id=_new_id(), file_id=file_id, signal=signal, kind=classify(signal),
            origin=f"plugin:{plugin_id}", parent_id=parent.id if parent is not None else None, plugin=plugin,
        )
        if backing:
            ds.backing = {"file": str(backing), "revision": ds.revision, "data_rev": ds.data_rev}
        with self._lock:
            self.datasets[ds.id] = ds
            ids = self.files[file_id].dataset_ids
            if parent is None:
                ids.append(ds.id)
            else:
                ids.insert(ids.index(parent.id) + 1, ds.id)
        return ds

    def add_plugin_project(self, path: str | Path, plugin_id: str, project_type: str, label: str | None = None) -> FileEntry:
        """An empty top-level entry for a plugin's project in the folder ``path``."""
        entry = FileEntry(
            id=_new_id(), path=Path(path).expanduser().resolve(), label=label,
            plugin={"id": plugin_id, "type": project_type},
        )
        with self._lock:
            self.files[entry.id] = entry
        return entry

    def add_plugin_item(
        self, entry: FileEntry, plugin_id: str, item: str, label: str, title: str,
        settings: dict | None = None, detail: str | None = None, parent: Dataset | None = None,
    ) -> Dataset:
        """A tree item of a plugin that isn't data (``item``, e.g. "structure";
        ``label`` on its badge, ``detail`` beside its title), last in ``entry``
        or under ``parent``."""
        import hyperspy.api as hs

        signal = hs.signals.Signal2D(np.zeros((1, 1), np.float32))
        signal.metadata.General.title = title
        ds = Dataset(
            id=_new_id(), file_id=entry.id, signal=signal, kind=DatasetKind.ITEM, origin=f"plugin:{plugin_id}",
            parent_id=parent.id if parent is not None else None,
            plugin={"id": plugin_id, "item": item, "label": label, "detail": detail, "settings": settings or {}},
        )
        with self._lock:
            self.datasets[ds.id] = ds
            if parent is None:
                entry.dataset_ids.append(ds.id)
            else:
                entry.dataset_ids.insert(entry.dataset_ids.index(parent.id) + 1, ds.id)
        return ds

    def copy_as(self, src: Dataset, origin: str, title: str, signal=None) -> Dataset:
        """A new dataset under ``src`` holding a copy of its loaded data (or
        ``signal``), as the starting point of an operation run as a new dataset
        (``origin``). It keeps ``src``'s calibration, technique, EELS role and
        filters, and stays a Ptycho object while it is still a stack; it is
        not linked to anything."""
        import copy

        if signal is None:
            src.materialise()
            signal = src.loaded_signal.deepcopy()
        signal.metadata.General.title = title
        kind = classify(signal)
        ds = Dataset(
            id=_new_id(), file_id=src.file_id, signal=signal, kind=kind, origin=origin,
            ptycho=src.ptycho and kind is DatasetKind.STACK,
            parent_id=src.id, technique_source=src.technique_source, eels_role=src.eels_role,
            eels_role_source=src.eels_role_source, filters=copy.deepcopy(src.filters),
            map_options=copy.deepcopy(src.map_options), rebinned=list(src.rebinned),
            zlp_aligned=list(src.zlp_aligned), copied_at=len(src.ops),
        )
        with self._lock:
            self.datasets[ds.id] = ds
            ids = self.files[src.file_id].dataset_ids
            ids.insert(ids.index(src.id) + 1, ds.id)
        return ds

    # ---------- propagating a change downstream ----------

    def is_stale(self, ds: Dataset) -> bool:
        """``ds`` was made from data (or a calibration) its source no longer has."""
        from . import propagation

        mf = ds.made_from
        src = self.datasets.get(mf["id"]) if mf else None
        if src is None:
            return False
        if src.revision != mf["rev"]:
            return True
        p = propagation.process_of(ds)
        if p and p.changed is not None and p.changed(ds, src):
            return True
        return bool(p and p.calibrated and propagation.calibration_changed(mf, src))

    def _made_children(self) -> dict[str, list[Dataset]]:
        with self._lock:
            out: dict[str, list[Dataset]] = {}
            for d in self.datasets.values():
                if d.made_from and d.made_from["id"] in self.datasets:
                    out.setdefault(d.made_from["id"], []).append(d)
            return out

    def propagation(self, root: Dataset) -> list[dict]:
        """What propagating ``root``'s change redoes, in order (each after its
        source): its out-of-date datasets and everything made from them.
        Each step: {id, title, process, source, source_title, seconds (an
        estimate), reason (why it can't be redone, else None), params (its
        settings the source's new grid changes: current → new)}."""
        from . import propagation

        children = self._made_children()
        steps, ratio, redone, blocked = [], {}, set(), set()
        queue = [d for d in children.get(root.id, []) if self.is_stale(d)]
        while queue:
            d = queue.pop(0)
            if d.id in redone:
                continue
            redone.add(d.id)
            src = self.datasets[d.made_from["id"]]
            p = propagation.process_of(d)
            # How the source's size changes: now (it isn't redone) or as its own redo's.
            size = d.made_from.get("size") or 0
            r = ratio.get(src.id) or (int(src.signal.data.nbytes) / size if size else 1.0)
            ratio[d.id] = r
            fresh_source = src.id not in redone
            queue += children.get(d.id, [])
            if p is not None and p.follows and not fresh_source:
                continue  # remade with its source
            changes: list = []
            try:
                if p is None:
                    reason = "No automatic redo: make it again"
                else:
                    reason = p.cannot(self, d, src) if fresh_source and p.cannot is not None else None
                    changes = [c.summary() for c in propagation.param_changes(d, self._unchanged_ancestor(d, redone))]
            except Exception as e:  # a record it can't be redone from (older, incomplete)
                reason, changes = f"Can't be redone ({type(e).__name__}): make it again", []
            if src.id in blocked:
                reason, changes = f"{src.title} isn't redone", []
            if reason:
                blocked.add(d.id)
            steps.append({
                "id": d.id, "title": d.title, "process": p.label if p else d.origin,
                "source": src.id, "source_title": src.title,
                "seconds": self._redo_estimate(d, p, size * r),
                "reason": reason,
                "params": changes,
            })
        return steps

    def _unchanged_ancestor(self, d: Dataset, redone: set) -> Dataset:
        """``d``'s source, or (that is redone too) the nearest source up its
        chain that isn't: the grid a redo will be on."""
        src = self.datasets[d.made_from["id"]]
        seen = set()
        while src.id in redone and src.made_from and src.made_from["id"] in self.datasets and src.id not in seen:
            seen.add(src.id)
            src = self.datasets[src.made_from["id"]]
        return src

    @staticmethod
    def _redo_estimate(d: Dataset, p, source_bytes: float) -> float:
        t = d.timing
        if t and t.get("size"):
            return t["seconds"] * source_bytes / t["size"]
        return (p.rate if p else 0.0) * source_bytes / 1e6

    def propagate(self, root: Dataset, params: dict | None = None, report=lambda f, m: None,
                  skip: list[str] | None = None) -> dict:
        """Redo what ``propagation(root)`` lists, in order, each with the new
        settings its source's grid suggests and ``params`` ({dataset id:
        {name: value}}) instead where given. One already remade by its
        source's redo is left; one that fails is left out of date with what
        was made from it. ``skip``: datasets not redone, with what is made
        from them (left out of date, to propagate later). ``report(fraction,
        message)`` before each (it may raise to cancel). Returns {done,
        failed [{id, title, reason}]}."""
        import time

        from . import propagation

        params = params or {}
        steps = self.propagation(root)
        suggested = {s["id"]: {c["name"]: c["new"] for c in s["params"]} for s in steps}
        done, failed, left, held, skip = [], [], set(), set(), set(skip or [])
        for k, step in enumerate(steps):
            d = self.datasets.get(step["id"])
            if d is None or d.made_from is None or not self.is_stale(d):
                continue  # gone, or remade with its source
            if d.id in skip or d.made_from["id"] in held:
                held.add(d.id)  # skipped, or below one: left out of date
                continue
            p = propagation.process_of(d)
            if d.made_from["id"] in left or p is None or step["reason"]:
                left.add(d.id)
                if p is None or step["reason"]:
                    failed.append({"id": d.id, "title": d.title, "reason": step["reason"]})
                continue
            report(k / len(steps), f"{step['process']}: {d.title}")
            src = self.datasets[d.made_from["id"]]
            values = {**suggested.get(d.id, {}), **params.get(d.id, {})}
            t0 = time.perf_counter()
            try:
                p.redo(self, d, values)
            except Exception as e:  # noqa: BLE001  one step failing leaves the others to be redone
                from .jobs import Cancelled

                if isinstance(e, Cancelled):
                    raise
                reason = str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}"
                failed.append({"id": d.id, "title": d.title, "reason": reason})
                left.add(d.id)
                continue
            d.made_from = propagation.stamp(src)
            d.timing = {"seconds": time.perf_counter() - t0, "size": int(src.signal.data.nbytes)}
            done.append(d.id)
        return {"done": done, "failed": failed}

    def settle_opened(self) -> None:
        """After an analysis is opened: what was saved out of date is again
        (``made_from`` saved with "stale" instead of a revision). One saved
        without its source as it is now known (saved before its process said
        which, or its source opened after it) records it now."""
        from . import propagation

        for d in list(self.datasets.values()):
            if d.origin != "file":
                src = self.datasets.get(propagation.source_id(d))
                if src is not None and src is not d and src.insitu is None and (d.made_from or {}).get("id") != src.id:
                    d.made_from = propagation.stamp(src)
            mf = d.made_from
            if mf and "stale" in mf:
                src = self.datasets.get(mf["id"])
                stale = mf.pop("stale")
                if src is not None:
                    mf["rev"] = src.revision - (1 if stale else 0)

    def set_technique(self, ds: Dataset, technique: str | None) -> None:
        """Say by hand whether a spectrum or spectrum image is EDS or EELS
        (None: neither), which sets its signal type so that exSpy's class
        follows. Leaving EDS removes the spectrum image's computed element maps
        and fitted maps; entering it computes nothing (the user picks the
        elements). Maps loaded from the file are kept."""
        if ds.kind not in (DatasetKind.SPECTRUM, DatasetKind.SPECTRUM_IMAGE):
            raise ValueError(f"{ds.title} is not a spectrum or spectrum image")
        if technique not in ("EDS", "EELS", None):
            raise ValueError(f"Unknown technique: {technique}")
        was = technique_of(ds.signal)
        if was != technique:
            apply_technique(ds.signal, technique)  # in place: ds.signal stays the same object
            self._leave(ds)
            ds.eels_role = ds.eels_role_source = None
            if was == "EDS":
                for d in [*self.computed_maps(ds), *self._fit_maps(ds)]:
                    self._remove(d)
            if was == "EELS":
                for d in [*self.background_sis(ds), *self.thickness_maps(ds), *self.zlp_shift_maps(ds)]:
                    self._remove_tree(d)  # background removal, thickness and ZLP shifts are for EELS only
            if technique == "EELS":
                self._set_role(ds)
            if ds.origin == "file":  # anything else is stored with its signal type
                ds.ops.append(_op({"op": "technique", "technique": technique}))
            self._view_changed(ds)
        ds.technique_source = "user"

    def delete_dataset(self, dataset: Dataset) -> str:
        """Delete anything made in the app (with everything made from it): an
        element map, a window map, a result. Returns a token that ``undo``
        takes to bring it back.

        Deleting an element map also unticks its element in the map's spectrum image and in the
        file's other (non-image) EDS spectra, which removes that element's
        computed maps too. A file's own data can't be deleted (close the file).
        """
        from .processing.xray import eds_info

        entry: dict = {"file_id": dataset.file_id, "restore": [], "elements": []}
        if dataset.origin in ("window", "thickness", "zlp-shift"):
            entry["restore"] = self._tree_places(dataset)
            self._remove(dataset)  # no element to untick
            return self._keep_undoable(entry)
        if not dataset.is_element_map and dataset.origin not in (None, "", "file"):
            if dataset.origin == "curve-model" and dataset.parent_id in self.datasets:
                self.datasets[dataset.parent_id].curve_fits = None  # its fit at the cursor goes with it
            places = self._tree_places(dataset)
            # Neighbourhoods of a deleted sublattice (as origins or neighbours) go with it.
            gone = {d.id for d, _ in places}
            with self._lock:
                stale = [d for d in self.datasets.values() if d.atomic and d.atomic.get("output") == "neighbourhood"
                         and d.id not in gone and (d.atomic.get("origins") in gone or d.atomic.get("neighbours") in gone)]
            for nb in stale:
                places += [p for p in self._tree_places(nb) if p[0].id not in gone]
            entry["restore"] = sorted(places, key=lambda p: p[1])
            self._remove_tree(dataset)
            for nb in stale:
                if nb.id in self.datasets:
                    self._remove_tree(nb)
            return self._keep_undoable(entry)
        if not dataset.is_element_map:
            raise ValueError(f"{dataset.title} is the file's own data: close the file instead")
        # A computed map comes back with its element; any other is kept.
        if dataset.origin != "computed":
            entry["restore"] = self._tree_places(dataset)
        self._remove(dataset)
        if dataset.origin == "fitted":
            return self._keep_undoable(entry)  # results of a per-pixel fit: nothing else to undo
        element = dataset.element
        for d in self.siblings_in_file(dataset.file_id):
            if d.kind is DatasetKind.SPECTRUM_IMAGE and dataset.parent_id not in (None, d.id):
                continue  # another spectrum image in the same file
            info = eds_info(d.signal)
            if info is not None and element in info["elements"]:
                entry["elements"].append((d.id, list(info["elements"])))
                self.set_elements(d, [e for e in info["elements"] if e != element])
        return self._keep_undoable(entry)

    # ---------- undoing a deletion ----------

    UNDO_LIMIT = 20

    def _tree_places(self, dataset: Dataset) -> list[tuple[Dataset, int]]:
        """``dataset`` and everything made from it, each with its place in its
        file's list, in list order."""
        with self._lock:
            ids = self.files[dataset.file_id].dataset_ids
            tree, todo = [], [dataset]
            while todo:
                d = todo.pop()
                tree.append(d)
                todo += [c for c in self.siblings(d) if c.parent_id == d.id]
            return sorted(((d, ids.index(d.id)) for d in tree if d.id in ids), key=lambda p: p[1])

    def _keep_undoable(self, entry: dict) -> str:
        token = _new_id()
        with self._lock:
            self.undoable[token] = entry
            while len(self.undoable) > self.UNDO_LIMIT:
                self.undoable.pop(next(iter(self.undoable)))
        return token

    def undo(self, token: str) -> list[str]:
        """Bring back what the deletion ``token`` removed: the datasets in
        their places, and the elements it unticked (which remakes their maps).
        Returns the ids of the files that changed. KeyError if the token is
        unknown (or too old); ValueError if the file was closed."""
        with self._lock:
            entry = self.undoable.pop(token)
            entry_file = self.files.get(entry["file_id"])
            if entry_file is None:
                raise ValueError("Its file was closed")
            for d, index in entry["restore"]:
                if d.parent_id is not None and d.parent_id not in self.datasets:
                    continue  # made from something that is gone too
                self.datasets[d.id] = d
                if d.id not in entry_file.dataset_ids:
                    entry_file.dataset_ids.insert(min(index, len(entry_file.dataset_ids)), d.id)
        for ds_id, elements in entry["elements"]:
            ds = self.datasets.get(ds_id)
            if ds is not None:
                self.set_elements(ds, elements)
        return [entry["file_id"]]

    def set_filters(self, dataset: Dataset, filters: dict, with_linked: bool = True) -> list[str]:
        """Set a dataset's filters (applied whenever its data is read; the
        loaded data is unchanged).

        A spectrum image's filters are the processing of all its data: its
        spectra, fits and every map made from it. Computed maps are remade;
        per-pixel fit results, made from the old processing, are removed.
        Those maps can't be filtered on their own. The EELS spectrum images
        linked to it get the same spatial filter (their spectral smoothing is
        their own), so their pixels keep matching. Returns notes for the user.
        """
        from .processing.filters import Filters, check_applicable

        if (
            dataset.origin not in ("background", "deconvolved")
            and dataset.parent_id is not None
            and dataset.parent_id in self.datasets
        ):
            parent = self.datasets[dataset.parent_id]
            raise ValueError(
                f"{dataset.title} follows the processing of {parent.title}: filter the spectrum image instead"
            )
        new = Filters(**filters)
        check_applicable(dataset.kind.value, new, line_scan=dataset.is_line_scan)
        old = dataset.filter_spec
        dataset.filters = new.model_dump()
        dataset.filter_rev += 1
        dataset.thumbnails.clear()
        for key in [k for k in dataset.cache if "|" in k]:
            del dataset.cache[key]  # filtered results (raw ones are kept)

        notes = []
        if dataset.kind is DatasetKind.SPECTRUM_IMAGE and new != old:
            dataset.materialise()
            for m in self.computed_maps(dataset):
                signal = self._make_map(dataset, m.element)
                if signal is not None:
                    m.replace_signal(signal)
            self._remake_window_maps(dataset)
            self._remake_thickness(dataset)
            if self._drop_fits(dataset):
                notes.append("Fitted maps were removed: fit every pixel again to fit the processed data")
        for other in self.linked_of(dataset) if with_linked else []:
            theirs = other.filter_spec
            if theirs.spatial_params() != new.spatial_params():
                same_spatial = {**theirs.model_dump(), **new.spatial_params()}
                notes += self.set_filters(other, same_spatial, with_linked=False)
        return notes

    def siblings_in_file(self, file_id: str) -> list[Dataset]:
        with self._lock:
            return [self.datasets[d] for d in self.files[file_id].dataset_ids]

    def siblings(self, dataset: Dataset) -> list[Dataset]:
        """All datasets from the same file (including ``dataset``)."""
        with self._lock:
            return [self.datasets[d] for d in self.files[dataset.file_id].dataset_ids]

    def thumbnail(self, dataset: Dataset, size: int) -> bytes:
        from .thumbnails import make_thumbnail

        key = size
        if key not in dataset.thumbnails:
            dataset.thumbnails[key] = make_thumbnail(dataset, self.siblings(dataset), size)
        return dataset.thumbnails[key]
