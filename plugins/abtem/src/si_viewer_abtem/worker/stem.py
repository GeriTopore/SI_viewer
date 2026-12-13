"""STEM imaging in the abTEM worker (runs in abTEM's environment, never
imports si_viewer): a probe scanned over a potential with a flexible annular
detector (annuli integrated from its polar data afterwards) or a segmented
detector (an image per segment).

``main.py`` loads this file by path and calls ``stem`` (a job), then
``integrate`` and ``post`` (answered by the long-running worker).
"""

from __future__ import annotations

import base64
import math

# Probes per task at most, and the largest share of memory (bytes) a batch of
# waves may hold, so that progress is fine-grained but batches stay small.
TARGET_TASKS = 60
BATCH_BYTES = 256 * 1024**2
# On the GPU: larger batches, as many as its memory holds. Measured (abTEM
# 1.0.11, 640² to 2560²): a scan needs about GPU_FIXED waves, and
# GPU_PER_POSITION more per probe.
GPU_TASKS = 20
GPU_BATCH = 64
GPU_FIXED = 24
GPU_PER_POSITION = 12


def _batch(n_positions: int, gpts: tuple[int, int]) -> int:
    """Probe positions per batch (``max_batch``)."""
    by_memory = max(1, BATCH_BYTES // (gpts[0] * gpts[1] * 8 * 4))
    return int(max(1, min(by_memory, n_positions // TARGET_TASKS)))


def _gpu_batch(n_positions: int, gpts: tuple[int, int], free: int) -> int:
    """Probe positions per batch on the GPU, with ``free`` bytes left on it."""
    by_memory = (free / (gpts[0] * gpts[1] * 8) - GPU_FIXED) // GPU_PER_POSITION
    return int(max(1, min(by_memory, GPU_BATCH, n_positions // GPU_TASKS)))


def _multislice(main, request: dict, potential, scan, detector, aberrations: dict):
    """The scan by multislice on the GPU: one phonon configuration at a time,
    each built once, with as many positions in a batch as fit beside it.
    Returns the measurement, averaged over the configurations."""
    import abtem
    import cupy
    import numpy as np

    pool = cupy.get_default_memory_pool()
    blocks = [block for _, _, block in potential.generate_blocks(1)]
    n_positions = int(np.prod(scan.shape))
    total = None
    for i, block in enumerate(blocks):
        start, span = 0.05 + 0.9 * i / len(blocks), 0.9 / len(blocks)
        block = block.item() if isinstance(block, np.ndarray) else block
        if not isinstance(block, abtem.PotentialArray):
            block = main._compute(block.build(), 1, start, 0.1 * span, "Building the potential slices")
        probe = abtem.Probe(energy=request["energy"], semiangle_cutoff=request["semiangle"], aberrations=aberrations)
        probe.grid.match(block)
        batch = _gpu_batch(n_positions, block.gpts, pool.get_limit() - pool.used_bytes())
        while True:
            pool.free_all_blocks()
            lazy = probe.scan(block, scan=scan, detectors=detector, max_batch=batch)
            try:
                measured = main._compute(lazy, 1, start + 0.1 * span, 0.9 * span, "Scanning the probe")
                break
            except cupy.cuda.memory.OutOfMemoryError:
                if batch == 1:
                    raise
                batch //= 2
        array = np.asarray(measured.array)
        total = array if total is None else total + array
        del block, lazy
    return type(measured).from_array_and_metadata(
        total / len(blocks), axes_metadata=measured.axes_metadata, metadata=measured.metadata,
    )


def _prism(main, request: dict, potential, scan, detector, aberrations: dict):
    """The scan by PRISM (abTEM's SMatrix): the probe's plane waves taken
    through the potential once, then added up for every position. Equal to
    multislice at ``interpolation`` 1. abTEM's ``SMatrix.scan`` gives the same
    but computes every phonon configuration at once, each with a matrix of
    its own in memory; here they take turns, and the waves and the positions
    go in batches, so progress shows. Returns the measurement."""
    import abtem
    import dask
    import numpy as np
    from abtem.detectors import validate_detectors

    factor = request["interpolation"]
    workers = request["workers"]
    blocks = [block for _, _, block in potential.generate_blocks(1)]
    n_positions = int(np.prod(scan.shape))
    total = None
    for i, block in enumerate(blocks):
        start, span = 0.15 + 0.8 * i / len(blocks), 0.8 / len(blocks)
        block = block.item() if isinstance(block, np.ndarray) else block
        if not isinstance(block, abtem.PotentialArray):
            block = main._compute(block.build(), workers, start, 0.1 * span, "Building the potential slices")
            start, span = start + 0.1 * span, 0.9 * span
        matrix = abtem.SMatrix(
            semiangle_cutoff=request["semiangle"], energy=request["energy"], potential=block, interpolation=factor,
        )
        # Sized to the potential's grid, as multislice's: the matrix itself is cropped to the angles kept.
        fixed = validate_detectors(detector, matrix.dummy_probes(downsample=False))[0]
        ctf = abtem.CTF(semiangle_cutoff=request["semiangle"], energy=request["energy"], aberration_coefficients=aberrations)
        # A position costs about an eighth of a plane wave.
        waves = span * len(matrix) / (len(matrix) + n_positions / 8)
        built = main._compute(
            matrix.build(lazy=True, max_batch=_batch(len(matrix), matrix.gpts)), workers, start, waves, "Propagating the plane waves",
        )

        def reduce(part):
            return built.reduce(
                scan=part, detectors=fixed.copy(), ctf=ctf.copy(), max_batch_reduction=_batch(n_positions, built.gpts),
            )

        parts = [part.item() if isinstance(part, np.ndarray) else part
                 for _, _, part in scan.generate_blocks((max(1, scan.shape[0] // TARGET_TASKS), -1))]
        measured = main._compute(
            # Interpolated, each thread copies the part of the matrix it needs: two at a time.
            dask.delayed([dask.delayed(reduce)(part) for part in parts]), workers if factor == 1 else min(workers, 2),
            start + waves, span - waves, "Scanning the probe",
        )
        # [..., x, y and the detector's two axes]: the parts are along x.
        array = np.concatenate([np.asarray(m.array) for m in measured], axis=-4)
        total = array if total is None else total + array
        del built
    return type(measured[0]).from_array_and_metadata(
        total / len(blocks), axes_metadata=measured[0].axes_metadata, metadata=measured[0].metadata,
    )


def _images(polar, step: float, sampling, limits, source_size: float = 0.0):
    """Images (list of [x, y] float32 arrays) of ``polar`` ([x, y, radial],
    bins of ``step`` mrad) integrated over each of ``limits`` (inner, outer),
    with abTEM's ``integrate_radial``; blurred by the source (``source_size``:
    Gaussian σ, Å) as the STEM quickstart does (``gaussian_filter``)."""
    import numpy as np
    from abtem.core.axes import ScanAxis
    from abtem.measurements import Images, PolarMeasurements

    array = np.asarray(polar, np.float32)[..., None]
    measurement = PolarMeasurements(
        array, radial_sampling=step, azimuthal_sampling=2 * np.pi,
        ensemble_axes_metadata=[
            ScanAxis(label=name, units="Å", sampling=float(s), endpoint=False) for name, s in zip("xy", sampling)
        ],
    )
    out = []
    for inner, outer in limits:
        image = measurement.integrate_radial(float(inner), float(outer))
        array = np.asarray(image.array, np.float32)
        if source_size:
            blurred = Images(array, sampling=tuple(float(s) for s in sampling)).gaussian_filter(source_size)
            array = np.asarray(blurred.array, np.float32)
        out.append(array)
    return out


def _encode(images) -> dict:
    return {
        "images": [base64.b64encode(image.tobytes()).decode("ascii") for image in images],
        "shape": list(images[0].shape),
    }


def stem(request: dict, main) -> dict:
    """A probe scanned over the model's potential (tiled laterally, the scan
    staying over the original cell). Saves ``polar.npy`` in ``folder``
    (float32, [x, y, radial bin]: the share of the beam in each bin of
    ``step`` mrad from 0, averaged over frozen-phonon configurations) and
    ``images.npy`` ([detector, x, y], the requested annuli, for the caller to
    read and remove). ``main``: the worker's module, for its potential."""
    from pathlib import Path

    import abtem
    import numpy as np

    gpu = request.get("device") == "gpu"
    if gpu:
        main.use_gpu()
        request = {**request, "workers": 1}  # one thread feeds the card
    folder = Path(request["folder"])
    tx, ty = request["tile"]
    crystal = main._potential(request, (tx, ty))
    if not gpu and getattr(crystal, "num_configurations", 1) == 1:
        # Built once, instead of again for every batch of probes.
        crystal = main._compute(crystal.build(), request["workers"], 0.05, 0.1, "Building the potential slices")

    # A CTF's lens when the run has one (C5 and twofold astigmatism too); abTEM's C10 = -defocus.
    aberrations = {
        "C10": -request["defocus"], "C30": request["cs"], "C50": request.get("c5", 0.0),
        "C12": request.get("c12", 0.0), "phi12": request.get("phi12", 0.0),
    }
    (x0, y0), (x1, y1) = request["start"], request["end"]
    scan = abtem.GridScan(
        start=(x0 / tx, y0 / ty), end=(x1 / tx, y1 / ty), sampling=request["scan_sampling"], fractional=True, potential=crystal,
    )
    segmented = request.get("detector") == "segmented"
    pixelated = request.get("detector") == "pixelated"
    if pixelated:
        # abTEM's PixelatedDetector: the diffraction pattern at every position,
        # to ``max_angle`` mrad.
        detector = abtem.PixelatedDetector(max_angle=float(request["pixelated"]["max_angle"]))
    elif segmented:
        seg = request["segmented"]
        # abTEM: rotation in radians; segment k from rotation + k·2π/n
        # counter-clockwise from +kx (ky up), ring by ring outwards.
        detector = abtem.SegmentedDetector(
            nbins_radial=int(seg["rings"]), nbins_azimuthal=int(seg["segments"]),
            inner=float(seg["inner"]), outer=float(seg["outer"]), rotation=math.radians(seg["rotation"]),
        )
    else:
        detector = abtem.FlexibleAnnularDetector(step_size=request["step"])
    n_positions = int(np.prod(scan.shape))
    gpts = tuple(int(n) for n in crystal.gpts)
    if request.get("algorithm") == "prism":
        measurement = _prism(main, request, crystal, scan, detector, aberrations)
    elif gpu:
        measurement = _multislice(main, request, crystal, scan, detector, aberrations)
    else:
        probe = abtem.Probe(energy=request["energy"], semiangle_cutoff=request["semiangle"], aberrations=aberrations)
        probe.grid.match(crystal)
        measurement = probe.scan(crystal, scan=scan, detectors=detector, max_batch=_batch(n_positions, gpts))
        measurement = main._compute(measurement, request["workers"], 0.15, 0.8, "Scanning the probe")
    if pixelated:
        return _pixelated_result(measurement, scan, folder, n_positions, gpts)
    if segmented:
        return _segmented_result(measurement, scan, request, folder, n_positions, gpts)

    # [..., x, y, radial, azimuthal (one bin)]. Frozen phonons are averaged by
    # abTEM; any other leading axes are averaged here.
    array = np.asarray(measurement.array, np.float32)
    array = array.reshape((-1,) + array.shape[-4:])[..., 0].mean(axis=0)
    scan_sampling = [float(s) for s in scan.sampling]
    np.save(folder / "polar.npy", array)
    step = float(measurement.radial_sampling)
    max_angle = step * array.shape[-1]
    # Images now only for detectors asked for with the run (usually none: they
    # are generated from the polar data afterwards).
    limits = [(d["inner"], min(d["outer"], max_angle)) for d in request.get("detectors", [])]
    if limits:
        images = _images(array, step, scan_sampling, limits, request.get("source_size", 0.0))
        np.save(folder / "images.npy", np.stack(images))
    return {
        "shape": list(array.shape),
        "scan_sampling": scan_sampling,
        "scan_extent": [float(array.shape[0] * scan_sampling[0]), float(array.shape[1] * scan_sampling[1])],
        "step": step,
        "max_angle": float(max_angle),
        "positions": n_positions,
        "gpts": list(gpts),
        "abtem": abtem.__version__,
    }


def _segmented_result(measurement, scan, request: dict, folder, n_positions: int, gpts) -> dict:
    """A segmented detector's scan saved: ``segments.npy`` (float32, [x, y,
    ring, segment]: the share of the beam on each segment) and ``images.npy``
    ([segment, x, y], one image per segment, ring by ring, blurred by the
    source size), for the caller to read."""
    import abtem
    import numpy as np
    from abtem.measurements import Images

    # [..., x, y, ring, segment]; any leading axes (besides the phonons abTEM averages) averaged.
    array = np.asarray(measurement.array, np.float32)
    array = array.reshape((-1,) + array.shape[-4:]).mean(axis=0)
    np.save(folder / "segments.npy", array)
    scan_sampling = [float(s) for s in scan.sampling]
    source_size = request.get("source_size", 0.0)
    images = []
    for r in range(array.shape[2]):
        for s in range(array.shape[3]):
            image = np.ascontiguousarray(array[:, :, r, s])
            if source_size:
                image = np.asarray(Images(image, sampling=tuple(scan_sampling)).gaussian_filter(source_size).array, np.float32)
            images.append(image)
    np.save(folder / "images.npy", np.stack(images))
    return {
        "shape": list(array.shape),
        "scan_sampling": scan_sampling,
        "scan_extent": [float(array.shape[0] * scan_sampling[0]), float(array.shape[1] * scan_sampling[1])],
        "positions": n_positions,
        "gpts": list(gpts),
        "abtem": abtem.__version__,
    }


def _pixelated_result(measurement, scan, folder, n_positions: int, gpts) -> dict:
    """A pixelated detector's scan saved: ``patterns.npy`` (float32, [x, y,
    kx, ky]: the share of the beam in each detector pixel, zero angle at
    index n // 2 of each k axis) as abTEM computed it. The patterns' pixels
    are square when the cell is; otherwise abTEM's ``interpolate("uniform")``
    makes them so (the 4D-STEM tools take one pattern scale)."""
    import abtem
    import numpy as np

    raw_sampling = [float(s) for s in measurement.sampling]
    uniform = abs(raw_sampling[0] - raw_sampling[1]) > 1e-6 * max(raw_sampling)
    if uniform:
        measurement = measurement.interpolate("uniform")
    # [..., x, y, kx, ky]; any leading axes (besides the phonons abTEM averages) averaged.
    array = np.asarray(measurement.array, np.float32)
    array = array.reshape((-1,) + array.shape[-4:]).mean(axis=0)
    np.save(folder / "patterns.npy", array)
    scan_sampling = [float(s) for s in scan.sampling]
    return {
        "shape": list(array.shape),
        "scan_sampling": scan_sampling,
        "scan_extent": [float(array.shape[0] * scan_sampling[0]), float(array.shape[1] * scan_sampling[1])],
        "k_sampling": [float(s) for s in measurement.sampling],  # 1/Å per pixel
        "angular_sampling": [float(s) for s in measurement.angular_sampling],  # mrad per pixel
        "raw_k_sampling": raw_sampling,
        "uniform": bool(uniform),
        "positions": n_positions,
        "gpts": list(gpts),
        "abtem": abtem.__version__,
    }


def integrate(request: dict) -> dict:
    """Annuli of a run's polar data (``polar``: .npy, [x, y, radial]):
    ``limits`` is a list of [inner, outer] (mrad), blurred by the run's
    ``source_size`` (Å, if any). Returns the images (float32 [x, y], base64)
    and their shape."""
    import numpy as np

    polar = np.load(request["polar"], mmap_mode="r")
    return _encode(_images(polar, request["step"], request["sampling"], request["limits"], request.get("source_size", 0.0)))


def post(request: dict) -> dict:
    """An image (``image``: .npy, float32 [x, y], ``sampling`` Å) as the STEM
    quickstart processes it: tiled ``tile`` = [along x, along y] times (a
    periodic scan), interpolated to a finer ``interpolate`` Å, blurred by the
    source size (``source_size``: Gaussian σ, Å), then Poisson noise at
    ``dose`` e⁻/Å² (``seed``). Unused steps are None (tile: 1 × 1). Returns
    the image."""
    import numpy as np
    from abtem.measurements import Images

    array = np.load(request["image"]).astype(np.float32)
    images = Images(array, sampling=tuple(request["sampling"]))
    tile = tuple(request.get("tile") or (1, 1))
    if tile != (1, 1):
        images = images.tile(tile)
    if request["interpolate"]:
        images = images.interpolate(request["interpolate"])
    if request["source_size"]:
        images = images.gaussian_filter(request["source_size"])
    if request["dose"]:
        images = images.poisson_noise(dose_per_area=request["dose"], seed=request["seed"])
    result = np.asarray(images.array, np.float32)
    return {**_encode([result]), "sampling": [float(s) for s in images.sampling]}
