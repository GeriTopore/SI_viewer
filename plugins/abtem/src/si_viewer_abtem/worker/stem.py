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
# PRISM's positions per batch there: summing them is quick, starting a batch isn't.
GPU_SUMS = 256


def _batch(n_positions: int, gpts: tuple[int, int]) -> int:
    """Probe positions per batch (``max_batch``)."""
    by_memory = max(1, BATCH_BYTES // (gpts[0] * gpts[1] * 8 * 4))
    return int(max(1, min(by_memory, n_positions // TARGET_TASKS)))


def _aberrations(lens: dict) -> dict:
    """``lens``'s aberrations for abTEM (a CTF's when the run has one, C5 and
    twofold astigmatism too); abTEM's C10 = -defocus."""
    return {
        "C10": -lens["defocus"], "C30": lens["cs"], "C50": lens.get("c5", 0.0),
        "C12": lens.get("c12", 0.0), "phi12": lens.get("phi12", 0.0),
    }


def _matrix_in_place(main, matrix, max_batch: int, start: float, span: float):
    """``matrix`` (an SMatrix) built into one array on the GPU: built lazily,
    joining its batches would take its memory twice."""
    step, done = matrix._build_s_matrix, 0

    def counted(*args, **kwargs):
        nonlocal done
        main.emit(progress=start + span * done / len(matrix), message="Propagating the plane waves")
        done += max_batch
        return step(*args, **kwargs)

    matrix._build_s_matrix = counted
    return matrix.build(lazy=False, max_batch=max_batch)


def _scanning(k: int, n: int) -> str:
    return f"Scanning the probe ({k + 1} of {n})" if n > 1 else "Scanning the probe"


def _averaged(sums: list, measured, n: int) -> list:
    """The measurement of each lens: its sum over ``n`` phonon configurations, as ``measured``."""
    return [
        type(measured).from_array_and_metadata(total / n, axes_metadata=measured.axes_metadata, metadata=measured.metadata)
        for total in sums
    ]


def _gpu_batch(n_positions: int, gpts: tuple[int, int], free: int, most: int = GPU_BATCH) -> int:
    """Probe positions per batch on the GPU (``most`` at most), with ``free`` bytes left on it."""
    by_memory = (free / (gpts[0] * gpts[1] * 8) - GPU_FIXED) // GPU_PER_POSITION
    return int(max(1, min(by_memory, most, n_positions // GPU_TASKS)))


def _multislice(main, request: dict, potential, scan, detector, lenses: list[dict]) -> list:
    """The scan by multislice on the GPU, one for each of ``lenses``: one phonon
    configuration at a time, each built once, with as many positions in a
    batch as fit beside it. Returns a measurement per lens, averaged over the
    configurations."""
    import abtem
    import cupy
    import numpy as np

    pool = cupy.get_default_memory_pool()
    blocks = [block for _, _, block in potential.generate_blocks(1)]
    n_positions = int(np.prod(scan.shape))
    sums = [0.0] * len(lenses)
    for i, block in enumerate(blocks):
        start, span = 0.05 + 0.9 * i / len(blocks), 0.9 / len(blocks)
        block = block.item() if isinstance(block, np.ndarray) else block
        if not isinstance(block, abtem.PotentialArray):
            block = main._compute(block.build(), 1, start, 0.1 * span, "Building the potential slices")
        batch = _gpu_batch(n_positions, block.gpts, pool.get_limit() - pool.used_bytes())
        part = 0.9 * span / len(lenses)
        for k, lens in enumerate(lenses):
            probe = abtem.Probe(energy=request["energy"], semiangle_cutoff=lens["semiangle"], aberrations=_aberrations(lens))
            probe.grid.match(block)
            while True:
                pool.free_all_blocks()
                lazy = probe.scan(block, scan=scan, detectors=detector, max_batch=batch)
                try:
                    measured = main._compute(lazy, 1, start + 0.1 * span + k * part, part, _scanning(k, len(lenses)))
                    break
                except cupy.cuda.memory.OutOfMemoryError:
                    if batch == 1:
                        raise
                    batch //= 2
            sums[k] = sums[k] + np.asarray(measured.array)
            del lazy
        del block
    return _averaged(sums, measured, len(blocks))


def _prism(main, request: dict, potential, scan, detector, lenses: list[dict]) -> list:
    """The scan by PRISM (abTEM's SMatrix): the probe's plane waves taken
    through the potential once, then added up for every position and each of
    ``lenses`` (the waves are the widest one's, whose others are part of). Equal to
    multislice at ``interpolation`` 1. abTEM's ``SMatrix.scan`` gives the same
    but computes every phonon configuration at once, each with a matrix of
    its own in memory; here they take turns, and the waves and the positions
    go in batches, so progress shows. Returns a measurement per lens."""
    import abtem
    import dask
    import numpy as np
    from abtem.detectors import validate_detectors

    factor = request["interpolation"]
    workers = request["workers"]
    blocks = [block for _, _, block in potential.generate_blocks(1)]
    n_positions = int(np.prod(scan.shape))
    widest = max(lens["semiangle"] for lens in lenses)
    sums = [0.0] * len(lenses)
    for i, block in enumerate(blocks):
        start, span = 0.15 + 0.8 * i / len(blocks), 0.8 / len(blocks)
        block = block.item() if isinstance(block, np.ndarray) else block
        if not isinstance(block, abtem.PotentialArray):
            block = main._compute(block.build(), workers, start, 0.1 * span, "Building the potential slices")
            start, span = start + 0.1 * span, 0.9 * span
        matrix = abtem.SMatrix(
            semiangle_cutoff=widest, energy=request["energy"], potential=block, interpolation=factor,
        )
        # Sized to the potential's grid, as multislice's: the matrix itself is cropped to the angles kept.
        fixed = validate_detectors(detector, matrix.dummy_probes(downsample=False))[0]
        # A position costs about an eighth of a plane wave.
        waves = span * len(matrix) / (len(matrix) + len(lenses) * n_positions / 8)
        max_batch = _batch(len(matrix), matrix.gpts)
        if request.get("device") == "gpu":
            built = _matrix_in_place(main, matrix, max_batch, start, waves)
        else:
            built = main._compute(matrix.build(lazy=True, max_batch=max_batch), workers, start, waves, "Propagating the plane waves")

        sums_batch, rows = _batch(n_positions, built.gpts), max(1, scan.shape[0] // TARGET_TASKS)
        if request.get("device") == "gpu":
            import cupy

            pool = cupy.get_default_memory_pool()
            pool.free_all_blocks()
            sums_batch = _gpu_batch(GPU_SUMS * GPU_TASKS, built.gpts, pool.get_limit() - pool.used_bytes(), GPU_SUMS)
            rows = max(rows, math.ceil(sums_batch / scan.shape[1]))

        def reduce(part, ctf):
            return built.reduce(scan=part, detectors=fixed.copy(), ctf=ctf.copy(), max_batch_reduction=sums_batch)

        parts = [part.item() if isinstance(part, np.ndarray) else part for _, _, part in scan.generate_blocks((rows, -1))]
        each = (span - waves) / len(lenses)
        for k, lens in enumerate(lenses):
            ctf = abtem.CTF(semiangle_cutoff=lens["semiangle"], energy=request["energy"], aberration_coefficients=_aberrations(lens))
            measured = main._compute(
                # Interpolated, each thread copies the part of the matrix it needs: two at a time.
                dask.delayed([dask.delayed(reduce)(part, ctf) for part in parts]), workers if factor == 1 else min(workers, 2),
                start + waves + k * each, each, _scanning(k, len(lenses)),
            )
            # [..., x, y and the detector's two axes]: the parts are along x.
            sums[k] = sums[k] + np.concatenate([np.asarray(m.array) for m in measured], axis=-4)
        del built
    return _averaged(sums, measured[0], len(blocks))


def _extent(scan) -> list[float]:
    """The size of ``scan`` (Å, x and y): its positions times its sampling."""
    return [float(n * s) for n, s in zip(scan.shape, scan.sampling)]


def _blur(array, sampling, source_size: float):
    """A [x, y] image blurred by the source (``source_size``: Gaussian σ, Å) as
    the STEM quickstart does (``gaussian_filter``)."""
    import numpy as np
    from abtem.measurements import Images

    return np.asarray(Images(array, sampling=tuple(float(s) for s in sampling)).gaussian_filter(source_size).array, np.float32)


def _images(polar, step: float, sampling, limits, source_size: float = 0.0):
    """Images (list of [x, y] float32 arrays) of ``polar`` ([x, y, radial],
    bins of ``step`` mrad) integrated over each of ``limits`` (inner, outer),
    with abTEM's ``integrate_radial``; blurred by the source (``source_size``:
    Gaussian σ, Å). With a leading axis on ``polar`` (a sweep's combinations)
    each image has it too: [combination, x, y]."""
    import numpy as np
    from abtem.core.axes import ScanAxis
    from abtem.measurements import PolarMeasurements

    if np.ndim(polar) == 4:
        per_combination = [_images(p, step, sampling, limits, source_size) for p in polar]
        return [np.stack(images) for images in zip(*per_combination)]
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
        out.append(_blur(array, sampling, source_size) if source_size else array)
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
    read and remove). With ``lenses`` (a CTF's sweep: each a dict of
    semiangle, defocus, cs, c5, c12, phi12) a scan is made with each, and the
    saved data have a leading axis, one per lens (the images too:
    [detector, combination, x, y]). ``main``: the worker's module, for its potential."""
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
    swept = "lenses" in request
    lenses = request["lenses"] if swept else [request]
    if request.get("algorithm") == "prism":
        measurements = _prism(main, request, crystal, scan, detector, lenses)
    elif gpu:
        measurements = _multislice(main, request, crystal, scan, detector, lenses)
    else:
        measurements = []
        for k, lens in enumerate(lenses):
            probe = abtem.Probe(energy=request["energy"], semiangle_cutoff=lens["semiangle"], aberrations=_aberrations(lens))
            probe.grid.match(crystal)
            measurements.append(main._compute(
                probe.scan(crystal, scan=scan, detectors=detector, max_batch=_batch(n_positions, gpts)),
                request["workers"], 0.15 + 0.8 * k / len(lenses), 0.8 / len(lenses), _scanning(k, len(lenses)),
            ))
    if pixelated:  # (not with a sweep)
        return _pixelated_result(measurements[0], scan, folder, n_positions, gpts)
    # [..., x, y, radial or ring, azimuthal (one bin) or segment]. Frozen phonons are
    # averaged by abTEM; any other leading axes are averaged here.
    arrays = [np.asarray(m.array, np.float32) for m in measurements]
    arrays = [a.reshape((-1,) + a.shape[-4:]).mean(axis=0) for a in arrays]
    array = np.stack(arrays) if swept else arrays[0]
    if segmented:
        return _segmented_result(array, scan, request, folder, n_positions, gpts)

    array = array[..., 0]
    scan_sampling = [float(s) for s in scan.sampling]
    np.save(folder / "polar.npy", array)
    step = float(measurements[0].radial_sampling)
    max_angle = step * array.shape[-1]
    # Images now only for detectors asked for with the run (usually none: they
    # are generated from the polar data afterwards).
    limits = [(d["inner"], min(d["outer"], max_angle)) for d in request.get("detectors", [])]
    if limits:
        images = _images(array, step, scan_sampling, limits, request.get("source_size", 0.0))
        np.save(folder / "images.npy", np.stack(images))
    return {
        "shape": list(array.shape[-3:]),
        "scan_sampling": scan_sampling,
        # The scan's own size: with a sweep, the array's first axis is the combinations.
        "scan_extent": _extent(scan),
        "step": step,
        "max_angle": float(max_angle),
        "positions": n_positions,
        "gpts": list(gpts),
        "abtem": abtem.__version__,
    }


def _segmented_result(array, scan, request: dict, folder, n_positions: int, gpts) -> dict:
    """A segmented detector's scan (``array``: [x, y, ring, segment], with a
    leading combination axis for a sweep) saved: ``segments.npy`` (float32:
    the share of the beam on each segment) and ``images.npy`` ([segment, x,
    y], with the combination axis after segment; one image per segment, ring
    by ring, blurred by the source size), for the caller to read."""
    import abtem
    import numpy as np

    np.save(folder / "segments.npy", array)
    scan_sampling = [float(s) for s in scan.sampling]
    source_size = request.get("source_size", 0.0)
    images = []
    for r in range(array.shape[-2]):
        for s in range(array.shape[-1]):
            image = np.ascontiguousarray(array[..., r, s])
            if source_size:
                image = np.stack([_blur(f, scan_sampling, source_size) for f in image]) if image.ndim == 3 else _blur(image, scan_sampling, source_size)
            images.append(image)
    np.save(folder / "images.npy", np.stack(images))
    return {
        "shape": list(array.shape[-4:]),
        "scan_sampling": scan_sampling,
        "scan_extent": _extent(scan),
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
    """Annuli of a run's polar data (``polar``: .npy, [x, y, radial], or with
    a leading combination axis): ``limits`` is a list of [inner, outer] (mrad),
    blurred by the run's ``source_size`` (Å, if any). Returns the images
    (float32 [x, y], or [combination, x, y]; base64) and their shape."""
    import numpy as np

    polar = np.load(request["polar"], mmap_mode="r")
    return _encode(_images(polar, request["step"], request["sampling"], request["limits"], request.get("source_size", 0.0)))


# Frames' noise seeds are this far apart, so those of a run's detectors (seed + 0, 1, 2, …) never meet.
SEED_STRIDE = 7919


def post(request: dict) -> dict:
    """An image (``image``: .npy, float32 [x, y], ``sampling`` Å) as the STEM
    quickstart processes it: tiled ``tile`` = [along x, along y] times (a
    periodic scan), interpolated to a finer ``interpolate`` Å, blurred by the
    source size (``source_size``: Gaussian σ, Å), then Poisson noise at
    ``dose`` e⁻/Å² (``seed``). Unused steps are None (tile: 1 × 1). Returns
    the image. A stack ([frame, x, y]) has each frame processed; with
    ``variants`` ([{source_size, dose}, …], replacing those) each frame once
    per variant, variants fastest. A stack comes back for either; frame j of
    the result has the noise of seed + j · SEED_STRIDE, so frames differ but
    the same request gives the same result."""
    import numpy as np
    from abtem.measurements import Images

    array = np.load(request["image"]).astype(np.float32)
    variants = request.get("variants") or [{"source_size": request["source_size"], "dose": request["dose"]}]
    out = []
    for frame in (array if array.ndim == 3 else array[None]):
        for variant in variants:
            images = Images(frame, sampling=tuple(request["sampling"]))
            tile = tuple(request.get("tile") or (1, 1))
            if tile != (1, 1):
                images = images.tile(tile)
            if request["interpolate"]:
                images = images.interpolate(request["interpolate"])
            if variant["source_size"]:
                images = images.gaussian_filter(variant["source_size"])
            if variant["dose"]:
                seed = request["seed"] if request["seed"] is None else (request["seed"] + len(out) * SEED_STRIDE) % 2**31
                images = images.poisson_noise(dose_per_area=variant["dose"], seed=seed)
            out.append(np.asarray(images.array, np.float32))
    result = np.stack(out) if array.ndim == 3 or "variants" in request else out[0]
    return {**_encode([result]), "sampling": [float(s) for s in images.sampling]}
