"""Diffraction in the abTEM worker (runs in abTEM's environment, never imports
si_viewer): selected-area patterns of saved exit waves, and the convergent-beam
patterns of a probe through a potential.

``main.py`` loads this file by path and calls ``cbed`` (a job) and ``saed``
(answered by the long-running worker). Patterns are abTEM's: float32, [kx, ky]
(zero angle at index n // 2, odd sizes), the share of the beam in each pixel.
"""

from __future__ import annotations


def _patterns(array, request: dict) -> tuple:
    """The patterns of the waves ``array`` ([x, y], or [config, x, y]: their
    patterns averaged, intensities never amplitudes), as abTEM's
    ``diffraction_patterns`` to ``max_angle`` mrad (``block_direct``): the
    pattern (float32 [kx, ky]), its k sampling (1/Å) and angular sampling
    (mrad), and the ``configs`` averaged (0 for [x, y])."""
    import abtem
    import numpy as np

    configs = array.shape[0] if array.ndim == 3 else 0
    total = None
    for wave in array if configs else [array]:
        # "values": the incident beam's pixels are 1, as abTEM leaves a plane wave after multislice.
        waves = abtem.Waves(
            np.array(wave), energy=request["energy"], sampling=tuple(request["sampling"]), metadata={"normalization": "values"},
        )
        patterns = waves.diffraction_patterns(max_angle=request["max_angle"], block_direct=bool(request["block_direct"]))
        part = np.asarray(patterns.array, np.float64)
        total = part if total is None else total + part
    return (
        (total / max(configs, 1)).astype(np.float32),
        [float(s) for s in patterns.sampling], [float(s) for s in patterns.angular_sampling], configs,
    )


def saed(request: dict, main) -> dict:
    """The patterns of an exit wave (``wave``: .npy, [x, y] or [config, x, y];
    with ``planes`` a plane axis before x), as ``_patterns``, intensities
    averaged over the configurations. Saves them as ``output`` (.npy, float32,
    [kx, ky], or [plane, kx, ky]). ``main``: the worker's module, for its
    ``_wave``. Served, so it reports no progress."""
    import numpy as np

    array = main._wave(request)
    planes = bool(request.get("planes"))
    results = [_patterns(array[..., p, :, :] if planes else array, request) for p in range(array.shape[-3] if planes else 1)]
    stack = np.stack([r[0] for r in results]) if planes else results[0][0]
    np.save(request["output"], stack)
    _, k_sampling, angular_sampling, configs = results[0]
    return {"path": request["output"], "shape": list(stack.shape), "k_sampling": k_sampling, "angular_sampling": angular_sampling, "configs": configs}


def cbed(request: dict, main) -> dict:
    """A probe (``energy``, ``semiangle``, ``defocus``, ``cs``, ``c5``, ``c12``,
    ``phi12`` as abTEM's aberrations) at ``position`` (Å) through the model's
    potential (tiled ``tile``), its diffraction pattern to ``max_angle`` mrad
    at the exit (after each of ``exit_planes``, slice indices, if any).
    Frozen phonons: the patterns of the configurations averaged. Saves
    ``patterns.npy`` in ``folder`` (float32, [kx, ky], or [plane, kx, ky]).
    ``main``: the worker's module, for its potential."""
    from pathlib import Path

    import abtem
    import numpy as np

    planes = request.get("exit_planes")
    potential = main._potential(request, tuple(request["tile"]), tuple(planes) if planes else None)
    probe = abtem.Probe(
        energy=request["energy"], semiangle_cutoff=request["semiangle"],
        aberrations={
            "C10": -request["defocus"], "C30": request["cs"], "C50": request["c5"], "C12": request["c12"], "phi12": request["phi12"],
        },
    )
    # ``positions`` (a line); requests from before have one ``position``.
    positions = request.get("positions") or [request["position"]]
    waves = probe.multislice(potential, scan=abtem.CustomScan(positions), max_batch=1)
    patterns = main._compute(waves.diffraction_patterns(max_angle=request["max_angle"]), request["workers"], 0.1, 0.85, "Running multislice")
    # [config, plane, position, kx, ky] without the axes the run has none of.
    array = np.asarray(patterns.array, np.float64)
    configs = main._configs(request)
    if configs:
        array = array.mean(axis=0)
    # Saved as [position, plane, kx, ky]: the position first (none for one), as the stack's frames.
    array = array.squeeze(axis=-3) if len(positions) == 1 else np.moveaxis(array, -3, 0)
    array = array.astype(np.float32)
    np.save(Path(request["folder"]) / "patterns.npy", array)
    return {
        "shape": list(array.shape),
        "configs": configs,
        "k_sampling": [float(s) for s in patterns.sampling],
        "angular_sampling": [float(s) for s in patterns.angular_sampling],
        "gpts": [int(n) for n in potential.gpts],
        "extent": [float(x) for x in potential.extent],
        "slices": len(potential),
        "thicknesses": [float(x) for x in potential.exit_thicknesses] if planes else [],
        "abtem": abtem.__version__,
    }
