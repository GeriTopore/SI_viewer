"""A cross-section of a stack through depth: the mean of a region's pixels
along a direction in the image, per slice, as an image of distance across ×
depth (the 2D view of a depth stack; the 3D view's Mean, orthographic)."""

from __future__ import annotations

import numpy as np

# Slices averaged at a time (bounds the copy of the selected pixels).
CHUNK = 64


def depth_section(
    stack: np.ndarray,
    scale: tuple[float, float],
    across: tuple[float, float],
    slab: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, float]:
    """``stack`` ([slice, row, column], a region) averaged along the image
    direction perpendicular to ``across``: [slice, position], positions one
    pixel (``scale``: (x, y) per pixel) apart along ``across`` (a unit
    vector, (along columns, along rows)). ``slab`` (nx, ny, lo, hi)
    keeps the pixels with lo ≤ n·r ≤ hi, r from the region's centre in axis
    units. A position no pixel falls in is NaN. Also returns the step: a
    pixel's size along ``across``."""
    planes, height, width = stack.shape
    sx, sy = scale
    x = (np.arange(width) + 0.5 - width / 2) * sx
    y = (np.arange(height) + 0.5 - height / 2) * sy
    X, Y = np.meshgrid(x, y)
    keep = np.ones((height, width), bool)
    if slab is not None:
        nx, ny, lo, hi = slab
        d = nx * X + ny * Y
        keep = (d >= lo) & (d <= hi)
    if not keep.any():
        raise ValueError("The slab misses the region")
    # A pixel's size along ``across``: neighbours land one bin apart, none left empty.
    step = float(np.hypot(across[0] * sx, across[1] * sy))
    u = (across[0] * X + across[1] * Y)[keep]
    k = np.floor((u - u.min()) / step + 1e-9).astype(np.intp)
    m = int(k.max()) + 1
    order = np.argsort(k, kind="stable")
    ks = k[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    bins = ks[starts]
    counts = np.bincount(k, minlength=m)[bins]
    pixels = np.flatnonzero(keep.ravel())[order]
    out = np.full((planes, m), np.nan, np.float32)
    flat = stack.reshape(planes, -1)
    for p in range(0, planes, CHUNK):
        sums = np.add.reduceat(np.asarray(flat[p:p + CHUNK, pixels], np.float64), starts, axis=1)
        out[p:p + CHUNK, bins] = sums / counts
    return out, step
