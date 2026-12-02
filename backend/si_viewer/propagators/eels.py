"""Spectrum images: background removal, window and element maps, thickness,
and rebinned copies, redone from their source's new data. Their settings are
in eV, so a rebin leaves them; an energy shift (ZLP alignment) moves them
(``made_from["shift"]``)."""

from __future__ import annotations

from ..propagation import Process, register


def _moved(d):
    from ..processing.zlp import round_energy

    shift = d.made_from.get("shift", 0.0)
    return (lambda v: round_energy(v + shift)) if shift else (lambda v: v)


def _outside(d, src, ranges) -> str | None:
    """The first of ``ranges`` (eV, before the shift) outside ``src``'s energy axis."""
    from ..session import DatasetKind

    if src.kind not in (DatasetKind.SPECTRUM, DatasetKind.SPECTRUM_IMAGE):
        return None
    axis = src.signal.axes_manager.signal_axes[0]
    start, end = sorted((axis.offset, axis.offset + axis.scale * axis.size))
    shift = d.made_from.get("shift", 0.0)
    for lo, hi in ranges:
        if hi + shift < start or lo + shift > end:
            return f"{lo + shift:.4g}–{hi + shift:.4g} {axis.units} is outside {src.title}'s energy range"
    return None


def _redo_window(session, d, values) -> None:
    moved = _moved(d)
    session.set_window_map(d, moved(d.window["lo"]), moved(d.window["hi"]))


def _redo_computed(session, d, values) -> None:
    src = session.datasets[d.made_from["id"]]
    signal = session._make_map(src, d.element)
    if signal is None:
        raise ValueError(f"{d.element}'s line is outside {src.title}'s energy range")
    d.replace_signal(signal)


def _redo_background(session, d, values) -> None:
    from ..processing.background import BackgroundOptions

    src = session.datasets[d.made_from["id"]]
    moved = _moved(d)
    old = BackgroundOptions(**d.background)
    options = BackgroundOptions(**{**old.model_dump(), **{
        k: [moved(v) for v in getattr(old, k)] for k in ("background", "signal")}})
    session.replace_background(d, options, session.compute_background(src, options))


def _redo_thickness(session, d, values) -> None:
    from ..processing.thickness import ThicknessOptions

    src = session.datasets[d.made_from["id"]]
    options = ThicknessOptions(**{k: v for k, v in d.thickness.items() if k != "units"})
    if not options.auto:
        options.threshold = _moved(d)(options.threshold)
    session.set_thickness(src, options, session.compute_thickness(src, options))


def _redo_copy(session, d, values) -> None:
    """A rebinned copy made again from its source: its data copied and
    rebinned as before (its title, links and children kept)."""
    from ..session import _rebin_in_place, classify

    src = session.datasets[d.made_from["id"]]
    ops = list(d.ops)
    if any(op.get("op") != "rebin" for op in ops):
        raise ValueError(f"{d.title} was made with other operations than rebinning")
    src.materialise()
    signal = src.loaded_signal.deepcopy()
    signal.metadata.General.title = d.title
    d.replace_signal(signal)
    d.kind = classify(signal)
    d.rebinned, d.zlp_aligned, d.ops = list(src.rebinned), list(src.zlp_aligned), []
    d.copied_at = len(src.ops)
    for op in ops:
        _rebin_in_place(d, op["scale"])


register(Process(
    "window", "Window map", _redo_window, rate=0.002,
    cannot=lambda s, d, src: _outside(d, src, [(d.window["lo"], d.window["hi"])]),
))
register(Process("computed", "Element map", _redo_computed, rate=0.01))
register(Process(
    "background", "Background removal", _redo_background, rate=0.05,
    cannot=lambda s, d, src: _outside(d, src, [tuple(d.background[k]) for k in ("background", "signal")]),
))
register(Process("thickness", "Thickness", _redo_thickness, rate=0.02))


def _redo_with_background(session, d, values) -> None:
    _redo_background(session, session.datasets[d.made_from["id"]], values)


register(Process("background-r", "Background removal", _redo_with_background, follows=True))
register(Process(
    "rebinned", "Rebin (copy)", _redo_copy, rate=0.003,
    cannot=lambda s, d, src: "Made with other operations than rebinning"
    if any(op.get("op") != "rebin" for op in d.ops) else None,
))
