"""Crystal structures (CIFs) as orix phases, the way pyxem takes them: a
diffpy.structure read by its CIF parser, with the space group, for diffsims'
template simulation and orix's orientation and phase maps."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

# Where a structure dataset keeps its CIF (the placeholder signal's metadata).
CIF_ITEM = "Sample.structure.cif"
NAME_ITEM = "Sample.structure.name"


class StructureError(ValueError):
    """A CIF that can't be read, in plain English."""


def _read_cif(text: str, name: str):
    """The whole cell of the CIF ``text`` (a diffpy ``Structure``), its
    positions as in the file, and its space group's number (None: not given)."""
    from diffpy.structure.parsers import p_cif

    parser = p_cif.P_cif()
    try:
        structure = parser.parse(text)
    except Exception as e:  # diffpy raises several types for a bad file
        raise StructureError(f"{name} can't be read as a CIF: {e}") from None
    if structure is None or len(structure) == 0:
        raise StructureError(f"{name} has no atoms")
    return structure, getattr(getattr(parser, "spacegroup", None), "number", None)


def phase_from_cif(text: str, name: str):
    """The orix ``Phase`` of the CIF ``text`` (as ``Phase.from_cif``). Its
    atoms' ``xyz`` are along orix's axes: in a cell without right angles they
    are not the fractional positions of the file (``_read_cif``)."""
    from orix.crystal_map import Phase

    structure, space_group = _read_cif(text, name)
    return Phase(name, space_group, structure=structure)


def structure_signal(path: str | Path):
    """A placeholder signal holding the CIF at ``path`` (read once to check it)."""
    import hyperspy.api as hs

    path = Path(path)
    text = path.read_text(errors="replace")
    phase_from_cif(text, path.stem)
    signal = hs.signals.BaseSignal(np.zeros(1, dtype=np.uint8))
    signal.metadata.General.title = path.stem
    signal.metadata.set_item(CIF_ITEM, text)
    signal.metadata.set_item(NAME_ITEM, path.stem)
    return signal


def is_structure(signal) -> bool:
    return signal.metadata.has_item(CIF_ITEM)


def phase_of(signal):
    """The orix ``Phase`` of a structure dataset's signal."""
    return phase_from_cif(signal.metadata.get_item(CIF_ITEM), signal.metadata.get_item(NAME_ITEM) or "phase")


def _formula(composition: dict[str, float]) -> str:
    """Reduced formula, elements in the CIF's order (counts divided by their
    greatest common divisor when whole)."""
    counts = list(composition.values())
    if all(abs(c - round(c)) < 1e-6 for c in counts):
        g = np.gcd.reduce([int(round(c)) for c in counts]) or 1
        counts = [round(c) / g for c in counts]
    fmt = lambda n: "" if abs(n - 1) < 1e-6 else (f"{n:g}")
    return "".join(f"{e}{fmt(n)}" for e, n in zip(composition, counts))


def structure_info(signal) -> dict:
    """What the Info tab and the structure view show: ``name``, ``formula``,
    ``spacegroup`` (number, symbol), ``point_group``, ``crystal_system``,
    ``cell`` (a, b, c in Å; α, β, γ in degrees), ``composition`` (atoms per
    cell, by occupancy) and ``sites`` (element, fractional xyz, occupancy)."""
    phase = phase_of(signal)
    s, _ = _read_cif(signal.metadata.get_item(CIF_ITEM), phase.name)
    composition: Counter = Counter()
    for atom in s:
        composition[atom.element] += float(atom.occupancy)
    group = phase.space_group
    return {
        "name": phase.name,
        "formula": _formula(dict(composition)),
        "spacegroup": {"number": int(group.number), "symbol": str(group.short_name)} if group is not None else None,
        "point_group": phase.point_group.name if phase.point_group is not None else None,
        "crystal_system": getattr(group, "crystal_system", None) if group is not None else None,
        "cell": [round(float(x), 5) for x in s.lattice.abcABG()],
        "composition": {k: round(v, 4) for k, v in composition.items()},
        "sites": [
            {"element": a.element, "xyz": [round(float(x), 5) for x in a.xyz], "occupancy": round(float(a.occupancy), 4)}
            for a in s
        ],
    }


# ---------- a CIF from a list of atoms ----------


def _symmetry_operation(rotation, translation) -> str:
    """A symmetry operation as a CIF writes it (``-y,x-y,1/3+z``)."""
    from fractions import Fraction

    parts = []
    for row, shift in zip(rotation, translation):
        shift = Fraction(float(shift) % 1).limit_denominator(24) % 1
        part = str(shift) if shift else ""
        for factor, axis in zip(row, "xyz"):
            if factor:
                part += ("-" if factor < 0 else "+" if part else "") + axis
        parts.append(part)
    return ",".join(parts)


def symmetric_cif(lattice, positions, elements, name: str, symprec: float = 0.1, comments=()) -> str:
    """The CIF of a crystal given as plain atoms: ``lattice`` (a, b, c as rows,
    Å), fractional ``positions`` and ``elements``. spglib finds the symmetry
    within ``symprec`` (Å), and the CIF holds the conventional cell, the space
    group with its operations, and one atom of each site."""
    import spglib
    from ase.data import atomic_numbers, chemical_symbols
    from ase.geometry import cell_to_cellpar

    unknown = sorted({e for e in elements if e not in atomic_numbers})
    if unknown:
        raise StructureError(f"{name} has an unknown element: {', '.join(unknown)}")
    atoms = (np.asarray(lattice, float), np.asarray(positions, float), [atomic_numbers[e] for e in elements])
    try:
        cell = spglib.standardize_cell(atoms, to_primitive=False, no_idealize=False, symprec=symprec)
        # The cell now has its symmetry exactly: looked for loosely again, one it
        # only nearly has could be found, and readers would add or merge atoms.
        symmetry = spglib.get_symmetry_dataset(cell, symprec=1e-3) if cell is not None else None
    except spglib.SpglibError:
        symmetry = None
    if symmetry is None:
        raise StructureError(f"The symmetry of {name} can't be found")
    lattice, positions, numbers = cell
    cellpar = cell_to_cellpar(lattice)
    lines = [
        *(f"# {c}" for c in comments),
        f"data_{name.replace(' ', '_')}",
        *(f"_cell_length_{k} {v:.6f}" for k, v in zip("abc", cellpar[:3])),
        *(f"_cell_angle_{k} {v:.6f}" for k, v in zip(("alpha", "beta", "gamma"), cellpar[3:])),
        f"_space_group_name_H-M_alt '{symmetry.international}'",
        f"_space_group_IT_number {symmetry.number}",
        "loop_",
        "_space_group_symop_operation_xyz",
        *(f"'{_symmetry_operation(r, t)}'" for r, t in zip(symmetry.rotations, symmetry.translations)),
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_site_occupancy",
    ]
    for n, i in enumerate(np.unique(symmetry.equivalent_atoms), 1):
        element = chemical_symbols[numbers[i]]
        lines.append(f"{element}{n} {element} " + " ".join(f"{x:.8f}" for x in positions[i]) + " 1")
    return "\n".join(lines) + "\n"


# ---------- the atoms to draw (the abTEM plugin's reader, with ASE) ----------

# Atoms are drawn at this fraction of their covalent radius.
DRAWN_RADIUS = 0.45
# Fractional coordinates this close to 0 are on a cell boundary.
BOUNDARY = 1e-4


def structure_atoms(signal) -> dict:
    """The unit cell to draw from a Structure's CIF: ``cell`` (a, b, c as
    Cartesian vectors, Å); ``atoms`` with ``symbol``, ``frac``, ``xyz`` and
    ``site`` per drawn atom, atoms on a cell boundary repeated on the opposite
    side; ``sites``, the occupancy of each site; ``elements``, the colour,
    drawn radius and covalent radius (Å) of each element."""
    import io
    from itertools import product

    import ase.io
    from ase.data import atomic_numbers, covalent_radii
    from ase.data.colors import jmol_colors

    name = signal.metadata.get_item(NAME_ITEM) or "structure"
    try:
        atoms = ase.io.read(io.StringIO(signal.metadata.get_item(CIF_ITEM)), format="cif", index=0)
    except Exception as e:  # ASE raises many types for a bad file
        raise StructureError(f"{name} can't be read as a CIF: {e}") from None
    cell = atoms.cell.array
    frac = np.mod(np.round(atoms.get_scaled_positions(wrap=True), 8), 1.0)
    symbols = atoms.get_chemical_symbols()
    occupancy = atoms.info.get("occupancy") or {}
    kinds = atoms.arrays.get("spacegroup_kinds", atoms.get_tags())

    drawn_symbols, drawn_frac, drawn_site = [], [], []
    for i, f in enumerate(frac):
        shifts = [(0, 1) if x < BOUNDARY else (0,) for x in f]
        for shift in product(*shifts):
            drawn_symbols.append(symbols[i])
            drawn_frac.append(f + shift)
            drawn_site.append(i)
    drawn = np.array(drawn_frac)
    sites = [
        {k: float(v) for k, v in (occupancy.get(str(int(kind))) or {symbols[i]: 1.0}).items()}
        for i, kind in enumerate(kinds)
    ]
    names = sorted({e for site in sites for e in site} | set(symbols))
    return {
        "cell": cell.round(6).tolist(),
        "atoms": {
            "symbol": drawn_symbols,
            "frac": drawn.round(6).tolist(),
            "xyz": (drawn @ cell).round(6).tolist(),
            "site": drawn_site,
        },
        "sites": sites,
        "elements": {
            e: {
                "color": [round(float(c), 4) for c in jmol_colors[atomic_numbers[e]]],
                "radius": round(float(covalent_radii[atomic_numbers[e]]) * DRAWN_RADIUS, 4),
                "covalent": round(float(covalent_radii[atomic_numbers[e]]), 4),
            }
            for e in names
        },
    }
