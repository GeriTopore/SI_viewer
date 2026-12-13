"""Reading crystal structures with ASE."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from io import BytesIO
from itertools import product
from pathlib import Path

import numpy as np

# Atoms are drawn at this fraction of their covalent radius.
DRAWN_RADIUS = 0.45
# Fractional coordinates this close to 0 are on a cell boundary.
BOUNDARY = 1e-4
# Fractional coordinates this close are the same site (ASE's ``symprec``).
SAME_SITE = 1e-3


class StructureError(ValueError):
    """A structure that can't be read, in plain English."""


def read_cif(path: str | Path):
    """The first structure of the CIF at ``path``, as ASE reads it. The atoms
    are shared between calls: don't change them."""
    path = Path(path)
    try:
        return _parse_cif(path.read_bytes())
    except Exception as e:  # ASE raises many types for a bad file
        raise StructureError(f"{path.name} can't be read as a CIF: {e}") from None


@lru_cache(maxsize=4)
def _parse_cif(data: bytes):
    import ase.io
    from ase.io.cif import parse_cif

    block = next((b for b in parse_cif(BytesIO(data)) if b.has_structure()), None)
    if block is None:
        return ase.io.read(BytesIO(data), format="cif", index=0)  # for its error
    atoms = _listed_atoms(block)
    return block.get_atoms() if atoms is None else atoms


def _listed_atoms(block):
    """The atoms of a CIF block that lists every one of them: no symmetry but
    the identity, and full occupancy. None for any other. ASE compares each
    site with all the others, which takes hours for tens of thousands."""
    from scipy.spatial import cKDTree

    occupancies = block.get("_atom_site_occupancy")
    if block.get_cell().rank != 3 or (occupancies is not None and any(x != 1 for x in occupancies)):
        return None
    group = block.get_spacegroup(True)
    operations = group.get_symop()
    if len(operations) != 1 or not np.array_equal(operations[0][0], np.eye(3)) or np.any(operations[0][1]):
        return None
    atoms = block.get_unsymmetrized_structure()
    frac = atoms.get_scaled_positions(wrap=False) % 1.0
    # Sites listed twice, as on opposite faces of the cell: the first is kept.
    keep = np.ones(len(atoms), bool)
    for i, j in sorted(cKDTree(frac % 1.0, boxsize=1.0).query_pairs(SAME_SITE, p=np.inf)):
        if atoms.numbers[i] != atoms.numbers[j]:
            return None
        if keep[i]:
            keep[j] = False
    atoms.pbc = True
    atoms.set_scaled_positions(frac)
    atoms.set_array("spacegroup_kinds", np.arange(len(atoms)))
    atoms.info["spacegroup"] = group
    return atoms[keep]


def structure_atoms(path: str | Path) -> dict:
    """The unit cell to draw from the CIF at ``path``: ``cell`` (a, b, c as
    Cartesian vectors, Å); ``atoms`` with ``symbol``, ``frac``, ``xyz`` and
    ``site`` per drawn atom, atoms on a cell boundary repeated on the opposite
    side; ``sites``, the occupancy of each site; ``elements``, the colour,
    drawn radius and covalent radius (Å) of each element."""
    from ase.data import atomic_numbers, covalent_radii
    from ase.data.colors import jmol_colors

    atoms = read_cif(path)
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


def read_structure(path: str | Path) -> dict:
    """What the tree and the Structure tab show of the CIF at ``path``:
    ``formula`` (None with mixed sites), ``atoms`` (sites in the cell),
    ``composition`` (element -> atoms per cell, by occupancy), ``cell``
    (a, b, c in Å; α, β, γ in degrees), ``spacegroup`` and ``mixed_sites``."""
    atoms = read_cif(path)
    if len(atoms) == 0:
        raise StructureError(f"{Path(path).name} has no atoms")

    occupancy = atoms.info.get("occupancy") or {}
    composition: Counter = Counter()
    mixed = set()
    # ASE keys the occupancies by the site's kind in the asymmetric unit.
    kinds = atoms.arrays.get("spacegroup_kinds", atoms.get_tags())
    for symbol, kind in zip(atoms.get_chemical_symbols(), kinds):
        site = occupancy.get(str(int(kind)))
        if not site:
            composition[symbol] += 1.0
            continue
        for element, fraction in site.items():
            composition[element] += float(fraction)
        if len(site) > 1 or any(abs(float(f) - 1) > 1e-6 for f in site.values()):
            mixed.add(int(kind))

    group = atoms.info.get("spacegroup")
    return {
        "formula": None if mixed else atoms.get_chemical_formula("metal"),
        "atoms": len(atoms),
        "composition": {k: round(v, 4) for k, v in sorted(composition.items())},
        "cell": [round(float(x), 5) for x in atoms.cell.cellpar()],
        "spacegroup": {"number": int(group.no), "symbol": str(group.symbol)} if group is not None else None,
        "mixed_sites": len(mixed),
    }
