from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from pysisyphus.constants import ANG2BOHR
from pysisyphus.Geometry import Geometry

# RIC type constants (consistent with config.RIC_TYPES)
BOND = 'BOND'
BEND = 'BEND'
DIHEDRAL = 'PROPER_DIHEDRAL'


# ============================================================
#  1. RIC definition generation (H removed, in-memory)
# ============================================================

def get_ric(symbols: List[str], coords: np.ndarray) -> Dict[str, List[Tuple[int, ...]]]:
    """
    Build the H-free redundant internal coordinate definition from the reference
    structure's symbols and coordinates.

    Args:
        symbols: list of element symbols (case-insensitive)
        coords: (N, 3) coordinates (Angstrom)

    Returns:
        {'BOND': [(i,j), ...], 'BEND': [(i,j,k), ...],
         'PROPER_DIHEDRAL': [(i,j,k,l), ...]}
        Only primitives that do not involve H; deduplicated and sorted
        (same as the pysisyphus version).
    """
    geom = Geometry(symbols, (np.asarray(coords, float) * ANG2BOHR).flatten(),
                    coord_type='redund')
    heavy = {i for i, s in enumerate(symbols) if s.upper() != 'H'}

    ric: Dict[str, set] = {}
    for prim in geom.internal.typed_prims:
        typ = prim[0].name
        idx = tuple(prim[1:])
        if all(i in heavy for i in idx):
            ric.setdefault(typ, set()).add(idx)

    return {k: sorted(v) for k, v in ric.items()}


# ============================================================
#  2. Geometric quantities: bond length / bond angle / dihedral angle
# ============================================================

def bond_length(p1: np.ndarray, p2: np.ndarray) -> float:
    """Bond length between two atoms."""
    return float(np.linalg.norm(np.asarray(p2, float) - np.asarray(p1, float)))


def bond_angle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray,
               rad: bool = False) -> float:
    """
    p1-p2-p3 bond angle. Returns degrees [0, 180] by default; rad=True returns radians [0, pi].
    """
    v1 = np.asarray(p1, float) - np.asarray(p2, float)
    v2 = np.asarray(p3, float) - np.asarray(p2, float)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    cos_angle = np.clip(np.dot(v1 / n1, v2 / n2), -1.0, 1.0)
    angle = np.arccos(cos_angle)
    return angle if rad else np.degrees(angle)


def dihedral_angle(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray,
                   p3: np.ndarray, rad: bool = False) -> float:
    """
    p0-p1-p2-p3 dihedral angle. Returns degrees [-180, 180] by default; rad=True
    returns radians [-pi, pi].
    The sign follows the right-hand rule.
    """
    p0, p1, p2, p3 = (np.asarray(x, float) for x in (p0, p1, p2, p3))
    b1, b2, b3 = p1 - p0, p2 - p1, p3 - p2

    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    n1_norm, n2_norm = np.linalg.norm(n1), np.linalg.norm(n2)
    if n1_norm < 1e-12 or n2_norm < 1e-12:
        return 0.0
    n1 /= n1_norm
    n2 /= n2_norm

    angle = np.arccos(np.clip(np.dot(n1, n2), -1.0, 1.0))
    if np.dot(np.cross(n1, n2), b2) < 0:
        angle = -angle
    return angle if rad else np.degrees(angle)


def wrap_dihedral_angle(delta: float, rad: bool = False) -> float:
    """Wrap a dihedral difference back into [-180, 180] (default, degrees) or [-pi, pi] (rad=True)."""
    if rad:
        return float((delta + np.pi) % (2 * np.pi) - np.pi)
    return float((delta + 180.0) % 360.0 - 180.0)


# ============================================================
#  3. Bond length / bond angle / dihedral angle RMSD by RIC definition
# ============================================================

def compute_ric_rmsd(coords1: np.ndarray, coords2: np.ndarray,
                     ric: Dict[str, List[Tuple[int, ...]]], rad: bool = False
                     ) -> Dict[str, float]:
    """
    For two coordinate sets, compute the RMSD of the per-primitive differences
    using one shared RIC definition.

    Args:
        coords1: (N, 3) reference structure coordinates (Angstrom)
        coords2: (N, 3) compared structure coordinates (Angstrom)
        ric: RIC definition produced by get_ric
        rad: whether bond angles / dihedrals use radians (default False = degrees;
             bond lengths are always in Angstrom)

    Returns:
        {'BOND': rmsd, 'BEND': rmsd, 'PROPER_DIHEDRAL': rmsd} (missing types are omitted)
    """
    c1 = np.asarray(coords1, float)
    c2 = np.asarray(coords2, float)
    out: Dict[str, float] = {}

    bond_sq = []
    for i, j in ric.get(BOND, []):
        r1 = bond_length(c1[i], c1[j])
        r2 = bond_length(c2[i], c2[j])
        bond_sq.append((r1 - r2) ** 2)
    if bond_sq:
        out[BOND] = float(np.sqrt(np.mean(bond_sq)))

    bend_sq = []
    for i, j, k in ric.get(BEND, []):
        a1 = bond_angle(c1[i], c1[j], c1[k], rad=rad)
        a2 = bond_angle(c2[i], c2[j], c2[k], rad=rad)
        bend_sq.append((a1 - a2) ** 2)
    if bend_sq:
        out[BEND] = float(np.sqrt(np.mean(bend_sq)))

    dih_sq = []
    for i, j, k, l in ric.get(DIHEDRAL, []):
        d1 = dihedral_angle(c1[i], c1[j], c1[k], c1[l], rad=rad)
        d2 = dihedral_angle(c2[i], c2[j], c2[k], c2[l], rad=rad)
        wrapped = wrap_dihedral_angle(d1 - d2, rad=rad)
        dih_sq.append(wrapped ** 2)
    if dih_sq:
        out[DIHEDRAL] = float(np.sqrt(np.mean(dih_sq)))

    return out
