from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


def kabsch_align(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """
    Kabsch algorithm: compute the rotation matrix that aligns P onto Q
    (minimizing ||P@R - Q||_F).

    Args:
        P: (N, 3) source coordinates (already centered)
        Q: (N, 3) target coordinates (already centered)

    Returns:
        R: (3, 3) rotation matrix
    """
    H = P.T @ Q
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Handle reflection (ensure a right-handed system)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    return R


def compute_rmsd(P: np.ndarray, Q: np.ndarray, align: bool = True
                 ) -> Tuple[float, Optional[np.ndarray], np.ndarray]:
    """
    Compute the RMSD between two point sets (with centroid translation,
    optional Kabsch alignment).

    Args:
        P: (N, 3) source coordinates
        Q: (N, 3) target coordinates
        align: whether to apply Kabsch alignment first

    Returns:
        rmsd: float, RMSD in Angstrom
        R: (3, 3) rotation matrix (None when align=False)
        P_aligned: (N, 3) aligned source coordinates (back in the target centroid frame)
    """
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)

    if P.shape != Q.shape:
        raise ValueError(f"coordinate shape mismatch: P {P.shape}, Q {Q.shape}")

    p_center = P.mean(axis=0)
    q_center = Q.mean(axis=0)
    p_centered = P - p_center
    q_centered = Q - q_center

    R = None
    if align:
        R = kabsch_align(p_centered, q_centered)
        p_aligned = p_centered @ R
    else:
        p_aligned = p_centered

    diff = p_aligned - q_centered
    rmsd = float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))

    return rmsd, R, p_aligned + q_center


def remove_hydrogens(symbols: List[str], coords: np.ndarray
                     ) -> Tuple[List[str], np.ndarray]:
    """Remove all hydrogen atoms; return heavy-atom symbols and coordinates."""
    coords = np.asarray(coords, dtype=float)
    mask = [s.upper() != 'H' for s in symbols]
    return [s for s, m in zip(symbols, mask) if m], coords[mask]


def compute_rmsd_hdf5(symbols1: List[str], symbols2: List[str],
                      coords1: np.ndarray, coords2: np.ndarray,
                      align: bool = True
                      ) -> Tuple[Optional[float], Optional[List[str]], Optional[dict]]:
    """
    Compute the Kabsch RMSD after removing H (assumes both structures share atom order).

    Args:
        symbols1, symbols2: list of str, atom symbols
        coords1, coords2: (N, 3) array, atom coordinates
        align: whether to apply Kabsch alignment

    Returns:
        (rmsd, heavy_symbols, info); returns (None, None, None) when the heavy-atom
        counts differ after H removal.
        info = {R, aligned_coords1, coords2, n_heavy_atoms}
    """
    h_symbols1, h_coords1 = remove_hydrogens(symbols1, coords1)
    h_symbols2, h_coords2 = remove_hydrogens(symbols2, coords2)

    if len(h_symbols1) != len(h_symbols2):
        return None, None, None

    rmsd, R, aligned_coords1 = compute_rmsd(h_coords1, h_coords2, align=align)

    info = {
        'R': R,
        'aligned_coords1': aligned_coords1,
        'coords2': h_coords2,
        'n_heavy_atoms': len(h_symbols1),
    }

    return rmsd, h_symbols1, info
