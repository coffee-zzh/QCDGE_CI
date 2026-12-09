from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import pandas as pd

# Atomic number -> element symbol (equivalent to ase.data.chemical_symbols, avoids an extra dependency)
_ELEMENT_SYMBOLS = (
    'H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne', 'Na', 'Mg', 'Al',
    'Si', 'P', 'S', 'Cl', 'Ar', 'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe',
    'Co', 'Ni', 'Cu', 'Zn', 'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr', 'Rb', 'Sr',
    'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn',
    'Sb', 'Te', 'I', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd', 'Pm', 'Sm',
    'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu', 'Hf', 'Ta', 'W',
    'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg', 'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn',
    'Fr', 'Ra', 'Ac', 'Th', 'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf',
    'Es', 'Fm', 'Md', 'No', 'Lr', 'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds',
    'Rg', 'Cn', 'Nh', 'Fl', 'Mc', 'Lv', 'Ts', 'Og',
)


def atomic_numbers_to_symbols(labels: Sequence[int]) -> List[str]:
    """Atomic number array -> list of element symbols."""
    return [_ELEMENT_SYMBOLS[int(i) - 1] for i in labels]


def get_structure_final(hdf: h5py.File, nu: str) -> Tuple[List[str], 'object']:
    """
    Read the symbols and converged CI coordinates of molecule nu from Final_property.hdf5.
    Layout: attrs['labels'] + 'CI/coordinates'.
    Raises KeyError when missing.
    """
    labels = hdf[nu].attrs['labels']
    symbols = atomic_numbers_to_symbols(labels)
    coords = hdf[nu]['CI']['coordinates'][()]
    return symbols, coords


def get_structure_final_ground(hdf: h5py.File, nu: str) -> Tuple[List[str], 'object']:
    """Ground coordinates from Final_property.hdf5 (used to build the RIC definition)."""
    labels = hdf[nu].attrs['labels']
    symbols = atomic_numbers_to_symbols(labels)
    coords = hdf[nu]['Ground']['coordinates'][()]
    return symbols, coords


def get_structure_ci(hdf: h5py.File, nu: str) -> Tuple[List[str], 'object']:
    """
    Read the symbols and converged coordinates of molecule nu from ci_*_property.hdf5.
    Layout: 'labels' + 'coordinates'.
    Raises KeyError when missing.
    """
    labels = hdf[nu]['labels'][()]
    symbols = atomic_numbers_to_symbols(labels)
    coords = hdf[nu]['coordinates'][()]
    return symbols, coords


def hdf5_keys(path: Path) -> List[str]:
    """List the top-level molecule keys of an HDF5 file (deterministic order)."""
    with h5py.File(path, 'r') as f:
        return sorted(f.keys())


def read_id_list(path: Path) -> List[str]:
    """
    Read a "one molecule ID per line" list file (completed/uncompleted lists,
    .dat/.txt both work).

    Handles:
      - a header first line of 'Index CompoundType' / 'Index'
      - a leading sequence number on a line (e.g. '2 Bb000545095 ...')
    The first token of each line is taken as the molecule ID; blank lines are skipped.
    """
    ids: List[str] = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tok = line.split()[0]
            # Skip the header ('Index' or a header line starting with a non-alphanumeric prefix)
            if tok.lower() in ('index', 'filename'):
                continue
            if not (tok[0].isalpha() or tok[0].isdigit()):
                continue
            ids.append(tok)
    return ids


def read_id_set(path: Path) -> set:
    """Set version of read_id_list."""
    return set(read_id_list(path))


def read_cal_list(path: Path) -> List[Tuple[str, str]]:
    """
    Read cal_list.csv and return [(Filename, Path), ...].

    File format (data lines may carry a leading line number):
        Filename,Path
           2 Bb000545095,ci_cas_8/cal_path/Bb000545095
    The last whitespace-separated field before the comma is taken as Filename.
    """
    rows: List[Tuple[str, str]] = []
    with open(path, 'r', encoding='utf-8') as f:
        f.readline()                     # skip the Filename,Path header
        for line in f:
            line = line.strip()
            if not line or ',' not in line:
                continue
            before, p = line.split(',', 1)
            filename = before.split()[-1]
            if not filename:
                continue
            rows.append((filename, p.strip()))
    return rows


def read_compound_type_mapping(csv_path: Path) -> Dict[str, str]:
    """
    Read a CSV with Index and CompoundType columns, returning {Index: CompoundType}.
    Missing/empty CompoundType values are filtered out; column names are stripped.
    """
    df = pd.read_csv(csv_path, dtype=str)
    df.columns = [str(c).strip() for c in df.columns]

    if 'Index' not in df.columns:
        raise ValueError(f'{csv_path} missing Index column, actual columns: {list(df.columns)}')
    if 'CompoundType' not in df.columns:
        raise ValueError(f'{csv_path} missing CompoundType column, actual columns: {list(df.columns)}')

    mapping: Dict[str, str] = {}
    for idx, ct in zip(df['Index'].str.strip(), df['CompoundType'].str.strip()):
        if ct == '' or ct.lower() == 'nan':
            continue
        mapping[idx] = ct
    return mapping
