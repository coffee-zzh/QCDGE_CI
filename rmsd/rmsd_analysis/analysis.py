from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import RIC_TYPES, SUBDIR_PER_MOLECULE, SUBDIR_SUMMARY
from .geometry import compute_rmsd_hdf5
from .internal_coords import compute_ric_rmsd, get_ric
from .io_utils import (get_structure_ci, get_structure_final,
                       get_structure_final_ground, hdf5_keys, read_id_list,
                       read_compound_type_mapping)

logger = logging.getLogger(__name__)

logger = logging.getLogger(__name__)

# Canonical order used when aggregating by CompoundType (same as the old code);
# types not listed here are appended afterwards
COMPOUND_TYPE_ORDER = [
    'carboacyclic', 'heteroacyclic', 'carbocycles', 'heterocycles',
    'heteroaromatics', 'fused carbocycles', 'fused heterocycles', 'aromatics',
]

# Color-vision-safe (colorblind-friendly) categorical palette (from calc_rmsd_by_type.py)
CVD_SAFE_COLORS = ['#E69F00', '#56B4E9', '#009E73', '#F0E442',
                   '#0072B2', '#D55E00', '#CC79A7', '#000000']

PER_MOL_COLS = ['Filename', 'CompoundType', 'RMSD_overall'] + list(RIC_TYPES)


# ============================================================
#  RIC mapping cache
# ============================================================

def _json_to_ric(data: Dict[str, List[List[int]]]) -> Dict[str, List[tuple]]:
    """Convert the list definitions read back from JSON into tuple form for compute_ric_rmsd."""
    return {k: [tuple(v) for v in vlist] for k, vlist in data.items()}


def load_ric_mapping(path: Path) -> Dict[str, Dict[str, List[tuple]]]:
    if not path.exists():
        return {}
    with open(path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    return {nu: _json_to_ric(ric) for nu, ric in raw.items()}


def save_ric_mapping(path: Path, mapping: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(mapping, f, ensure_ascii=False)


def ensure_ric_mapping(cfg: Dict[str, Any], ids: set,
                       ric_mapping_file: Path) -> Dict[str, Dict[str, List[tuple]]]:
    """
    Ensure every molecule to be compared has a RIC definition (built from the Final
    Ground geometry), and cache it to JSON.

    Returns {nu: {'BOND': [(i,j),...], 'BEND': [...], 'PROPER_DIHEDRAL': [...]}}.
    """
    mapping = {} if cfg.get('overwrite') else load_ric_mapping(ric_mapping_file)
    todo = sorted(ids - set(mapping))
    logger.info('RIC mapping: %d molecules cached, %d to generate', len(mapping), len(todo))

    if todo:
        with h5py.File(cfg['final_hdf5'], 'r') as f:
            for nu in tqdm(todo, desc='Build RIC mapping'):
                try:
                    symbols, coords = get_structure_final_ground(f, nu)
                    ric = get_ric(symbols, coords)
                except KeyError:
                    logger.warning('%s: no Ground structure in Final, skipping RIC', nu)
                    continue
                mapping[nu] = ric
        # Incremental write-back: merge the newly generated ones into the cached file
        save_ric_mapping(ric_mapping_file, mapping)
        logger.info('RIC mapping cached to %s (%d molecules)', ric_mapping_file, len(mapping))

    return mapping


# ============================================================
#  Molecule list resolution
# ============================================================

def comparison_ids(cfg: Dict[str, Any], name: str) -> List[str]:
    """
    Return the molecules to compare for one comparison group.

    Resolution follows cfg['id_source']:
      - completed: the configured completed list (must exist)
      - hdf5:      the keys present in both the comparison HDF5 and
                   Final_property.hdf5 -- no completed file needed
      - auto:      the completed list when one is configured and exists;
                   otherwise the HDF5 intersection

    Returns a deterministic, duplicate-free list.
    """
    comp = cfg['comparisons'][name]
    source = str(cfg.get('id_source', 'auto')).lower()
    completed = comp.get('completed')

    if source == 'completed' or (source == 'auto' and completed):
        if completed and Path(completed).exists():
            ids = read_id_list(completed)
            logger.info('[%s] molecule list from completed file %s (%d molecules)',
                        name, completed, len(ids))
            return list(dict.fromkeys(ids))
        if source == 'completed':
            raise FileNotFoundError(
                f'[{name}] id_source=completed but the completed list is missing: {completed}')
        logger.info('[%s] completed list %s not found, deriving molecules from HDF5',
                    name, completed)

    final_ids = set(hdf5_keys(cfg['final_hdf5']))
    ci_ids = hdf5_keys(comp['hdf5'])
    ids = [nu for nu in ci_ids if nu in final_ids]
    n_missing = len(ci_ids) - len(ids)
    logger.info('[%s] molecule list from HDF5: %d molecules '
                '(%d in the comparison HDF5 have no Final structure)',
                name, len(ids), n_missing)
    return ids


# ============================================================
#  Per-comparison computation
# ============================================================

def compare_comparison(cfg: Dict[str, Any], name: str,
                       ric_mapping: Dict[str, Dict[str, List[tuple]]],
                       ) -> Dict[str, Any]:
    """
    Compute the comparison named by name (ci_8_8_all / ci_cas_4 / ci_cas_8):
      the CI structure of Final_property.hdf5 vs the converged structure of that ci.

    Returns:
        dict(name, per_molecule DataFrame, skipped Counter)
    """
    comp = cfg['comparisons'][name]
    ids = comparison_ids(cfg, name)
    type_map = read_compound_type_mapping(cfg['final_csv'])

    logger.info('[%s] comparing %d molecules, computing ...', name, len(ids))

    records: List[Dict[str, Any]] = []
    skipped: Counter = Counter()
    n_ric_na = 0

    with h5py.File(cfg['final_hdf5'], 'r') as f_final, \
         h5py.File(comp['hdf5'], 'r') as f_ci:
        for nu in tqdm(ids, desc=f'{name}'):
            try:
                sym_final, coords_final = get_structure_final(f_final, nu)
                sym_ci, coords_ci = get_structure_ci(f_ci, nu)
            except KeyError:
                skipped['structure_missing'] += 1
                continue

            if sym_final != sym_ci:
                skipped['atom_order_mismatch'] += 1
                continue

            rmsd, _, info = compute_rmsd_hdf5(sym_final, sym_ci,
                                              coords_final, coords_ci)
            if rmsd is None:
                skipped['heavy_atom_count_mismatch'] += 1
                continue

            row: Dict[str, Any] = {
                'Filename': nu,
                'CompoundType': type_map.get(nu, 'unknown'),
                'RMSD_overall': round(float(rmsd), cfg['round_digits']),
            }

            ric = ric_mapping.get(nu)
            if ric:
                val = compute_ric_rmsd(coords_final, coords_ci, ric, rad=cfg['rad'])
                for k in RIC_TYPES:
                    row[k] = round(val.get(k, float('nan')), cfg['round_digits'])
            else:
                for k in RIC_TYPES:
                    row[k] = float('nan')
                n_ric_na += 1
            records.append(row)

    per_mol = pd.DataFrame(records, columns=PER_MOL_COLS)
    logger.info('[%s] computed %d molecules; skips: %s; %d without RIC definition',
                name, len(per_mol), dict(skipped), n_ric_na)

    return {'name': name, 'per_molecule': per_mol, 'skipped': skipped}


# ============================================================
#  Aggregation by CompoundType
# ============================================================

def summarize_by_type(per_mol: pd.DataFrame) -> pd.DataFrame:
    """Per-molecule table -> mean by CompoundType. Columns: CompoundType, N, RMSD_overall, BOND, BEND, PROPER_DIHEDRAL"""
    rows = []
    types = list(COMPOUND_TYPE_ORDER) + \
            sorted(set(per_mol['CompoundType']) - set(COMPOUND_TYPE_ORDER))
    for ct in types:
        sub = per_mol[per_mol['CompoundType'] == ct]
        row: Dict[str, Any] = {'CompoundType': ct, 'N': len(sub)}
        for c in ('RMSD_overall',) + RIC_TYPES:
            vals = pd.to_numeric(sub[c], errors='coerce').dropna()
            row[c] = float(vals.mean()) if len(vals) else None
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_all(per_mol: pd.DataFrame) -> pd.DataFrame:
    """Append an All row (mean over all molecules) to the by-type summary."""
    df = summarize_by_type(per_mol)
    row = {'CompoundType': 'All', 'N': len(per_mol)}
    for c in ('RMSD_overall',) + RIC_TYPES:
        vals = pd.to_numeric(per_mol[c], errors='coerce').dropna()
        row[c] = float(vals.mean()) if len(vals) else None
    return pd.concat([df, pd.DataFrame([row])], ignore_index=True)


# ============================================================
#  Distribution plots
# ============================================================

PLOT_SERIES_COLORS = {
    'CI-CAS(4)': '#0072B2',
    'CI-CAS(8)': '#D55E00',
    'CAS minimum': '#009E73',
    'CI(8,8)-all': '#CC79A7',
}


def normalized_kde(values: Any, points: int = 300) -> Tuple[np.ndarray, np.ndarray]:
    """Compute a peak-normalized KDE; the returned density has a maximum of 1."""
    from scipy.stats import gaussian_kde

    vals = pd.to_numeric(pd.Series(values), errors='coerce').to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 2:
        return np.array([]), np.array([])

    lo, hi = float(vals.min()), float(vals.max())
    span = hi - lo
    if span <= np.finfo(float).eps * max(1.0, abs(lo), abs(hi)):
        width = max(abs(lo) * 0.05, 1e-6)
        x = np.linspace(lo - width, hi + width, points)
        y = np.exp(-0.5 * ((x - lo) / (width / 4.0)) ** 2)
    else:
        margin = span * 0.05
        x = np.linspace(max(0.0, lo - margin), hi + margin, points)
        try:
            y = gaussian_kde(vals)(x)
        except np.linalg.LinAlgError:
            return np.array([]), np.array([])

    peak = float(np.max(y))
    if not np.isfinite(peak) or peak <= 0:
        return np.array([]), np.array([])
    return x, y / peak


def plot_rmsd_distributions(datasets: Mapping[str, pd.DataFrame],
                            save_path: Path, rad: bool = False) -> None:
    """Compare the overall/BOND/BEND/DIHEDRAL distributions of the four datasets in a 2x2 subplot."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    angle_unit = 'rad' if rad else 'deg'
    metrics = (
        ('RMSD_overall', 'Overall RMSD', 'Å'),
        ('BOND', 'Bond RMSD', 'Å'),
        ('BEND', 'Bend RMSD', angle_unit),
        ('PROPER_DIHEDRAL', 'Proper dihedral RMSD', angle_unit),
    )
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, (column, title, unit) in zip(axes.flat, metrics):
        for label, df in datasets.items():
            x, density = normalized_kde(df[column])
            if len(x):
                ax.plot(x, density, lw=2.2,
                        color=PLOT_SERIES_COLORS.get(label),
                        label=f'{label} (n={pd.to_numeric(df[column], errors="coerce").notna().sum()})')
        ax.set_title(title, fontsize=14)
        ax.set_xlabel(f'{title} ({unit})', fontsize=12)
        ax.set_ylabel('Normalized density', fontsize=12)
        ax.set_ylim(0, 1.05)
        ax.grid(axis='y', alpha=0.25)
        ax.legend(fontsize=9, framealpha=0.9)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=400, bbox_inches='tight')
    plt.close(fig)
    logger.info('Normalized RMSD distribution figure written: %s', save_path)


def plot_overall_rmsd_by_type(per_mol: pd.DataFrame, save_path: Path) -> None:
    """Kernel density curves of the overall RMSD by CompoundType (reusing the style of calc_rmsd_by_type)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde

    types = sorted(per_mol['CompoundType'].unique())
    fig, ax = plt.subplots(figsize=(18, 10))
    for i, ct in enumerate(types):
        color = CVD_SAFE_COLORS[i % len(CVD_SAFE_COLORS)]
        rmsds = per_mol.loc[per_mol['CompoundType'] == ct, 'RMSD_overall'].dropna().values
        if len(rmsds) >= 3:
            kde = gaussian_kde(rmsds)
            x = np.linspace(rmsds.min(), rmsds.max(), 200)
            ax.plot(x, kde(x), color=color, lw=2.5, label=f'{ct} (n={len(rmsds)})')

    ax.set_xlabel('RMSD (Å)', fontsize=14)
    ax.set_ylabel('Density', fontsize=14)
    ax.set_title('Overall RMSD Distribution by CompoundType', fontsize=16)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=12, framealpha=0.9)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=400, bbox_inches='tight')
    plt.close(fig)
    logger.info('Distribution figure written: %s', save_path)


# ============================================================
#  Paths and caching
# ============================================================

def per_molecule_path(cfg: Dict[str, Any], name: str) -> Path:
    return cfg['output_dir'] / SUBDIR_PER_MOLECULE / f'per_molecule_{name}.csv'


def summary_path(cfg: Dict[str, Any], name: str) -> Path:
    return cfg['output_dir'] / SUBDIR_SUMMARY / f'average_rmsd_{name}.csv'


def load_per_molecule(cfg: Dict[str, Any], name: str) -> Optional[pd.DataFrame]:
    p = per_molecule_path(cfg, name)
    if not p.exists():
        return None
    return pd.read_csv(p, dtype={'Filename': str})


def run_comparison(cfg: Dict[str, Any], name: str,
                   ric_mapping: Dict[str, Dict[str, List[tuple]]],
                   force: bool = False) -> pd.DataFrame:
    """
    Compute and write a single comparison to disk; if a per_molecule result already
    exists and a recomputation is not forced, reuse it directly.
    Returns: per_molecule DataFrame
    """
    cached = load_per_molecule(cfg, name)
    if cached is not None and not force:
        logger.info('[%s] reusing existing results: %s', name, per_molecule_path(cfg, name))
        return cached

    result = compare_comparison(cfg, name, ric_mapping)
    write_comparison_outputs(cfg, result)
    return result['per_molecule']


# ============================================================
#  Writing outputs to disk
# ============================================================

def write_comparison_outputs(cfg: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Path]:
    """Write the results of a single comparison into output_dir (per_molecule / summary / optional plot)."""
    name = result['name']
    out = cfg['output_dir']
    (out / SUBDIR_PER_MOLECULE).mkdir(parents=True, exist_ok=True)
    (out / SUBDIR_SUMMARY).mkdir(parents=True, exist_ok=True)

    float_fmt = f'%.{int(cfg.get("round_digits", 3))}f'
    p_pmol = per_molecule_path(cfg, name)
    result['per_molecule'].to_csv(p_pmol, index=False, float_format=float_fmt)

    summary = summarize_all(result['per_molecule'])
    p_sum = summary_path(cfg, name)
    summary.to_csv(p_sum, index=False, float_format=float_fmt)

    paths = {'per_molecule': p_pmol, 'summary': p_sum}

    if cfg.get('make_plots'):
        plot_path = p_sum.parent / f'overall_rmsd_dist_{name}.png'
        plot_overall_rmsd_by_type(result['per_molecule'], plot_path)
        paths['plot'] = plot_path

    logger.info('[%s] written: %s / %s', name, p_pmol, p_sum)
    return paths
