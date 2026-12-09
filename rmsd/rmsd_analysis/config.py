from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

# Allowed comparison names (matching the keys under comparisons in config.yaml)
KNOWN_COMPARISONS = ('ci_8_8_all', 'ci_cas_4', 'ci_cas_8')

# RIC types (pysisyphus redundant internal coordinate type names)
RIC_TYPES = ('BOND', 'BEND', 'PROPER_DIHEDRAL')

# Display name of each comparison in figure titles
COMPARISON_TITLES = {
    'ci_8_8_all': 'CI(8,8)-all',
    'ci_cas_4': 'CI-CAS(4)',
    'ci_cas_8': 'CI-CAS(8)',
}

# Distribution figure group order: 4 metrics per group → one SVG per metric,
# 3 groups × 4 = 12 in total
FIGURE_GROUPS = ('ci_cas_4', 'ci_cas_8', 'ci_8_8_all')

# Output subdirectory names
SUBDIR_PER_MOLECULE = 'per_molecule'
SUBDIR_SUMMARY = 'summary'
SUBDIR_FIGURES = 'figures'

# Non-path defaults only. Every filesystem path (data_root, final, comparisons,
# output_dir, legacy, ...) must come from config.yaml -- there are no hardcoded
# dataset locations in the code.
DEFAULT_CONFIG = {
    'data_root': '.',
    'final': {},
    # completed/uncompleted lists are optional and only used when
    # id_source is auto/completed.
    'comparisons': {},
    # Optional paths used by the legacy scripts under ric_pysisyphus/src/.
    'legacy': {},
    'cal_list': None,
    # Where each comparison's molecule list comes from:
    #   auto      - use the completed list when it is configured and exists,
    #               otherwise fall back to the keys shared by the comparison HDF5
    #               and Final_property.hdf5 (no completed file required)
    #   hdf5      - always derive from the two HDF5 files (ignore completed lists)
    #   completed - require and use the configured completed list
    'id_source': 'auto',
    'output_dir': None,
    'rad': False,                # BEND/DIHEDRAL RMSD units: False=degrees (default); True=radians (matches the old pipeline)
    'make_plots': False,         # whether to additionally emit the overall RMSD distribution plot (PNG, overall only)
    'make_figures': True,        # whether to emit the KDE distribution figures for the four metrics of each group (SVG)
    'round_digits': 3,           # decimal places in all output tables / JSON cache
    'overwrite': False,          # True forces recomputation (otherwise existing cache/output is reused)
}


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Recursively merge override into base (returns a new dict)."""
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Load the configuration. When path is None, config.yaml is searched for
    upwards from the call location; it is an error when none is found.

    In the returned config, data_root has been resolved to an absolute Path,
    and every path (final / comparisons / cal_list / output_dir / legacy) is
    resolved against data_root.
    """
    if path is None:
        path = _find_config_file()
        if path is None:
            raise FileNotFoundError(
                'config.yaml not found (searched upwards from the current directory); '
                'create one or pass --config')
    else:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f'config file not found: {path}')

    with open(path, 'r', encoding='utf-8') as f:
        raw = yaml.safe_load(f) or {}

    cfg = _deep_merge(DEFAULT_CONFIG, raw)

    # ---- path resolution ----
    # A relative data_root is resolved against the config file's own directory,
    # so `--config /somewhere/config.yaml` works regardless of the current cwd.
    root = Path(cfg['data_root']).expanduser()
    if not root.is_absolute():
        root = path.parent / root
    root = root.resolve()

    def _abs(rel):
        if rel is None:
            return None
        p = Path(str(rel))
        return p if p.is_absolute() else (root / p)

    cfg['data_root'] = root
    cfg['final'] = {k: _abs(v) for k, v in cfg['final'].items()}
    cfg['cal_list'] = _abs(cfg.get('cal_list'))
    cfg['output_dir'] = _abs(cfg.get('output_dir'))
    cfg['legacy'] = {k: _abs(v) for k, v in (cfg.get('legacy') or {}).items()}
    if cfg.get('synthetic_source_hdf5') is not None:
        cfg['synthetic_source_hdf5'] = _abs(cfg['synthetic_source_hdf5'])

    comparisons = {}
    for name in KNOWN_COMPARISONS:
        if name not in cfg['comparisons']:
            continue
        c = cfg['comparisons'][name]
        comparisons[name] = {k: _abs(v) for k, v in c.items()}
    cfg['comparisons'] = comparisons

    # Convenience: absolute paths of the final files
    cfg['final_hdf5'] = cfg['final'].get('hdf5')
    cfg['final_csv'] = cfg['final'].get('csv')

    return cfg


def _find_config_file() -> Optional[Path]:
    """Search for config.yaml upwards from the current working directory."""
    cur = Path.cwd()
    for p in (cur, *cur.parents):
        cand = p / 'config.yaml'
        if cand.exists():
            return cand
    return None


def validate_config(cfg: Dict[str, Any]) -> None:
    """Check that the required inputs exist; raise a clear error when any is missing.

    Completed lists are optional (id_source: auto / hdf5): only when
    id_source: completed is the configured list required to exist.
    cal_list is not used by the RMSD computation and is not required.
    """
    id_source = str(cfg.get('id_source', 'auto')).lower()

    missing = []
    for label, p in [('Final hdf5', cfg.get('final_hdf5')),
                     ('final_all.csv', cfg.get('final_csv')),
                     ('output_dir', cfg.get('output_dir'))]:
        if p is None:
            missing.append(f'{label}: not set in config.yaml')
        elif label != 'output_dir' and not Path(p).exists():
            missing.append(f'{label}: {p}')
    for name, c in cfg['comparisons'].items():
        hdf5 = c.get('hdf5')
        if hdf5 is None or not Path(hdf5).exists():
            missing.append(f'{name} hdf5: {hdf5}')
        if id_source == 'completed':
            completed = c.get('completed')
            if not completed or not Path(completed).exists():
                missing.append(f'{name} completed: {completed}')

    if id_source not in ('auto', 'hdf5', 'completed'):
        raise ValueError(f"invalid id_source '{cfg.get('id_source')}'; "
                         "expected auto, hdf5 or completed")

    if missing:
        print('[config] the following input files do not exist (if this is the first run on the cluster, check the config.yaml paths):',
              file=sys.stderr)
        for m in missing:
            print(f'  - {m}', file=sys.stderr)
        raise FileNotFoundError('Input files missing; check config.yaml')
