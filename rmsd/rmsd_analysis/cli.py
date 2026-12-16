from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

from .analysis import (comparison_ids, ensure_ric_mapping, load_per_molecule,
                       run_comparison, summary_path)
from .config import (KNOWN_COMPARISONS, SUBDIR_FIGURES, load_config,
                     validate_config)
from .plots import generate_figures

logger = logging.getLogger(__name__)


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    # pysisyphus enables DEBUG on its own logger; keep the RIC build output readable
    logging.getLogger('pysisyphus').setLevel(logging.WARNING)


def run_compare(cfg: Dict[str, Any], names: List[str], force: bool) -> None:
    """Features 1+2: compute the RMSD of the given (by default all) comparisons."""
    need = [n for n in names
            if force or load_per_molecule(cfg, n) is None]
    done = [n for n in names if n not in need]

    ric_mapping: Dict[str, Any] = {}
    if need:
        ids: set = set()
        for n in need:
            ids |= set(comparison_ids(cfg, n))
        ric_file = cfg['output_dir'] / 'ric_mapping.json'
        ric_mapping = ensure_ric_mapping(cfg, ids, ric_file)

    for n in done:
        logger.info('[%s] results already present, skipping (use --force to recompute)', n)
    for n in need:
        run_comparison(cfg, n, ric_mapping, force=force)

    # Print the summaries
    for n in names:
        p = summary_path(cfg, n)
        if p.exists():
            print(f'\n===== {n} summary by CompoundType =====')
            print(p.read_text(encoding='utf-8'))


def run_plots(cfg: Dict[str, Any]) -> None:
    """
    Generate one KDE distribution SVG for each of the four RMSD
    metrics of every comparison group, plus combined CAS(4) vs CAS(8)
    overlay figures for the same four metrics.

    Groups: ci_cas_4 / ci_cas_8 / ci_8_8_all
    Metrics: RMSD_overall / BOND / BEND / PROPER_DIHEDRAL
    3 groups × 4 + 4 combined = 16 in total, written to <output_dir>/figures/.
    """
    paths = generate_figures(cfg)
    fig_dir = cfg['output_dir'] / SUBDIR_FIGURES
    print(f'\n{len(paths)} KDE distribution figures (SVG) written: {fig_dir}')
    for p in paths:
        print(f'  - {p.name}')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description='RMSD-only pipeline: compute ci_8_8_all / ci_cas_4 / ci_cas_8 vs Final '
                    'RMSD and draw distribution figures (final_all.csv is read-only)',
    )
    parser.add_argument('--config', type=Path, default=None,
                        help='path to config.yaml (searched upward by default)')
    parser.add_argument('--force', action='store_true',
                        help='ignore existing cache/output and force recomputation')
    parser.add_argument('--id-source', choices=['auto', 'hdf5', 'completed'],
                        default=None,
                        help="override config.yaml's id_source; 'hdf5' runs without "
                             'any completed list (molecule list = HDF5 intersection)')
    sub = parser.add_subparsers(dest='command', required=True)

    sub.add_parser('compare', help='compute the RMSD of each comparison group')
    sub.add_parser('plots', help='generate KDE distribution SVGs for the four metrics of each group (16)')
    sub.add_parser('all', help='run compare → plots in order')

    args = parser.parse_args(argv)
    setup_logging()

    cfg = load_config(args.config)
    if args.id_source is not None:
        cfg['id_source'] = args.id_source
    validate_config(cfg)
    cfg['overwrite'] = cfg['overwrite'] or args.force

    # only the comparison groups actually defined in config.yaml
    names = [n for n in KNOWN_COMPARISONS if n in cfg['comparisons']]
    if not names:
        raise ValueError('config.yaml defines no comparison groups under comparisons:')

    if args.command == 'compare':
        run_compare(cfg, names, force=args.force)
    elif args.command == 'plots':
        run_plots(cfg)
    elif args.command == 'all':
        run_compare(cfg, names, force=args.force)
        run_plots(cfg)

    return 0


if __name__ == '__main__':
    sys.exit(main())
