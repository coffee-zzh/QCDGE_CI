from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from .analysis import load_per_molecule, per_molecule_path
from .config import COMPARISON_TITLES, FIGURE_GROUPS, SUBDIR_FIGURES

logger = logging.getLogger(__name__)

# Metric column → (file name slug, plot title, whether the unit varies with rad)
# BEND/DIHEDRAL units are decided by cfg['rad'] (deg/rad); bond and overall are always Å
METRIC_COLUMNS = (
    ('RMSD_overall', 'overall', 'Overall RMSD', False),
    ('BOND', 'bond', 'Bond RMSD', False),
    ('BEND', 'bend', 'Bend RMSD', True),
    ('PROPER_DIHEDRAL', 'dihedral', 'Proper dihedral RMSD', True),
)

# Curve colors (by metric): overall RMSD purple, bond/bend/dihedral green
OVERALL_COLOR = '#C8B9D6'
INTERNAL_COLOR = '#A9D6B5'
SERIES_COLORS = {
    'RMSD_overall': OVERALL_COLOR,
    'BOND': INTERNAL_COLOR,
    'BEND': INTERNAL_COLOR,
    'PROPER_DIHEDRAL': INTERNAL_COLOR,
}
# Neutral grays: label/tick text, and the axis frame
MUTED_INK = '#555555'
AXIS_INK = '#BBBBBB'

# Combined CAS(4) vs CAS(8) figure styles: CAS(4) dashed green, CAS(8) solid pink
COMBINED_GROUPS = ('ci_cas_4', 'ci_cas_8')
COMBINED_STYLES = {
    'ci_cas_4': {'color': '#94C584', 'linestyle': '--', 'alpha': 0.6},
    'ci_cas_8': {'color': '#F1C0C0', 'linestyle': '-', 'alpha': 1.0},
}

# X-axis upper limits (by metric slug). The ci_8_8_all distribution is an order of
# magnitude tighter than the two CAS groups, so a narrower window is needed to see
# its shape; the other three groups share the DEFAULT set.
XLIM_MAX_DEFAULT = {
    'overall': 2.0,
    'bond': 1.5,
    'bend': 50.0,
    'dihedral': 80.0,
}
XLIM_MAX_BY_GROUP = {
    'ci_8_8_all': {
        'overall': 1.0,
        'bond': 0.5,
        'bend': 16.0,
        'dihedral': 50.0,
    },
}

# Y-axis is normalized so that the peak = 1, for easy visual comparison across groups
YLIM_TOP = 1.05


def xlim_max(group: str, slug: str) -> float:
    """X-axis upper limit for this metric in this group."""
    return XLIM_MAX_BY_GROUP.get(group, {}).get(slug, XLIM_MAX_DEFAULT[slug])


# ============================================================
#  KDE
# ============================================================

def kde_curve(values: Any, xmax: float,
              points: int = 500) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Gaussian kernel density estimation of values.

    The grid is laid down over the *visible* window -- the intersection of the data
    range and [0, xmax] -- not over the whole data range. Anything outside xmax is
    clipped away before drawing, so a grid spanning the full range would spend most
    of its points on a region no one sees (ci_8_8_all bond: data reaches 2.14 but
    the window stops at 0.5, leaving only 111 of 500 points visible).

    `points` is the resolution of that grid only: the density function is identical
    for any value, but matplotlib draws it as a polyline, so too coarse a grid
    leaves visible facets where the curve bends sharply.

    Returns:
        (x, density, n): n is the number of valid values. When there are fewer
        than 2 values, or all values are identical (degenerate, kernel density
        not estimable), empty arrays are returned and the caller falls back to
        annotating the values only.
    """
    from scipy.stats import gaussian_kde

    vals = pd.to_numeric(pd.Series(values), errors='coerce').to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    n = int(vals.size)
    if n < 2:
        return np.array([]), np.array([]), n

    lo, hi = float(vals.min()), float(vals.max())
    span = hi - lo
    margin = span * 0.05 if span > 0 else max(abs(lo) * 0.05, 1e-6)
    # visible window = data range ∩ [0, xmax]; every grid point lands on screen
    x_lo = max(0.0, lo - margin)
    x_hi = min(float(xmax), hi + margin)
    if x_hi <= x_lo:
        return np.array([]), np.array([]), n
    x = np.linspace(x_lo, x_hi, points)
    try:
        y = gaussian_kde(vals)(x)
    except np.linalg.LinAlgError:      # all values identical → singular covariance
        return np.array([]), np.array([]), n
    if not np.all(np.isfinite(y)):
        return np.array([]), np.array([]), n
    return x, y, n


# ============================================================
#  Single plot
# ============================================================

def plot_metric_kde(per_mol: pd.DataFrame, column: str, slug: str,
                    metric_title: str, unit: str, group: str,
                    save_path: Path) -> Path:
    """Plot the KDE distribution of one metric for one group and save it as SVG
    (x-axis clipped per group, y-axis normalized so the peak is 1)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    group_title = COMPARISON_TITLES.get(group, group)
    xmax = xlim_max(group, slug)

    values = pd.to_numeric(per_mol[column], errors='coerce').dropna()
    x, density, n = kde_curve(values, xmax)
    color = SERIES_COLORS.get(column, OVERALL_COLOR)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    if len(x):
        peak = float(density.max()) if density.size else 0.0
        if peak > 0:
            density = density / peak           # y-axis normalization: curve peak = 1
        ax.fill_between(x, 0.0, density, color=color, alpha=0.45, lw=0)
        # thin, smooth outline: round caps/joins and antialiasing keep the curve
        # free of visible corners at this line width
        ax.plot(x, density, color=color, lw=1.4,
                solid_capstyle='round', solid_joinstyle='round',
                antialiased=True)

    # ---- axis styling ----
    # The x-axis is labelled by quantity and unit only; the metric is not repeated
    # here (metric_title stays in the signature as part of the metric spec tuple).
    ax.set_xlabel(f'RMSD ({unit})', fontsize=12)
    ax.set_ylabel('Normalized density', fontsize=12)
    ax.set_axisbelow(True)
    ax.set_xlim(0.0, xmax)
    ax.set_ylim(0.0, YLIM_TOP)
    # all four spines visible, in the same neutral gray
    for side in ('top', 'right', 'left', 'bottom'):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(AXIS_INK)
    ax.tick_params(colors=MUTED_INK, labelsize=10)

    if not len(x):
        ax.text(0.5, 0.5, 'Degenerate values — kernel density not estimable',
                transform=ax.transAxes, ha='center', va='center',
                fontsize=11, color=MUTED_INK)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    # svg.fonttype stays at the matplotlib default 'path': text is converted to
    # outlines so rendering is consistent across machines
    fig.savefig(save_path, format='svg', bbox_inches='tight')
    plt.close(fig)
    return save_path


# ============================================================
#  Batch generation
# ============================================================

def metric_specs(cfg: Dict[str, Any]) -> List[Tuple[str, str, str, str]]:
    """List of (column, slug, title, unit); BEND/DIHEDRAL units follow cfg['rad']."""
    angle_unit = 'rad' if cfg['rad'] else 'deg'
    return [(col, slug, title, angle_unit if angle_dep else 'Å')
            for col, slug, title, angle_dep in METRIC_COLUMNS]


def figure_dataframes(cfg: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    """Fetch the per-molecule table of each comparison group in FIGURE_GROUPS order."""
    tables: Dict[str, pd.DataFrame] = {}
    for name in FIGURE_GROUPS:
        df = load_per_molecule(cfg, name)
        if df is None:
            raise FileNotFoundError(
                f'Missing per-molecule results for {name} ({per_molecule_path(cfg, name)}); '
                f'run compare first')
        tables[name] = df
    return tables


def figure_path(cfg: Dict[str, Any], group: str, slug: str) -> Path:
    return cfg['output_dir'] / SUBDIR_FIGURES / f'{group}_{slug}.svg'


def combined_figure_path(cfg: Dict[str, Any], slug: str) -> Path:
    return cfg['output_dir'] / SUBDIR_FIGURES / f'ci_cas_4_vs_ci_cas_8_{slug}.svg'


def plot_combined_metric_kde(tables: Dict[str, pd.DataFrame], column: str,
                             slug: str, metric_title: str, unit: str,
                             save_path: Path) -> Path:
    """Overlay the CAS(4) and CAS(8) KDE curves of one metric in a single SVG."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    xmax = xlim_max(COMBINED_GROUPS[0], slug)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    for group in COMBINED_GROUPS:
        values = pd.to_numeric(tables[group][column], errors='coerce').dropna()
        x, density, n = kde_curve(values, xmax)
        if not len(x):
            continue
        peak = float(density.max()) if density.size else 0.0
        if peak > 0:
            density = density / peak           # curve peak = 1
        style = COMBINED_STYLES[group]
        ax.plot(x, density, color=style['color'], linestyle=style['linestyle'],
                alpha=style['alpha'], lw=1.8,
                label=COMPARISON_TITLES.get(group, group),
                solid_capstyle='round', solid_joinstyle='round',
                dash_capstyle='round', antialiased=True)

    ax.set_xlabel(f'RMSD ({unit})', fontsize=12)
    ax.set_ylabel('Normalized density', fontsize=12)
    ax.set_axisbelow(True)
    ax.set_xlim(0.0, xmax)
    ax.set_ylim(0.0, YLIM_TOP)
    for side in ('top', 'right', 'left', 'bottom'):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(AXIS_INK)
    ax.tick_params(colors=MUTED_INK, labelsize=10)
    ax.legend(frameon=False, fontsize=10)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, format='svg', bbox_inches='tight')
    plt.close(fig)
    return save_path


def generate_combined_figures(cfg: Dict[str, Any]) -> List[Path]:
    """Generate one combined CAS(4) vs CAS(8) KDE SVG for each of the four metrics."""
    tables = {name: load_per_molecule(cfg, name) for name in COMBINED_GROUPS}
    for name, df in tables.items():
        if df is None:
            raise FileNotFoundError(
                f'Missing per-molecule results for {name} ({per_molecule_path(cfg, name)}); '
                f'run compare first')

    paths: List[Path] = []
    for column, slug, metric_title, unit in metric_specs(cfg):
        paths.append(plot_combined_metric_kde(
            tables, column, slug, metric_title, unit,
            combined_figure_path(cfg, slug)))
        logger.info('Combined distribution figure written: %s', paths[-1])
    return paths


def generate_figures(cfg: Dict[str, Any]) -> List[Path]:
    """Generate one KDE SVG for each of the four metrics of every comparison
    group plus the combined CAS(4) vs CAS(8) overlay figures, and return the
    list of written paths (3 groups × 4 + 1 combined set × 4 = 16)."""
    out_dir = cfg['output_dir'] / SUBDIR_FIGURES
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: List[Path] = []
    for name, df in figure_dataframes(cfg).items():
        for column, slug, metric_title, unit in metric_specs(cfg):
            paths.append(plot_metric_kde(df, column, slug, metric_title, unit,
                                         name, figure_path(cfg, name, slug)))
            logger.info('Distribution figure written: %s', paths[-1])
    paths.extend(generate_combined_figures(cfg))
    return paths
