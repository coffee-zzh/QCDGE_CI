# QCDGE_CI — Technical Validation Code

Python code for the technical validation of the **QCDGE_CI** dataset:
data extraction, Molpro/MNDO input generation, statistical analysis, and RMSD
comparison of the re-optimized CI structures against the `Final` structures.

## Environment

Developed with **Python 3.11.10**; a conda environment is recommended (RDKit
and OpenBabel are easier to install there).

```bash
pip install numpy pandas scipy matplotlib seaborn h5py tqdm pyyaml ase
pip install "pysisyphus>=1.0" easydict tabulate
pip install rdkit
# OpenBabel Python bindings: conda install -c conda-forge openbabel
#   (or: pip install openbabel-wheel)
```

- `pysisyphus` — RMSD pipeline only; `easydict` — `gen_input/gen_om2_8_inp.py`;
  `tabulate` — legacy RIC scripts.
- `analyze_bond_types.py` can run without OpenBabel (RDKit fallback detects
  connectivity only).
- External programs: **Molpro** (CAS inputs), **MNDO** (OM2/MRCI inputs),
  `qsub` (edit the copied `qsub_cas.sh` / `qsub_mndo.sh`), and optionally the
  `checkmol` binary at `FunctionalGroups/checkmol/checkmol-0.5b-linux-x86_64`.

## Repository layout

```
QCDGE_CI/
├── extract_data_from_QCDGE_CI.py    # QCDGE_CI HDF5 -> energy / coords / CI parameters
├── extract_data_from_other_hdf5.py  # any HDF5 -> XYZ / JSON
├── ana_*.py, analyze_bond_types.py  # dataset analysis scripts
├── FunctionalGroups/                # fragment catalog + FG search helper
├── gen_input/                       # Molpro / MNDO input generators + configs
└── rmsd/                            # RMSD pipeline (run_all.py, config.yaml)
```

Each molecule is a top-level HDF5 group `<molecule_id>` with `attrs["labels"]`
(atomic numbers) and subgroups `Ground/` and `CI/`, each holding `energy` and
`coordinates` (`Ground/` also has `VEE`; `CI/` holds the parameters `P`, `B`,
`s_g`, `s_h`, `s_G`, `s_H`, `s_T`, `G`, `H`, `S`, with `P_class`/`B_class` as
attributes). `final_all.csv` maps `Index → CompoundType`.

## Data extraction

```bash
# QCDGE_CI format; prompts for state (0=Ground, 1=CI) and property
# (0=energy -> .csv, 1=coordinates -> .xyz, 2=parameters -> .json)
python extract_data_from_QCDGE_CI.py --hdf5_file X.hdf5 --main_path out_dir

# Generic recursive extractor: summary + multi-frame XYZ and/or JSON
python extract_data_from_other_hdf5.py --hdf5_file X.hdf5 --main_path out_dir \
    [--format xyz|json|both|none] [--limit N] [--print_full]
```

Note: the QCDGE_CI script processes only the first 10 groups (`groups[:10]`).

## Input generation (`gen_input/`)

```bash
cd gen_input
python gen_cas_input.py -n 8   # 4 or 8: CAS(4,4)/CAS(8,8) Molpro inputs
python gen_om2_8_inp.py        # MNDO inputs; must run from gen_input/
```

`gen_cas_input.py` samples up to 200 molecules per compound type (seed 42) and
has hard-coded paths in `main()`. `gen_om2_8_inp.py` reads
`configs/path_config.yaml` (paths, qsub) and `configs/opt_config.yaml`
(keywords); it currently processes only the first five indices (`nums[:5]`).

## Dataset analysis

Run each script after setting its `main_path` (placeholder
`Path("real_work_dir")`) to the directory containing the inputs.

| Script | Output |
|--------|--------|
| `ana_composition.py` | per-heavy-atom-count CSVs, `1_element_compostion.json` |
| `ana_compound_type.py` | compound-type distribution SVG/CSV |
| `ana_energy.py` | `CI_VEE_energies.csv`, energy KDE SVGs |
| `ana_functional_groups.py` | FG count pickles, top-25 list |
| `ana_ring_nu.py` | ring-number distribution SVG/CSV |
| `ana_scaffold.py` | Murcko scaffold pickle, images |
| `ana_genertaeTableInlatex.py` | scaffold EPS images + LaTeX rows |
| `analyze_bond_types.py` | bond-length KDE SVGs, bond-data JSON |
| `ana_PMI_contour.py` | PMI/NPR CSV + contour SVG (Ground and CI) |

`ana_composition.py` needs `sub_ana_classify_mol.py`, which is not included in
this repository. `ana_scaffold.py` asks interactively for normal scaffolds or
all-carbon scaffolds.

## RMSD analysis (`rmsd/`)

Computes overall and BOND / BEND / PROPER_DIHEDRAL RMSD for `ci_8_8_all`,
`ci_cas_4` and `ci_cas_8` versus `Final`, then draws distribution figures.
`final_all.csv` is read-only (used only for the CompoundType mapping).

Set `data_root` and all paths in `rmsd/config.yaml` (every input/output is
resolved from it); then:

```bash
cd rmsd
python run_all.py all            # compare -> plots
python run_all.py compare        # compute per-molecule / per-type RMSD
python run_all.py plots          #  3 groups × 4 + 4 combined = 16 KDE figures 
python run_all.py --force all    # ignore caches
```

The molecule list comes from `id_source`: `auto` (default; use a configured
completed list if it exists, else the HDF5 intersection), `hdf5` (always the
intersection), or `completed` (require the list). With `auto`/`hdf5` only the
two HDF5 files and `final_all.csv` are needed. Legacy scripts
(`calc_rmsd_by_type.py`, `ric_pysisyphus/src/*.py`) also read `config.yaml`
(`--config` to override).

Output under `<output_dir>`:

```
ana_rmsd/
├── per_molecule/per_molecule_<name>.csv   Filename, CompoundType, RMSD_overall, BOND, BEND, PROPER_DIHEDRAL
├── summary/average_rmsd_<name>.csv        per-CompoundType averages (incl. All)
├── summary/overall_rmsd_dist_<name>.png   only with make_plots: true
├── figures/<group>_<metric>.svg           16 KDE figures
└── ric_mapping.json                       RIC cache
```

`<name>` is `ci_8_8_all`, `ci_cas_4` or `ci_cas_8`; `<group>` is one of those;
`<metric>` is `overall`, `bond`, `bend`, `dihedral`. Overall/bond RMSD are in
Å; bend/dihedral in degrees (`rad: false`; `rad: true` for radians). Table
precision is `round_digits` (default 3).
