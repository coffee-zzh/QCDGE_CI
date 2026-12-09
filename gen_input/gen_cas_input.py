import argparse
import h5py
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from ase.data import chemical_symbols
import shutil

# ============================================================
#  Atomic numbers (used for electron counting)
# ============================================================
ATOMIC_Z = {'H': 1, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9}


# ============================================================
#  1. Orbital counting - CAS(n_act,n_act)
# ============================================================

def count_orbital(atoms, charge=0, n_act=8):
    """
    Compute the closed-shell and total orbital counts for CAS(n_act,n_act).

    Args:
        atoms: list of str, element symbols
        charge: int, molecular charge (default 0)
        n_act: int, number of active electrons/orbitals, 4 or 8 (default 8)

    Returns:
        closed: number of closed-shell orbitals
        occ: total orbitals (closed + n_act active orbitals)
        n_el: total electron count (used for the wf line)
        nstate: number of states (fixed at 2)
    """
    n_el = sum(ATOMIC_Z.get(a) for a in atoms)
    closed = int((n_el - n_act)/2)
    occ = closed + n_act

    return closed, occ, n_el, 2


# ============================================================
#  2. Write the Molpro input file
# ============================================================

def write_input_file(filepath, atoms, coords, charge=0, basis='6-31g', n_act=8):
    """
    Generate cas_opt.inp (S1/S2 conical-intersection optimization, CAS(n_act,n_act)).
    """
    coords = np.asarray(coords)
    n_atoms = len(atoms)
    closed, occ, n_el, nstate = count_orbital(atoms, charge=charge, n_act=n_act)

    with open(filepath, 'w') as f:
        f.write(f"*** Conical Intersection Optimization CAS({n_act},{n_act})\n")
        f.write("memory,1024,m\n")
        f.write("file,2,wfu\n")
        f.write("gprint,civector;\n")
        f.write("symmetry,nosym;\n")
        f.write(f"basis,{basis};\n")

        # Geometry
        f.write("geomtyp=xyz;\n\n")
        f.write("geometry={\n")
        f.write(f"{'':>10}{n_atoms}\n\n")
        for label, coord in zip(atoms, coords):
            f.write(f"{label:<6}{coord[0]:>16.10f}{coord[1]:>16.10f}{coord[2]:>16.10f}\n")
        f.write("}\n\n")

        # CASSCF
        f.write("{multi\n")
        f.write(f"closed,{closed}\n")
        f.write(f"occ,{occ}\n")
        f.write(f"wf,{n_el},1,0\n")
        f.write(f"state,{nstate}\n")
        f.write("start,2140.2\n")
        f.write("orbital,2140.2\n")
        f.write("CPMCSCF,GRAD,1.1,spin=0.0,record=5101.1\n")
        f.write("CPMCSCF,GRAD,2.1,spin=0.0,record=5102.1\n")
        f.write("cpmcscf,nacm,1.1,2.1,record=5103.1\n")
        f.write("}\n\n")

        # Force blocks
        for record in ['5101.1', '5102.1', '5103.1']:
            f.write("{Force\n")
            f.write(f"SAMC,{record}\n")
            f.write("CONICAL,6100.1\n")
            f.write("}\n\n")

        # Optimization and output
        f.write("optg,startcmd=multi\n\n")
        f.write("put,molden,conical_intersection.molden;orb,2140.2\n")
        f.write("put,xyz\n")


# ============================================================
#  3. Create a calculation directory for one molecule
# ============================================================

def get_initial_input(initial_path, nu, atoms, coords, charge=0, basis='6-31g', n_act=8):
    sub_path = initial_path / str(nu)
    sub_path.mkdir(parents=True, exist_ok=True)

    qsub_file = Path("/media/langroup2024/Smart_Data/zzh/database/review/qsub_cas.sh")
    if qsub_file.exists():
        shutil.copy(qsub_file, sub_path)

    write_input_file(sub_path / "cas_opt.inp", atoms, coords,
                     charge=charge, basis=basis, n_act=n_act)


# ============================================================
#  4. Main workflow
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate Molpro conical-intersection inputs with CAS(4,4) or CAS(8,8)")
    parser.add_argument('-n', '--nact', type=int, default=8, choices=[4, 8],
                        help="size of the active space: 4 for CAS(4,4), 8 for CAS(8,8) (default: 8)")
    args = parser.parse_args()
    n_act = args.nact

    main_path = Path("/media/langroup2024/Smart_Data/zzh/database/review")
    hdf5_file = main_path / "QCDGE_CI_DATA/Final_property.hdf5"
    output_base = main_path / f"ci_cas_{n_act}"
    output_base.mkdir(parents=True, exist_ok=True)
    cal_path = output_base / "cal_path"
    cal_list = output_base / "cal_list.csv"
    csv_file = main_path / "QCDGE_CI_DATA/final_all.csv"

    Compound_TYPES = ['carboacyclic', 'heteroacyclic', 'carbocycles', 'heterocycles', 'heteroaromatics', 'fused carbocycles', 'fused heterocycles', 'aromatics']
    N_PER_TYPE = 200
    RANDOM_SEED = 42

    # ---- Read the CSV and group by CompoundType ----
    df = pd.read_csv(csv_file)
    df['Index'] = df['Index'].astype(str)
    df['CompoundType'] = df['CompoundType'].astype(str)

    # ---- Randomly take 200 molecules per category ----
    rng = np.random.default_rng(RANDOM_SEED)
    sampled_idx = []
    for ct in Compound_TYPES[2:]:
        ct_df = df[df['CompoundType'] == ct]
        n_avail = len(ct_df)
        n_take = min(N_PER_TYPE, n_avail)
        if n_take == 0:
            print(f"  ⚠ Category {ct}: no molecules, skipping")
            continue
        chosen = ct_df['Index'].sample(n=n_take, random_state=rng).tolist()
        sampled_idx.extend(chosen)
        print(f"  {ct:<20} available {n_avail:>6}, sampled {n_take}")

    print(f"\nSampled {len(sampled_idx)} molecules in total")
    print(f"Active space: CAS({n_act},{n_act}) -> {output_base}")

    nums = []
    group_path = []
    with h5py.File(hdf5_file, 'r') as hdf:
        for group in tqdm(sampled_idx, desc="Generating CAS inputs"):
            if group not in hdf:
                print(f"  ⚠ Not found in HDF5: {group}, skipping")
                continue
            grp = hdf[group]
            labels = grp.attrs["labels"]
            atoms = [chemical_symbols[int(z)] for z in labels]
            coords = grp['CI']['coordinates'][()]
            get_initial_input(cal_path, group, atoms, coords, n_act=n_act)
            nums.append(group)
            group_path.append(str(cal_path / str(group)))

    new_df = pd.DataFrame({'Filename': nums, 'Path': group_path})
    if cal_list.exists():
        old_df = pd.read_csv(cal_list)
        combined = pd.concat([old_df, new_df], ignore_index=True) \
                     .drop_duplicates(subset='Filename', keep='last')
    else:
        combined = new_df
    combined.to_csv(cal_list, index=False)
    print(f"Added {len(nums)} molecules this run, "
          f"{len(combined)} in total -> {cal_list}")


if __name__ == "__main__":
    main()

