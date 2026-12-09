import os
import shutil
import pandas as pd
import h5py
import numpy as np
import random
import argparse
import subprocess
import yaml
import json
from easydict import EasyDict
from rdkit import Chem
from rdkit.Chem import AllChem
from ase.data import chemical_symbols
from pathlib import Path
from tqdm import tqdm


def write_input_file(filepath, labels, coords):
    config_data = config_data = os.path.join(os.getcwd(), "configs/opt_config.yaml")
    with open(config_data, 'r') as f:
        config = EasyDict(yaml.safe_load(f))
        opt_params = config.LN_opt_params
        for key, value in opt_params.items():
            if isinstance(value, float):
                opt_params[key] = f"{value:.5f}"
            elif isinstance(value, int):
                opt_params[key] = f"{value}"
    input_str = ""
    with open(filepath, 'w') as f:
        items = list(opt_params.items())
        
        for i in range(0,len(items),5):
            group = dict(items[i:i+5])
            group_str = " ".join(f"{key}={value}"for key,value in group.items())
            input_str += group_str

            if len(group)% 5 == 0:
                input_str += " + \n"
        input_str += "\n"
        f.write(input_str)
        f.write(f"\n{len(coords)}\n")

        for label, coord in zip(labels, coords):
            f.write(f"{label}\t{float(coord[0]):.5f}\t1\t{float(coord[1]):.5f}\t1\t{float(coord[2]):.5f}\t1\n")
        f.write("0     0.0000000000 0     0.0000000000 0     0.0000000000 0\n")
        f.write("   1 2\n")
        f.write("   0.00010 1.00000\n")
        f.write("   0\n\n")


def get_initial_input( initial_path, nu, atoms, coords, qsub_path):
    """
    Description:
    
    Parameters:
        initial_path: path to save the input files
        nu: index of the molecule
        atoms: list of atoms in the molecule
    Returns:
        None
    """
  
    sub_input_path = f'{initial_path}/{nu}'
    os.makedirs(sub_input_path, exist_ok=True)
    output_dir = sub_input_path
    shutil.copy(qsub_path, output_dir)
    write_input_file(f"{sub_input_path}/input.inp", atoms, coords)

if __name__ == '__main__':
    
    config_path = config_path = os.path.join(os.getcwd(), "configs/path_config.yaml")
    with open(config_path, 'r') as f:
        config = EasyDict(yaml.safe_load(f))
    input_file = config.Data.extract_data.input_files
    hdf5_file = config.Data.extract_data.hdf5_file 
    initial_path = config.Data.save_data.main_path
    qsub_path = config.Data.qsub_file
    

    os.makedirs(initial_path, exist_ok=True)
    cal_list = config.Data.save_data.cal_list

    nums = pd.read_csv(input_file)['Index']
    nums_new = []
    
    with h5py.File(hdf5_file, 'r') as f:
        for nu in tqdm(nums[:5], desc='Processing groups'):
            print(f"Group: {nu}")
            all_data = f[nu]
            atoms = all_data.attrs["labels"]
            CI_data = all_data['CI']
            coords = CI_data['coordinates'][()]
            nums_new.append(nu)
            get_initial_input( initial_path, nu, atoms, coords, qsub_path)
            

    np.savetxt(cal_list,nums_new,delimiter='', fmt='%s')
   

