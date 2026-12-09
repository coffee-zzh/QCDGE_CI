import h5py
import json
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from ase.data import chemical_symbols
import argparse

PARAMETER_KEYS = ("P", "B", "s_g", "s_h", "s_G", "s_H", "s_T", "P_class", "B_class", "G", "H", "S")
ATTRIBUTE_SOURCES = {"P_class": "P", "B_class": "B"}


def extract_data_from_hdf5_file(hdf5_file,subgroup,energy_file,coord_file,parameter_file):
    """
    Extract data(energy, coordinates or CI parameters) from hdf5 file and save to csv, xyz or json file.
    """
    property_type = ["energy", "coordinates", "parameters"]
    property_choose = int(input("Choose 0 for energy, 1 for coordinates, 2 for CI parameters: "))
    property = property_type[property_choose]
    parameter_writer = ParameterJsonWriter(parameter_file) if property == "parameters" else None
    with h5py.File(hdf5_file, 'r') as hdf:
        groups =list(hdf.keys())
        for group in tqdm(groups[:10], desc="Processing groups"):
            group_data = hdf[group]
            labels = group_data.attrs["labels"]
            atoms = [chemical_symbols[atomic_number] for atomic_number in labels]
            subgroup_data = group_data[subgroup]
            if property == "parameters":
                record = build_parameter_record(group,subgroup,subgroup_data)
                if record is not None:
                    parameter_writer.write(record)
                continue
            data = subgroup_data[property][()]
            if isinstance(data, bytes):
                data = data.decode('utf-8')
            if property == "energy":
                energy = data
                save_energy_to_csv(group,subgroup,energy,energy_file)
            elif property == "coordinates":
                coordinates = data
                save_data_to_xyz(coordinates, atoms, group, coord_file)

    if parameter_writer is not None:
        parameter_writer.close()

def save_data_to_xyz(coordinates, atoms,group_name,filename):
        num_atoms = len(coordinates)
        with open(filename, 'a') as f:
            f.write(f"{num_atoms}\n")
            f.write(f"Group: {group_name}\n")
            for i in range(num_atoms):
                f.write(f"{atoms[i]} {coordinates[i, 0]} {coordinates[i, 1]} {coordinates[i, 2]}\n")

def save_energy_to_csv(group,subgroup,energy,filename):
    with open(filename, 'a') as f:
        f.write(f"{group},{subgroup},{energy}\n")


def parameter_value(data):
    """Convert one hdf5 dataset (scalar or vector) to a JSON-friendly value."""
    if isinstance(data, bytes):
        return data.decode('utf-8')
    array = np.asarray(data, dtype=float)
    if array.ndim == 0:
        value = float(array)
        return value if np.isfinite(value) else None
    return array.ravel().tolist()


def parameter_attribute(subgroup_data,key):
    """Read P_class/B_class, which are stored as attrs on the P/B datasets."""
    source = ATTRIBUTE_SOURCES.get(key)
    if source is None or source not in subgroup_data:
        return None
    value = subgroup_data[source].attrs.get(key)
    if isinstance(value, bytes):
        value = value.decode('utf-8')
    return value


def build_parameter_record(group,subgroup,subgroup_data):
    """Collect the CI parameters of one group as a dict (None if empty)."""
    record = {"group": group, "subgroup": subgroup}
    found = False
    for key in PARAMETER_KEYS:
        if key in subgroup_data:
            record[key] = parameter_value(subgroup_data[key][()])
            found = True
        elif key in ATTRIBUTE_SOURCES:
            value = parameter_attribute(subgroup_data, key)
            if value is not None:
                record[key] = value
                found = True
    if not found:
        print(f"[Warning] {group}/{subgroup} has no CI parameters, skipped")
        return None
    return record


class ParameterJsonWriter:
    """Stream records into a JSON array without holding them all in memory."""
    def __init__(self, filename):
        self.file = open(filename, 'w', encoding='utf-8')
        self.file.write('[\n')
        self.first = True

    def write(self, record):
        if not self.first:
            self.file.write(',\n')
        json.dump(record, self.file, ensure_ascii=False)
        self.first = False

    def close(self):
        self.file.write('\n]\n')
        self.file.close()


def extract_data_from_QCDGE_CI():
    parser = argparse.ArgumentParser(description='Extract data from hdf5 file')
    parser.add_argument('--hdf5_file', type=Path, help='Path to the hdf5 file')
    parser.add_argument('--main_path', type=Path, help='Path to the main directory')
    args = parser.parse_args()
    hdf5_file = args.hdf5_file
    main_path = args.main_path
    subgroups=["Ground", "CI"]
    choose = int(input("Choose 0 for Ground state properties, 1 for CI state properties: "))
    energy_file = main_path / f"energy_{subgroups[choose]}.csv"
    coord_file = main_path / f"coords_{subgroups[choose]}.xyz"
    parameter_file = main_path / f"parameters_{subgroups[choose]}.json"
    extract_data_from_hdf5_file(hdf5_file,subgroups[choose],energy_file,coord_file,parameter_file)

if __name__ == "__main__":
    extract_data_from_QCDGE_CI()

    #command line
    #python extract_QCDGE_CI_data.py --hdf5_file input_hdf5_file_path --main_path save_dir_path

