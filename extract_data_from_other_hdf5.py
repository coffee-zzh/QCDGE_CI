import argparse
import json
from pathlib import Path

import numpy as np
import h5py
from tqdm import tqdm
from ase.data import chemical_symbols


def iter_structure_groups(node, path=""):
    """Walk the HDF5 tree and yield (path, group) for groups with labels and coordinates."""
    if not isinstance(node, h5py.Group):
        return
    if "labels" in node and "coordinates" in node:
        yield path, node
        return
    for key in node:
        child_path = f"{path}/{key}" if path else key
        yield from iter_structure_groups(node[key], child_path)


def read_structure(group):
    """Read one group and return (symbols, atomic-number list, coordinates)."""
    labels = np.asarray(group["labels"][()], dtype=int).ravel()
    coordinates = np.asarray(group["coordinates"][()], dtype=float)
    symbols = [chemical_symbols[int(z)] for z in labels]
    return symbols, labels.tolist(), coordinates


def dataset_value(dataset):
    """Convert a single dataset to a JSON-friendly value."""
    data = dataset[()]
    if isinstance(data, bytes):
        return data.decode('utf-8')
    array = np.asarray(data)
    if array.ndim == 0:
        value = array.item()
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    return array.tolist()


def read_extra_datasets(group):
    """Read every dataset except labels/coordinates; nested groups use 'group/name' keys."""
    extra = {}
    for key in group:
        node = group[key]
        if isinstance(node, h5py.Dataset):
            if key in ('labels', 'coordinates'):
                continue
            extra[key] = dataset_value(node)
        elif isinstance(node, h5py.Group):
            for sub_key, value in read_extra_datasets(node).items():
                extra[f"{key}/{sub_key}"] = value
    return extra


def print_summary(hdf5_file, limit=5, full=False):
    """Print the group count and expand the first `limit` groups.

    With full=False vectors are previewed by their first 3 values; with
    full=True the complete vectors are printed. Note: this only affects the
    terminal output; JSON output is always complete.
    """
    if full:
        np.set_printoptions(threshold=np.inf, linewidth=np.inf)
    with h5py.File(hdf5_file, "r") as hdf:
        groups = list(hdf.keys())
        print(f"HDF5: {hdf5_file}")
        print(f"Groups: {len(groups)}")
        for path, group in list(iter_structure_groups(hdf))[:limit]:
            symbols, labels, coordinates = read_structure(group)
            print(f"  {path}: {len(symbols)} atoms")
            print(f"    labels: {labels}")
            print(f"    symbols: {symbols}")
            print(f"    coordinates:\n{coordinates}")
            extra = read_extra_datasets(group)
            if extra:
                print(f"    extra datasets:")
                for name, value in extra.items():
                    if isinstance(value, list):
                        if full:
                            print(f"      {name}: len {len(value)}, "
                                  f"values {value}")
                        else:
                            preview = np.asarray(value).ravel()[:3].tolist()
                            print(f"      {name}: len {len(value)}, "
                                  f"first {preview}")
                    else:
                        print(f"      {name}: {value}")


def save_to_xyz(hdf5_file, xyz_file, limit=None):
    """Write all structures to one multi-frame XYZ file; with limit, only the first limit."""
    count = 0
    with h5py.File(hdf5_file, "r") as hdf, open(xyz_file, "w") as f:
        for path, group in tqdm(iter_structure_groups(hdf), desc="Writing xyz"):
            if limit is not None and count >= limit:
                break
            symbols, _, coordinates = read_structure(group)
            f.write(f"{len(symbols)}\n")
            f.write(f"Group: {path}\n")
            for symbol, xyz in zip(symbols, coordinates):
                f.write(f"{symbol} {xyz[0]:.10f} {xyz[1]:.10f} {xyz[2]:.10f}\n")
            count += 1
    return count


def save_to_json(hdf5_file, json_file, limit=None):
    """Write all structures to a JSON list; with limit, only the first limit."""
    records = []
    with h5py.File(hdf5_file, "r") as hdf:
        for path, group in tqdm(iter_structure_groups(hdf), desc="Writing json"):
            if limit is not None and len(records) >= limit:
                break
            symbols, labels, coordinates = read_structure(group)
            record = {
                "Index": path,
                "labels": labels,
                "symbols": symbols,
                "coordinates": coordinates.tolist(),
            }
            record.update(read_extra_datasets(group))
            records.append(record)
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)
        f.write("\n")
    return len(records)


def main():
    parser = argparse.ArgumentParser(
        description='Extract labels/coordinates from a CAS HDF5 file')
    parser.add_argument('--hdf5_file', type=Path, required=True,
                        help='Path to the HDF5 file')
    parser.add_argument('--main_path', type=Path, default=None,
                        help='Output directory, default is the HDF5 file parent')
    parser.add_argument('--format', choices=('xyz', 'json', 'both', 'none'),
                        default='both',
                        help='Output format; none = only print the summary, '
                             'default both')
    parser.add_argument('--limit', type=int, default=None,
                        help='Only extract/summarize the first N structures')
    parser.add_argument('--print_full', action='store_true',
                        help='Print complete vectors in the console summary '
                             '(default: first 3 values only). JSON output is '
                             'always complete regardless of this flag.')
    args = parser.parse_args()

    limit = args.limit if args.limit is not None and args.limit > 0 else None
    suffix = f"_first{limit}" if limit is not None else ""

    hdf5_file = args.hdf5_file
    if not hdf5_file.is_file():
        raise SystemExit(f'HDF5 file not found: {hdf5_file}')

    out_dir = args.main_path or hdf5_file.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = hdf5_file.stem

    print_summary(hdf5_file, limit=limit or 5, full=args.print_full)

    if args.format in ('xyz', 'both'):
        xyz_file = out_dir / f"{stem}{suffix}.xyz"
        count = save_to_xyz(hdf5_file, xyz_file, limit=limit)
        print(f"Wrote {count} structures -> {xyz_file}")

    if args.format in ('json', 'both'):
        json_file = out_dir / f"{stem}{suffix}.json"
        count = save_to_json(hdf5_file, json_file, limit=limit)
        print(f"Wrote {count} structures -> {json_file}")


if __name__ == "__main__":
    main()

    # command line
    # python extract_cas_hdf5.py --hdf5_file input_hdf5_file_path --main_path save_dir_path --format json --print_full

