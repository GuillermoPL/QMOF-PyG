"""
Build the CGCNN dataset for QMOF-14482 (the de-duplicated subset of the
Rosen et al. 2021 paper) from the shared QMOF v5 zip, and optionally compare
it with another CGCNN dataset folder built from the same data.

The zip is only read. Needed files are extracted to WORK_DIR.

Usage:
  python build_qmof_v5.py QMOF_V5_ZIP WORK_DIR OUT_DIR ATOM_INIT_JSON [COMPARE_DIR]
"""
import csv
import math
import os
import re
import shutil
import sys
import zipfile

import numpy as np
from ase.io import iread, read, write

zip_path, work, out, atom_init = sys.argv[1:5]
compare = sys.argv[5] if len(sys.argv) > 5 else None
P = 'qmof_database/optimized_structures/'
files = {'refcodes': P + 'opt-refcodes.csv', 'bandgaps': P + 'opt-bandgaps.csv',
         'xyz': P + 'opt-geometries.xyz', 'subset': P + 'subsets/QMOF-14482-refcodes.csv'}

os.makedirs(work, exist_ok=True)
with zipfile.ZipFile(zip_path) as z:
    for key, name in files.items():
        dest = os.path.join(work, os.path.basename(name))
        if not os.path.exists(dest):
            with z.open(name) as src, open(dest, 'wb') as dst:
                shutil.copyfileobj(src, dst)
        files[key] = dest


def names(path):
    text = open(path, encoding='utf-8-sig').read()
    return [t.strip() for t in re.split(r'[,\n\r]+', text) if t.strip()]


refs = names(files['refcodes'])
subset = names(files['subset'])
if subset and subset[0].lower() == 'refcode':
    subset = subset[1:]
subset_set = set(subset)
print(f'{len(refs)} refcodes, {len(subset)} in QMOF-14482 subset')
if len(refs) != len(set(refs)):
    sys.exit('ERROR: duplicate refcodes in opt-refcodes.csv')
if len(subset) != len(subset_set) or not subset_set <= set(refs):
    sys.exit('ERROR: subset has duplicates or names not in opt-refcodes.csv')

gaps = {}
for r in csv.DictReader(open(files['bandgaps'], encoding='utf-8-sig')):
    try:
        v = float(r['BG_PBE'])
    except (ValueError, KeyError):
        continue
    if not math.isnan(v):
        gaps[r['refcode'].strip()] = v

os.makedirs(out, exist_ok=True)
n_frames, kept, no_gap = 0, 0, 0
structs = {}
with open(os.path.join(out, 'id_prop.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    for name, atoms in zip(refs, iread(files['xyz'], index=':', format='extxyz')):
        n_frames += 1
        if name not in subset_set:
            continue
        if name not in gaps:
            no_gap += 1
            continue
        write(os.path.join(out, name + '.cif'), atoms)
        w.writerow([name, repr(gaps[name])])
        structs[name] = (atoms.numbers.copy(), atoms.cell.cellpar(), atoms.get_scaled_positions())
        kept += 1
        if kept % 1000 == 0:
            print(f'  written {kept} CIFs', flush=True)
if n_frames != len(refs):
    sys.exit(f'ERROR: {n_frames} structures in XYZ but {len(refs)} refcodes')
shutil.copy(atom_init, os.path.join(out, 'atom_init.json'))
print(f'Wrote {kept} CIFs + id_prop.csv to {out} ({no_gap} subset MOFs without BG_PBE)', flush=True)


def load_other(n):
    b = read(os.path.join(compare, n + '.cif'))
    return n, b.numbers.copy(), b.cell.cellpar(), b.get_scaled_positions(), b.cell.array


if compare:
    from multiprocessing import Pool
    other = {r[0].strip(): float(r[1]) for r in csv.reader(open(os.path.join(compare, 'id_prop.csv')))}
    mine = {n: gaps[n] for n in structs}
    print(f'\nComparison with {compare}', flush=True)
    print(f'  MOFs: {len(mine)} here, {len(other)} there, {len(set(mine) & set(other))} in common')
    print(f'  only here: {len(set(mine) - set(other))}, only there: {len(set(other) - set(mine))}')
    common = sorted(set(mine) & set(other))
    print(f'  band gaps differing by > 1e-6 eV: {sum(abs(mine[n] - other[n]) > 1e-6 for n in common)}', flush=True)
    bad_n, bad_formula, max_cell, max_pos, unordered, done = 0, 0, 0., 0., 0, 0
    ncpu = int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))
    with Pool(ncpu) as pool:
        for n, bnum, bpar, bpos, bcell in pool.imap_unordered(load_other, common, chunksize=20):
            done += 1
            if done % 2000 == 0:
                print(f'  compared {done}/{len(common)}', flush=True)
            anum, apar, apos = structs[n]
            if len(anum) != len(bnum):
                bad_n += 1
                continue
            if sorted(anum) != sorted(bnum):
                bad_formula += 1
                continue
            max_cell = max(max_cell, float(np.abs(apar - bpar).max()))
            if list(anum) == list(bnum):
                d = apos - bpos
                d -= np.round(d)
                max_pos = max(max_pos, float(np.linalg.norm(d @ bcell, axis=1).max()))
            else:
                unordered += 1
    print(f'  different atom count: {bad_n}, different formula: {bad_formula}')
    print(f'  max lattice-parameter difference: {max_cell:.2e} (Angstrom or degrees)')
    print(f'  max atomic-position difference: {max_pos:.2e} Angstrom '
          f'({unordered} MOFs skipped because atoms are listed in another order)')
