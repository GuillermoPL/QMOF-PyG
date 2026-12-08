"""
Build a CGCNN-ready dataset folder from the QMOF Database (figshare zip).

Output folder:
    <out>/id_prop.csv     refcode,<target>   (no header)
    <out>/atom_init.json
    <out>/<refcode>.cif

Usage:
    python prepare_qmof.py QMOF_DB_DIR OUT_DIR ATOM_INIT_JSON [--target BG_PBE] [--limit N]
"""
import argparse
import csv
import math
import os
import shutil
import sys

from ase.io import read, write

p = argparse.ArgumentParser()
p.add_argument('qmof_dir', help='Folder with qmof-refcodes.csv, qmof-geometries.xyz, qmof-bandgaps.csv')
p.add_argument('out_dir')
p.add_argument('atom_init')
p.add_argument('--target', default='BG_PBE', help='Column of qmof-bandgaps.csv to predict')
p.add_argument('--limit', type=int, default=None,
               help='Only convert the first N structures (for quick local tests)')
args = p.parse_args()

# Refcodes: a single comma-separated line, same order as the XYZ frames
with open(os.path.join(args.qmof_dir, 'qmof-refcodes.csv')) as f:
    refs = [r.strip() for r in f.read().replace('\n', '').split(',') if r.strip()]

# Targets, keyed by refcode
targets = {}
with open(os.path.join(args.qmof_dir, 'qmof-bandgaps.csv')) as f:
    for row in csv.DictReader(f):
        try:
            v = float(row[args.target])
        except (ValueError, KeyError):
            continue
        if not math.isnan(v):
            targets[row['refcode'].strip()] = v

print(f'{len(refs)} refcodes, {len(targets)} structures with a valid {args.target}')

mofs = read(os.path.join(args.qmof_dir, 'qmof-geometries.xyz'),
            index=':' if args.limit is None else f':{args.limit}')
if args.limit is not None:
    refs = refs[:args.limit]
if len(mofs) != len(refs):
    sys.exit(f'ERROR: {len(mofs)} structures in XYZ but {len(refs)} refcodes')
if len(set(refs)) != len(refs):
    sys.exit('ERROR: duplicated refcodes')

os.makedirs(args.out_dir, exist_ok=True)
kept = 0
with open(os.path.join(args.out_dir, 'id_prop.csv'), 'w', newline='') as out:
    w = csv.writer(out)
    for ref, atoms in zip(refs, mofs):
        if ref not in targets:
            continue
        write(os.path.join(args.out_dir, ref + '.cif'), atoms)
        w.writerow([ref, repr(targets[ref])])
        kept += 1

shutil.copy(args.atom_init, os.path.join(args.out_dir, 'atom_init.json'))

missing = [] if args.limit is not None else [r for r in targets if r not in set(refs)]
print(f'Wrote {kept} CIFs + id_prop.csv to {args.out_dir}')
if missing:
    print(f'WARNING: {len(missing)} refcodes in bandgaps.csv have no structure, e.g. {missing[:3]}')
