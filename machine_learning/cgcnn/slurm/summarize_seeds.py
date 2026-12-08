import csv, os, statistics, sys
splits = ['train', 'val', 'test']; res = {s: [] for s in splits}
print(f'{"run":<20}' + ''.join(f'{s:>9}' for s in splits) + '   n_test')
for run in sorted(sys.argv[1:]):
    row, n = [], None
    for s in splits:
        f = os.path.join(run, 'output', f'{s}_results.csv')
        if not os.path.exists(f):
            row.append(None); continue
        e = [abs(float(t) - float(p)) for _, t, p in csv.reader(open(f))]
        row.append(sum(e) / len(e)); res[s].append(row[-1])
        if s == 'test': n = len(e)
    print(f'{os.path.basename(run):<20}' + ''.join(f'{m:9.3f}' if m is not None else f'{"-":>9}' for m in row) + f'   {n}')
for s in splits:
    v = res[s]
    if len(v) >= 2:
        print(f'{s:>5}: mean {statistics.mean(v):.3f} +- {statistics.stdev(v):.3f} eV (n={len(v)}, sample std)')
