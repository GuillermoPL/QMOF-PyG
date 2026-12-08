import csv, glob, os, re, statistics, sys
from scipy.stats import spearmanr
runs = '/gscratch/gparrala/runs'
groups = {}
for d in glob.glob(runs + '/e400_nbr*_seed*'):
    m = re.search(r'nbr(\d+)_', d)
    groups.setdefault(int(m.group(1)) if m else 12, []).append(d)
rows = []
print(f'{"nbr":>4} {"n":>2}  {"MAE test":>15}  {"R2":>15}  {"rho":>15}  {"MAE val":>15}')
for nbr in sorted(groups):
    mae, r2, rho, val = [], [], [], []
    for d in sorted(groups[nbr]):
        f = os.path.join(d, 'output', 'test_results.csv')
        if not os.path.exists(f):
            continue
        t, p = zip(*[(float(r[1]), float(r[2])) for r in csv.reader(open(f))])
        mu = sum(t) / len(t)
        mae.append(sum(abs(a - b) for a, b in zip(t, p)) / len(t))
        r2.append(1 - sum((a - b) ** 2 for a, b in zip(t, p)) / sum((a - mu) ** 2 for a in t))
        rho.append(spearmanr(t, p).correlation)
        vf = os.path.join(d, 'output', 'val_results.csv')
        vt = [abs(float(r[1]) - float(r[2])) for r in csv.reader(open(vf))]
        val.append(sum(vt) / len(vt))
    if len(mae) < 2:
        print(f'{nbr:>4} {len(mae):>2}  (need >= 2 finished seeds)')
        continue
    fmt = lambda v: f'{statistics.mean(v):.3f} +- {statistics.stdev(v):.3f}'
    print(f'{nbr:>4} {len(mae):>2}  {fmt(mae):>15}  {fmt(r2):>15}  {fmt(rho):>15}  {fmt(val):>15}')
    rows.append([nbr, len(mae)] + [round(x, 4) for v in (mae, r2, rho, val) for x in (statistics.mean(v), statistics.stdev(v))] + [round(x, 4) for x in mae])
with open(os.path.expanduser('~/nbr_sweep_e400.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['max_num_nbr', 'n_seeds', 'mae', 'mae_sd', 'r2', 'r2_sd', 'rho', 'rho_sd', 'val_mae', 'val_mae_sd', 'mae_per_seed...'])
    w.writerows(rows)
print('saved ~/nbr_sweep_e400.csv')
