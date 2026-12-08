import sys, time
from torch_geometric.loader import DataLoader
from cgcnn.data import CIFData
root = sys.argv[1]
workers = int(sys.argv[2]) if len(sys.argv) > 2 else 16
nbr = int(sys.argv[3]) if len(sys.argv) > 3 else 12
rad = float(sys.argv[4]) if len(sys.argv) > 4 else 8.
ds = CIFData(root, max_num_nbr=nbr, radius=rad)
print(f'{len(ds)} structures, max_num_nbr={nbr}, radius={rad}, cache in {ds.torch_data_path}', flush=True)
t, n, e, a = time.time(), 0, 0, 0
for batch in DataLoader(ds, batch_size=64, num_workers=workers):
    n += batch.num_graphs
    e += batch.num_edges
    a += batch.num_nodes
    if n % 1024 < 64:
        print(f'{n}/{len(ds)}  {time.time() - t:.0f} s', flush=True)
print(f'done: {n} graphs in {time.time() - t:.0f} s, {e / a:.2f} edges per atom (max {nbr})')
