
from cgcnn.data import CIFData

from torch_geometric.loader import DataLoader



ds = CIFData('/gscratch/gparrala/qmof_data/QMOF')

loader = DataLoader(ds, batch_size=32, num_workers=16)



for i, _ in enumerate(loader):

    if i % 20 == 0:

        print(f'{min((i+1)*32, len(ds))}/{len(ds)}', flush=True)



print('DONE')

