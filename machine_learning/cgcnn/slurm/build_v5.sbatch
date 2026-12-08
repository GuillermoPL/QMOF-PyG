#!/bin/bash
#SBATCH --job-name=build-v5
#SBATCH --account=davieslab
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/home/gparrala/%x-%j.out
module load arcc/1.0 gcc/14.2.0 python/3.12.0
source ~/venvs/cgcnn/bin/activate
rm -rf /gscratch/gparrala/qmof_data/qmof_v5_extracted
python -u -W ignore ~/build_qmof_v5.py \
  /project/davieslab/Shared/material-tnns/qmof_v5/qmof_v5.zip \
  /gscratch/gparrala/qmof_data/qmof_v5_extracted \
  /gscratch/gparrala/qmof_data/QMOF_v5_shared \
  ~/QMOF-PyG/machine_learning/cgcnn/data/example/atom_init.json
