#!/bin/bash
#SBATCH --job-name=cgcnn-cache
#SBATCH --account=davieslab
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/home/gparrala/%x-%j.out
module load arcc/1.0 gcc/14.2.0 python/3.12.0
source ~/venvs/cgcnn/bin/activate
cd ~/QMOF-PyG/machine_learning/cgcnn
export PYTHONPATH=~/QMOF-PyG/machine_learning/cgcnn:${PYTHONPATH:-}
python -u ~/cache_graphs.py
