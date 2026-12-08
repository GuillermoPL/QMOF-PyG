#!/bin/bash
#SBATCH --job-name=cache-nbr
#SBATCH --account=davieslab
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=/home/gparrala/%x-%A_%a.out
NBRS=(4 8 16 24)
NBR=${NBRS[$SLURM_ARRAY_TASK_ID]}
module load arcc/1.0 gcc/14.2.0 python/3.12.0
source ~/venvs/cgcnn/bin/activate
export PYTHONPATH=~/QMOF-PyG/machine_learning/cgcnn:${PYTHONPATH:-}
python -u -W ignore ~/cache_graphs.py /gscratch/gparrala/qmof_data/QMOF_v5_shared 16 $NBR 8
