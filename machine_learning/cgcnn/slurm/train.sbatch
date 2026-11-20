#!/bin/bash
#SBATCH --job-name=cgcnn-pyg
#SBATCH --account=davieslab
#SBATCH --partition=mb-a30
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/gparrala/%x-%j.out
module load arcc/1.0 gcc/14.2.0 python/3.12.0
source ~/venvs/cgcnn/bin/activate
export PYTHONPATH=~/QMOF-PyG/machine_learning/cgcnn:${PYTHONPATH:-}
mkdir -p /gscratch/gparrala/runs/exp1 && cd /gscratch/gparrala/runs/exp1
python -u ~/QMOF-PyG/machine_learning/cgcnn/main.py --batch-size 16 --n-conv 5 --n-h 1 --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 --workers 8 --epochs 300 --print-freq 100 /gscratch/gparrala/qmof_data/QMOF
