#!/bin/bash
#SBATCH --job-name=cgcnn-nbr
#SBATCH --account=davieslab
#SBATCH --partition=mb-a30
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-24
#SBATCH --exclude=mba30-005
#SBATCH --output=/home/gparrala/%x-%A_%a.out
NBRS=(4 8 12 16 24)
SEEDS=(42 125 267 541 582)
NBR=${NBRS[$((SLURM_ARRAY_TASK_ID / 5))]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 5))]}
echo "max_num_nbr $NBR seed $SEED on $(hostname)"
nvidia-smi --query-gpu=name,temperature.gpu --format=csv,noheader
module load arcc/1.0 gcc/14.2.0 python/3.12.0
source ~/venvs/cgcnn/bin/activate
export PYTHONPATH=~/QMOF-PyG/machine_learning/cgcnn:${PYTHONPATH:-}
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'NO GPU visible')" || exit 1
RUN=/gscratch/gparrala/runs/e400_nbr${NBR}_seed$SEED
mkdir -p $RUN && cd $RUN
python -u -W ignore ~/QMOF-PyG/machine_learning/cgcnn/main.py \
  --max-num-nbr $NBR --radius 8 --seed $SEED --batch-size 16 --n-conv 5 --n-h 1 \
  --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 \
  --workers 8 --epochs 400 --print-freq 100 \
  /gscratch/gparrala/qmof_data/QMOF_v5_shared
