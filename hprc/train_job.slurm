#!/bin/bash
# One training run on one A100. Submitted by hprc/submit_all.sh (or the notebook) like:
#   sbatch --account=$ACCOUNT --job-name=clip_isogclr_adamw --output=$PROJECT/logs/%x.%j.out \
#          --export=ALL,METHOD=isogclr,OPT=adamw,EXTRA="" hprc/train_job.slurm
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24          # half a GPU node: plenty of data-loading workers
#SBATCH --mem=120G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1

set -e
# method, optimizer and extra train.py flags come in as script arguments (or, for older submit commands, as env vars)
if [ $# -ge 2 ]; then METHOD="$1"; OPT="$2"; shift 2; EXTRA="$*"; fi
CODE="${CODE:-$SCRATCH/csce633/clip_project}"   # set by submit_all.sh / the notebook; default otherwise
source "$CODE/hprc/env.sh"
module purge
module load $PY_MODULES
module load WebProxy                 # compute nodes have no internet otherwise
source "$VENV/bin/activate"
cd "$CODE"

echo "job $SLURM_JOB_ID on $(hostname) | $METHOD + $OPT $EXTRA | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv

python train.py --method "$METHOD" --optimizer "$OPT" $(cat data_flags.txt) \
    --workers 16 --results_root "$RESULTS" --resume \
    --save_every 2 --eval_every 2 --zs_subset 10000 --delete_last_when_done $EXTRA

echo "finished $(date)"
