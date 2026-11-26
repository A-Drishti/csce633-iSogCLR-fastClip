#!/bin/bash
# Full validation (5k COCO + all 50k ImageNet) of every finished run's checkpoint_best.pth.
#   sbatch --account=$ACCOUNT --job-name=clip_eval --output=$PROJECT/logs/%x.%j.out hprc/eval_job.slurm
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1

set -e
CODE="${CODE:-$SCRATCH/csce633/clip_project}"   # set by submit_all.sh / the notebook; default otherwise
source "$CODE/hprc/env.sh"
module purge
module load $PY_MODULES
module load WebProxy
source "$VENV/bin/activate"
cd "$CODE"
python eval_checkpoint.py --all --results_root "$RESULTS" $(cat data_flags.txt) --workers 12
python summarize.py --results_root "$RESULTS"
