#!/usr/bin/env bash
# iSogCLR with every optimizer -> results/iSogCLR/isogclr_<opt>/
# Usage: bash scripts/run_isogclr.sh [data_root] [optimizers...]
set -e
DATA=${1:-./datasets}; shift || true
OPTS=${@:-"adamw lamb lion sgd muon radam slbfgs lbfgs"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
for opt in $OPTS; do
  echo "=== iSogCLR + $opt ==="
  python train.py --method isogclr --optimizer $opt --data_root "$DATA" --resume \
    2>&1 | tee -a results_isogclr_${opt}.log
done
python summarize.py --roots iSogCLR
