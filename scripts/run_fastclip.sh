#!/usr/bin/env bash
# FastCLIP variants x optimizers -> results/FastCLIP/fastclip_<v>_<opt>/
# Usage: VARIANTS="v3" OPTS="adamw lamb" bash scripts/run_fastclip.sh [data_root]
set -e
DATA=${1:-./datasets}
VARIANTS=${VARIANTS:-"v3 v1 v2"}
OPTS=${OPTS:-"adamw lamb lion sgd muon radam slbfgs lbfgs"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
for v in $VARIANTS; do
  for opt in $OPTS; do
    echo "=== FastCLIP-$v + $opt ==="
    python train.py --method fastclip_$v --optimizer $opt --data_root "$DATA" --resume \
      2>&1 | tee -a results_fastclip_${v}_${opt}.log
  done
done
python summarize.py --roots FastCLIP
