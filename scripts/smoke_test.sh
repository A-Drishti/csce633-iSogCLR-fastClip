#!/usr/bin/env bash
# ~5-10 minutes: every method x optimizer for 2 tiny epochs on 2k pairs, eval on 500 images.
# Writes to results/*/<run>_smoke so it never mixes with real runs.
set -e
DATA=${1:-./datasets}
for m in isogclr fastclip_v1 fastclip_v2 fastclip_v3; do
  for opt in adamw lamb lion sgd muon radam slbfgs lbfgs; do
    echo "=== smoke: $m + $opt ==="
    python train.py --method $m --optimizer $opt --data_root "$DATA" --tag smoke \
      --epochs 2 --train_subset 2048 --max_steps_per_epoch 10 --eval_subset 500 --warmup_steps 5 \
      --workers 4 --log_every 5
  done
done
