#!/usr/bin/env bash
# Short lr sweep (5 epochs on the full 100k set) for one method/optimizer. Pick the best lr by the
# printed validation score, then launch the 30-epoch run with --lr <best>.
# Usage: bash scripts/lr_sweep.sh isogclr lion "1e-5 4e-5 1e-4" [data_root]
set -e
M=$1; OPT=$2; LRS=$3; DATA=${4:-./datasets}
for lr in $LRS; do
  python train.py --method $M --optimizer $OPT --lr $lr --epochs 5 --data_root "$DATA" --tag sweep_lr${lr}
done
python summarize.py
