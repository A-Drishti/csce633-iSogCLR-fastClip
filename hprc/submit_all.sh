#!/bin/bash
# Submit one Slurm job per line of hprc/queue.txt  ("method optimizer [extra train.py flags]").
# Skips runs that are finished (summary.json exists) or already queued/running, so it is safe to
# run again at any time, e.g. after a job hits its time limit (the run resumes from checkpoint_last.pth).
#   bash hprc/submit_all.sh
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/env.sh"
cd "$CODE"
mkdir -p "$PROJECT/logs"

active=$(squeue -u "$USER" -h -o "%j" 2>/dev/null || true)
while read -r m o extra; do
    [[ -z "$m" || "$m" == \#* ]] && continue
    root=$([ "$m" == "isogclr" ] && echo iSogCLR || echo FastCLIP)
    tag=$(sed -n 's/.*--tag[ =]\([^ ]*\).*/\1/p' <<< "$extra")      # train.py names the run <m>_<o>[_<tag>]
    run="${m}_${o}${tag:+_$tag}"
    name="clip_${run}"
    if [ -f "$RESULTS/$root/$run/summary.json" ]; then
        echo "finished:          $run"; continue
    fi
    if grep -qx "$name" <<< "$active"; then
        echo "queued/running:    $run"; continue
    fi
    jid=$(sbatch --parsable --account="$ACCOUNT" --job-name="$name" \
                 --output="$PROJECT/logs/%x.%j.out" \
                 --export=ALL \
                 "$HERE/train_job.slurm" "$m" "$o" $extra)   # settings as script arguments (spaces are safe here)
    if [ -z "$jid" ]; then echo "!! sbatch failed for $run"; continue; fi
    echo "submitted job $jid: $run  ($extra)"
done < "$HERE/queue.txt"
echo; squeue -u "$USER" -o "%.10i %.40j %.8T %.10M %.12l %R"
