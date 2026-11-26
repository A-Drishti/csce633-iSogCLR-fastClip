# Running on TAMU HPRC Grace

Layout on Grace (all in scratch: 1 TB and 250k files; home is only 10 GB and 10k files):

```
$SCRATCH/csce633/                 ($SCRATCH = /scratch/user/<NetID>)
  clip_project/      code (this zip)
  datasets/          cc3m_subset_100k/  clip_train/  mscoco_val/  val/
  results/iSogCLR/   results/FastCLIP/
  venv/              Python environment
  hf_cache/          pretrained ResNet-50 / DistilBERT weights
  logs/              one log per Slurm job
```

## 1. Pack and upload from Windows (cmd), one time

Off campus, connect to the TAMU VPN first. Each `ssh`/`scp` asks for your NetID password and a Duo push.

```bat
cd /d D:\TAMU_fall_26\csce633\project\csce633_isogclr_fastclip\clip_project
tar -cf D:\datasets.tar datasets
tar -cf D:\isogclr_adamw.tar -C results\iSogCLR isogclr_adamw

ssh NETID@grace.hprc.tamu.edu "mkdir -p /scratch/user/NETID/csce633"
scp D:\datasets.tar D:\isogclr_adamw.tar D:\Downloads\csce633_isogclr_fastclip.zip NETID@grace-dtn1.hprc.tamu.edu:/scratch/user/NETID/csce633/
```

Uploads go through the data transfer node `grace-dtn1`: login nodes stop any process after 60 minutes, which a multi-GB upload can exceed. Replace `NETID` (both places) and the path to the downloaded zip. Upload the **new** zip from this chat, not your local `clip_project` folder.

## 2. Unpack and set up on Grace, one time

Open a shell: portal.hprc.tamu.edu → Grace Portal → **Clusters → Grace Shell Access** (or `ssh NETID@grace.hprc.tamu.edu`).

```bash
cd $SCRATCH/csce633
unzip -q csce633_isogclr_fastclip.zip                       # -> clip_project/
tar -xf datasets.tar                                        # -> datasets/
mkdir -p results/iSogCLR && tar -xf isogclr_adamw.tar -C results/iSogCLR
rm datasets.tar isogclr_adamw.tar

module spider Python                                        # pick a version that is also offered by the JupyterLab app
nano clip_project/hprc/setup_grace.sh                       # set PY_MODULES at the top (module spider shows the exact names)
bash clip_project/hprc/setup_grace.sh                       # venv + packages + weights + data check (~15 min)
```

The setup ends by printing the data flags (from `check_data.py`) and the values for the JupyterLab form.

## 3. Train

**Option A, JupyterLab:** portal → Interactive Apps → **JupyterLab**. Use the Python module from step 2, set *Optional environment* to `/scratch/user/NETID/csce633/venv/bin/activate`, and pick a few cores, no GPU, account `132695183986`. Open `clip_project/hprc_run.ipynb` and run cells 1–3. Cell 4 shows progress.

**Option B, shell only:**
```bash
cd $SCRATCH/csce633/clip_project
bash hprc/submit_all.sh          # one A100 job per line of hprc/queue.txt
squeue -u $USER                  # status
tail -f $SCRATCH/csce633/logs/clip_isogclr_adamw.*.out
```

Either way:
- Every run is its own 12-hour job on one A100. All runs can be in the queue at once.
- `submit_all.sh` skips finished and already-queued runs, so it is safe to rerun. If a job ever hits the time limit, rerun it and that run resumes from its last checkpoint.
- Once all runs are finished, submit the full evaluation with `sbatch --account=132695183986 --job-name=clip_eval --output=$SCRATCH/csce633/logs/%x.%j.out hprc/eval_job.slurm`, or use notebook cell 7. This also writes the tables and plots.

## 4. Get results back to Windows

Download `results/` from the portal file browser (Files → `/scratch/user/NETID/csce633/results`), or:
```bat
scp -r NETID@grace-dtn1.hprc.tamu.edu:/scratch/user/NETID/csce633/results D:\TAMU_fall_26\csce633\project\hprc_results
```

## Notes

- **Service units:** `myproject` shows the balance and `myproject -j` shows per-job usage. An A100 job costs far more per hour than a CPU job, so close an idle JupyterLab session that was launched with a GPU.
- **Scratch is not backed up and is not meant for long-term storage.** Copy the results to Windows when you are done.
- **Compute nodes have no internet.** The job scripts load `WebProxy`. The setup script also caches the pretrained weights in scratch beforehand.
