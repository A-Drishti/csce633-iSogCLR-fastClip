# CSCE 633 Project 1: iSogCLR and FastCLIP with several optimizers (single GPU)

This code trains the project's fixed CLIP setup: a timm ResNet-50 pretrained on ImageNet, an HF DistilBERT, the CC3M-100k training set, batch size 128 and 30 epochs. You can combine:

| `--method` | Loss / algorithm | Temperature | Inner rate γ |
|---|---|---|---|
| `isogclr` | RGCL (iSogCLR) | one τ per image and one per text, updated by momentum SGD (η) | constant (0.8) |
| `fastclip_v1` | GCL | constant global τ | cosine schedule 1 → 0.2 |
| `fastclip_v2` | RGCL | individual τ, updated by per-sample Adam | cosine 1 → 0.2 |
| `fastclip_v3` | RGCL-g | one learnable global τ (Adam, `--lr_tau`) | cosine 1 → 0.2 |
| `sogclr`, `clip` | GCL / mini-batch CLIP baselines (in case your teammates want the same pipeline) | | |

with these optimizers:

| `--optimizer` | Notes | Default lr / wd |
|---|---|---|
| `adamw` | course and FastCLIP default | 2e-4 / 0.02 |
| `lamb` | layer-wise trust ratio (FastCLIP repo option) | 1e-3 / 0.02 |
| `lion` | sign momentum | 4e-5 / 0.1 |
| `sgd` | Nesterov momentum 0.9 | 1e-2 / 1e-4 |
| `radam` | rectified Adam | 2e-4 / 0.02 |
| `muon` | Muon (orthogonalized momentum) on hidden matrices and convs, AdamW on embeddings, projections, norms and biases | muon 5e-3, adam 2e-4 / 0.02 |
| `lbfgs` | `torch.optim.LBFGS` with a strong-Wolfe line search on each mini-batch | 1.0, history 5, max_iter 2 |
| `slbfgs` | stochastic L-BFGS: the curvature pair (s, y) comes from the same mini-batch with the same dropout masks, and each step is clipped | 1.0, history 5, step clip 1.0 |

The defaults are reasonable starting points. **They are not tuned values.** Run `scripts/lr_sweep.sh` (5 epochs) for each optimizer before the 30-epoch runs, and report the lr you picked.

## Setup

```bash
conda create -n clip633 python=3.10 -y && conda activate clip633
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
pip install -r requirements.txt
```

Download the course data from the Drive link in the project PDF and extract it under `./datasets`:

```
datasets/
  cc3m_subset_100k/            training images
  clip_train/cc3m_train_subset.json   [{"image": ..., "caption": ..., "image_id": ...}, ...]
  clip_train/coco_val.json            [{"image": ..., "caption": [5 captions]}, ...]
  mscoco_val/                  COCO val images (paths as written in coco_val.json)
  imagenet/val/<wnid>/*.JPEG   ImageNet val, one folder per class (ImageFolder)
```

If your folder or file names differ, pass `--train_file --train_image_root --coco_file --coco_image_root --imagenet_root`. The ImageNet labels assume all 1000 synset folders in sorted order (that is the standard order). The script warns you if the count is different.

## Run

```bash
# 1) smoke test (minutes): every method x optimizer on a tiny subset. Results go to *_smoke runs.
bash scripts/smoke_test.sh ./datasets

# 2) optional lr sweep per optimizer (5 epochs each)
bash scripts/lr_sweep.sh isogclr lion "1e-5 4e-5 1e-4" ./datasets

# 3) full runs
python train.py --method isogclr     --optimizer adamw --data_root ./datasets
python train.py --method fastclip_v3 --optimizer lamb  --data_root ./datasets --lr 2e-3
bash scripts/run_isogclr.sh ./datasets "adamw lamb lion slbfgs"
VARIANTS="v3 v1 v2" OPTS="adamw lamb" bash scripts/run_fastclip.sh ./datasets

# 4) tables and plots
python summarize.py
```

A run that stops can be continued with the same command plus `--resume` (the run scripts already pass it). Pick the GPU with `CUDA_VISIBLE_DEVICES=1 python train.py ...`.

## Google Colab (T4)

Open `colab_run.ipynb` in Colab. It copies the code and data to the VM's local disk and writes results to `My Drive/csce633/results`. During training, ImageNet is scored on a fixed 10k subset (`--zs_subset 10000`). `eval_checkpoint.py --all` then evaluates each best checkpoint on all 50k images, and `summarize.py` shows those numbers as the "(50k)" columns.

- `check_data.py` finds the dataset paths and saves the flags to `data_flags.txt`.
- On a T4 (no hardware bf16), first-order optimizers use fp16 with a dynamic GradScaler. L-BFGS variants use fp16 with a fixed loss scale (`--static_loss_scale`, default 1024). Steps that overflow return zero gradients.

## Outputs

```
results/iSogCLR/isogclr_<optimizer>[_tag]/
results/FastCLIP/fastclip_v{1,2,3}_<optimizer>[_tag]/
   args.json              full config
   steps.csv              loss, objective estimate, lr, tau, gamma, time (every --log_every steps)
   epochs.jsonl           per-epoch train stats and val metrics (COCO R@1/5/10, IN top-1/5/10, score)
   checkpoint_best.pth    best val score: {"model": state_dict, "args", "epoch", "val"}  <- submit this
   checkpoint_last.pth    full state for --resume (model, optimizer, u/tau buffers, scaler)
   tau_epoch*.npz         per-sample temperatures (iSogCLR, FastCLIP-v2)
   summary.json           best epoch and metrics, s/epoch, peak GPU memory
results/<iSogCLR|FastCLIP>/summary.{csv,md,tex}, curve_*.png, tau_hist_*.png   (from summarize.py)
```

**Score** is the grading metric: (I2T R@1 + T2I R@1 + ImageNet top-1) / 3. All values are percentages. ImageNet uses ImageNet mean/std normalization, as in the course `clip.py`. `--zs_norm clip` switches it to CLIP statistics.

To load a submitted model:

```python
from clipopt.model import CLIP
m = CLIP(); m.load_state_dict(torch.load("checkpoint_best.pth", weights_only=False)["model"])
```

The key names (`visual_encoder`, `text_encoder`, `vision_proj`, `text_proj`) match the course codebase's CLIP class. The course class has extra temperature/criterion keys, so load it with `strict=False` there.

## Implementation notes (worth a sentence in the report)

- **Numerics.** With τ ≈ 0.01, sim-diff/τ reaches about 200, so `exp` overflows fp32. Each sample keeps a running max b_i, and u is stored as u·e^(−b), as in the reference code. All loss math runs in fp32 under AMP.
- **Same encoder-gradient scale across losses.** For GCL, RGCL and RGCL-g the encoder gradient is τ·∇g/(ε+u), which is eq. (3) in the PDF. Optimizer comparisons are therefore not confounded by different loss scales.
- **u at the first visit** is set to the batch estimate g instead of γ·g, as FastCLIP does. This avoids a 1/γ spike during epoch 0.
- **FastCLIP-v3** objective: τ·mean(log g₁ + log g₂) + 2ρτ. τ = 1/exp(logit_scale) is clamped to [0.01, 1].
- **The temperature is not part of the optimizer comparison.** The v3 global τ always uses its own AdamW (`--lr_tau`). The iSogCLR / v2 individual taus use their own rules (`--tau_update sgdm|adam`). `--tau_update` is also a clean ablation: iSogCLR with `adam` and a cosine γ is essentially FastCLIP-v2.
- **L-BFGS on a stochastic, stateful objective.** The first closure evaluation of each step updates the u/τ state, and line-search re-evaluations reuse that frozen state (`commit=False`). Every evaluation reuses the same CUDA RNG state, so dropout masks are identical. Weight decay becomes an explicit L2 term in the closure. Costs: `slbfgs` takes 2 forward/backward passes per step and `lbfgs` about 2–5 depending on the line search. Expect roughly 2–4x the AdamW wall-clock and about +4 GB of GPU memory for the history (lower it with `--lbfgs_history 3`). BatchNorm running stats are updated on every evaluation.
- Precision: fp16 with GradScaler for first-order optimizers, bf16 (or fp32 on GPUs without bf16) for the L-BFGS variants.

## Suggested experiment matrix (one GPU, about 2–4 h per 30-epoch run)

1. iSogCLR × {adamw, lamb, lion, sgd, muon, slbfgs, lbfgs}: covers the "≥ 2 optimizers" requirement.
2. FastCLIP-v1 / v2 / v3 × adamw, plus iSogCLR × adamw: four losses toward the "≥ 3 losses" requirement.
3. The best optimizer from (1) on FastCLIP-v3.
4. Ablations, if time allows: `--tau_update adam` and `--gamma_schedule` for iSogCLR, and ρ ∈ {5, 6, 7, 8}.

## References

- iSogCLR / SogCLR code: https://github.com/zhqiu/contrastive-learning-iSogCLR (RandAugment, ImageNet prompts and the loss structure are adapted from there)
- FastCLIP: https://github.com/Optimization-AI/fast_clip (MIT), arXiv:2407.01445
- Muon: K. Jordan et al., 2024. Lion: X. Chen et al., 2023. LAMB: Y. You et al., 2020. Multi-batch L-BFGS: A. Berahas et al., 2016.
