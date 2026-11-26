"""Single-GPU CLIP training on CC3M-100k: iSogCLR / FastCLIP (v1, v2, v3) (+ CLIP, SogCLR baselines)
with a choice of optimizer (adamw, radam, sgd, lamb, lion, muon, lbfgs, slbfgs).

Outputs go to  results/iSogCLR/<run>/  or  results/FastCLIP/<run>/  :
  args.json         full configuration
  steps.csv         per-step training log (loss, lr, tau, gamma, objective estimate, step time)
  epochs.jsonl      per-epoch train stats + validation metrics
  checkpoint_best.pth   model weights with the best validation score (for submission)
  checkpoint_last.pth   full training state (for --resume)
  tau_epoch*.npz    per-sample temperature snapshots (iSogCLR / FastCLIP-v2)
  summary.json      best epoch, best metrics, timing, memory

Example:
  python train.py --method isogclr --optimizer adamw --data_root ./datasets
"""
import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from transformers import AutoTokenizer

from clipopt.data import build_loaders
from clipopt.evaluate import evaluate_all
from clipopt.losses import METHOD_ROOT, build_loss
from clipopt.model import CLIP
from clipopt.optimizers import build_optimizer, is_closure_optimizer, native_bf16

# Defaults per method (only used for arguments you do not pass explicitly).
METHOD_PRESETS = {
    "isogclr":     dict(tau_init=0.01, rho=6.0, gamma=0.8, tau_update="sgdm", eta_init=0.03, eta_sched="const",
                        tau_min=5e-3, tau_max=1.0),
    "fastclip_v1": dict(tau_init=0.01, gamma=0.2, gamma_schedule="cosine"),
    "fastclip_v2": dict(tau_init=0.03, rho=7.0, gamma=0.2, gamma_schedule="cosine", tau_update="adam",
                        lr_tau_individual=0.0133, tau_min=0.01, tau_max=1.0),
    "fastclip_v3": dict(tau_init=0.07, rho=6.5, gamma=0.2, gamma_schedule="cosine", lr_tau=2e-4),
    "sogclr":      dict(tau_init=0.01, gamma=0.8),
    "clip":        dict(tau_init=0.01),
}
# Starting points per optimizer for fine-tuning the pretrained RN50 + DistilBERT at batch 128.
# These are reasonable defaults, not tuned values: sweep lr for each optimizer before the final runs.
OPTIM_PRESETS = {
    "adamw":  dict(lr=2e-4, weight_decay=0.02),
    "radam":  dict(lr=2e-4, weight_decay=0.02),
    "sgd":    dict(lr=1e-2, weight_decay=1e-4),
    "lamb":   dict(lr=1e-3, weight_decay=0.02),
    "lion":   dict(lr=4e-5, weight_decay=0.1),
    "muon":   dict(lr=2e-4, weight_decay=0.02),     # lr = AdamW part; Muon part uses --muon_lr
    "lbfgs":  dict(lr=1.0, weight_decay=0.0),
    "slbfgs": dict(lr=1.0, weight_decay=0.0),
}
GENERIC_DEFAULTS = dict(rho=6.0, gamma=0.8, gamma_schedule="constant", tau_update="sgdm", eta_init=0.03,
                        eta_sched="const", tau_min=5e-3, tau_max=1.0, lr_tau=2e-4, lr_tau_individual=0.0133)


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # data (layout of the course Google Drive folder; override any path)
    p.add_argument("--data_root", default="./datasets")
    p.add_argument("--train_file", default=None, help="default: <data_root>/clip_train/cc3m_train_subset.json")
    p.add_argument("--train_image_root", default=None, help="default: <data_root>/cc3m_subset_100k")
    p.add_argument("--coco_file", default=None, help="default: <data_root>/clip_train/coco_val.json")
    p.add_argument("--coco_image_root", default=None, help="default: <data_root>/mscoco_val")
    p.add_argument("--imagenet_root", default=None, help="default: <data_root>/imagenet/val (ImageFolder)")
    p.add_argument("--zs_norm", default="imagenet", choices=["imagenet", "clip"])
    # model (fixed by the project)
    p.add_argument("--image_encoder", default="resnet50")
    p.add_argument("--text_encoder", default="distilbert-base-uncased")
    p.add_argument("--embed_dim", type=int, default=256)
    p.add_argument("--image_res", type=int, default=256)
    # method
    p.add_argument("--method", required=True, choices=list(METHOD_PRESETS))
    p.add_argument("--tau_init", type=float, default=None)
    p.add_argument("--learnable_tau", action="store_true", help="clip only: learn the global temperature")
    p.add_argument("--rho", type=float, default=None)
    p.add_argument("--gamma", type=float, default=None, help="(final) inner moving-average rate")
    p.add_argument("--gamma_schedule", default=None, choices=["constant", "cosine"])
    p.add_argument("--gamma_decay_epochs", type=int, default=-1, help="-1 -> epochs // 2")
    p.add_argument("--tau_update", default=None, choices=["sgdm", "adam"], help="individual-tau update rule")
    p.add_argument("--eta_init", type=float, default=None, help="iSogCLR tau step size")
    p.add_argument("--eta_sched", default=None, choices=["const", "cosine"])
    p.add_argument("--beta_u", type=float, default=0.9)
    p.add_argument("--lr_tau_individual", type=float, default=None, help="FastCLIP-v2 Adam lr for taus")
    p.add_argument("--tau_min", type=float, default=None)
    p.add_argument("--tau_max", type=float, default=None)
    p.add_argument("--lr_tau", type=float, default=None, help="lr of the global temperature (v3 / clip)")
    # optimizer
    p.add_argument("--optimizer", default="adamw", choices=list(OPTIM_PRESETS))
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--momentum", type=float, default=0.9, help="sgd")
    p.add_argument("--muon_lr", type=float, default=5e-3)
    p.add_argument("--lbfgs_history", type=int, default=5)
    p.add_argument("--lbfgs_max_iter", type=int, default=2, help="torch LBFGS inner iterations per batch")
    p.add_argument("--lbfgs_max_step_norm", type=float, default=1.0, help="slbfgs step clip (L2, all params)")
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--min_lr_ratio", type=float, default=0.05, help="cosine floor as a fraction of lr")
    p.add_argument("--grad_clip", type=float, default=0.0, help="first-order optimizers only; 0 = off")
    # run
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--eval_batch_size", type=int, default=256)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--precision", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    p.add_argument("--static_loss_scale", type=float, default=1024.0,
                   help="fp16 loss scale used by lbfgs/slbfgs (first-order optimizers use a dynamic GradScaler)")
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--eval_init", action="store_true", help="also evaluate before training")
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--tau_save_every", type=int, default=5)
    p.add_argument("--results_root", default="./results")
    p.add_argument("--run_name", default=None, help="default: <method>_<optimizer>[_<tag>]")
    p.add_argument("--tag", default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--save_every", type=int, default=1,
                   help="write checkpoint_last.pth (resume point) every N epochs; the last epoch is always saved")
    p.add_argument("--keep_epoch_ckpts", action="store_true",
                   help="also keep checkpoint_epoch<E>.pth (fp16 model weights, ~180 MB each) at every save")
    p.add_argument("--delete_last_when_done", action="store_true",
                   help="delete checkpoint_last.pth (~1 GB, optimizer state) after the run finishes")
    # quick checks
    p.add_argument("--train_subset", type=int, default=0, help=">0: use only this many training pairs")
    p.add_argument("--eval_subset", type=int, default=0, help=">0: evaluate COCO and ImageNet on this many images")
    p.add_argument("--zs_subset", type=int, default=0,
                   help=">0: ImageNet zero-shot on a fixed random subset of this size during training "
                        "(run eval_checkpoint.py afterwards for the full 50k)")
    p.add_argument("--max_steps_per_epoch", type=int, default=0)
    args = p.parse_args()

    for src in (METHOD_PRESETS[args.method], OPTIM_PRESETS[args.optimizer], GENERIC_DEFAULTS):
        for k, v in src.items():
            if getattr(args, k, None) is None:
                setattr(args, k, v)
    if args.method == "fastclip_v3":
        args.learnable_tau = True

    r = args.data_root
    args.train_file = args.train_file or os.path.join(r, "clip_train", "cc3m_train_subset.json")
    args.train_image_root = args.train_image_root or os.path.join(r, "cc3m_subset_100k")
    args.coco_file = args.coco_file or os.path.join(r, "clip_train", "coco_val.json")
    args.coco_image_root = args.coco_image_root or os.path.join(r, "mscoco_val")
    args.imagenet_root = args.imagenet_root or os.path.join(r, "imagenet", "val")

    if args.precision == "auto":
        if is_closure_optimizer(args.optimizer):
            # Ampere+: bf16. T4/V100: fp16 with a static loss scale (GradScaler cannot drive closures).
            args.precision = "bf16" if native_bf16() else "fp16"
        else:
            args.precision = "fp16"

    name = args.run_name or f"{args.method}_{args.optimizer}" + (f"_{args.tag}" if args.tag else "")
    args.output_dir = os.path.join(args.results_root, METHOD_ROOT[args.method], name)
    return args


def lr_lambda_factory(args, total_steps):
    def f(step):
        if step < args.warmup_steps:
            return 0.05 + 0.95 * step / max(1, args.warmup_steps)
        t = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    return f


def atomic_save(obj, path):
    """Write to a temp file then rename, so a disconnect mid-write never leaves a corrupt checkpoint."""
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def main():
    args = get_args()
    assert torch.cuda.is_available(), "this script expects a CUDA GPU"
    device = torch.device("cuda")
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"==> output dir: {out}")

    train_ds, train_loader, coco_loader, zs_loader = build_loaders(args)
    n_train = len(train_ds)
    steps_per_epoch = len(train_loader)
    if args.max_steps_per_epoch > 0:
        steps_per_epoch = min(steps_per_epoch, args.max_steps_per_epoch)
    total_steps = steps_per_epoch * args.epochs
    print(f"train pairs: {n_train}, steps/epoch: {steps_per_epoch}, coco images: {len(coco_loader.dataset)}, "
          f"imagenet images: {len(zs_loader.dataset)}")

    tokenizer = AutoTokenizer.from_pretrained(args.text_encoder)
    model = CLIP(args.image_encoder, args.text_encoder, args.embed_dim, pretrained=True,
                 tau_init=args.tau_init, learnable_global_tau=False).to(device)
    loss_fn = build_loss(args, n_train).to(device)
    model.logit_scale.requires_grad_(bool(getattr(loss_fn, "uses_global_tau", False)))

    opt, temp_opt, l2_params = build_optimizer(args, model)
    lam = lr_lambda_factory(args, total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    temp_sched = torch.optim.lr_scheduler.LambdaLR(temp_opt, lam) if temp_opt else None
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}[args.precision]
    scaler = None
    if args.precision == "fp16" and not is_closure_optimizer(args.optimizer):
        scaler = torch.amp.GradScaler("cuda") if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler()
    closure_mode = is_closure_optimizer(args.optimizer)
    loss_scale = args.static_loss_scale if (closure_mode and args.precision == "fp16") else 1.0
    all_params = [p for p in model.parameters()]

    start_epoch, best, best_epoch, global_step = 0, -1.0, -1, 0
    history = []
    last_ckpt = out / "checkpoint_last.pth"
    if args.resume and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        loss_fn.load_state_dict(ck["loss"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if temp_opt and ck.get("temp_opt"):
            temp_opt.load_state_dict(ck["temp_opt"])
            temp_sched.load_state_dict(ck["temp_sched"])
        if scaler and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        start_epoch, best, best_epoch, global_step = ck["epoch"] + 1, ck["best"], ck["best_epoch"], ck["global_step"]
        history = ck.get("history", [])
        print(f"==> resumed from epoch {ck['epoch']}")
        # epochs/steps logged after this checkpoint will be re-run: remove them from the logs
        ep_file = out / "epochs.jsonl"
        if ep_file.exists():
            keep = [l for l in open(ep_file) if l.strip() and json.loads(l).get("epoch", -1) <= ck["epoch"]]
            with open(ep_file, "w") as f:
                f.writelines(keep)
        st_file = out / "steps.csv"
        if st_file.exists():
            rows = list(csv.reader(open(st_file)))
            with open(st_file, "w", newline="") as f:
                csv.writer(f).writerows([r for i, r in enumerate(rows) if i == 0 or (r and int(r[0]) <= global_step)])
    else:
        for f in ("steps.csv", "epochs.jsonl"):
            if (out / f).exists():
                (out / f).unlink()
    with open(out / "args.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    if args.eval_init and start_epoch == 0:
        m = evaluate_all(model, coco_loader, zs_loader, tokenizer, device, amp_dtype)
        print("init eval:", json.dumps({k: round(v, 3) for k, v in m.items()}))
        with open(out / "epochs.jsonl", "a") as f:
            f.write(json.dumps({"epoch": -1, **{f"val_{k}": v for k, v in m.items()}}) + "\n")

    steps_f = open(out / "steps.csv", "a", newline="")
    steps_w = csv.writer(steps_f)
    if steps_f.tell() == 0:      # new file (fresh run, or resuming a run whose steps.csv was not copied over)
        steps_w.writerow(["step", "epoch", "loss", "obj_est", "lr", "tau_img", "tau_txt", "gamma", "step_time_s"])

    def forward_loss(image, text, idx, commit):
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            img_f, txt_f = model(image, text.input_ids, text.attention_mask)
        return loss_fn(img_f, txt_f, idx, model.logit_scale, commit=commit)

    t_run = time.time()
    nan_streak = 0
    for epoch in range(start_epoch, args.epochs):
        model.train()
        loss_fn.set_epoch(epoch, args.epochs)
        ep_loss, ep_n, ep_time, n_skipped = 0.0, 0, 0.0, 0
        torch.cuda.reset_peak_memory_stats()
        for it, (image, caption, idx) in enumerate(train_loader):
            if it >= steps_per_epoch:
                break
            t0 = time.time()
            image = image.to(device, non_blocking=True)
            idx = idx.to(device, non_blocking=True)
            text = tokenizer(list(caption), padding="max_length", truncation=True, max_length=30,
                             return_tensors="pt").to(device)

            if not closure_mode:
                opt.zero_grad(set_to_none=True)
                if temp_opt:
                    temp_opt.zero_grad(set_to_none=True)
                loss, stats = forward_loss(image, text, idx, True)
                if not torch.isfinite(loss):
                    n_skipped += 1
                    nan_streak += 1
                    if nan_streak > 50:
                        raise RuntimeError("loss is NaN/inf for 50 consecutive steps; lower the lr")
                    continue
                if scaler:
                    scaler.scale(loss).backward()
                    if args.grad_clip > 0:
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]],
                                                       args.grad_clip)
                    scaler.step(opt)
                    if temp_opt:
                        scaler.step(temp_opt)
                    scaler.update()
                else:
                    loss.backward()
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]],
                                                       args.grad_clip)
                    opt.step()
                    if temp_opt:
                        temp_opt.step()
            else:
                rng = torch.cuda.get_rng_state()     # same dropout masks in every re-evaluation
                holder, calls = {}, [0]

                def closure(commit=None):
                    if commit is None:
                        commit = calls[0] == 0
                    calls[0] += 1
                    torch.cuda.set_rng_state(rng)
                    opt.zero_grad(set_to_none=False)
                    if temp_opt:
                        temp_opt.zero_grad(set_to_none=True)
                    with torch.enable_grad():
                        l, s = forward_loss(image, text, idx, commit)
                        total = l
                        if args.weight_decay > 0 and l2_params:
                            total = total + 0.5 * args.weight_decay * sum(p.pow(2).sum() for p in l2_params)
                        (total * loss_scale).backward()
                    if loss_scale != 1.0:
                        grads = [p.grad for p in all_params if p.grad is not None]
                        torch._foreach_div_(grads, loss_scale)
                        if not torch.stack([torch.isfinite(g).all() for g in grads]).all():
                            for g in grads:          # fp16 overflow: no usable gradient at this point
                                g.zero_()
                            total = torch.full_like(total, float("inf"))
                    if commit:
                        holder["loss"], holder["stats"] = l.detach(), s
                    return total.detach()

                opt.step(closure)
                loss, stats = holder["loss"], holder["stats"]
                if temp_opt and torch.isfinite(loss):
                    temp_opt.step()
                if not torch.isfinite(loss):
                    n_skipped += 1
                    nan_streak += 1
                    if nan_streak > 50:
                        raise RuntimeError("loss is NaN/inf for 50 consecutive steps; lower the lr")

            if loss_fn.uses_global_tau:
                model.clamp_logit_scale(0.01, 1.0)
            sched.step()
            if temp_sched:
                temp_sched.step()
            global_step += 1
            if torch.isfinite(loss):
                nan_streak = 0
            dt = time.time() - t0
            ep_time += dt

            if it % args.log_every == 0 or it == steps_per_epoch - 1:
                lv = loss.item()
                ep_loss += lv
                ep_n += 1
                row = [global_step, epoch, f"{lv:.6f}",
                       f"{stats['obj_est'].item():.6f}" if "obj_est" in stats else "",
                       f"{opt.param_groups[0]['lr']:.3e}", f"{float(stats['tau_img']):.5f}",
                       f"{float(stats['tau_txt']):.5f}", f"{float(stats['gamma']):.4f}", f"{dt:.4f}"]
                steps_w.writerow(row)
                steps_f.flush()
                print(f"ep {epoch} it {it}/{steps_per_epoch} loss {lv:.4f} lr {opt.param_groups[0]['lr']:.2e} "
                      f"tau_i {float(stats['tau_img']):.4f} tau_t {float(stats['tau_txt']):.4f} "
                      f"gamma {float(stats['gamma']):.3f} {dt:.3f}s/it", flush=True)

        rec = {"epoch": epoch, "train_loss": ep_loss / max(1, ep_n), "skipped_steps": n_skipped,
               "epoch_train_time_s": ep_time, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
               "gamma": float(loss_fn.gamma)}
        if loss_fn.uses_global_tau:
            rec["tau_global"] = float(1.0 / model.logit_scale.exp())
        taus = loss_fn.tau_arrays()
        if taus is not None:
            rec.update(tau_img_mean=float(taus["tau_img"].mean()), tau_txt_mean=float(taus["tau_txt"].mean()))
            if (epoch + 1) % args.tau_save_every == 0 or epoch == args.epochs - 1:
                np.savez_compressed(out / f"tau_epoch{epoch}.npz", **taus)
        if args.optimizer == "slbfgs":
            st = opt.state["global"]
            rec["slbfgs_skipped_pairs_total"] = st["n_skipped"]

        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            t_e = time.time()
            m = evaluate_all(model, coco_loader, zs_loader, tokenizer, device, amp_dtype)
            rec.update({f"val_{k}": v for k, v in m.items()})
            rec["eval_time_s"] = time.time() - t_e
            if m["score"] > best:
                best, best_epoch = m["score"], epoch
                atomic_save({"model": model.state_dict(), "args": vars(args), "epoch": epoch, "val": m},
                            out / "checkpoint_best.pth")
            print(f"==> epoch {epoch} val: score {m['score']:.3f} | i2t R@1 {m['txt_r1']:.2f} "
                  f"t2i R@1 {m['img_r1']:.2f} | IN top1 {m['zeroshot_top1']:.2f} (best {best:.3f} @ {best_epoch})",
                  flush=True)
        history.append(rec)
        with open(out / "epochs.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            atomic_save({"model": model.state_dict(), "loss": loss_fn.state_dict(), "opt": opt.state_dict(),
                         "sched": sched.state_dict(), "temp_opt": temp_opt.state_dict() if temp_opt else None,
                         "temp_sched": temp_sched.state_dict() if temp_sched else None,
                         "scaler": scaler.state_dict() if scaler else None, "epoch": epoch, "best": best,
                         "best_epoch": best_epoch, "global_step": global_step, "history": history}, last_ckpt)
            if args.keep_epoch_ckpts:
                atomic_save({"model": {k: (v.half() if v.is_floating_point() else v)
                                       for k, v in model.state_dict().items()},
                             "args": vars(args), "epoch": epoch, "val": {k: v for k, v in rec.items()
                                                                          if k.startswith("val_")}},
                            out / f"checkpoint_epoch{epoch}.pth")
            print(f"==> saved checkpoint (epoch {epoch}) to {out}", flush=True)
        torch.cuda.empty_cache()

    steps_f.close()
    best_rec = next((h for h in history if h["epoch"] == best_epoch), {})
    summary = {"method": args.method, "optimizer": args.optimizer, "run": os.path.basename(args.output_dir),
               "best_epoch": best_epoch, "best_score": best,
               **{k: v for k, v in best_rec.items() if k.startswith("val_")},
               "final_epoch_metrics": {k: v for k, v in history[-1].items() if k.startswith("val_")} if history else {},
               "avg_epoch_train_time_s": float(np.mean([h["epoch_train_time_s"] for h in history])) if history else None,
               "peak_mem_gb": max(h["peak_mem_gb"] for h in history) if history else None,
               "wall_time_this_session_s": time.time() - t_run}
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    if args.delete_last_when_done and last_ckpt.exists():
        last_ckpt.unlink()
    print("==> done:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
