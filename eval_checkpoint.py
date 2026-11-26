"""Full validation of trained checkpoints (all 5k COCO images, all 50k ImageNet images).

  python eval_checkpoint.py --checkpoint results/iSogCLR/isogclr_adamw/checkpoint_best.pth  <data path flags>
  python eval_checkpoint.py --all --results_root results  <data path flags>     # every run's best checkpoint

Writes final_eval.json next to each checkpoint; summarize.py picks it up ("full_*" columns).
"""
import argparse
import glob
import json
import os
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

from clipopt.data import build_loaders
from clipopt.evaluate import evaluate_all
from clipopt.model import CLIP

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", default=None)
ap.add_argument("--all", action="store_true")
ap.add_argument("--results_root", default="./results")
ap.add_argument("--data_root", default="./datasets")
ap.add_argument("--train_file", default=None)
ap.add_argument("--train_image_root", default=None)
ap.add_argument("--coco_file", default=None)
ap.add_argument("--coco_image_root", default=None)
ap.add_argument("--imagenet_root", default=None)
ap.add_argument("--zs_norm", default="imagenet", choices=["imagenet", "clip"])
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--eval_batch_size", type=int, default=256)
ap.add_argument("--redo", action="store_true", help="re-evaluate even if final_eval.json exists")
a = ap.parse_args()

r = a.data_root
cfg = SimpleNamespace(
    train_file=a.train_file or os.path.join(r, "clip_train", "cc3m_train_subset.json"),
    train_image_root=a.train_image_root or os.path.join(r, "cc3m_subset_100k"),
    coco_file=a.coco_file or os.path.join(r, "clip_train", "coco_val.json"),
    coco_image_root=a.coco_image_root or os.path.join(r, "mscoco_val"),
    imagenet_root=a.imagenet_root or os.path.join(r, "imagenet", "val"),
    zs_norm=a.zs_norm, image_res=256, batch_size=128, eval_batch_size=a.eval_batch_size, workers=a.workers,
    seed=0, train_subset=1, eval_subset=0, zs_subset=0)

ckpts = [a.checkpoint] if a.checkpoint else []
if a.all:
    ckpts += sorted(p for p in glob.glob(os.path.join(a.results_root, "*", "*", "checkpoint_best.pth"))
                    if "smoke" not in p)
assert ckpts, "pass --checkpoint or --all"

device = torch.device("cuda")
_, _, coco_loader, zs_loader = build_loaders(cfg)
print(f"COCO images: {len(coco_loader.dataset)}, ImageNet images: {len(zs_loader.dataset)}")
amp = torch.float16

for ck_path in ckpts:
    out = os.path.join(os.path.dirname(ck_path), "final_eval.json")
    if os.path.exists(out) and not a.redo:
        print("skip (exists):", out)
        continue
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    ar = ck.get("args", {})
    model = CLIP(ar.get("image_encoder", "resnet50"), ar.get("text_encoder", "distilbert-base-uncased"),
                 ar.get("embed_dim", 256), pretrained=False).to(device)
    model.load_state_dict(ck["model"])
    tok = AutoTokenizer.from_pretrained(ar.get("text_encoder", "distilbert-base-uncased"))
    m = evaluate_all(model, coco_loader, zs_loader, tok, device, amp)
    m["checkpoint_epoch"] = ck.get("epoch")
    with open(out, "w") as f:
        json.dump(m, f, indent=2)
    print(f"{ck_path}: score {m['score']:.3f} | i2t R@1 {m['txt_r1']:.2f} | t2i R@1 {m['img_r1']:.2f} | "
          f"IN top1 {m['zeroshot_top1']:.2f}")
    del model
    torch.cuda.empty_cache()
