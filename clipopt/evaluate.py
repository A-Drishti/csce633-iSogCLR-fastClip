"""Validation metrics used for model selection (same definitions as the course clip.py):
MSCOCO image->text and text->image Recall@K, ImageNet zero-shot top-K accuracy, and the project
score = mean(txt_r1, img_r1, zeroshot_top1)."""
import warnings

import torch
import torch.nn.functional as F

from .imagenet_classes import IMAGENET_ZEROSHOT


def _tok(tokenizer, texts, device):
    return tokenizer(texts, padding="max_length", truncation=True, max_length=30, return_tensors="pt").to(device)


@torch.no_grad()
def retrieval_eval(model, loader, tokenizer, device, amp_dtype=None):
    model.eval()
    ds = loader.dataset
    with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
        txt = []
        for i in range(0, len(ds.text), 256):
            t = _tok(tokenizer, ds.text[i: i + 256], device)
            txt.append(model.encode_text(t.input_ids, t.attention_mask).float())
        txt = torch.cat(txt)
        img = torch.cat([model.encode_image(x.to(device, non_blocking=True)).float() for x, _ in loader])
    img, txt = F.normalize(img, dim=-1), F.normalize(txt, dim=-1)
    sims = img @ txt.t()                                   # [N_img, N_txt]

    txt2img = torch.tensor(ds.txt2img, device=device)
    # image -> text: rank of the best ground-truth caption
    gt = torch.zeros_like(sims, dtype=torch.bool)
    gt[txt2img, torch.arange(len(txt2img), device=device)] = True
    best_gt = sims.masked_fill(~gt, float("-inf")).max(dim=1).values
    rank_i2t = (sims > best_gt[:, None]).sum(dim=1)
    # text -> image
    sims_t = sims.t()
    pos = sims_t.gather(1, txt2img[:, None])
    rank_t2i = (sims_t > pos).sum(dim=1)

    res = {}
    for k in (1, 5, 10):
        res[f"txt_r{k}"] = 100.0 * (rank_i2t < k).float().mean().item()
        res[f"img_r{k}"] = 100.0 * (rank_t2i < k).float().mean().item()
    res["txt_r_mean"] = (res["txt_r1"] + res["txt_r5"] + res["txt_r10"]) / 3
    res["img_r_mean"] = (res["img_r1"] + res["img_r5"] + res["img_r10"]) / 3
    res["r_mean"] = (res["txt_r_mean"] + res["img_r_mean"]) / 2
    return res


@torch.no_grad()
def zeroshot_eval(model, loader, tokenizer, device, amp_dtype=None):
    model.eval()
    classes, templates = IMAGENET_ZEROSHOT["classes"], IMAGENET_ZEROSHOT["templates"]
    base = loader.dataset.dataset if isinstance(loader.dataset, torch.utils.data.Subset) else loader.dataset
    if hasattr(base, "classes") and len(base.classes) != len(classes):
        warnings.warn(f"ImageNet folder has {len(base.classes)} classes but {len(classes)} class names; "
                      "zero-shot labels assume the standard sorted-wnid order of all 1000 classes.")
    with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
        W = []
        for c in classes:
            t = _tok(tokenizer, [tpl(c) for tpl in templates], device)
            e = model.encode_text(t.input_ids, t.attention_mask).float().mean(dim=0)
            W.append(e / e.norm())
        W = torch.stack(W, dim=1)                          # [d, 1000]
        correct = {1: 0, 5: 0, 10: 0}
        n = 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model.encode_image(x).float() @ W
            top = logits.topk(10, dim=1).indices
            hit = top == y[:, None]
            for k in correct:
                correct[k] += hit[:, :k].any(dim=1).sum().item()
            n += y.numel()
    return {f"zeroshot_top{k}": 100.0 * v / n for k, v in correct.items()}


def evaluate_all(model, coco_loader, zs_loader, tokenizer, device, amp_dtype=None):
    r = retrieval_eval(model, coco_loader, tokenizer, device, amp_dtype)
    z = zeroshot_eval(model, zs_loader, tokenizer, device, amp_dtype)
    out = {**r, **z}
    out["score"] = (out["txt_r1"] + out["img_r1"] + out["zeroshot_top1"]) / 3   # project ranking metric
    return out
