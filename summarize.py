"""Collect every run under results/iSogCLR and results/FastCLIP into tables and plots.

  python summarize.py                    # both folders
  python summarize.py --roots iSogCLR    # one folder

Writes into each results/<root>/ :
  summary.csv, summary.md, summary.tex   best validation metrics per run (report-ready)
  curve_val_score.png      validation score vs epoch, one line per run
  curve_val_<metric>.png   i2t R@1, t2i R@1, ImageNet top-1 vs epoch
  curve_train_loss.png     training loss vs epoch
  tau_hist_<run>.png       final per-sample temperature distribution (iSogCLR / FastCLIP-v2)
"""
import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Categorical order (fixed, never cycled). More than 8 runs in one plot -> split by method (--by_method).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"

COLS = [("run", "Run"), ("method", "Method"), ("optimizer", "Optimizer"), ("best_epoch", "Best ep."),
        ("val_txt_r1", "I2T R@1"), ("val_img_r1", "T2I R@1"), ("val_zeroshot_top1", "IN Top-1"),
        ("val_score", "Score"), ("full_zeroshot_top1", "IN Top-1 (50k)"), ("full_score", "Score (50k)"),
        ("val_r_mean", "COCO R-mean"), ("avg_epoch_train_time_s", "s/epoch"),
        ("peak_mem_gb", "Peak GB")]


def load_runs(root):
    runs = []
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if "smoke" in os.path.basename(d):
            continue
        ep_file = os.path.join(d, "epochs.jsonl")
        if not os.path.isfile(ep_file):
            continue
        epochs = [json.loads(l) for l in open(ep_file) if l.strip()]
        epochs = [e for e in epochs if e.get("epoch", -1) >= 0]
        args = json.load(open(os.path.join(d, "args.json"))) if os.path.exists(os.path.join(d, "args.json")) else {}
        summ = json.load(open(os.path.join(d, "summary.json"))) if os.path.exists(os.path.join(d, "summary.json")) else None
        if summ is None and epochs:   # run still in progress: build a partial summary
            ev = [e for e in epochs if "val_score" in e]
            b = max(ev, key=lambda e: e["val_score"]) if ev else {}
            summ = {"method": args.get("method"), "optimizer": args.get("optimizer"), "best_epoch": b.get("epoch"),
                    **{k: v for k, v in b.items() if k.startswith("val_")},
                    "avg_epoch_train_time_s": float(np.mean([e["epoch_train_time_s"] for e in epochs])),
                    "peak_mem_gb": max(e["peak_mem_gb"] for e in epochs), "in_progress": True}
        if summ is None:
            continue
        summ["run"] = os.path.basename(d)
        fe = os.path.join(d, "final_eval.json")
        if os.path.exists(fe):     # full 50k-ImageNet evaluation from eval_checkpoint.py
            full = json.load(open(fe))
            for k in ("txt_r1", "img_r1", "zeroshot_top1", "score"):
                summ[f"full_{k}"] = full.get(k)
        runs.append({"dir": d, "name": os.path.basename(d), "epochs": epochs, "summary": summ})
    return runs


def fmt(v):
    return f"{v:.2f}" if isinstance(v, float) else ("" if v is None else str(v))


def write_tables(root, runs):
    rows = sorted((r["summary"] for r in runs), key=lambda s: -(s.get("val_score") or -1))
    with open(os.path.join(root, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([c for c, _ in COLS] + ["in_progress"])
        for s in rows:
            w.writerow([s.get(c) for c, _ in COLS] + [s.get("in_progress", False)])
    with open(os.path.join(root, "summary.md"), "w") as f:
        f.write("| " + " | ".join(h for _, h in COLS) + " |\n|" + "---|" * len(COLS) + "\n")
        for s in rows:
            f.write("| " + " | ".join(fmt(s.get(c)) for c, _ in COLS) + " |\n")
    keep = COLS[1:8] + [c for c in COLS if c[0] == "full_score"]
    with open(os.path.join(root, "summary.tex"), "w") as f:
        f.write("\\begin{tabular}{ll" + "r" * (len(keep) - 2) + "}\n\\toprule\n")
        f.write(" & ".join(h for _, h in keep) + " \\\\\n\\midrule\n")
        for s in rows:
            f.write(" & ".join(fmt(s.get(c)).replace("_", "\\_") for c, _ in keep) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def _style(ax, title, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, loc="left", fontsize=12)
    ax.set_xlabel("Epoch", color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color=GRID, linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)


def plot_curve(root, runs, key, title, ylabel, fname):
    runs = [r for r in runs if any(key in e for e in r["epochs"])]
    if not runs:
        return
    if len(runs) > len(SERIES):
        print(f"[{root}] {len(runs)} runs > {len(SERIES)} colors; plotting the top {len(SERIES)} by best score")
        runs = sorted(runs, key=lambda r: -(r["summary"].get("val_score") or -1))[: len(SERIES)]
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=SURFACE)
    for color, r in zip(SERIES, sorted(runs, key=lambda r: r["name"])):   # color follows the run name
        xs = [e["epoch"] for e in r["epochs"] if key in e]
        ys = [e[key] for e in r["epochs"] if key in e]
        ax.plot(xs, ys, color=color, linewidth=2, marker="o" if len(xs) < 4 else None, markersize=5,
                label=r["name"])
    _style(ax, title, ylabel)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(root, fname), dpi=150)
    plt.close(fig)


def plot_tau(root, r):
    files = sorted(glob.glob(os.path.join(r["dir"], "tau_epoch*.npz")),
                   key=lambda p: int(p.split("tau_epoch")[1].split(".")[0]))
    if not files:
        return
    d = np.load(files[-1])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), facecolor=SURFACE, sharey=True)
    for ax, key, title in zip(axes, ("tau_img", "tau_txt"), ("Image temperatures", "Text temperatures")):
        v = d[key]
        ax.hist(v, bins=60, color=SERIES[0], edgecolor=SURFACE, linewidth=0.5)
        _style(ax, f"{title} ({os.path.basename(files[-1])[:-4]})", "Count")
        ax.set_xlabel("tau", color=INK2)
        ax.axvline(float(np.median(v)), color=INK2, linestyle="--", linewidth=1)
        ax.annotate(f"median {np.median(v):.4f}", (float(np.median(v)), ax.get_ylim()[1] * 0.9),
                    xytext=(4, 0), textcoords="offset points", color=INK2, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(root, f"tau_hist_{r['name']}.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default="./results")
    ap.add_argument("--roots", nargs="+", default=["iSogCLR", "FastCLIP"])
    a = ap.parse_args()
    for name in a.roots:
        root = os.path.join(a.results_root, name)
        runs = load_runs(root)
        if not runs:
            print(f"[{root}] no runs found")
            continue
        write_tables(root, runs)
        plot_curve(root, runs, "val_score", "Validation score  (I2T R@1 + T2I R@1 + IN top-1) / 3", "Score (%)",
                   "curve_val_score.png")
        plot_curve(root, runs, "val_txt_r1", "MSCOCO image-to-text Recall@1", "R@1 (%)", "curve_val_txt_r1.png")
        plot_curve(root, runs, "val_img_r1", "MSCOCO text-to-image Recall@1", "R@1 (%)", "curve_val_img_r1.png")
        plot_curve(root, runs, "val_zeroshot_top1", "ImageNet zero-shot top-1", "Accuracy (%)",
                   "curve_val_zeroshot_top1.png")
        plot_curve(root, runs, "train_loss", "Training loss (surrogate)", "Loss", "curve_train_loss.png")
        for r in runs:
            plot_tau(root, r)
        print(f"[{root}] {len(runs)} runs ->", os.path.join(root, "summary.md"))
        print(open(os.path.join(root, "summary.md")).read())


if __name__ == "__main__":
    main()
