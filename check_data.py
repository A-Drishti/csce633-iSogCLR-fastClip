"""Find the correct dataset paths for train.py and print the flags to use.

    python check_data.py [--data_root .\\datasets]
"""
import argparse
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--data_root", default=os.path.join(".", "datasets"))
ap.add_argument("--out", default="data_flags.txt", help="where to write the flags (one file per job on HPRC)")
_a = ap.parse_args()
r = _a.data_root
flags = []


def find_root(ann_file, candidates, label):
    ann = json.load(open(ann_file))
    print(f"\n[{label}] {ann_file}: {len(ann)} entries")
    print("  first entry:", {k: (v if not isinstance(v, list) else v[:2]) for k, v in ann[0].items()})
    probe = [a["image"] for a in ann[:: max(1, len(ann) // 20)][:20]]
    for c in candidates:
        ok = sum(os.path.isfile(os.path.join(c, p)) for p in probe)
        print(f"  try image root {c!r}: {ok}/{len(probe)} sample images found")
        if ok == len(probe):
            return c, ann
    return None, ann


def walk_dirs(base, depth=3):
    out = [base]
    for root, dirs, _ in os.walk(base):
        if root[len(base):].count(os.sep) >= depth:
            dirs[:] = []
            continue
        out += [os.path.join(root, d) for d in dirs]
    return out


# ---- training set
tr_file = os.path.join(r, "clip_train", "cc3m_train_subset.json")
root, _ = find_root(tr_file, [os.path.join(r, "cc3m_subset_100k"), r] + walk_dirs(os.path.join(r, "cc3m_subset_100k")),
                    "train")
if root:
    print("  OK ->", root)
    flags.append(f"--train_image_root {root}")
else:
    print("  !! could not locate training images; check the 'image' field above")

# ---- COCO
co_file = os.path.join(r, "clip_train", "coco_val.json")
root, ann = find_root(co_file, [os.path.join(r, "mscoco_val"), r] + walk_dirs(os.path.join(r, "mscoco_val")), "coco")
if root:
    caps = ann[0]["caption"]
    print("  OK ->", root, f"| captions per image: {len(caps) if isinstance(caps, list) else 1}")
    flags.append(f"--coco_image_root {root}")
else:
    print("  !! could not locate COCO images; check the 'image' field above")

# ---- ImageNet
print("\n[imagenet]")
found = None
for c in [os.path.join(r, "imagenet", "val"), os.path.join(r, "val")] + walk_dirs(os.path.join(r, "val"), 2):
    if not os.path.isdir(c):
        continue
    subs = [d for d in os.listdir(c) if os.path.isdir(os.path.join(c, d))]
    if len(subs) >= 100:
        n_img = sum(len(os.listdir(os.path.join(c, d))) for d in subs)
        print(f"  {c}: {len(subs)} class folders, {n_img} images (e.g. {sorted(subs)[:3]})")
        if len(subs) != 1000:
            print("  !! expected 1000 class folders; zero-shot labels assume the standard 1000-class order")
        found = c
        break
    else:
        print(f"  {c}: {len(subs)} subfolders (not a class-folder layout)")
if found:
    flags.append(f"--imagenet_root {found}")
else:
    print("  !! no ImageNet class-folder directory found under", r)

print("\n=== add these flags to every train.py command ===")
line = " ".join([f"--data_root {r}"] + flags)
print(line)
with open(_a.out, "w") as f:                # read by the Colab / HPRC notebooks
    f.write(line + "\n")
print(f"(saved to {_a.out})")
if len(flags) < 3:
    raise SystemExit("data check failed: see the '!!' lines above")
