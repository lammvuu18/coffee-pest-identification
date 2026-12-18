"""Step 2: merge the 2 OBJECT DETECTION datasets into one YOLO dataset.

 - remap every class to UNIFIED_CLASSES (common.py)
 - convert polygon labels to boxes
 - remove near-duplicate images across datasets (Roboflow datasets often reuse
   the same source photos -> leakage train/test makes mAP look fake-high)

    python disease/02_merge_detection.py            # copy files
    python disease/02_merge_detection.py --link     # symlink (saves disk)
"""
import argparse
import shutil
from collections import Counter

import yaml

from common import (find_det_roots, MERGED_DIR, UNIFIED_CLASSES, list_images, map_class,
                    place, hash_many, near_duplicate_groups)

SPLIT_ALIAS = {"train": "train", "valid": "valid", "val": "valid", "test": "test"}
SPLIT_PRIORITY = {"test": 0, "valid": 1, "train": 2}


def convert_label(lbl_path, idmap, stats):
    out = []
    if not lbl_path.exists():
        return out
    for line in lbl_path.read_text().splitlines():
        p = line.split()
        if not p:
            continue
        new = idmap.get(int(p[0]))
        if new is None:
            stats["dropped_boxes"] += 1
            continue
        c = list(map(float, p[1:]))
        if len(c) == 4:
            cx, cy, w, h = c
        elif len(c) >= 6 and len(c) % 2 == 0:            # polygon -> bbox
            xs, ys = c[0::2], c[1::2]
            x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
            y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
            cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
            stats["polygons_converted"] += 1
        else:
            stats["bad_lines"] += 1
            continue
        if w <= 0 or h <= 0:
            stats["bad_lines"] += 1
            continue
        out.append(f"{new} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return out


def load_det_dataset(root, tag, stats):
    cfg = yaml.safe_load(open(root / "data.yaml", encoding="utf-8"))
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    idmap = {}
    for i, n in enumerate(names):
        m = map_class(n)
        idmap[i] = UNIFIED_CLASSES.index(m) if m else None
        print(f"   {tag}: '{n}' -> {m}")
    items = []
    for sd in sorted(p for p in root.iterdir() if p.is_dir() and p.name in SPLIT_ALIAS):
        split = SPLIT_ALIAS[sd.name]
        for img in list_images(sd / "images"):
            lines = convert_label(sd / "labels" / (img.stem + ".txt"), idmap, stats)
            items.append(dict(tag=tag, split=split, img=img, lines=lines))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--link", action="store_true", help="symlink images instead of copy")
    ap.add_argument("--dup-thr", type=int, default=4, help="dHash Hamming threshold (0 = exact)")
    ap.add_argument("--no-dedup", action="store_true")
    args = ap.parse_args()

    stats = Counter()
    items = []
    det_roots = find_det_roots()
    if len(det_roots) == 0:
        raise SystemExit("No detection dataset found. Run 01_prepare.py first.")
    for i, (root, name) in enumerate(det_roots):
        tag = f"d{i + 1}"
        print(f"[load] {tag} = {name}")
        items += load_det_dataset(root, tag, stats)
    print(f"[load] total images: {len(items)}")

    # ---------------- dedup ----------------
    keep = list(range(len(items)))
    if not args.no_dedup:
        print("[dedup] hashing images ...")
        hashes = hash_many([it["img"] for it in items])
        groups = near_duplicate_groups(hashes, args.dup_thr)
        keep = []
        for g in groups:
            g = sorted(g, key=lambda k: (SPLIT_PRIORITY[items[k]["split"]], -len(items[k]["lines"])))
            keep.append(g[0])
            for k in g[1:]:
                stats[f"dup_removed_{items[k]['split']}"] += 1
        print(f"[dedup] kept {len(keep)} / {len(items)}")

    # ---------------- write ----------------
    if MERGED_DIR.exists():
        shutil.rmtree(MERGED_DIR)
    inst = {s: Counter() for s in SPLIT_PRIORITY}
    nimg = Counter()
    for k in keep:
        it = items[k]
        name = f"{it['tag']}__{it['img'].name}"
        place(it["img"], MERGED_DIR / it["split"] / "images" / name, args.link)
        lbl = MERGED_DIR / it["split"] / "labels" / f"{it['tag']}__{it['img'].stem}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text("\n".join(it["lines"]) + ("\n" if it["lines"] else ""))
        nimg[it["split"]] += 1
        for l in it["lines"]:
            inst[it["split"]][UNIFIED_CLASSES[int(l.split()[0])]] += 1

    data = {
        "path": str(MERGED_DIR.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "names": {i: n for i, n in enumerate(UNIFIED_CLASSES)},
    }
    if nimg["test"]:
        data["test"] = "test/images"
    with open(MERGED_DIR / "data.yaml", "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)

    print("\n[stats]", dict(stats))
    for s in SPLIT_PRIORITY:
        print(f"[{s}] images={nimg[s]} boxes={dict(inst[s])}")
    print(f"\nDone -> {MERGED_DIR / 'data.yaml'}")
    if not nimg["valid"]:
        print("WARNING: no validation split! Create one from train before training.")


if __name__ == "__main__":
    main()
