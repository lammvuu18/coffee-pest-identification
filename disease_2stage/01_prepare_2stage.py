"""Step 1: Prepare clean, ZERO-LEAKAGE datasets for both stages.

Outputs:
  1. DATASETS/coffee_leaf_det/       <- Model A (YOLO 1-class coffee_leaf detector)
  2. DATASETS/coffee_disease_cls/    <- Model B (Multi-label disease classifier)
       crops/                        <- cropped individual leaves from Dataset 2
       manifest.csv                  <- all samples across BRACOL + Det2 + Cls3
                                        with binary labels y_* and known-class masks m_*

Key data-quality safeguards:
  - Groups by base photo name (before '.rf.') before splitting so Roboflow
    augmented copies NEVER leak between train / valid / test.
  - For Dataset 3 (775 unique photos expanded ~9x by Roboflow with black borders),
    picks the 1 cleanest copy per base photo (minimal black borders) and applies
    multi-label stratified splitting (70% train / 15% valid / 15% test).
  - Applies per-dataset known-class masks so unannotated classes are never falsely
    treated as negatives (e.g., Dataset 3 has no phoma labels; BRACOL diseased leaves
    have no red_spider_mite labels; Dataset 2 diseased leaves only annotate rust & mite;
    Healthy leaves from BRACOL & Dataset 2 are verified negative for ALL 5 diseases).

Usage (from coffee_tree_project/):
    ./venv/bin/python disease_2stage/01_prepare_2stage.py
"""
import argparse
import csv
import random
import shutil
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageOps

from common_2stage import (
    CLS_DIR,
    DISEASE_TO_IDX,
    DISEASES,
    LEAF_DET_DIR,
    base_photo_id,
    border_black_ratio,
    find_bracol_root,
    find_cls3_root,
    find_det2_root,
    list_images,
    map_class,
    place,
    poly_or_box_to_xyxy,
)

SPLIT_ALIAS = {"train": "train", "valid": "valid", "val": "valid", "test": "test"}
SPLIT_PRIORITY = {"test": 0, "valid": 1, "train": 2}


def parse_yolo_file(lbl_path: Path, unrotate_90cw: bool = False):
    """Return list of (cls_id, x1, y1, x2, y2).

    If unrotate_90cw=True, reverses the 90-degree CW label rotation bug in
    Coffee_Leaf_Disease.v1i.yolov11 (where labels were exported rotated 90 deg CW
    relative to the landscape JPEG pixels): (x_img, y_img) = (y_lbl, 1 - x_lbl).
    """
    boxes = []
    if not lbl_path.exists():
        return boxes
    for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        p = line.split()
        if not p:
            continue
        cls_id = int(p[0])
        vals = list(map(float, p[1:]))
        xyxy = poly_or_box_to_xyxy(vals)
        if xyxy is None:
            continue
        x1, y1, x2, y2 = xyxy
        if unrotate_90cw:
            x1, y1, x2, y2 = y1, 1.0 - x2, y2, 1.0 - x1
        boxes.append((cls_id, x1, y1, x2, y2))
    return boxes


def load_yaml_names(root: Path):
    cfg = yaml.safe_load(open(root / "data.yaml", encoding="utf-8"))
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return names


def build_det2_deduped(det2_root: Path, unrotate_90cw: bool = True):
    """Load Dataset 2 and deduplicate by base photo name (priority: test > valid > train)."""
    names = load_yaml_names(det2_root)
    by_base = defaultdict(list)
    total_raw = 0
    for sd in sorted(p for p in det2_root.iterdir() if p.is_dir() and p.name in SPLIT_ALIAS):
        split = SPLIT_ALIAS[sd.name]
        for img in list_images(sd / "images"):
            total_raw += 1
            boxes = parse_yolo_file(sd / "labels" / f"{img.stem}.txt", unrotate_90cw=unrotate_90cw)
            by_base[base_photo_id(img)].append((split, img, boxes))

    kept = []
    for bid, entries in sorted(by_base.items()):
        # Pick highest-priority split (test > valid > train), then most boxes
        entries.sort(key=lambda e: (SPLIT_PRIORITY[e[0]], -len(e[2]), e[1].name))
        split, img, boxes = entries[0]
        kept.append((split, bid, img, boxes))
    print(f"[Det2] raw={total_raw} -> unique base photos={len(kept)} (zero split leakage, unrotate_90cw={unrotate_90cw})")
    return names, kept


def write_leaf_detector_dataset(det2_kept, link: bool):
    """Build Model A dataset: 1 class 'coffee_leaf' from deduplicated Dataset 2."""
    if LEAF_DET_DIR.exists():
        shutil.rmtree(LEAF_DET_DIR)

    nimg, nbox = Counter(), Counter()
    for split, bid, img, boxes in det2_kept:
        out_img = LEAF_DET_DIR / split / "images" / img.name
        place(img, out_img, link=link)
        lines = []
        for _, x1, y1, x2, y2 in boxes:
            w, h = x2 - x1, y2 - y1
            if w < 0.015 or h < 0.015:
                continue
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        out_lbl = LEAF_DET_DIR / split / "labels" / f"{img.stem}.txt"
        out_lbl.parent.mkdir(parents=True, exist_ok=True)
        out_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        nimg[split] += 1
        nbox[split] += len(lines)

    data = {
        "path": str(LEAF_DET_DIR.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": {0: "coffee_leaf"},
    }
    with open(LEAF_DET_DIR / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)

    print(f"[Model A] Leaf detector dataset -> {LEAF_DET_DIR / 'data.yaml'}")
    for s in ["train", "valid", "test"]:
        print(f"  [{s:<5}] images={nimg[s]:>4}  coffee_leaf_boxes={nbox[s]:>4}")

    # Save 6 visual sanity-check previews so box alignment can be verified at a glance
    prev_dir = LEAF_DET_DIR / "preview_boxes"
    prev_dir.mkdir(parents=True, exist_ok=True)
    for split, bid, img, boxes in [e for e in det2_kept if e[3]][:6]:
        with Image.open(img) as im_raw:
            im = ImageOps.exif_transpose(im_raw).convert("RGB")
        W, H = im.size
        draw = ImageDraw.Draw(im)
        for _, x1, y1, x2, y2 in boxes:
            draw.rectangle([x1 * W, y1 * H, x2 * W, y2 * H], outline=(0, 255, 0), width=max(4, W // 300))
        im.thumbnail((1024, 1024))
        im.save(prev_dir / f"{split}__{bid}.jpg", quality=90)
    print(f"[Model A] Visual sanity previews -> {prev_dir}")


def collect_bracol_rows(bracol_root: Path):
    """Extract image-level multi-label rows from BRACOL REVIEWED."""
    names = load_yaml_names(bracol_root)
    rows = []
    for sd in sorted(p for p in bracol_root.iterdir() if p.is_dir() and p.name in SPLIT_ALIAS):
        split = SPLIT_ALIAS[sd.name]
        for img in list_images(sd / "images"):
            boxes = parse_yolo_file(sd / "labels" / f"{img.stem}.txt")
            y = [0] * len(DISEASES)
            for cls_id, *_ in boxes:
                mapped = map_class(names[cls_id])
                if mapped is not None:
                    y[DISEASE_TO_IDX[mapped]] = 1
            # Empty label file in BRACOL = verified healthy leaf -> negative for ALL 5 diseases.
            # Diseased leaf in BRACOL = annotated for 4 classes (not red_spider_mite).
            if sum(y) == 0:
                m = [1, 1, 1, 1, 1]
            else:
                m = [1, 1, 1, 1, 0]
            rows.append({
                "split": split,
                "source": "bracol",
                "base_id": f"bracol__{base_photo_id(img)}",
                "image_path": str(img.resolve()),
                "y": y,
                "m": m,
            })
    return rows


def collect_det2_crop_rows(names, det2_kept, crops_dir: Path, pad_frac: float = 0.08):
    """Crop individual leaves from Dataset 2 for Model B (using leak-free splits)."""
    crops_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    skipped_small = 0
    for split, bid, img_path, boxes in det2_kept:
        if not boxes:
            continue
        with Image.open(img_path) as im_raw:
            im = ImageOps.exif_transpose(im_raw).convert("RGB")
            W, H = im.size
            for k, (cls_id, x1, y1, x2, y2) in enumerate(boxes):
                bw, bh = x2 - x1, y2 - y1
                # Skip tiny cropped edge fragments that don't show a usable leaf
                if bw < 0.08 or bh < 0.08 or (bw * bh) < 0.015:
                    skipped_small += 1
                    continue
                px, py = bw * pad_frac, bh * pad_frac
                cx1 = max(0, int(round((x1 - px) * W)))
                cy1 = max(0, int(round((y1 - py) * H)))
                cx2 = min(W, int(round((x2 + px) * W)))
                cy2 = min(H, int(round((y2 + py) * H)))
                if (cx2 - cx1) < 32 or (cy2 - cy1) < 32:
                    skipped_small += 1
                    continue
                crop = im.crop((cx1, cy1, cx2, cy2))
                crop_out = crops_dir / split / f"{bid}__b{k}.jpg"
                crop_out.parent.mkdir(parents=True, exist_ok=True)
                crop.save(crop_out, quality=95)

                raw_cls = names[cls_id]
                mapped = map_class(raw_cls)
                y = [0] * len(DISEASES)
                if mapped is None:
                    # Healthy field leaf -> verified negative for ALL 5 diseases
                    m = [1, 1, 1, 1, 1]
                else:
                    y[DISEASE_TO_IDX[mapped]] = 1
                    # Dataset 2 only annotated rust & red_spider_mite (not brown_eye_spot/miner/phoma)
                    m = [0, 0, 1, 0, 1]

                rows.append({
                    "split": split,
                    "source": "det2_crop",
                    "base_id": f"det2__{bid}",
                    "image_path": str(crop_out.resolve()),
                    "y": y,
                    "m": m,
                })
    print(f"[Det2 crops] saved={len(rows)} leaf crops (skipped {skipped_small} tiny fragments)")
    return rows


def stratified_multilabel_split(items, seed: int = 42, val_ratio: float = 0.15, test_ratio: float = 0.15):
    """Iterative multi-label stratification on unique base photos (70/15/15)."""
    rng = random.Random(seed)
    n = len(items)
    target_n = {
        "test": round(n * test_ratio),
        "valid": round(n * val_ratio),
    }
    target_n["train"] = n - target_n["test"] - target_n["valid"]

    # Desired positive counts per class per split
    n_cls = len(DISEASES)
    cls_tot = [sum(it["y"][c] for it in items) for c in range(n_cls)]
    desired = {
        s: [cls_tot[c] * (target_n[s] / n) for c in range(n_cls)]
        for s in ["train", "valid", "test"]
    }
    rem_split = dict(target_n)
    remaining = set(range(n))
    assigned = {}

    while remaining:
        # Find rarest remaining class with >0 remaining examples
        counts = [sum(items[i]["y"][c] for i in remaining) for c in range(n_cls)]
        pos_classes = [c for c, cnt in enumerate(counts) if cnt > 0]
        if pos_classes:
            min_cnt = min(counts[c] for c in pos_classes)
            rarest_c = rng.choice([c for c in pos_classes if counts[c] == min_cnt])
            pool = [i for i in remaining if items[i]["y"][rarest_c] == 1]
        else:
            rarest_c = None
            pool = list(remaining)

        rng.shuffle(pool)
        for i in pool:
            if rarest_c is not None:
                best_val = max(desired[s][rarest_c] for s in ["train", "valid", "test"])
                cands = [s for s in ["train", "valid", "test"] if abs(desired[s][rarest_c] - best_val) < 1e-9]
            else:
                cands = ["train", "valid", "test"]
            # Tie-break by largest remaining split capacity
            max_rem = max(rem_split[s] for s in cands)
            cands = [s for s in cands if rem_split[s] == max_rem]
            chosen = rng.choice(cands)

            assigned[i] = chosen
            remaining.remove(i)
            rem_split[chosen] -= 1
            for c in range(n_cls):
                if items[i]["y"][c] == 1:
                    desired[chosen][c] -= 1.0

    for i, it in enumerate(items):
        it["split"] = assigned[i]
    return items


def _border_score(img_path: Path):
    return round(border_black_ratio(img_path), 4), -img_path.stat().st_size, img_path.name


def collect_cls3_rows(cls3_root: Path, seed: int = 42):
    """Deduplicate Dataset 3 to 1 cleanest original image per base photo & stratified split."""
    by_base = defaultdict(list)
    total_raw = 0
    for split_name in ["train", "valid", "val", "test"]:
        sd = cls3_root / split_name
        if not sd.exists():
            continue
        for folder in sorted(p for p in sd.iterdir() if p.is_dir()):
            labels = {map_class(tok) for tok in folder.name.split()}
            labels.discard(None)
            if not labels:
                continue  # skip Unlabeled
            for img in list_images(folder):
                total_raw += 1
                by_base[base_photo_id(img)].append((img, labels))

    print(f"[Cls3] raw={total_raw} -> {len(by_base)} unique base photos (scanning borders to pick cleanest copy...)")
    all_imgs = [img for entries in by_base.values() for img, _ in entries]
    with Pool(8) as pool:
        scores = dict(zip(all_imgs, pool.map(_border_score, all_imgs, chunksize=64)))

    items = []
    for bid, entries in sorted(by_base.items()):
        # Pick copy with fewest black border pixels (avoids Roboflow rotation/letterbox padding)
        best_img, best_labels = min(entries, key=lambda e: scores[e[0]])
        y = [0] * len(DISEASES)
        for lbl in best_labels:
            y[DISEASE_TO_IDX[lbl]] = 1
        # Dataset 3 annotated 4 diseases, NOT phoma
        m = [1, 1, 1, 0, 1]
        items.append({
            "split": None,
            "source": "cls3",
            "base_id": f"cls3__{bid}",
            "image_path": str(best_img.resolve()),
            "y": y,
            "m": m,
        })

    return stratified_multilabel_split(items, seed=seed)


def print_summary(rows):
    print("\n" + "=" * 95)
    print("MODEL B (MULTI-LABEL CLASSIFIER) — ZERO-LEAKAGE DATASET SUMMARY")
    print("=" * 95)
    # Verify zero base_id leakage across splits
    split_bases = defaultdict(set)
    for r in rows:
        split_bases[r["split"]].add(r["base_id"])
    tr_va = split_bases["train"] & split_bases["valid"]
    tr_te = split_bases["train"] & split_bases["test"]
    va_te = split_bases["valid"] & split_bases["test"]
    print(f"Leakage check (base_id overlaps): train&valid={len(tr_va)}  train&test={len(tr_te)}  valid&test={len(va_te)}")
    assert len(tr_va) == 0 and len(tr_te) == 0 and len(va_te) == 0, "Split leakage detected!"

    for split in ["train", "valid", "test"]:
        sub = [r for r in rows if r["split"] == split]
        src_cnt = Counter(r["source"] for r in sub)
        healthy_cnt = sum(1 for r in sub if sum(r["y"]) == 0)
        print(f"\n[{split.upper():<5}] total={len(sub):>4}  sources={dict(src_cnt)}  healthy={healthy_cnt}")
        for i, d in enumerate(DISEASES):
            pos = sum(1 for r in sub if r["m"][i] == 1 and r["y"][i] == 1)
            neg = sum(1 for r in sub if r["m"][i] == 1 and r["y"][i] == 0)
            unk = sum(1 for r in sub if r["m"][i] == 0)
            print(f"  {d:<18} pos={pos:>4}   known_neg={neg:>4}   masked_out={unk:>4}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--link", action="store_true", help="symlink images for Model A instead of copy")
    ap.add_argument("--no-unrotate-det2", action="store_true",
                    help="disable the 90-deg CCW label alignment fix for Coffee_Leaf_Disease.v1i.yolov11")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    bracol_root = find_bracol_root()
    det2_root = find_det2_root()
    cls3_root = find_cls3_root()
    print(f"Found datasets:\n  BRACOL: {bracol_root}\n  Det2  : {det2_root}\n  Cls3  : {cls3_root}\n")

    # Part A: Leaf Detector (Model A)
    det2_names, det2_kept = build_det2_deduped(det2_root, unrotate_90cw=not args.no_unrotate_det2)
    write_leaf_detector_dataset(det2_kept, link=args.link)

    # Part B: Multi-Label Disease Classifier (Model B)
    if CLS_DIR.exists():
        shutil.rmtree(CLS_DIR)
    CLS_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    rows += collect_bracol_rows(bracol_root)
    rows += collect_det2_crop_rows(det2_names, det2_kept, CLS_DIR / "crops")
    rows += collect_cls3_rows(cls3_root, seed=args.seed)

    manifest_path = CLS_DIR / "manifest.csv"
    fieldnames = (
        ["split", "source", "base_id", "image_path"]
        + [f"y_{d}" for d in DISEASES]
        + [f"m_{d}" for d in DISEASES]
    )
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            rec = {
                "split": r["split"],
                "source": r["source"],
                "base_id": r["base_id"],
                "image_path": r["image_path"],
            }
            for i, d in enumerate(DISEASES):
                rec[f"y_{d}"] = r["y"][i]
                rec[f"m_{d}"] = r["m"][i]
            w.writerow(rec)

    print_summary(rows)
    print(f"\nSaved classifier manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
