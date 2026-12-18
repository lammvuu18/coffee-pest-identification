"""Step 4: use dataset 3 (CLASSIFICATION, no boxes) via label-guided pseudo-labeling.

For each image of dataset 3 (train + valid splits) we know WHICH diseases are on the
leaf (folder name, e.g. "brown_eye_spot leaf_rust") but not WHERE.
The stage-1 detector predicts boxes, and we only keep a box if its class is one of
the image-level labels. If a labelled disease is not found, the image is skipped
(an incomplete label would teach the model to ignore real lesions).

Dataset 3 TEST split is NOT used here -> keep it for 05_eval_image_level.py.

    python disease/04_pseudo_label.py --weights runs/disease/stage1/weights/best.pt
"""
import argparse
import shutil
from collections import Counter

import yaml
from ultralytics import YOLO

from common import (dataset_dirs, EXTRACT_DIR, MERGED_DIR, PL_DIR, UNIFIED_CLASSES, list_images, map_class,
                    place, hash_many, has_near_dup)


def find_cls_root():
    for d in dataset_dirs():
        if list(d.rglob("data.yaml")):
            continue
        roots = [p.parent for p in d.rglob("train") if p.is_dir()]
        if roots and any(q.is_dir() for q in roots[0].joinpath("train").iterdir()):
            return roots[0]
    raise SystemExit("Classification dataset not found in " + str(EXTRACT_DIR))


def folder_labels(name):
    labels = {map_class(t) for t in name.split()}
    labels.discard(None)
    return {UNIFIED_CLASSES.index(l) for l in labels}


def collect(root, splits):
    out = []
    for s in splits:
        sd = root / s
        if not sd.exists():
            continue
        for d in sorted(p for p in sd.iterdir() if p.is_dir()):
            labels = folder_labels(d.name)
            if not labels:
                continue  # "Unlabeled" etc.
            out += [(img, labels) for img in list_images(d)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--conf", type=float, default=0.40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--no-require-all", action="store_true",
                    help="keep image even if some labelled disease was not detected")
    ap.add_argument("--link", action="store_true")
    ap.add_argument("--dup-thr", type=int, default=4)
    args = ap.parse_args()

    if not (MERGED_DIR / "data.yaml").exists():
        raise SystemExit("Run 02_merge_detection.py first")

    # 1) copy merged dataset (human labels) into PL_DIR
    if PL_DIR.exists():
        shutil.rmtree(PL_DIR)
    eval_imgs = []
    for s in ["train", "valid", "test"]:
        for img in list_images(MERGED_DIR / s / "images"):
            place(img, PL_DIR / s / "images" / img.name, args.link)
            if s != "train":
                eval_imgs.append(img)
        for lbl in (MERGED_DIR / s / "labels").glob("*.txt") if (MERGED_DIR / s / "labels").exists() else []:
            place(lbl, PL_DIR / s / "labels" / lbl.name, False)

    # 2) candidates from dataset 3, excluding near-duplicates of val/test (leakage)
    cls_root = find_cls_root()
    cands = collect(cls_root, ["train", "valid", "val"])
    print(f"[pl] dataset 3 candidates: {len(cands)}")
    ref = hash_many(eval_imgs) if eval_imgs else []
    ch = hash_many([c[0] for c in cands])
    cands = [c for c, h in zip(cands, ch) if not has_near_dup(h, ref, args.dup_thr)]
    print(f"[pl] after removing duplicates of merged val/test: {len(cands)}")

    # 3) predict + filter
    model = YOLO(args.weights)
    stats, inst = Counter(), Counter()
    out_img = PL_DIR / "train" / "images"
    out_lbl = PL_DIR / "train" / "labels"
    out_lbl.mkdir(parents=True, exist_ok=True)
    B = 64
    for i in range(0, len(cands), B):
        chunk = cands[i:i + B]
        results = model.predict([str(c[0]) for c in chunk], conf=args.conf, imgsz=args.imgsz,
                                device=args.device, verbose=False)
        for (img, labels), r in zip(chunk, results):
            cls = r.boxes.cls.int().tolist()
            xywhn = r.boxes.xywhn.tolist()
            kept = [(c, b) for c, b in zip(cls, xywhn) if c in labels]
            stats["boxes_rejected_wrong_class"] += len(cls) - len(kept)
            covered = {c for c, _ in kept}
            if not kept:
                stats["skip_no_box"] += 1
                continue
            if not args.no_require_all and covered != labels:
                stats["skip_missing_label"] += 1
                continue
            name = f"pl__{img.stem}"
            place(img, out_img / (name + img.suffix), args.link)
            (out_lbl / (name + ".txt")).write_text(
                "".join(f"{c} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}\n" for c, b in kept))
            stats["images_added"] += 1
            for c, _ in kept:
                inst[UNIFIED_CLASSES[c]] += 1
        print(f"  {min(i + B, len(cands))}/{len(cands)}", end="\r")

    data = yaml.safe_load(open(MERGED_DIR / "data.yaml"))
    data["path"] = str(PL_DIR.resolve())
    with open(PL_DIR / "data.yaml", "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)

    print("\n[pl stats]", dict(stats))
    print("[pl boxes added]", dict(inst))
    print(f"Done -> {PL_DIR / 'data.yaml'}")
    print("TIP: open a few files in PL_DIR/train/images/pl__* with their labels to check quality.")


if __name__ == "__main__":
    main()
