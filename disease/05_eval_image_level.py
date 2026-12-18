"""Step 6: image-level evaluation on dataset 3 TEST split (never used for training).

An image is predicted to have disease X if the detector finds >=1 box of X.
Compares stage1 vs stage2 and helps choose the confidence threshold.

    python disease/05_eval_image_level.py --weights runs/disease/stage1/weights/best.pt runs/disease/stage2/weights/best.pt
"""
import argparse
from collections import Counter

from ultralytics import YOLO

from common import UNIFIED_CLASSES
import importlib

pl = importlib.import_module("04_pseudo_label")


def evaluate(weights, items, conf, imgsz, device):
    model = YOLO(weights)
    tp, fp, fn = Counter(), Counter(), Counter()
    exact = 0
    B = 64
    for i in range(0, len(items), B):
        chunk = items[i:i + B]
        res = model.predict([str(c[0]) for c in chunk], conf=conf, imgsz=imgsz,
                            device=device, verbose=False)
        for (_, gt), r in zip(chunk, res):
            pred = set(r.boxes.cls.int().tolist())
            exact += pred == gt
            for c in range(len(UNIFIED_CLASSES)):
                tp[c] += (c in pred) and (c in gt)
                fp[c] += (c in pred) and (c not in gt)
                fn[c] += (c not in pred) and (c in gt)
    print(f"\n=== {weights}  conf={conf}  ({len(items)} images)")
    print(f"{'class':<18}{'P':>8}{'R':>8}{'F1':>8}{'support':>9}")
    f1s = []
    for c, n in enumerate(UNIFIED_CLASSES):
        sup = tp[c] + fn[c]
        if sup == 0:
            continue
        p = tp[c] / max(1, tp[c] + fp[c])
        r = tp[c] / max(1, sup)
        f1 = 2 * p * r / max(1e-9, p + r)
        f1s.append(f1)
        print(f"{n:<18}{p:>8.3f}{r:>8.3f}{f1:>8.3f}{sup:>9}")
    print(f"macro-F1 = {sum(f1s) / max(1, len(f1s)):.3f}   exact-match acc = {exact / len(items):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--conf", type=float, nargs="+", default=[0.25, 0.4])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    items = pl.collect(pl.find_cls_root(), ["test"])
    if not items:
        raise SystemExit("Dataset 3 has no test split")
    for w in args.weights:
        for c in args.conf:
            evaluate(w, items, c, args.imgsz, args.device)


if __name__ == "__main__":
    main()
