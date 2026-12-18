"""Step 1: unzip the 3 Roboflow zips and print a report (classes, counts, mapping).

    python disease/01_prepare.py

Read the report carefully: every raw class must map to a unified class (or DROP).
If you see UNKNOWN -> edit MANUAL_MAP in common.py and run again.
"""
import zipfile
from collections import Counter

import yaml

from common import RAW_DIR, EXTRACT_DIR, list_images, map_class, find_det_roots, dataset_dirs

SPLITS = ["train", "valid", "val", "test"]


def safe_map(name):
    try:
        m = map_class(name)
        return m if m else "DROP"
    except KeyError:
        return "UNKNOWN  <-- add to MANUAL_MAP"


def report_detection(root):
    cfg = yaml.safe_load(open(root / "data.yaml", encoding="utf-8"))
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    print(f"  type: OBJECT DETECTION   classes: {len(names)}")
    for i, n in enumerate(names):
        print(f"    {i:>2} {n:<30} -> {safe_map(n)}")
    for s in SPLITS:
        sd = root / s
        if not sd.exists():
            continue
        imgs = list_images(sd / "images")
        cnt, poly, empty = Counter(), 0, 0
        for img in imgs:
            lbl = sd / "labels" / (img.stem + ".txt")
            lines = lbl.read_text().split("\n") if lbl.exists() else []
            lines = [l for l in lines if l.strip()]
            if not lines:
                empty += 1
            for l in lines:
                p = l.split()
                cnt[names[int(p[0])]] += 1
                poly += len(p) > 5
        print(f"  [{s}] images={len(imgs)} empty={empty} polygon_lines={poly} boxes={dict(cnt)}")


def report_classification(root):
    print("  type: CLASSIFICATION (folder per label, multi-label = names separated by space)")
    for s in SPLITS:
        sd = root / s
        if not sd.exists():
            continue
        total = 0
        print(f"  [{s}]")
        for d in sorted(p for p in sd.iterdir() if p.is_dir()):
            n = len(list_images(d))
            total += n
            mapped = [safe_map(t) for t in d.name.split()]
            print(f"    {d.name:<45} {n:>5}  -> {mapped}")
        print(f"    total = {total}")


def main():
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    zips = sorted(RAW_DIR.glob("*.zip"))
    if not zips and not dataset_dirs():
        raise SystemExit(f"No dataset found in {RAW_DIR}")
    for z in zips:
        out = EXTRACT_DIR / z.stem
        if out.exists():
            print(f"[skip] already extracted: {out.name}")
            continue
        print(f"[unzip] {z.name} -> {out}")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(out)

    det = {}
    for root, name in find_det_roots():
        det.setdefault(name, []).append(root)
    for d in dataset_dirs():
        print("\n" + "=" * 90 + f"\n{d.name}")
        if d.name in det:
            for r in det[d.name]:
                print(f" -> {r.relative_to(d)}")
                report_detection(r)
        elif list(d.rglob("data.yaml")):
            print("  skipped (ORIGINAL duplicate version)")
        else:
            roots = [p.parent for p in d.rglob("train") if p.is_dir()]
            report_classification(roots[0] if roots else d)


if __name__ == "__main__":
    main()
