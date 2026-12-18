"""Shared config and helpers for the 2-stage coffee disease pipeline.

Stage A (Model A): YOLO coffee leaf detector trained on real field leaves
                   (Coffee_Leaf_Disease.v1i.yolov11, all classes -> coffee_leaf).
Stage B (Model B): Multi-label disease classifier (ConvNeXt) trained on 100%
                   human labels across all 3 datasets with per-dataset class
                   masking and strict group-split deduplication (0% leakage).

Diseases (5 binary outputs; all-zero = healthy):
    0: brown_eye_spot   (Cercospora)
    1: leaf_miner       (Miner)
    2: leaf_rust        (Rust)
    3: phoma            (Phoma)
    4: red_spider_mite  (Red Spider Mite)
"""
from pathlib import Path
import os
import shutil

import numpy as np
from PIL import Image, ImageOps

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

PROJECT_DIR = Path(__file__).resolve().parents[1]  # coffee_tree_project
RAW_DIR = PROJECT_DIR / "DATASETS-2" if (PROJECT_DIR / "DATASETS-2").exists() else PROJECT_DIR
DATASETS_DIR = PROJECT_DIR / "DATASETS"
LEAF_DET_DIR = DATASETS_DIR / "coffee_leaf_det"
CLS_DIR = DATASETS_DIR / "coffee_disease_cls"
RUNS_DIR = PROJECT_DIR / "runs" / "disease_2stage"

DISEASES = [
    "brown_eye_spot",
    "leaf_miner",
    "leaf_rust",
    "phoma",
    "red_spider_mite",
]
DISEASE_TO_IDX = {d: i for i, d in enumerate(DISEASES)}

SYNONYMS = {
    "brown_eye_spot": ["cercospor", "brown_eye", "browneye", "olho_pardo"],
    "leaf_miner": ["miner", "mineiro", "minador"],
    "leaf_rust": ["rust", "ferrug"],
    "phoma": ["phoma"],
    "red_spider_mite": ["spider", "mite", "acaro"],
}
DROP_KEYWORDS = ["healthy", "saudavel", "sadia", "normal", "background", "unlabeled"]


def map_class(raw_name: str):
    norm = str(raw_name).strip().lower().replace("-", "_").replace(" ", "_").replace("á", "a")
    if any(k in norm for k in DROP_KEYWORDS):
        return None
    hits = [c for c, kws in SYNONYMS.items() if any(k in norm for k in kws)]
    if len(hits) == 1:
        return hits[0]
    raise KeyError(f"Cannot map class '{raw_name}' (matches: {hits})")


def base_photo_id(path: Path) -> str:
    """Strip Roboflow '.rf.<hash>' augmentation suffix to identify original photo."""
    return path.name.split(".rf.")[0]


def list_images(folder: Path):
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def place(src: Path, dst: Path, link: bool = False):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if link:
        os.symlink(src.resolve(), dst)
    else:
        shutil.copy2(src, dst)


def find_bracol_root() -> Path:
    for d in sorted(p for p in RAW_DIR.iterdir() if p.is_dir() and p.name.lower() == "bracol"):
        for y in sorted(d.rglob("data.yaml")):
            if "original" in str(y.parent.relative_to(d)).lower():
                continue
            return y.parent
    raise SystemExit(f"BRACOL REVIEWED dataset not found under {RAW_DIR}")


def find_det2_root() -> Path:
    for d in sorted(p for p in RAW_DIR.iterdir() if p.is_dir() and "yolov11" in p.name.lower()):
        ys = sorted(d.rglob("data.yaml"))
        if ys:
            return ys[0].parent
    raise SystemExit(f"Coffee_Leaf_Disease yolov11 dataset not found under {RAW_DIR}")


def find_cls3_root() -> Path:
    for d in sorted(p for p in RAW_DIR.iterdir() if p.is_dir() and "folder" in p.name.lower()):
        roots = [p.parent for p in d.rglob("train") if p.is_dir()]
        if roots and any(q.is_dir() for q in roots[0].joinpath("train").iterdir()):
            return roots[0]
    raise SystemExit(f"Coffee_leaf_disease folder dataset not found under {RAW_DIR}")


def poly_or_box_to_xyxy(vals):
    """Convert YOLO box (cx,cy,w,h) or polygon (x1,y1,...) to clipped (x1,y1,x2,y2)."""
    if len(vals) == 4:
        cx, cy, w, h = vals
        x1, x2 = cx - w / 2.0, cx + w / 2.0
        y1, y2 = cy - h / 2.0, cy + h / 2.0
    elif len(vals) >= 6 and len(vals) % 2 == 0:
        xs, ys = vals[0::2], vals[1::2]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
    else:
        return None
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(1.0, x2), min(1.0, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def border_black_ratio(img_path: Path) -> float:
    """Fraction of near-black pixels along the 4 edges (detects Roboflow rotation/letterbox)."""
    with Image.open(img_path) as im:
        im = ImageOps.exif_transpose(im).convert("L").resize((96, 96), Image.BILINEAR)
        arr = np.asarray(im)
    edges = np.concatenate([
        arr[:8, :].ravel(),
        arr[-8:, :].ravel(),
        arr[:, :8].ravel(),
        arr[:, -8:].ravel(),
    ])
    return float((edges < 10).mean())


def pad_to_square(im: Image.Image, fill=(114, 114, 114)) -> Image.Image:
    """Pad image to square while preserving aspect ratio (never crops leaf tips)."""
    w, h = im.size
    if w == h:
        return im
    m = max(w, h)
    canvas = Image.new("RGB", (m, m), fill)
    canvas.paste(im, ((m - w) // 2, (m - h) // 2))
    return canvas


def resolve_cuda_device(device_arg: str):
    """Resolve CLI --device safely even when CUDA_VISIBLE_DEVICES exposes only 1 GPU."""
    import torch

    if str(device_arg).lower() == "cpu" or not torch.cuda.is_available():
        return "cpu", torch.device("cpu")
    n_gpu = torch.cuda.device_count()
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
    idx = int(device_arg)
    if idx >= n_gpu:
        print(f"[GPU] CUDA_VISIBLE_DEVICES={vis} exposes {n_gpu} GPU(s); remapping --device {idx} -> cuda:0")
        idx = 0
    return str(idx), torch.device(f"cuda:{idx}")


def build_classifier(arch: str, num_classes: int = len(DISEASES), dropout: float = 0.3, pretrained: bool = True):
    """Build a torchvision multi-label classifier backbone (no extra packages needed)."""
    import torch.nn as nn
    from torchvision import models

    if arch == "convnext_small":
        w = models.ConvNeXt_Small_Weights.DEFAULT if pretrained else None
        m = models.convnext_small(weights=w)
        in_f = m.classifier[2].in_features
        m.classifier[2] = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
    elif arch == "convnext_base":
        w = models.ConvNeXt_Base_Weights.DEFAULT if pretrained else None
        m = models.convnext_base(weights=w)
        in_f = m.classifier[2].in_features
        m.classifier[2] = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
    elif arch == "efficientnet_v2_m":
        w = models.EfficientNet_V2_M_Weights.DEFAULT if pretrained else None
        m = models.efficientnet_v2_m(weights=w)
        in_f = m.classifier[1].in_features
        m.classifier[1] = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
    elif arch == "swin_v2_s":
        w = models.Swin_V2_S_Weights.DEFAULT if pretrained else None
        m = models.swin_v2_s(weights=w)
        in_f = m.head.in_features
        m.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
    elif arch == "resnet50":
        w = models.ResNet50_Weights.DEFAULT if pretrained else None
        m = models.resnet50(weights=w)
        in_f = m.fc.in_features
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
    else:
        raise ValueError(f"Unsupported arch: {arch}")
    return m

