"""Shared config + helpers for the coffee leaf disease pipeline.

Folder layout expected on the GPU server (same as in VS Code Remote-SSH):
    LAM/
      DATASETS-2/                 <- the 3 Roboflow zips
      coffee_tree_project/
        disease/                  <- these scripts
        DATASETS/
"""
from pathlib import Path
import shutil
import os

import numpy as np
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

PROJECT_DIR = Path(__file__).resolve().parents[1]          # coffee_tree_project
LAM_DIR = PROJECT_DIR.parent                                 # LAM
# The 3 dataset folders may sit in coffee_tree_project/ or in coffee_tree_project/DATASETS-2/
DATASET_FOLDER_NAMES = ["bracol", "coffee_leaf_disease.v1i.yolov11", "coffee_leaf_disease.v1i.folder"]
RAW_DIR = PROJECT_DIR / "DATASETS-2" if (PROJECT_DIR / "DATASETS-2").exists() else PROJECT_DIR
EXTRACT_DIR = RAW_DIR


def dataset_dirs():
    return sorted(p for p in EXTRACT_DIR.iterdir()
                  if p.is_dir() and p.name.lower() in DATASET_FOLDER_NAMES)

# BRACOL ships 2 versions of the same photos; ORIGINAL is a subset with unreviewed
# labels -> using both would duplicate images. Skip any data.yaml path containing these.
SKIP_PATH_KEYWORDS = ["original"]


def find_det_roots():
    """[(root_dir_with_data.yaml, dataset_name)] for every detection dataset."""
    out = []
    for d in dataset_dirs():
        for y in sorted(d.rglob("data.yaml")):
            if any(k in str(y.parent.relative_to(d)).lower() for k in SKIP_PATH_KEYWORDS):
                continue
            out.append((y.parent, d.name))
    return out
DATASETS_DIR = PROJECT_DIR / "DATASETS"
MERGED_DIR = DATASETS_DIR / "coffee_disease_det"             # dataset 1 + 2 merged
PL_DIR = DATASETS_DIR / "coffee_disease_det_pl"              # merged + pseudo labels from dataset 3
RUNS_DIR = PROJECT_DIR / "runs" / "disease"

# --------------------------------------------------------------------------
# Unified class list. Every raw class name of every dataset is mapped to one
# of these (or dropped). Order = YOLO class id.
# --------------------------------------------------------------------------
UNIFIED_CLASSES = [
    "brown_eye_spot",   # Cercospora coffeicola (cercosporiose, mancha de olho pardo)
    "leaf_miner",       # Leucoptera coffeella (bicho mineiro)
    "leaf_rust",        # Hemileia vastatrix (ferrugem)
    "phoma",            # Phoma spp.
    "red_spider_mite",  # Oligonychus ilicis (acaro vermelho)
]

# keyword (substring of the normalised raw name) -> unified class
SYNONYMS = {
    "brown_eye_spot": ["cercospor", "brown_eye", "browneye", "olho_pardo"],
    "leaf_miner": ["miner", "mineiro", "minador"],
    "leaf_rust": ["rust", "ferrug"],
    "phoma": ["phoma"],
    "red_spider_mite": ["spider", "mite", "acaro"],
}
# raw names containing these are dropped (box removed, image kept as background)
DROP_KEYWORDS = ["healthy", "saudavel", "sadia", "normal", "background", "unlabeled"]

# Exact overrides, key = raw name lower-cased. Value = unified name or None (drop).
# Fill this in if 01_prepare.py reports an UNKNOWN class, e.g. {"0": "leaf_rust"}.
MANUAL_MAP: dict = {}


def map_class(raw_name: str):
    """Return unified class name, or None if the class must be dropped."""
    key = str(raw_name).strip().lower()
    if key in MANUAL_MAP:
        return MANUAL_MAP[key]
    norm = key.replace("-", "_").replace(" ", "_").replace("á", "a")
    if any(k in norm for k in DROP_KEYWORDS):
        return None
    hits = [c for c, kws in SYNONYMS.items() if any(k in norm for k in kws)]
    if len(hits) == 1:
        return hits[0]
    raise KeyError(
        f"Cannot map class '{raw_name}' (matches: {hits}). Add it to MANUAL_MAP in common.py"
    )


def list_images(folder: Path):
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def place(src: Path, dst: Path, link: bool):
    """Copy (default) or symlink a file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if link:
        os.symlink(src.resolve(), dst)
    else:
        shutil.copy2(src, dst)


# ---------------------------- near-duplicate detection ----------------------
def dhash(path):
    """64-bit difference hash, robust to resize / jpeg re-compression."""
    with Image.open(path) as im:
        im = im.convert("L").resize((9, 8), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return np.packbits(bits).view(">u8")[0].astype(np.uint64)


def hash_many(paths, workers: int = 8):
    from multiprocessing import Pool
    with Pool(workers) as pool:
        hs = pool.map(dhash, paths, chunksize=64)
    return np.array(hs, dtype=np.uint64)


def near_duplicate_groups(hashes, thr: int = 4):
    """Union-find groups of images whose dHash Hamming distance <= thr."""
    n = len(hashes)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n - 1):
        d = np.bitwise_count(hashes[i + 1:] ^ hashes[i])
        for j in np.nonzero(d <= thr)[0]:
            a, b = find(i), find(i + 1 + int(j))
            if a != b:
                parent[b] = a
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def has_near_dup(h, ref, thr: int = 4) -> bool:
    return len(ref) > 0 and bool((np.bitwise_count(ref ^ h) <= thr).any())
