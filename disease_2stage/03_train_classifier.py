"""Step 3: Train Model B — Multi-Label Coffee Leaf Disease Classifier.

Trained on 100% human labels from all 3 datasets (BRACOL + Dataset 2 leaf crops +
Dataset 3 field leaves), deduplicated by base photo name (0% leakage) with:
  - Per-dataset known-class loss masking (never treats unannotated classes as 0)
  - Class-balanced pos_weight (handles rare classes like red_spider_mite & brown_eye_spot)
  - Aspect-ratio-preserving PadToSquare @ 384x384 (preserves small lesions & leaf tips)
  - Automatic per-class threshold tuning on VALID split
  - Full TEST evaluation (overall + per-dataset breakdown: bracol, det2_crop, cls3)

Usage (from coffee_tree_project/):
    ./venv/bin/python disease_2stage/03_train_classifier.py --device 1
"""
import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from common_2stage import CLS_DIR, DISEASES, RUNS_DIR, build_classifier, pad_to_square, resolve_cuda_device

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_manifest(manifest_path: Path):
    rows = []
    with open(manifest_path, encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            y = [int(rec[f"y_{d}"]) for d in DISEASES]
            m = [int(rec[f"m_{d}"]) for d in DISEASES]
            rows.append({
                "split": rec["split"],
                "source": rec["source"],
                "base_id": rec["base_id"],
                "image_path": rec["image_path"],
                "y": np.array(y, dtype=np.float32),
                "m": np.array(m, dtype=np.float32),
            })
    return rows


class PadToSquareTransform:
    def __call__(self, img):
        return pad_to_square(img)


class CoffeeDiseaseDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        with Image.open(r["image_path"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            x = self.transform(im)
        return x, torch.from_numpy(r["y"]), torch.from_numpy(r["m"])


def make_transforms(imgsz: int):
    train_tf = transforms.Compose([
        PadToSquareTransform(),
        transforms.RandomResizedCrop(imgsz, scale=(0.78, 1.0), ratio=(0.85, 1.18)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomApply([transforms.RandomRotation(25, fill=(114, 114, 114))], p=0.5),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.10)),
    ])
    eval_tf = transforms.Compose([
        PadToSquareTransform(),
        transforms.Resize((imgsz, imgsz)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


@torch.no_grad()
def predict_loader(model, loader, device, amp_dtype, tta: bool = False):
    model.eval()
    all_probs, all_y, all_m = [], [], []
    for x, y, m in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(x)
            probs = torch.sigmoid(logits)
            if tta:
                p_hf = torch.sigmoid(model(torch.flip(x, dims=[3])))
                p_vf = torch.sigmoid(model(torch.flip(x, dims=[2])))
                p_hv = torch.sigmoid(model(torch.flip(x, dims=[2, 3])))
                probs = (probs + p_hf + p_vf + p_hv) / 4.0
        all_probs.append(probs.float().cpu().numpy())
        all_y.append(y.numpy())
        all_m.append(m.numpy())
    return np.concatenate(all_probs), np.concatenate(all_y), np.concatenate(all_m)


def compute_metrics(probs, y, m, thresholds):
    """Compute per-disease masked P/R/F1/AUC + healthy F1 + 6-way macro-F1."""
    preds = (probs >= thresholds[None, :]).astype(np.int32)
    per_class = {}
    f1s = []
    for i, d in enumerate(DISEASES):
        valid = m[:, i] > 0.5
        if valid.sum() == 0:
            continue
        yt = y[valid, i].astype(np.int32)
        yp = preds[valid, i]
        pr = probs[valid, i]
        p = precision_score(yt, yp, zero_division=0)
        r = recall_score(yt, yp, zero_division=0)
        f1 = f1_score(yt, yp, zero_division=0)
        auc = roc_auc_score(yt, pr) if len(np.unique(yt)) == 2 else float("nan")
        per_class[d] = {"P": p, "R": r, "F1": f1, "AUC": auc, "pos": int(yt.sum()), "n": int(len(yt))}
        if yt.sum() > 0:
            f1s.append(f1)

    # Healthy = all 5 diseases absent (exact ground truth across all 3 datasets)
    h_gt = (y.sum(axis=1) == 0).astype(np.int32)
    h_pr = (preds.sum(axis=1) == 0).astype(np.int32)
    h_p = precision_score(h_gt, h_pr, zero_division=0)
    h_r = recall_score(h_gt, h_pr, zero_division=0)
    h_f1 = f1_score(h_gt, h_pr, zero_division=0)
    per_class["healthy"] = {"P": h_p, "R": h_r, "F1": h_f1, "AUC": float("nan"), "pos": int(h_gt.sum()), "n": int(len(h_gt))}
    if h_gt.sum() > 0:
        f1s.append(h_f1)

    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    return macro_f1, per_class


def tune_thresholds(probs, y, m):
    """Search optimal probability threshold per disease on VALID split."""
    thrs = np.full(len(DISEASES), 0.5, dtype=np.float32)
    grid = np.linspace(0.15, 0.85, 71)
    for i in range(len(DISEASES)):
        valid = m[:, i] > 0.5
        if valid.sum() == 0 or y[valid, i].sum() == 0:
            continue
        yt = y[valid, i].astype(np.int32)
        pr = probs[valid, i]
        best_f1, best_t = -1.0, 0.5
        for t in grid:
            f1 = f1_score(yt, (pr >= t).astype(np.int32), zero_division=0)
            if f1 > best_f1 + 1e-9 or (abs(f1 - best_f1) <= 1e-9 and abs(t - 0.5) < abs(best_t - 0.5)):
                best_f1, best_t = f1, float(t)
        thrs[i] = best_t
    return thrs


def print_report(title, macro_f1, per_class, thresholds=None):
    print(f"\n=== {title} (Macro-F1 = {macro_f1:.4f}) ===")
    print(f"{'Class':<18}{'Thr':>6}{'P':>8}{'R':>8}{'F1':>8}{'AUC':>8}{'Pos/N':>12}")
    for idx, d in enumerate(DISEASES + ["healthy"]):
        if d not in per_class:
            continue
        s = per_class[d]
        thr_str = f"{thresholds[idx]:.2f}" if (thresholds is not None and idx < len(DISEASES)) else "  - "
        auc_str = f"{s['AUC']:.4f}" if not math.isnan(s["AUC"]) else "   -  "
        print(f"{d:<18}{thr_str:>6}{s['P']:>8.4f}{s['R']:>8.4f}{s['F1']:>8.4f}{auc_str:>8}{s['pos']:>5}/{s['n']:<6}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(CLS_DIR / "manifest.csv"))
    ap.add_argument("--arch", default="convnext_small",
                    choices=["convnext_small", "convnext_base", "efficientnet_v2_m", "swin_v2_s", "resnet50"])
    ap.add_argument("--name", default="disease_cls")
    ap.add_argument("--imgsz", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--device", default="1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seed_everything(args.seed)
    _, device = resolve_cuda_device(args.device)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"[Model B] device={device}  amp={amp_dtype}  arch={args.arch}  imgsz={args.imgsz}")

    all_rows = load_manifest(Path(args.manifest))
    tr_rows = [r for r in all_rows if r["split"] == "train"]
    va_rows = [r for r in all_rows if r["split"] == "valid"]
    te_rows = [r for r in all_rows if r["split"] == "test"]
    print(f"[Model B] samples: train={len(tr_rows)}  valid={len(va_rows)}  test={len(te_rows)}")

    # Masked per-class pos_weight (clamped to [1.0, 5.0])
    y_tr = np.stack([r["y"] for r in tr_rows])
    m_tr = np.stack([r["m"] for r in tr_rows])
    pos_w = []
    for i, d in enumerate(DISEASES):
        pos = float(((y_tr[:, i] == 1) & (m_tr[:, i] == 1)).sum())
        neg = float(((y_tr[:, i] == 0) & (m_tr[:, i] == 1)).sum())
        w = float(np.clip(neg / max(1.0, pos), 1.0, 5.0))
        pos_w.append(w)
        print(f"  pos_weight[{d:<16}] = {w:.2f}  (pos={int(pos)}, known_neg={int(neg)})")
    pos_weight = torch.tensor(pos_w, dtype=torch.float32, device=device)

    train_tf, eval_tf = make_transforms(args.imgsz)
    tr_loader = DataLoader(CoffeeDiseaseDataset(tr_rows, train_tf), batch_size=args.batch,
                           shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)
    va_loader = DataLoader(CoffeeDiseaseDataset(va_rows, eval_tf), batch_size=args.batch,
                           shuffle=False, num_workers=args.workers, pin_memory=True)
    te_loader = DataLoader(CoffeeDiseaseDataset(te_rows, eval_tf), batch_size=args.batch,
                           shuffle=False, num_workers=args.workers, pin_memory=True)

    model = build_classifier(args.arch, num_classes=len(DISEASES), dropout=args.dropout, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup_epochs = min(3, max(1, args.epochs // 10))

    def lr_lambda(ep):
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        prog = (ep - warmup_epochs) / max(1, args.epochs - warmup_epochs)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    out_dir = RUNS_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    default_thrs = np.full(len(DISEASES), 0.5, dtype=np.float32)

    best_f1, no_improve = -1.0, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss, n_steps = 0.0, 0
        for x, y, m in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(x)
                bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight, reduction="none")
                loss = (bce * m).sum() / m.sum().clamp_min(1.0)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            tot_loss += float(loss.item())
            n_steps += 1
        scheduler.step()

        va_probs, va_y, va_m = predict_loader(model, va_loader, device, amp_dtype, tta=False)
        va_f1, va_pc = compute_metrics(va_probs, va_y, va_m, default_thrs)
        lr_now = optimizer.param_groups[0]["lr"]
        per_str = " ".join(f"{d[:4]}={va_pc[d]['F1']:.3f}" for d in DISEASES if d in va_pc)
        h_str = f"hlth={va_pc['healthy']['F1']:.3f}"
        mark = ""
        if va_f1 > best_f1:
            best_f1, no_improve = va_f1, 0
            torch.save({
                "arch": args.arch,
                "imgsz": args.imgsz,
                "dropout": args.dropout,
                "diseases": DISEASES,
                "thresholds": default_thrs.tolist(),
                "val_macro_f1": best_f1,
                "state_dict": model.state_dict(),
            }, best_path)
            mark = " *BEST*"
        else:
            no_improve += 1
        print(f"Ep {ep:02d}/{args.epochs} | loss={tot_loss/max(1,n_steps):.4f} | lr={lr_now:.2e} | val_F1={va_f1:.4f} ({per_str} {h_str}){mark}", flush=True)
        if no_improve >= args.patience:
            print(f"Early stopping at epoch {ep} (no improvement for {args.patience} epochs).")
            break

    # Load best checkpoint, tune per-class thresholds on VALID (with 4x flip TTA), save back
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    va_probs, va_y, va_m = predict_loader(model, va_loader, device, amp_dtype, tta=True)
    best_thrs = tune_thresholds(va_probs, va_y, va_m)
    va_f1_tuned, va_pc_tuned = compute_metrics(va_probs, va_y, va_m, best_thrs)
    print_report("VALID (4x flip TTA + tuned thresholds)", va_f1_tuned, va_pc_tuned, best_thrs)

    ckpt["thresholds"] = best_thrs.tolist()
    ckpt["val_macro_f1_tta_tuned"] = va_f1_tuned
    torch.save(ckpt, best_path)
    (out_dir / "thresholds.json").write_text(
        json.dumps({d: round(float(t), 4) for d, t in zip(DISEASES, best_thrs)}, indent=2),
        encoding="utf-8",
    )

    # Final untouched TEST evaluation (overall + per dataset source!)
    te_probs, te_y, te_m = predict_loader(model, te_loader, device, amp_dtype, tta=True)
    te_f1, te_pc = compute_metrics(te_probs, te_y, te_m, best_thrs)
    print_report("TEST OVERALL (untouched, 4x flip TTA)", te_f1, te_pc, best_thrs)

    sources = np.array([r["source"] for r in te_rows])
    for src in ["bracol", "det2_crop", "cls3"]:
        idx = sources == src
        if idx.sum() == 0:
            continue
        sf1, spc = compute_metrics(te_probs[idx], te_y[idx], te_m[idx], best_thrs)
        print_report(f"TEST SOURCE: {src} ({int(idx.sum())} leaves)", sf1, spc, best_thrs)

    print(f"\n[Model B] Saved best checkpoint -> {best_path}")


if __name__ == "__main__":
    main()
