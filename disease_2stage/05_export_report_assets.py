"""Step 5: Export publication-quality (300 DPI) plots & JSON/CSV metrics for the internship report.

Runs in ~5-10 seconds on GPU (no retraining). Reads the saved Model B checkpoint
and generates into runs/disease_2stage/report_plots/:
  - roc_curves.png          (5 disease ROC curves with AUC values)
  - confusion_matrices.png  (6 normalized + count 2x2 confusion matrices: 5 diseases + healthy)
  - f1_by_source.png        (grouped bar chart: Overall vs BRACOL vs Det2 field vs Cls3 field)
  - test_metrics.json       (complete numerical metrics for report tables)

Usage (from coffee_tree_project/):
    ./venv/bin/python disease_2stage/05_export_report_assets.py --device 0
"""
import argparse
import importlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_curve, auc
from torch.utils.data import DataLoader

from common_2stage import CLS_DIR, DISEASES, RUNS_DIR, build_classifier, resolve_cuda_device

DISPLAY_NAMES = {
    "brown_eye_spot": "Brown Eye Spot\n(Cercospora)",
    "leaf_miner": "Leaf Miner",
    "leaf_rust": "Leaf Rust",
    "phoma": "Phoma",
    "red_spider_mite": "Red Spider Mite",
    "healthy": "Healthy Leaf",
}
SHORT_NAMES = {
    "brown_eye_spot": "Brown Eye Spot",
    "leaf_miner": "Leaf Miner",
    "leaf_rust": "Leaf Rust",
    "phoma": "Phoma",
    "red_spider_mite": "Red Spider Mite",
    "healthy": "Healthy",
}


def plot_roc_curves(probs, y, m, out_path: Path):
    plt.figure(figsize=(7.5, 6.0), dpi=300)
    colors = ["#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]
    aucs = []
    for i, d in enumerate(DISEASES):
        valid = m[:, i] > 0.5
        yt = y[valid, i].astype(np.int32)
        pr = probs[valid, i]
        if len(np.unique(yt)) < 2:
            continue
        fpr, tpr, _ = roc_curve(yt, pr)
        roc_auc = auc(fpr, tpr)
        aucs.append(roc_auc)
        plt.plot(fpr, tpr, lw=2.2, color=colors[i % len(colors)],
                 label=f"{SHORT_NAMES[d]} (AUC = {roc_auc:.4f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.5, label="Random (AUC = 0.50)")
    mean_auc = float(np.mean(aucs)) if aucs else 0.0
    plt.title(f"ROC Curves on Zero-Leakage Test Set (Mean AUC = {mean_auc:.4f})", fontsize=12, fontweight="bold")
    plt.xlabel("False Positive Rate", fontsize=11)
    plt.ylabel("True Positive Rate (Recall)", fontsize=11)
    plt.xlim([-0.01, 1.01])
    plt.ylim([-0.01, 1.02])
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.legend(loc="lower right", fontsize=9.5, frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_confusion_matrices(probs, y, m, thresholds, out_path: Path):
    preds = (probs >= thresholds[None, :]).astype(np.int32)
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2), dpi=300)
    axes = axes.ravel()

    items = []
    for i, d in enumerate(DISEASES):
        valid = m[:, i] > 0.5
        items.append((d, y[valid, i].astype(np.int32), preds[valid, i]))
    items.append(("healthy", (y.sum(axis=1) == 0).astype(np.int32), (preds.sum(axis=1) == 0).astype(np.int32)))

    for ax, (d, yt, yp) in zip(axes, items):
        cm = confusion_matrix(yt, yp, labels=[0, 1])
        row_sums = cm.sum(axis=1, keepdims=True).clip(min=1)
        cm_norm = cm / row_sums
        ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(DISPLAY_NAMES[d], fontsize=10.5, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Neg", "Pos"], fontsize=9)
        ax.set_yticklabels(["Neg", "Pos"], fontsize=9)
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("Ground Truth", fontsize=9)
        for r in range(2):
            for c in range(2):
                val = cm[r, c]
                pct = cm_norm[r, c] * 100.0
                txt_color = "white" if cm_norm[r, c] > 0.55 else "black"
                ax.text(c, r, f"{val}\n({pct:.1f}%)", ha="center", va="center",
                        color=txt_color, fontsize=9.5, fontweight="bold")

    fig.suptitle("Per-Class Confusion Matrices on Test Set (Counts & Row %)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_f1_summary(overall_pc, by_source, out_path: Path):
    classes = DISEASES + ["healthy"]
    labels = [SHORT_NAMES[c] for c in classes]
    x = np.arange(len(classes))
    width = 0.20

    series = [
        ("Overall Test (388)", overall_pc, "#1f77b4"),
        ("BRACOL Studio (180)", by_source.get("bracol", {}), "#2ca02c"),
        ("Det2 Field Crops (94)", by_source.get("det2_crop", {}), "#ff7f0e"),
        ("Cls3 Field Leaves (114)", by_source.get("cls3", {}), "#9467bd"),
    ]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    for k, (title, pc, color) in enumerate(series):
        vals = []
        for c in classes:
            if c in pc and pc[c]["pos"] > 0:
                vals.append(pc[c]["F1"])
            else:
                vals.append(np.nan)
        offs = x + (k - 1.5) * width
        bars = ax.bar(offs, np.nan_to_num(vals, nan=0.0), width, label=title, color=color, alpha=0.9)
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7.5, rotation=90)
            else:
                bar.set_alpha(0.0)

    ax.set_ylabel("F1-score", fontsize=11)
    ax.set_title("Per-Class F1-Score Across Overall Test Set and Individual Sources", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def clean_json(obj):
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(RUNS_DIR / "disease_cls/best.pt"))
    ap.add_argument("--manifest", default=str(CLS_DIR / "manifest.csv"))
    ap.add_argument("--out", default=str(RUNS_DIR / "report_plots"))
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    _, device = resolve_cuda_device(args.device)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    m = importlib.import_module("03_train_classifier")
    ckpt = torch.load(args.weights, map_location=device, weights_only=False)
    net = build_classifier(ckpt["arch"], len(ckpt["diseases"]), ckpt.get("dropout", 0.3), False).to(device)
    net.load_state_dict(ckpt["state_dict"])
    _, eval_tf = m.make_transforms(int(ckpt["imgsz"]))

    te_rows = [r for r in m.load_manifest(Path(args.manifest)) if r["split"] == "test"]
    loader = DataLoader(m.CoffeeDiseaseDataset(te_rows, eval_tf), batch_size=32, shuffle=False, num_workers=4)
    probs, y, mk = m.predict_loader(net, loader, device, amp_dtype, tta=True)
    thrs = np.array(ckpt["thresholds"], dtype=np.float32)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    overall_f1, overall_pc = m.compute_metrics(probs, y, mk, thrs)
    sources = np.array([r["source"] for r in te_rows])
    by_source = {}
    by_source_f1 = {}
    for src in ["bracol", "det2_crop", "cls3"]:
        idx = sources == src
        if idx.sum() == 0:
            continue
        sf1, spc = m.compute_metrics(probs[idx], y[idx], mk[idx], thrs)
        by_source[src] = spc
        by_source_f1[src] = sf1

    plot_roc_curves(probs, y, mk, out_dir / "roc_curves.png")
    plot_confusion_matrices(probs, y, mk, thrs, out_dir / "confusion_matrices.png")
    plot_f1_summary(overall_pc, by_source, out_dir / "f1_by_source.png")

    aucs = [v["AUC"] for k, v in overall_pc.items() if k != "healthy" and not math.isnan(v["AUC"])]
    payload = {
        "arch": ckpt["arch"],
        "imgsz": ckpt["imgsz"],
        "thresholds": {d: round(float(t), 4) for d, t in zip(DISEASES, thrs)},
        "overall": {"macro_f1": overall_f1, "mean_auc": float(np.mean(aucs)) if aucs else None, "per_class": overall_pc},
        "by_source": {s: {"macro_f1": by_source_f1[s], "per_class": by_source[s]} for s in by_source},
    }
    (out_dir / "test_metrics.json").write_text(json.dumps(clean_json(payload), indent=2), encoding="utf-8")
    print(f"Exported report plots + metrics -> {out_dir}")
    for p in sorted(out_dir.iterdir()):
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
