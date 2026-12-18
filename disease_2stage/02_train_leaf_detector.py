"""Step 2: Train Model A — YOLO Coffee Leaf Detector (1 class: coffee_leaf).

Trained on real farm photos from Coffee_Leaf_Disease.v1i.yolov11 (deduplicated
by base photo name, 0% split leakage).

Usage (from coffee_tree_project/):
    ./venv/bin/python disease_2stage/02_train_leaf_detector.py --device 1
"""
import argparse

from ultralytics import YOLO

from common_2stage import LEAF_DET_DIR, RUNS_DIR, resolve_cuda_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(LEAF_DET_DIR / "data.yaml"))
    ap.add_argument("--model", default="yolo11m.pt", help="yolo11s/m/l.pt or local yolo11n.pt")
    ap.add_argument("--name", default="leaf_det")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="1")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    dev_str, _ = resolve_cuda_device(args.device)
    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=dev_str,
        workers=args.workers,
        project=str(RUNS_DIR),
        name=args.name,
        exist_ok=True,
        patience=35,
        cos_lr=True,
        # Field leaf augmentation
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=20,
        fliplr=0.5,
        flipud=0.5,
        mosaic=1.0,
        mixup=0.1,
        close_mosaic=15,
        plots=True,
    )

    best = RUNS_DIR / args.name / "weights" / "best.pt"
    print(f"\n[Model A] Best weights: {best}")
    m = YOLO(str(best))
    r = m.val(
        data=args.data,
        split="test",
        imgsz=args.imgsz,
        device=dev_str,
        project=str(RUNS_DIR),
        name=f"{args.name}_test",
        exist_ok=True,
    )
    print(f"[Model A] TEST  mAP50={r.box.map50:.4f}  mAP50-95={r.box.map:.4f}  P={r.box.mp:.4f}  R={r.box.mr:.4f}")


if __name__ == "__main__":
    main()
