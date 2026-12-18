"""Step 3 / 5: train the YOLO disease detector.

Stage 1 (human labels only, dataset 1+2):
    python disease/03_train.py --name stage1

Stage 2 (+ pseudo labels from dataset 3), fine-tune from stage 1:
    python disease/03_train.py --data DATASETS/coffee_disease_det_pl/data.yaml \
        --model runs/disease/stage1/weights/best.pt --name stage2 --epochs 100

(run from inside coffee_tree_project/)
"""
import argparse

from ultralytics import YOLO

from common import MERGED_DIR, RUNS_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(MERGED_DIR / "data.yaml"))
    ap.add_argument("--model", default="yolo11m.pt", help="yolo11s/m/l.pt or a previous best.pt")
    ap.add_argument("--name", default="stage1")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=640, help="try 832/1024 if lesions are tiny")
    ap.add_argument("--batch", type=int, default=16, help="-1 = auto (60%% GPU memory)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(RUNS_DIR),
        name=args.name,
        exist_ok=True,
        patience=40,
        cos_lr=True,
        # augmentation tuned for leaf close-ups
        hsv_h=0.005,        # keep hue: rust (orange) vs brown eye spot is colour-dependent
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=15,
        fliplr=0.5,
        flipud=0.5,         # leaves have no natural "up"
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.0,
        close_mosaic=15,
        plots=True,
    )

    best = RUNS_DIR / args.name / "weights" / "best.pt"
    print(f"\nBest weights: {best}")
    m = YOLO(str(best))
    try:
        r = m.val(data=args.data, split="test", imgsz=args.imgsz, device=args.device,
                  project=str(RUNS_DIR), name=f"{args.name}_test", exist_ok=True)
        print(f"TEST  mAP50={r.box.map50:.4f}  mAP50-95={r.box.map:.4f}")
    except Exception as e:  # no test split
        print("Skip test eval:", e)


if __name__ == "__main__":
    main()
