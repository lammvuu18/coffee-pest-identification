"""Step 4: End-to-end 2-stage inference on real coffee farm images.

Pipeline:
  1. Model A (YOLO) detects every coffee leaf bounding box in the image.
  2. Each leaf is cropped (+8% padding) and passed to Model B (ConvNeXt multi-label).
  3. Any disease with probability >= tuned threshold is reported; if all 5 are below
     threshold, the leaf is labeled 'healthy'.
  4. Saves annotated images + predictions.json.

Usage (from coffee_tree_project/):
    ./venv/bin/python disease_2stage/04_infer_pipeline.py \
        --source path/to/images_or_file \
        --leaf-weights runs/disease_2stage/leaf_det/weights/best.pt \
        --cls-weights runs/disease_2stage/disease_cls/best.pt \
        --device 1
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms
from ultralytics import YOLO

from common_2stage import IMG_EXTS, RUNS_DIR, build_classifier, pad_to_square, resolve_cuda_device

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@torch.no_grad()
def classify_crops(model, crops_pil, tf, device, amp_dtype, tta: bool = True):
    if not crops_pil:
        return np.zeros((0, 5), dtype=np.float32)
    batch = torch.stack([tf(im) for im in crops_pil]).to(device)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        probs = torch.sigmoid(model(batch))
        if tta:
            p_hf = torch.sigmoid(model(torch.flip(batch, dims=[3])))
            p_vf = torch.sigmoid(model(torch.flip(batch, dims=[2])))
            p_hv = torch.sigmoid(model(torch.flip(batch, dims=[2, 3])))
            probs = (probs + p_hf + p_vf + p_hv) / 4.0
    return probs.float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="Image file or folder of images")
    ap.add_argument("--leaf-weights", default=str(RUNS_DIR / "leaf_det/weights/best.pt"))
    ap.add_argument("--cls-weights", default=str(RUNS_DIR / "disease_cls/best.pt"))
    ap.add_argument("--out", default=str(RUNS_DIR / "infer"))
    ap.add_argument("--leaf-conf", type=float, default=0.30)
    ap.add_argument("--pad", type=float, default=0.08)
    ap.add_argument("--whole-fallback", action="store_true",
                    help="classify whole image if no leaf box is detected (for close-up shots)")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--device", default="1")
    args = ap.parse_args()

    dev_str, device = resolve_cuda_device(args.device)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    leaf_model = YOLO(args.leaf_weights)
    ckpt = torch.load(args.cls_weights, map_location=device, weights_only=False)
    diseases = ckpt["diseases"]
    thresholds = np.array(ckpt["thresholds"], dtype=np.float32)
    imgsz = int(ckpt["imgsz"])

    cls_model = build_classifier(ckpt["arch"], num_classes=len(diseases),
                                 dropout=ckpt.get("dropout", 0.3), pretrained=False).to(device)
    cls_model.load_state_dict(ckpt["state_dict"])
    cls_model.eval()

    tf = transforms.Compose([
        transforms.Lambda(pad_to_square),
        transforms.Resize((imgsz, imgsz)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    src = Path(args.source)
    imgs = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS)
    if not imgs:
        raise SystemExit(f"No images found at {src}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_records = []

    for img_path in imgs:
        with Image.open(img_path) as im_raw:
            im = ImageOps.exif_transpose(im_raw).convert("RGB")
        W, H = im.size
        det = leaf_model.predict(im, conf=args.leaf_conf, device=dev_str, verbose=False)[0]

        boxes_xyxy = []
        crops = []
        if len(det.boxes) > 0:
            for xyxy, conf in zip(det.boxes.xyxy.cpu().numpy(), det.boxes.conf.cpu().numpy()):
                x1, y1, x2, y2 = xyxy.tolist()
                bw, bh = x2 - x1, y2 - y1
                cx1 = max(0, int(round(x1 - bw * args.pad)))
                cy1 = max(0, int(round(y1 - bh * args.pad)))
                cx2 = min(W, int(round(x2 + bw * args.pad)))
                cy2 = min(H, int(round(y2 + bh * args.pad)))
                boxes_xyxy.append((int(x1), int(y1), int(x2), int(y2), float(conf)))
                crops.append(im.crop((cx1, cy1, cx2, cy2)))
        elif args.whole_fallback:
            boxes_xyxy.append((0, 0, W, H, 1.0))
            crops.append(im)

        probs = classify_crops(cls_model, crops, tf, device, amp_dtype, tta=not args.no_tta)

        vis = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
        leaf_preds = []
        for (x1, y1, x2, y2, lconf), pr in zip(boxes_xyxy, probs):
            active = [(diseases[i], float(pr[i])) for i in range(len(diseases)) if pr[i] >= thresholds[i]]
            active.sort(key=lambda t: -t[1])
            if active:
                label_text = ", ".join(f"{d}:{p:.2f}" for d, p in active)
                color = (0, 60, 255)   # red-orange for diseased leaf
            else:
                label_text = "healthy"
                color = (0, 200, 70)   # green for healthy leaf

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, max(2, W // 500))
            ty = max(24, y1 - 8)
            cv2.putText(vis, label_text, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.6, W / 1800.0), color, max(2, W // 600), cv2.LINE_AA)
            leaf_preds.append({
                "box_xyxy": [x1, y1, x2, y2],
                "leaf_conf": round(lconf, 4),
                "diagnosis": [d for d, _ in active] if active else ["healthy"],
                "probs": {diseases[i]: round(float(pr[i]), 4) for i in range(len(diseases))},
            })

        cv2.imwrite(str(out_dir / img_path.name), vis)
        all_records.append({"image": str(img_path), "leaves": leaf_preds})

    (out_dir / "predictions.json").write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    print(f"Processed {len(imgs)} image(s) -> {out_dir}")


if __name__ == "__main__":
    main()
