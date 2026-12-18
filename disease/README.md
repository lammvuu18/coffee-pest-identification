# Mô hình nhận dạng sâu bệnh lá cà phê

## Chiến lược kết hợp 3 dataset

| Dataset | Loại | Cách dùng |
|---|---|---|
| BRACOL (bracol-validado) | Object detection | Train detector (nhãn người gán) |
| Coffee_Leaf_Disease (yolonasv1) | Object detection | Train detector (nhãn người gán) |
| Coffee_leaf_disease.folder (dame-23kub) | Classification (multi-label theo tên folder) | **Pseudo-label** có kiểm soát + test cấp ảnh |

Lớp thống nhất: `brown_eye_spot, leaf_miner, leaf_rust, phoma, red_spider_mite` (sửa trong `common.py`).

## Các bước (chạy trên server, trong `coffee_tree_project/`)

```bash
source venv/bin/activate

# 1. Giải nén + xem báo cáo lớp / số lượng.  Nếu có UNKNOWN -> sửa MANUAL_MAP trong common.py
python disease/01_prepare.py

# 2. Gộp 2 dataset detection, đổi tên lớp, polygon->box, loại ảnh trùng giữa các dataset
python disease/02_merge_detection.py

# 3. Stage 1: train detector trên nhãn thật
python disease/03_train.py --name stage1 --model yolo11m.pt --imgsz 640 --epochs 150

# 4. Pseudo-label dataset 3 (chỉ giữ box có lớp khớp với nhãn folder)
python disease/04_pseudo_label.py --weights runs/disease/stage1/weights/best.pt --conf 0.4

# 5. Stage 2: fine-tune trên nhãn thật + pseudo-label
python disease/03_train.py --data DATASETS/coffee_disease_det_pl/data.yaml \
    --model runs/disease/stage1/weights/best.pt --name stage2 --epochs 100

# 6. So sánh stage1 vs stage2 trên test của dataset 3 (cấp ảnh)
python disease/05_eval_image_level.py --weights runs/disease/stage1/weights/best.pt runs/disease/stage2/weights/best.pt
```

Chạy lâu thì dùng `tmux` / `nohup ... > train.log 2>&1 &` để không bị mất khi rớt SSH.

## Lưu ý
- Val/test của detector chỉ chứa **nhãn người gán**, không bao giờ chứa pseudo-label → mAP đáng tin.
- Stage 2 chỉ được giữ nếu mAP trên test (bước 5) **và** macro-F1 (bước 6) không giảm.
- Có thể lặp lại bước 4–5 một lần nữa với `stage2/best.pt` (self-training vòng 2).
