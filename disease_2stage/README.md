# Pipeline 2 giai đoạn nhận dạng sâu bệnh lá cà phê

## Kiến trúc
- **Model A (YOLO11m — Leaf Detector):** Khoanh từng chiếc lá cà phê ngoài vườn (`coffee_leaf`), train trên `Coffee_Leaf_Disease.v1i.yolov11` (đã loại trùng ảnh giữa các split).
- **Model B (ConvNeXt-Small @ 384×384 — Multi-Label Disease Classifier):** Phân loại đa bệnh (1 lá có thể mắc nhiều bệnh cùng lúc; cả 5 xác suất dưới ngưỡng = `healthy`), train bằng **100% nhãn thật** từ cả 3 dataset (`BRACOL` + lá crop từ `Dataset 2` + ảnh ngoài vườn từ `Dataset 3`) với:
  - **Loại triệt để rò rỉ dữ liệu (0% leakage):** Gom nhóm theo tên ảnh gốc (trước `.rf.`) trước khi chia `train / valid / test` (tránh lỗi Roboflow nhân bản ảnh rồi chia lẫn sang val/test).
  - **Masked BCE Loss + `pos_weight`:** Không bao giờ ép nhãn âm tính giả cho lớp mà dataset đó không gán nhãn (ví dụ Dataset 3 không gán `phoma`, BRACOL lá bệnh không gán `red_spider_mite`, Dataset 2 lá bệnh chỉ gán `rust` và `red_spider_mite`; riêng lá `healthy` là âm tính thật cho cả 5 bệnh).
  - **Tự tối ưu ngưỡng theo từng bệnh trên `valid` + 4× flip TTA** rồi đánh giá trung thực trên `test` (cả tổng thể lẫn tách riêng từng nguồn dữ liệu).

## Các bước chạy trên GPU server (từ `~/LAM/coffee_tree_project/`)

```bash
# Kiểm tra GPU nào đang trống trước khi train (ví dụ GPU 1 -> --device 1)
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv

# Bước 1: Tạo dữ liệu sạch (0% leakage) cho cả Model A & Model B
./venv/bin/python disease_2stage/01_prepare_2stage.py

# Mở tmux để không bị mất khi rớt SSH
tmux new -s coffee2

# Bước 2: Train Model A (khoanh lá cà phê ngoài vườn, ~5-10 phút trên RTX 6000 Ada)
./venv/bin/python disease_2stage/02_train_leaf_detector.py --model yolo11m.pt --device 1 --epochs 120

# Bước 3: Train Model B (ConvNeXt-Small @ 384x384 đa bệnh, ~5-10 phút trên RTX 6000 Ada)
./venv/bin/python disease_2stage/03_train_classifier.py --arch convnext_small --imgsz 384 --device 1 --epochs 35

# Bước 4: Chạy thử pipeline hoàn chỉnh trên tập test ngoài vườn
./venv/bin/python disease_2stage/04_infer_pipeline.py \
    --source DATASETS/coffee_leaf_det/test/images \
    --device 1
```

## Kết quả đầu ra
- Model A: `runs/disease_2stage/leaf_det/weights/best.pt`
- Model B: `runs/disease_2stage/disease_cls/best.pt` (đã lưu sẵn ngưỡng tối ưu từng bệnh)
- Ảnh vẽ kết quả + JSON: `runs/disease_2stage/infer/`
