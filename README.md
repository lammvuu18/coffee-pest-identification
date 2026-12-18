# Coffee Tree & Leaf Pest/Disease Identification

AI & Computer Vision module for UAV-assisted coffee plantation monitoring:
1. **Model A (Coffee Tree Detection):**
   - **Model A1:** Top-down UAV coffee tree detection (`YOLO11n`, `mAP50 = 0.924` on test set).
   - **Model A2:** Ground-level coffee tree & green cherry detection (`YOLO11n`, `coffee_tree mAP50 = 0.933`).
2. **Model B (Two-Stage Coffee Leaf Pest & Disease Identification — `disease_2stage/`):**
   - **Model B1 (Leaf Detector):** `YOLO11m` trained on real field coffee leaf images (`coffee_leaf`, `100%` image-level detection on 60 unseen test images; `mAP50 = 0.521`, `mAP50-95 = 0.404` after fixing a 90° Roboflow export rotation bug).
   - **Model B2 (Multi-Label Disease Classifier):** `ConvNeXt-Small @ 384×384` trained on **100% human labels** across all 3 public datasets (**0% data leakage**, masked multi-label BCE loss, 4× flip TTA, valid-tuned per-class thresholds) classifying 5 pests/diseases + `healthy`:
     - `brown_eye_spot` (*Cercospora coffeicola*)
     - `leaf_miner` (*Leucoptera coffeella*)
     - `leaf_rust` (*Hemileia vastatrix*)
     - `phoma` (*Phoma spp.*)
     - `red_spider_mite` (*Oligonychus ilicis*)
     - `healthy` (all 5 disease probabilities below threshold)

---

## End-to-End 2-Stage Demo (Model B1 → Model B2 on Unseen Field Images)

![End-to-End 2-Stage Inference Demo](docs/figures/end_to_end_demo.jpg)

---

## Key Data Quality Safeguards (`01_prepare_2stage.py`)

Before training Model B, inspecting the raw Roboflow exports revealed 4 critical issues that are automatically handled by the pipeline:
1. **Annotation Granularity Conflict (Lesion vs. Whole-Leaf):** BRACOL annotates tiny lesions on white backgrounds (`Rust` median box area = `0.14%`), whereas `Coffee_Leaf_Disease.v1i.yolov11` annotates whole field leaves (`Rust` median area = `27.0%`, ~200× larger). Decoupling into **Leaf Detection (B1) + Multi-Label Classification (B2)** uses 100% human labels from all 3 datasets without box-scale conflict or pseudo-labeling noise.
2. **Zero Data Leakage (`0%`):** Grouping by original photo prefix (before `.rf.`) eliminated severe augmentation leakage in the Roboflow classification export (`488/493` valid and `311/315` test base photos overlapped with train) and `48` overlapping base photos in the field detection dataset. For each unique base photo in Dataset 3, the cleanest unpadded copy (minimum black-border ratio) is selected and stratified 70/15/15 (`train ∩ valid = 0`, `train ∩ test = 0`, `valid ∩ test = 0`).
3. **90° Label Orientation Fix:** All 745 images in `Coffee_Leaf_Disease.v1i.yolov11` had labels exported rotated 90° CW relative to the landscape JPEG pixels (missing Roboflow Auto-Orient). Applying `(x_img, y_img) = (y_lbl, 1 - x_lbl)` improved Model B1 test `mAP50-95` by **2.59×** (`0.156 → 0.404`).
4. **Per-Dataset Known-Class Masking:** Masked `BCEWithLogitsLoss` ensures unannotated classes in each source (e.g., `phoma` in Dataset 3, `red_spider_mite` in diseased BRACOL leaves) are never falsely penalized as negatives, while verified `healthy` leaves provide true negatives for all 5 diseases.

---

## Evaluation Results (Zero-Leakage Test Set)

### Model B1 — Field Coffee Leaf Detector (`YOLO11m`, 60 Unseen Test Images)

| Version | Split | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---:|---:|---:|---:|
| Before 90° orientation fix | Valid (167) | 0.849 | 0.436 | 0.455 | 0.215 |
| Before 90° orientation fix | Test (60) | 0.785 | 0.367 | 0.358 | 0.156 |
| **After 90° orientation fix** | **Valid (167)** | **0.796** | **0.506** | **0.600** | **0.460** |
| **After 90° orientation fix** | **Test (60)** | **0.647** | **0.445** | **0.521** | **0.404** |

### Model B2 — Multi-Label Disease Classifier (`ConvNeXt-Small @ 384×384`, 4× Flip TTA, 388 Unseen Test Leaves)

| Class | Threshold (val) | Precision | Recall | F1-score | ROC-AUC | Pos / Known |
|---|---:|---:|---:|---:|---:|---:|
| `brown_eye_spot` | 0.56 | 0.800 | 0.604 | 0.688 | 0.947 | 53 / 329 |
| `leaf_miner` | 0.67 | 0.947 | 0.877 | 0.910 | 0.987 | 81 / 329 |
| `leaf_rust` | 0.45 | 0.892 | 0.961 | 0.925 | 0.969 | 180 / 388 |
| `phoma` | 0.37 | 0.582 | 0.821 | 0.682 | 0.898 | 56 / 215 |
| `red_spider_mite` | 0.43 | 0.600 | 0.444 | 0.511 | 0.942 | 27 / 235 |
| `healthy` | — | 0.921 | 0.936 | 0.928 | — | 62 / 388 |
| **Overall** | — | — | — | **Macro-F1 = 0.774** | **Mean AUC = 0.949** | **388 leaves** |

Per-source Test Macro-F1: **BRACOL Studio (`180` leaves):** `0.799` | **Det2 Field Crops (`94` leaves):** `0.735` | **Cls3 Field Leaves (`114` leaves):** `0.832` (`leaf_rust` `0.954`, `leaf_miner` `0.945`, `red_spider_mite` AUC `1.000`).

| ROC Curves | Per-Class Confusion Matrices |
|---|---|
| ![ROC Curves](docs/figures/model_b2_roc_curves.png) | ![Confusion Matrices](docs/figures/model_b2_confusion_matrices.png) |

---

## Repository Structure

```text
.
├── disease_2stage/               # Main 2-stage pipeline (Model B1 + Model B2)
│   ├── common_2stage.py          # Shared config, class mapping, PadToSquare, model builders
│   ├── 01_prepare_2stage.py      # Zero-leakage split, 90° orientation fix, leaf cropping
│   ├── 02_train_leaf_detector.py # Model B1: YOLO11m coffee leaf detector
│   ├── 03_train_classifier.py    # Model B2: ConvNeXt-Small masked multi-label classifier
│   ├── 04_infer_pipeline.py      # End-to-end B1 -> B2 inference + JSON export
│   ├── 05_export_report_assets.py# 300 DPI ROC / Confusion Matrix / F1 plots + metrics JSON
│   └── README.md
├── disease/                      # Initial 1-stage pseudo-labeling exploration scripts
├── docs/
│   ├── figures/                  # 300 DPI evaluation plots & real-farm demo collage
│   └── metrics/                  # Saved test metrics JSON, thresholds, training CSV/args
├── requirements.txt
└── .gitignore
```

---

## Quick Start

Datasets and trained `.pt` weights are excluded from Git due to size. Download the 3 Roboflow datasets into `DATASETS-2/`:
- [BRACOL (bracol-validado)](https://universe.roboflow.com/jonatan-fragoso/bracol-validado)
- [Coffee Leaf Disease (YOLOv11)](https://universe.roboflow.com/yolonasv1/coffee-leaf-disease-o9dbv)
- [Coffee Leaf Disease (Folder)](https://universe.roboflow.com/dame-23kub/coffee-leaf-disease-kc1ca)

Then run from the repository root:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Unzip & inspect raw datasets (optional if already extracted in DATASETS-2/)
python disease/01_prepare.py

# 3. Build zero-leakage datasets for Model B1 & Model B2 (auto-fixes 90° orientation bug)
python disease_2stage/01_prepare_2stage.py

# 4. Train Model B1 (YOLO11m leaf detector)
python disease_2stage/02_train_leaf_detector.py --model yolo11m.pt --device 0 --epochs 120

# 5. Train Model B2 (ConvNeXt-Small @ 384x384 multi-label disease classifier)
python disease_2stage/03_train_classifier.py --arch convnext_small --imgsz 384 --device 0 --epochs 35

# 6. Run end-to-end 2-stage inference & export JSON
python disease_2stage/04_infer_pipeline.py --source DATASETS/coffee_leaf_det/test/images --device 0

# 7. Export 300 DPI evaluation plots and metrics JSON
python disease_2stage/05_export_report_assets.py --device 0
```
