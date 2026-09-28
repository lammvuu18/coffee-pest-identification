
from pathlib import Path
from ultralytics import YOLO

# Thư mục gốc của project
ROOT = Path(__file__).resolve().parent

# Đường dẫn đến 2 model
AERIAL_MODEL = ROOT / "chup_tu_tren_cao" / "best.pt"
GROUND_MODEL = ROOT / "cay_duoi_dat" / "best.pt"

# Thư mục chứa ảnh test
AERIAL_IMAGES = ROOT / "images" / "aerial"
GROUND_IMAGES = ROOT / "images" / "ground"

# Thư mục lưu kết quả
RESULTS = ROOT / "results"


def test_model(model_path, image_dir, result_name):
    """Chạy model trên toàn bộ ảnh trong thư mục."""

    if not model_path.exists():
        print(f"Không tìm thấy model: {model_path}")
        return

    if not image_dir.exists():
        print(f"Không tìm thấy thư mục ảnh: {image_dir}")
        return

    # Lấy danh sách ảnh
    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
    ]

    if not images:
        print(f"Không tìm thấy ảnh trong: {image_dir}")
        return

    print(f"\nĐang chạy model: {model_path.name}")
    print(f"Số ảnh: {len(images)}")

    # Tải model
    model = YOLO(str(model_path))

    # Chạy dự đoán và lưu ảnh có bounding box
    model.predict(
        source=str(image_dir),
        imgsz=640,
        conf=0.25,
        device="cpu",
        save=True,
        project=str(RESULTS),
        name=result_name,
        exist_ok=True
    )

    print(f"Đã lưu kết quả tại: {RESULTS / result_name}")


if __name__ == "__main__":
    # Model nhận diện cây từ trên cao
    test_model(
        AERIAL_MODEL,
        AERIAL_IMAGES,
        "aerial"
    )

    # Model nhận diện cây và quả từ mặt đất
    test_model(
        GROUND_MODEL,
        GROUND_IMAGES,
        "ground"
    )

    print("\nHoàn tất test cả hai model!")