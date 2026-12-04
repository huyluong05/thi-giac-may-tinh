"""
MASTER MODEL TRAINING SCRIPT
============================
Mô hình tối ưu hóa duy nhất: YOLO11s (9.46M tham số)
Tập dữ liệu: COCO + OpenImages + E-waste (28,500+ ảnh) cân bằng lớp hiếm.
Gói tăng cường dữ liệu đa dạng (Data Augmentation):
- Mosaic (1.0), MixUp (0.15), Random Scale (0.5), HSV Color Jitter, Flips, Rotation.
Tối ưu hiệu năng:
- AMP (Automatic Mixed Precision) = True, workers = 2, batch = 8, cos_lr = True.
Sau khi hoàn tất: Tự động xuất file trọng số ra `models/best_asset_model.pt`.
"""

import shutil
from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path.cwd()
CONFIG_PATH = ROOT / "datasets/asset_inventory/split_openimages_2026/data_balanced_rare_absolute.yaml"
BASE_MODEL = ROOT / "weights/yolo11s.pt"
TARGET_MODEL = ROOT / "models/best_asset_model.pt"
PROJECT_DIR = ROOT / "runs/asset_inventory_master"
EXP_NAME = "yolo11s_master_diverse"


def main():
    print("=" * 70)
    print("BAT DAU HUAN LUYEN: YOLO11s MASTER MODEL (DIVERSE DATASET)")
    print("=" * 70)
    print(f"PyTorch         : {torch.__version__}")
    print(f"CUDA Available  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU             : {torch.cuda.get_device_name(0)}")
    print(f"Base Model      : {BASE_MODEL}")
    print(f"Dataset Config  : {CONFIG_PATH}")
    print(f"Target Save     : {TARGET_MODEL}")
    print("=" * 70)

    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"Không tìm thấy config dataset: {CONFIG_PATH}")
    if not BASE_MODEL.is_file():
        raise FileNotFoundError(f"Không tìm thấy base weights: {BASE_MODEL}")

    model = YOLO(str(BASE_MODEL))

    # Huấn luyện mô hình YOLO11s với toàn bộ gói Augmentation tăng cường đa dạng
    train_results = model.train(
        data=str(CONFIG_PATH),
        epochs=25,
        imgsz=640,
        batch=8,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=2,
        amp=True,              # Tăng tốc độ gấp 2 lần trên GPU RTX 3050
        cache=False,
        cos_lr=True,           # Lịch trình giảm LR hình Cosine giúp hội tụ tối đa
        lr0=0.005,
        lrf=0.01,
        patience=8,
        close_mosaic=5,        # Tắt mosaic 5 epoch cuối để tinh chỉnh bouding box sát mép

        # --- GÓI TĂNG CƯỜNG DỮ LIỆU ĐA DẠNG (DATA AUGMENTATION) ---
        mosaic=1.0,            # Ghép 4 góc ảnh ngẫu nhiên đa tỷ lệ
        mixup=0.15,            # Trộn ảnh giả lập vật thể bị che khuất
        scale=0.5,             # Phóng to/thu nhỏ ngẫu nhiên +/-50% (giúp nhận diện vật thể nhỏ)
        fliplr=0.5,            # Lật ảnh ngang ngẫu nhiên
        hsv_h=0.015,           # Biến đổi hue (sắc độ)
        hsv_s=0.7,             # Biến đổi saturation (độ no màu)
        hsv_v=0.4,             # Biến đổi value (độ sáng - phòng tối/phòng sáng)
        degrees=10.0,          # Xoay góc ngẫu nhiên +/- 10 độ

        project=str(PROJECT_DIR),
        name=EXP_NAME,
        exist_ok=True,
        save=True,
        save_period=5,
        plots=True,
        seed=42,
        verbose=True
    )

    best_checkpoint = PROJECT_DIR / EXP_NAME / "weights/best.pt"
    if best_checkpoint.is_file():
        TARGET_MODEL.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(best_checkpoint), str(TARGET_MODEL))
        print("\n" + "=" * 70)
        print("HOAN TAT! DA XUAT MO HINH MASTER DUY NHAT:")
        print(f" -> {TARGET_MODEL.resolve()}")
        print("=" * 70)
    else:
        print(f"Luu y: Chua tim thay {best_checkpoint}")


if __name__ == "__main__":
    main()
