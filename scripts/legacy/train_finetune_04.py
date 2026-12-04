"""
ASSET INVENTORY - ADVANCED FINE-TUNE 04
Script huấn luyện tiếp nối từ checkpoint tốt nhất của Fine-tune 03
Tối ưu hóa toàn diện cho RTX 3050:
- amp=True (tăng tốc x2, tiết kiệm VRAM)
- workers=2 (nạp dữ liệu đa luồng, không nghẽn GPU)
- batch=8 (tối ưu gradient và tốc độ)
- cos_lr=True (Cosine Annealing LR giúp hội tụ mượt mà)
- imgsz=640 (chuẩn train YOLO)
"""

from pathlib import Path
from ultralytics import YOLO
import torch

ROOT = Path.cwd()

# Config dataset cân bằng lớp hiếm
CONFIG_PATH = ROOT / "datasets/asset_inventory/split_openimages_2026/data_balanced_rare_absolute.yaml"

# Checkpoint xuất phát: best.pt từ Finetune 03 (hoặc Finetune 02 nếu chưa có)
CHECKPOINT = ROOT / "runs/detect/runs/asset_inventory/yolo11n_finetune_03_balanced/weights/best.pt"
if not CHECKPOINT.is_file():
    CHECKPOINT = ROOT / "runs/detect/runs/asset_inventory/yolo11n_finetune_02/weights/best.pt"


def main():
    print("=" * 65)
    print("ASSET INVENTORY - YOLO11 FINE-TUNE 04")
    print("=" * 65)
    print(f"PyTorch         : {torch.__version__}")
    print(f"CUDA Available  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU             : {torch.cuda.get_device_name(0)}")
    print(f"Base Checkpoint : {CHECKPOINT}")
    print(f"Dataset Config  : {CONFIG_PATH}")
    print("=" * 65)

    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"Không tìm thấy file config dataset: {CONFIG_PATH}")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {CHECKPOINT}")

    model = YOLO(str(CHECKPOINT))

    model.train(
        data=str(CONFIG_PATH),
        epochs=30,             # Huấn luyện thêm 30 epoch để hội tụ sâu
        imgsz=640,
        batch=8,               # Nâng batch từ 4 lên 8 (RTX 3050 4GB chạy thoải mái với AMP)
        device=0 if torch.cuda.is_available() else "cpu",
        workers=2,             # Đa luồng nạp ảnh tránh GPU bị đói dữ liệu
        cache=False,
        amp=True,              # Bật Automatic Mixed Precision tăng tốc x2
        lr0=0.0005,            # Learning rate nhỏ cho giai đoạn tinh chỉnh sâu
        lrf=0.01,
        cos_lr=True,           # Lịch trình giảm LR cosine giúp đạt điểm tối ưu
        patience=10,           # Early stopping kiên nhẫn hơn
        close_mosaic=5,
        save=True,
        save_period=5,
        project=str(ROOT / "runs/detect/runs/asset_inventory"),
        name="yolo11n_finetune_04_advanced",
        exist_ok=True,
        plots=True,
        seed=42,
        verbose=True
    )

    print("\n" + "=" * 65)
    print("HOAN TAT HUAN LUYEN FINE-TUNE 04")
    print("Trọng số tốt nhất đã lưu tại:")
    print(f"  runs/detect/runs/asset_inventory/yolo11n_finetune_04_advanced/weights/best.pt")
    print("=" * 65)


if __name__ == "__main__":
    main()
