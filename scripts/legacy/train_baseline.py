from ultralytics import YOLO
import torch


def main():
    print("=" * 60)
    print("ASSET INVENTORY - YOLO11 TRAINING")
    print("=" * 60)

    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("WARNING: CUDA không khả dụng!")

    print("=" * 60)

    # YOLO11 Nano pretrained
    model = YOLO("weights/yolo11n.pt")

    model.train(
        data="datasets/asset_inventory/data.yaml",

        epochs=50,
        imgsz=640,

        # RTX 3050 Laptop: bắt đầu an toàn
        batch=8,
        device=0,

        workers=4,

        # Early stopping
        patience=10,

        # Lưu checkpoint
        save=True,
        save_period=5,

        # Output
        project="runs/asset_inventory",
        name="yolo11n_baseline",

        # Cho phép ghi đè experiment nếu cần
        exist_ok=True,

        # Cache tắt để tránh ngốn RAM
        cache=False,

        # AMP giúp giảm VRAM
        amp=True,

        # Reproducibility
        seed=42,

        plots=True,
        verbose=True,
    )

    print()
    print("=" * 60)
    print("TRAINING FINISHED")
    print("=" * 60)


if __name__ == "__main__":
    main()