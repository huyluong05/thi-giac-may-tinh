from pathlib import Path
from ultralytics import YOLO

DATA = Path("datasets/asset_inventory/split_openimages_2026/data.yaml").resolve()
BASE = Path("runs/detect/runs/asset_inventory/yolo11n_baseline/weights/best.pt").resolve()
FT2 = Path("runs/detect/runs/asset_inventory/yolo11n_finetune_02/weights/best.pt").resolve()
FT3 = Path("runs/detect/runs/asset_inventory/yolo11n_finetune_03_balanced/weights/best.pt").resolve()

models_to_eval = [
    ("baseline", BASE),
    ("finetune_02", FT2),
    ("finetune_03", FT3),
]

print("Dataset config:", DATA)

for name, weight in models_to_eval:
    if not weight.is_file():
        print(f"Bỏ qua {name}: không tìm thấy {weight}")
        continue

    print("\n" + "=" * 55)
    print("DANH GIA:", name)
    print("=" * 55)

    model = YOLO(str(weight))
    metrics = model.val(
        data=str(DATA),
        split="test",
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        project="runs/asset_inventory_test",
        name=name,
        exist_ok=True,
    )

    print(
        f"{name}: "
        f"Precision={metrics.box.mp:.4f}, "
        f"Recall={metrics.box.mr:.4f}, "
        f"mAP50={metrics.box.map50:.4f}, "
        f"mAP50-95={metrics.box.map:.4f}"
    )

print("\nHoan tat danh gia.")
