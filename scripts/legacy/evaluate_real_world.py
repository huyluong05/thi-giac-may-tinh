from pathlib import Path
from ultralytics import YOLO

ROOT = Path.cwd()
SOURCE = ROOT / "real_world_eval" / "images"

MODELS = {
    "baseline": ROOT / "runs/detect/runs/asset_inventory/yolo11n_baseline/weights/best.pt",
    "finetune02": ROOT / "runs/detect/runs/asset_inventory/yolo11n_finetune_02/weights/best.pt",
    "finetune03": ROOT / "runs/detect/runs/asset_inventory/yolo11n_finetune_03_balanced/weights/best.pt",
}

if not SOURCE.exists() or not any(
    p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for p in SOURCE.iterdir()
    if p.is_file()
):
    raise SystemExit(
        f"Chua co anh trong thu muc: {SOURCE}\n"
        "Hay chep anh thuc te vao thu muc nay truoc."
    )

for name, weight in MODELS.items():
    if not weight.is_file():
        print(f"Bỏ qua {name}: không tìm thấy checkpoint {weight}")
        continue

    print(f"\nDang chay mo hinh: {name}")
    model = YOLO(str(weight))
    model.predict(
        source=str(SOURCE),
        imgsz=960,
        conf=0.20,
        iou=0.5,
        device=0,
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(ROOT / "runs" / "real_world_eval"),
        name=name,
        exist_ok=True,
        verbose=False,
    )

print("\nHoan tat so sanh.")
print("Xem anh kết quả tại thư mục runs/real_world_eval/")
