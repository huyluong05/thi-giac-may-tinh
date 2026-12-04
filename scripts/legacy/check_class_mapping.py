from pathlib import Path
from ultralytics import YOLO
import yaml

root = Path.cwd()

models = {
    "Baseline": root / "runs/detect/runs/asset_inventory/yolo11n_baseline/weights/best.pt",
    "Fine-tune 02": root / "runs/detect/runs/asset_inventory/yolo11n_finetune_02/weights/best.pt",
}

data_yaml = root / "datasets/asset_inventory/data.yaml"

print("TEN LOP TRONG DATASET:")
with data_yaml.open("r", encoding="utf-8-sig") as f:
    data = yaml.safe_load(f)
print(data.get("names"))

for name, path in models.items():
    print(f"\n{name}:")
    if not path.is_file():
        print("KHONG TIM THAY:", path)
        continue
    model = YOLO(str(path))
    print("Checkpoint:", path)
    print("Ten lop:", model.names)

print("\nHoan tat kiem tra.")
