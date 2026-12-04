from pathlib import Path
from ultralytics import YOLO

root = Path.cwd()

checkpoint = (
    root / "runs/detect/runs/asset_inventory/"
    "yolo11n_finetune_03_balanced/weights/last.pt"
)

if not checkpoint.is_file():
    raise FileNotFoundError(f"Khong tim thay checkpoint: {checkpoint}")

print("Checkpoint:", checkpoint)
print("Dang khoi phuc qua trinh huan luyen...")

model = YOLO(str(checkpoint))
model.train(resume=True)

print("Da hoan tat qua trinh huan luyen tiep tuc.")
