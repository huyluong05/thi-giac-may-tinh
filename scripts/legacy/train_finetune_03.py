from pathlib import Path
import yaml
from ultralytics import YOLO

root = Path.cwd()
data_dir = root / "datasets/asset_inventory/split_openimages_2026"
config_path = data_dir / "data_balanced_rare.yaml"

model_path = (
    root / "runs/detect/runs/asset_inventory/"
    "yolo11n_finetune_02/weights/best.pt"
)

if not config_path.is_file():
    raise FileNotFoundError(f"Khong tim thay: {config_path}")
if not model_path.is_file():
    raise FileNotFoundError(f"Khong tim thay checkpoint: {model_path}")

with config_path.open("r", encoding="utf-8-sig") as f:
    data = yaml.safe_load(f)

# Chuan hoa duong dan anh trong manifest moi thanh duong dan tuyet doi.
dataset_root = Path(data["path"])
if not dataset_root.is_absolute():
    dataset_root = (config_path.parent / dataset_root).resolve()

train_manifest = Path(data["train"])
if not train_manifest.is_absolute():
    train_manifest = dataset_root / train_manifest

if not train_manifest.is_file():
    raise FileNotFoundError(f"Khong tim thay train manifest: {train_manifest}")

absolute_images = []
for line in train_manifest.read_text(encoding="utf-8-sig").splitlines():
    line = line.strip()
    if not line:
        continue
    p = Path(line)
    if not p.is_absolute():
        p = dataset_root / p
    if not p.is_file():
        raise FileNotFoundError(f"Anh khong ton tai: {p}")
    absolute_images.append(str(p.resolve()))

if not absolute_images:
    raise RuntimeError("Manifest train dang rong.")

absolute_manifest = data_dir / "train_balanced_rare_absolute.txt"
absolute_manifest.write_text(
    "\n".join(absolute_images) + "\n",
    encoding="utf-8"
)

# Tao config rieng, khong ghi de config goc.
data["path"] = str(dataset_root.resolve())
data["train"] = str(absolute_manifest.resolve())

absolute_config = data_dir / "data_balanced_rare_absolute.yaml"
absolute_config.write_text(
    yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
    encoding="utf-8"
)

print("So dong train:", len(absolute_images))
print("Checkpoint:", model_path)
print("Dataset config:", absolute_config)
print("Bat dau Fine-tune 03...")

model = YOLO(str(model_path))
model.train(
    data=str(absolute_config),
    epochs=20,
    imgsz=640,
    batch=4,
    device=0,
    workers=0,
    cache=False,
    patience=5,
    lr0=0.001,
    close_mosaic=5,
    amp=False,
    project=str(root / "runs/detect/runs/asset_inventory"),
    name="yolo11n_finetune_03_balanced",
    exist_ok=False,
    plots=True,
    seed=42
)

print("Da hoan tat huan luyen Fine-tune 03.")
