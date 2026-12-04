from pathlib import Path
from collections import Counter
import yaml

root = Path.cwd()
config_path = root / "datasets/asset_inventory/split_openimages_2026/data.yaml"

with config_path.open("r", encoding="utf-8-sig") as f:
    data = yaml.safe_load(f)

dataset_root = Path(data.get("path", config_path.parent))
if not dataset_root.is_absolute():
    dataset_root = (config_path.parent / dataset_root).resolve()

names = data["names"]
if isinstance(names, list):
    names = dict(enumerate(names))
else:
    names = {int(k): v for k, v in names.items()}

print("Cau hinh:", config_path)
print("Dataset root:", dataset_root)
print("Danh sach lop:", names)

for split in ["train", "val", "test"]:
    source = data.get(split)
    if not source:
        print(f"\n{split}: Khong duoc khai bao trong data.yaml")
        continue

    source_path = Path(source)
    if not source_path.is_absolute():
        source_path = dataset_root / source_path

    if source_path.suffix.lower() == ".txt":
        if not source_path.is_file():
            print(f"\n{split}: Khong tim thay manifest: {source_path}")
            continue

        image_paths = []
        for line in source_path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line:
                continue
            p = Path(line)
            if not p.is_absolute():
                p = dataset_root / p
            image_paths.append(p)
    elif source_path.is_dir():
        image_paths = [
            p for p in source_path.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        ]
    else:
        print(f"\n{split}: Khong tim thay duong dan: {source_path}")
        continue

    counts = Counter()
    missing_labels = 0
    missing_images = 0

    for image_path in image_paths:
        if not image_path.is_file():
            missing_images += 1
            continue

        # YOLO: images/.../ten_anh.jpg -> labels/.../ten_anh.txt
        parts = list(image_path.parts)
        try:
            idx = parts.index("images")
            parts[idx] = "labels"
            label_path = Path(*parts).with_suffix(".txt")
        except ValueError:
            label_path = None

        if label_path is None or not label_path.is_file():
            missing_labels += 1
            continue

        for row in label_path.read_text(encoding="utf-8-sig").splitlines():
            fields = row.split()
            if not fields:
                continue
            try:
                class_id = int(fields[0])
                counts[class_id] += 1
            except (ValueError, IndexError):
                pass

    print(f"\n--- {split.upper()} ---")
    print("So anh:", len(image_paths))
    print("Anh khong ton tai:", missing_images)
    print("Anh khong tim thay file nhan:", missing_labels)

    for class_id, class_name in names.items():
        print(f"{class_name:10s}: {counts[class_id]} bounding boxes")

print("\nHoan tat.")
