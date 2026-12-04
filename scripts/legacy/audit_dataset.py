from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path.cwd()
DATA = ROOT / "datasets" / "asset_inventory"
SPLIT = DATA / "split_openimages_2026"

CLASSES = [
    "chair", "table", "computer", "monitor", "keyboard",
    "mouse", "printer", "fan", "projector", "cabinet"
]

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def read_manifest(path):
    if not path.exists():
        print(f"THIEU MANIFEST: {path}")
        return []
    return [
        Path(line.strip().strip('"'))
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]

def get_label_path(image_path):
    parts = list(image_path.parts)
    if "images" not in parts:
        return None
    parts[parts.index("images")] = "labels"
    return Path(*parts).with_suffix(".txt")

def scan_split(name, images):
    instance_counts = Counter()
    image_counts = Counter()
    missing_images = []
    missing_labels = []
    empty_labels = 0
    invalid_boxes = 0
    invalid_classes = 0
    total_images = len(images)

    for image in images:
        if not image.is_file():
            missing_images.append(str(image))
            continue

        label = get_label_path(image)
        if label is None or not label.is_file():
            missing_labels.append(str(image))
            continue

        lines = label.read_text(encoding="utf-8-sig").splitlines()
        if not lines:
            empty_labels += 1

        classes_in_image = set()

        for line in lines:
            fields = line.split()
            if len(fields) != 5:
                invalid_boxes += 1
                continue

            try:
                cls = int(fields[0])
                x, y, w, h = map(float, fields[1:])
            except ValueError:
                invalid_boxes += 1
                continue

            if not 0 <= cls < len(CLASSES):
                invalid_classes += 1
                continue

            if not all(0 <= v <= 1 for v in (x, y, w, h)) or w <= 0 or h <= 0:
                invalid_boxes += 1
                continue

            instance_counts[cls] += 1
            classes_in_image.add(cls)

        for cls in classes_in_image:
            image_counts[cls] += 1

    print(f"\n{'=' * 65}")
    print(f"TAP {name.upper()}: {total_images} anh trong danh sach")
    print(f"Anh khong tim thay: {len(missing_images)}")
    print(f"Anh thieu file nhan: {len(missing_labels)}")
    print(f"File nhan rong: {empty_labels}")
    print(f"Dong bounding box khong hop le: {invalid_boxes}")
    print(f"Nhan co class ID ngoai pham vi: {invalid_classes}")
    print("\nSo anh co lop va so doi tuong:")
    print(f"{'Class':<12}{'So anh':>12}{'So doi tuong':>18}")

    for cls, class_name in enumerate(CLASSES):
        print(
            f"{class_name:<12}"
            f"{image_counts[cls]:>12}"
            f"{instance_counts[cls]:>18}"
        )

train_images = read_manifest(SPLIT / "train.txt")
test_images = read_manifest(SPLIT / "test.txt")
val_images = sorted(
    p for p in (DATA / "images" / "val").rglob("*")
    if p.is_file() and p.suffix.lower() in EXTS
)

print("THONG KE DU LIEU ASSET INVENTORY")
scan_split("train manifest", train_images)
scan_split("validation", val_images)
scan_split("test manifest", test_images)
