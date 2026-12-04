from pathlib import Path
import shutil

import fiftyone.zoo as foz


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEST_IMAGES = (
    PROJECT_ROOT
    / "datasets"
    / "asset_inventory"
    / "images"
    / "val"
)

DEST_LABELS = (
    PROJECT_ROOT
    / "datasets"
    / "asset_inventory"
    / "labels"
    / "val"
)


# Các class cần lấy từ Open Images Validation
SOURCE_CLASSES = [
    "Computer monitor",
    "Printer",
    "Mechanical fan",
    "Ceiling fan",
    "Filing cabinet",
    "Cabinetry",
]


# Open Images -> class của project
CLASS_MAP = {
    "Computer monitor": 3,
    "Printer": 6,

    "Mechanical fan": 7,
    "Ceiling fan": 7,

    "Filing cabinet": 9,
    "Cabinetry": 9,
}


CLASS_NAMES = {
    3: "monitor",
    6: "printer",
    7: "fan",
    9: "cabinet",
}


DEST_IMAGES.mkdir(parents=True, exist_ok=True)
DEST_LABELS.mkdir(parents=True, exist_ok=True)


print("=" * 70)
print("RELOAD OPEN IMAGES VALIDATION + EXPORT")
print("=" * 70)


# ============================================================
# 1. LOAD LẠI OPEN IMAGES VALIDATION
# ============================================================

print()
print("Đang load Open Images V7 validation từ cache...")

dataset = foz.load_zoo_dataset(
    "open-images-v7",
    split="validation",
    label_types=["detections"],
    classes=SOURCE_CLASSES,
    max_samples=1500,
    shuffle=True,
    seed=42,
    dataset_name=None,
)

print()
print(f"Samples loaded: {len(dataset)}")


# ============================================================
# 2. THỐNG KÊ
# ============================================================

class_objects = {
    3: 0,
    6: 0,
    7: 0,
    9: 0,
}

class_images = {
    3: set(),
    6: set(),
    7: set(),
    9: set(),
}

exported_images = 0
exported_objects = 0

missing_images = 0
invalid_boxes = 0


# ============================================================
# 3. EXPORT
# ============================================================

for sample in dataset:

    source_image = Path(sample.filepath)

    if not source_image.exists():
        missing_images += 1
        continue

    if not sample.has_field("ground_truth"):
        continue

    ground_truth = sample.ground_truth

    if ground_truth is None:
        continue

    output_lines = []

    detected_classes = set()

    for detection in ground_truth.detections:

        source_label = detection.label

        if source_label not in CLASS_MAP:
            continue

        target_class = CLASS_MAP[source_label]

        bbox = detection.bounding_box

        if bbox is None or len(bbox) != 4:
            invalid_boxes += 1
            continue

        # FiftyOne:
        # [top-left-x, top-left-y, width, height]

        x, y, w, h = map(float, bbox)

        # Loại box lỗi
        if w <= 0 or h <= 0:
            invalid_boxes += 1
            continue

        # Clamp top-left
        x = max(0.0, min(x, 1.0))
        y = max(0.0, min(y, 1.0))

        # Không cho bbox vượt ảnh
        w = min(w, 1.0 - x)
        h = min(h, 1.0 - y)

        if w <= 0 or h <= 0:
            invalid_boxes += 1
            continue

        # FiftyOne -> YOLO
        x_center = x + w / 2.0
        y_center = y + h / 2.0

        output_lines.append(
            f"{target_class} "
            f"{x_center:.6f} "
            f"{y_center:.6f} "
            f"{w:.6f} "
            f"{h:.6f}"
        )

        exported_objects += 1

        class_objects[target_class] += 1

        detected_classes.add(target_class)

    # Không có class chúng ta cần
    if not output_lines:
        continue

    new_stem = (
        "openimages_val_"
        + source_image.stem
    )

    destination_image = (
        DEST_IMAGES
        / f"{new_stem}{source_image.suffix.lower()}"
    )

    destination_label = (
        DEST_LABELS
        / f"{new_stem}.txt"
    )

    shutil.copy2(
        source_image,
        destination_image
    )

    destination_label.write_text(
        "\n".join(output_lines),
        encoding="utf-8"
    )

    exported_images += 1

    for class_id in detected_classes:
        class_images[class_id].add(new_stem)


# ============================================================
# 4. RESULT
# ============================================================

print()
print("=" * 70)
print("KẾT QUẢ EXPORT")
print("=" * 70)

print(f"Images exported : {exported_images}")
print(f"Objects exported: {exported_objects}")
print(f"Missing images  : {missing_images}")
print(f"Invalid boxes   : {invalid_boxes}")

print()

print(
    f"{'ID':<5}"
    f"{'Class':<15}"
    f"{'Objects':>10}"
    f"{'Images':>10}"
)

print("-" * 40)

for class_id in [3, 6, 7, 9]:

    print(
        f"{class_id:<5}"
        f"{CLASS_NAMES[class_id]:<15}"
        f"{class_objects[class_id]:>10}"
        f"{len(class_images[class_id]):>10}"
    )

print()
print("=" * 70)
print("HOÀN THÀNH")
print("=" * 70)