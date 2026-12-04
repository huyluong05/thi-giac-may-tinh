from pathlib import Path
from collections import defaultdict

ROOT = Path(r"D:\ewaste")

TARGET_CLASS = 51  # Projector

splits = ["train", "valid", "test"]

total_objects = 0
total_images = 0

print("=" * 60)
print("DESK PC DATASET - COMPUTER UNIT AUDIT")
print("=" * 60)

for split in splits:

    labels_dir = ROOT / split / "labels"

    object_count = 0
    image_count = 0
    polygon_count = 0
    bbox_count = 0
    invalid_count = 0

    if not labels_dir.exists():
        print(f"\n{split}: Không tìm thấy {labels_dir}")
        continue

    for label_file in labels_dir.glob("*.txt"):

        has_target = False

        try:
            lines = label_file.read_text(
                encoding="utf-8"
            ).splitlines()
        except Exception:
            invalid_count += 1
            continue

        for line in lines:

            parts = line.strip().split()

            if not parts:
                continue

            try:
                class_id = int(float(parts[0]))
            except ValueError:
                invalid_count += 1
                continue

            if class_id != TARGET_CLASS:
                continue

            object_count += 1
            has_target = True

            if len(parts) == 5:
                bbox_count += 1

            elif len(parts) >= 7:
                polygon_count += 1

            else:
                invalid_count += 1

        if has_target:
            image_count += 1

    total_objects += object_count
    total_images += image_count

    print()
    print("-" * 60)
    print(f"SPLIT: {split.upper()}")
    print("-" * 60)

    print(f"Computer unit objects : {object_count}")
    print(f"Images                : {image_count}")
    print(f"Bounding boxes        : {bbox_count}")
    print(f"Polygons              : {polygon_count}")
    print(f"Invalid               : {invalid_count}")


print()
print("=" * 60)
print("TOTAL")
print("=" * 60)

print(f"Computer unit objects : {total_objects}")
print(f"Images                : {total_images}")