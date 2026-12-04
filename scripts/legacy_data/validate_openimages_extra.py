from pathlib import Path
from collections import Counter

ROOT = Path("datasets/openimages_extra_yolo")
IMAGE_DIR = ROOT / "images" / "train"
LABEL_DIR = ROOT / "labels" / "train"

VALID_CLASSES = {3, 4, 5, 6, 7, 9}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

images = {
    p.stem: p
    for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in IMAGE_EXTENSIONS
}

labels = {
    p.stem: p
    for p in LABEL_DIR.glob("*.txt")
}

objects = Counter()

empty_labels = []
invalid_lines = []
invalid_classes = []
invalid_bboxes = []

images_without_labels = set(images) - set(labels)
labels_without_images = set(labels) - set(images)

for stem, label_path in labels.items():

    lines = label_path.read_text(
        encoding="utf-8"
    ).strip().splitlines()

    if not lines:
        empty_labels.append(str(label_path))
        continue

    for line_number, line in enumerate(lines, 1):

        parts = line.split()

        if len(parts) != 5:
            invalid_lines.append(
                (str(label_path), line_number, line)
            )
            continue

        try:
            class_id = int(parts[0])
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            invalid_lines.append(
                (str(label_path), line_number, line)
            )
            continue

        if class_id not in VALID_CLASSES:
            invalid_classes.append(
                (str(label_path), line_number, class_id)
            )
            continue

        if not (
            0 <= x <= 1
            and 0 <= y <= 1
            and 0 < w <= 1
            and 0 < h <= 1
            and x - w / 2 >= -1e-6
            and x + w / 2 <= 1 + 1e-6
            and y - h / 2 >= -1e-6
            and y + h / 2 <= 1 + 1e-6
        ):
            invalid_bboxes.append(
                (str(label_path), line_number, line)
            )
            continue

        objects[class_id] += 1


names = {
    3: "monitor",
    4: "keyboard",
    5: "mouse",
    6: "printer",
    7: "fan",
    9: "cabinet",
}

print("=" * 65)
print("VALIDATE OPENIMAGES EXTRA YOLO")
print("=" * 65)

print(f"Images                : {len(images)}")
print(f"Labels                : {len(labels)}")
print(f"Images without labels : {len(images_without_labels)}")
print(f"Labels without images : {len(labels_without_images)}")
print(f"Empty labels          : {len(empty_labels)}")
print(f"Invalid lines         : {len(invalid_lines)}")
print(f"Invalid classes       : {len(invalid_classes)}")
print(f"Invalid bboxes        : {len(invalid_bboxes)}")

print()
print("VALID OBJECTS")
print("-" * 65)

total = 0

for class_id in sorted(names):
    count = objects[class_id]
    total += count
    print(f"{class_id} {names[class_id]:<12}: {count}")

print("-" * 65)
print(f"Total objects         : {total}")

print()
if (
    not images_without_labels
    and not labels_without_images
    and not empty_labels
    and not invalid_lines
    and not invalid_classes
    and not invalid_bboxes
):
    print("STATUS: DATASET HOP LE")
else:
    print("STATUS: CAN KIEM TRA LOI")

print("=" * 65)