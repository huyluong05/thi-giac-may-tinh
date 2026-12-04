from pathlib import Path
import shutil

SOURCE = Path(r"D:\ewaste\valid")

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

SOURCE_CLASS = 19      # Desktop-PC
TARGET_CLASS = 2       # computer


def polygon_to_box(values):
    xs = values[0::2]
    ys = values[1::2]

    xmin = min(xs)
    xmax = max(xs)
    ymin = min(ys)
    ymax = max(ys)

    x = (xmin + xmax) / 2
    y = (ymin + ymax) / 2
    w = xmax - xmin
    h = ymax - ymin

    return x, y, w, h


DEST_IMAGES.mkdir(parents=True, exist_ok=True)
DEST_LABELS.mkdir(parents=True, exist_ok=True)

source_labels = SOURCE / "labels"
source_images = SOURCE / "images"

exported_images = 0
exported_objects = 0
invalid = 0

for label_file in source_labels.glob("*.txt"):

    output = []

    for line in label_file.read_text(
        encoding="utf-8"
    ).splitlines():

        parts = line.strip().split()

        if not parts:
            continue

        try:
            class_id = int(float(parts[0]))
        except ValueError:
            invalid += 1
            continue

        if class_id != SOURCE_CLASS:
            continue

        # YOLO bounding box
        if len(parts) == 5:

            try:
                x, y, w, h = map(float, parts[1:])
            except ValueError:
                invalid += 1
                continue

        # YOLO segmentation polygon
        elif len(parts) >= 7:

            try:
                coords = [
                    float(v)
                    for v in parts[1:]
                ]
            except ValueError:
                invalid += 1
                continue

            if len(coords) % 2 != 0:
                invalid += 1
                continue

            x, y, w, h = polygon_to_box(coords)

        else:
            invalid += 1
            continue

        x = min(max(x, 0.0), 1.0)
        y = min(max(y, 0.0), 1.0)
        w = min(max(w, 0.000001), 1.0)
        h = min(max(h, 0.000001), 1.0)

        output.append(
            f"{TARGET_CLASS} "
            f"{x:.6f} "
            f"{y:.6f} "
            f"{w:.6f} "
            f"{h:.6f}"
        )

        exported_objects += 1

    if not output:
        continue

    # tìm ảnh tương ứng
    image_path = None

    for ext in [
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".JPG",
        ".JPEG",
        ".PNG"
    ]:

        candidate = (
            source_images
            / f"{label_file.stem}{ext}"
        )

        if candidate.exists():
            image_path = candidate
            break

    if image_path is None:
        print(
            "Không tìm thấy ảnh:",
            label_file.name
        )
        continue

    new_stem = (
        "ewaste_val_"
        + label_file.stem
    )

    shutil.copy2(
        image_path,
        DEST_IMAGES
        / f"{new_stem}{image_path.suffix.lower()}"
    )

    (
        DEST_LABELS
        / f"{new_stem}.txt"
    ).write_text(
        "\n".join(output),
        encoding="utf-8"
    )

    exported_images += 1


print("=" * 60)
print("E-WASTE DESKTOP-PC -> VALIDATION")
print("=" * 60)

print(
    "Images exported :",
    exported_images
)

print(
    "Objects exported:",
    exported_objects
)

print(
    "Invalid         :",
    invalid
)

print()
print(
    "Mapping: Desktop-PC 19 -> computer 2"
)