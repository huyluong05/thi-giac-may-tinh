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

SOURCE_CLASS = 51     # Projector trong E-Waste
TARGET_CLASS = 8      # projector trong project


def polygon_to_box(coords):
    xs = coords[0::2]
    ys = coords[1::2]

    xmin = min(xs)
    xmax = max(xs)
    ymin = min(ys)
    ymax = max(ys)

    x = (xmin + xmax) / 2
    y = (ymin + ymax) / 2
    w = xmax - xmin
    h = ymax - ymin

    return x, y, w, h


source_images = SOURCE / "images"
source_labels = SOURCE / "labels"

DEST_IMAGES.mkdir(parents=True, exist_ok=True)
DEST_LABELS.mkdir(parents=True, exist_ok=True)

exported_images = 0
exported_objects = 0
converted_polygons = 0
invalid = 0
missing_images = 0

for label_file in source_labels.glob("*.txt"):

    new_lines = []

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

        # YOLO Detection
        if len(parts) == 5:

            try:
                x, y, w, h = map(
                    float,
                    parts[1:]
                )
            except ValueError:
                invalid += 1
                continue

        # YOLO Segmentation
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

            converted_polygons += 1

        else:
            invalid += 1
            continue

        # Clamp
        x = min(max(x, 0.0), 1.0)
        y = min(max(y, 0.0), 1.0)

        w = min(max(w, 0.000001), 1.0)
        h = min(max(h, 0.000001), 1.0)

        new_lines.append(
            f"{TARGET_CLASS} "
            f"{x:.6f} "
            f"{y:.6f} "
            f"{w:.6f} "
            f"{h:.6f}"
        )

        exported_objects += 1

    if not new_lines:
        continue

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
        missing_images += 1
        continue

    new_stem = (
        "ewaste_projector_val_"
        + label_file.stem
    )

    destination_image = (
        DEST_IMAGES
        / f"{new_stem}{image_path.suffix.lower()}"
    )

    destination_label = (
        DEST_LABELS
        / f"{new_stem}.txt"
    )

    shutil.copy2(
        image_path,
        destination_image
    )

    destination_label.write_text(
        "\n".join(new_lines),
        encoding="utf-8"
    )

    exported_images += 1


print("=" * 60)
print("E-WASTE PROJECTOR -> VALIDATION")
print("=" * 60)

print(f"Images exported    : {exported_images}")
print(f"Objects exported   : {exported_objects}")
print(f"Polygons converted : {converted_polygons}")
print(f"Missing images     : {missing_images}")
print(f"Invalid            : {invalid}")

print()
print(
    "Mapping: Projector 51 -> projector 8"
)