from pathlib import Path
import shutil


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "datasets" / "asset_inventory"

SPLITS = ["train", "val"]

# Backup trước khi sửa
BACKUP_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "backup_coco_segment_labels"
)


def segment_to_box(coords):
    """
    YOLO segmentation:
    x1 y1 x2 y2 x3 y3 ...

    ->
    YOLO detection:
    x_center y_center width height
    """

    xs = coords[0::2]
    ys = coords[1::2]

    x_min = min(xs)
    x_max = max(xs)

    y_min = min(ys)
    y_max = max(ys)

    width = x_max - x_min
    height = y_max - y_min

    x_center = (x_min + x_max) / 2
    y_center = (y_min + y_max) / 2

    return (
        x_center,
        y_center,
        width,
        height,
    )


def process_split(split):

    labels_dir = (
        DATASET_ROOT
        / "labels"
        / split
    )

    backup_dir = (
        BACKUP_ROOT
        / split
    )

    backup_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    files = list(
        labels_dir.glob("coco_*.txt")
    )

    print()
    print("=" * 60)
    print(f"SPLIT: {split}")
    print("=" * 60)

    print(
        f"COCO label files: {len(files)}"
    )

    converted_files = 0
    converted_objects = 0
    already_boxes = 0
    invalid_lines = 0

    for index, label_path in enumerate(
        files,
        start=1
    ):

        # Backup original
        backup_path = (
            backup_dir
            / label_path.name
        )

        if not backup_path.exists():

            shutil.copy2(
                label_path,
                backup_path
            )

        new_lines = []

        changed = False

        with open(
            label_path,
            "r",
            encoding="utf-8"
        ) as f:

            lines = f.readlines()

        for line in lines:

            parts = line.strip().split()

            if not parts:
                continue

            # YOLO detection chuẩn
            if len(parts) == 5:

                new_lines.append(
                    " ".join(parts)
                )

                already_boxes += 1
                continue

            # segmentation phải có:
            # class + ít nhất 3 điểm
            if len(parts) < 7:

                invalid_lines += 1
                continue

            try:

                class_id = int(
                    float(parts[0])
                )

                coords = [
                    float(value)
                    for value in parts[1:]
                ]

            except ValueError:

                invalid_lines += 1
                continue

            # Số coordinate phải chẵn
            if len(coords) % 2 != 0:

                invalid_lines += 1
                continue

            x, y, w, h = segment_to_box(
                coords
            )

            # Clamp nhẹ về [0, 1]
            x = min(max(x, 0.0), 1.0)
            y = min(max(y, 0.0), 1.0)

            w = min(max(w, 0.000001), 1.0)
            h = min(max(h, 0.000001), 1.0)

            new_lines.append(
                f"{class_id} "
                f"{x:.6f} "
                f"{y:.6f} "
                f"{w:.6f} "
                f"{h:.6f}"
            )

            converted_objects += 1
            changed = True

        if changed:

            with open(
                label_path,
                "w",
                encoding="utf-8"
            ) as f:

                f.write(
                    "\n".join(new_lines)
                )

            converted_files += 1

        if index % 2000 == 0:

            print(
                f"Đã xử lý "
                f"{index}/{len(files)} files..."
            )

    print()
    print(
        f"Files converted : {converted_files}"
    )

    print(
        f"Objects converted: {converted_objects}"
    )

    print(
        f"Already boxes    : {already_boxes}"
    )

    print(
        f"Invalid lines    : {invalid_lines}"
    )


def main():

    print("=" * 60)
    print("COCO SEGMENTATION -> YOLO BOUNDING BOX")
    print("=" * 60)

    print()
    print("Backup:")
    print(BACKUP_ROOT)

    for split in SPLITS:
        process_split(split)

    print()
    print("=" * 60)
    print("HOÀN THÀNH")
    print("=" * 60)

    print(
        "Label COCO gốc đã được backup."
    )


if __name__ == "__main__":
    main()