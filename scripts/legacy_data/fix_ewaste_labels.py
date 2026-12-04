from pathlib import Path
import shutil

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LABEL_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "asset_inventory"
    / "labels"
    / "train"
)

BACKUP_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "backup_ewaste_labels"
)

BACKUP_DIR.mkdir(parents=True, exist_ok=True)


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


converted_objects = 0
converted_files = 0
invalid = 0

files = list(LABEL_DIR.glob("ewaste_*.txt"))

print("=" * 60)
print("FIX E-WASTE SEGMENTATION LABELS")
print("=" * 60)
print(f"E-Waste files: {len(files)}")


for label_path in files:

    original = label_path.read_text(
        encoding="utf-8"
    )

    lines = original.splitlines()

    output = []
    changed = False

    for line in lines:

        parts = line.strip().split()

        if not parts:
            continue

        # Detection label đã chuẩn
        if len(parts) == 5:
            output.append(line.strip())
            continue

        # Polygon cần tối thiểu 3 điểm
        if len(parts) < 7:
            invalid += 1
            continue

        try:

            class_id = int(float(parts[0]))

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

        # Giới hạn về YOLO normalized range
        x = min(max(x, 0.0), 1.0)
        y = min(max(y, 0.0), 1.0)

        w = min(max(w, 0.000001), 1.0)
        h = min(max(h, 0.000001), 1.0)

        output.append(
            f"{class_id} "
            f"{x:.6f} "
            f"{y:.6f} "
            f"{w:.6f} "
            f"{h:.6f}"
        )

        converted_objects += 1
        changed = True

    if changed:

        backup = BACKUP_DIR / label_path.name

        if not backup.exists():
            shutil.copy2(
                label_path,
                backup
            )

        label_path.write_text(
            "\n".join(output),
            encoding="utf-8"
        )

        converted_files += 1


print()
print("=" * 60)
print("KẾT QUẢ")
print("=" * 60)

print(
    f"Files converted   : {converted_files}"
)

print(
    f"Objects converted : {converted_objects}"
)

print(
    f"Invalid           : {invalid}"
)

print()
print("Backup:")
print(BACKUP_DIR)