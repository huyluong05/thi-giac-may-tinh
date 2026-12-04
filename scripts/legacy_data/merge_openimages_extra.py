from pathlib import Path
import shutil
import csv
from datetime import datetime

# ============================================================
# PATHS
# ============================================================

SOURCE_ROOT = Path("datasets/openimages_extra_yolo")

SOURCE_IMAGES = SOURCE_ROOT / "images" / "train"
SOURCE_LABELS = SOURCE_ROOT / "labels" / "train"

TARGET_ROOT = Path("datasets/asset_inventory")

TARGET_IMAGES = TARGET_ROOT / "images" / "train"
TARGET_LABELS = TARGET_ROOT / "labels" / "train"

MANIFEST_DIR = Path("datasets/merge_manifests")
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

MANIFEST_FILE = (
    MANIFEST_DIR /
    f"openimages_extra_{timestamp}.csv"
)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("MERGE OPEN IMAGES EXTRA -> ASSET INVENTORY")
    print("=" * 70)

    if not SOURCE_IMAGES.exists():
        raise FileNotFoundError(
            f"Khong tim thay: {SOURCE_IMAGES}"
        )

    if not SOURCE_LABELS.exists():
        raise FileNotFoundError(
            f"Khong tim thay: {SOURCE_LABELS}"
        )

    TARGET_IMAGES.mkdir(
        parents=True,
        exist_ok=True
    )

    TARGET_LABELS.mkdir(
        parents=True,
        exist_ok=True
    )

    source_images = sorted([
        p for p in SOURCE_IMAGES.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ])

    print(f"Source images : {len(source_images)}")

    merged = 0
    skipped = 0
    missing_label = 0
    renamed = 0

    manifest_rows = []

    for index, image_path in enumerate(
        source_images,
        start=1
    ):

        source_label = (
            SOURCE_LABELS /
            f"{image_path.stem}.txt"
        )

        if not source_label.exists():

            missing_label += 1

            print(
                f"[MISSING LABEL] "
                f"{image_path.name}"
            )

            continue

        # Prefix để biết đây là dữ liệu Open Images bổ sung.
        new_stem = (
            f"oi_extra_{image_path.stem}"
        )

        target_image = (
            TARGET_IMAGES /
            f"{new_stem}{image_path.suffix.lower()}"
        )

        target_label = (
            TARGET_LABELS /
            f"{new_stem}.txt"
        )

        # Nếu tên đã tồn tại thì không ghi đè.
        if (
            target_image.exists()
            or target_label.exists()
        ):

            skipped += 1
            continue

        shutil.copy2(
            image_path,
            target_image
        )

        try:

            shutil.copy2(
                source_label,
                target_label
            )

        except Exception:

            # Nếu copy label thất bại,
            # xóa image vừa copy để tránh lệch cặp.
            if target_image.exists():
                target_image.unlink()

            raise

        merged += 1

        if new_stem != image_path.stem:
            renamed += 1

        manifest_rows.append({
            "source_image": str(image_path),
            "source_label": str(source_label),
            "target_image": str(target_image),
            "target_label": str(target_label),
        })

        if index % 500 == 0:

            print(
                f"Processed "
                f"{index}/{len(source_images)}"
            )

    # ========================================================
    # MANIFEST
    # ========================================================

    with open(
        MANIFEST_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "source_image",
                "source_label",
                "target_image",
                "target_label",
            ]
        )

        writer.writeheader()
        writer.writerows(
            manifest_rows
        )

    # ========================================================
    # RESULT
    # ========================================================

    print()
    print("=" * 70)
    print("MERGE RESULT")
    print("=" * 70)

    print(
        f"Merged        : {merged}"
    )

    print(
        f"Skipped       : {skipped}"
    )

    print(
        f"Missing label : {missing_label}"
    )

    print(
        f"Renamed       : {renamed}"
    )

    print()
    print(
        f"Manifest:"
    )

    print(
        MANIFEST_FILE.resolve()
    )

    print()
    print(
        "Merge completed."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()