from pathlib import Path
import shutil


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_ROOT = Path(r"D:\ewaste")

SOURCE_IMAGES = SOURCE_ROOT / "train" / "images"
SOURCE_LABELS = SOURCE_ROOT / "train" / "labels"

OUTPUT_IMAGES = (
    PROJECT_ROOT
    / "datasets"
    / "asset_inventory"
    / "images"
    / "train"
)

OUTPUT_LABELS = (
    PROJECT_ROOT
    / "datasets"
    / "asset_inventory"
    / "labels"
    / "train"
)


# ============================================================
# CLASS MAPPING
# ============================================================

# E-Waste -> Asset Inventory
#
# E-Waste:
# 19 = Desktop-PC
# 51 = Projector
#
# Project:
# 2 = computer
# 8 = projector

CLASS_MAPPING = {
    19: 2,
    51: 8,
}


def find_image(stem):
    """
    Tìm ảnh tương ứng với file label.
    """

    extensions = [
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
    ]

    for extension in extensions:

        image_path = SOURCE_IMAGES / f"{stem}{extension}"

        if image_path.exists():
            return image_path

    return None


def main():

    print("=" * 65)
    print("E-WASTE -> ASSET INVENTORY")
    print("=" * 65)

    print()
    print("Mapping:")
    print("19 Desktop-PC -> 2 computer")
    print("51 Projector  -> 8 projector")
    print()

    if not SOURCE_IMAGES.exists():
        raise FileNotFoundError(
            f"Không tìm thấy: {SOURCE_IMAGES}"
        )

    if not SOURCE_LABELS.exists():
        raise FileNotFoundError(
            f"Không tìm thấy: {SOURCE_LABELS}"
        )

    OUTPUT_IMAGES.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_LABELS.mkdir(
        parents=True,
        exist_ok=True
    )

    label_files = list(
        SOURCE_LABELS.glob("*.txt")
    )

    print(
        f"Tổng label train E-Waste: "
        f"{len(label_files)}"
    )

    print()

    exported_images = 0

    computer_objects = 0
    projector_objects = 0

    missing_images = 0
    invalid_lines = 0

    for index, label_path in enumerate(
        label_files,
        start=1
    ):

        new_lines = []

        with open(
            label_path,
            "r",
            encoding="utf-8"
        ) as f:

            for line in f:

                line = line.strip()

                if not line:
                    continue

                parts = line.split()

                if len(parts) < 5:
                    invalid_lines += 1
                    continue

                try:
                    old_class = int(
                        float(parts[0])
                    )
                except ValueError:
                    invalid_lines += 1
                    continue

                if old_class not in CLASS_MAPPING:
                    continue

                new_class = CLASS_MAPPING[
                    old_class
                ]

                # Giữ nguyên bounding box
                parts[0] = str(new_class)

                new_lines.append(
                    " ".join(parts)
                )

                if old_class == 19:
                    computer_objects += 1

                elif old_class == 51:
                    projector_objects += 1

        # Không có Desktop-PC hoặc Projector
        if not new_lines:
            continue

        image_path = find_image(
            label_path.stem
        )

        if image_path is None:

            missing_images += 1

            print(
                "Không tìm thấy ảnh:",
                label_path.stem
            )

            continue

        # Prefix để tránh trùng tên với
        # COCO/Open Images
        new_stem = (
            f"ewaste_{label_path.stem}"
        )

        destination_image = (
            OUTPUT_IMAGES
            / f"{new_stem}{image_path.suffix.lower()}"
        )

        destination_label = (
            OUTPUT_LABELS
            / f"{new_stem}.txt"
        )

        shutil.copy2(
            image_path,
            destination_image
        )

        with open(
            destination_label,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(
                "\n".join(new_lines)
            )

        exported_images += 1

        if index % 1000 == 0:

            print(
                f"Đã quét "
                f"{index}/{len(label_files)} labels..."
            )

    # ========================================================
    # RESULT
    # ========================================================

    print()
    print("=" * 65)
    print("HOÀN THÀNH E-WASTE")
    print("=" * 65)

    print(
        f"Ảnh export          : "
        f"{exported_images}"
    )

    print(
        f"Computer objects    : "
        f"{computer_objects}"
    )

    print(
        f"Projector objects   : "
        f"{projector_objects}"
    )

    print(
        f"Ảnh bị thiếu        : "
        f"{missing_images}"
    )

    print(
        f"Label line lỗi      : "
        f"{invalid_lines}"
    )

    print()
    print("Mapping cuối:")
    print("computer  -> class 2")
    print("projector -> class 8")


if __name__ == "__main__":
    main()