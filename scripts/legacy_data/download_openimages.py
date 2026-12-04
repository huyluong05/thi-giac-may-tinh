from pathlib import Path
import shutil

import fiftyone.zoo as foz


# ============================================================
# CẤU HÌNH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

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

OPEN_IMAGES_CLASS = "Computer monitor"

# Class của project:
# 0 chair
# 1 table
# 2 computer
# 3 monitor
# 4 keyboard
# 5 mouse
# 6 printer
# 7 fan
# 8 projector
# 9 cabinet

TARGET_CLASS_ID = 3


def main():

    print("=" * 60)
    print("LOAD OPEN IMAGES V7 - COMPUTER MONITOR")
    print("=" * 60)

    OUTPUT_IMAGES.mkdir(parents=True, exist_ok=True)
    OUTPUT_LABELS.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # LOAD LẠI OPEN IMAGES
    # --------------------------------------------------------

    print("Đang load dữ liệu Open Images đã tải...")

    dataset = foz.load_zoo_dataset(
        "open-images-v7",
        split="train",
        label_types=["detections"],
        classes=[OPEN_IMAGES_CLASS],
        max_samples=1000,
        dataset_name="asset_monitor_export",
        drop_existing_dataset=True,
    )

    print()
    print("Dataset load thành công!")
    print("Số ảnh:", len(dataset))
    print()

    exported_images = 0
    exported_objects = 0

    # --------------------------------------------------------
    # EXPORT
    # --------------------------------------------------------

    for index, sample in enumerate(dataset, start=1):

        if sample.ground_truth is None:
            continue

        yolo_lines = []

        for detection in sample.ground_truth.detections:

            if detection.label != OPEN_IMAGES_CLASS:
                continue

            x, y, width, height = detection.bounding_box

            center_x = x + width / 2
            center_y = y + height / 2

            yolo_lines.append(
                f"{TARGET_CLASS_ID} "
                f"{center_x:.6f} "
                f"{center_y:.6f} "
                f"{width:.6f} "
                f"{height:.6f}"
            )

        if not yolo_lines:
            continue

        source_image = Path(sample.filepath)

        new_stem = f"oi_monitor_{source_image.stem}"

        destination_image = (
            OUTPUT_IMAGES
            / f"{new_stem}{source_image.suffix.lower()}"
        )

        destination_label = (
            OUTPUT_LABELS
            / f"{new_stem}.txt"
        )

        shutil.copy2(
            source_image,
            destination_image
        )

        with open(
            destination_label,
            "w",
            encoding="utf-8"
        ) as f:
            f.write("\n".join(yolo_lines))

        exported_images += 1
        exported_objects += len(yolo_lines)

        if index % 100 == 0:
            print(
                f"Đã xử lý {index}/{len(dataset)} ảnh..."
            )

    # --------------------------------------------------------
    # KẾT QUẢ
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("HOÀN THÀNH EXPORT MONITOR")
    print("=" * 60)

    print(f"Ảnh export       : {exported_images}")
    print(f"Monitor objects  : {exported_objects}")

    print()
    print("Images:")
    print(OUTPUT_IMAGES)

    print()
    print("Labels:")
    print(OUTPUT_LABELS)


if __name__ == "__main__":
    main()