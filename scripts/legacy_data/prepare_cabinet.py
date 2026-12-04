from pathlib import Path
import shutil
import fiftyone.zoo as foz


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


# ============================================================
# OPEN IMAGES -> PROJECT TAXONOMY
# ============================================================

# Chỉ lấy các loại tủ phù hợp với bài toán kiểm kê tài sản
OPEN_IMAGES_CLASSES = [
    "Filing cabinet",
    "Cabinetry",
]

# Project:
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

TARGET_CLASS_ID = 9

MAX_SAMPLES = 1500


def main():

    print("=" * 60)
    print("OPEN IMAGES V7 -> CABINET")
    print("=" * 60)

    OUTPUT_IMAGES.mkdir(parents=True, exist_ok=True)
    OUTPUT_LABELS.mkdir(parents=True, exist_ok=True)

    print("Open Images classes:")

    for name in OPEN_IMAGES_CLASSES:
        print(" -", name)

    print()
    print("Project class: 9 = cabinet")
    print()

    # ========================================================
    # LOAD DATASET
    # ========================================================

    dataset = foz.load_zoo_dataset(
        "open-images-v7",
        split="train",
        label_types=["detections"],
        classes=OPEN_IMAGES_CLASSES,
        max_samples=MAX_SAMPLES,
        dataset_name="asset_cabinet_export",
        drop_existing_dataset=True,
    )

    print()
    print("Số ảnh được load:", len(dataset))
    print()

    exported_images = 0
    exported_objects = 0

    class_counter = {
        "Filing cabinet": 0,
        "Cabinetry": 0,
    }

    # ========================================================
    # CONVERT -> YOLO
    # ========================================================

    for index, sample in enumerate(dataset, start=1):

        if sample.ground_truth is None:
            continue

        yolo_lines = []

        for detection in sample.ground_truth.detections:

            if detection.label not in OPEN_IMAGES_CLASSES:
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

            class_counter[detection.label] += 1
            exported_objects += 1

        if not yolo_lines:
            continue

        source_image = Path(sample.filepath)

        new_stem = f"oi_cabinet_{source_image.stem}"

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

        if index % 100 == 0:
            print(
                f"Đã xử lý {index}/{len(dataset)} ảnh..."
            )

    # ========================================================
    # RESULT
    # ========================================================

    print()
    print("=" * 60)
    print("HOÀN THÀNH CABINET")
    print("=" * 60)

    print(f"Ảnh export          : {exported_images}")
    print(f"Cabinet objects     : {exported_objects}")

    print()
    print("Chi tiết:")

    print(
        f"Filing cabinet      : "
        f"{class_counter['Filing cabinet']}"
    )

    print(
        f"Cabinetry           : "
        f"{class_counter['Cabinetry']}"
    )

    print()
    print("Project class ID    : 9")


if __name__ == "__main__":
    main()