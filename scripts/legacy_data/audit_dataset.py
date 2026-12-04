from pathlib import Path
from collections import Counter, defaultdict


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = PROJECT_ROOT / "datasets" / "asset_inventory"

CLASS_NAMES = {
    0: "chair",
    1: "table",
    2: "computer",
    3: "monitor",
    4: "keyboard",
    5: "mouse",
    6: "printer",
    7: "fan",
    8: "projector",
    9: "cabinet",
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def get_images(folder):
    if not folder.exists():
        return []

    return [
        p for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ]


def audit_split(split):

    images_dir = DATASET_ROOT / "images" / split
    labels_dir = DATASET_ROOT / "labels" / split

    print()
    print("=" * 70)
    print(f"SPLIT: {split.upper()}")
    print("=" * 70)

    images = get_images(images_dir)

    labels = (
        list(labels_dir.glob("*.txt"))
        if labels_dir.exists()
        else []
    )

    print(f"Images : {len(images)}")
    print(f"Labels : {len(labels)}")

    image_stems = {
        p.stem for p in images
    }

    label_stems = {
        p.stem for p in labels
    }

    missing_labels = (
        image_stems - label_stems
    )

    missing_images = (
        label_stems - image_stems
    )

    print(
        f"Ảnh không có label : "
        f"{len(missing_labels)}"
    )

    print(
        f"Label không có ảnh : "
        f"{len(missing_images)}"
    )

    object_counter = Counter()
    image_counter = Counter()

    invalid_class = 0
    invalid_bbox = 0
    invalid_lines = 0
    empty_labels = 0

    examples_invalid = []

    for label_path in labels:

        classes_in_image = set()

        try:
            content = label_path.read_text(
                encoding="utf-8"
            ).strip()
        except Exception as e:

            invalid_lines += 1

            examples_invalid.append(
                f"{label_path.name}: {e}"
            )

            continue

        if not content:
            empty_labels += 1
            continue

        for line_number, line in enumerate(
            content.splitlines(),
            start=1
        ):

            parts = line.split()

            if len(parts) != 5:

                invalid_lines += 1

                if len(examples_invalid) < 10:
                    examples_invalid.append(
                        f"{label_path.name}:"
                        f"{line_number} -> {line}"
                    )

                continue

            try:

                class_id = int(
                    float(parts[0])
                )

                x = float(parts[1])
                y = float(parts[2])
                w = float(parts[3])
                h = float(parts[4])

            except ValueError:

                invalid_lines += 1

                if len(examples_invalid) < 10:
                    examples_invalid.append(
                        f"{label_path.name}:"
                        f"{line_number} -> {line}"
                    )

                continue

            # ----------------------------
            # CLASS CHECK
            # ----------------------------

            if class_id not in CLASS_NAMES:

                invalid_class += 1

                if len(examples_invalid) < 10:
                    examples_invalid.append(
                        f"{label_path.name}:"
                        f"{line_number} "
                        f"class={class_id}"
                    )

                continue

            # ----------------------------
            # YOLO BBOX CHECK
            # ----------------------------

            bbox_valid = (
                0 <= x <= 1
                and 0 <= y <= 1
                and 0 < w <= 1
                and 0 < h <= 1
                and x - w / 2 >= -0.001
                and y - h / 2 >= -0.001
                and x + w / 2 <= 1.001
                and y + h / 2 <= 1.001
            )

            if not bbox_valid:

                invalid_bbox += 1

                if len(examples_invalid) < 10:
                    examples_invalid.append(
                        f"{label_path.name}:"
                        f"{line_number} "
                        f"bbox={x,y,w,h}"
                    )

                continue

            object_counter[class_id] += 1
            classes_in_image.add(class_id)

        for class_id in classes_in_image:
            image_counter[class_id] += 1

    print()
    print("-" * 70)
    print("PHÂN BỐ CLASS")
    print("-" * 70)

    print(
        f"{'ID':<5}"
        f"{'Class':<15}"
        f"{'Objects':>12}"
        f"{'Images':>12}"
    )

    print("-" * 44)

    for class_id, class_name in CLASS_NAMES.items():

        print(
            f"{class_id:<5}"
            f"{class_name:<15}"
            f"{object_counter[class_id]:>12}"
            f"{image_counter[class_id]:>12}"
        )

    print()
    print("-" * 70)
    print("KIỂM TRA LABEL")
    print("-" * 70)

    print(
        f"Empty labels      : {empty_labels}"
    )

    print(
        f"Invalid lines     : {invalid_lines}"
    )

    print(
        f"Invalid class IDs : {invalid_class}"
    )

    print(
        f"Invalid bbox      : {invalid_bbox}"
    )

    if examples_invalid:

        print()
        print("Ví dụ lỗi:")

        for error in examples_invalid:
            print(" -", error)

    return {
        "images": len(images),
        "labels": len(labels),
        "objects": object_counter,
        "class_images": image_counter,
        "missing_labels": len(missing_labels),
        "missing_images": len(missing_images),
        "invalid_lines": invalid_lines,
        "invalid_class": invalid_class,
        "invalid_bbox": invalid_bbox,
        "empty_labels": empty_labels,
    }


def main():

    print()
    print("=" * 70)
    print("ASSET INVENTORY DATASET AUDIT")
    print("=" * 70)

    print()
    print("Dataset:")
    print(DATASET_ROOT)

    results = {}

    for split in [
        "train",
        "val",
        "test",
    ]:

        results[split] = audit_split(
            split
        )

    print()
    print("=" * 70)
    print("TỔNG OBJECT TOÀN DATASET")
    print("=" * 70)

    total_objects = Counter()
    total_images_by_class = Counter()

    for result in results.values():

        total_objects.update(
            result["objects"]
        )

        total_images_by_class.update(
            result["class_images"]
        )

    print(
        f"{'ID':<5}"
        f"{'Class':<15}"
        f"{'Objects':>12}"
        f"{'Images':>12}"
    )

    print("-" * 44)

    for class_id, class_name in CLASS_NAMES.items():

        print(
            f"{class_id:<5}"
            f"{class_name:<15}"
            f"{total_objects[class_id]:>12}"
            f"{total_images_by_class[class_id]:>12}"
        )

    print()
    print("=" * 70)

    if all(
        total_objects[class_id] > 0
        for class_id in CLASS_NAMES
    ):
        print(
            "OK: Dataset có đủ 10/10 class."
        )
    else:
        print(
            "WARNING: Có class chưa có object."
        )

    print("=" * 70)


if __name__ == "__main__":
    main()