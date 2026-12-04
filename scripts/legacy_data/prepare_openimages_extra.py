from pathlib import Path
import csv
import hashlib
import shutil
from collections import Counter, defaultdict


# ============================================================
# PATH
# ============================================================

OI_ROOT = Path(
    r"C:\Users\huylu\fiftyone\open-images-v7\train"
)

IMAGE_DIR = OI_ROOT / "data"
DETECTION_FILE = OI_ROOT / "labels" / "detections.csv"
CLASSES_FILE = OI_ROOT / "metadata" / "classes.csv"

OUTPUT_ROOT = Path(
    r"datasets\openimages_extra_yolo"
)

OUTPUT_IMAGES = OUTPUT_ROOT / "images" / "train"
OUTPUT_LABELS = OUTPUT_ROOT / "labels" / "train"

# Dataset hiện tại dùng để kiểm tra duplicate
CURRENT_IMAGES = Path(
    r"datasets\asset_inventory\images\train"
)


# ============================================================
# MAPPING OPEN IMAGES -> PROJECT
# ============================================================

TARGET_CLASSES = {
    "Computer monitor": 3,
    "Computer keyboard": 4,
    "Computer mouse": 5,
    "Printer": 6,
    "Mechanical fan": 7,
    "Ceiling fan": 7,
    "Filing cabinet": 9,
    "Cabinetry": 9,
}

PROJECT_NAMES = {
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


def load_class_mapping():

    label_to_name = {}

    with open(
        CLASSES_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        reader = csv.reader(file)

        for row in reader:

            if len(row) < 2:
                continue

            label_id = row[0].strip()
            class_name = row[1].strip()

            label_to_name[label_id] = class_name

    return label_to_name


def file_hash(path):

    hasher = hashlib.md5()

    with open(path, "rb") as file:

        while True:

            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            hasher.update(chunk)

    return hasher.hexdigest()


def build_existing_hashes():

    print()
    print("Dang kiem tra dataset hien tai...")

    hashes = set()

    if not CURRENT_IMAGES.exists():

        print(
            "Khong tim thay dataset hien tai, "
            "bo qua duplicate check."
        )

        return hashes

    image_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp"
    }

    files = [
        p
        for p in CURRENT_IMAGES.iterdir()
        if p.suffix.lower() in image_extensions
    ]

    print(
        f"Tim thay {len(files)} anh "
        f"trong dataset hien tai."
    )

    for index, path in enumerate(files, start=1):

        try:
            hashes.add(
                file_hash(path)
            )
        except Exception:
            continue

        if index % 2000 == 0:
            print(
                f"  Da hash {index}/{len(files)} anh"
            )

    return hashes


def main():

    print("=" * 70)
    print("PREPARE OPEN IMAGES EXTRA DATASET")
    print("=" * 70)

    # --------------------------------------------------------
    # Kiểm tra file đầu vào
    # --------------------------------------------------------

    required = [
        IMAGE_DIR,
        DETECTION_FILE,
        CLASSES_FILE
    ]

    for path in required:

        if not path.exists():

            raise FileNotFoundError(
                f"Khong tim thay: {path}"
            )

    OUTPUT_IMAGES.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_LABELS.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Đọc mapping Open Images
    # --------------------------------------------------------

    label_to_name = load_class_mapping()

    target_label_ids = {}

    print()
    print("OPEN IMAGES CLASS MAPPING")
    print("-" * 70)

    for label_id, class_name in label_to_name.items():

        if class_name in TARGET_CLASSES:

            target_id = TARGET_CLASSES[
                class_name
            ]

            target_label_ids[
                label_id
            ] = target_id

            print(
                f"{class_name:<20} "
                f"{label_id:<15} "
                f"-> {target_id} "
                f"({PROJECT_NAMES[target_id]})"
            )

    print("-" * 70)

    # Kiểm tra có tìm đủ mapping hay không
    found_names = {
        label_to_name[label_id]
        for label_id in target_label_ids
    }

    missing = (
        set(TARGET_CLASSES.keys())
        - found_names
    )

    if missing:

        print()
        print(
            "WARNING: Khong tim thay class:"
        )

        for name in sorted(missing):
            print(f"  - {name}")

    # --------------------------------------------------------
    # Hash dataset hiện tại
    # --------------------------------------------------------

    existing_hashes = (
        build_existing_hashes()
    )

    # --------------------------------------------------------
    # Đọc detections
    # --------------------------------------------------------

    print()
    print("Dang doc detections.csv...")

    image_annotations = defaultdict(list)

    raw_objects = Counter()

    invalid_bbox = 0
    ignored_group = 0

    with open(
        DETECTION_FILE,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            label_name = (
                row["LabelName"].strip()
            )

            if label_name not in target_label_ids:
                continue

            # GroupOf thường là một box chứa
            # cả nhóm đối tượng, không phù hợp
            # với inventory từng tài sản.
            if row.get(
                "IsGroupOf",
                "0"
            ).strip() == "1":

                ignored_group += 1
                continue

            try:

                xmin = float(row["XMin"])
                xmax = float(row["XMax"])
                ymin = float(row["YMin"])
                ymax = float(row["YMax"])

            except (ValueError, KeyError):

                invalid_bbox += 1
                continue

            # Kiểm tra bbox
            if not (
                0 <= xmin < xmax <= 1
                and
                0 <= ymin < ymax <= 1
            ):

                invalid_bbox += 1
                continue

            # Open Images -> YOLO
            x_center = (
                xmin + xmax
            ) / 2.0

            y_center = (
                ymin + ymax
            ) / 2.0

            width = xmax - xmin
            height = ymax - ymin

            target_id = (
                target_label_ids[
                    label_name
                ]
            )

            image_id = (
                row["ImageID"].strip()
            )

            image_annotations[
                image_id
            ].append(
                (
                    target_id,
                    x_center,
                    y_center,
                    width,
                    height,
                )
            )

            raw_objects[target_id] += 1

    print(
        f"Anh co annotation muc tieu: "
        f"{len(image_annotations)}"
    )

    # --------------------------------------------------------
    # Export
    # --------------------------------------------------------

    print()
    print("Dang export YOLO staging dataset...")

    exported_images = 0
    exported_objects = Counter()

    missing_images = 0
    duplicate_images = 0

    new_hashes = set()

    for index, (
        image_id,
        annotations
    ) in enumerate(
        image_annotations.items(),
        start=1
    ):

        # FiftyOne Open Images hiện đang dùng jpg
        image_path = (
            IMAGE_DIR
            / f"{image_id}.jpg"
        )

        if not image_path.exists():

            missing_images += 1
            continue

        try:
            digest = file_hash(
                image_path
            )
        except Exception:
            continue

        # Trùng dataset hiện tại
        if digest in existing_hashes:

            duplicate_images += 1
            continue

        # Trùng ngay trong dữ liệu mới
        if digest in new_hashes:

            duplicate_images += 1
            continue

        new_hashes.add(digest)

        output_image = (
            OUTPUT_IMAGES
            / image_path.name
        )

        output_label = (
            OUTPUT_LABELS
            / f"{image_id}.txt"
        )

        shutil.copy2(
            image_path,
            output_image
        )

        with open(
            output_label,
            "w",
            encoding="utf-8"
        ) as file:

            for (
                class_id,
                x,
                y,
                w,
                h
            ) in annotations:

                file.write(
                    f"{class_id} "
                    f"{x:.6f} "
                    f"{y:.6f} "
                    f"{w:.6f} "
                    f"{h:.6f}\n"
                )

                exported_objects[
                    class_id
                ] += 1

        exported_images += 1

        if index % 1000 == 0:

            print(
                f"  Xu ly "
                f"{index}/"
                f"{len(image_annotations)}"
            )

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("KET QUA")
    print("=" * 70)

    print(
        f"Images exported : "
        f"{exported_images}"
    )

    print(
        f"Duplicate       : "
        f"{duplicate_images}"
    )

    print(
        f"Missing images  : "
        f"{missing_images}"
    )

    print(
        f"Invalid bbox     : "
        f"{invalid_bbox}"
    )

    print(
        f"Ignored GroupOf : "
        f"{ignored_group}"
    )

    print()
    print("OBJECTS EXPORTED")
    print("-" * 70)

    for class_id in range(10):

        count = exported_objects[
            class_id
        ]

        print(
            f"{class_id} "
            f"{PROJECT_NAMES[class_id]:<12} "
            f"{count}"
        )

    print("-" * 70)

    print()
    print(
        "Staging dataset:"
    )

    print(
        OUTPUT_ROOT.resolve()
    )

    print()
    print(
        "CHUA merge vao asset_inventory."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()