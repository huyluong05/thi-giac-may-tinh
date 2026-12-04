from pathlib import Path
import random
import cv2

DATASET_ROOT = Path("datasets/openimages_extra_yolo")
IMAGE_DIR = DATASET_ROOT / "images" / "train"
LABEL_DIR = DATASET_ROOT / "labels" / "train"

OUTPUT_DIR = Path("outputs/openimages_qa")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {
    3: "monitor",
    4: "keyboard",
    5: "mouse",
    6: "printer",
    7: "fan",
    9: "cabinet",
}

# Số ảnh kiểm tra cho mỗi class
SAMPLES_PER_CLASS = 10

random.seed(42)


def read_labels(label_path):
    objects = []

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) != 5:
                continue

            class_id = int(parts[0])
            x, y, w, h = map(float, parts[1:])

            objects.append(
                {
                    "class_id": class_id,
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                }
            )

    return objects


def draw_boxes(image, objects):
    height, width = image.shape[:2]

    for obj in objects:
        class_id = obj["class_id"]

        x = obj["x"]
        y = obj["y"]
        w = obj["w"]
        h = obj["h"]

        x1 = int((x - w / 2) * width)
        y1 = int((y - h / 2) * height)
        x2 = int((x + w / 2) * width)
        y2 = int((y + h / 2) * height)

        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))

        class_name = CLASS_NAMES.get(
            class_id,
            str(class_id)
        )

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            class_name,
            (x1, max(20, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

    return image


def main():

    print("=" * 65)
    print("OPEN IMAGES VISUAL QA")
    print("=" * 65)

    # class_id -> danh sách label chứa class đó
    class_files = {
        class_id: []
        for class_id in CLASS_NAMES
    }

    for label_path in LABEL_DIR.glob("*.txt"):

        objects = read_labels(label_path)

        present_classes = {
            obj["class_id"]
            for obj in objects
        }

        for class_id in present_classes:

            if class_id in class_files:
                class_files[class_id].append(
                    label_path
                )

    total_saved = 0

    for class_id, class_name in CLASS_NAMES.items():

        candidates = class_files[class_id]

        print()
        print(
            f"{class_id} {class_name}: "
            f"{len(candidates)} candidate images"
        )

        if not candidates:
            print("  -> Khong co du lieu, bo qua.")
            continue

        sample_count = min(
            SAMPLES_PER_CLASS,
            len(candidates)
        )

        selected = random.sample(
            candidates,
            sample_count
        )

        class_output = OUTPUT_DIR / class_name
        class_output.mkdir(
            parents=True,
            exist_ok=True
        )

        for index, label_path in enumerate(
            selected,
            start=1
        ):

            image_path = (
                IMAGE_DIR /
                f"{label_path.stem}.jpg"
            )

            if not image_path.exists():
                print(
                    f"  Missing: {image_path.name}"
                )
                continue

            image = cv2.imread(
                str(image_path)
            )

            if image is None:
                print(
                    f"  Cannot read: {image_path.name}"
                )
                continue

            objects = read_labels(
                label_path
            )

            image = draw_boxes(
                image,
                objects
            )

            output_path = (
                class_output /
                f"{index:02d}_{image_path.name}"
            )

            cv2.imwrite(
                str(output_path),
                image
            )

            total_saved += 1

        print(
            f"  -> Saved {sample_count} QA images"
        )

    print()
    print("=" * 65)
    print(f"TOTAL QA IMAGES: {total_saved}")
    print(f"OUTPUT: {OUTPUT_DIR.resolve()}")
    print("=" * 65)


if __name__ == "__main__":
    main()