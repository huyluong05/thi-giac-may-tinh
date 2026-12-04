from pathlib import Path
import shutil
from collections import Counter

# ============================================================
# CẤU HÌNH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

COCO_ROOT = PROJECT_ROOT / "datasets" / "coco"
OUTPUT_ROOT = PROJECT_ROOT / "datasets" / "asset_inventory"

# COCO YOLO class ID -> class ID của project
#
# COCO:
# 56 = chair
# 60 = dining table
# 64 = mouse
# 66 = keyboard
#
# Project:
# 0 = chair
# 1 = table
# 4 = keyboard
# 5 = mouse

CLASS_MAPPING = {
    56: 0,   # chair -> chair
    60: 1,   # dining table -> table
    66: 4,   # keyboard -> keyboard
    64: 5,   # mouse -> mouse
}

CLASS_NAMES = {
    0: "chair",
    1: "table",
    4: "keyboard",
    5: "mouse",
}


# ============================================================
# XỬ LÝ MỘT SPLIT
# ============================================================

def process_split(coco_split, output_split):
    image_dir = COCO_ROOT / "images" / coco_split
    label_dir = COCO_ROOT / "labels" / coco_split

    output_image_dir = OUTPUT_ROOT / "images" / output_split
    output_label_dir = OUTPUT_ROOT / "labels" / output_split

    output_image_dir.mkdir(parents=True, exist_ok=True)
    output_label_dir.mkdir(parents=True, exist_ok=True)

    if not image_dir.exists():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục ảnh COCO:\n{image_dir}"
        )

    if not label_dir.exists():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục label COCO:\n{label_dir}"
        )

    label_files = list(label_dir.glob("*.txt"))

    print()
    print("=" * 60)
    print(f"Đang xử lý: {coco_split}")
    print(f"Ảnh nguồn : {image_dir}")
    print(f"Label nguồn: {label_dir}")
    print(f"Số label  : {len(label_files)}")
    print("=" * 60)

    selected_images = 0
    object_counter = Counter()

    for index, label_path in enumerate(label_files, start=1):

        converted_labels = []

        with open(label_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()

            if len(parts) < 5:
                continue

            try:
                coco_class_id = int(float(parts[0]))
            except ValueError:
                continue

            # Chỉ giữ những class chúng ta cần
            if coco_class_id not in CLASS_MAPPING:
                continue

            new_class_id = CLASS_MAPPING[coco_class_id]

            # Giữ nguyên tọa độ YOLO
            new_line = " ".join(
                [str(new_class_id)] + parts[1:]
            )

            converted_labels.append(new_line)
            object_counter[new_class_id] += 1

        # Nếu ảnh không chứa class cần thiết -> bỏ
        if not converted_labels:
            continue

        image_path = image_dir / f"{label_path.stem}.jpg"

        if not image_path.exists():
            print(f"[WARNING] Không tìm thấy ảnh: {image_path}")
            continue

        # Thêm prefix để sau này gộp nhiều dataset không trùng filename
        new_stem = f"coco_{label_path.stem}"

        output_image_path = (
            output_image_dir / f"{new_stem}.jpg"
        )

        output_label_path = (
            output_label_dir / f"{new_stem}.txt"
        )

        shutil.copy2(image_path, output_image_path)

        with open(output_label_path, "w", encoding="utf-8") as f:
            f.write("\n".join(converted_labels))

        selected_images += 1

        if index % 5000 == 0:
            print(
                f"Đã kiểm tra {index}/{len(label_files)} label..."
            )

    print()
    print(f"Hoàn thành {coco_split}")
    print(f"Ảnh được lấy: {selected_images}")

    for class_id in sorted(CLASS_NAMES):
        print(
            f"{CLASS_NAMES[class_id]:10s}: "
            f"{object_counter[class_id]} objects"
        )

    return selected_images, object_counter


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("PREPARE COCO FOR ASSET INVENTORY")
    print("=" * 60)

    total_counter = Counter()

    # COCO train -> project train
    _, train_counter = process_split(
        "train2017",
        "train"
    )

    total_counter.update(train_counter)

    # COCO val -> project val
    _, val_counter = process_split(
        "val2017",
        "val"
    )

    total_counter.update(val_counter)

    print()
    print("=" * 60)
    print("TỔNG KẾT")
    print("=" * 60)

    for class_id in sorted(CLASS_NAMES):
        print(
            f"{class_id}: "
            f"{CLASS_NAMES[class_id]:10s} "
            f"{total_counter[class_id]} objects"
        )

    print()
    print("Dataset được lưu tại:")
    print(OUTPUT_ROOT)

    print()
    print("COCO preparation completed!")


if __name__ == "__main__":
    main()