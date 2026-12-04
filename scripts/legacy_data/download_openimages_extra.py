from pathlib import Path
import fiftyone as fo
import fiftyone.zoo as foz


# ============================================================
# CẤU HÌNH
# ============================================================

OUTPUT_ROOT = Path("datasets/openimages_extra")

CLASSES = {
    "monitor": {
        "openimages": ["Computer monitor"],
        "target_id": 3,
        "max_samples": 2000,
    },

    "keyboard": {
        "openimages": ["Computer keyboard"],
        "target_id": 4,
        "max_samples": 2000,
    },

    "mouse": {
        "openimages": ["Computer mouse"],
        "target_id": 5,
        "max_samples": 2000,
    },

    "printer": {
        "openimages": ["Printer"],
        "target_id": 6,
        "max_samples": 1500,
    },

    "fan": {
        "openimages": [
            "Mechanical fan",
            "Ceiling fan",
        ],
        "target_id": 7,
        "max_samples": 2000,
    },

    "cabinet": {
        "openimages": [
            "Filing cabinet",
            "Cabinetry",
        ],
        "target_id": 9,
        "max_samples": 2000,
    },
}


def download_class(
    class_name,
    config,
    split="train"
):

    oi_classes = config["openimages"]
    max_samples = config["max_samples"]

    dataset_name = (
        f"asset_extra_{class_name}_{split}"
    )

    print()
    print("=" * 70)
    print(f"CLASS       : {class_name}")
    print(f"OPEN IMAGES : {oi_classes}")
    print(f"SPLIT       : {split}")
    print(f"MAX SAMPLES : {max_samples}")
    print("=" * 70)

    # Nếu dataset cùng tên đã tồn tại trong FiftyOne
    # thì xóa dataset database cũ.
    # File đã tải trong cache Open Images không bị mất.
    if fo.dataset_exists(dataset_name):
        print(
            f"Xoa FiftyOne dataset cu: "
            f"{dataset_name}"
        )

        fo.delete_dataset(dataset_name)

    dataset = foz.load_zoo_dataset(
        "open-images-v7",

        split=split,

        label_types=[
            "detections"
        ],

        classes=oi_classes,

        max_samples=max_samples,

        only_matching=True,

        dataset_name=dataset_name,
    )

    print()
    print(
        f"Da tai {len(dataset)} anh "
        f"cho class {class_name}"
    )

    return dataset


def main():

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("DOWNLOAD OPEN IMAGES EXTRA DATASET")
    print("=" * 70)

    for class_name, config in CLASSES.items():

        try:

            download_class(
                class_name,
                config,
                split="train"
            )

        except Exception as error:

            print()
            print(
                f"[ERROR] {class_name}"
            )

            print(error)

            # Không dừng toàn bộ chương trình nếu
            # một class tải thất bại
            continue

    print()
    print("=" * 70)
    print("DOWNLOAD FINISHED")
    print("=" * 70)


if __name__ == "__main__":
    main()