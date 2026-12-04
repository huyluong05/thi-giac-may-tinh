from collections import Counter
from pathlib import Path
from ultralytics import YOLO

ROOT = Path.cwd()
SOURCE = ROOT / "real_world_eval" / "images"

MODELS = {
    "baseline": ROOT / "runs/detect/runs/asset_inventory/yolo11n_baseline/weights/best.pt",
    "finetune02": ROOT / "runs/detect/runs/asset_inventory/yolo11n_finetune_02/weights/best.pt",
    "finetune03": ROOT / "runs/detect/runs/asset_inventory/yolo11n_finetune_03_balanced/weights/best.pt",
}

CLASSES = [
    "chair", "table", "computer", "monitor", "keyboard",
    "mouse", "printer", "fan", "projector", "cabinet"
]
THRESHOLDS = [0.25, 0.15, 0.05]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

if not SOURCE.is_dir():
    raise SystemExit(f"Khong tim thay thu muc anh: {SOURCE}")

images = [
    p for p in SOURCE.iterdir()
    if p.is_file() and p.suffix.lower() in IMAGE_EXTS
]
if not images:
    raise SystemExit(f"Chua co anh trong: {SOURCE}")

out_root = ROOT / "runs" / "threshold_diagnostic"
out_root.mkdir(parents=True, exist_ok=True)

for model_name, weight in MODELS.items():
    if not weight.is_file():
        print(f"Bỏ qua {model_name}: không tìm thấy mô hình {weight}")
        continue

    print("\n" + "=" * 65)
    print("MO HINH:", model_name)
    model = YOLO(str(weight))

    for conf in THRESHOLDS:
        tag = f"{model_name}_conf_{str(conf).replace('.', '_')}"
        counts = Counter()
        report = []

        results = model.predict(
            source=str(SOURCE),
            imgsz=960,
            conf=conf,
            iou=0.6,
            device=0,
            save=True,
            save_txt=True,
            save_conf=True,
            project=str(out_root),
            name=tag,
            exist_ok=True,
            verbose=False,
        )

        for result in results:
            filename = Path(result.path).name
            detected = []

            if result.boxes is not None:
                for box in result.boxes:
                    cls_id = int(box.cls.item())
                    score = float(box.conf.item())
                    if 0 <= cls_id < len(CLASSES):
                        class_name = CLASSES[cls_id]
                        counts[class_name] += 1
                        detected.append(f"{class_name}({score:.2f})")

            report.append(
                f"{filename}: " + (
                    ", ".join(detected) if detected else "KHONG PHAT HIEN"
                )
            )

        report_path = out_root / f"{tag}_summary.txt"
        report_path.write_text(
            "\n".join(report) + "\n",
            encoding="utf-8"
        )

        print(f"\nConfidence = {conf:.2f}")
        print("Tong so box:", sum(counts.values()))
        for name in CLASSES:
            print(f"  {name:<10}: {counts[name]}")
        print("Bao cao:", report_path)

print("\nHoan tat. Ket qua nam trong:", out_root)
