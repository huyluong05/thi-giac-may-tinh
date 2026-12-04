"""Export real detections from the registered main model, with traceable image previews."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from asset_inventory.config import PROJECT_ROOT, project_path
from scripts.data.common import sha256


def export_results(output: Path, device: str = "cpu", confidence: float = .25,
                   imgsz: int = 640, detail: bool = True) -> dict:
    """Render the main model's boxes without padding or modifying the source photos."""
    from asset_inventory import AssetDetector, get_best_model_path

    weights = Path(get_best_model_path())
    registry_path = project_path("models/registry.json")
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    model_sha = sha256(weights)
    if registry["sha256"] != model_sha:
        raise ValueError("Main model does not match the model registry")
    sources = sorted(project_path("test_images").glob("phong_*.jpg"))
    if not sources:
        raise FileNotFoundError("No phong_*.jpg source photos in test_images")
    output.mkdir(parents=True, exist_ok=True)
    detector = AssetDetector(weights, confidence=confidence, imgsz=imgsz, device=device)
    rows = []
    for source in sources:
        original_sha = sha256(source)
        with Image.open(source) as image:
            width, height = image.size
        result = detector.detect(source, retain_raw=False,detail=detail)
        for detection in result["detections"]:
            box = detection["bbox"]
            if not (0 <= box["x1"] < box["x2"] <= width
                    and 0 <= box["y1"] < box["y2"] <= height):
                raise ValueError(f"Out-of-bounds detection: {source.name}")
        preview = output / f"{source.stem}_detected.jpg"
        detector.save_result_image(source, preview, result)
        with Image.open(preview) as rendered:
            if rendered.size != (width, height):
                raise ValueError("Preview dimensions differ from the original photo")
            rendered.verify()
        if sha256(source) != original_sha:
            raise ValueError("Source photo changed during inference")
        rows.append({"source": str(source), "source_sha256": original_sha,
                     "preview": str(preview), "preview_sha256": sha256(preview),
                     "width": width, "height": height, **result})
        print(f"{preview.name}: {result['total']} detections", flush=True)
    if sha256(weights) != model_sha:
        raise ValueError("Main model changed during export; run again")

    sheet = Image.new("RGB", (1200, ((len(rows) + 1) // 2) * 480), "#f2f4f7")
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(rows):
        x, y = index % 2 * 600, index // 2 * 480
        with Image.open(row["preview"]) as rendered:
            tile = ImageOps.contain(rendered.convert("RGB"), (588, 438))
            sheet.paste(tile, (x + (600 - tile.width) // 2, y + 32 + (438 - tile.height) // 2))
        draw.text((x + 12, y + 10), f"{Path(row['source']).name} | {row['total']} detections", fill="black")
    sheet_path = output / "overview.jpg"
    sheet.save(sheet_path, quality=94)
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
              "weights": str(weights), "weights_sha256": model_sha,
              "registered_main_model": True, "confidence_threshold": confidence,
              "imgsz": imgsz, "iou": .5, "detail": detail, "device": device,
              "photos": len(rows), "distinct_source_hashes": len({r["source_sha256"] for r in rows}),
              "overview": str(sheet_path), "images": rows,
              "note": "Illustrative predictions, not an accuracy benchmark. Displayed percentages are prediction confidence, not per-class AP50."}
    (output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# Ảnh kết quả nhận diện\n\n"
        f"Model chính: `models/best_asset_model.pt` — SHA256 `{model_sha}`.\n\n"
        "Ảnh `*_detected.jpg` có kích thước như ảnh gốc, vẽ đúng box trong `results.json`, không thêm padding. "
        "`overview.jpg` chỉ thu nhỏ để xem tổng quan. Ảnh gốc giữ nguyên.\n\n"
        f"Thiết lập: conf={confidence}, imgsz={imgsz}, IoU=0.5, FP32, detail={detail}.\n\n"
        "Phần trăm trên box là confidence của dự đoán, không phải độ chính xác AP50 của lớp. "
        "Các ảnh này dùng để xem kết quả; không dùng để kết luận đã đạt 98%.\n\n"
        "Chạy lại sau khi phát hành model mới:\n\n"
        "```powershell\n.\\.venv\\Scripts\\python.exe -m scripts.export_detection_results\n```\n",
        encoding="utf-8")
    print(f"Verified {len(rows)} previews; model SHA256 {model_sha}", flush=True)
    return report


def main() -> None:
    """Export annotated photos and JSON from the current main model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs/training_results_20261107")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--detail",action=argparse.BooleanOptionalAction,default=True)
    args = parser.parse_args()
    export_results(args.output.resolve(), args.device, args.confidence, args.imgsz,args.detail)


if __name__ == "__main__":
    main()
