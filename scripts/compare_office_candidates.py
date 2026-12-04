"""Compare real office predictions from the approved model and one completed student."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.continue_training import valid_name
from scripts.data.common import sha256
from scripts.data.workflow import read_json, write_json


def compare(run: str, output: Path) -> dict:
    """Keep settings/sources identical; predicted counts are not an accuracy benchmark."""
    import torch
    from asset_inventory import AssetDetector
    torch.set_num_threads(4)
    valid_name(run)
    plan = read_json(project_path("reports/" + run + "/plan.json"))
    delivery = read_json(project_path("reports/" + run + "/delivery_status.json"))
    if delivery["status"] != "completed" or any(s["status"] != "reviewed" for s in plan["stages"]):
        raise ValueError("Compare only a completed, reviewed student")
    candidates = [t for t in plan["stages"][-1]["trials"] if t["alpha"] == 1.]
    if len(candidates) != 1:
        raise ValueError("Expected exactly one raw student")
    trial = candidates[0]
    registry = read_json(project_path("models/registry.json"))
    main = project_path(registry["default_model"])
    student = Path(trial["checkpoint"])
    if sha256(main) != registry["sha256"] or sha256(student) != trial["sha256"]:
        raise ValueError("Checkpoint differs from its recorded evaluation")
    if registry["sha256"] == trial["sha256"]:
        raise ValueError("The student is already the serving model; choose a distinct diagnostic candidate")
    sources = [project_path("test_images/" + name) for name in ("phong_01.jpg", "phong_03.jpg")]
    source_hashes = {str(source): sha256(source) for source in sources}
    output.mkdir(parents=True, exist_ok=True)
    settings = {"confidence": .25, "imgsz": 640, "iou": .5, "detail": True, "device": "cpu", "quantize": 32}
    models = [("main", main, registry["sha256"]), ("student_unapproved", student, trial["sha256"])]
    results = []
    for role, weights, digest in models:
        detector = AssetDetector(weights, confidence=.25, device="cpu", imgsz=640)
        for source in sources:
            prediction = detector.detect(source, conf=.25, imgsz=640, iou=.5, detail=True, retain_raw=False)
            preview = output / f"{role}_{source.stem}.jpg"
            detector.save_result_image(source, preview, prediction)
            row = {"role": role, "weights_sha256": digest, "source": str(source),
                   "source_sha256": source_hashes[str(source)], "preview": str(preview), **prediction}
            results.append(row)
            print(role, source.name, prediction["counts"], flush=True)
        del detector
    if any(sha256(Path(source)) != digest for source, digest in source_hashes.items()):
        raise ValueError("Feedback photos changed during the comparison")
    if sha256(main) != registry["sha256"] or sha256(student) != trial["sha256"]:
        raise ValueError("Weights changed during the comparison")
    sheet = Image.new("RGB", (1600, 2*520), "#f3f5f0")
    draw = ImageDraw.Draw(sheet)
    for index, source in enumerate(sources):
        for column, (role, _, _) in enumerate(models):
            row = next(r for r in results if r["role"] == role and r["source"] == str(source))
            with Image.open(row["preview"]) as image:
                shown = ImageOps.contain(image.convert("RGB"), (780, 455))
            x, y = column*800, index*520
            sheet.paste(shown, (x+10, y+45))
            title = "APPROVED MAIN - currently in UI" if role == "main" else "STUDENT NOT SERVING IN UI - diagnostic only"
            draw.text((x+10, y+8), title, fill="black")
            draw.text((x+10, y+25), f"{source.name}: {row['total']} predictions (not verified true objects)", fill="black")
    sheet.save(output/"comparison.jpg", quality=94)
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "student_run": run,
              "settings": settings, "runtime_modified": False, "training_data_modified": False,
              "main_model_sha256": registry["sha256"], "student_sha256": trial["sha256"],
              "student_release_passed": all(trial.get(scope,{}).get("passed",False) for scope in ("fresh","standard","small_objects")),
              "accuracy_certified": False, "images": results}
    write_json(output/"results.json", report)
    lines = ["# So sánh dự đoán trên ảnh văn phòng", "",
             "Cột main là model đang phục vụ; student_unapproved chưa được duyệt. "
             "Giữ cùng ảnh, conf=0,25, imgsz=640, IoU=0,5, detail=true, CPU FP32. "
             "Số dưới đây là dự đoán, không phải số đối tượng đúng; không có AP50/precision mới từ ảnh demo.", "",
             "| Ảnh | Model | " + " | ".join(CLASS_NAMES.values()) + " |",
             "|---|---|" + "---:|"*10]
    for row in results:
        lines.append("| " + " | ".join([Path(row["source"]).name, row["role"], *[str(row["counts"][name]) for name in CLASS_NAMES.values()]]) + " |")
    lines += ["", "![So sánh](comparison.jpg)", "", "Student không được đưa vào giao diện chỉ dựa vào các ảnh này. "
              "Giữ các guard validation/precision/từng lớp/vật nhỏ và hồi quy; dữ liệu demo không đưa vào train.", ""]
    (output/"README.md").write_text("\n".join(lines), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="until_target_20261111_r001")
    parser.add_argument("--output", type=Path, default=Path("outputs/office_feedback_compare_20261111"))
    args = parser.parse_args()
    compare(args.run, project_path(args.output))
