"""Flag historical training annotations for human review without changing the labels."""

from collections import Counter, defaultdict
from hashlib import sha256 as digest

from PIL import Image

from asset_inventory import AssetDetector
from asset_inventory.config import CLASS_NAMES, PROJECT_ROOT
from asset_inventory.learning.continual_store import read, write
from asset_inventory.learning.dataset_audit import labels
from asset_inventory.learning.dataset_io import sha256
from asset_inventory.learning.dataset_sources import history
from asset_inventory.server.services.annotation_quality import REVIEW_CONFIDENCE, REVIEW_IOU, review_diagnostics


def review_markdown(report: dict) -> str:
    """Provide original-image and label links for every flagged row."""
    lines=["# Ảnh train lịch sử cần rà soát", "",
           f"Đã kiểm tra {len(report['inspected'])} ảnh, đưa {len(report['queue'])} ảnh vào hàng rà soát. "
           "Chênh lệch giữa dự đoán và nhãn cần người kiểm tra ảnh trước khi kết luận. "
           "Dự đoán nằm ngoài phạm vi gán nhãn của nguồn được loại khỏi phép đối chiếu.", "",
           "| Lớp lấy mẫu | Ảnh | Nhãn | FP so với nhãn hiện có | FN so với nhãn hiện có |",
           "|---|---|---|---:|---:|"]
    for row in report["queue"]:
        totals=row["counts"]
        lines.append(f"| {row['focus_class']} | [Mở ảnh](<../../../{row['image']}>) | "
                     f"[Mở nhãn](<../../../{row['label']}>) | {totals['false_positive']} | {totals['false_negative']} |")
    return "\n".join(lines)+"\n"


def source_identity(row) -> str:
    """Use the recorded historical source key, with the image digest as a fallback."""
    return row.links[0] if row.links else row.image_sha256 or row.id


def main() -> None:
    root = PROJECT_ROOT
    weights = root / "models/best_asset_model.pt"
    registry = read(root / "models/registry.json")
    model_id = sha256(weights)
    benchmark = read(root / "reports/continual_learning/round_001/m0_historical_regression.json")
    if model_id != registry["sha256"] or model_id != benchmark["weights_sha256"]:
        raise ValueError("Historical review requires matching checkpoint, registry and metrics")
    classes = sorted(CLASS_NAMES, key=lambda cid: benchmark["per_class"][CLASS_NAMES[cid]]["map50"])[:6]
    manifest, historical = history(root, "main-v4")
    protected = {source_identity(row) for row in historical if row.split != "train"}
    protected_hashes = {row.image_sha256 for row in historical if row.split != "train"} - {None}
    pool = sorted((row for row in historical if row.split=="train" and row.derived is not True
                   and source_identity(row) not in protected and row.image_sha256 not in protected_hashes),
                  key=lambda row:digest(f"42:{row.id}".encode()).digest())
    sampling = []
    used_sources = set()
    for cid in classes:
        selected = 0
        for row in pool:
            source = source_identity(row)
            if cid in row.classes and source not in used_sources:
                sampling.append((cid, row))
                used_sources.add(source)
                selected += 1
                if selected == 6:
                    break

    detector = AssetDetector(weights, device="cpu", imgsz=640)
    if detector.model.names != CLASS_NAMES:
        raise ValueError("Historical review class mapping differs from the main model")
    inspected, queue, unavailable = [], [], []
    totals, cohorts = Counter(), defaultdict(Counter)
    for cid, row in sampling:
        try:
            with Image.open(row.image) as image:
                width, height = image.size
            truth = [{"class_id":class_id,"bbox":{"x1":(x-w/2)*width,"x2":(x+w/2)*width,
                      "y1":(y-h/2)*height,"y2":(y+h/2)*height}}
                     for class_id,x,y,w,h in labels(row.label.read_bytes())]
            predictions = detector.detect(row.image, conf=REVIEW_CONFIDENCE, retain_raw=False)["detections"]
        except (OSError, ValueError) as error:
            unavailable.append({"sample_id":row.id,"reason":type(error).__name__})
            continue
        observed = [box for box in predictions if row.coverage[box["class_id"]]]
        diagnostic = review_diagnostics(observed, truth, width, height)
        details = {"sample_id":row.id,"focus_class":CLASS_NAMES[cid],"source":source_identity(row),
                   "image":row.image.relative_to(root).as_posix(),"label":row.label.relative_to(root).as_posix(),
                   "counts":diagnostic["counts"],"ignored_predictions_outside_annotation_scope":len(predictions)-len(observed)}
        inspected.append(details)
        totals.update(diagnostic["counts"])
        for key, values in diagnostic["cohorts"].items():
            cohorts[key].update(values)
        if diagnostic["counts"]["false_positive"] or diagnostic["counts"]["false_negative"]:
            queue.append({**details,"original_labels":truth,"predictions_in_label_scope":observed,"status":"NEEDS_HUMAN_REVIEW"})
    if sha256(weights) != model_id:
        raise ValueError("The serving checkpoint changed while producing review evidence")
    queue.sort(key=lambda item:-(item["counts"]["false_positive"]+item["counts"]["false_negative"]))
    output = root / "reports/continual_learning/phase_08/historical_review_queue.json"
    report={"scope":"deterministic_historical_train_triage_not_benchmark", "model_id":model_id,
                   "manifest_sha256":manifest,"seed":42,"confidence":REVIEW_CONFIDENCE,"iou":REVIEW_IOU,
                   "classes":[CLASS_NAMES[cid] for cid in classes],"inspected":inspected,"queue":queue,
                   "cohorts":dict(cohorts),"unavailable":unavailable,"totals":dict(totals),"labels_changed":0}
    write(output,report)
    output.with_suffix(".md").write_text(review_markdown(report),encoding="utf-8")
    print(f"Inspected {len(inspected)} historical training images, queued {len(queue)} for review: {output}")


if __name__ == "__main__":
    main()
