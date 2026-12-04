"""Generate separate YOLO proposals for missing labels in the merged dataset review queue."""
from __future__ import annotations

from pathlib import Path
from collections import Counter

from PIL import Image, ImageOps

from asset_inventory.config import CLASS_NAMES, project_path
from asset_inventory.runtime.models import get_best_model_path
from scripts.data.audit_lan1 import digest, io_path
from scripts.data.common import parse_labels
from scripts.data.merge_asset_sources import OUTPUT, REPORT, write_csv
from scripts.data.workflow import read_json, write_json


CONFIDENCE = .8


def propose() -> None:
    """Write predictions for review only, preserving original files and clean splits."""
    import torch
    from ultralytics import YOLO

    report = project_path(REPORT)
    root = project_path(OUTPUT)/"review"/"proposed_labels"
    if root.exists():
        raise FileExistsError(root)
    rows = read_json(report/"review_records.json")["records"]
    already_labeled = {row["image_sha256"] for row in read_json(root.parent.parent/"provenance.json")["records"]}
    pending = {}
    for row in rows:
        if (row["status"] in {"missing_label", "empty_label"} and row["source"] in {"data_lan1", "data_lan2"}
                and row["image_sha256"] not in already_labeled):
            pending.setdefault(row["image_sha256"], row)
    weights = Path(get_best_model_path())
    model = YOLO(str(weights))
    if model.names != CLASS_NAMES:
        raise ValueError("Model class order does not match the dataset")
    completed = []
    counts = Counter()
    queue = list(pending.values())
    (root/"images").mkdir(parents=True)
    (root/"labels").mkdir()
    for start in range(0, len(queue), 4):
        batch = queue[start:start+4]
        photos = []
        for row in batch:
            with Image.open(io_path(Path(row["source_image"]))) as photo:
                photos.append(ImageOps.exif_transpose(photo).convert("RGB"))
        results = model.predict(photos, conf=CONFIDENCE, imgsz=640, device=0 if torch.cuda.is_available() else "cpu",
                                verbose=False, max_det=100)
        for row, photo, result in zip(batch, photos, results, strict=True):
            boxes = []
            for box in result.boxes:
                cid = int(box.cls.item())
                if cid in row["allowed_classes"]:
                    boxes.append((cid, box.xywhn[0].cpu().tolist(), box.conf.item()))
            status = "proposal_needs_review" if boxes else "no_confident_target_proposal"
            counts[status] += 1
            item = {**row, "proposal_status": status, "detections": boxes}
            if boxes:
                identifier = row["image_sha256"][:24]
                photo.save(root/"images"/(identifier+".jpg"), quality=95)
                content = "".join(f"{cid} "+" ".join(f"{value:.8f}" for value in box)+"\n" for cid, box, _ in boxes)
                parse_labels(content)
                proposal = root/"labels"/(identifier+".txt")
                proposal.write_text(content, encoding="utf-8")
                item["proposal_label"] = str(proposal)
            completed.append(item)
    write_csv(root/"review.csv", completed, ("source", "source_image", "source_label", "status", "proposal_status", "proposal_label"))
    write_json(root/"review.json", {"model_sha256": digest(weights), "confidence_floor": CONFIDENCE, "counts": dict(counts),
                                  "included_in_train_val_test": False, "records": completed})
    print(dict(counts), flush=True)


if __name__ == "__main__":
    propose()
