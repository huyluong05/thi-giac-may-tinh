import hashlib
import json
import os
from pathlib import Path
from asset_inventory.config import PROJECT_ROOT, project_path


def select_asset_checkpoint(workspace_root=None) -> tuple[Path, dict | None]:
    """
    Tự động tìm đường dẫn trọng số mô hình tốt nhất hiện có theo thứ tự ưu tiên:
    1. models/best_asset_model.pt (Mô hình Master chuẩn)
    2. runs/asset_inventory_master/yolo11s_master_diverse/weights/best.pt
    3. runs/detect/runs/asset_inventory/yolo11n_finetune_03_balanced/weights/best.pt
    4. runs/detect/runs/asset_inventory/yolo11n_finetune_02/weights/best.pt
    5. runs/detect/runs/asset_inventory/yolo11n_baseline/weights/best.pt
    Checkpoint COCO gốc không được dùng làm phương án dự phòng cho 10 lớp tài sản.
    """
    root = Path(workspace_root).resolve() if workspace_root else PROJECT_ROOT
    override = os.environ.get("ASSET_MODEL_PATH")
    if override:
        model = project_path(override)
        if not model.is_file():
            raise FileNotFoundError(model)
        return model,None
    registry = root / "models/registry.json"
    if registry.is_file():
        record = json.loads(registry.read_text(encoding="utf-8"))
        model = root / record["default_model"]
        if not model.is_file():
            raise FileNotFoundError(f"Registered model missing: {model}")
        return model,record

    candidates = [
        root / "models/best_asset_model.pt",
        root / "runs/asset_inventory_master/yolo11s_master_diverse/weights/best.pt",
        root / "runs/detect/runs/asset_inventory/yolo11n_finetune_03_balanced/weights/best.pt",
        root / "runs/detect/runs/asset_inventory/yolo11n_finetune_02/weights/best.pt",
        root / "runs/detect/runs/asset_inventory/yolo11n_baseline/weights/best.pt",
    ]

    for p in candidates:
        if p.is_file():
            return p,None

    raise FileNotFoundError("No trained asset checkpoint found; set ASSET_MODEL_PATH.")


def get_best_model_path(workspace_root=None) -> str:
    """Resolve the checkpoint for CLI callers and verify the registered checksum."""
    model,record=select_asset_checkpoint(workspace_root)
    if record and record.get("sha256"):
        with model.open("rb") as stream:
            actual=hashlib.file_digest(stream,"sha256").hexdigest()
        if actual!=record["sha256"]:
            raise ValueError("Registered model checksum mismatch; evaluate the replacement before use")
    return str(model)
