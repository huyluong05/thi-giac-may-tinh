"""Evaluate checkpoints with identical settings and machine-readable metrics."""
import argparse
import json

from asset_inventory.config import CLASS_NAMES, PROJECT_ROOT, project_path
from scripts.data.common import sha256, load_splits, split_fingerprint


def evaluate(weights, data, split="val", imgsz=640, batch=8, device=None, name=None, *,
             diagnostics=False, project=None, check=None, evidence=None):
    import torch
    from ultralytics import YOLO

    path, config = project_path(weights), project_path(data)
    if not path.is_file() or not config.is_file():
        raise FileNotFoundError(f"Missing weights or data: {path}, {config}")
    weights_digest = sha256(path)
    model = YOLO(str(path))
    if check is not None:
        model.add_callback("on_val_batch_start", lambda _: check())
    if model.names != CLASS_NAMES:
        raise ValueError(f"Unexpected checkpoint classes: {model.names}")
    _, splits = load_splits(config)
    fingerprint = split_fingerprint(splits[split])
    config_digest=sha256(config)
    validator=None
    if diagnostics or evidence is not None:
        from copy import copy
        from pathlib import Path
        from ultralytics.models.yolo.detect import DetectionValidator
        from ultralytics.data.build import get_split_fraction
        from scripts.source_aware_training import WorkspaceCachedDataset

        class AuditedValidator(DetectionValidator):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.images=[]
                self.confusion_matrix_conf=.25

            def build_dataset(self, img_path, mode="val", batch=None):
                return WorkspaceCachedDataset(img_path=img_path,imgsz=self.args.imgsz,batch_size=batch,
                    augment=False,hyp=copy(self.args),rect=True,cache=None,single_cls=False,stride=self.stride,
                    pad=.5,prefix="val: ",task="detect",classes=self.args.classes,data=self.data,
                    fraction=get_split_fraction(self.args.fraction,self.args.split or "val"),cache_root=self.save_dir/"label_cache")

            def update_metrics(self, preds, data):
                if evidence is not None:
                    self.images.extend(Path(path).name for path in data["im_file"])
                return super().update_metrics(preds,data)

            def get_stats(self):
                if evidence is not None:
                    fields=("tp","conf","pred_cls","target_cls")
                    for item,tp,conf,pred,truth in zip(self.images,*(self.metrics.stats[key] for key in fields),strict=True):
                        if item in evidence:
                            raise ValueError("Duplicate evaluation image basename")
                        evidence[item]=(tp[:,:1],conf,pred,truth)
                return super().get_stats()

        validator=AuditedValidator
    result = model.val(
        validator=validator,data=str(config), split=split, imgsz=imgsz, batch=batch,
        device=device if device is not None else (0 if torch.cuda.is_available() else "cpu"),
        workers=0, conf=0.001, iou=0.7, max_det=300,
        quantize=32, plots=diagnostics, save_json=False, verbose=False,
        project=str(project or PROJECT_ROOT / "runs/evaluation"), name=name or path.parent.parent.name,
        exist_ok=False,
    )
    if sha256(path) != weights_digest:
        raise RuntimeError("Checkpoint changed during evaluation; use an immutable checkpoint snapshot")
    if diagnostics and (sha256(config)!=config_digest or split_fingerprint(load_splits(config)[1][split])!=fingerprint):
        raise RuntimeError("Benchmark membership or bytes changed during evaluation")
    per_class = {}
    for index, cid in enumerate(result.box.ap_class_index):
        p, r, ap50, ap = result.box.class_result(index)
        per_class[CLASS_NAMES[int(cid)]] = {
            "precision": float(p), "recall": float(r), "map50": float(ap50), "map50_95": float(ap),
        }
    report = {
        "weights": str(path), "weights_sha256": weights_digest, "data": str(config),
        "data_sha256": config_digest, "split": split, "imgsz": imgsz, "batch": batch,
        "split_fingerprint": fingerprint, "images": len(splits[split]),
        "metrics": {k: float(v) for k, v in result.results_dict.items()},
        "per_class": per_class, "speed_ms": result.speed, "save_dir": str(result.save_dir),
    }
    if diagnostics:
        matrix = result.confusion_matrix.matrix.astype("int64")
        report["confusion_matrix"] = matrix.tolist()
        report["evaluation_settings"] = {"confidence":.001,"iou":.7,"confusion_confidence":.25,"confusion_iou":.45,
                                         "max_det":300,"quantize":32}
        for cid, cls in CLASS_NAMES.items():
            if cls in per_class:
                per_class[cls].update(instances=int(matrix[:,cid].sum()),
                    false_positive=int(matrix[cid,:].sum()-matrix[cid,cid]),
                    false_negative=int(matrix[:,cid].sum()-matrix[cid,cid]))
        report["false_positive"] = sum(int(matrix[cid,:].sum()-matrix[cid,cid]) for cid in CLASS_NAMES)
        report["false_negative"] = sum(int(matrix[:,cid].sum()-matrix[cid,cid]) for cid in CLASS_NAMES)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", nargs="+", required=True)
    parser.add_argument("--data", default="datasets/asset_inventory/split_openimages_2026/data.yaml")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device")
    parser.add_argument("--output", default="reports/evaluation.json")
    args = parser.parse_args()
    output = project_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Choose a new report path: {output}")
    reports = []
    for weight in args.weights:
        report = evaluate(weight, args.data, args.split, args.imgsz, args.batch, args.device)
        reports.append(report)
        output.write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
