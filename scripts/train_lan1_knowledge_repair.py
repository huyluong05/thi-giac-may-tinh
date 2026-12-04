"""Fine-tune a frozen copy of the main ten-class model using data_lan1 only."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil

import torch
from torch.nn import functional as F
from ultralytics import YOLO
from ultralytics.utils.torch_utils import unwrap_model
import yaml

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.consolidate_lan1_main import review
from scripts.data.audit_lan1 import digest
from scripts.data.common import load_splits
from scripts.data.workflow import read_json, write_json
from scripts.improve_main_lan1 import DATA
from scripts.evaluate import evaluate
from scripts.small_object_probe import evaluate_probe
from scripts.improve_main_lan1 import SMALL_PROBE
from scripts.continue_training import valid_name
from scripts.source_aware_training import PartialLabelBCE, PartialLabelLoss, SourceAwareTrainer, export_student


RUN = "main_lan1_knowledge_repair_20261116"
LEGACY_CLASSES = (0, 6)


def mixed_logits(base: torch.Tensor, legacy: torch.Tensor) -> torch.Tensor:
    """Keep the stronger teacher for other classes and legacy teacher for chair/printer."""
    if base.shape != legacy.shape or base.ndim != 3 or base.shape[-1] != 10:
        raise ValueError("Teacher logits must be matching B,N,10 grids")
    result = base.detach().clone()
    result[..., list(LEGACY_CLASSES)] = legacy.detach().to(result)[..., list(LEGACY_CLASSES)]
    return result


def geometry_kd(student: torch.Tensor, teacher: torch.Tensor, scores: torch.Tensor,
                foreground: torch.Tensor) -> torch.Tensor:
    """Preserve legacy box distributions on confident, non-supervised legacy-object anchors."""
    if student.shape != teacher.shape or student.ndim != 3 or student.shape[1] % 4:
        raise ValueError("Incomparable DFL distributions")
    b, channels, anchors = student.shape
    if scores.shape != (b, anchors, 10) or foreground.shape != (b, anchors) or foreground.dtype != torch.bool:
        raise ValueError("Incomparable legacy anchor mask")
    selected = (scores.detach().sigmoid()[..., list(LEGACY_CLASSES)].amax(-1) > .4) & ~foreground
    divergence = F.kl_div(student.float().view(b, 4, channels//4, anchors).log_softmax(2),
                          teacher.detach().float().view(b, 4, channels//4, anchors).softmax(2),
                          reduction="none").sum(2).mean(1).clamp_min(0.)
    return (divergence*selected).sum()/selected.sum().clamp_min(1)


class TrackedBCE(PartialLabelBCE):
    """Record real assigned positives so soft geometry never replaces their labels."""
    foreground: torch.Tensor | None = None

    def forward(self, scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        self.foreground = (targets > 0).any(-1).detach()
        return super().forward(scores, targets)


class RepairLoss(PartialLabelLoss):
    """Use real source labels plus explicitly separate soft knowledge regularizers."""
    def __init__(self, model, old_outputs) -> None:
        super().__init__(model)
        self.bce = TrackedBCE()
        self.old_outputs = old_outputs

    def __call__(self, preds, batch):
        values, items = super().__call__(preds, batch)
        if "annotation_coverage" not in batch:
            return values, items
        raw = preds[1] if isinstance(preds, tuple) else preds
        if "one2many" in raw:
            raw = raw["one2many"]
        old_boxes, old_scores = self.old_outputs()
        kd = geometry_kd(raw["boxes"], old_boxes, old_scores, self.bce.foreground)
        values = values.clone()
        values[0] = values[0]+.05*kd*batch["img"].shape[0]
        items["box_loss"] = values[0].detach()/batch["img"].shape[0]
        return values, items


class KnowledgeTrainer(SourceAwareTrainer):
    """Train one student; both frozen references exist only during training."""
    score_replay_weight = .25
    protected_replay_classes = LEGACY_CLASSES
    exclusive_positive_anchors = True
    legacy_checkpoint: Path
    primary_is_legacy = False

    def _setup_train(self) -> None:
        super()._setup_train()
        self.legacy_model = None
        if not self.primary_is_legacy:
            self.legacy_model = YOLO(str(self.legacy_checkpoint)).model.to(self.device).eval()
            self.legacy_model.requires_grad_(False)
        wrapped = unwrap_model(self.model)
        student = wrapped.student_model
        previous = student.criterion.bce
        provider = previous.teacher_provider
        if self.primary_is_legacy:
            def legacy_outputs():
                raw = wrapped.decouple_outputs(wrapped._teacher_feats[wrapped.feats_idx[-1]], branch="one2many")
                return raw["boxes"], raw["scores"].permute(0, 2, 1).contiguous()
            loss = RepairLoss(student, legacy_outputs)
            loss.bce.teacher_provider = provider
        else:
            loss = RepairLoss(student, lambda: (self.legacy_boxes, self.legacy_scores))
            loss.bce.teacher_provider = lambda: mixed_logits(provider(), self.legacy_scores)
        loss.bce.replay_weight = self.score_replay_weight
        loss.bce.protected_replay_classes = self.protected_replay_classes
        loss.bce.exclusive_positive_anchors = True
        student.criterion = loss

    def preprocess_batch(self, batch: dict) -> dict:
        batch = super().preprocess_batch(batch)
        if self.legacy_model is not None:
            with torch.no_grad():
                raw = self.legacy_model(batch["img"])[1]
                self.legacy_boxes = raw["boxes"].detach()
                self.legacy_scores = raw["scores"].permute(0, 2, 1).contiguous().detach()
        return batch


def run(epochs: int = 3, run_name: str = RUN, initial_weights: Path | None = None) -> None:
    """Train on the same verified data_lan1 copies, then use the unchanged common release checks."""
    valid_name(run_name)
    root, report, view = (project_path(prefix+run_name) for prefix in ("runs/training/", "reports/", "data/work/"))
    for directory in (root, report, view):
        directory.mkdir(parents=True, exist_ok=True)
    if (root/"fit/weights/last.pt").exists():
        raise ValueError("Preserve the existing run; select another run name for a new training job")
    serving = project_path("models/best_asset_model.pt")
    legacy, initial = root/"baseline.pt", root/"initial.pt"
    for source, destination in ((serving, legacy), (initial_weights or serving, initial)):
        if not destination.exists():
            shutil.copyfile(source, destination)
        if digest(source) != digest(destination):
            raise ValueError("Frozen initialization or incumbent changed")
    baseline_reports = report/"baseline"
    baseline_reports.mkdir(exist_ok=True)
    for scope, dataset in DATA.items():
        measured = evaluate(str(legacy), dataset, batch=4, device=0, name=run_name+"_before_"+scope)
        write_json(baseline_reports/("baseline_"+scope+".json"), [measured])
    small = evaluate_probe(legacy, project_path(SMALL_PROBE))
    write_json(baseline_reports/"baseline_small_objects.json", small)
    rows = read_json(project_path("data/work/main_lan1_refinement_20261116/provenance.json"))["records"]
    for row in rows:
        if row["split"] != "train" or not Path(row["source_image"]).resolve().is_relative_to(project_path("data_lan1")):
            raise ValueError("Training source escaped data_lan1/train")
        for key in ("image", "label"):
            if digest(Path(row[key])) != row[key+"_sha256"]:
                raise ValueError("Training source changed")
    if shutil.disk_usage(root).free < 1200*1024**2:
        raise ValueError("Insufficient checkpoint headroom")
    train_list = view/"train.txt"; train_list.write_text("\n".join(r["image"] for r in rows)+"\n", encoding="utf-8")
    _, fresh = load_splits(DATA["fresh"])
    val_list = view/"val.txt"; val_list.write_text("\n".join(map(str, fresh["val"]))+"\n", encoding="utf-8")
    data = view/"data.yaml"
    data.write_text(yaml.safe_dump({"train": str(train_list), "val": str(val_list), "nc": 10, "names": CLASS_NAMES}), encoding="utf-8")
    KnowledgeTrainer.coverage = {Path(r["image"]).stem: r["coverage"] for r in rows}
    KnowledgeTrainer.legacy_checkpoint = legacy
    KnowledgeTrainer.primary_is_legacy = digest(initial) == digest(legacy)
    status = {"status": "training", "worker_pid": os.getpid(), "initialization": str(initial), "initialization_sha256": digest(initial),
              "legacy_reference": str(legacy), "legacy_sha256": digest(legacy), "training_images": len(rows),
              "training_source_only": "data_lan1", "epochs_requested": epochs, "published": False,
              "teacher_targets_are_ground_truth": False}
    write_json(report/"training_status.json", status)
    def observe(epoch: int, scores: dict, fitness: float) -> None:
        status.update(epoch_completed=epoch, common_fresh_AP50=scores, fitness=fitness)
        write_json(report/"training_status.json", status)
    KnowledgeTrainer.epoch_observer = staticmethod(observe)
    try:
        model = YOLO(str(initial))
        model.train(trainer=KnowledgeTrainer, data=str(data), epochs=epochs, imgsz=640,
                    batch=4, nbs=4, workers=0, device=0, amp=True, cache=False, freeze=10,
                    optimizer="AdamW", lr0=.00002, lrf=.2, warmup_epochs=.5, warmup_bias_lr=0.,
                    weight_decay=.0005, cos_lr=True, mosaic=0., mixup=0., cutmix=0., close_mosaic=0,
                    degrees=3., translate=.04, scale=.15, fliplr=.5, hsv_s=.3, hsv_v=.25,
                    seed=42, deterministic=True, patience=epochs+1, save_period=1, plots=False,
                    distill_model=str(initial), dis=.1, project=str(root), name="fit")
        del model; torch.cuda.empty_cache()
        candidates = []
        for name, checkpoint in [("best", root/"fit/weights/best.pt")]+[
                ("epoch_"+str(i+1), root/f"fit/weights/epoch{i}.pt") for i in range(epochs)]:
            if not checkpoint.exists():
                continue
            destination = root/(name+"_student.pt")
            checksum = export_student(checkpoint, destination)
            if checksum not in {r["sha256"] for r in candidates}:
                candidates.append({"name": name, "weights": str(destination), "sha256": checksum})
        status.update(status="validating", candidates=candidates)
        write_json(report/"training_status.json", status)
        review(candidates, run_name, "Single YOLO11s student trained only on data_lan1 with soft ten-class consistency and legacy chair/printer score/box preservation; all teachers removed", baseline_reports)
        result = read_json(report/"review_status.json")
        status.update(status=result["status"], published=result["published"])
    except BaseException as exc:
        status.update(status="failed", error=repr(exc))
        raise
    finally:
        write_json(report/"training_status.json", status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--run", default=RUN)
    parser.add_argument("--initial-weights", type=Path)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    run(args.epochs, args.run, project_path(args.initial_weights) if args.initial_weights else None)
