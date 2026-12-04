"""Run one source-scoped YOLO11s trial using only the prepared data_lan1 images."""
from __future__ import annotations

import argparse
from copy import copy
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import traceback

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.data.audit_lan1 import digest
from scripts.data.prepare_lan1 import SCOPE_NOTE, verify_prepared
from scripts.data.workflow import read_json, write_json
from scripts.source_aware_training import SourceAwareTrainer


def scoped_predictions(predictions: list[dict], batch: dict, coverage: dict[str, list[bool]]) -> list[dict]:
    """Exclude unsupported class predictions only for source-scoped metrics, not inference."""
    result = []
    for pred, filename in zip(predictions, batch["im_file"], strict=True):
        known = torch.tensor(coverage[Path(filename).stem], dtype=torch.bool, device=pred["cls"].device)
        keep = known[pred["cls"].long()]
        result.append({key: value[keep] if isinstance(value, torch.Tensor)
                       and value.ndim and value.shape[0] == len(keep) else value
                       for key, value in pred.items()})
    return result


class Lan1Validator(DetectionValidator):
    """Measure only the class scopes annotated by the source export for each image."""
    def __init__(self, *args, coverage: dict[str, list[bool]], **kwargs) -> None:
        self.coverage = coverage
        super().__init__(*args, **kwargs)

    def update_metrics(self, preds: list[dict], batch: dict) -> None:
        super().update_metrics(scoped_predictions(preds, batch, self.coverage), batch)


class Lan1Trainer(SourceAwareTrainer):
    """Train source-covered negatives and mutually exclusive real positive anchors."""
    exclusive_positive_anchors = True
    supported_ids: set[int] = set(CLASS_NAMES)-{8}

    def _model_train(self) -> None:
        # These are full source images, not old padded object-crop curriculum batches.
        DetectionTrainer._model_train(self)

    def get_validator(self) -> Lan1Validator:
        return Lan1Validator(self.test_loader, save_dir=self.save_dir,
                             args=copy(self.args), _callbacks=self.callbacks, coverage=self.coverage)

    def validate(self) -> tuple[dict | None, float | None]:
        previous = self.best_fitness
        metrics, _ = DetectionTrainer.validate(self)
        if metrics is None:
            return None, None
        box = self.validator.metrics.box
        scores = {int(cid): float(value) for cid, value in zip(box.ap_class_index, box.ap50)}
        if set(scores) != self.supported_ids or not all(math.isfinite(v) for v in scores.values()):
            raise ValueError("Validation must measure all nine available source classes")
        floor, mean = min(scores.values()), sum(scores.values())/len(scores)
        fitness = .5*floor+.5*mean
        self.best_fitness = max(previous if previous is not None else -1., fitness)
        metrics["source_scope/min_AP50"] = floor
        metrics["source_scope/mean_AP50"] = mean
        return metrics, fitness


def metrics_table(metrics) -> dict:
    """Include every output ID, explicitly marking the unsupported projector class."""
    indices = {int(cid): i for i, cid in enumerate(metrics.box.ap_class_index)}
    result = {}
    for cid, name in CLASS_NAMES.items():
        if cid not in indices:
            result[name] = {"trained": False, "AP50_percent": None, "reason": "no_projector_data"}
            continue
        p, r, ap50, ap95 = metrics.box.class_result(indices[cid])
        result[name] = {"trained": True, "precision_percent": float(p)*100,
                        "recall_percent": float(r)*100, "AP50_percent": float(ap50)*100,
                        "AP50_95_percent": float(ap95)*100}
    return result


def train(manifest_path: Path, run: Path, report: Path, epochs: int = 40, resume: bool = False) -> None:
    """Train one candidate, evaluate test once, and preserve the serving model unchanged."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    manifest = read_json(manifest_path)
    if Path(manifest["source_root"]).resolve() != project_path("data_lan1"):
        raise ValueError("This trial is restricted to the requested data_lan1 directory")
    if manifest["policy"]["user_choice"] != "train_existing_source_labels":
        raise ValueError("Missing authorization for source-label trial")
    verify_prepared(manifest)
    run.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    lock = report/"training.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    status_path = report/"training_status.json"
    main = project_path("models/best_asset_model.pt")
    main_hash = digest(main) if main.is_file() else None
    checkpoint = run/"weights/last.pt" if resume else project_path("weights/yolo11s.pt")
    state = {"status": "starting", "pid": os.getpid(), "epochs_requested": epochs,
             "only_requested_source": True, "source_root": manifest["source_root"],
             "data_yaml": manifest["data_yaml"], "manifest": str(manifest_path),
             "scope": SCOPE_NOTE, "training_started": False, "run_dir": str(run),
             "main_model_sha256_before": main_hash, "serving_model_replaced": False,
             "started_utc": datetime.now(timezone.utc).isoformat(), "dataset_counts": manifest["summary"]}
    try:
        if not resume and (run/"weights/last.pt").exists():
            raise ValueError("Run already has a checkpoint; use --resume or another run directory")
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        state["initialization_checkpoint"] = str(checkpoint)
        state["initialization_sha256"] = digest(checkpoint)
        write_json(status_path, state)
        # No teacher, replay, old dataset YAML, old model or external image enters training.
        coverage = {Path(r["image"]).stem: r["coverage"] for r in manifest["records"]}
        Lan1Trainer.coverage = coverage
        Lan1Trainer.supported_ids = set(manifest["supported_ids"])
        model = YOLO(str(checkpoint))
        def starting(trainer) -> None:
            state.update(status="training", training_started=True, epoch_completed=0)
            write_json(status_path, state)
        def epoch_end(trainer) -> None:
            state.update(status="training", epoch_completed=min(trainer.epoch+1, trainer.epochs),
                         best_fitness=float(trainer.best_fitness),
                         validation_source_scope=metrics_table(trainer.validator.metrics),
                         updated_utc=datetime.now(timezone.utc).isoformat())
            write_json(status_path, state)
            print("LAN1_EPOCH", state["epoch_completed"], state["validation_source_scope"], flush=True)
        model.add_callback("on_train_start", starting)
        model.add_callback("on_fit_epoch_end", epoch_end)
        arguments = dict(data=manifest["data_yaml"], trainer=Lan1Trainer, device=0,
                         project=str(run.parent), name=run.name, exist_ok=True,
                         epochs=epochs, imgsz=640, batch=4, workers=0, cache=False,
                         optimizer="AdamW", lr0=.0008, lrf=.05, cos_lr=True,
                         weight_decay=.0005, warmup_epochs=3., warmup_bias_lr=0.,
                         patience=12, seed=manifest["policy"]["seed"], deterministic=True,
                         amp=True, mosaic=0., mixup=0., cutmix=0., copy_paste=0.,
                         degrees=5., translate=.05, scale=.25, fliplr=.5,
                         hsv_h=.01, hsv_s=.35, hsv_v=.25, close_mosaic=0,
                         save=True, save_period=-1, plots=True, resume=resume)
        write_json(report/"training_plan.json", {"arguments": {k: v for k, v in arguments.items() if k != "trainer"},
                   "trainer": "scripts.train_lan1.Lan1Trainer", "scope": SCOPE_NOTE,
                   "selection": "0.5 minimum AP50 + 0.5 macro AP50 on source-scoped validation; test used once",
                   "source_mapping": manifest["policy"]["source_ids"], "dataset_counts": manifest["summary"]})
        model.train(**arguments)
        best = run/"weights/best.pt"
        state.update(status="evaluating_test", candidate=str(best), candidate_sha256=digest(best))
        write_json(status_path, state)
        candidate = YOLO(str(best))
        if candidate.names != CLASS_NAMES:
            raise RuntimeError("Output class order changed")
        evaluator = Lan1Validator(args={"data": manifest["data_yaml"], "split": "test", "device": 0,
                                       "imgsz": 640, "batch": 4, "workers": 0, "plots": True,
                                       "project": str(run.parent), "name": run.name+"_test", "exist_ok": True},
                                 coverage=coverage)
        evaluator(model=str(best))
        measured = metrics_table(evaluator.metrics)
        write_json(report/"test_results.json", {"candidate": str(best), "sha256": digest(best),
                   "scope": SCOPE_NOTE, "test_used_for_selection": False, "per_class": measured})
        # Illustrations are predictions on held-out data, not additional training annotations.
        illustration = report/"predictions"; illustration.mkdir(exist_ok=True)
        test_rows = [r for r in manifest["records"] if r["split"] == "test"]
        sources = []
        for cid in manifest["supported_ids"]:
            match = next(r["image"] for r in test_rows if any(b[0] == cid for b in r["boxes"]))
            if match not in sources:
                sources.append(match)
        for index, result in enumerate(candidate.predict(sources, imgsz=640, conf=.25, device=0, verbose=False)):
            result.save(str(illustration/f"{index:02d}_{Path(result.path).stem}.jpg"))
        lines = ["# data_lan1 source-label trial", "", SCOPE_NOTE, "",
                 "Only data_lan1 images were used. Raw files and serving model were preserved.", "",
                 "| Class | Test AP50 (%) |", "|---|---:|"]
        lines += [f"| {name} | {row['AP50_percent']:.2f} |" if row["AP50_percent"] is not None
                  else f"| {name} | Not trained / no source data |" for name, row in measured.items()]
        (report/"RESULTS.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
        state.update(status="completed", test_source_scope=measured,
                     completed_utc=datetime.now(timezone.utc).isoformat(), predictions=str(illustration))
    except BaseException as exc:
        state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                     error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        state["main_model_sha256_after"] = digest(main) if main.is_file() else None
        state["main_model_unchanged"] = state["main_model_sha256_after"] == main_hash
        write_json(status_path, state)
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/work/data_lan1_trial_20261114/manifest.json"))
    parser.add_argument("--run", type=Path, default=Path("runs/training/data_lan1_trial_20261114"))
    parser.add_argument("--report", type=Path, default=Path("reports/data_lan1_20261114"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train(project_path(args.manifest), project_path(args.run), project_path(args.report), args.epochs, args.resume)
