"""Keep incumbent geometry while transferring pretrained classifiers and data_lan1 learning."""
from __future__ import annotations

import argparse
from pathlib import Path
import traceback

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.consolidate_lan1_main import review
from scripts.data.audit_lan1 import digest
from scripts.data.workflow import write_json
from scripts.train_per_class import output_keys, unexpected_changes
from scripts.refine_source_aware import write_variant
from scripts.continue_training import blend


RUN = "main_lan1_classifier_transfer_20261116"
ROW_SETS = ((2, 3, 4, 5, 7, 8), (4, 5, 7, 8), (8,))
ALPHAS = (.25, .5, 1.)


def prepare_classifier_cnn() -> tuple[str, list[dict]]:
    """Transfer whole classifier feature layers while restoring incumbent shared features."""
    import torch
    from ultralytics import YOLO
    run = "main_lan1_classifier_cnn_20261116"
    root, report = project_path("runs/training/"+run), project_path("reports/"+run)
    root.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    baseline = project_path("runs/training/main_lan1_refinement_20261116/baseline.pt")
    donor = project_path("runs/training/until_target_20261111_r005/cycle_01_student.pt")
    adapted = project_path("runs/training/main_lan1_refinement_20261116/computer_student.pt")
    original, learned = YOLO(str(baseline)), YOLO(str(adapted))
    keys = output_keys(original.model)
    if unexpected_changes(original.model.state_dict(), learned.model.state_dict(), keys, 2):
        raise ValueError("Unverified data_lan1 update")
    delta = {key: learned.model.state_dict()[key][2]-original.model.state_dict()[key][2] for key in keys}
    classifier = root/"classifier_only_template.pt"
    if not classifier.exists():
        write_variant(baseline, donor, classifier, True, (), True)
    templates = []
    for alpha in (.25, .5, 1.):
        template = root/("classifier_"+str(alpha)+"_template.pt")
        if not template.exists():
            blend(baseline, classifier, alpha, template)
        templates.append(("classifier_"+str(alpha), template))
    for name, boxes, rows in (("classifier_old_rows", True, (0, 6)), ("full_head", False, ())):
        template = root/(name+"_template.pt")
        if not template.exists():
            write_variant(baseline, donor, template, boxes, rows, True)
        templates.append((name, template))
    candidates = []
    for name, template in templates:
        model = YOLO(str(template)); state = model.model.state_dict()
        with torch.no_grad():
            for key in keys:
                state[key][2].add_(delta[key])
        model.model.load_state_dict(state); model.model.criterion = None; model.model.class_weights = None
        model.ckpt = {"train_args": model.ckpt.get("train_args", {}), "optimizer": None, "epoch": -1, "updates": None, "best_fitness": None}
        path = root/(name+"_lan1.pt")
        if not path.exists():
            model.save(path)
        candidates.append({"name": name, "weights": str(path), "sha256": digest(path)})
    write_json(report/"inputs.json", {"candidates": candidates, "baseline_sha256": digest(baseline),
               "pretrained_donor_sha256": digest(donor), "data_lan1_component_sha256": digest(adapted),
               "training_images_added_outside_data_lan1": False, "runtime": "one unchanged YOLO11s graph"})
    return run, candidates


def prepare() -> list[dict]:
    """Create fixed proposals without changing the feature extractor, box heads or protected rows."""
    import torch
    from ultralytics import YOLO
    root, report = project_path("runs/training/"+RUN), project_path("reports/"+RUN)
    root.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    baseline = project_path("runs/training/main_lan1_refinement_20261116/baseline.pt")
    donor = project_path("runs/training/until_target_20261111_r005/cycle_01_student.pt")
    adapted = project_path("runs/training/main_lan1_refinement_20261116/computer_student.pt")
    original, pretrained, learned = (YOLO(str(path)) for path in (baseline, donor, adapted))
    if any(model.names != CLASS_NAMES for model in (original, pretrained, learned)):
        raise ValueError("Ten-class mapping changed")
    base, source, trained = (m.model.state_dict() for m in (original, pretrained, learned))
    keys = output_keys(original.model)
    if unexpected_changes(base, trained, keys, 2):
        raise ValueError("Source-only update changed protected parameters")
    candidates = []
    for rows in ROW_SETS:
        for alpha in ALPHAS:
            model = YOLO(str(baseline)); state = model.model.state_dict()
            with torch.no_grad():
                for key in keys:
                    for cid in rows:
                        state[key][cid].lerp_(source[key][cid], alpha)
                    state[key][2].add_(trained[key][2]-base[key][2])
            protected = [cid for cid in CLASS_NAMES if cid not in set(rows)|{2}]
            if any(not torch.equal(value, base[key]) for key, value in state.items() if key not in keys):
                raise ValueError("Shared features or box regressors changed")
            if any(not torch.equal(state[key][protected], base[key][protected]) for key in keys):
                raise ValueError("Protected class row changed")
            model.model.load_state_dict(state); model.model.criterion = None; model.model.class_weights = None
            model.ckpt = {"train_args": model.ckpt.get("train_args", {}), "optimizer": None,
                          "epoch": -1, "updates": None, "best_fitness": None}
            name = "rows_"+"_".join(map(str, rows))+"_"+str(alpha)
            path = root/(name+".pt")
            if not path.exists():
                model.save(path)
            candidates.append({"name": name, "weights": str(path), "sha256": digest(path),
                               "rows": list(rows), "alpha": alpha, "protected_rows": protected})
    write_json(report/"inputs.json", {"candidates": candidates, "baseline": str(baseline),
               "baseline_sha256": digest(baseline), "pretrained_donor": str(donor), "donor_sha256": digest(donor),
               "data_lan1_trained_component": str(adapted), "data_lan1_component_sha256": digest(adapted),
               "training_images_added_outside_data_lan1": False, "shared_geometry_unchanged": True,
               "runtime": "one ordinary YOLO11s with the original ten class IDs; no runtime ensemble"})
    return candidates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--classifier-cnn", action="store_true")
    args = parser.parse_args()
    try:
        run, candidates = prepare_classifier_cnn() if args.classifier_cnn else (RUN, prepare())
        if not args.prepare_only:
            review(candidates, run, "Keep incumbent shared features; transfer pretrained classifier knowledge and a verified data_lan1-only computer update; one ordinary YOLO11s")
    except BaseException as exc:
        write_json(project_path("reports/"+("main_lan1_classifier_cnn_20261116" if args.classifier_cnn else RUN)+"/error.json"), {"error": repr(exc), "traceback": traceback.format_exc()})
        raise
