"""Incumbent refinement must protect class semantics and reject benchmark regressions."""
from copy import deepcopy

import pytest

from asset_inventory.config import CLASS_NAMES, project_path
from scripts.improve_main_lan1 import compatible_rows, regression_gate, row_gate, small_regression_gate
from scripts.consolidate_lan1_main import validate_gain


def test_resume_cannot_silently_change_the_declared_target_classes(tmp_path, monkeypatch) -> None:
    import json
    from scripts import improve_main_lan1 as module
    run = "source_only_selected_classes"
    directory = tmp_path/"reports"/run
    directory.mkdir(parents=True)
    (directory/"plan.json").write_text(json.dumps({"targets": [2]}), encoding="utf-8")
    monkeypatch.setattr(module, "project_path", lambda relative: tmp_path/relative)
    assert module.prepare(run, (2,))["targets"] == [2]
    with pytest.raises(ValueError, match="declared class selection"):
        module.prepare(run, (2, 5))
    for unsupported in ((), (2, 2), (8,)):
        with pytest.raises(ValueError, match="compatible data_lan1"):
            module.prepare(run, unsupported)


def report(split: str = "val") -> dict:
    return {"data_sha256": "data", "split_fingerprint": "photos_and_labels", "split": split,
            "imgsz": 640, "batch": 4,
            "metrics": {"metrics/mAP50(B)": .5, "metrics/mAP50-95(B)": .3, "metrics/precision(B)": .7},
            "per_class": {name: {"map50": .5, "map50_95": .3} for name in CLASS_NAMES.values()}}


def test_main_training_excludes_door_head_and_broad_display_sources_and_holdouts() -> None:
    source = {"source_root": str(project_path("data_lan1")), "records": [
        {"split": "train", "source_dataset": "chair"},
        {"split": "train", "source_dataset": "Deskttop_pc"},
        {"split": "val", "source_dataset": "chair"},
        *({"split": "train", "source_dataset": name} for name in ("cabinet", "electric_fan", "monitor"))]}
    assert [r["source_dataset"] for r in compatible_rows(source)] == ["chair", "Deskttop_pc"]
    with pytest.raises(ValueError, match="data_lan1"):
        compatible_rows({**source, "source_root": str(project_path("datasets"))})


def test_row_selection_rejects_average_gain_that_hurts_another_class() -> None:
    before = report(); after = deepcopy(before)
    after["metrics"]["metrics/mAP50(B)"] = .55
    after["metrics"]["metrics/mAP50-95(B)"] = .35
    after["per_class"]["projector"]["map50"] = .49
    assert not row_gate(before, after)["passed"]
    after["per_class"]["projector"]["map50"] = .5
    assert row_gate(before, after)["passed"]


def test_row_selection_protects_box_quality_and_precision() -> None:
    before = report(); after = deepcopy(before)
    after["per_class"]["chair"]["map50_95"] = .299
    assert not row_gate(before, after)["passed"]
    after = deepcopy(before); after["metrics"]["metrics/precision(B)"] = .69
    assert not row_gate(before, after)["passed"]


def test_consolidation_requires_real_gain_and_keeps_precision_and_class_floors() -> None:
    before = report(); after = deepcopy(before)
    assert not validate_gain(before, after, True)["passed"]
    after["metrics"]["metrics/mAP50(B)"] += .03
    after["metrics"]["metrics/mAP50-95(B)"] += .02
    assert validate_gain(before, after, True)["passed"]
    after["metrics"]["metrics/precision(B)"] -= .006
    assert not validate_gain(before, after, True)["passed"]
    after["metrics"]["metrics/precision(B)"] = before["metrics"]["metrics/precision(B)"]
    after["per_class"]["printer"]["map50"] -= .001
    assert not validate_gain(before, after, True)["passed"]


def test_final_test_is_a_regression_guard_and_cannot_ignore_missing_classes() -> None:
    before = report("test"); after = deepcopy(before)
    assert regression_gate(before, after)["passed"]
    after["per_class"]["projector"]["map50"] = .49
    assert not regression_gate(before, after)["passed"]
    after = deepcopy(before); del after["per_class"]["projector"]
    with pytest.raises(ValueError, match="ten classes"):
        regression_gate(before, after)
    after = deepcopy(before); after["split_fingerprint"] = "changed"
    with pytest.raises(ValueError, match="Incomparable"):
        regression_gate(before, after)
    with pytest.raises(ValueError, match="test"):
        regression_gate(report(), report())


def test_small_object_preservation_is_separate_from_claiming_a_small_object_gain() -> None:
    classes = {name: {"annotations": 2, "matched": 1, "predictions": 1,
                     "small_annotations": 1, "small_matched": 1} for name in CLASS_NAMES.values()}
    before = {"samples_fingerprint": "same", "confidence": .25, "imgsz": 640, "iou": .5,
              "images": 10, "modes": {mode: {"per_class": deepcopy(classes),
              "totals": {key: sum(row[key] for row in classes.values()) for key in next(iter(classes.values()))}}
              for mode in ("standard", "detail")}}
    result = small_regression_gate(before, deepcopy(before))
    assert result["passed"] and not result["small_object_improvement_goal_met"]
    after = deepcopy(before)
    after["modes"]["detail"]["per_class"]["chair"].update(matched=0, small_matched=0)
    after["modes"]["detail"]["totals"].update(matched=9, small_matched=9)
    assert not small_regression_gate(before, after)["passed"]
    after = deepcopy(before)
    after["modes"]["detail"]["per_class"]["chair"]["predictions"] += 10
    after["modes"]["detail"]["totals"]["predictions"] += 10
    assert not small_regression_gate(before, after)["passed"]
