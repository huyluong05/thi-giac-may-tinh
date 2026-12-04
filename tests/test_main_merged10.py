"""Protect held-out comparisons and reviewed label corrections."""
from copy import deepcopy

import imagehash
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import pytest

from asset_inventory.config import CLASS_NAMES
from scripts.data.common import sha256
from scripts.data.prepare_main_train10 import corrected_boxes
from scripts.data.prepare_main_train10_v4 import approved_sources
from scripts.train_main_merged10 import checkpoint_quality, no_regression, recovery_gaps, resume_epoch, training_coverage


CLASS_TARGETS = {"map50": .75, "map50_95": .60}


def evaluation() -> dict:
    return {"split": "val", "data_sha256": "dataset", "split_fingerprint": "pairs",
            "imgsz": 640, "batch": 4, "images": 10,
            "metrics": {"metrics/precision(B)": .7, "metrics/recall(B)": .65},
            "per_class": {name: {"map50": .5, "map50_95": .35} for name in CLASS_NAMES.values()}}


def test_higher_average_cannot_hide_a_class_decrease() -> None:
    baseline = evaluation()
    candidate = deepcopy(baseline)
    candidate["per_class"]["cabinet"]["map50"] = .6
    candidate["per_class"]["projector"]["map50_95"] = .349
    decision = no_regression(baseline, candidate)
    assert not decision["passed"]
    assert "projector" in decision["class_regressions"]
    candidate["per_class"]["projector"]["map50_95"] = .35
    assert no_regression(baseline, candidate)["passed"]
    assert not no_regression(baseline, baseline)["passed"]


def test_comparison_rejects_changed_holdout() -> None:
    baseline = evaluation()
    candidate = deepcopy(baseline)
    candidate["split_fingerprint"] = "changed"
    with pytest.raises(ValueError, match="benchmark bytes"):
        no_regression(baseline, candidate)


@pytest.mark.parametrize(("split", "metric"), [
    ("val", "metrics/recall(B)"), ("test", "metrics/precision(B)"),
])
def test_v3_requires_both_mean_ap_gains_and_protects_the_regressed_metric(split, metric) -> None:
    baseline = evaluation()
    baseline["split"] = split
    candidate = deepcopy(baseline)
    candidate["per_class"]["cabinet"]["map50"] = .75
    assert not checkpoint_quality(baseline, candidate, split, CLASS_TARGETS)["passed"]
    candidate["per_class"]["cabinet"]["map50_95"] = .60
    candidate["metrics"][metric] -= .01
    decision = checkpoint_quality(baseline, candidate, split, CLASS_TARGETS)
    assert decision["both_map_metrics_improved"] and not decision["passed"]
    assert decision["operating_metric_delta"] == pytest.approx(-.01)
    candidate["metrics"][metric] = baseline["metrics"][metric]
    decision = checkpoint_quality(baseline, candidate, split, CLASS_TARGETS)
    assert decision["passed"]
    assert decision["below_class_targets"]["cabinet"] == CLASS_TARGETS
    candidate["per_class"]["cabinet"] = {"map50": .751, "map50_95": .601}
    assert "cabinet" not in checkpoint_quality(baseline, candidate, split, CLASS_TARGETS)["below_class_targets"]


def test_unverified_negative_labels_stay_masked() -> None:
    mask = [False]*10
    assert training_coverage({3, 9}, mask) == mask
    assert training_coverage({3, 9}) == [cid in {3, 9} for cid in CLASS_NAMES]
    mask[5] = True
    with pytest.raises(ValueError, match="negative annotation coverage"):
        training_coverage({3, 9}, mask)


def test_recovery_requires_old_cabinet_score_even_after_improving_current_model() -> None:
    historical = evaluation()
    current = deepcopy(historical)
    current["per_class"]["cabinet"]["map50"] = .4
    candidate = deepcopy(current)
    candidate["per_class"]["cabinet"]["map50"] = .45
    assert no_regression(current, candidate)["passed"]
    assert recovery_gaps(historical, candidate, "val") == {"cabinet": {"map50": pytest.approx(-.05)}}
    candidate["per_class"]["cabinet"]["map50"] = .5
    assert not recovery_gaps(historical, candidate, "val")


def test_test_recovery_targets_table_and_printer_drops_from_prior_release() -> None:
    historical = evaluation()
    historical["split"] = "test"
    candidate = deepcopy(historical)
    candidate["per_class"]["table"]["map50_95"] = .33
    candidate["per_class"]["printer"]["map50"] = .49
    candidate["per_class"]["printer"]["map50_95"] = .32
    assert recovery_gaps(historical, candidate, "test") == {
        "table": {"map50_95": pytest.approx(-.02)}, "printer": {"map50": pytest.approx(-.01)},
    }


@pytest.mark.parametrize("epochs", [5, 10, 20])
def test_resume_preserves_the_original_epoch_budget(tmp_path, epochs) -> None:
    config, fit = tmp_path/"data.yaml", tmp_path/"fit"
    checkpoint = {"train_args": {"epochs": epochs, "data": str(config), "save_dir": str(fit)},
                  "epoch": epochs-2, "optimizer": {}}
    assert resume_epoch(checkpoint, config, fit, epochs) == epochs-1
    with pytest.raises(ValueError, match="configuration differs"):
        resume_epoch(checkpoint, config, fit, epochs+1)
    checkpoint["epoch"] += 1
    with pytest.raises(ValueError, match="no remaining epochs"):
        resume_epoch(checkpoint, config, fit, epochs)


def test_v4_rejects_a_mirrored_holdout_export(tmp_path) -> None:
    photo = tmp_path/"train_example.png"
    scene = Image.new("RGB", (160, 140), "white")
    ImageDraw.Draw(scene).rectangle((5, 16, 38, 101), fill="black")
    scene.save(photo)
    heldout = np.array([int(str(imagehash.phash(ImageOps.mirror(scene))), 16)], dtype=np.uint64)
    review = {"image": str(photo), "image_sha256": sha256(photo), "group": "source_1",
              "size": list(scene.size), "boxes": [[9, .18, .5, .2, .4]]}
    admitted, rejected = approved_sources([review], tmp_path/"v4", set(), set(), heldout, {5, 6})
    assert admitted == []
    assert rejected[0]["reason"] == "near duplicate or mirrored match"


def test_visual_fix_preserves_other_boxes_and_requires_the_reviewed_label_revision() -> None:
    row = {"image": "train/projector.jpg", "image_sha256": "image", "label_sha256": "labels",
           "size": [512, 512], "boxes": [[8, .5, .5, .5, .5], [7, .25, .25, .2, .2]]}
    decision = {"image_sha256": "image", "label_sha256": "labels", "replace": {"0": [128, 128, 256, 256]}}
    boxes = corrected_boxes(row, decision)
    assert boxes == [(8, .375, .375, .25, .25), tuple(row["boxes"][1])]
    with pytest.raises(ValueError, match="annotation changed"):
        corrected_boxes(row, {**decision, "label_sha256": "changed"})
