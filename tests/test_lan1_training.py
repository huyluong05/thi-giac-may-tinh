"""Guard source-only preparation, split leakage and partial-annotation evaluation."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
from ultralytics.models.yolo.detect import DetectionTrainer
import yaml

from asset_inventory.config import CLASS_NAMES
from scripts.data.audit_lan1 import digest
from scripts.data.prepare_lan1 import SOURCE_IDS, convert_boxes, grouped_splits, prepare, verify_prepared
from scripts.train_lan1 import Lan1Trainer, scoped_predictions


def test_local_aliases_convert_without_padding_or_inventing_annotations() -> None:
    row = {"dataset": "Deskttop_pc", "source_names": {"0": "DESKTOP PC", "1": "Desktop-PC", "2": "Monitors"},
           "boxes": [[1, .1, .2, .4, .1, .6, .7, .2, .8], [2, .6, .1, .9, .1, .9, .4, .6, .4]]}
    boxes, known = convert_boxes(row)
    assert boxes[0] == pytest.approx((2, .35, .45, .5, .7))
    assert boxes[1][0] == 3
    assert {i for i, present in enumerate(known) if present} == {2, 3}
    assert not known[8]


def test_person_is_ignored_but_chair_scope_is_retained() -> None:
    boxes, known = convert_boxes({"dataset": "chair", "source_names": {0: "chair", 1: "human"},
                                 "boxes": [[1, 0, 0, 1, 0, 1, 1, 0, 1]]})
    assert boxes == []
    assert known == [True]+[False]*9


def test_group_split_is_deterministic_and_keeps_rare_classes_in_each_split() -> None:
    rows = [{"group_id": f"class{cid}_{i}", "boxes": [(cid, .5, .5, .3, .3)]}
            for cid in set(CLASS_NAMES)-{8} for i in range(10)]
    rows.append(dict(rows[0]))  # Another source variant must not alter group stratification.
    result = grouped_splits(rows)
    assert result == grouped_splits(list(reversed(rows)))
    for cid in set(CLASS_NAMES)-{8}:
        assert {result[f"class{cid}_{i}"] for i in range(10)} == {"train", "val", "test"}
    with pytest.raises(ValueError, match="three independent"):
        grouped_splits(rows[:1])


def test_validator_ignores_only_unannotated_scopes_without_mutating_predictions() -> None:
    predictions = [{"cls": torch.tensor([9., 0., 3.]), "conf": torch.tensor([.8, .9, .7]),
                    "bboxes": torch.ones(3, 4)}]
    coverage = {"sample": [False]*9+[True]}
    result = scoped_predictions(predictions, {"im_file": ["images/sample.jpg"]}, coverage)
    assert result[0]["cls"].tolist() == [9.]
    assert result[0]["bboxes"].shape == (1, 4)
    assert len(predictions[0]["cls"]) == 3
    with pytest.raises(KeyError):
        scoped_predictions(predictions, {"im_file": ["images/unknown.jpg"]}, coverage)


def test_trial_fitness_accepts_nine_classes_and_does_not_require_projector(monkeypatch) -> None:
    monkeypatch.setattr(DetectionTrainer, "validate", lambda self: ({"metric": .99}, .99))
    box = SimpleNamespace(ap_class_index=sorted(set(CLASS_NAMES)-{8}), ap50=np.full(9, .5))
    trainer = object.__new__(Lan1Trainer)
    trainer.best_fitness = .6
    trainer.validator = SimpleNamespace(metrics=SimpleNamespace(box=box))
    metrics, fitness = trainer.validate()
    assert fitness == .5 and trainer.best_fitness == .6
    assert metrics["source_scope/min_AP50"] == .5


def test_source_only_preparation_is_idempotent_and_preserves_raw_bytes(tmp_path: Path) -> None:
    source = tmp_path/"data_lan1"
    rng = np.random.default_rng(51)
    for folder, aliases in SOURCE_IDS.items():
        dataset = source/folder/"export"
        dataset.mkdir(parents=True)
        (dataset/"data.yaml").write_text(yaml.safe_dump({"names": dict(enumerate(aliases)),
                  "train": "train/images", "val": "valid/images", "test": "test/images"}))
        for i in range(4):
            photo = dataset/"train/images"/f"photo{i}_jpg.rf.one.jpg"
            photo.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rng.integers(0, 255, (96, 96, 3), dtype=np.uint8)).save(photo)
            label = dataset/"train/labels"/photo.with_suffix(".txt").name
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("0 .1 .1 .9 .1 .9 .9 .1 .9\n")
    before = {str(p): digest(p) for p in source.rglob("*") if p.is_file()}
    output, report = tmp_path/"work", tmp_path/"report"
    manifest = prepare(source, output, report)
    assert before == {str(p): digest(p) for p in source.rglob("*") if p.is_file()}
    assert len(manifest["records"]) == 36
    assert not any(r["coverage"][8] for r in manifest["records"])
    assert prepare(source, output, report) == manifest
    bad = {**manifest, "records": [{**manifest["records"][0], "source_image": str(tmp_path/"outside.jpg")}]}
    with pytest.raises(ValueError, match="escaped"):
        verify_prepared(bad)
