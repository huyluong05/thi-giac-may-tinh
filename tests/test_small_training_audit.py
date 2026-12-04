"""Training scale audits must reject changed data and never count crops as new photographs."""
from copy import deepcopy
from pathlib import Path

from PIL import Image
import pytest

from scripts.data.audit_small_training import inspect_record, summarize
from scripts.data.common import sha256


def test_audit_measures_short_side_after_letterbox_and_checks_hashes(tmp_path: Path) -> None:
    image, label = tmp_path/"photo.png", tmp_path/"photo.txt"
    Image.new("RGB", (1000, 500)).save(image)
    label.write_text("0 .5 .5 .01 .02\n", encoding="utf-8")
    row = {"split": "train", "id": "one", "source_key": "photo", "image": str(image), "label": str(label),
           "image_sha256": sha256(image), "label_sha256": sha256(label)}
    result = inspect_record(row, 768)
    assert result["boxes"][0]["raster_short_side"] == 10
    assert result["boxes"][0]["input_short_side"] == pytest.approx(7.68)
    assert summarize([result])["chair"]["instances_by_short_side"] == {"4_to_under_8": 1}
    with pytest.raises(ValueError, match="Only training"):
        inspect_record({**row, "split": "val"}, 768)
    label.write_text("0 .5 .5 .1 .2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Training source changed"):
        inspect_record(row, 768)


def test_duplicate_source_views_are_not_additional_photographs() -> None:
    row = {"id": "one", "source_key": "original", "boxes": [{"class_id": 2, "input_short_side": 12.}]}
    crop = deepcopy(row)
    crop["id"] = "crop"
    result = summarize([row, crop])["computer"]
    assert result["views"] == 2
    assert result["source_photographs"] == 1
    assert result["source_photographs_by_short_side"] == {"8_to_under_16": 1}
    assert result["instances_by_short_side"] == {"8_to_under_16": 2}
