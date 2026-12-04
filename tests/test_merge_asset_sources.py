"""Checks for source ID remapping, held-out protection and occlusion evidence."""
from scripts.data.merge_asset_sources import BUCKETS, consolidate, convert, export_mapping, occlusion


def test_source_polygon_is_enclosed_without_relabeling_out_of_scope_classes() -> None:
    mapping = export_mapping("data_lan2", "chair_", {0: "Modern", 9: "chair", 10: "keyboard"})
    boxes, ignored = convert("0 0.5 0.5 0.4 0.4\n9 0.1 0.2 0.7 0.2 0.7 0.6 0.1 0.6\n", mapping)
    assert ignored == 1
    assert len(boxes) == 1
    assert boxes[0][0] == 0
    assert tuple(round(value, 4) for value in boxes[0][1:]) == (.4, .4, .6, .4)


def test_identical_photo_recovers_missing_label_and_keeps_heldout_family_together() -> None:
    box = (8, .5, .5, .4, .4)
    common = {"source": "data_lan2", "source_config": "example.yaml", "source_label": "example.txt", "priority": 30}
    rows = [
        {**common, "source_image": "original.jpg", "image_sha256": "one", "family": "a",
         "source_split": "train", "status": "labeled", "boxes": [box]},
        {**common, "source_image": "copy.jpg", "image_sha256": "one", "family": "alias",
         "source_split": "test", "status": "missing_label", "boxes": []},
        {**common, "source_image": "resized.jpg", "image_sha256": "two", "family": "alias",
         "source_split": "train", "status": "labeled", "boxes": [box]},
    ]
    selected, review = consolidate(rows)
    assert not review
    assert len(selected) == 2
    assert all(row["split"] == "test" for row in selected)
    assert selected[0]["recovered_label_paths"] == ["copy.jpg"]
    assert selected[0]["boxes"] == [box]


def test_occlusion_requires_same_class_matching_source_box() -> None:
    box = (0, .5, .5, .4, .4)
    row = {"family": "openimages:abcd", "boxes": [box]}
    assert occlusion(row, {})[0] == BUCKETS[2]
    assert occlusion(row, {"abcd": [(box, False, True)]}) == (BUCKETS[0], ["unoccluded"], ["truncated"])
    assert occlusion(row, {"abcd": [(box, True, False)]})[0] == BUCKETS[1]
    assert occlusion(row, {"abcd": [(box, True, False), (box, False, False)]})[0] == BUCKETS[2]
