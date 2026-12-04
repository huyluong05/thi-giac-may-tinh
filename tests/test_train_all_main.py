"""The all-dataset command must protect held-out aliases and preserve authoritative labels."""
from scripts.train_all_main import select_training, family_tokens


def test_nonstandard_image_folder_reads_explicit_label_without_writing_source_cache(tmp_path) -> None:
    from PIL import Image
    from ultralytics.cfg import DEFAULT_CFG
    from asset_inventory.config import CLASS_NAMES
    from scripts.train_all_main import dataset_class
    image = tmp_path/"images_verified"/"photo.jpg"
    label = tmp_path/"annotations_verified"/"photo.txt"
    image.parent.mkdir(); label.parent.mkdir()
    Image.new("RGB", (640, 480), "white").save(image)
    label.write_text("2 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    cls = dataset_class({str(image.resolve()): str(label)})
    dataset = cls(img_path=str(image.parent), imgsz=640, batch_size=1, augment=False,
                  hyp=DEFAULT_CFG, cache=None, rect=False, stride=32, task="detect",
                  data={"names": CLASS_NAMES, "nc": 10, "channels": 3}, cache_root=tmp_path/"cache")
    assert dataset.label_files == [str(label)]
    assert dataset.labels[0]["cls"].tolist() == [[2.0]]
    assert list((tmp_path/"cache").glob("*.cache"))
    assert not list(image.parent.glob("*.cache"))


def row(image: str, split: str, digest: str, tokens: list[str], priority: int = 20) -> dict:
    return {"image": image, "split": split, "image_sha256": digest, "tokens": tokens, "priority": priority}


def test_holdout_protection_propagates_across_aliases_and_exact_copies() -> None:
    rows = [row("test.jpg", "test", "test", ["original"]),
            row("resized.jpg", "train", "resized", ["original", "exported"]),
            row("crop.jpg", "train", "crop", ["exported"]),
            row("identical.jpg", "train", "test", ["unrelated_name"]),
            row("safe.jpg", "train", "safe", ["safe"])]
    kept, removed = select_training(rows, set())
    assert [r["image"] for r in kept] == ["safe.jpg"]
    assert len(removed) == 3
    assert all(r["reason"] == "heldout_family_pixels_or_semantic_quarantine" for r in removed)


def test_pixel_duplicates_keep_authoritative_labels_without_sampling_other_photos() -> None:
    rows = [row("old.jpg", "train", "same", ["old"], 20),
            row("reviewed.jpg", "train", "same", ["reviewed"], 100),
            row("other.jpg", "train", "other", ["other"], 20)]
    kept, removed = select_training(rows, set())
    assert {r["image"] for r in kept} == {"reviewed.jpg", "other.jpg"}
    assert removed == [{"image": "old.jpg", "reason": "duplicate_pixels_prefer_authoritative_labels"}]


def test_review_quarantine_cannot_be_undone_by_loading_an_older_export() -> None:
    rows = [row("reviewed.jpg", "train", "reviewed", ["quarantine", "original"]),
            row("old.jpg", "train", "old", ["original"])]
    assert not select_training(rows, {"quarantine"})[0]
    tokens = family_tokens({"image": "other.jpg", "source_image": "coco_000000000123.jpg", "group_id": "source_group"})
    assert "family:coco:000000000123" in tokens
    assert "group_id:source_group" in tokens


def test_prepare_reads_every_training_image_and_freezes_the_verified_union(tmp_path, monkeypatch) -> None:
    import pytest
    import yaml
    from PIL import Image
    from asset_inventory.config import CLASS_NAMES
    from scripts import train_all_main as module
    root = tmp_path/"datasets"/"canonical"
    paths = {}
    for split, color in (("train", "white"), ("val", "black"), ("test", "red")):
        image = root/"images"/split/(split+".jpg")
        label = root/"labels"/split/(split+".txt")
        image.parent.mkdir(parents=True); label.parent.mkdir(parents=True)
        Image.new("RGB", (64, 64), color).save(image)
        label.write_text("".join(f"{cid} 0.5 0.5 0.5 0.5\n" for cid in CLASS_NAMES), encoding="utf-8")
        paths[split] = [image]
    config = root/"data.yaml"
    config.write_text(yaml.safe_dump({"names": CLASS_NAMES, **{s: str(root/"images"/s) for s in paths}}), encoding="utf-8")
    monkeypatch.setattr(module, "project_path", lambda value: tmp_path/value)
    monkeypatch.setattr(module, "dataset_configs", lambda: ([config], []))
    monkeypatch.setattr(module, "load_splits", lambda value: ({"names": CLASS_NAMES}, paths))
    run = "all_datasets_test"
    manifest = module.prepare(run)
    assert manifest["train_images"] == 1
    assert set(manifest["class_images"].values()) == {1}
    assert manifest["training_subset_limit"] is None
    assert all(r["split"] == "train" for r in manifest["records"])
    assert module.prepare(run)["train_images"] == 1
    (root/"labels/train/train.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Frozen union changed"):
        module.prepare(run)
