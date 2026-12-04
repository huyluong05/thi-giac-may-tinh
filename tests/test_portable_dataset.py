"""Verify that release datasets remain usable after moving the workspace."""

import yaml

from asset_inventory.config import CLASS_NAMES
from asset_inventory.learning import dataset_io
from scripts.portable_dataset import prepare


def test_rebase_foreign_manifest_and_write_relative_yolo_lists(tmp_path,monkeypatch):
    monkeypatch.setattr(dataset_io,"PROJECT_ROOT",tmp_path)
    data=tmp_path/"data/example"
    image=data/"images/object.jpg"
    label=data/"labels/object.txt"
    image.parent.mkdir(parents=True)
    label.parent.mkdir()
    image.write_bytes(b"fixture")
    label.write_text("0 .5 .5 .2 .2",encoding="utf-8")
    original="Z:/old-machine/source/data/example/images/object.jpg\n"
    (data/"train.txt").write_text(original,encoding="utf-8")
    (data/"val.txt").write_text(original,encoding="utf-8")
    config=data/"data.yaml"
    config.write_text(yaml.safe_dump({"names":CLASS_NAMES,"train":"train.txt","val":"val.txt"}),encoding="utf-8")
    output=tmp_path/"outputs/local-config"
    assert prepare(config,output)=={"train":1,"val":1,"test":0}
    assert (data/"train.txt").read_text(encoding="utf-8")==original
    generated=(output/"train.txt").read_text(encoding="utf-8")
    assert generated=="./../../data/example/images/object.jpg\n"
    assert dataset_io.load_splits(output/"data.yaml")[1]["val"]==[image]
