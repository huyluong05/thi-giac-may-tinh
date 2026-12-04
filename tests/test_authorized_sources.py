"""Exercise approved source discovery through the managed learning lifecycle."""

from hashlib import sha256
from pathlib import Path

import pytest

from asset_inventory.config import CLASS_NAMES
from asset_inventory.learning.authorized_sources import ROOT, discover, grants_current
from asset_inventory.learning.continual_policy import LearningPolicy
from asset_inventory.learning.continual_store import read, write
from asset_inventory.learning.dataset_builder import BuildOptions
from tests.test_continual_engine import fixture_worker, hardware, make_engine, wait_for
from tests.test_dataset_phase03 import phase03, pixels


def annotations(repetitions: int) -> bytes:
    """Return separated boxes covering every configured class."""
    return "".join(f"{cid} {(.04+cid*.09):.4f} {(.08+index*.14):.4f} .03 .04\n"
                   for cid in CLASS_NAMES for index in range(repetitions)).encode()


def put_bundle(root: Path, name: str, samples: list[tuple[str,int,bool]], *, kind: str="field") -> dict:
    """Register a local fixture with independent physical source groups."""
    base=root/ROOT
    folder=base/name
    folder.mkdir(parents=True)
    records=[]
    for role,seed,negative in samples:
        image,label=folder/f"{seed}.png",folder/f"{seed}.txt"
        image_bytes,label_bytes=pixels(seed),b"" if negative else annotations(5)
        image.write_bytes(image_bytes)
        label.write_bytes(label_bytes)
        record={"image":image.name,"label":label.name,"split":role,"source_group":f"scene-{seed}",
                "image_sha256":sha256(image_bytes).hexdigest(),"label_sha256":sha256(label_bytes).hexdigest(),
                "label_provenance":"trusted_ground_truth"}
        if negative:
            record["negative"]="background"
        records.append(record)
    manifest=folder/"manifest.json"
    write(manifest,{"schema":1,"classes":list(CLASS_NAMES.values()),"records":records})
    entry={"id":name,"manifest":f"{name}/manifest.json","manifest_sha256":sha256(manifest.read_bytes()).hexdigest(),
           "roles":sorted({role for role,_,_ in samples}),"license":"INTERNAL-AUTHORIZED",
           "authorization":"fixture agreement","source_namespace":"asset-studio-fixture",
           "kind":kind,"evaluation_domain":"office"}
    catalog=base/"catalog.json"
    config=read(catalog,{"schema":1,"sources":[]})
    config["sources"].append(entry)
    write(catalog,config)
    return entry


def test_only_pinned_and_permitted_sources_are_used(tmp_path):
    good=put_bundle(tmp_path,"allow",[("train",301,False),("train",303,False)])
    put_bundle(tmp_path,"public-test",[("real_validation",302,False)],kind="public")
    put_bundle(tmp_path,"changed",[("train",304,False)])
    changed=tmp_path/ROOT/"changed/manifest.json"
    changed.write_bytes(changed.read_bytes()+b" ")
    (tmp_path/ROOT/"allow/303.txt").write_bytes(b"0 .5 .5 .5 .5\n")
    found=discover(tmp_path)
    assert len(found.rows)==1 and found.rows[0].trusted_bundle=="allow"
    assert found.sources[0]["quarantined"]==1
    assert {item["reason"] for item in found.sources if item["status"]=="rejected"}=={
        "benchmark_domain_unverified","manifest_checksum_mismatch"}
    assert grants_current(tmp_path,found.grants)
    write(tmp_path/ROOT/"catalog.json",{"schema":1,"sources":[{**good,"license":"unlicensed"}]})
    assert not grants_current(tmp_path,found.grants)
    assert not discover(tmp_path).rows


def test_same_image_with_inconsistent_annotations_is_quarantined(phase03):
    _, builder, _=phase03
    for bundle in ("first","second"):
        put_bundle(builder.root,bundle,[("train",2022,False)])
    catalog=builder.root/ROOT/"catalog.json"
    config=read(catalog)
    manifest=catalog.parent/config["sources"][1]["manifest"]
    other=read(manifest)
    replacement=b"0 .5 .5 .4 .4\n"
    (manifest.parent/other["records"][0]["label"]).write_bytes(replacement)
    other["records"][0]["label_sha256"]=sha256(replacement).hexdigest()
    write(manifest,other)
    config["sources"][1]["manifest_sha256"]=sha256(manifest.read_bytes()).hexdigest()
    write(catalog,config)
    assert len(discover(builder.root).rows)==2
    assert builder.completion(BuildOptions())["readiness"]["verified_train"]==0
    excluded=builder.prepare(BuildOptions())["audit"]["quarantined"]
    assert sum(reason=="authorized_source_conflicting_annotations" for reason in excluded.values())==2


def test_group_cannot_be_split_across_registered_bundles(phase03):
    _, builder, _=phase03
    put_bundle(builder.root,"train-data",[("train",2025,False)])
    entry=put_bundle(builder.root,"hold-data",[("final_holdout",2026,False)])
    manifest=builder.root/ROOT/entry["manifest"]
    data=read(manifest)
    data["records"][0]["source_group"]="scene-2025"
    write(manifest,data)
    catalog=builder.root/ROOT/"catalog.json"
    config=read(catalog)
    config["sources"][1]["manifest_sha256"]=sha256(manifest.read_bytes()).hexdigest()
    write(catalog,config)
    report=builder.prepare(BuildOptions())
    assert report["readiness"]["verified_train"]==0
    assert sum(reason=="authorized_source_cross_split" for reason in report["audit"]["quarantined"].values())==2


@pytest.mark.parametrize("revoke",[False,True])
def test_registered_sources_run_a_round_and_retire_holdout(phase03,monkeypatch,revoke):
    client,builder,records=phase03
    regression=next(row for row in records if row["split"]=="val")
    raw=annotations(1)
    Path(regression["label"]).write_bytes(raw)
    regression.update(label_sha256=sha256(raw).hexdigest(),boxes=[
        [cid,.04+cid*.09,.08,.03,.04] for cid in CLASS_NAMES])
    write(builder.root/"data/work/main_merged_train10_v4/manifest.json",{"records":records})
    put_bundle(builder.root,"field-a",[
        ("train",2020,False),("train",2021,True),
        ("real_validation",2030,False),("real_validation",2031,False),
        ("final_holdout",2040,False),("final_holdout",2041,False)])
    monkeypatch.setattr(LearningPolicy,"new_target",property(lambda self:2))
    monkeypatch.setattr("asset_inventory.learning.dataset_builder.run_telemetry",
                        lambda _:{"observed_epoch_seconds":32,"train_images":25,"imgsz":640,"batch":2})
    engine=make_engine(client,builder,launch=fixture_worker,inspection=lambda _:hardware())
    policy=LearningPolicy(enabled=True,auto_promote=True,minimum_groups=2,benchmark_groups=2,
                          benchmark_objects=10,mode="fast")
    engine.settings(policy)
    initial=builder.completion(engine._options(policy))
    assert initial["readiness"]["verified_train"]==2 and initial["readiness"]["camera_train"]==0
    if revoke:
        wait_for(engine,lambda:bool(engine.store.rounds()))
        write(builder.root/ROOT/"catalog.json",{"schema":1,"sources":[]})
        wait_for(engine,lambda:engine.store.rounds()[0]["state"]=="CANCELLED")
        assert engine.store.rounds()[0]["reason"]=="source_authorization_changed"
        assert engine.release.weights.read_bytes()==b"isolated detector fixture"
        return
    wait_for(engine,lambda:any(row["state"]=="COMPLETED" for row in engine.store.rounds()))
    round_job=engine.store.rounds()[0]
    manifest=read(Path(round_job["dataset_path"])/"manifest.json")
    assert len([row for row in manifest["records"] if row["origin"]=="trusted"])==6
    assert round_job["research"]["method"]=="balanced"
    assert len(round_job["research"]["signature"])==64
    assert engine.release.weights.read_bytes()==b"fixture candidate model version"
    retired=builder.completion(engine._options(policy))
    assert retired["opened_holdouts_excluded"]==2
    assert "holdout_class_coverage" in retired["readiness"]["missing"]
    put_bundle(builder.root,"field-b",[("final_holdout",2050,False),("final_holdout",2051,False)])
    refreshed=builder.completion(engine._options(policy))
    assert refreshed["opened_holdouts_excluded"]==2
    assert "holdout_class_coverage" not in refreshed["readiness"]["missing"]
