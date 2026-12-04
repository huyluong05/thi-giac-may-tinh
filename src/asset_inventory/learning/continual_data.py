"""Prepare training and benchmark inputs from an immutable Phase 03 snapshot."""

from collections import Counter
from pathlib import Path

import yaml

from asset_inventory.config import CLASS_NAMES
from asset_inventory.learning.authorized_sources import OPEN_LICENSES, SHA
from asset_inventory.learning.continual_policy import benchmark_coverage, LearningPolicy
from asset_inventory.learning.dataset_audit import labels
from asset_inventory.learning.dataset_builder import DatasetBuilder, encode, sha
from asset_inventory.learning.dataset_sources import read_json
from asset_inventory.learning.knowledge_adapters import LICENSES, license_id


def snapshot(root: Path, digest: str, *, verify: bool) -> tuple[dict, dict, dict]:
    """Require a recorded deep audit and revalidate selected bytes before executing."""
    info = read_json(root/"version.json")
    raw = (root/"manifest.json").read_bytes()
    if sha(raw)!=digest or info["manifest_sha256"]!=digest or info["id"]!=root.name:
        raise ValueError("Snapshot identity changed")
    manifest = read_json(root/"manifest.json")
    if manifest["schema"]!=2 or manifest["id"]!=root.name or {int(k):v for k,v in manifest["classes"].items()}!=CLASS_NAMES:
        raise ValueError("Snapshot class mapping or schema is invalid")
    lineage=manifest.get("baseline_training_manifest_sha256")
    if not isinstance(lineage,str) or len(lineage)!=64 or any(char not in "0123456789abcdef" for char in lineage):
        raise ValueError("Dataset snapshot lacks verified baseline training provenance")
    for name in ("audit","training_plan"):
        if sha((root/(name+".json")).read_bytes())!=manifest[name+"_sha256"]:
            raise ValueError("Snapshot evidence changed")
    audit = read_json(root/"audit.json")
    if (manifest["quality_gate"] not in ("DATASET_READY","DATASET_READY_WITH_WARNINGS") or not audit["deep"]
            or audit["unresolved"] or any(issue["severity"]=="CRITICAL" for issue in audit["issues"])):
        raise ValueError("Snapshot quality or leakage audit failed")
    if verify:
        DatasetBuilder._verify_snapshot(root,info)
    return manifest, read_json(root/"training_plan.json"), audit


def fold_records(root: Path, manifest: dict) -> dict[str,list[dict]]:
    """Check provenance boundaries and use actual ground-truth classes."""
    folds = {role:[] for role in ("train","regression","real_validation","final_holdout","historical_test")}
    groups, digests, paths = {}, {}, set()
    for row in manifest["records"]:
        role, image, label = row["split"], root/row["image"], root/row["label"]
        if role not in folds or not image.resolve().is_relative_to(root) or not label.resolve().is_relative_to(root):
            raise ValueError("Dataset path or role is invalid")
        if image in paths or label in paths:
            raise ValueError("Duplicate dataset path")
        paths.update((image,label))
        for key, seen in (("independent_source_group",groups),("image_sha256",digests)):
            if not row[key] or seen.setdefault(row[key],role)!=role:
                raise ValueError("Dataset contains a cross-split source or image")
        truth = labels(label.read_bytes())
        if len(truth)!=row["boxes"] or (not truth and not row["negative"]):
            raise ValueError("Ground truth changed")
        if row["origin"]=="trusted":
            if (role not in ("train","real_validation","final_holdout")
                    or row.get("label_provenance")!="TRUSTED_IMPORTED_GROUND_TRUTH"
                    or not row.get("trusted_bundle") or not SHA.fullmatch(row.get("trusted_grant") or "")
                    or row.get("trusted_license") not in OPEN_LICENSES|{"INTERNAL-AUTHORIZED"}
                    or role!="train" and (not row.get("evaluation_domain") or not truth)):
                raise ValueError("Unauthorized trusted source provenance")
        if row.get("label_provenance")=="AUTO_ACCEPTED_PSEUDO_LABEL" or row["origin"]=="pseudo":
            if role!="train" or row["origin"]!="pseudo" or not truth or row["negative"] or (
                row.get("label_provenance")!="AUTO_ACCEPTED_PSEUDO_LABEL" or not row.get("suggestion")
                or row.get("prediction_model")!=manifest.get("baseline_model_sha256")):
                raise ValueError("Invalid pseudo label provenance or split")
        if row["origin"]=="external":
            evidence=row.get("external_evidence") or {}
            kind=evidence.get("state")
            if (role!="train" or not truth or row["negative"] or row.get("negative_annotation_coverage")!=[False]*len(CLASS_NAMES)
                    or kind not in ("SOURCE_ANNOTATED_LABEL","EXTERNAL_PSEUDO_LABEL") or row.get("label_provenance")!=kind
                    or not all(evidence.get(key) for key in ("source","source_id","creator","download","landing","identity"))
                    or evidence.get("license") not in LICENSES or license_id(evidence.get("license_url"))!=evidence["license"]
                    or not SHA.fullmatch(evidence.get("original_sha256") or "")
                    or any(evidence.get(key)!=row[key] for key in ("image_sha256","label_sha256"))
                    or (kind=="SOURCE_ANNOTATED_LABEL" and evidence.get("annotation_license")!="CC-BY-4.0")
                    or (kind=="EXTERNAL_PSEUDO_LABEL" and (not evidence.get("calibration")
                        or evidence.get("teacher")!=manifest.get("baseline_model_sha256")
                        or not SHA.fullmatch(evidence.get("secondary_teacher") or "")
                        or not SHA.fullmatch(evidence.get("secondary_calibration") or "")
                        or evidence["secondary_teacher"]==evidence["teacher"]))):
                raise ValueError("External label is ineligible for supervised replay")
        folds[role].append({**row,"ground_truth":dict(Counter(CLASS_NAMES[box[0]] for box in truth)),
                            "object_size_counts":dict(Counter("small" if box[3]*box[4]<=.01 else
                                                             "medium" if box[3]*box[4]<=.10 else "large" for box in truth)),
                            "small":any(box[3]*box[4]<=.01 for box in truth)})
    train=folds["train"]
    supplemental=[row for row in train if row["origin"] in ("pseudo","external")]
    if supplemental:
        cap=manifest.get("build_options",{}).get("pseudo_fraction",0)
        if not 0<cap<=.15 or len(supplemental)/len(train)>cap or not any(row["origin"]=="historical" for row in train):
            raise ValueError("Pseudo label share exceeds the trusted replay budget")
    return folds


def benchmark_missing(folds: dict, policy: LearningPolicy, *, experimental=False) -> list[str]:
    roles = ("real_validation",) if experimental else ("real_validation","final_holdout")
    missing = [role for role in roles if not all(row["sufficient"] for row in
               benchmark_coverage(folds[role],policy.benchmark_objects,policy.benchmark_groups).values())]
    if not all(row["objects"] for row in benchmark_coverage(folds["regression"],1,1).values()):
        missing.append("regression")
    train = folds["train"]
    if {name for row in train if row["origin"]=="historical" for name in row["ground_truth"]}!=set(CLASS_NAMES.values()):
        missing.append("historical_replay")
    if not any(row["origin"] in ("camera","trusted") and row["negative"] for row in train):
        missing.append("confirmed_negative")
    return missing


def write_fold_config(folder: Path, root: Path, train: list[dict], val: list[dict], name: str) -> Path:
    """Generate explicit file lists so extra workspace images cannot enter a run."""
    for kind, rows in (("train",train),("val",val)):
        (folder/f"{name}-{kind}.txt").write_text(
            "".join((root/row["image"]).as_posix()+"\n" for row in rows),encoding="utf-8")
    config = folder/f"{name}.yaml"
    config.write_text(yaml.safe_dump({"path":folder.as_posix(),"train":f"{name}-train.txt",
                                     "val":f"{name}-val.txt","nc":len(CLASS_NAMES),"names":CLASS_NAMES}),encoding="utf-8")
    return config


def holdout_identity(rows: list[dict]) -> str:
    """Keep the holdout identity stable even if the rest of the snapshot changes."""
    return sha(encode(sorted((row["image_sha256"],row["label_sha256"]) for row in rows)))


def holdout_members(rows: list[dict]) -> set[str]:
    """Identify exact images, connected groups and declared sources across snapshots."""
    return {key for row in rows for key in (
        "image:" + row["image_sha256"], "group:" + row["independent_source_group"],
        *("source:" + link for link in row["source_links"]),
    )}
