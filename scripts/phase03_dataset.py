"""Inspect or build immutable Phase 03 datasets without starting training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from asset_inventory.config import project_path
from asset_inventory.learning.dataset_builder import BuildOptions, DatasetBuilder, encode
from asset_inventory.server.config import Settings
from asset_inventory.server.services.annotations import AnnotationService
from asset_inventory.server.services.camera import CameraService
from asset_inventory.server.services.inference import InferenceService


def write_reports(report: dict) -> None:
    """Export observed counts with coverage explicitly stated for metadata plans."""
    folder=project_path("reports/continual_learning/phase_03")
    folder.mkdir(parents=True,exist_ok=True)
    audit=report["audit"]
    reports={
        "dataset_audit":{key:audit[key] for key in ("deep","issues","verified_files","relations")},
        "source_group_report":{"source_groups":audit["source_groups"],"duplicate_groups":audit["duplicate_groups"],
                               "verification":"byte_and_perceptual" if audit["deep"] else "manifest_identity_only",
                               "historical_lineage":report["historical_lineage"],"camera":report["camera"]},
        "leakage_report":{"deep":audit["deep"],"unresolved":audit["unresolved"],"metadata_collisions":audit["metadata_collisions"],
                          "serving_model_previous_exposure":report["benchmark"]["baseline_exposure"],
                          "verified_selected_collisions":audit["collisions"] if audit["deep"] else None,
                          "quarantined":audit["quarantined"]},
        "class_distribution":report["distribution"],"replay_comparison":report["replay_comparison"],
        "training_readiness":report["readiness"],"training_plan":report["training_plan"],
        "provenance":{"historical":report["source"],"historical_manifest_sha256":report["historical_manifest_sha256"],
                      "catalog_counts":report["catalog_counts"],"baseline":report["baseline"],"running_training":report["running_training"],
                      "field_benchmark":report["benchmark"],"quality_gate":report["quality_gate"],"version":report["version"]}}
    for key,data in reports.items():
        (folder/(key+".json")).write_bytes(encode(data))


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("sources","dry-run","audit","build","verify"))
    parser.add_argument("--source",choices=("main-v4","main-v1","standard-v2"),default="main-v4")
    parser.add_argument("--strategy",choices=("auto","full","balanced","targeted"),default="auto")
    parser.add_argument("--mode",choices=("fast","balanced","max_quality"),default="balanced")
    parser.add_argument("--budget",type=int,default=2000)
    parser.add_argument("--hours",type=float,default=72)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--legacy-overlap",choices=("block","quarantine"),default="block")
    parser.add_argument("--session",action="append",default=[])
    parser.add_argument("--version")
    parser.add_argument("--write-reports",action="store_true")
    args=parser.parse_args()
    settings=Settings.from_env()
    builder=DatasetBuilder(AnnotationService(CameraService(InferenceService(settings))),staging=settings.dataset_staging)
    if args.action=="sources":
        print(json.dumps(builder.sources(),ensure_ascii=False,indent=2))
        return
    if args.action=="verify":
        if not args.version:
            parser.error("--version is required for verify")
        print(json.dumps(builder.verify(args.version),ensure_ascii=False,indent=2))
        return
    options=BuildOptions(source=args.source,strategy=args.strategy,budget=args.budget,seed=args.seed,
                         hours=args.hours,mode=args.mode,sessions=args.session,legacy_overlap=args.legacy_overlap)
    report=builder.prepare(options,deep=args.action=="audit",materialize=args.action=="build")
    if args.write_reports:
        write_reports(report)
    fields=("quality_gate","source","readiness","training_plan","camera","version")
    print(json.dumps({key:report[key] for key in fields},ensure_ascii=False,indent=2))
    if args.action=="build" and not report["version"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()
