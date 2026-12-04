"""Version approved camera and replay data without changing its source files."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import shutil
from sqlite3 import Connection
from typing import Annotated, Literal
from types import SimpleNamespace
from uuid import uuid4

from pydantic import Field
import yaml

from asset_inventory.config import CLASS_NAMES, project_path
from asset_inventory.learning.authorized_sources import discover, grants_current
from asset_inventory.learning.completion import CollectionGoals, coverage, review_queue
from asset_inventory.learning.dataset_audit import MAX_IMAGE_BYTES, MAX_LABEL_BYTES, audit, contained_file, distribution, labels
from asset_inventory.learning.dataset_io import sha256 as file_digest
from asset_inventory.learning.dataset_sources import CATALOG, Sample, camera_samples, field_entries, history, read_json, split_paths, verify_mapping
from asset_inventory.learning.replay import priorities, replay
from asset_inventory.learning.training_plan import baseline, plan, resources, run_telemetry
from asset_inventory.runtime.json_files import encode, utc
from asset_inventory.server.api.annotation_schemas import EditBox
from asset_inventory.server.api.camera_schemas import CameraID, CollectionConfig, StartSession
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.api.schemas import Contract
from asset_inventory.server.services.annotation_quality import yolo_labels
from asset_inventory.server.services.annotations import AnnotationService
from asset_inventory.server.services.learning import LearningService

VersionID = Annotated[str, Field(pattern=r"^round-[a-f0-9]{20}$")]
HistoricalID = Literal["main-v4","main-v1","standard-v2"]
HARD_CONDITIONS={"far","low_light","backlit","partially_occluded","oblique_left","oblique_right","missed","wrong_class"}


class BuildOptions(Contract):
    source: HistoricalID = "main-v4"
    sessions: list[CameraID] = Field(default_factory=list,max_length=100)
    strategy: Literal["auto","full","balanced","targeted","hard","class_aware","domain"] = "auto"
    priority_classes: list[Literal["chair","table","computer","monitor","keyboard","mouse","printer","fan","projector","cabinet"]] = Field(default_factory=list,max_length=10)
    budget: Annotated[int,Field(ge=10,le=40000)] = 2000
    seed: Annotated[int,Field(ge=0,le=2147483647)] = 42
    mode: Literal["fast","balanced","max_quality"] = "balanced"
    hours: Annotated[float,Field(gt=0,le=168)] = 72
    legacy_overlap: Literal["block","quarantine"] = "block"
    collection_goals: CollectionGoals | None = None
    pseudo_ids: list[CameraID] = Field(default_factory=list,max_length=250)
    pseudo_fraction: float = Field(default=.05,ge=0,le=.15)
    external_ids: list[CameraID] = Field(default_factory=list,max_length=60)
    external_evidence_token: str | None = Field(default=None,pattern=r"^[a-f0-9]{64}$")


def sha(data: bytes) -> str:
    return sha256(data).hexdigest()


class DatasetBuilder:
    """Use one audit/selection path for CLI and web builds."""

    def __init__(self, annotations: AnnotationService, root: Path | None=None, staging: Path | None=None,
                 minimum_camera: int=300, minimum_groups: int=3, *,
                 collection_goals: CollectionGoals | None=None, minimum_class_groups: int=2, passive=None):
        self.annotations=annotations
        self.passive=passive
        self.knowledge=None
        self.allowed_external_sources=lambda:[]
        self.opened_holdouts=lambda:set()
        self.root=(root or project_path(".")).resolve()
        requested=staging or self.root/"data/continual_learning"
        self.staging=requested.resolve()
        if requested.is_symlink() or self.staging==self.root or not self.staging.is_relative_to(self.root) and staging is None:
            raise ValueError("Dataset staging requires a separate local directory")
        protected=[self.root/name for name in ("models","datasets","real_world_eval","runs","data/merged_assets_10","data/work",
                                                "data/final_standard_v2","data/final","data/camera_collected")]
        protected.append(annotations.store.path.parent)
        if any(self.staging.is_relative_to(path) or path.is_relative_to(self.staging) for path in protected):
            raise ValueError("Dataset staging overlaps protected data")
        self.minimum_camera=minimum_camera
        self.minimum_groups=minimum_groups
        self.collection_goals=collection_goals or CollectionGoals()
        self.minimum_class_groups=minimum_class_groups

    def sources(self) -> dict:
        sessions=self.annotations.sessions() if self.annotations.store.path.is_file() else []
        available=[]
        for key,(folder,name) in CATALOG.items():
            path=self.root/folder
            available.append({"id":key,"config":folder+"/data.yaml","available":(path/name).is_file() and (path/"data.yaml").is_file()})
        return {"historical":available,"sessions":sessions,"model":baseline(self.root),"training":run_telemetry(self.root),
                "resources":resources(self.staging),"versions":self.versions()}

    def import_field(self) -> dict:
        """Import original local field photos as pending holdout candidates."""
        entries,summary=field_entries(self.root)
        if not entries:
            raise ApiError(409,"dataset_field_empty","No field photographs are available in the registered folder")
        signature=sorted((row.image.name,row.image.stat().st_size,row.image.stat().st_mtime_ns) for row in entries)
        identifier=sha(encode(["real-world-eval-holdout-v1",signature]))[:32]
        props=StartSession(request_id=identifier,name="Real-world field reference",mode="smart",source="field-reference",
                           consent=True,collection_split="holdout",location="real-world-eval field references",
                           config=CollectionConfig(min_side=64,blur_floor=3,brightness_floor=3))
        self.annotations.camera.start(props)
        outcomes=[]
        for row in entries:
            path=row.image
            try:
                raw=contained_file(path,self.root,self.annotations.camera.max_frame_bytes)
                receipt=self.annotations.camera.capture(identifier,SimpleNamespace(file=BytesIO(raw)),
                    frame_id="field-"+sha(path.name.encode()+raw)[:32],prediction_id=None,condition=None,hint="object",trigger="manual")
                outcomes.append({"image":path.name,"outcome":receipt["outcome"],"sample_id":(receipt["sample"] or {}).get("id")})
            except (ValueError,OSError,ApiError) as error:
                outcomes.append({"image":path.name,"outcome":"excluded","reason":error.detail["code"] if isinstance(error,ApiError)
                                 else "image_unreadable_or_oversize"})
        self.annotations.camera.control(identifier,"end")
        return {"session_id":identifier,"photos":summary["images"],"outcomes":outcomes}

    def completion(self, options: BuildOptions) -> dict:
        """Read the review queue and collection goals without scanning the replay pool."""
        store=self.annotations.store
        with (store.connection() if store.path.is_file() else nullcontext()) as connection:
            if connection:
                connection.execute("BEGIN")
                learning=LearningService(self.annotations)
                entries=learning.entries(connection)
                groups,_=learning.groups(entries)
                samples,camera=camera_samples(self.annotations,connection,set(options.sessions))
            else:
                entries,groups=[],{}
                samples,camera=[],{"source_conflicts":{},"excluded":{},"pending":0}
            queue=review_queue(self.root,entries,groups)
        directory,manifest=CATALOG[options.source]
        source=self.root/directory
        cfg=source/"data.yaml"
        try:
            data=verify_mapping(cfg)
            catalog_counts={role:len(split_paths(cfg,data,fold,root=self.root)) for role,fold in
                            (("train","train"),("regression","val"),("historical_test","test"))}
            fingerprint=file_digest(source/manifest)
        except (OSError,ValueError,KeyError,TypeError) as error:
            raise ApiError(422,"dataset_invalid_source","Registered dataset or class mapping failed validation") from error
        identity=baseline(self.root)
        identity["source_manifest_sha256"]=self._baseline_manifest(identity)[1]
        hardware=resources(self.staging)
        conflicts=camera["source_conflicts"]
        eligible=[row for row in samples if groups[row.id] not in conflicts]
        registry=discover(self.root)
        retired=self.opened_holdouts()
        discovered=eligible+registry.rows
        imported_conflicts=[]
        if registry.rows:
            metadata,_=audit(discovered,None,deep=False)
            groups=metadata["group_assignments"]
            discovered,imported_conflicts=self.separate(discovered,metadata,{},legacy_overlap=options.legacy_overlap)
            rejected={identifier for conflict in imported_conflicts for ids in conflict["splits"].values() for identifier in ids}
            discovered=[row for row in discovered if row.id not in rejected]
        eligible=discovered
        opened=self._spent_holdouts(eligible,groups,retired)
        eligible=[row for row in eligible if row.id not in opened]
        collection=coverage(eligible,groups,options.collection_goals or self.collection_goals,self.minimum_class_groups)
        train=[row for row in eligible if row.split=="train"]
        by_role={row["name"]:row["splits"] for row in collection["classes"]}
        val_missing=[name for name,splits in by_role.items() if not splits["real_validation"]["images"]]
        holdout_missing=[name for name,splits in by_role.items() if not splits["final_holdout"]["images"]]
        missing=["collection_goals_"+role for role in collection["missing_by_split"]]
        if not any(row.negative for row in train):
            missing.append("confirmed_training_negatives")
        if not catalog_counts["regression"]:
            missing.append("historical_regression_missing")
        if val_missing:
            missing.append("independent_validation_class_coverage")
        if holdout_missing:
            missing.append("holdout_class_coverage")
        issues=[{"severity":"INFO","code":"byte_audit_not_run"}]
        if camera["excluded"].get("benchmark_source_unverified"):
            issues.append({"severity":"WARNING","code":"benchmark_source_unverified"})
        if camera["excluded"].get("reviewed_image_missing"):
            issues.append({"severity":"CRITICAL","code":"reviewed_camera_image_missing"})
        if not identity["valid"]:
            issues.append({"severity":"CRITICAL","code":"invalid_model_registry"})
        elif not identity["source_manifest_sha256"]:
            issues.append({"severity":"CRITICAL","code":"serving_train_manifest_unavailable"})
        gate=("LEAKAGE_DETECTED" if conflicts or imported_conflicts else "DATASET_REJECTED" if any(row["severity"]=="CRITICAL" for row in issues)
              else "INSUFFICIENT_DATA" if missing and not camera["pending"] else "REVIEW_REQUIRED")
        readiness={"status":"AUDIT_FAILED" if gate in ("LEAKAGE_DETECTED","DATASET_REJECTED") else
                   "WAITING_FOR_REVIEW" if camera["pending"] else "WAITING_FOR_DATA" if missing else "REQUIRES_BYTE_AUDIT",
                   "publication_missing":missing,"missing":list(missing),"resources":hardware,
                   "camera_train":sum(row.origin=="camera" for row in train),
                   "camera_train_groups":len({groups[row.id] for row in train if row.origin=="camera"}),
                   "verified_train":len(train),"verified_train_groups":collection["sources_by_split"]["train"],
                   "real_validation_missing_classes":val_missing,"holdout_missing_classes":holdout_missing}
        if hardware["gpu"]["state"]!="available" or (hardware["gpu"].get("free_mib") or 0)<3072:
            readiness["missing"].append("gpu_busy_or_insufficient_vram")
        unresolved=[{"group":group,"splits":roles,"reason":"camera_source_policy_conflict"} for group,roles in conflicts.items()]+imported_conflicts
        return {"source":options.source,"baseline":identity,"running_training":run_telemetry(self.root),"catalog_counts":catalog_counts,
                "quality_gate":gate,"readiness":readiness,"camera":camera,"collection":collection,"queue":queue,
                "train_revisions":sorted((row.id,row.revision) for row in train),
                "authorized_source_token":registry.token,"authorized_sources":registry.sources,
                "holdout_retirement_token":sha(encode(sorted(retired))) if retired else None,
                "opened_holdouts_excluded":len(opened),
                "historical_manifest_sha256":fingerprint,"camera_revision_token":self._revision_token(samples),
                "versions":self.versions(),"audit":{"scope":"collection_metadata","issues":issues,"unresolved":unresolved[:30],
                                                   "unresolved_count":len(unresolved),"quarantined_count":0}}

    @staticmethod
    def _revision_token(samples: list[Sample]) -> str:
        return sha(encode(sorted((row.id,row.revision) for row in samples)))

    @staticmethod
    def _spent_holdouts(rows, groups, retired, verified=None) -> set[str]:
        """Retire already opened confirmation groups without deleting their artifacts."""
        found=set()
        for row in rows:
            if row.split!="final_holdout":
                continue
            digest=verified[row.id].image if verified and row.id in verified else row.image_sha256
            keys={"image:"+str(digest),"group:"+groups[row.id],*("source:"+link for link in row.links)}
            if not retired.isdisjoint(keys):
                found.add(groups[row.id])
        return {row.id for row in rows if row.split=="final_holdout" and groups[row.id] in found}

    def load(self, row: Sample, connection: Connection | None) -> tuple[bytes,bytes | None]:
        if row.origin=="external":
            if not self.knowledge:
                raise ValueError("external_source_unavailable")
            return self.knowledge.load(row)
        if row.origin=="pseudo":
            sample=self.passive.record(row.id.removeprefix("passive:")) if self.passive else None
            if (not sample or sample["teacher"]!=row.model_id or sample["evidence"]!=row.pseudo_version
                    or (sample["peer"],sample["peer_evidence"])!=row.pseudo_verification):
                raise ValueError("pseudo_consent_or_provenance_changed")
            return sample["image"],sample["label"]
        if row.origin!="camera":
            assert row.image is not None
            return (contained_file(row.image,self.root,MAX_IMAGE_BYTES),
                    contained_file(row.label,self.root,MAX_LABEL_BYTES) if row.label else None)
        if connection is None:
            raise ValueError("camera_database_missing")
        try:
            sample=self.annotations.store.sample(connection,row.id)
            _, image=self.annotations._blob(connection,row.id)
            rev=self.annotations._latest(connection,row.id)
        except ApiError as error:
            raise ValueError(error.detail["code"]) from error
        if not rev or rev.revision!=row.revision or not rev.confirmed or rev.state not in ("approved","negative"):
            raise ValueError("camera_revision_changed")
        label=yolo_labels(rev.boxes,sample["width"],sample["height"]).encode()
        return image,label

    def authorizations_current(self, grants: dict[str,str]) -> bool:
        return not grants or grants_current(self.root,grants)

    def _supplement(self, options: BuildOptions, identity: dict) -> list[Sample]:
        if not self.passive or not options.pseudo_ids or not options.pseudo_fraction or not identity.get("valid"):
            return []
        if not self.passive.authorized(options.pseudo_ids):
            return []
        rows,contributors=[],Counter()
        for identifier in dict.fromkeys(options.pseudo_ids):
            sample=self.passive.record(identifier)
            if not sample or sample["teacher"]!=identity["checksum"] or contributors[sample["owner"]]>=4:
                continue
            boxes=labels(sample["label"])
            if boxes:
                contributors[sample["owner"]]+=1
                rows.append(Sample("passive:"+identifier,"train","pseudo",None,None,sample["image_sha"],
                                   sha(sample["label"]),boxes,("passive-owner:"+sha(sample["owner"].encode()),),
                                   ".jpg",(False,)*10,revision=1,model_id=sample["teacher"],
                                   pseudo_version=sample["evidence"],pseudo_verification=(sample["peer"],sample["peer_evidence"])))
        return rows if len(contributors)>=3 else []

    @staticmethod
    def _select_supplement(rows, ground, duplicates, fraction, verified=None):
        """Cap pseudo rows after deduplication and leave coverage/negative evidence untouched."""
        if not fraction or not ground:
            return []
        maximum=int(len(ground)*fraction/(1-fraction))
        occupied={duplicates[row.id] for row in ground}
        rows=[row for row in rows if verified is None or row.id in verified]
        user_rows=[row for row in rows if row.origin=="pseudo"]
        chosen=[]
        for row in user_rows:
            key=duplicates[row.id]
            if len(chosen)>=maximum:
                break
            if key not in occupied:
                occupied.add(key)
                chosen.append(row)
        if len({row.links[0] for row in chosen})<3:
            chosen=[]
            occupied={duplicates[row.id] for row in ground}
        for row in rows:
            if len(chosen)>=maximum:
                break
            if row.origin=="external" and duplicates[row.id] not in occupied:
                occupied.add(duplicates[row.id])
                chosen.append(row)
        return chosen

    def _source_data(self, options: BuildOptions, connection):
        try:
            fingerprint, records=history(self.root,options.source)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ApiError(422,"dataset_invalid_source","Registered dataset, provenance or class mapping failed validation") from error
        camera, counts=camera_samples(self.annotations,connection,set(options.sessions)) if connection else (
            [],{"collected":0,"approved_total":0,"confirmed_negatives":0,"field_references":{},
                "excluded":{},"pending":0,"source_conflicts":{}})
        if options.sessions:
            existing=set()
            if connection:
                existing={row[0] for row in connection.execute("SELECT id FROM camera_sessions")}
            if not set(options.sessions)<=existing:
                raise ApiError(422,"dataset_unknown_session","A selected camera session does not exist")
        return fingerprint,list(records),camera,counts

    def _baseline_manifest(self,identity: dict) -> tuple[str | None,str | None]:
        """Bind exposure checks to a registered, readable historical source manifest."""
        source=next((key for key,(folder,_) in CATALOG.items() if folder+"/data.yaml"==identity.get("source_data")),None)
        if not source:
            return None,None
        folder,name=CATALOG[source]
        try:
            return source,file_digest(self.root/folder/name)
        except OSError:
            return source,None

    def _baseline_exposure(self,identity: dict,options,history_rows,candidates,verified) -> dict:
        source,digest=self._baseline_manifest(identity)
        if not digest:
            return {"scope":"serving_train_manifest_unavailable","matches":[]}
        try:
            comparison=history_rows if source==options.source else history(self.root,source)[1]
        except (OSError,ValueError,KeyError):
            return {"scope":"serving_train_manifest_unavailable","matches":[]}
        known_images,known_groups=set(),set()
        for row in comparison:
            if row.split=="train":
                if row.image_sha256:
                    known_images.add(row.image_sha256)
                known_groups.update(row.links)
        matches=[]
        for row in candidates:
            if row.split=="train":
                continue
            image_digest=verified[row.id].image if row.id in verified else row.image_sha256
            if image_digest in known_images or known_groups.intersection(row.links):
                matches.append({"id":row.id,"split":row.split,"reason":"serving_model_training_source_match"})
        return {"scope":"serving_train_manifest_sha256_and_source_metadata","source":source,"manifest_sha256":digest,"matches":matches}

    def _learned_training(self, identity: dict) -> list[Sample]:
        """Retain exposure to earlier managed training rounds even after reviews change."""
        found={}
        for reference in identity.get("training_lineage",[]):
            manifest=Path(reference["manifest"]).resolve(strict=True)
            if manifest.name!="manifest.json" or self.version(manifest.parent.name)!=manifest.parent:
                raise ValueError("Serving training lineage is outside the dataset staging directory")
            if not manifest.is_relative_to(self.root) or file_digest(manifest)!=reference["sha256"]:
                raise ValueError("Serving training manifest changed")
            for row in read_json(manifest)["records"]:
                if row["split"]!="train":
                    continue
                digest=row["image_sha256"]
                links=tuple(row["source_links"])+("former-group:"+row["independent_source_group"],)
                if digest in found:
                    old=found[digest]
                    found[digest]=replace(old,links=tuple(dict.fromkeys((*old.links,*links))))
                    continue
                label=manifest.parent/row["label"]
                truth=labels(contained_file(label,self.root,MAX_LABEL_BYTES))
                image=manifest.parent/row["image"]
                found[digest]=Sample("learned-"+digest,"train","learned",image,label,digest,row["label_sha256"],
                    truth,links,image.suffix,tuple(row["negative_annotation_coverage"]),negative=row["negative"])
        return list(found.values())

    @staticmethod
    def separate(samples: list[Sample], found: dict, excluded: dict, *, legacy_overlap="block") -> tuple[list[Sample],list[dict]]:
        """Quarantine replay collisions. A protected/protected collision remains blocking."""
        blocked=set()
        imported_digests={row.image_sha256 for row in samples if row.id.startswith("trusted:")}
        if imported_digests:
            annotations=defaultdict(list)
            for row in samples:
                if row.origin in ("camera","trusted") and row.image_sha256 in imported_digests:
                    annotations[row.image_sha256].append(row)
            for rows in annotations.values():
                if len({tuple(sorted(row.boxes)) for row in rows})>1:
                    for row in rows:
                        if row.origin=="trusted":
                            excluded[row.id]="authorized_source_conflicting_annotations"
                            blocked.add(row.id)
        unresolved=[]
        for issue in found["collisions"]:
            imported={identifier for ids in issue["splits"].values() for identifier in ids if identifier.startswith("trusted:")}
            for identifier in imported:
                excluded[identifier]="authorized_source_cross_split"
            blocked.update(imported)
            roles={role:[identifier for identifier in ids if identifier not in imported]
                   for role,ids in issue["splits"].items()}
            roles={role:ids for role,ids in roles.items() if ids}
            if len(roles)<2:
                continue
            protected=set(roles)-{"train","field_reference"}
            pseudo_only=set(roles)=={"train",*protected} and len(protected)==1 and roles.get("train") and all(
                identifier.startswith(("passive:","external:")) for identifier in roles["train"])
            if protected.intersection(("real_validation","final_holdout")) and len(roles)>1 and not pseudo_only:
                unresolved.append(issue)
            elif len(protected)>1:
                if legacy_overlap=="quarantine" and protected=={"regression","historical_test"}:
                    for sid in roles["regression"]+roles["historical_test"]:
                        excluded[sid]="legacy_benchmark_overlap"
                        blocked.add(sid)
                else:
                    unresolved.append(issue)
            if "train" in roles:
                for sid in roles["train"]:
                    excluded[sid]="protected_source_overlap"
                    blocked.add(sid)
        return [row for row in samples if row.id not in blocked],unresolved

    def prepare(self, options: BuildOptions, *, deep=False, materialize=False, commit_guard=None,
                materialization_guard=None) -> dict:
        existing=self.annotations.store.path.is_file()
        with (self.annotations.store.connection() if existing else nullcontext()) as connection:
            if connection:
                connection.execute("BEGIN")
            prepared, rows, verified=self._prepare(options,connection,deep or materialize)
            if materialize:
                if prepared["quality_gate"] not in ("DATASET_READY","DATASET_READY_WITH_WARNINGS"):
                    return prepared
                prepared["version"]=self._write(options,prepared,rows,verified,connection,commit_guard=commit_guard,
                                                materialization_guard=materialization_guard)
            return prepared

    def _prepare(self, options, connection, deep):
        checksum,historical,camera,camera_counts=self._source_data(options,connection)
        field,field_report=field_entries(self.root)
        field_report["review_queue"]=camera_counts["field_references"]
        field_report["approved_annotations"]=sum(camera_counts["field_references"].get(state,0) for state in ("approved","negative"))
        identity=baseline(self.root)
        telemetry=run_telemetry(self.root)
        hardware=resources(self.staging)
        pseudo=self._supplement(options,identity)
        if self.knowledge and options.pseudo_fraction and identity.get("valid"):
            allowed=self.allowed_external_sources()
            pseudo.extend(row for identifier in dict.fromkeys(options.external_ids)
                          if (row:=self.knowledge.sample(identifier,identity["checksum"],allowed)))
        registry=discover(self.root)
        retired=self.opened_holdouts()
        pool=historical+camera+field+pseudo+registry.rows
        metadata,_=audit(pool, None, deep=False)
        excluded={}
        opened=self._spent_holdouts(pool,metadata["group_assignments"],retired)
        conflicts=camera_counts["source_conflicts"]
        if conflicts:
            for row in camera:
                if row.split!="train":
                    continue
                if any(key.startswith("camera:") and key.removeprefix("camera:") in conflicts for key in row.links):
                    excluded[row.id]="camera_source_policy_conflict"
        clean,unresolved=self.separate(pool,metadata,excluded,legacy_overlap=options.legacy_overlap)
        if conflicts:
            unresolved.extend({"group":group,"splits":roles,"reason":"camera_source_policy_conflict"}
                              for group,roles in conflicts.items())
            clean=[row for row in clean if not any(link.removeprefix("camera:") in conflicts
                                                    for link in row.links if link.startswith("camera:"))]
        clean=[row for row in clean if row.id not in excluded]
        verified_errors=Counter()
        for row in camera:
            if row.split=="train" and row.model_id==identity.get("checksum"):
                verified_errors.update(row.error_classes)
        scores=priorities([row for row in clean if row.split=="train"], (identity.get("optimization_evaluation") or {}).get("per_class",{}),
                          verified_errors,metadata["group_assignments"])
        has_evidence=any(row["ap50"] is not None or row["verified_errors"] for row in scores.values())
        for cid, name in CLASS_NAMES.items():
            if name in options.priority_classes and scores[cid]["ap50"] is not None:
                scores[cid]["score"]=max(.75,scores[cid]["score"] or 0.)
                scores[cid]["historical_regression_priority"]=True
        train_pool=[row for row in clean if row.split=="train" and row.origin not in ("pseudo","external")]
        full_plan=plan({"train":{"images":len(train_pool)}},telemetry,identity,"full",options.hours,options.mode)
        recommended=("full" if options.mode=="max_quality" and full_plan["estimated_training_hours"] is not None
                     and full_plan["epochs"]>=20 else "balanced")
        strategy=recommended if options.strategy=="auto" else options.strategy
        if strategy=="targeted" and not has_evidence:
            raise ApiError(422,"dataset_targeted_evidence","Targeted replay requires a matching evaluation or verified current-model errors")
        train,sampling=replay(train_pool,metadata["group_assignments"],metadata["duplicate_assignments"],
                              strategy=strategy,budget=options.budget,seed=options.seed,weights=scores)
        hold=[row for row in clean if row.split!="train"]
        chosen=train+self._select_supplement([row for row in clean if row.origin in ("pseudo","external")],train,
                                             metadata["duplicate_assignments"],options.pseudo_fraction)+hold
        # Camera benchmarks must be compared with the full historical train pool, including unsampled replay.
        isolation_rows=chosen
        if deep and any(row.split in ("real_validation","final_holdout") for row in chosen):
            historical_rows={row.id:row for row in historical if row.split=="train"}
            baseline_source=next((key for key,(folder,_) in CATALOG.items()
                                  if folder+"/data.yaml"==identity.get("source_data")),None)
            if baseline_source and baseline_source!=options.source:
                try:
                    historical_rows.update((row.id,row) for row in history(self.root,baseline_source)[1] if row.split=="train")
                except (OSError,ValueError,KeyError,TypeError) as error:
                    raise ApiError(422,"dataset_baseline_source_invalid","Serving model training provenance failed validation") from error
            try:
                historical_rows.update((row.id,row) for row in self._learned_training(identity))
            except (ApiError,OSError,ValueError,KeyError,TypeError) as error:
                raise ApiError(422,"dataset_baseline_source_invalid","Managed model training lineage failed validation") from error
            historical_rows.update((row.id,row) for row in chosen)
            isolation_rows=list(historical_rows.values())
        result,verified=audit(isolation_rows,lambda row:self.load(row,connection),deep=deep) if deep else (metadata,{})
        if deep:
            chosen,new_conflicts=self.separate(chosen,result,excluded,legacy_overlap=options.legacy_overlap)
            unresolved+=new_conflicts
            opened|=self._spent_holdouts(chosen,result["group_assignments"],retired,verified)
            for row in chosen:
                if row.origin=="trusted" and row.id not in verified:
                    excluded[row.id]="authorized_source_byte_audit_failed"
            chosen=[row for row in chosen if row.id not in excluded]
            next_train=[row for row in chosen if row.split=="train"]
            reduced,again=replay(next_train,result["group_assignments"],result["duplicate_assignments"],
                                strategy="full",budget=options.budget,seed=options.seed,weights=scores)
            for row in next_train:
                if row.id in again["excluded"]:
                    excluded[row.id]="verified_duplicate_or_negative_budget"
            protected=[]
            seen={}
            for row in (row for row in chosen if row.split!="train"):
                if row.id not in verified or row.split=="field_reference":
                    protected.append(row)
                    continue
                key=row.split,result["duplicate_assignments"][row.id]
                if key not in seen:
                    seen[key]=row
                    protected.append(row)
                else:
                    previous=verified[seen[key].id]
                    if previous.image==verified[row.id].image and previous.boxes!=verified[row.id].boxes:
                        result["issues"].append({"severity":"CRITICAL","code":"duplicate_image_conflicting_ground_truth","id":row.id})
                    excluded[row.id]="repeated_image_in_evaluation"
            supplements=self._select_supplement([row for row in next_train if row.origin in ("pseudo","external")],reduced,
                                                result["duplicate_assignments"],options.pseudo_fraction,verified)
            for row in supplements:
                excluded.pop(row.id,None)
            chosen=reduced+supplements+protected
        for identifier in opened:
            excluded[identifier]="opened_final_holdout"
        chosen=[row for row in chosen if row.id not in opened]
        counts=distribution(chosen,verified,result["group_assignments"])
        guidance=coverage([row for row in chosen if not deep or row.id in verified],
                          result["group_assignments"], options.collection_goals or self.collection_goals,
                          self.minimum_class_groups, verified if deep else None)
        warnings=[{"severity":"WARNING","code":"historical_semantics_not_certified"},
                  {"severity":"INFO","code":"field_photos_require_independent_annotation"}]
        if any(row.derived is None for row in historical if row.split=="train"):
            warnings.append({"severity":"WARNING","code":"historical_augmentation_lineage_incomplete"})
        if excluded:
            warnings.append({"severity":"WARNING","code":"overlapping_or_repeated_sources_quarantined"})
        if "legacy_benchmark_overlap" in excluded.values():
            warnings.append({"severity":"WARNING","code":"legacy_benchmark_changed_requires_new_baseline_run"})
        if not deep:
            warnings.append({"severity":"INFO","code":"byte_audit_not_run"})
        train_counts=counts.get("train",{})
        new_camera=[row for row in chosen if row.origin=="camera" and row.split=="train"]
        new_verified=[row for row in chosen if row.origin in ("camera","trusted") and row.split=="train"]
        new_groups=len({result["group_assignments"][row.id] for row in new_verified})
        present=lambda split:{name for name,num in counts.get(split,{}).get("by_class",{}).items() if num["boxes"]}
        required=set(CLASS_NAMES.values())
        previous=self.versions()
        parent=previous[0]["id"] if previous else None
        imported=self._previous_camera()
        unique_updates=sum(imported.get(row.id)!=row.revision for row in new_camera)
        exposure=self._baseline_exposure(identity,options,historical,chosen,verified)
        identity["source_manifest_sha256"]=exposure.get("manifest_sha256")
        issues=result["issues"]+warnings
        if identity["valid"] and not identity["source_manifest_sha256"]:
            issues.append({"severity":"CRITICAL","code":"serving_train_manifest_unavailable"})
        if camera_counts["excluded"].get("reviewed_image_missing"):
            issues.append({"severity":"CRITICAL","code":"reviewed_camera_image_missing"})
        if camera_counts["excluded"].get("benchmark_source_unverified"):
            issues.append({"severity":"WARNING","code":"benchmark_source_unverified"})
        for item in exposure["matches"]:
            issues.append({"severity":"CRITICAL" if item["split"] in ("real_validation","final_holdout") else "WARNING",
                           "code":item["reason"],"id":item["id"]})
        field_report["baseline_exposure"]=exposure
        field_report["max_independence_claim"]="checked_sources_only"
        missing=[]
        if len(new_verified)<self.minimum_camera:
            missing.append("approved_camera_train_target")
        if new_groups<self.minimum_groups:
            missing.append("independent_camera_train_groups")
        if present("train")!=required:
            missing.append("training_class_coverage")
        replay_class={cid for row in chosen if row.origin=="historical" and row.split=="train" for cid in row.classes}
        if replay_class!=set(CLASS_NAMES):
            missing.append("historical_replay_class_coverage")
        if not counts.get("regression",{}).get("images"):
            missing.append("historical_regression_missing")
        if present("real_validation")!=required:
            missing.append("independent_validation_class_coverage")
        if not counts.get("final_holdout",{}).get("images"):
            missing.append("locked_final_holdout_missing")
        if present("final_holdout")!=required:
            missing.append("holdout_class_coverage")
        if not any(row.negative and (not deep or row.id in verified) for row in new_verified):
            missing.append("confirmed_training_negatives")
        for role in guidance["missing_by_split"]:
            missing.append("collection_goals_"+role)
        if not identity["valid"]:
            issues.append({"severity":"CRITICAL","code":"invalid_model_registry"})
        fatal=any(issue["severity"]=="CRITICAL" for issue in issues)
        budget_goals={"approved_camera_train_target","independent_camera_train_groups"}
        if new_verified and budget_goals.intersection(missing):
            issues.append({"severity":"WARNING","code":"camera_coverage_below_fine_tuning_target"})
        build_missing=list(missing) if not new_verified else [reason for reason in missing if reason not in budget_goals]
        gate=("LEAKAGE_DETECTED" if unresolved else "DATASET_REJECTED" if fatal else
              ("REVIEW_REQUIRED" if camera_counts["pending"] else "INSUFFICIENT_DATA") if build_missing else
              "REVIEW_REQUIRED" if not deep else "DATASET_READY_WITH_WARNINGS")
        training=plan(counts,telemetry,identity,strategy,options.hours,options.mode)
        if hardware["gpu"]["state"]!="available" or (hardware["gpu"].get("free_mib") or 0)<3072:
            missing.append("gpu_busy_or_insufficient_vram")
        if hardware["ram_available_bytes"] is None or hardware["ram_available_bytes"]<3*1024**3:
            missing.append("ram_unverified_or_low")
        if sum(verified[row.id].bytes for row in chosen if row.id in verified and row.split!="field_reference")+512*1024**2 > hardware["disk_free_bytes"]:
            missing.append("dataset_disk_space")
        if training["estimated_training_hours"] is None or training["epochs"]<=0:
            missing.append("time_estimate_or_budget_insufficient")
        stats={"status":"AUDIT_FAILED" if fatal or unresolved else
               "WAITING_FOR_REVIEW" if gate=="REVIEW_REQUIRED" and camera_counts["pending"] else
               "WAITING_FOR_DATA" if gate not in ("DATASET_READY","DATASET_READY_WITH_WARNINGS") else
               "WAITING_FOR_GPU" if "gpu_busy_or_insufficient_vram" in missing else
               "WAITING_FOR_DATA" if missing else "READY_FOR_FINE_TUNING",
               "missing":missing,"publication_missing":build_missing,"camera_train":len(new_camera),
               "camera_train_groups":len({result["group_assignments"][row.id] for row in new_camera}),
               "verified_train":len(new_verified),"verified_train_groups":new_groups,
               "camera_revision_updates":unique_updates,"resources":hardware,
               "real_validation_missing_classes":sorted(required-present("real_validation")),
               "holdout_missing_classes":sorted(required-present("final_holdout"))}
        ratios={}
        for mode in ("full","balanced","targeted"):
            if mode=="targeted" and not has_evidence:
                ratios[mode]={"available":False}
                continue
            estimated=len(train_pool)-sum(row.origin=="camera" for row in train_pool)
            maximum=estimated if mode=="full" else min(estimated,options.budget)
            ratios[mode]={"camera_eligible":len(new_camera),"historical_upper_bound":maximum,
                          "estimated_training_hours":plan({"train":{"images":maximum+len(new_camera)}},telemetry,
                           identity,mode,options.hours,options.mode)["estimated_training_hours"]}
        final_sampling={**sampling,"historical":train_counts.get("historical",0),"camera":len(new_camera),
                        "trusted":sum(row.origin=="trusted" for row in chosen if row.split=="train"),
                        "pseudo":sum(row.origin=="pseudo" for row in chosen),
                        "external":sum(row.origin=="external" for row in chosen),
                        "camera_fraction":len(new_camera)/train_counts["images"] if train_counts.get("images") else None}
        split_classified=Counter("derived" if row.derived is True else "original" if row.derived is False else "unknown"
                                 for row in historical if row.split=="train")
        result.update({"issues":issues,"unresolved":unresolved,"quarantined":excluded,
                       "metadata_collisions":metadata["collisions"]})
        hard=[{"id":row.id,"session":row.session,"model_id":row.model_id,"suggestion":row.pseudo_version,
               "revision":row.revision,"errors":row.errors,"conditions":row.conditions,"negative":row.negative,
               "source_group":result["group_assignments"][row.id],"priority":max(
                   (scores[cid]["score"] or 0 for cid in row.classes), default=None)}
              for row in new_camera if row.errors or HARD_CONDITIONS.intersection(row.conditions) or row.negative=="hard_negative"]
        return {"quality_gate":gate,"baseline":identity,"running_training":telemetry,"source":options.source,
                "historical_manifest_sha256":checksum,"catalog_counts":dict(Counter(row.split for row in historical)),
                "authorized_source_token":registry.token,"authorized_sources":registry.sources,
                "holdout_retirement_token":sha(encode(sorted(retired))) if retired else None,
                "opened_holdouts_excluded":len(opened),
                "historical_lineage":dict(split_classified),"audit":result,"distribution":counts,"sampling":final_sampling,
                "strategy_recommendation":recommended,"strategy_reason":"time_budget_and_measured_epoch",
                "replay_comparison":ratios,"training_plan":training,"readiness":stats,"camera":camera_counts,"benchmark":field_report,
                "collection":guidance,"camera_revision_token":self._revision_token(camera),
                "priorities":scores,"hard_examples":hard,"parent":parent,"version":None},chosen,verified

    def version(self, identifier: str) -> Path:
        if not re.fullmatch(r"round-[a-f0-9]{20}",identifier):
            raise ApiError(404,"dataset_version_missing","Dataset version was not found")
        path=self.staging/identifier
        if path.is_symlink() or path.resolve().parent!=self.staging or not (path/"manifest.json").is_file():
            raise ApiError(404,"dataset_version_missing","Dataset version was not found")
        return path

    def versions(self) -> list[dict]:
        entries=[]
        for path in self.staging.glob("round-*"):
            try:
                directory=self.version(path.name)
                entries.append(read_json(directory/"version.json"))
            except (OSError,ValueError,ApiError):
                continue
        return sorted(entries,key=lambda item:item["created_at"],reverse=True)

    def verify(self, identifier: str) -> dict:
        root=self.version(identifier)
        info=read_json(root/"version.json")
        return self._verify_snapshot(root,info)

    @staticmethod
    def _verify_snapshot(root: Path, info: dict) -> dict:
        """Verify real bytes and normalized labels, including empty confirmed negatives."""
        raw=(root/"manifest.json").read_bytes()
        if sha(raw)!=info["manifest_sha256"]:
            raise ValueError("Manifest checksum mismatch")
        manifest=json.loads(raw)
        if sha((root/"data.yaml").read_bytes())!=manifest["config_sha256"]:
            raise ValueError("YOLO configuration checksum mismatch")
        for row in manifest["records"]:
            image=contained_file(root/row["image"],root,MAX_IMAGE_BYTES)
            label=contained_file(root/row["label"],root,MAX_LABEL_BYTES)
            if sha(image)!=row["image_sha256"] or sha(label)!=row["label_sha256"] or len(labels(label))!=row["boxes"]:
                raise ValueError("Image or annotation checksum mismatch")
        return {"id":info["id"],"verified":True,"verified_images":len(manifest["records"]),"manifest_sha256":info["manifest_sha256"]}

    def _previous_camera(self) -> dict:
        result={}
        for previous in self.versions():
            manifest=read_json(self.version(previous["id"])/"manifest.json")
            for row in manifest["records"]:
                if row["origin"]=="camera":
                    result.setdefault(row["source_id"],row["annotation_revision"])
        return result

    def _write(self, options: BuildOptions, report: dict, rows: list[Sample], verified: dict, connection, *,
               commit_guard=None, materialization_guard=None) -> dict:
        rows=[row for row in rows if row.split!="field_reference"]
        roles={"train":"train","real_validation":"val","regression":"regression","historical_test":"historical_test",
               "final_holdout":"final_holdout"}
        signature={"schema":2,"baseline":report["baseline"]["checksum"],"historical":report["historical_manifest_sha256"],
                   "baseline_training_manifest_sha256":report["baseline"]["source_manifest_sha256"],
                   "options":options.model_dump(),"strategy":report["sampling"]["strategy"],
                   "records":sorted((row.id,row.split,row.revision,verified[row.id].image,verified[row.id].label,
                                     row.coverage,report["audit"]["group_assignments"][row.id]) for row in rows)}
        signature["options"]["sessions"]=sorted(set(options.sessions))
        proofs={row.id:row.pseudo_verification for row in rows if row.pseudo_verification}
        if proofs:
            signature["pseudo_verification"]=proofs
        for key in ("authorized_source_token","holdout_retirement_token"):
            if report.get(key):
                signature[key]=report[key]
        identifier="round-"+sha(encode(signature))[:20]
        target=self.staging/identifier
        if target.exists():
            root=self.version(identifier)
            info=read_json(root/"version.json")
            try:
                self.verify(identifier)
            except (ValueError,OSError,KeyError) as error:
                raise ApiError(409,"dataset_version_integrity","The existing dataset files changed") from error
            return {**info,"reused":True}
        sample_bytes=sum(verified[row.id].bytes for row in rows)
        if sample_bytes+512*1024**2 > report["readiness"]["resources"]["disk_free_bytes"]:
            raise ApiError(507,"dataset_disk_full","Insufficient space for an immutable dataset copy")
        if materialization_guard:
            with materialization_guard(sample_bytes+max(1024**2,len(rows)*4096)):
                pass
        self.staging.mkdir(parents=True,exist_ok=True)
        staging=self.staging/(".build-"+uuid4().hex)
        staging.mkdir()
        try:
            records=[]
            for index,row in enumerate(sorted(rows,key=lambda item:(item.split,item.id))):
                if materialization_guard and index and index%128==0:
                    with materialization_guard():
                        pass
                check=verified[row.id]
                image,label=self.load(row,connection)
                if sha(image)!=check.image or label is None or sha(label)!=check.label:
                    raise ApiError(409,"dataset_source_changed","A source changed during materialization")
                stem=sha(row.id.encode())[:24]
                split=roles[row.split]
                img=f"images/{split}/{stem}{check.suffix}"
                lbl=f"labels/{split}/{stem}.txt"
                for filename,content in ((img,image),(lbl,label)):
                    dest=staging/filename
                    dest.parent.mkdir(exist_ok=True,parents=True)
                    dest.write_bytes(content)
                records.append({"source_id":row.id,"origin":row.origin,"split":row.split,"image":img,"label":lbl,
                                "image_sha256":check.image,"label_sha256":check.label,"boxes":len(check.boxes),
                                "size":[check.width,check.height],"independent_source_group":report["audit"]["group_assignments"][row.id],
                                "source_links":list(row.links),"historical_source":row.image.relative_to(self.root).as_posix() if row.image else None,
                                "annotation_revision":row.revision,"derived":row.derived,"negative":row.negative,"session":row.session,
                                "prediction_model":row.model_id,"suggestion":row.pseudo_version,"conditions":list(row.conditions),
                                "label_provenance":(row.external_evidence["state"] if row.origin=="external" else
                                                    "AUTO_ACCEPTED_PSEUDO_LABEL" if row.origin=="pseudo" else
                                                    "HUMAN_VERIFIED_GROUND_TRUTH" if row.origin=="camera" else "TRUSTED_IMPORTED_GROUND_TRUTH"),
                                **({"external_evidence":row.external_evidence} if row.external_evidence else {}),
                                **({"pseudo_verification":{"model_sha256":row.pseudo_verification[0],
                                                           "calibration_sha256":row.pseudo_verification[1]}}
                                   if row.pseudo_verification else {}),
                                **({"trusted_bundle":row.trusted_bundle,"trusted_grant":row.trusted_grant,
                                    "trusted_license":row.trusted_license,"evaluation_domain":row.evaluation_domain}
                                   if row.origin=="trusted" else {}),
                                "negative_annotation_coverage":list(row.coverage)})
            config={"path":str(target),"train":"images/train","val":"images/val","nc":len(CLASS_NAMES),"names":CLASS_NAMES}
            for name,fold in (("regression.yaml","regression"),("holdout.yaml","final_holdout"),("historical_test.yaml","historical_test")):
                if (staging/"images"/fold).exists():
                    safe_config={"path":str(target),"val":f"images/{fold}","train":"images/train","nc":10,"names":CLASS_NAMES}
                    (staging/name).write_text(yaml.safe_dump(safe_config,sort_keys=False),encoding="utf-8")
            yaml_data=yaml.safe_dump(config,sort_keys=False).encode()
            (staging/"data.yaml").write_bytes(yaml_data)
            metadata={"id":identifier,"schema":2,"parent":report["parent"],"created_at":utc(),"baseline_model_sha256":report["baseline"]["checksum"],
                      "baseline_training_manifest_sha256":report["baseline"]["source_manifest_sha256"],
                      "historical_manifest_sha256":report["historical_manifest_sha256"],"classes":CLASS_NAMES,
                      "authorized_source_token":report.get("authorized_source_token"),
                      "holdout_retirement_token":report.get("holdout_retirement_token"),
                      "config_sha256":sha(yaml_data),"quality_gate":report["quality_gate"],"strategy":report["sampling"]["strategy"],
                      "seed":options.seed,"records":records,
                      "camera_revision_token":report["camera_revision_token"],"build_options":options.model_dump(),
                      "audit_sha256":sha(encode(report["audit"])),"training_plan_sha256":sha(encode(report["training_plan"]))}
            raw=encode(metadata)
            info={"id":identifier,"parent":report["parent"],"created_at":metadata["created_at"],"images":len(records),
                  "camera_train":report["readiness"]["camera_train"],"manifest_sha256":sha(raw),"strategy":metadata["strategy"],
                  "dataset":("data/continual_learning/"+identifier+"/data.yaml" if self.staging==self.root/"data/continual_learning"
                             else identifier+"/data.yaml")}
            files={"manifest.json":metadata,"version.json":info,"audit.json":report["audit"],"class_distribution.json":report["distribution"],
                   "source_groups.json":report["audit"]["group_assignments"],"sampling_report.json":report["sampling"],
                   "training_plan.json":report["training_plan"],"training_readiness.json":report["readiness"],
                   "coverage.json":{Path(row["image"]).stem:row["negative_annotation_coverage"] for row in records if row["split"]=="train"}}
            for name,item in files.items():
                (staging/name).write_bytes(encode(item))
            try:
                self._verify_snapshot(staging,info)
            except ValueError as error:
                raise ApiError(409,"dataset_materialization_integrity","The new snapshot failed final checksum or label validation") from error
            current=baseline(self.root)
            if not current["valid"] or current["checksum"]!=metadata["baseline_model_sha256"]:
                raise ApiError(409,"dataset_baseline_changed","The serving model changed during dataset preparation")
            # Publish the directory atomically. A failed build never leaves a visible version.
            with (commit_guard() if commit_guard else nullcontext()):
                staging.rename(target)
            return info
        except OSError as error:
            raise ApiError(507,"dataset_materialization_failed","Unable to publish dataset storage") from error
        finally:
            if staging.exists() and staging.resolve().parent==self.staging and staging.name.startswith(".build-"):
                shutil.rmtree(staging)
