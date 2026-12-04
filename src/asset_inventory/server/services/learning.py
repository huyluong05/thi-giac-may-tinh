"""Prioritize reviewed camera data, guard splits and stage verified YOLO archives."""

from collections import Counter, defaultdict
from itertools import combinations
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from shutil import disk_usage
from threading import BoundedSemaphore
from uuid import uuid4
from zipfile import ZIP_STORED, ZipFile
from PIL import Image

from asset_inventory.config import CLASS_NAMES
from asset_inventory.server.api.annotation_schemas import EditBox, ExportRequest, PriorityWeights
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.services.annotation_quality import (
    REVIEW_CONFIDENCE, REVIEW_IOU, area_ratio, iou, review_diagnostics, validate_boxes, yolo_labels,
)
from asset_inventory.server.services.annotations import AnnotationService
from asset_inventory.server.services.camera import utc_time
from asset_inventory.server.services.workspace import evaluations, research_confirmation

TARGET = .98
MIN_READY_IMAGES = 300
SOURCES = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp"}
EXPORT_BUDGET = 2 * 1024**3
EXPORT_RESERVE = 512 * 1024**2


def physical_identity(row: dict) -> str | None:
    """Use a stable asset code even if the class suggestion or session mode changes."""
    return row["metadata"]["asset_code"].strip().casefold() or row["physical_group"]


def score_priority(parts: dict, weights: PriorityWeights) -> float | None:
    """Renormalize observed components and configured nonzero weights."""
    observed = [(parts[key], weight) for key, weight in weights.model_dump().items()
                if weight and parts.get(key) is not None]
    return round(sum(value*weight for value, weight in observed)/sum(weight for _, weight in observed), 5) if observed else None


def ranking_weights(base: PriorityWeights, feedback: dict) -> PriorityWeights:
    """Weight observed necessities using versioned rules and preserve operator-disabled components."""
    factors={"preserve_historical_classes":{"class_weakness":1.5,"dataset_imbalance":1.5},
             "reduce_learning_rate":{"novelty":1.5,"error_severity":1.25}}
    selected=factors.get(feedback["hypothesis"],{})
    values={key:value*selected.get(key,1.) for key,value in base.model_dump().items()}
    total=sum(values.values())
    return PriorityWeights.model_validate({key:value/total for key,value in values.items()}) if total else base


def prediction_inconsistency(before: list[dict], after: list[dict]) -> float:
    """Report disagreement between measured versions without treating it as an error."""
    pairings = sorted(((iou(left["bbox"], right["bbox"]), i, j)
                       for i, left in enumerate(before) for j, right in enumerate(after)
                       if left["class_id"] == right["class_id"]), reverse=True)
    used_left, used_right = set(), set()
    for overlap, i, j in pairings:
        if overlap < .5:
            break
        if i not in used_left and j not in used_right:
            used_left.add(i)
            used_right.add(j)
    total = len(before)+len(after)
    return 1-2*len(used_left)/total if total else 0.


@lru_cache(maxsize=4)
def group_sources(entries: tuple) -> tuple[dict[str, str], dict[str, str]]:
    """Group session, physical identity, location and pHash links transitively."""
    root = {row[0]: row[0] for row in entries}
    near = root.copy()

    def representative(tree, key):
        while tree[key] != key:
            tree[key] = tree[tree[key]]
            key = tree[key]
        return key

    def union(tree, a, b):
        left, right = sorted((representative(tree, a), representative(tree, b)))
        tree[right] = left

    seen = {}
    images = []
    for identifier, session, group, physical, location, digest, phash, shape, brightness, parent in entries:
        for key in (("session", session), ("source", group), ("asset", physical), ("location", location),
                    ("sha256", digest), ("sha256", parent)):
            if key[1]:
                union(root, identifier, seen.setdefault(key, identifier))
        if phash:
            images.append((identifier, int(phash, 16), shape, brightness))
    for (identifier, bits, shape, brightness), (alternate, other, other_shape, other_brightness) in combinations(images, 2):
        if ((bits ^ other).bit_count() <= 4 and abs(brightness-other_brightness) <= 24
                and max(shape, other_shape)/min(shape, other_shape) <= 1.10):
            union(root, identifier, alternate)
            union(near, identifier, alternate)
    return ({key: representative(root, key) for key in root}, {key: representative(near, key) for key in near})


@lru_cache(maxsize=1)
def gpu_status(window: int) -> str:
    """Read bounded telemetry without initializing CUDA or loading any weights."""
    try:
        options = {"creationflags": subprocess.CREATE_NO_WINDOW} if hasattr(subprocess, "CREATE_NO_WINDOW") else {}
        hardware = subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=2, check=True, **options)
        if not hardware.stdout.strip():
            return "unavailable"
        processes = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                                   capture_output=True, timeout=2, check=True, **options)
        return "busy_or_display_in_use" if processes.stdout.strip() else "idle_at_check"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class LearningService:
    """Build reports from approved truth and exact-checksum benchmark records."""

    def __init__(self, annotations: AnnotationService):
        self.annotations = annotations
        self.store = annotations.store
        self._export_slot = BoundedSemaphore(1)

    def entries(self, connection) -> list[dict]:
        rows = connection.execute("""
            SELECT s.id,s.session_id,s.perceptual_hash,s.brightness,s.physical_group,s.status,s.metadata,
                   c.name AS session_name,c.source AS capture_source,p.split,p.location,i.sample_id IS NOT NULL AS has_image,
                   r.data AS review,g.boxes AS suggestions,g.model_id AS suggestion_model,
                   audited.boxes AS evaluated_boxes,audited.model_id AS evaluated_model,
                   (SELECT max(a.created_at) FROM annotation_audit a WHERE a.sample_id=s.id AND a.action='export') AS last_export_error,
                   (SELECT count(*) FROM annotation_audit a WHERE a.sample_id=s.id) AS audit_failures
            FROM camera_samples s JOIN camera_sessions c ON c.id=s.session_id
            LEFT JOIN camera_images i ON i.sample_id=s.id
            LEFT JOIN annotation_sources p ON p.session_id=s.session_id
            LEFT JOIN annotation_revisions r ON r.sample_id=s.id AND r.revision=(
                SELECT max(old.revision) FROM annotation_revisions old WHERE old.sample_id=s.id)
            LEFT JOIN annotation_suggestions g ON g.id=(
                SELECT old.id FROM annotation_suggestions old WHERE old.sample_id=s.id ORDER BY old.created_at DESC,old.id DESC LIMIT 1)
            LEFT JOIN annotation_suggestions audited ON audited.sample_id=s.id AND audited.id=json_extract(r.data,'$.suggestion_id')
            ORDER BY s.created_at DESC,s.id
        """)
        entries = []
        for row in rows:
            item = dict(row)
            for key in ("metadata", "review", "suggestions","evaluated_boxes"):
                item[key] = json.loads(item[key]) if item[key] else None
            item["state"] = item["review"]["state"] if item["review"] else "rejected" if item["status"] == "rejected" else "pending"
            entries.append(item)
        return entries

    @staticmethod
    def groups(entries: list[dict]):
        return group_sources(tuple(
            (row["id"], row["session_id"], row["capture_source"] if row["capture_source"].startswith("video-") else row["metadata"]["source_group"], physical_identity(row),
             (row["location"] or "").strip().casefold(), row["metadata"]["sha256"], row["perceptual_hash"],
             row["metadata"]["width"]/row["metadata"]["height"], row["brightness"],
             row["metadata"]["frame_id"] if row["capture_source"].startswith("photo-")
             and re.fullmatch(r"[a-f0-9]{64}",row["metadata"]["frame_id"]) else None)
            for row in entries
        ))

    @staticmethod
    def conflicts(entries: list[dict], groups: dict[str, str]) -> dict[str, list[str]]:
        splits = defaultdict(set)
        for entry in entries:
            # Even a rejected or unassigned view can link a holdout group to another split.
            splits[groups[entry["id"]]].add(entry["split"] or "unassigned")
        return {key: sorted(values) for key, values in splits.items() if len(values) > 1}

    def benchmark(self) -> dict:
        try:
            info = self.annotations.inference.provider.info()
        except ApiError:
            return {"model_id": None, "record": None, "minimum_ap50": None, "candidates": []}
        records = evaluations(info.model_id)["records"]
        serving = next((item for item in records if item["role"] == "serving" and item.get("scope")=="real_validation"
                        and item["signature"]), None)
        if serving is None:
            serving=next((item for item in records if item["role"]=="serving" and item.get("scope")=="historical_regression"
                          and item.get("confusion_matrix") and item["signature"]),None)
        if serving is None:
            serving=next((item for item in records if item["role"]=="serving" and item["split"]=="val"
                          and item["signature"]),None)
        if serving is None and info.evaluation and info.evaluation.per_class_ap50:
            serving = {"source": "registry.json", "split": info.evaluation.split,
                       "per_class": {name: {"map50": info.evaluation.per_class_ap50.get(name),
                                            "objects": (info.evaluation.per_class_test_objects or {}).get(name)}
                                     for name in CLASS_NAMES.values()}}
        measured = [row["map50"] for row in serving["per_class"].values() if row.get("map50") is not None] if serving else []
        return {"model_id": info.model_id, "record": serving, "minimum_ap50": min(measured, default=None),
                "candidates": [{key: item.get(key) for key in ("model_id", "split", "source", "metrics")}
                               for item in records if item["role"] == "candidate"]}

    def adaptive_ranking(self, model_id: str | None, base: PriorityWeights | None = None) -> dict:
        """Derive effective ranking from saved validation decisions and configured base weights."""
        from asset_inventory.learning.continual_policy import round_feedback
        from asset_inventory.learning.continual_store import ContinualStore

        root=self.annotations.inference.provider.root
        base=base or self.annotations.weights()
        feedback=round_feedback(ContinualStore(root/"runs/continual_learning").rounds(),model_id)
        return {**feedback,"rule_version":1,"routine_slot_every":5,"routine_seed":42,"base_weights":base.model_dump(),
                "effective_weights":ranking_weights(base,feedback).model_dump()}

    @staticmethod
    def controls(entries: list[dict], current_model_id: str | None):
        images, boxes, errors, physical = Counter(), Counter(), Counter(), defaultdict(set)
        for row in entries:
            revision = row["review"]
            if not revision or not revision["confirmed"] or row["state"] not in ("approved", "negative"):
                continue
            classes = {box["class_id"] for box in revision["boxes"]}
            images.update(classes)
            boxes.update(box["class_id"] for box in revision["boxes"])
            for cid in classes:
                if (asset:=physical_identity(row)):
                    physical[cid].add(asset)
            errors.update((item["class_id"], item["category"]) for item in revision["errors"]
                          if current_model_id and revision["model_id"] == current_model_id)
        return images, boxes, errors, physical

    def diagnostics(self, session_id: str | None=None) -> dict:
        """Measure approved review-queue images against their exact inference version."""
        current=self.benchmark()["model_id"]
        with self.store.connection() as connection:
            entries=self.entries(connection)
        groups, near=self.groups(entries)
        conflicts=self.conflicts(entries,groups)
        registry_root=self.annotations.inference.provider.root
        from asset_inventory.server.services.workspace import json_file, mapping

        registry=mapping(json_file(registry_root/"models",registry_root/"models/registry.json"))
        manifest=registry.get("continual_dataset_manifest") if registry.get("sha256")==current else None
        sessions,total,matrix,hard={},Counter(),Counter(),[]
        cohorts=defaultdict(Counter)
        for row in entries:
            rev,data=row["review"],row["metadata"]
            if (row["split"]!="train" or session_id and row["session_id"]!=session_id or not row["has_image"]
                    or not rev or not rev["confirmed"] or row["state"] not in ("approved","negative")
                    or not current or rev["model_id"]!=current or groups[row["id"]] in conflicts
                    or row["capture_source"]=="field-reference"):
                continue
            boxes=None
            if rev["suggestion_id"]=="camera" and data["model_id"]==current:
                boxes=data["detections"]
            elif row["evaluated_model"]==current:
                boxes=row["evaluated_boxes"]
            if boxes is None:
                continue
            report=review_diagnostics(boxes,rev["boxes"],data["width"],data["height"])
            entry=sessions.setdefault(row["session_id"],{"session_id":row["session_id"],"name":row["session_name"],
                "images":0,"counts":Counter()})
            entry["images"]+=1
            entry["counts"].update(report["counts"])
            total.update(report["counts"])
            matrix.update(report["confusion"])
            for key,value in report["cohorts"].items():
                cohorts[key].update(value)
            if report["counts"]["false_negative"] or report["counts"]["false_positive"]:
                error_types=[key for key,value in report["counts"].items() if value and key!="true_positive"]
                hard.append({"sample_id":row["id"],"revision":rev["revision"],"model_id":current,
                             "session_id":row["session_id"],"counts":report["counts"],
                             "source_group":groups[row["id"]],"near_group":near[row["id"]],
                             "prediction_id":rev["suggestion_id"],"error_types":error_types,
                             "declared_condition":data["condition"],
                             "model_dataset_version":Path(manifest).parent.name if manifest else None,
                             "severity":report["counts"]["false_negative"]+report["counts"]["false_positive"],
                             "image_url":f"/api/v1/camera/samples/{row['id']}/image",
                             "history_url":f"/api/v1/annotations/images/{row['id']}/history"})
        recurrence=defaultdict(set)
        for row in hard:
            for error in row["error_types"]:
                recurrence[error].add(row["source_group"])
        representatives={}
        for row in sorted(hard,key=lambda item:(-max(len(recurrence[key]) for key in item["error_types"]),
                                               -item["severity"],item["sample_id"])):
            representatives.setdefault(row["near_group"],row)
        return {"scope":"reviewed_training_queue_current_model","model_id":current,
                "confidence":REVIEW_CONFIDENCE,"iou":REVIEW_IOU,
                "images":sum(row["images"] for row in sessions.values()),"counts":dict(total),"sessions":list(sessions.values()),
                "confusions":[{"predicted":pred,"actual":true,"count":number} for (pred,true),number in matrix.most_common(10)],
                "cohorts":{key:{**counts,"recall":counts["matched"]/counts["ground_truth"] if counts["ground_truth"] else None}
                           for key,counts in cohorts.items()},"hard_error_source_groups":{key:len(value) for key,value in recurrence.items()},
                "hard_example_count":len(representatives),"hard_examples":list(representatives.values())[:100]}

    @staticmethod
    def guidance(entries, groups, near, rejected_attempts):
        """Count captured representatives by declared purpose and observed conditions."""
        buckets=defaultdict(list)
        conflicts=LearningService.conflicts(entries,groups)
        for row in entries:
            if row["state"]=="rejected" or not row["has_image"] or row["split"] is None or row["capture_source"]=="field-reference":
                continue
            rev,data=row["review"],row["metadata"]
            targets=({box["class_id"] for box in rev["boxes"]} if rev and rev["confirmed"] else
                     {data["target_class_id"]} if data["target_class_id"] is not None else set())
            for cid in targets:
                buckets[row["split"],cid].append(row)
        result={}
        for role in ("train","val","holdout"):
            result[role]={}
            for cid in CLASS_NAMES:
                observed=buckets[role,cid]
                valid=[row for row in observed if groups[row["id"]] not in conflicts]
                collected=len({near[row["id"]] for row in observed})
                result[role][cid]={"collected":collected,"useful":len({near[row["id"]] for row in valid}),
                    "approved":len({near[row["id"]] for row in valid if row["state"]=="approved"}),
                    "physical_assets":len({asset for row in valid if (asset:=physical_identity(row))}),
                    "near_duplicates":rejected_attempts.get((role,cid),0)+len(observed)-collected,
                    "conditions":sorted({row["metadata"]["condition"] for row in valid if row["metadata"]["condition"]})}
        return result

    def queue(self, *, order, limit, offset, session_id=None, class_id=None, model_id=None, state=None,
              error=None, reason=None, source_group=None, search=None, representatives=False,
              weights: PriorityWeights | None=None, registered_camera_only: bool=False) -> dict:
        benchmark = self.benchmark()
        with self.store.connection() as connection:
            entries = self.entries(connection)
        groups, near = self.groups(entries)
        conflicts=self.conflicts(entries,groups)
        training = [row for row in entries if row["split"] in (None, "train")
                    and row["capture_source"]!="field-reference" and groups[row["id"]] not in conflicts]
        training_groups, training_near = self.groups(training)
        approved, _, verified_errors, _ = self.controls(training, benchmark["model_id"])
        frequency = Counter(training_groups[row["id"]] for row in training if row["state"] != "rejected")
        per_class = benchmark["record"]["per_class"] if benchmark["record"] else {}
        max_count = max(approved.values(), default=0)
        weights = weights or PriorityWeights.model_validate(self.adaptive_ranking(benchmark["model_id"])["effective_weights"])
        samples = []
        for row in entries:
            data, rev = row["metadata"], row["review"]
            if registered_camera_only and data["source"]=="field-reference":
                continue
            ai = row["suggestions"] if row["suggestions"] is not None else data["detections"]
            boxes = rev["boxes"] if rev else ai
            classes = {box["class_id"] for box in boxes}
            target = data["target_class_id"]
            if target is not None:
                classes.add(target)
            primary = target if target is not None else max(ai, key=lambda box: box["confidence"])["class_id"] if ai else None
            report_error = data["hint"] in ("wrong_class", "missed")
            score_model = row["suggestion_model"] or data["model_id"]
            error_list = rev["errors"] if rev else []
            if (session_id and row["session_id"] != session_id or class_id is not None and class_id not in classes
                    or model_id and score_model != model_id
                    or (state and row["state"] != state and not (state == "inbox" and row["state"] in ("pending", "draft")))
                    or error and not any(item["category"] == error for item in error_list)
                    or reason and data["reason"] != reason
                    or source_group and source_group not in (data["source_group"], groups[row["id"]])
                    or search and search.casefold() not in " ".join((row["id"], row["session_name"], data["asset_code"],
                                                                    row["location"] or "")).casefold()):
                continue
            confidence = min((box["confidence"] for box in ai), default=None)
            disagreement = (prediction_inconsistency(data["detections"], ai)
                            if row["suggestion_model"] and data["model_id"] and row["suggestion_model"] != data["model_id"] else None)
            class_scores=per_class.get(CLASS_NAMES.get(primary), {})
            verified_metrics=[class_scores[key] for key in ("map50","recall") if class_scores.get(key) is not None]
            weakness = 1-min(verified_metrics) if verified_metrics else None
            if weakness is None and primary is not None:
                observed = sum(value for (cid, _), value in verified_errors.items() if cid == primary)
                if observed:
                    weakness = min(1., observed/10)
            small = any(area_ratio(box["bbox"], data["width"], data["height"]) <= .01 for box in boxes)
            hardness = max(data["priority"]["components"].get("hardness") or 0, .8 if small else 0,
                           .8 if data["condition"] == "partially_occluded" else 0)
            hard_negative = rev and rev["negative_kind"] == "hard_negative" or data["hint"] == "background" and bool(ai)
            uncertainty = [value for value in (1-confidence if confidence is not None else None, disagreement) if value is not None]
            group_frequency = frequency[training_groups.get(row["id"])]
            parts = {"uncertainty": max(uncertainty) if uncertainty else None, "version_disagreement": disagreement,
                     "novelty": max(data["priority"]["components"].get("novelty") or 0,
                                    1/group_frequency) if group_frequency else None,
                     "class_weakness": weakness, "error_severity": 1. if rev and rev["confirmed"] and error_list
                     and rev["model_id"]==benchmark["model_id"] else .65 if rev and rev["confirmed"]
                     and rev["negative_kind"]=="hard_negative" else None,
                     "sample_hardness": hardness if boxes or hardness else None,
                     "dataset_imbalance": 1-approved[primary]/max_count if primary is not None and max_count else None}
            protected = (row["split"] in ("val", "holdout") or groups[row["id"]] in conflicts
                         or row["capture_source"]=="field-reference")
            if protected:
                parts = dict.fromkeys(parts)
            priority = score_priority(parts, weights) if not protected else None
            item = {"id": row["id"], "session_id": row["session_id"], "session_name": row["session_name"],
                    "class_id": primary, "state": row["state"], "split": row["split"], "priority": priority,
                    "components": parts, "source_group": data["source_group"], "diversity_group": groups[row["id"]],
                    "hint": data["hint"], "reason": data["reason"], "model_id": score_model, "created_at": data["created_at"],
                    "thumbnail_url": f"/api/v1/annotations/images/{row['id']}/thumbnail" if row["has_image"] else None}
            routine = bool(not protected and row["state"] in ("pending", "draft") and not error_list and not report_error
                           and not hard_negative and data["reason"] in ("manual", "periodic"))
            rank = {"priority": priority if priority is not None else -1., "low_confidence": 1-confidence if confidence is not None else -1.,
                    "weak_class": weakness if weakness is not None else -1., "feedback": bool(error_list) or report_error,
                    "small": small, "diverse": parts["novelty"] or 0., "newest": data["created_at"],
                    "no_detection": not ai, "hard_negative": bool(hard_negative),
                    "routine": (routine, data["sha256"])}
            samples.append((None if protected and order!="newest" else rank[order],
                            data["created_at"], training_near.get(row["id"],near[row["id"]]),
                            item, data["sha256"] if routine else None))
        samples.sort(key=lambda value: (value[0] is not None, value[0], value[1]), reverse=True)
        if representatives:
            seen = {}
            for candidate in samples:
                seen.setdefault(candidate[2], candidate)
            samples = list(seen.values())
        if order == "priority":
            from hashlib import sha256

            routine = iter(sorted((entry for entry in samples if entry[4]),
                                  key=lambda entry: sha256(f"42:{entry[4]}".encode()).digest()))
            priority = iter(samples)
            chosen, ordered = set(), []
            while len(ordered) < len(samples):
                source = routine if len(ordered)%5 == 4 else priority
                candidate = next((item for item in source if item[3]["id"] not in chosen), None)
                if candidate is None:
                    candidate = next(item for item in priority if item[3]["id"] not in chosen)
                chosen.add(candidate[3]["id"])
                ordered.append(candidate)
            samples = ordered
        return {"items": [record[3] for record in samples[offset:offset+limit]], "total": len(samples), "offset": offset}

    def dashboard(self) -> dict:
        benchmark = self.benchmark()
        with self.store.connection() as connection:
            entries = self.entries(connection)
            attempts={(row[0],row[1]):row[2] for row in connection.execute("""
                SELECT p.split,s.target_class_id,COUNT(*) FROM camera_attempts a
                JOIN camera_sessions s ON s.id=a.session_id JOIN annotation_sources p ON p.session_id=s.id
                WHERE a.outcome='near_duplicate' AND s.target_class_id IS NOT NULL GROUP BY p.split,s.target_class_id
            """)}
        groups, near = self.groups(entries)
        conflict = self.conflicts(entries, groups)
        train = [row for row in entries if row["split"]=="train" and row["has_image"]
                 and row["capture_source"]!="field-reference" and groups[row["id"]] not in conflict]
        train_ids={row["id"] for row in train}
        images, boxes, current_errors, physical = self.controls(train, benchmark["model_id"])
        verified_groups=defaultdict(set)
        for row in train:
            rev=row["review"]
            if not rev or not rev["confirmed"] or row["state"]!="approved":
                continue
            for cid in {box["class_id"] for box in rev["boxes"]}:
                verified_groups[cid].add(groups[row["id"]])
        states, eligible, per_class, conditions = Counter(), Counter(), [], defaultdict(Counter)
        all_errors, corrections = Counter(), Counter()
        confusion = [[0 for _ in CLASS_NAMES] for _ in CLASS_NAMES]
        found_groups = defaultdict(set)
        pending_audit = 0
        for row in entries:
            rev, data = row["review"], row["metadata"]
            states[row["state"]] += 1
            protected=row["split"] in ("val", "holdout")
            if row["id"] in train_ids and rev and rev["confirmed"] and row["state"]=="approved" and data["condition"]:
                for cid in {box["class_id"] for box in rev["boxes"]}:
                    conditions[cid][data["condition"]] += 1
            ai = row["suggestions"] if row["suggestions"] is not None else data["detections"]
            if not protected:
                corrections["ai_boxes"] += len(ai)
            export_failed = rev and row["last_export_error"] and row["last_export_error"] >= rev["created_at"]
            if row["state"] in ("approved", "negative") and (not row["has_image"] or export_failed):
                pending_audit += 1
            if rev and row["state"] in ("approved", "negative"):
                if row["has_image"] and not export_failed and row["split"] and groups[row["id"]] not in conflict:
                    eligible[row["split"]] += 1
                    found_groups[row["split"]].add(groups[row["id"]])
                if row["id"] not in train_ids or not rev["confirmed"]:
                    continue
                all_errors.update((item["class_id"], item["category"]) for item in rev["errors"])
                for item in rev["errors"]:
                    if (item["category"] == "class_confusion" and item.get("predicted_class_id") is not None
                            and rev["model_id"] == benchmark["model_id"]):
                        confusion[item["predicted_class_id"]][item["class_id"]] += 1
                corrections["removed"] += sum(item["category"] in ("false_positive", "duplicate_detection", "background_confusion")
                                              for item in rev["errors"])
                corrections["added"] += sum(item["category"] in ("false_negative", "small_object", "occlusion")
                                            for item in rev["errors"])
                corrections["corrected"] += sum(item["category"] in ("class_confusion", "localization") for item in rev["errors"])
        record = benchmark["record"] or {}
        report_classes = record.get("per_class",{})
        benchmark_matrix=record.get("confusion_matrix")
        model_id=benchmark["model_id"]
        confirmation=research_confirmation(self.annotations.inference.provider.root,model_id) if model_id else None
        for cid, name in CLASS_NAMES.items():
            metrics = report_classes.get(name, {})
            measured = metrics.get("map50")
            relevant_errors = {key: value for (key_id, key), value in current_errors.items() if key_id == cid}
            measured_support=metrics.get("instances") if metrics.get("instances") is not None else metrics.get("objects")
            confusions=sorted(({"with":label,"count":benchmark_matrix[other][cid]} for other,label in CLASS_NAMES.items()
                               if other!=cid and benchmark_matrix and benchmark_matrix[other][cid]),
                              key=lambda row:-row["count"])[:2]
            certified=confirmation["per_class"][name] if confirmation else None
            recall=metrics.get("recall")
            deficits=[1-value for value in (measured,recall) if value is not None and measured_support]
            priority=round(min(1.,max(deficits,default=0.)+min(.20,sum(relevant_errors.values())*.01)),5)
            reasons=[]
            if not measured_support:
                reasons.append("insufficient_ground_truth")
            if not verified_groups[cid]:
                reasons.append("collect_independent_assets")
            if confusions:
                reasons.append("collect_confusable_pairs")
            if relevant_errors.get("small_object"):
                reasons.append("collect_small_objects")
            if relevant_errors.get("occlusion"):
                reasons.append("collect_occluded_objects")
            if relevant_errors.get("background_confusion") or relevant_errors.get("false_positive"):
                reasons.append("collect_hard_negatives")
            per_class.append({"id": cid, "name": name, "ap50": measured, "meets_target":certified["meets_target"] if certified else None,
                              "precision": metrics.get("precision"), "recall": metrics.get("recall"),
                              "ground_truth": measured_support,"ap50_95":metrics.get("map50_95"),"target_ap50":TARGET,
                              "ap50_gap":max(0.,TARGET-measured) if measured is not None else None,
                              "recall_gap":1-recall if recall is not None else None,"learning_priority":priority,
                              "false_positive":metrics.get("false_positive"),"false_negative":metrics.get("false_negative"),
                              "benchmark_source_groups":metrics.get("source_groups"),"verified_source_groups":len(verified_groups[cid]),
                              "verified_error_count":sum(relevant_errors.values()),"benchmark_confusions":confusions,
                              "collection_actions":reasons,"confirmation":certified,
                              "approved_images": images[cid], "boxes": boxes[cid], "physical_assets": len(physical[cid]),
                              "conditions": dict(conditions[cid]), "errors": {key: value for (key_id, key), value in all_errors.items() if key_id == cid},
                              "current_errors": relevant_errors,
                              "next_conditions": [key for key in ("front", "oblique_left", "oblique_right", "far", "low_light",
                                                                  "backlit", "partially_occluded") if not conditions[cid][key]]})
        recommendations=[row["id"] for row in sorted(per_class,key=lambda item:item["learning_priority"],reverse=True)
                         if row["learning_priority"]>1-TARGET or row["current_errors"]][:3]
        from time import monotonic
        gpu = gpu_status(int(monotonic()//30))
        missing = []
        if eligible["train"] < MIN_READY_IMAGES:
            missing.append("reviewed_train_target")
        if len(found_groups["train"]) < 3:
            missing.append("independent_train_groups")
        if not eligible["val"]:
            missing.append("independent_validation")
        if not eligible["holdout"]:
            missing.append("protected_holdout")
        if not states["negative"]:
            missing.append("confirmed_negatives")
        if not all(images.values()) or len(images) < len(CLASS_NAMES):
            missing.append("class_coverage_needs_replay")
        if not benchmark["model_id"]:
            missing.append("baseline_unavailable")
        if gpu != "idle_at_check":
            missing.append("gpu_unavailable_or_in_use")
        if conflict:
            missing.append("source_split_conflicts")
        if any(row["split"] is None and row["state"] in ("approved", "negative") for row in entries):
            missing.append("unassigned_reviewed_samples")
        if pending_audit:
            missing.append("reviewed_image_audit_failed")
        # Phase 03 must establish compatibility and disjointness against the historical replay data.
        missing.append("staged_replay_compatibility_unverified")
        readiness = ("AUDIT_FAILED" if conflict or pending_audit else "NOT_READY" if not entries else
                     "READY_FOR_DATASET_BUILD" if eligible["train"] >= MIN_READY_IMAGES and len(found_groups["train"]) >= 3 else
                     "REVIEW_REQUIRED" if states["pending"] or states["draft"] else "COLLECTING")
        return {"model_id": benchmark["model_id"], "benchmark": benchmark, "target": TARGET, "states": dict(states),
                "total": len(entries), "classes": per_class, "corrections": dict(corrections), "recommendations": recommendations,
                "guidance":self.guidance(entries,groups,near,attempts),
                "source_groups": len(set(groups.values())), "near_groups": len(set(near.values())),
                "physical_assets": len({row["physical_group"] for row in entries if row["physical_group"]}),
                "audit_failures": sum(row["audit_failures"] for row in entries),
                "adaptive_ranking":self.adaptive_ranking(model_id),
                "research_target":{"target_ap50":TARGET,"confirmed_classes":sum(row["meets_target"] is True for row in per_class),
                                   "below_target_classes":sum(row["meets_target"] is False for row in per_class),
                                   "insufficient_classes":sum(row["meets_target"] is None for row in per_class),
                                   "confirmed":all(row["meets_target"] is True for row in per_class),
                                   "scope":"managed_independent_final_holdout" if confirmation else "confirmation_unavailable"},
                "verified_confusion": confusion,
                "source_warnings": {"location_missing": sum(not row["location"] for row in entries),
                                    "physical_identity_missing": sum(not row["physical_group"] for row in entries)},
                "readiness": {"status": readiness, "missing": missing, "eligible": dict(eligible), "gpu": gpu,
                              "groups_by_split": {key: len(values) for key, values in found_groups.items()},
                              "conflicts": conflict, "baseline_model_id": benchmark["model_id"]}}

    def _export_dir(self) -> Path:
        parent = self.store.path.parent
        folder = parent / "exports"
        if folder.resolve().parent != parent or folder.is_symlink():
            raise ApiError(409, "annotation_export_path", "The export directory must be inside camera staging")
        return folder

    def export(self, payload: ExportRequest) -> dict:
        if not self._export_slot.acquire(blocking=False):
            raise ApiError(429, "annotation_export_busy", "Another verified archive is being written")
        try:
            return self._export(payload)
        finally:
            self._export_slot.release()

    def _export(self, payload: ExportRequest) -> dict:
        folder = self._export_dir()
        folder.mkdir(exist_ok=True, parents=True)
        identifier = uuid4().hex
        temp, result = folder / f"{identifier}.tmp", folder / f"{identifier}.zip"
        failure_id = None
        try:
            with self.store.connection() as connection:
                connection.execute("BEGIN")
                entries = self.entries(connection)
                groups, near = self.groups(entries)
                conflicts = self.conflicts(entries, groups)
                if any(row["split"] == payload.split and groups[row["id"]] in conflicts for row in entries):
                    raise ApiError(409, "annotation_leakage", "Overlapping source groups block export for this split")
                selected = [row for row in entries if row["split"] == payload.split and row["state"] in ("approved", "negative")][:payload.limit]
                if not selected:
                    raise ApiError(409, "annotation_export_empty", "No verified images in the selected split")
                queued = connection.execute("""SELECT coalesce(sum(length(original)),0) FROM camera_images
                    WHERE sample_id IN (SELECT value FROM json_each(?))""", (json.dumps([row["id"] for row in selected]),)).fetchone()[0]
                stored = sum(path.stat().st_size for path in folder.glob("*.zip") if path.is_file() and not path.is_symlink())
                if queued+stored > EXPORT_BUDGET or disk_usage(folder).free < queued+EXPORT_RESERVE:
                    raise ApiError(507, "annotation_export_storage", "Insufficient staging space for another export")
                manifest = []
                box_count = 0
                with ZipFile(temp, "x", compression=ZIP_STORED) as archive:
                    for row in selected:
                        failure_id = row["id"]
                        sample, revision = row["metadata"], row["review"]
                        mime, data = self.annotations._blob(connection, row["id"])
                        self.annotations.checked_frame(sample, mime, data)
                        with Image.open(BytesIO(data)) as original:
                            orientation = original.getexif().get(274, 1)
                        if orientation not in (1, 2, 3, 4, 6, 8) or (mime != "image/jpeg" and orientation != 1):
                            raise ApiError(422, "annotation_exif_export", "This EXIF orientation is incompatible with the YOLO loader")
                        boxes = [EditBox.model_validate(item) for item in revision["boxes"]]
                        warnings = validate_boxes(boxes, sample["width"], sample["height"], {box.origin_id for box in boxes if box.origin_id})
                        if not revision["confirmed"] or bool(boxes) != (row["state"] == "approved"):
                            raise ApiError(422, "annotation_unverified", "Only confirmed ground truth can be exported")
                        stem = row["id"]
                        path = f"images/{stem}.{SOURCES[mime]}"
                        archive.writestr(path, data)
                        archive.writestr(f"labels/{stem}.txt", yolo_labels(boxes, sample["width"], sample["height"]))
                        manifest.append({"sample_id": stem, "path": path, "sha256": sample["sha256"],
                                         "session_id": row["session_id"], "source": sample["source"], "source_group": groups[stem],
                                         "original_source_group": sample["source_group"], "near_group": near[stem],
                                         "location": row["location"], "asset_code": sample["asset_code"],
                                         "video_offset_ms": sample.get("video_offset_ms"), "review_status": row["state"],
                                         "negative_kind": revision["negative_kind"], "revision": revision["revision"],
                                         "reviewed_at": revision["created_at"], "model_id": revision["model_id"],
                                         "suggestion_id": revision["suggestion_id"], "warnings": warnings or [],
                                         "exif_orientation": orientation,
                                         "image_width": sample["width"], "image_height": sample["height"]})
                        box_count += len(boxes)
                        failure_id = None
                    archive.writestr("manifest.json", json.dumps({"version": 1, "created_at": utc_time(), "split": payload.split,
                                    "locked_holdout": payload.split == "holdout", "names": CLASS_NAMES, "samples": manifest},
                                    indent=2, ensure_ascii=False))
                    archive.writestr("classes.json", json.dumps(CLASS_NAMES, indent=2))
            temp.replace(result)
        except (OSError, ApiError) as error:
            if failure_id and isinstance(error, ApiError):
                self.annotations.log_audit(failure_id, "export", error.detail["code"])
            if isinstance(error, OSError):
                raise ApiError(507, "annotation_export_storage", "Unable to write the staging archive") from error
            raise
        finally:
            temp.unlink(missing_ok=True)
        return {"id": identifier, "split": payload.split, "images": len(manifest),
                "negatives": sum(row["review_status"]=="negative" for row in manifest), "boxes": box_count,
                "download_url": f"/api/v1/annotations/exports/{identifier}"}

    def archive(self, identifier: str) -> Path:
        folder = self._export_dir()
        path = folder / f"{identifier}.zip"
        if not path.is_file() or path.is_symlink() or path.resolve().parent != folder:
            raise ApiError(404, "annotation_export_missing", "Export archive not found")
        return path
