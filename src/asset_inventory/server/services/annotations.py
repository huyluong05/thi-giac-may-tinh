"""Transactional camera annotation history and CPU-only suggestion generation."""

import json
from io import BytesIO
from sqlite3 import Connection
from types import SimpleNamespace
from uuid import uuid4

from PIL import Image

from asset_inventory.server.api.annotation_schemas import (
    EditRequest, PriorityWeights, PseudoRequest, Revision, SourcePolicy, SuggestedBox, SuggestionVersion,
)
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.services.annotation_quality import changes_between, mine_errors, validate_boxes
from asset_inventory.server.services.camera import CameraService, utc_time, visible_boxes
from asset_inventory.server.services.camera_quality import read_frame


class AnnotationService:
    """Keep original camera metadata immutable and store human revisions separately."""

    def __init__(self, camera: CameraService):
        self.camera = camera
        self.store = camera.store
        self.inference = camera.inference

    def weights(self, payload: PriorityWeights | None = None) -> PriorityWeights:
        with self.store.connection() as connection:
            if payload is not None:
                if not any(payload.model_dump().values()):
                    raise ApiError(422, "annotation_weights_empty", "At least one priority weight must be positive")
                connection.execute("INSERT INTO annotation_settings VALUES ('priority',?) "
                                   "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (payload.model_dump_json(),))
                return payload
            row = connection.execute("SELECT value FROM annotation_settings WHERE key='priority'").fetchone()
            return PriorityWeights.model_validate_json(row[0]) if row else PriorityWeights()

    def sessions(self) -> list[dict]:
        with self.store.connection() as connection:
            return [dict(row) for row in connection.execute("""
                SELECT c.id,c.name,p.split,p.location FROM camera_sessions c
                LEFT JOIN annotation_sources p ON p.session_id=c.id ORDER BY c.started_at DESC,c.id
            """)]

    def set_policy(self, session_id: str, payload: SourcePolicy) -> dict:
        with self.store.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            session = self.store.get_session(connection, session_id)
            existing = self._policy(connection, session_id)
            values = (payload.split, payload.location.strip())
            if existing is not None and tuple(existing) != values:
                raise ApiError(409, "annotation_policy_locked", "Collection split and location have already been assigned")
            if existing is None:
                connection.execute("INSERT INTO annotation_sources VALUES (?,?,?)", (session_id, *values))
            return {"id": session_id, "name": session["name"], "split": values[0], "location": values[1]}

    @staticmethod
    def _policy(connection: Connection, session_id: str):
        return connection.execute("SELECT split,location FROM annotation_sources WHERE session_id=?", (session_id,)).fetchone()

    @staticmethod
    def _latest(connection: Connection, sample_id: str) -> Revision | None:
        row = connection.execute("SELECT data FROM annotation_revisions WHERE sample_id=? ORDER BY revision DESC LIMIT 1",
                                 (sample_id,)).fetchone()
        return Revision.model_validate_json(row["data"]) if row else None

    @staticmethod
    def _suggestions(connection: Connection, sample: dict, *, history: bool = False) -> list[SuggestionVersion]:
        versions = []
        if sample["model_id"]:
            boxes = [SuggestedBox(id=f"camera-{index}", image_id=sample["id"], class_id=box["class_id"],
                                  bbox=box["bbox"], confidence=box["confidence"], source="camera",
                                  model_id=sample["model_id"], model_checksum=sample["model_id"],
                                  created_at=sample["created_at"]) for index, box in enumerate(sample["detections"])]
            versions.append(SuggestionVersion(id="camera", model_id=sample["model_id"], created_at=sample["created_at"],
                                              source="camera", boxes=boxes))
        order = "ASC" if history else "DESC"
        limit = "" if history else " LIMIT 1"
        for row in connection.execute("SELECT * FROM annotation_suggestions WHERE sample_id=? ORDER BY created_at " +
                                      order + ",id " + order + limit, (sample["id"],)):
            versions.append(SuggestionVersion(id=row["id"], model_id=row["model_id"], created_at=row["created_at"],
                                              source="pseudo", boxes=json.loads(row["boxes"])))
        return versions

    def _image(self, connection: Connection, sample_id: str) -> dict:
        sample = self.store.sample(connection, sample_id)
        revisions = self._latest(connection, sample_id)
        versions = self._suggestions(connection, sample)
        policy = self._policy(connection, sample["session_id"])
        audit = connection.execute("SELECT reason FROM annotation_audit WHERE sample_id=? ORDER BY id DESC LIMIT 8",
                                   (sample_id,)).fetchall()
        return {"sample": sample, "state": revisions.state if revisions else
                "rejected" if sample["review_status"] == "rejected" else "pending",
                "revision": revisions.revision if revisions else 0, "edit": revisions,
                "split": policy["split"] if policy else None, "location": policy["location"] if policy else None,
                "current": versions[-1] if versions else None,
                "original": versions[0] if versions and versions[0].source == "camera" else None,
                "warnings": [row[0] for row in audit]}

    def image(self, sample_id: str) -> dict:
        with self.store.connection() as connection:
            connection.execute("BEGIN")
            return self._image(connection, sample_id)

    def history(self, sample_id: str) -> dict:
        with self.store.connection() as connection:
            connection.execute("BEGIN")
            sample = self.store.sample(connection, sample_id)
            rows = connection.execute("SELECT data FROM annotation_revisions WHERE sample_id=? ORDER BY revision DESC",
                                      (sample_id,))
            return {"revisions": [Revision.model_validate_json(row[0]) for row in rows],
                    "suggestions": self._suggestions(connection, sample, history=True)}

    def checked_frame(self, sample: dict, mime: str, data: bytes):
        frame = read_frame(SimpleNamespace(file=BytesIO(data)), self.camera.max_frame_bytes, self.camera.max_pixels)
        if (frame.digest != sample["sha256"] or frame.size != (sample["width"], sample["height"])
                or frame.mime != mime or not sample["source_group"] or not sample["source"]):
            raise ApiError(422, "annotation_image_integrity", "Image checksum, geometry, format or source is inconsistent")
        return frame

    @staticmethod
    def _blob(connection: Connection, sample_id: str):
        row = connection.execute("SELECT mime,original FROM camera_images WHERE sample_id=?", (sample_id,)).fetchone()
        if row is None:
            raise ApiError(409, "camera_image_removed", "The original image has been removed")
        return row["mime"], row["original"]

    def log_audit(self, sample_id: str, action: str, reason: str) -> None:
        with self.store.connection() as connection:
            connection.execute("INSERT INTO annotation_audit(sample_id,created_at,action,reason) VALUES (?,?,?,?)",
                               (sample_id, utc_time(), action, reason))

    def edit(self, sample_id: str, payload: EditRequest) -> dict:
        try:
            with self.store.connection() as connection:
                connection.execute("BEGIN IMMEDIATE")
                current = self._image(connection, sample_id)
                return self._apply_edit(connection, current, payload)
        except ApiError as error:
            if error.status_code in (413, 415, 422):
                self.log_audit(sample_id, payload.action, error.detail["code"])
            raise

    def _apply_edit(self, connection: Connection, current: dict, payload: EditRequest) -> dict:
        if payload.revision != current["revision"]:
            raise ApiError(409, "annotation_revision_conflict", "A newer revision exists. Reload before saving.")
        if current["state"] == "rejected":
            raise ApiError(409, "annotation_rejected", "This image has already been rejected")
        if payload.action == "draft" and current["state"] in ("approved", "negative"):
            raise ApiError(409, "annotation_finalized", "Use an explicit review action to revise approved ground truth")
        sample = current["sample"]
        suggestion = current["current"]
        if payload.suggestion_id != (suggestion.id if suggestion else None):
            raise ApiError(409, "annotation_revision_conflict", "The suggestion changed. Reload before saving.")
        original = current["original"]
        baseline = original if original and original.boxes else suggestion
        suggestions = [version for version in (original, suggestion) if version is not None]
        permitted = {box.id for version in suggestions for box in version.boxes}
        boxes = [] if payload.action == "reject" else payload.boxes
        warnings = validate_boxes(boxes, sample["width"], sample["height"], permitted)
        finalized = payload.action in ("approve", "negative")
        if finalized:
            if not payload.complete:
                raise ApiError(422, "annotation_confirmation", "Confirm that you reviewed the full image for all classes")
            if payload.action == "approve" and not boxes:
                raise ApiError(422, "annotation_empty", "Add at least one box or confirm a negative sample")
            if payload.action == "negative" and (boxes or not payload.negative_kind):
                raise ApiError(422, "annotation_negative", "A confirmed negative needs an empty label and a negative type")
            self.checked_frame(sample, *self._blob(connection, sample["id"]))

        state = {"approve": "approved", "draft": "draft", "reject": "rejected", "negative": "negative"}[payload.action]
        previous = current["edit"]
        predictions = baseline.boxes if baseline else []
        # A missing inference is not evidence that the model missed every object.
        errors = mine_errors(predictions, boxes, hard_negative=payload.negative_kind == "hard_negative") if finalized and baseline else []
        before = ([box.model_dump() for box in previous.boxes] if previous else [
            {"id": box.id, "class_id": box.class_id, "bbox": box.bbox.model_dump(),
             "origin_id": box.id, "small": False, "occluded": False}
            for box in (suggestion.boxes if suggestion else [])
        ])
        revision = Revision(revision=current["revision"]+1, state=state, boxes=boxes, note=payload.note.strip(),
                            confirmed=finalized, negative_kind=payload.negative_kind if state=="negative" else None,
                            model_id=baseline.model_id if baseline else None, suggestion_id=baseline.id if baseline else None,
                            created_at=utc_time(), errors=errors, warnings=warnings,
                            changes=changes_between(before, boxes))
        connection.execute("INSERT INTO annotation_revisions VALUES (?,?,?,?,?)",
                           (sample["id"], revision.revision, revision.state, revision.created_at, revision.model_dump_json()))
        if state == "rejected":
            connection.execute("UPDATE camera_samples SET status='rejected',review_note=? WHERE id=?",
                               (revision.note, sample["id"]))
        return self._image(connection, sample["id"])

    def thumbnail(self, sample_id: str) -> bytes:
        with self.store.connection() as connection:
            mime, data = self._blob(connection, sample_id)
            sample = self.store.sample(connection, sample_id)
        frame = self.checked_frame(sample, mime, data)
        frame.picture.thumbnail((200, 128), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        frame.picture.save(buffer, "JPEG", quality=75)
        return buffer.getvalue()

    def pseudo(self, payload: PseudoRequest) -> dict:
        if not self.camera.cpu:
            raise ApiError(503, "camera_cpu_required", "Start Asset Studio in CPU mode for annotation suggestions")
        with self.store.connection() as connection:
            self.store.get_session(connection, payload.session_id)
        with self.inference.camera_slot():
            handle = self.inference.provider.get()
            with self.store.connection() as connection:
                rows = connection.execute("""
                    SELECT s.id FROM camera_samples s JOIN camera_images i ON i.sample_id=s.id
                    WHERE s.session_id=? AND s.status<>'rejected'
                    AND (? IS NULL OR s.id=?)
                    AND NOT EXISTS(SELECT 1 FROM annotation_revisions r WHERE r.sample_id=s.id)
                    AND NOT EXISTS(SELECT 1 FROM annotation_audit a WHERE a.sample_id=s.id AND a.action='pseudo')
                    AND NOT EXISTS(SELECT 1 FROM annotation_suggestions g WHERE g.sample_id=s.id AND g.model_id=?)
                    AND (json_array_length(s.metadata,'$.detections')=0 OR
                         (? AND coalesce(json_extract(s.metadata,'$.model_id'),'')<>?))
                    AND (? OR NOT EXISTS(SELECT 1 FROM annotation_suggestions old WHERE old.sample_id=s.id))
                    ORDER BY s.created_at,s.id LIMIT ?
                """, (payload.session_id, payload.sample_id, payload.sample_id,
                      handle.info.model_id, payload.compare_new_model, handle.info.model_id,
                      payload.compare_new_model, payload.limit)).fetchall()
            processed, skipped, total_boxes = [], 0, 0
            for row in rows:
                count = self._pseudo_image(row["id"], handle, payload.confidence)
                if count is None:
                    skipped += 1
                else:
                    processed.append(row["id"])
                    total_boxes += count
            return {"model_id": handle.info.model_id, "processed": len(processed), "skipped": skipped,
                    "boxes": total_boxes, "image_ids": processed}

    def _pseudo_image(self, sample_id: str, handle, confidence: float) -> int | None:
        import numpy as np

        try:
            with self.store.connection() as connection:
                sample = self.store.sample(connection, sample_id)
                mime, data = self._blob(connection, sample_id)
            frame = self.checked_frame(sample, mime, data)
        except ApiError as error:
            self.log_audit(sample_id, "pseudo", error.detail["code"])
            return None

        result = handle.detector.detect(np.asarray(frame.picture)[:, :, ::-1].copy(), conf=confidence,
                                        imgsz=handle.info.image_size, retain_raw=False)
        model_id, version_id, created = handle.info.model_id, uuid4().hex, utc_time()
        boxes = [SuggestedBox(id=f"{version_id}-{index}", image_id=sample_id, class_id=box.class_id, bbox=box.bbox,
                              confidence=box.confidence, source="pseudo", model_id=model_id, model_checksum=model_id,
                              created_at=created).model_dump()
                 for index, box in enumerate(visible_boxes(result["detections"], *frame.size))]
        with self.store.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = self._image(connection, sample_id)
            if current["state"] != "pending" or not current["sample"]["image_url"]:
                return None
            cursor = connection.execute("INSERT OR IGNORE INTO annotation_suggestions VALUES (?,?,?,?,?)",
                                        (version_id, sample_id, model_id, created, json.dumps(boxes)))
            return len(boxes) if cursor.rowcount else None
