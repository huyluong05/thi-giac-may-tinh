"""CPU-only camera inference, explicit sampling and review orchestration."""
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
import json
from math import isfinite
from shutil import disk_usage
from threading import BoundedSemaphore, Lock
from time import monotonic, perf_counter, time
from uuid import uuid4

from asset_inventory.config import CLASS_NAMES, project_path
from asset_inventory.server.api.camera_schemas import CollectionConfig, FrameResult, Priority, StartSession
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.api.schemas import Box, Detection
from asset_inventory.server.services.camera_quality import InvalidFrame, hash_distance, image_quality, read_frame, score_sample
from asset_inventory.server.services.camera_store import CameraStore

MAX_FRAME_BYTES = 3 * 1024**2
MAX_PIXELS = 1920 * 1080
MAX_SESSION = 120
MAX_TOTAL = 1800
MAX_ATTEMPTS = 720
MAX_STORE_BYTES = 1024**3
MIN_DELAY_MS = 350
PREDICTION_TTL = 45


@lru_cache(maxsize=8)
def validation_ap50(model_id: str, window: int) -> dict:
    """Reuse matching serving validation after promotion without exposing holdout metrics."""
    from asset_inventory.server.services.workspace import evaluations

    record=next((row for row in evaluations(model_id)["records"] if row["role"]=="serving"
                 and row["split"]=="val" and row["signature"]),None)
    return {name:row["map50"] for name,row in record["per_class"].items()
            if row.get("map50") is not None} if record else {}


def utc_time() -> str:
    return datetime.now(timezone.utc).isoformat()


def visible_boxes(items: list[dict], width: int, height: int) -> list[Detection]:
    """Preserve source pixel geometry while clipping and rejecting malformed boxes."""
    valid = []
    for item in items:
        detection = Detection.model_validate(item)
        box = detection.bbox
        if CLASS_NAMES.get(detection.class_id) != detection.class_name or not all(
                isfinite(value) for value in (box.x1, box.y1, box.x2, box.y2)):
            continue
        left, top = max(0, box.x1), max(0, box.y1)
        right, bottom = min(width, box.x2), min(height, box.y2)
        if right > left and bottom > top:
            valid.append(detection.model_copy(update={"bbox": Box(x1=left, y1=top, x2=right, y2=bottom)}))
    return valid


@dataclass(frozen=True)
class Prediction:
    response: FrameResult
    digest: str
    session_id: str | None
    ap50: dict[str, float]
    expires: float


class CameraService:
    """Reuse the app's provider and inference slot without writing result jobs."""

    def __init__(self, inference):
        self.inference = inference
        settings = inference.settings
        root = (settings.camera_dir or project_path("data/camera_collected")).resolve()
        path = (root / "collection.sqlite3").resolve()
        if path == inference.store.database.path or path.parent != root:
            raise ValueError("Camera collection requires its own database file")
        self.store = CameraStore(path)
        self.max_frame_bytes = min(settings.max_file_bytes, MAX_FRAME_BYTES)
        self.max_pixels = min(settings.max_pixels, MAX_PIXELS)
        self.cpu = settings.device == "cpu"
        self._prediction_lock = Lock()
        self._capture_slot = BoundedSemaphore(1)
        self._predictions: OrderedDict[str, Prediction] = OrderedDict()
        self._session_models = OrderedDict()
        self._next_frame = 0.

    def config(self) -> dict:
        return {"cpu_inference": self.cpu, "max_frame_bytes": self.max_frame_bytes, "max_pixels": self.max_pixels,
                "max_samples_session": MAX_SESSION, "max_samples_total": MAX_TOTAL, "max_store_bytes": MAX_STORE_BYTES,
                "min_delay_ms": MIN_DELAY_MS, "defaults": CollectionConfig()}

    def infer(self, upload, frame_id: str, confidence: float, session_id: str | None, *, observe=None) -> FrameResult:
        if not self.cpu:
            raise ApiError(503, "camera_cpu_required", "Enable CPU serving or use capture-only")
        with self.inference.camera_slot():
            session=None
            if session_id:
                with self.store.connection() as connection:
                    session = self.store.get_session(connection, session_id)
                    if session["state"] != "active":
                        raise ApiError(409, "camera_session_inactive", "Resume or start a collection session")
            if monotonic() < self._next_frame:
                raise ApiError(429, "camera_rate_limited", "Wait before sending another camera frame")
            self._next_frame = monotonic() + MIN_DELAY_MS/1000
            frame = read_frame(upload, self.max_frame_bytes, self.max_pixels)
            pinned=self._session_models.get(session_id)
            handle=pinned or self.inference.provider.get()
            if session and session["model_id"] and session["model_id"]!=handle.info.model_id:
                raise ApiError(409,"camera_model_changed","End this session and create a new session to use the current model")
            if session_id:
                self._session_models[session_id]=handle
                self._session_models.move_to_end(session_id)
                if len(self._session_models)>20:
                    self._session_models.popitem(last=False)
            import numpy as np

            pixels = np.asarray(frame.picture)[:, :, ::-1].copy()
            started = perf_counter()
            try:
                result = handle.detector.detect(pixels, conf=confidence, imgsz=self.inference.settings.image_size, retain_raw=False)
            except Exception as error:
                if type(error).__name__!="OutOfMemoryError" and hasattr(self.inference.provider,"note_failure"):
                    self.inference.provider.note_failure(handle.info.model_id)
                raise
            elapsed = (perf_counter()-started)*1000
            width, height = frame.size
            wait = min(2500, max(MIN_DELAY_MS, round(elapsed*.6)))
            self._next_frame = monotonic() + wait/1000
            detections = visible_boxes(result["detections"], width, height)
            response = FrameResult(frame_id=frame_id, width=width, height=height, model_id=handle.info.model_id,
                                   inference_ms=round(elapsed,2), min_delay_ms=wait, prediction_id=uuid4().hex, detections=detections)
            ap50=self._ap50(handle.info)
            self._remember(Prediction(response, frame.digest, session_id, ap50, monotonic()+PREDICTION_TTL))
        if session_id:
            self.store.note_frame(session_id, response.model_id)
        if observe:
            observe(frame,response,ap50)
        return response

    def _remember(self, prediction: Prediction):
        with self._prediction_lock:
            now = monotonic()
            while self._predictions and (next(iter(self._predictions.values())).expires < now or len(self._predictions) >= 12):
                self._predictions.popitem(last=False)
            self._predictions[prediction.response.prediction_id] = prediction

    def _prediction(self, prediction_id, frame_id, session_id, digest):
        if prediction_id is None:
            return None
        with self._prediction_lock:
            prediction = self._predictions.get(prediction_id)
        if (prediction is None or prediction.expires < monotonic() or prediction.response.frame_id != frame_id
                or prediction.session_id != session_id or prediction.digest != digest):
            raise ApiError(409, "camera_prediction_expired", "Capture a fresh frame or save it without predictions")
        return prediction

    @staticmethod
    def _ap50(info) -> dict:
        if info.evaluation and info.evaluation.per_class_ap50:
            return info.evaluation.per_class_ap50
        return validation_ap50(info.model_id,int(monotonic()//30))

    def stats(self) -> dict:
        try:
            info = self.inference.provider.info()
            return self.store.stats(info.model_id, self._ap50(info))
        except ApiError as error:
            if error.status_code != 503 or error.detail["code"] != "model_unavailable":
                raise
            return self.store.stats(None, {})

    def start(self, payload: StartSession) -> dict:
        return self.store.start(payload, utc_time())

    def control(self, identifier: str, action: str) -> dict:
        result=self.store.control(identifier,action,utc_time())
        if action=="end":
            self._session_models.pop(identifier,None)
        return result

    def capture(self, identifier, upload, *, frame_id, prediction_id, condition, hint, trigger, video_offset_ms=None):
        if not self._capture_slot.acquire(blocking=False):
            raise ApiError(429, "camera_capture_busy", "A capture is already being checked")
        try:
            submitted = {"prediction_id": prediction_id, "condition": condition, "hint": hint, "trigger": trigger,
                         "video_offset_ms": video_offset_ms}
            bad_frame = None
            try:
                frame = read_frame(upload, self.max_frame_bytes, self.max_pixels)
                digest = frame.digest
            except InvalidFrame as error:
                bad_frame = error
                digest = error.digest
            with self.store.connection() as connection:
                connection.execute("BEGIN IMMEDIATE")
                old = connection.execute(
                    "SELECT sha256,response,sample_id FROM camera_attempts WHERE session_id=? AND frame_id=?",
                    (identifier, frame_id)).fetchone()
                if old:
                    details = json.loads(old["response"])
                    original_request = details.pop("request", None)
                    if old["sha256"] != digest or (original_request is not None and submitted != original_request):
                        raise ApiError(409, "camera_frame_conflict", "Frame ID already refers to a different submission")
                    if "error" in details:
                        raise ApiError(details["error"]["status"], details["reason"], details["error"]["message"])
                    details.pop("created_at", None)
                    return {**details, "sample": self.store.sample(connection, old["sample_id"]) if old["sample_id"] else None,
                            "session": self.store.session(connection, identifier)}
                session = self.store.get_session(connection, identifier)
                if session["state"] != "active":
                    raise ApiError(409, "camera_session_inactive", "Resume or start a collection session")
                if video_offset_ms is not None and not session["source"].startswith("video-"):
                    raise ApiError(422, "camera_invalid_video_offset", "Video offsets require a session from a local video")
                now = time()
                config = CollectionConfig.model_validate_json(session["config"])
                if trigger == "smart":
                    if not session["auto_enabled"] or session["mode"] != "smart":
                        raise ApiError(409, "camera_auto_unavailable", "Enable automatic sampling explicitly")
                    if session["last_auto"] is not None and now-session["last_auto"] < config.attempt_interval_s:
                        raise ApiError(429, "camera_rate_limited", "Wait for the next collection interval")
                    connection.execute("UPDATE camera_sessions SET last_auto=? WHERE id=?", (now, identifier))
                attempts = connection.execute("SELECT count(*) FROM camera_attempts WHERE session_id=?", (identifier,)).fetchone()[0]
                if attempts >= MAX_ATTEMPTS:
                    raise ApiError(409, "camera_attempt_limit", "Start a new session to continue collection")
                if bad_frame is not None:
                    details = {"outcome": "quality_rejected", "reason": bad_frame.detail["code"],
                               "error": {"status": bad_frame.status_code, "message": bad_frame.detail["message"]}}
                    self.store.record_attempt(connection, identifier, frame_id, digest,
                                              {**details, "request": submitted}, None, utc_time())
                else:
                    prediction = self._prediction(prediction_id, frame_id, identifier, digest)
                    return self._collect(connection, session, frame, frame_id, prediction, condition, hint, trigger, config, now,
                                         video_offset_ms, submitted)
            raise bad_frame
        finally:
            self._capture_slot.release()

    def _collect(self, connection, session, frame, frame_id, prediction, condition, hint, trigger, config, now,
                 video_offset_ms, submitted):
        quality, perceptual, rejection = image_quality(frame, config)
        identifier = session["id"]
        policy = connection.execute("SELECT split FROM annotation_sources WHERE session_id=?", (identifier,)).fetchone()
        protected = policy is not None and policy["split"] != "train"
        width, height = frame.size
        detections = prediction.response.detections if prediction else []
        class_id = session["target_class_id"]
        model_id = prediction.response.model_id if prediction else None
        condition_new = condition is not None and connection.execute(
            "SELECT 1 FROM camera_samples WHERE session_id=? AND condition=? AND status<>'rejected'",
            (identifier, condition)).fetchone() is None
        primary = class_id if class_id is not None else max(detections, key=lambda item: item.confidence).class_id if detections else None
        ap50 = prediction.ap50.get(CLASS_NAMES[primary]) if prediction and primary in CLASS_NAMES else None
        counts = dict(connection.execute(
            "SELECT class_id,count(*) FROM camera_classes c JOIN camera_samples s ON c.sample_id=s.id "
            "LEFT JOIN annotation_sources p ON p.session_id=s.session_id "
            "WHERE s.status<>'rejected' AND coalesce(p.split,'train')='train' GROUP BY class_id").fetchall())
        peak = max(counts.values(), default=0)
        scarcity = 1-counts.get(primary,0)/peak if primary is not None and peak else None
        closest = None
        near = False
        for row in connection.execute(
                "SELECT session_id,perceptual_hash,width,height,brightness FROM camera_samples WHERE status<>'rejected'"):
            if abs((width/height)/(row["width"]/row["height"])-1) > .10:
                continue
            distance = hash_distance(row["perceptual_hash"], perceptual)
            if row["session_id"] == identifier:
                closest = distance if closest is None else min(closest, distance)
            if distance <= config.near_distance and abs(row["brightness"]-quality.brightness) <= 24:
                near = True
        priority = (Priority(score=None, components={}, reasons=[]) if protected else
                    score_sample(detections, width*height, closest, ap50, scarcity, hint=hint,
                                 new_condition=condition_new, config=config, quality=quality, occluded=condition=="partially_occluded"))
        if connection.execute("SELECT 1 FROM camera_samples WHERE sha256=?", (frame.digest,)).fetchone():
            outcome, reason = "exact_duplicate", "same_sha256"
        elif rejection:
            outcome, reason = "quality_rejected", rejection
        elif near:
            outcome, reason = "near_duplicate", "perceptual_match"
        else:
            periodic = session["last_periodic"] is None or now-session["last_periodic"] >= config.periodic_interval_s
            if trigger == "smart" and not periodic and (priority.score is None or priority.score < config.min_priority):
                outcome, reason = "low_priority", "below_priority_threshold"
            else:
                outcome = "saved"
                reason = "manual" if trigger == "manual" else "periodic" if periodic else "priority"
        sample_id = None
        if outcome == "saved":
            sample_id = self._save(connection, session, frame, frame_id, condition, hint, quality, priority,
                                   perceptual, model_id, detections, reason, video_offset_ms)
            if reason == "periodic":
                connection.execute("UPDATE camera_sessions SET last_periodic=? WHERE id=?", (now, identifier))
        response = {"outcome": outcome, "reason": reason, "quality": quality.model_dump(), "priority": priority.model_dump()}
        self.store.record_attempt(connection, identifier, frame_id, frame.digest, {**response, "request": submitted},
                                  sample_id, utc_time())
        return {**response, "sample": self.store.sample(connection, sample_id) if sample_id else None,
                "session": self.store.session(connection, identifier)}

    def _save(self, connection, session, frame, frame_id, condition, hint, quality, priority, perceptual, model_id, detections, reason,
              video_offset_ms):
        identifier = session["id"]
        session_count = connection.execute("SELECT count(*) FROM camera_samples WHERE session_id=?", (identifier,)).fetchone()[0]
        total = connection.execute("SELECT count(*) FROM camera_samples").fetchone()[0]
        used = connection.execute("SELECT coalesce(sum(length(original)),0) FROM camera_images").fetchone()[0]
        if session_count >= MAX_SESSION or total >= MAX_TOTAL or used+len(frame.data) > MAX_STORE_BYTES:
            raise ApiError(409, "camera_storage_limit", "Collection storage or image quota has been reached")
        if disk_usage(self.store.path.parent).free < max(512*1024**2, len(frame.data)*4):
            raise ApiError(507, "camera_low_disk", "Collection disk has insufficient free space")
        key = session["asset_code"].strip().casefold()
        target = session["target_class_id"]
        group = sha256(f"{target}:{key}".encode()).hexdigest() if key else None
        sid, created = uuid4().hex, utc_time()
        width, height = frame.size
        source = session["source"]
        metadata = {"id": sid, "session_id": identifier, "source": source, "created_at": created,
                    "frame_id": frame_id, "width": width, "height": height, "size_bytes": len(frame.data),
                    "sha256": frame.digest, "perceptual_hash": perceptual, "model_id": model_id,
                    "detections": [{**item.model_dump(), "model_id": model_id, "verification_status": "pending_review"}
                                   for item in detections],
                    "annotation_status": "unverified" if detections else "unlabeled",
                    "target_class_id": target, "asset_code": session["asset_code"],
                    "source_group": group or (source if source.startswith("video-") else identifier),
                    "condition": condition, "hint": hint, "quality": quality.model_dump(), "priority": priority.model_dump(),
                    "reason": reason, "video_offset_ms": video_offset_ms}
        confidence = max((item.confidence for item in detections), default=None)
        connection.execute("""INSERT INTO camera_samples
            (id,session_id,frame_id,created_at,sha256,perceptual_hash,width,height,brightness,quality_warning,
             condition,physical_group,max_confidence,priority,metadata) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (sid, identifier, frame_id, created, frame.digest, perceptual, width, height, quality.brightness,
             bool(quality.warnings), condition, group, confidence, priority.score, json.dumps(metadata)))
        connection.execute("INSERT INTO camera_images VALUES (?,?,?)", (sid, frame.mime, frame.data))
        classes = {item.class_id for item in detections}
        if target is not None:
            classes.add(target)
        connection.executemany("INSERT INTO camera_classes VALUES (?,?)", ((sid, cid) for cid in sorted(classes)))
        if model_id:
            connection.execute("UPDATE camera_sessions SET model_id=? WHERE id=?", (model_id, identifier))
        return sid
