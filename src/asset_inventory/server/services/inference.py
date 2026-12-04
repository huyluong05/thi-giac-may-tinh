"""Cached model and shared inference workflows for any frontend client."""
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from threading import BoundedSemaphore, RLock
from time import perf_counter

from asset_inventory.config import CLASS_NAMES, PROJECT_ROOT
from asset_inventory.runtime.models import select_asset_checkpoint
from asset_inventory.quality import per_class_target
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.api.schemas import AssetClass, EvaluationSummary, ImageResult, InferenceOptions, InferenceProfile, JobResult, ModelInfo
from asset_inventory.vision.verification import inspect_view
from asset_inventory.server.config import Settings
from asset_inventory.server.storage import ResultStore

logger = logging.getLogger(__name__)


def file_digest(path):
    import hashlib
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class ModelHandle:
    detector: object
    info: ModelInfo


@dataclass(frozen=True)
class ModelConfiguration:
    path: Path
    info: ModelInfo
    stamp: tuple
    selection: tuple


class ModelProvider:
    def __init__(self, settings: Settings, loader=None, root=None):
        self.settings, self.loader = settings, loader
        self._root = root
        self.failure_hook = None
        self._handle = None
        self._configuration = None
        self._loaded_configuration = None
        self._lock = RLock()

    @property
    def root(self):
        return self._root or PROJECT_ROOT

    @staticmethod
    def _stamp(path):
        """Identify one local file without reading its contents."""
        try:
            stat=path.stat()
            return stat.st_mtime_ns,stat.st_size,stat.st_ino,stat.st_ctime_ns
        except FileNotFoundError:
            return None

    @contextmanager
    def publication(self):
        """Keep new requests outside the short checkpoint/registry commit window."""
        with self._lock:
            yield

    def _configured(self) -> ModelConfiguration:
        registry = self.root / "models/registry.json"
        registry_stamp=self._stamp(registry)
        explicit=self.settings.model_path
        override=os.getenv("ASSET_MODEL_PATH")
        selection=(registry,explicit,override)
        cached=self._configuration
        if cached and cached.selection==selection and (explicit or override or registry_stamp is not None):
            if (self._stamp(cached.path),registry_stamp)==cached.stamp:
                return cached
        path,record=(explicit,None) if explicit else select_asset_checkpoint(self.root)
        checkpoint_stamp=self._stamp(path)
        if cached and cached.selection==selection and cached.path==path and cached.stamp==(checkpoint_stamp,registry_stamp):
            return cached
        digest=file_digest(path)
        evaluation=None
        if record is not None and record.get("sha256") and record["sha256"]!=digest:
            raise ValueError("Registered model checksum mismatch; evaluate the replacement before use")
        if record is None and registry_stamp is not None:
            record = json.loads(registry.read_text(encoding="utf-8"))
        if record:
            if record.get("sha256") == digest and record.get("observed_test_map50") is not None:
                scores = record.get("per_class_test_ap50")
                goal = per_class_target({"per_class": {name: {"map50": value} for name, value in scores.items()}},
                                        target=record.get("target", 0.98)) if scores is not None else None
                evaluation = EvaluationSummary(value=record["observed_test_map50"], target=record.get("target", 0.98),
                                               per_class_ap50=goal["per_class_ap50"] if goal else None,
                                               minimum_class_ap50=goal["minimum_class_ap50"] if goal else None,
                                               all_classes_target_met=goal["all_classes_target_met"] if goal else None,
                                               per_class_test_images=record.get("per_class_test_images"),
                                               per_class_test_objects=record.get("per_class_test_objects"))
        info = ModelInfo(model_id=digest, loaded=False, classes=[AssetClass(id=cid, name=name) for cid, name in CLASS_NAMES.items()],
                         image_size=self.settings.image_size, evaluation=evaluation)
        if checkpoint_stamp is None or (self._stamp(path),self._stamp(registry))!=(checkpoint_stamp,registry_stamp):
            raise ValueError("Checkpoint or registry changed during verification")
        self._configuration=ModelConfiguration(path,info,(checkpoint_stamp,registry_stamp),selection)
        return self._configuration

    def prepare_handle(self, path, digest) -> ModelHandle:
        loader = self.loader
        if loader is None:
            from asset_inventory import AssetDetector
            loader = AssetDetector
        if file_digest(path)!=digest:
            raise ValueError("Checkpoint checksum changed before loading")
        detector = loader(path, imgsz=self.settings.image_size, device=self.settings.device)
        if detector.model.names!=CLASS_NAMES or file_digest(path)!=digest:
            raise ValueError("Model class contract or file changed during loading")
        info=ModelInfo(model_id=digest,loaded=True,classes=[AssetClass(id=cid,name=name) for cid,name in CLASS_NAMES.items()],
                       image_size=self.settings.image_size)
        return ModelHandle(detector,info)

    def activate_prepared(self, handle: ModelHandle) -> ModelHandle:
        with self._lock:
            configured=self._configured()
            info=configured.info
            if info.model_id!=handle.info.model_id:
                raise ValueError("Prepared checkpoint no longer matches the registry")
            self._handle=ModelHandle(handle.detector,info.model_copy(update={"loaded":True}))
            self._loaded_configuration=configured
            return self._handle

    def note_failure(self, digest: str) -> None:
        if self.failure_hook:
            self.failure_hook(digest)

    def _note_reload_failure(self):
        try:
            digest=json.loads((self.root/"models/registry.json").read_bytes())["sha256"]
        except (KeyError,ValueError,OSError):
            digest=self._handle.info.model_id if self._handle else ""
        self.note_failure(digest)

    def get(self):
        with self._lock:
            try:
                configured=self._configured()
                if self._handle is not None and configured is self._loaded_configuration:
                    return self._handle
                handle=self._handle
                if handle is None or handle.info.model_id!=configured.info.model_id:
                    handle=self.prepare_handle(configured.path,configured.info.model_id)
                return self.activate_prepared(handle)
            except Exception as exc:
                logger.exception("Unable to load configured asset model")
                self._note_reload_failure()
                if self._handle is not None:
                    return self._handle
                raise ApiError(503, "model_unavailable", "The detection model is unavailable") from exc

    def info(self):
        with self._lock:
            try:
                configured=self._configured()
                if self._handle is not None and configured is self._loaded_configuration:
                    return self._handle.info
                info=configured.info
                if self._handle is not None and info.model_id==self._handle.info.model_id:
                    return self.activate_prepared(self._handle).info
                return info
            except Exception as exc:
                self._note_reload_failure()
                if self._handle is not None:
                    return self._handle.info
                raise ApiError(503, "model_unavailable", "The detection model is unavailable") from exc


class InferenceService:
    def __init__(self, settings: Settings, provider=None):
        self.settings = settings
        self.provider = provider if provider is not None else ModelProvider(settings)
        self.store = ResultStore(settings)
        self._processing = BoundedSemaphore(1)
        self._waiting = BoundedSemaphore(3)

    @contextmanager
    def camera_slot(self):
        """Give live frames a non-queuing slot shared with regular inference."""
        acquired = self._processing.acquire(blocking=False)
        if not acquired:
            raise ApiError(429, "camera_inference_busy", "The detector is processing another request")
        try:
            yield
        finally:
            self._processing.release()

    def run(self, uploads, *, kind, confidence=0.25, iou=0.5, deduplicate=False, detail=False, owner=None,
            title="", note="", source="upload", profile: InferenceProfile | None = None):
        # Bound the waiting backlog and wait time before any request decodes images.
        acquired = self._processing.acquire(blocking=False)
        if not acquired and self._waiting.acquire(blocking=False):
            try:
                acquired = self._processing.acquire(timeout=self.settings.inference_queue_timeout)
            finally:
                self._waiting.release()
        if not acquired:
            raise ApiError(429, "inference_busy", "Máy chủ đang nhận diện ảnh khác. Vui lòng thử lại sau.")
        try:
            return self._execute(uploads, kind=kind, confidence=confidence, iou=iou, deduplicate=deduplicate,
                                 detail=detail if profile is None else profile=="accuracy",owner=owner,title=title,
                                 note=note,source=source,profile=profile)
        finally:
            self._processing.release()

    def _execute(self, uploads, *, kind, confidence, iou, deduplicate, detail, owner, title, note, source, profile):
        if not uploads:
            raise ApiError(422, "image_required", "Upload at least one image")
        if len(uploads) > self.settings.max_images:
            raise ApiError(413, "too_many_images", f"At most {self.settings.max_images} images are allowed")
        started = perf_counter()
        job_id = self.store.create()
        handle = None
        try:
            filenames = {}
            for index, upload in enumerate(uploads, 1):
                image_id = f"{index:04d}"
                _, filenames[image_id] = self.store.save_upload(job_id, image_id, upload)
            handle = self.provider.get()
            detector = handle.detector
            images = []
            def capture(result):
                image_id = Path(result["image"]).stem
                raw = result["_raw_result"]
                height, width = raw.orig_img.shape[:2]
                detector.save_result_image(result["image"], self.store.directory(job_id) / "previews" / f"{image_id}.jpg", result)
                base = f"/api/v1/results/{job_id}/images/{image_id}"
                assessment = None
                if profile:
                    def alternate(pixels):
                        return detector.detect(pixels,conf=confidence,iou=iou,imgsz=self.settings.image_size,
                                               retain_raw=False)["detections"]
                    try:
                        assessment=inspect_view(raw.orig_img,result["detections"],alternate,profile)
                    except (RuntimeError,ValueError,TypeError,KeyError,ApiError):
                        logger.warning("Cross-view diagnostic unavailable",exc_info=True)
                        assessment={"state":"unavailable","reason":"alternate_inference_failed"}
                images.append(ImageResult(image_id=image_id, filename=filenames[image_id], width=width, height=height,
                                          detections=result["detections"], counts=result["counts"], total=result["total"],
                                          original_url=base + "/original", annotated_url=base + "/annotated",cross_view=assessment))
            if kind == "detection":
                source_image = next((self.store.directory(job_id) / "inputs").iterdir())
                result = detector.detect(source_image, conf=confidence, imgsz=self.settings.image_size, iou=iou, detail=detail)
                capture(result)
                counts = dict(result["counts"])
                totals = {"raw_counts": counts, "raw_total": result["total"], "inventory_counts": counts,
                          "inventory_total": result["total"], "duplicates_removed": 0}
            else:
                from asset_inventory import InventorySystem
                from asset_inventory.inventory.engine import InventoryLimitError
                inventory = InventorySystem(model_path=None, detector=detector, deduplicate=deduplicate)
                try:
                    result = inventory.process_folder(self.store.directory(job_id) / "inputs", conf=confidence,
                                                      imgsz=self.settings.image_size, iou=iou, batch_size=1,
                                                      retain_raw=False, on_image=capture, max_comparisons=self.settings.max_match_pairs, detail=detail)
                except InventoryLimitError as exc:
                    raise ApiError(413, "matching_limit", str(exc)) from exc
                totals = {name: result[name] for name in ("raw_counts", "raw_total", "inventory_counts", "inventory_total", "duplicates_removed")}
            response = JobResult(id=job_id, kind=kind, created_at=datetime.now(timezone.utc).isoformat(),
                                 title=title,note=note,source=source,
                                 model_id=handle.info.model_id,
                                 options=InferenceOptions(confidence=confidence, iou=iou, image_size=self.settings.image_size,
                                                          deduplicate=deduplicate, detail=detail, profile=profile),
                                 images=images, number_of_images=len(images), elapsed_ms=round((perf_counter() - started) * 1000, 2), **totals)
            self.store.save_result(response,owner)
            return response
        except Exception as exc:
            self.store.discard(job_id)
            if type(exc).__name__ == "OutOfMemoryError" and type(exc).__module__.startswith("torch"):
                raise ApiError(503, "device_busy", "The device has insufficient memory; retry with fewer or smaller images") from exc
            if handle is not None and not isinstance(exc,(ApiError,OSError)) and hasattr(self.provider,"note_failure"):
                self.provider.note_failure(handle.info.model_id)
            raise
