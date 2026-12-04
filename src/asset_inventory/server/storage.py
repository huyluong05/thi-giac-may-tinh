"""Scoped result storage. User filenames are display metadata, never paths."""
import io
from pathlib import Path
import re
import shutil
import logging
from threading import Lock
from uuid import uuid4

from PIL import Image, UnidentifiedImageError

from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.api.schemas import JobResult
from asset_inventory.server.config import Settings
from asset_inventory.server.database import Database

logger = logging.getLogger(__name__)

_FORMATS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp"}


class ResultStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.root = settings.output_dir.resolve()
        self.database = Database(settings.database_path or self.root / "inventory.sqlite3")
        self._import_lock = Lock()

    def create(self):
        job_id = uuid4().hex
        directory = self.directory(job_id)
        (directory / "inputs").mkdir(parents=True)
        (directory / "previews").mkdir()
        return job_id

    def directory(self, job_id):
        if not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise ApiError(404, "result_not_found", "Result not found")
        directory = (self.root / job_id).resolve()
        if directory.parent != self.root:
            raise ApiError(404, "result_not_found", "Result not found")
        return directory

    def save_upload(self, job_id, image_id, upload):
        data = upload.file.read(self.settings.max_file_bytes + 1)
        if len(data) > self.settings.max_file_bytes:
            raise ApiError(413, "file_too_large", "An image exceeds the upload limit")
        if not data:
            raise ApiError(422, "empty_image", "An uploaded image is empty")
        try:
            with Image.open(io.BytesIO(data)) as image:
                extension = _FORMATS.get(image.format)
                if extension is None:
                    raise ApiError(415, "unsupported_image", "Use JPEG, PNG, WebP, or BMP images")
                if image.width * image.height > self.settings.max_pixels:
                    raise ApiError(413, "image_too_large", "Image dimensions exceed the pixel limit")
                image.verify()
        except Image.DecompressionBombError as exc:
            raise ApiError(413, "image_too_large", "Image dimensions exceed the pixel limit") from exc
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ApiError(422, "invalid_image", "The uploaded data is not a decodable image") from exc
        path = self.directory(job_id) / "inputs" / (image_id + extension)
        path.write_bytes(data)
        filename = (upload.filename or "image").replace("\\", "/").rsplit("/", 1)[-1][:200]
        return path, filename

    def save_result(self, result: JobResult, owner=None):
        path = self.directory(result.id) / "result.json"
        pending = path.with_suffix(".pending.json")
        pending.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        with self._import_lock:
            pending.replace(path)
            self.database.save(result,owner)

    def result(self, job_id, owner=None):
        self.directory(job_id)
        stored = self.database.get(job_id,owner)
        if stored is not None:
            return stored
        path = self.directory(job_id) / "result.json"
        if owner is not None or not path.is_file():
            raise ApiError(404, "result_not_found", "Result not found")
        result = JobResult.model_validate_json(path.read_text(encoding="utf-8"))
        if result.id != job_id:
            raise ApiError(404, "result_not_found", "Result not found")
        self.database.save(result)
        return result

    def import_legacy(self) -> int:
        """Index existing completed JSON results once; preserve every original artifact."""
        with self._import_lock:
            key = "legacy_import_v1"
            old = self.database.metadata(key)
            if old is not None:
                return int(old)
            errors = 0
            directories = sorted(self.root.iterdir()) if self.root.is_dir() else []
            for directory in directories:
                if directory.is_symlink() or not directory.is_dir() or not re.fullmatch(r"[0-9a-f]{32}", directory.name):
                    continue
                path = directory / "result.json"
                if not path.is_file() or path.is_symlink():
                    continue
                try:
                    result = JobResult.model_validate_json(path.read_text(encoding="utf-8"))
                    if result.id != directory.name:
                        raise ValueError("Result ID differs from its directory")
                except (ValueError, OSError):
                    errors += 1
                    logger.warning("Legacy result could not be indexed: %s", directory.name)
                    continue
                self.database.save(result)
            self.database.metadata(key, str(errors))
            return errors

    def history(self, query: str, class_id: int | None, limit: int, offset: int, **filters) -> dict:
        """Return persisted search results across browser and application restarts."""
        errors = self.import_legacy() if filters.get("owner") is None else 0
        return {**self.database.history(query.strip(), class_id, limit, offset, **filters), "import_errors": errors}

    def stats(self, owner=None) -> dict:
        """Include earlier file-based results in database statistics."""
        if owner is None:
            self.import_legacy()
        return self.database.stats(owner)

    def add_feedback(self, job_id, payload, owner=None, actor=None):
        """Validate image/prediction membership without modifying the measured result."""
        result = self.result(job_id,owner)
        image = next((i for i in result.images if i.image_id == payload.image_id), None)
        if image is None:
            raise ApiError(404, "image_not_found", "Image not found")
        if payload.detection_index is not None:
            if payload.detection_index >= len(image.detections):
                raise ApiError(422, "invalid_detection", "Selected prediction does not exist")
            if payload.kind == "wrong_class" and payload.expected_class_id == image.detections[payload.detection_index].class_id:
                raise ApiError(422, "unchanged_class", "Select a different correct class")
        return self.database.add_feedback(job_id, payload.model_dump(),actor)

    def artifact(self, job_id, image_id, variant, owner=None):
        result = self.result(job_id,owner)
        if image_id not in {image.image_id for image in result.images}:
            raise ApiError(404, "image_not_found", "Image not found")
        directory = self.directory(job_id)
        if variant == "annotated":
            path = directory / "previews" / f"{image_id}.jpg"
        elif variant == "original":
            paths = list((directory / "inputs").glob(image_id + ".*"))
            path = paths[0] if len(paths) == 1 else None
        else:
            path = None
        if path is None or not path.resolve().is_relative_to(directory.resolve()) or not path.is_file():
            raise ApiError(404, "image_not_found", "Image not found")
        return path

    def discard(self, job_id):
        directory = self.directory(job_id)
        if directory.is_dir():
            shutil.rmtree(directory)
