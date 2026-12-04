"""Decode and score local camera frames without loading YOLO."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from math import isfinite
from typing import Iterable

from PIL import Image, ImageOps, UnidentifiedImageError

from asset_inventory.server.api.camera_schemas import CollectionConfig, Priority, Quality
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.api.schemas import Detection

FORMATS = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}


class InvalidFrame(ApiError):
    """An upload rejected after reading all of its bounded bytes."""

    def __init__(self, status: int, code: str, message: str, digest: str):
        super().__init__(status, code, message)
        self.digest = digest


@dataclass(frozen=True)
class CameraImage:
    data: bytes
    picture: Image.Image
    mime: str
    digest: str

    @property
    def size(self) -> tuple[int, int]:
        return self.picture.size


def read_frame(upload, max_bytes: int, max_pixels: int) -> CameraImage:
    """Validate actual bytes and dimensions before allocating the decoded frame."""
    data = upload.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ApiError(413, "file_too_large", "Camera frame exceeds the byte limit")
    digest = sha256(data).hexdigest()
    try:
        with Image.open(BytesIO(data)) as original:
            mime = FORMATS.get(original.format)
            if mime is None or getattr(original, "is_animated", False):
                raise InvalidFrame(415, "unsupported_image", "Use a still JPEG, PNG or WebP image", digest)
            if original.width * original.height > max_pixels:
                raise InvalidFrame(413, "image_too_large", "Camera frame exceeds the pixel limit", digest)
            original.verify()
        with Image.open(BytesIO(data)) as original:
            picture = ImageOps.exif_transpose(original).convert("RGB")
        return CameraImage(data, picture, mime, digest)
    except Image.DecompressionBombError as exc:
        raise InvalidFrame(413, "image_too_large", "Camera frame exceeds the pixel limit", digest) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidFrame(422, "invalid_image", "The camera frame cannot be decoded", digest) from exc


def perceptual_signature(grayscale: Image.Image) -> int:
    """Compute the shared 64-bit grayscale DCT signature."""
    import cv2
    import numpy as np

    signature = cv2.dct(np.asarray(grayscale.resize((32, 32)), dtype=np.float32))[:8, :8].flatten()
    bits = signature > np.median(signature[1:])
    bits[0] = False
    return sum(int(bit) << index for index, bit in enumerate(bits))


def image_quality(frame: CameraImage, config: CollectionConfig) -> tuple[Quality, str, str | None]:
    """Measure bounded-size grayscale statistics and a 64-bit DCT hash."""
    import cv2
    import numpy as np

    grayscale = frame.picture.convert("L")
    grayscale.thumbnail((640, 640))
    gray = np.asarray(grayscale)
    sharpness = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 3)
    brightness = round(float(gray.mean()), 3)
    perceptual = f"{perceptual_signature(grayscale):016x}"
    warnings = []
    if sharpness < 55:
        warnings.append("soft_focus")
    if brightness < 55:
        warnings.append("low_light")
    if brightness > 225:
        warnings.append("overexposed")
    score = .65 * min(1, sharpness / 120) + .35 * (1 - abs(brightness - 128) / 128)
    info = Quality(sharpness=sharpness, brightness=brightness, score=round(max(0, score), 4), warnings=warnings)
    if min(frame.size) < config.min_side:
        return info, perceptual, "resolution_below_minimum"
    if sharpness < config.blur_floor:
        return info, perceptual, "severe_blur"
    if brightness < config.brightness_floor:
        return info, perceptual, "too_dark"
    return info, perceptual, None


def hash_distance(left: str, right: str) -> int:
    """Compare DCT hashes by Hamming distance."""
    return (int(left, 16) ^ int(right, 16)).bit_count()


def score_sample(
    detections: Iterable[Detection],
    area: int,
    distance: int | None,
    ap50: float | None,
    scarcity: float | None,
    *,
    hint: str,
    new_condition: bool,
    config: CollectionConfig,
    quality: Quality,
    occluded: bool = False,
) -> Priority:
    """Renormalize configured weights over observed components only."""
    items = list(detections)
    certainty = min((item.confidence for item in items), default=None)
    uncertainty = 1 - certainty if certainty is not None else None
    novelty = min(1., distance / 20) if distance is not None else None
    if new_condition:
        novelty = 1.
    weakness_values = [value for value in (1-ap50 if ap50 is not None else None, scarcity)
                       if value is not None and isfinite(value) and 0 <= value <= 1]
    class_weakness = max(weakness_values, default=None)
    smallest = min(((item.bbox.x2-item.bbox.x1)*(item.bbox.y2-item.bbox.y1)/area for item in items), default=None)
    hardness = max(0., 1-min(1., smallest/.04)) if smallest is not None else None
    if hint in ("missed", "wrong_class", "background"):
        hardness = 1.
    if occluded:
        hardness = max(hardness or 0., .8)
    if quality.warnings:
        hardness = max(hardness or 0., .55)
    components = {"uncertainty": uncertainty, "novelty": novelty, "class_weakness": class_weakness, "hardness": hardness}
    weights = config.weights.model_dump()
    used = [(value, weights[key]) for key, value in components.items() if value is not None]
    weight = sum(weight for _, weight in used)
    score = round(sum(value*mass for value, mass in used)/weight, 4) if weight else None
    reasons = []
    if certainty is not None and certainty < .55:
        reasons.append("low_confidence")
    if smallest is not None and smallest < .04:
        reasons.append("small_object")
    if new_condition:
        reasons.append("new_confirmed_condition")
    if distance is not None and distance >= 10:
        reasons.append("image_novelty")
    if ap50 is not None and ap50 < .75:
        reasons.append("weak_class")
    if scarcity is not None and scarcity > .5:
        reasons.append("low_camera_coverage")
    if hint in ("missed", "wrong_class", "background"):
        reasons.append("user_" + hint)
    if occluded:
        reasons.append("confirmed_occlusion")
    if quality.warnings:
        reasons.extend(quality.warnings)
    return Priority(score=score, components=components, reasons=reasons)
