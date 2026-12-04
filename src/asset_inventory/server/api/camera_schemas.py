"""Public, versioned contracts for local camera collection."""
from typing import Annotated, Literal

from pydantic import Field, model_validator

from asset_inventory.server.api.schemas import Contract, Detection, Ratio

CameraID = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
FrameID = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]
ClassID = Annotated[int, Field(ge=0, le=9)]
Mode = Literal["guided", "smart"]
ReviewStatus = Literal["pending_review", "needs_detailed_review", "rejected"]
Condition = Literal["front", "back", "left", "right", "oblique_left", "oblique_right", "top",
                    "near", "far", "normal_light", "low_light", "backlit", "partially_occluded", "complex_background"]
Hint = Literal["object", "missed", "wrong_class", "background"]
CaptureOutcome = Literal["saved", "exact_duplicate", "near_duplicate", "quality_rejected", "low_priority"]


class ScoreWeights(Contract):
    uncertainty: Ratio = .30
    novelty: Ratio = .30
    class_weakness: Ratio = .25
    hardness: Ratio = .15

    @model_validator(mode="after")
    def positive(self):
        if not sum(self.model_dump().values()):
            raise ValueError("At least one weight must be positive")
        return self


class CollectionConfig(Contract):
    min_side: Annotated[int, Field(ge=64, le=720)] = 320
    blur_floor: Annotated[float, Field(ge=0, le=150)] = 5
    brightness_floor: Annotated[float, Field(ge=0, le=65)] = 5
    near_distance: Annotated[int, Field(ge=0, le=16)] = 4
    min_priority: Ratio = .48
    attempt_interval_s: Annotated[int, Field(ge=2, le=60)] = 4
    periodic_interval_s: Annotated[int, Field(ge=5, le=300)] = 20
    weights: ScoreWeights = Field(default_factory=ScoreWeights)


class CameraConfig(Contract):
    cpu_inference: bool
    max_frame_bytes: int
    max_pixels: int
    max_samples_session: int
    max_samples_total: int
    max_store_bytes: int
    min_delay_ms: int
    defaults: CollectionConfig


class StartSession(Contract):
    request_id: CameraID | None = None
    collection_split: Literal["train", "val", "holdout"] | None = None
    location: Annotated[str, Field(max_length=100)] = ""
    name: Annotated[str, Field(min_length=1, max_length=80)]
    mode: Mode
    consent: Literal[True]
    source: Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")]
    asset_code: Annotated[str, Field(max_length=80)] = ""
    target_class_id: ClassID | None = None
    config: CollectionConfig = Field(default_factory=CollectionConfig)

    @model_validator(mode="after")
    def guided_class(self):
        self.name = self.name.strip()
        if not self.name:
            raise ValueError("Enter a session name")
        if self.mode == "guided" and self.target_class_id is None:
            raise ValueError("Guided collection needs a target class")
        if not self.asset_code.strip():
            self.asset_code = ""
        return self


class SessionControl(Contract):
    action: Literal["pause", "resume", "enable_auto", "disable_auto", "end"]


class CameraSession(Contract):
    id: CameraID
    name: str
    mode: Mode
    source: str
    collection_split: Literal["train", "val", "holdout"] | None = None
    asset_code: str
    target_class_id: ClassID | None
    config: CollectionConfig
    started_at: str
    ended_at: str | None
    state: Literal["active", "paused", "ended"]
    auto_enabled: bool
    frames_processed: int
    saved: int
    rejected_attempts: int
    near_duplicates: int
    exact_duplicates: int
    pending: int
    model_id: str | None


class SessionPage(Contract):
    items: list[CameraSession]
    total: int


class FrameResult(Contract):
    frame_id: FrameID
    width: int
    height: int
    model_id: str
    inference_ms: float
    min_delay_ms: int
    prediction_id: CameraID
    detections: list[Detection]


class Quality(Contract):
    sharpness: float
    brightness: float
    score: Ratio
    warnings: list[str]


class Priority(Contract):
    score: Ratio | None
    components: dict[str, Ratio | None]
    reasons: list[str]


class CameraAnnotation(Detection):
    model_id: str
    verification_status: Literal["pending_review"] = "pending_review"


class CameraSample(Contract):
    id: CameraID
    session_id: CameraID
    source: str
    created_at: str
    frame_id: FrameID
    width: int
    height: int
    size_bytes: int
    sha256: str
    perceptual_hash: str
    model_id: str | None
    detections: list[CameraAnnotation]
    annotation_status: Literal["unverified", "unlabeled"]
    target_class_id: ClassID | None
    asset_code: str
    source_group: str
    condition: Condition | None
    hint: Hint
    quality: Quality
    priority: Priority
    reason: Literal["manual", "priority", "periodic"]
    review_status: ReviewStatus
    review_note: str
    image_url: str | None
    video_offset_ms: Annotated[int, Field(ge=0, le=86_400_000)] | None = None


class CaptureResult(Contract):
    outcome: CaptureOutcome
    reason: str
    quality: Quality
    priority: Priority | None = None
    sample: CameraSample | None = None
    session: CameraSession


class CameraAttempt(Contract):
    frame_id: FrameID
    outcome: CaptureOutcome
    reason: str
    created_at: str | None
    quality: Quality | None
    priority: Priority | None
    sample_id: CameraID | None


class CameraAttemptPage(Contract):
    items: list[CameraAttempt]
    total: int
    offset: int


class ReviewInput(Contract):
    status: Literal["needs_detailed_review", "rejected"]
    note: Annotated[str, Field(max_length=500)] = ""


class SamplePage(Contract):
    items: list[CameraSample]
    total: int
    offset: int


class ClassProgress(Contract):
    class_id: ClassID
    class_name: str
    samples: int
    pending: int
    rejected: int
    verified: int
    near_duplicates: int
    sessions: int
    physical_assets: int
    conditions: dict[str, int]
    quality_warnings: int
    ap50: Ratio | None


class CameraStats(Contract):
    classes: list[ClassProgress]
    samples: int
    images_pending: int
    rejected_attempts: int
    near_duplicates: int
    exact_duplicates: int
    bytes_used: int
    model_id: str | None
