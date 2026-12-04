"""Public contracts for reviewed camera annotations and staged datasets."""

from typing import Annotated, Literal

from pydantic import Field

from asset_inventory.server.api.camera_schemas import CameraID, CameraSample, ClassID, Ratio
from asset_inventory.server.api.schemas import Box, Contract

Split = Literal["train", "val", "holdout"]
ReviewState = Literal["pending", "draft", "approved", "negative", "rejected"]
NegativeKind = Literal["background", "hard_negative"]
ErrorKind = Literal["false_positive", "false_negative", "class_confusion", "localization",
                    "duplicate_detection", "small_object", "occlusion", "background_confusion"]
QueueOrder = Literal["priority", "low_confidence", "weak_class", "feedback", "small", "diverse", "newest",
                     "no_detection", "hard_negative", "routine"]
Token = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]


class EditBox(Contract):
    id: Token
    class_id: Annotated[int, Field(strict=True, ge=0, le=9)]
    bbox: Box
    origin_id: Token | None = None
    small: bool = False
    occluded: bool = False


class SuggestedBox(Contract):
    id: Token
    image_id: CameraID
    class_id: ClassID
    bbox: Box
    confidence: Ratio
    model_id: str
    model_checksum: str
    created_at: str
    source: Literal["camera", "pseudo"]
    verification: Literal["unverified"] = "unverified"


class EditRequest(Contract):
    revision: Annotated[int, Field(ge=0)]
    suggestion_id: Token | None = None
    action: Literal["draft", "approve", "reject", "negative"]
    boxes: list[EditBox] = Field(default_factory=list, max_length=250)
    note: str = Field(default="", max_length=1500)
    complete: bool = False
    negative_kind: NegativeKind | None = None


class MinedError(Contract):
    category: ErrorKind
    class_id: ClassID
    predicted_class_id: ClassID | None = None
    before_id: Token | None = None
    after_id: Token | None = None
    iou: Ratio | None = None
    confirmed_attributes: list[Literal["small", "occluded"]] = Field(default_factory=list)
    evidence: Literal["iou", "reviewer", "reviewer_and_iou"]


class Revision(Contract):
    revision: int
    state: ReviewState
    boxes: list[EditBox]
    note: str
    confirmed: bool
    negative_kind: NegativeKind | None
    model_id: str | None
    suggestion_id: str | None
    created_at: str
    errors: list[MinedError]
    warnings: list[str]
    changes: list[dict]


class SuggestionVersion(Contract):
    id: str
    model_id: str | None
    created_at: str
    source: Literal["camera", "pseudo"]
    boxes: list[SuggestedBox]


class AnnotationImage(Contract):
    sample: CameraSample
    state: ReviewState
    revision: int
    split: Split | None
    location: str | None
    current: SuggestionVersion | None
    original: SuggestionVersion | None
    edit: Revision | None
    warnings: list[str]


class AnnotationHistory(Contract):
    revisions: list[Revision]
    suggestions: list[SuggestionVersion]


class QueueItem(Contract):
    id: CameraID
    session_id: CameraID
    session_name: str
    class_id: ClassID | None
    state: ReviewState
    split: Split | None
    priority: Ratio | None
    components: dict[str, Ratio | None]
    source_group: str
    diversity_group: str
    hint: str
    reason: str
    model_id: str | None
    created_at: str
    thumbnail_url: str | None


class QueuePage(Contract):
    items: list[QueueItem]
    total: int
    offset: int


class SourcePolicy(Contract):
    split: Split
    location: str = Field(default="", max_length=100)


class SessionSource(Contract):
    id: CameraID
    name: str
    split: Split | None
    location: str | None


class PseudoRequest(Contract):
    session_id: CameraID
    sample_id: CameraID | None = None
    limit: Annotated[int, Field(ge=1, le=8)] = 4
    confidence: Ratio = .25
    compare_new_model: bool = False


class PseudoResult(Contract):
    model_id: str
    processed: int
    skipped: int
    boxes: int
    image_ids: list[CameraID]


class PriorityWeights(Contract):
    uncertainty: Ratio = .25
    novelty: Ratio = .25
    class_weakness: Ratio = .20
    error_severity: Ratio = .15
    sample_hardness: Ratio = .10
    dataset_imbalance: Ratio = .05


class ExportRequest(Contract):
    split: Split = "train"
    limit: Annotated[int, Field(ge=1, le=1800)] = 1800


class ExportResult(Contract):
    id: CameraID
    split: Split
    images: int
    negatives: int
    boxes: int
    download_url: str


class Readiness(Contract):
    status: Literal["NOT_READY", "COLLECTING", "REVIEW_REQUIRED", "AUDIT_FAILED",
                    "READY_FOR_DATASET_BUILD", "READY_FOR_TRAINING"]
    missing: list[str]
    eligible: dict[str, int]
    gpu: str
    groups_by_split: dict[str, int]
    conflicts: dict[str, list[str]]
    baseline_model_id: str | None


class LearningReport(Contract):
    model_id: str | None
    benchmark: dict
    target: Ratio
    states: dict[str, int]
    total: int
    classes: list[dict]
    corrections: dict[str, int]
    recommendations: list[ClassID]
    guidance: dict
    source_groups: int
    near_groups: int
    physical_assets: int
    audit_failures: int
    verified_confusion: list[list[int]]
    source_warnings: dict[str, int]
    readiness: Readiness
    adaptive_ranking: dict
    research_target: dict
