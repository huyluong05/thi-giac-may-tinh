"""Version 1 public response contracts. No numpy arrays or internal file paths."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from uuid import uuid4


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AssetClass(Contract):
    id: int
    name: str


class EvaluationSummary(Contract):
    metric: Literal["mAP50"] = "mAP50"
    value: float = Field(ge=0, le=1)
    target: float = 0.98
    split: str = "held-out test"
    target_scope: Literal["each_class"] = "each_class"
    per_class_ap50: dict[str, float | None] | None = None
    minimum_class_ap50: float | None = Field(default=None, ge=0, le=1)
    all_classes_target_met: bool | None = None
    per_class_test_images: dict[str, int] | None = None
    per_class_test_objects: dict[str, int] | None = None


class ModelInfo(Contract):
    model_id: str
    name: str = "Asset Inventory"
    loaded: bool
    classes: list[AssetClass]
    image_size: int
    evaluation: EvaluationSummary | None = None


class Box(Contract):
    x1: float
    y1: float
    x2: float
    y2: float


class Detection(Contract):
    class_id: int
    class_name: str
    confidence: float = Field(ge=0, le=1)
    confidence_percent: float = Field(ge=0, le=100)
    bbox: Box


InferenceProfile = Literal["fast", "balanced", "accuracy"]


class CrossViewReport(Contract):
    state: Literal["skipped", "agreement", "conflict", "inconclusive", "unavailable"]
    reason: str
    supported: int | None = None
    conflicting: int | None = None
    primary_only: int | None = None
    alternate_only: int | None = None
    extra_ms: float | None = None


class ImageResult(Contract):
    image_id: str
    filename: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    detections: list[Detection]
    counts: dict[str, int]
    total: int = Field(ge=0)
    original_url: str
    annotated_url: str
    cross_view: CrossViewReport | None = None


class InferenceOptions(Contract):
    detail: bool = False
    confidence: float
    iou: float
    image_size: int
    deduplicate: bool
    profile: InferenceProfile | None = None


class JobResult(Contract):
    id: str
    kind: Literal["detection", "inventory"]
    created_at: str
    model_id: str
    options: InferenceOptions
    images: list[ImageResult]
    number_of_images: int
    raw_counts: dict[str, int]
    raw_total: int
    inventory_counts: dict[str, int]
    inventory_total: int
    duplicates_removed: int
    elapsed_ms: float
    title: str = ""
    note: str = ""
    source: Literal["upload", "camera"] = "upload"


class HistoryItem(Contract):
    id: str
    kind: Literal["detection", "inventory"]
    created_at: str
    model_id: str
    number_of_images: int
    raw_total: int
    inventory_total: int
    files: list[str]
    feedback_count: int
    thumbnail_url: str | None = None
    title: str = ""
    source: Literal["upload", "camera"] = "upload"


class HistoryPage(Contract):
    items: list[HistoryItem]
    total: int
    limit: int
    offset: int
    import_errors: int = 0


class HistoryStats(Contract):
    jobs: int
    inventories: int = 0
    images: int
    detections: int
    feedback: int
    counts: dict[str, int]


class WorkspaceSettings(Contract):
    version: str | None
    device: str | None
    max_file_bytes: int = Field(gt=0)
    max_request_bytes: int = Field(gt=0)
    max_images: int = Field(gt=0)
    max_pixels: int = Field(gt=0)
    image_size: int = Field(gt=0)
    formats: list[Literal["JPEG", "PNG", "WebP", "BMP"]]


class ActivityDay(Contract):
    day: str
    jobs: int = Field(ge=0)
    images: int = Field(ge=0)
    detections: int = Field(ge=0)


class ActivitySeries(Contract):
    days: list[ActivityDay]


Ratio = Annotated[float, Field(ge=0, le=1)]
Count = Annotated[int, Field(ge=0)]
PositiveCount = Annotated[int, Field(gt=0)]
Checksum = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
EvaluationSplit = Literal["val", "test"]


class MetricScores(Contract):
    precision: Ratio | None
    recall: Ratio | None
    map50: Ratio | None
    map50_95: Ratio | None


class ClassMetrics(MetricScores):
    images: Count | None
    instances: Count | None
    objects: Count | None
    false_positive: Count | None = None
    false_negative: Count | None = None
    source_groups: Count | None = None


class WorkspaceEvaluation(Contract):
    role: Literal["serving", "candidate"]
    source: str
    updated_at: str | None
    model_id: Checksum
    split: EvaluationSplit
    images: Count | None
    metrics: MetricScores
    per_class: dict[str, ClassMetrics]
    signature: tuple[Checksum, Checksum, EvaluationSplit, PositiveCount, PositiveCount] | None
    run: str | None = None
    scope: Literal["historical_regression", "historical_test", "real_validation"] | None = None
    confusion_matrix: list[list[Count]] | None = None


class WorkspaceHistoricalEvaluation(Contract):
    source: str
    updated_at: str | None
    model_id: Checksum | None
    candidate_id: Checksum | None
    published: bool


class WorkspaceModelManifest(Contract):
    updated_at: str | None
    training_epoch: Count | None
    independent_certified: bool | None


class WorkspacePerformance(Contract):
    model_id: str
    target: Ratio
    records: list[WorkspaceEvaluation]
    historical: WorkspaceHistoricalEvaluation | None
    manifest: WorkspaceModelManifest | None


class DatasetClassCounts(Contract):
    images: Count | None
    boxes: Count | None


class WorkspaceDatasetQuality(Contract):
    technical_passed: bool
    duplicate_boxes: Count | None
    clipped_boxes: Count | None
    filtered_fragments: Count | None
    pending_findings: Count | None
    grouping: str | None


class WorkspaceDatasetSummary(Contract):
    name: str
    source: str
    updated_at: str | None
    splits: dict[Literal["train", "val", "test"], Count | None]
    per_class: dict[str, DatasetClassCounts]
    augmentations: Count | None = None
    source_families: Count | None = None
    quality: WorkspaceDatasetQuality | None = None


class WorkspaceOriginalImages(Contract):
    source: str
    snapshot_at: str | None
    target: PositiveCount
    per_class: dict[str, Count | None]


class WorkspaceDatasets(Contract):
    benchmark: WorkspaceDatasetSummary | None
    original_train: WorkspaceOriginalImages | None
    standard: WorkspaceDatasetSummary | None


class WorkspaceEpoch(MetricScores):
    epoch: PositiveCount
    train_box_loss: float | None = Field(alias="train/box_loss", ge=0)
    val_box_loss: float | None = Field(alias="val/box_loss", ge=0)
    train_cls_loss: float | None = Field(alias="train/cls_loss", ge=0)
    val_cls_loss: float | None = Field(alias="val/cls_loss", ge=0)
    train_dfl_loss: float | None = Field(alias="train/dfl_loss", ge=0)
    val_dfl_loss: float | None = Field(alias="val/dfl_loss", ge=0)


class WorkspaceRun(Contract):
    id: str
    status: Literal["training", "completed", "failed", "review_pending", "rejected", "ready", "evaluating"] | None
    requested_epochs: Count | None
    published: bool | None
    train_images: Count | None
    updated_at: str | None
    model_id: Checksum | None
    epochs: list[WorkspaceEpoch]
    dataset: str | None
    source: str | None


class WorkspaceTraining(Contract):
    runs: list[str]
    run: WorkspaceRun | None

class FeedbackInput(Contract):
    id: str = Field(default_factory=lambda: uuid4().hex, pattern=r"^[0-9a-f]{32}$")
    image_id: str = Field(pattern=r"^[0-9]{4}$")
    kind: Literal["wrong_class", "false_positive", "missed_object", "incorrect_count", "incorrect_box", "other"]
    detection_index: int | None = Field(default=None, ge=0)
    expected_class_id: int | None = Field(default=None, ge=0, le=9)
    note: str = Field(default="", max_length=1500)
    learning_consent: bool = False

    @model_validator(mode="after")
    def valid_issue(self):
        """Require a prediction for classification errors and a class for omissions."""
        if self.kind == "missed_object":
            if self.detection_index is not None or self.expected_class_id is None:
                raise ValueError("A missed object requires a class and no detection index")
        elif self.kind in ("wrong_class", "false_positive", "incorrect_box") and self.detection_index is None:
            raise ValueError("Select the prediction being reported")
        if self.kind == "wrong_class" and self.expected_class_id is None:
            raise ValueError("Select the correct class")
        if self.kind not in ("wrong_class", "missed_object") and self.expected_class_id is not None:
            raise ValueError("This feedback type does not accept a replacement class")
        if self.kind in ("incorrect_count", "other") and (self.detection_index is not None or not self.note.strip()):
            raise ValueError("Describe the issue without selecting an individual prediction")
        self.note = self.note.strip()
        return self


class FeedbackResult(FeedbackInput):
    job_id: str
    created_at: str
    status: Literal["pending_review", "reviewing", "accepted", "rejected", "processed"] = "pending_review"
    annotation_sample: str | None = None
    submitted_by: str | None = None


class FeedbackPage(Contract):
    items: list[FeedbackResult]
    total: int
    limit: int
    offset: int


class ErrorDetail(Contract):
    code: str
    message: str
    details: list[dict] | None = None


class ErrorResponse(Contract):
    error: ErrorDetail


class TrainingMetricRow(Contract):
    role: str
    cohort: str
    class_name: str
    precision_percent: float = Field(ge=0, le=100)
    recall_percent: float = Field(ge=0, le=100)
    map50_percent: float = Field(ge=0, le=100)
    map50_95_percent: float = Field(ge=0, le=100)


class TrainingDashboard(Contract):
    configured: bool = False
    supervisor_status: str = "not_configured"
    current_run: str | None = None
    phase: str = "not_configured"
    completed_epochs: int = Field(default=0, ge=0)
    requested_epochs: int = Field(default=0, ge=0)
    current_epoch: int | None = Field(default=None, ge=1)
    activity_recent: bool = False
    activity_at: str | None = None
    training_views: int = Field(default=0, ge=0)
    train_photos_by_class: dict[str, int] = Field(default_factory=dict)
    validation_ap50: dict[str, float] = Field(default_factory=dict)
    target: float = 0.98
    target_certified: bool = False
    summary_run: str | None = None
    summary_updated_at: str | None = None
    summary_model_published: bool | None = None
    summary_main_model_id: str | None = None
    rows: list[TrainingMetricRow] = Field(default_factory=list)
