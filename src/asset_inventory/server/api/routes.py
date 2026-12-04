from datetime import date, datetime, time, timedelta, timezone
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated, Literal

from fastapi import APIRouter, BackgroundTasks, File, Form, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse

from asset_inventory.config import CLASS_NAMES
from asset_inventory.server.api.schemas import AssetClass, ErrorResponse, InferenceProfile, JobResult, ModelInfo, TrainingDashboard
from asset_inventory.server.api.schemas import ActivitySeries, HistoryPage, HistoryStats, FeedbackInput, FeedbackResult, FeedbackPage, WorkspaceSettings
from asset_inventory.server.api.schemas import WorkspaceDatasets, WorkspacePerformance, WorkspaceTraining
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.services import workspace
from asset_inventory.server.services.training import dashboard
from asset_inventory.server.portal_auth import owner_filter


def create_router(service, *, passive=None):
    router = APIRouter(prefix="/api/v1", responses={code: {"model": ErrorResponse} for code in (400, 404, 409, 413, 415, 422, 500, 503)})

    @router.get("/classes", response_model=list[AssetClass], tags=["metadata"])
    def classes():
        return [AssetClass(id=cid, name=name) for cid, name in CLASS_NAMES.items()]

    @router.get("/models/current", response_model=ModelInfo, tags=["metadata"])
    def model_info():
        return service.provider.info()

    @router.get("/training", response_model=TrainingDashboard, tags=["metadata"])
    def training_status():
        return dashboard()

    @router.get("/workspace", response_model=WorkspaceSettings, tags=["metadata"])
    def workspace_settings():
        settings = service.settings
        try:
            package_version = version("asset-inventory")
        except PackageNotFoundError:
            package_version = None
        return {"version": package_version, "device": settings.device,
                "max_file_bytes": settings.max_file_bytes, "max_request_bytes": settings.max_request_bytes,
                "max_images": settings.max_images, "max_pixels": settings.max_pixels,
                "image_size": settings.image_size, "formats": ["JPEG", "PNG", "WebP", "BMP"]}

    @router.get("/workspace/performance", response_model=WorkspacePerformance, tags=["metadata"])
    def performance():
        return workspace.evaluations(service.provider.info().model_id)

    @router.get("/workspace/dataset", response_model=WorkspaceDatasets, tags=["metadata"])
    def dataset():
        return workspace.datasets()

    @router.get("/workspace/training", response_model=WorkspaceTraining, tags=["metadata"])
    def training(run: Annotated[str | None, Query(max_length=100)] = None):
        return workspace.training(run)

    @router.post("/detections", response_model=JobResult, status_code=201, tags=["inference"],
                 responses={429: {"model": ErrorResponse}})
    def detect(request: Request, response: Response, background: BackgroundTasks,
               file: Annotated[UploadFile, File(description="JPEG, PNG, WebP, or BMP")],
               confidence: Annotated[float, Form(ge=0, le=1)] = 0.25,
               iou: Annotated[float, Form(ge=0, le=1)] = 0.5,
               detail: Annotated[bool, Form(description="Inspect overlapping image regions for small targets; increases processing time")] = False,
               profile: Annotated[InferenceProfile | None, Form()] = None):
        owner=getattr(getattr(request.state,"actor",None),"id",None)
        result = service.run([file], kind="detection", confidence=confidence, iou=iou, detail=detail,profile=profile,owner=owner)
        if passive and owner and (grant:=passive.consent_version(owner)) is not None:
            background.add_task(passive.observe_job,result,owner,grant)
        response.headers["Location"] = f"/api/v1/results/{result.id}"
        return result

    @router.post("/inventories", response_model=JobResult, status_code=201, tags=["inference"],
                 responses={429: {"model": ErrorResponse}})
    def inventory(request: Request, response: Response, background: BackgroundTasks,
                  files: Annotated[list[UploadFile], File(description="One or more images")],
                  confidence: Annotated[float, Form(ge=0, le=1)] = 0.25,
                  iou: Annotated[float, Form(ge=0, le=1)] = 0.5,
                  deduplicate: Annotated[bool, Form()] = False,
                  detail: Annotated[bool, Form()] = False,
                  profile: Annotated[InferenceProfile | None, Form()] = None,
                  title: Annotated[str, Form(max_length=100)] = "",
                  note: Annotated[str, Form(max_length=500)] = "",
                  source: Annotated[Literal["upload", "camera"], Form()] = "upload"):
        owner=getattr(getattr(request.state,"actor",None),"id",None)
        result = service.run(files, kind="inventory", confidence=confidence, iou=iou, deduplicate=deduplicate, detail=detail,
                             profile=profile,owner=owner,
                             title=title.strip(),note=note.strip(),source=source)
        if passive and owner and (grant:=passive.consent_version(owner)) is not None:
            background.add_task(passive.observe_job,result,owner,grant)
        response.headers["Location"] = f"/api/v1/results/{result.id}"
        return result

    @router.get("/results", response_model=HistoryPage, tags=["results"])
    def history(request: Request, q: str = Query(default="", max_length=200), class_id: int | None = Query(default=None, ge=0, le=9),
                limit: int = Query(default=12, ge=1, le=100), offset: int = Query(default=0, ge=0, le=1000000),
                kind: Literal["detection", "inventory"] | None = None,
                model_id: Annotated[str | None, Query(max_length=128)] = None,
                start: date | None = None, end: date | None = None, sort: Literal["newest", "oldest"] = "newest",
                timezone_minutes: int = Query(default=0, ge=-840, le=840)):
        local = timezone(timedelta(minutes=timezone_minutes))
        if start and end and start >= end:
            raise ApiError(422, "invalid_date_range", "End must follow start")
        return service.store.history(q, class_id, limit, offset, kind=kind, model_id=model_id,
                                     start=utc_boundary(start, local), end=utc_boundary(end, local), sort=sort,owner=owner_filter(request))

    @router.get("/results/stats", response_model=HistoryStats, tags=["results"])
    def history_stats(request: Request):
        return service.store.stats(owner_filter(request))

    @router.get("/results/activity", response_model=ActivitySeries, tags=["results"])
    def activity(request: Request,start: date, end: date, timezone_minutes: int = Query(default=0, ge=-840, le=840)):
        if not 0 < (end - start).days <= 366:
            raise ApiError(422, "invalid_date_range", "Choose a date range between 1 and 366 days")
        local = timezone(timedelta(minutes=timezone_minutes))
        owner=owner_filter(request)
        if owner is None:
            service.store.import_legacy()
        rows = service.store.database.activity(utc_boundary(start, local), utc_boundary(end, local), timezone_minutes,owner)
        by_day = {row["day"]: row for row in rows}
        days = [(start + timedelta(days=i)).isoformat() for i in range((end - start).days)]
        return {"days": [by_day.get(day, {"day": day, "jobs": 0, "images": 0, "detections": 0}) for day in days]}

    @router.get("/feedback", response_model=FeedbackPage, tags=["feedback"])
    def feedback_queue(request: Request,limit: int = Query(default=20, ge=1, le=100), offset: int = Query(default=0, ge=0, le=1000000)):
        return service.store.database.feedback(None, limit, offset,owner_filter(request))

    @router.get("/results/{job_id}", response_model=JobResult, tags=["results"])
    def result(request: Request,job_id: str):
        return service.store.result(job_id,owner_filter(request))

    @router.post("/results/{job_id}/feedback", response_model=FeedbackResult, status_code=201, tags=["feedback"])
    def report_issue(request: Request,background: BackgroundTasks,job_id: str, issue: FeedbackInput):
        actor=getattr(request.state,"actor",None)
        owner=owner_filter(request)
        feedback=service.store.add_feedback(job_id,issue,owner,actor.id if actor else None)
        if passive and owner and issue.learning_consent and (grant:=passive.consent_version(owner)) is not None:
            background.add_task(passive.prioritize_feedback,owner,job_id,grant)
        return feedback

    @router.get("/results/{job_id}/feedback", response_model=FeedbackPage, tags=["feedback"])
    def feedback(request: Request,job_id: str, limit: int = Query(default=100, ge=1, le=200), offset: int = Query(default=0, ge=0, le=1000000)):
        owner=owner_filter(request)
        service.store.result(job_id,owner)
        return service.store.database.feedback(job_id,limit,offset,owner)

    @router.get("/results/{job_id}/images/{image_id}/{variant}", response_class=FileResponse, tags=["results"],
                responses={200: {"description": "Source image or annotated preview", "content": {
                    media: {"schema": {"type": "string", "format": "binary"}}
                    for media in ("image/jpeg", "image/png", "image/webp", "image/bmp")}}})
    def image(request: Request,job_id: str, image_id: str, variant: Literal["original", "annotated"]):
        path = service.store.artifact(job_id,image_id,variant,owner_filter(request))
        return FileResponse(path, filename=path.name, content_disposition_type="inline")

    return router


def utc_boundary(day: date | None, local: timezone) -> str | None:
    """Convert a supplied local calendar boundary to a UTC timestamp."""
    if day is None:
        return None
    try:
        return datetime.combine(day, time.min, local).astimezone(timezone.utc).isoformat()
    except OverflowError as exc:
        raise ApiError(422, "invalid_date", "The calendar date is outside the supported range") from exc
