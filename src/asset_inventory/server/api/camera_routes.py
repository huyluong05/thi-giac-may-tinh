"""Same-origin camera and collection API on the existing FastAPI application."""
from typing import Annotated, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Query, Request, Response, UploadFile

from asset_inventory.server.api.camera_schemas import (
    CameraAttemptPage, CameraConfig, CameraID, CameraSample, CameraSession, CameraStats, CaptureOutcome, CaptureResult, ClassID, Condition,
    FrameID, FrameResult, Hint, ReviewInput, ReviewStatus, SamplePage, SessionControl, SessionPage, StartSession,
)
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.api.schemas import ErrorResponse
from asset_inventory.server.services.camera import CameraService

NO_CACHE = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
FrameField = Annotated[str, Form(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]
IDField = Annotated[str | None, Form(pattern=r"^[0-9a-f]{32}$")]
ImageFile = Annotated[UploadFile, File(description="One camera frame encoded as JPEG, PNG or WebP")]


def local_browser(request: Request):
    """Reject browser requests coming from a different origin, including read requests."""
    site = request.headers.get("sec-fetch-site")
    origin = request.headers.get("origin")
    if site not in (None, "none", "same-origin") or (origin and origin != str(request.base_url).rstrip("/")):
        raise ApiError(403, "camera_origin_denied", "Use Camera Learning Studio from the same origin")


def create_camera_router(camera: CameraService, *, passive=None) -> APIRouter:
    router = APIRouter(prefix="/api/v1/camera", tags=["camera"], dependencies=[Depends(local_browser)],
                       responses={code: {"model": ErrorResponse} for code in (403,404,409,413,415,422,429,503,507)})

    @router.get("/config", response_model=CameraConfig)
    def config():
        return camera.config()

    @router.post("/frames", response_model=FrameResult)
    def frame(request: Request,background: BackgroundTasks,file: ImageFile, frame_id: FrameField, confidence: Annotated[float, Form(ge=0, le=1)] = .25,
              session_id: IDField = None,
              video_ref: Annotated[str | None,Form(pattern=r"^video-[0-9a-f]{32}$")] = None):
        actor=getattr(request.state,"actor",None)
        if session_id and actor and actor.role!="ADMIN":
            raise ApiError(403,"admin_required","Phiên thu thập chỉ dành cho quản trị viên.")
        observe=None
        if passive and actor and not session_id and (grant:=passive.consent_version(actor.id)) is not None:
            observe=lambda frame,response,ap:background.add_task(
                passive.observe_frame,actor.id,video_ref or frame_id,frame,response,ap,grant,
                source="video" if video_ref else "camera")
        return camera.infer(file, frame_id, confidence, session_id, observe=observe)

    @router.post("/sessions", status_code=201, response_model=CameraSession)
    def start(payload: StartSession):
        return camera.start(payload)

    @router.get("/sessions", response_model=SessionPage)
    def sessions(limit: Annotated[int, Query(ge=1, le=100)] = 50, offset: Annotated[int, Query(ge=0, le=5000)] = 0):
        return camera.store.sessions(limit, offset)

    @router.get("/sessions/{session_id}", response_model=CameraSession)
    def session(session_id: CameraID):
        with camera.store.connection() as connection:
            connection.execute("BEGIN")
            return camera.store.session(connection, session_id)

    @router.post("/sessions/{session_id}/control", response_model=CameraSession)
    def control(session_id: CameraID, payload: SessionControl):
        return camera.control(session_id, payload.action)

    @router.post("/sessions/{session_id}/capture", response_model=CaptureResult)
    def capture(session_id: CameraID, file: ImageFile, frame_id: FrameField, prediction_id: IDField = None,
                condition: Annotated[Condition | None, Form()] = None, hint: Annotated[Hint, Form()] = "object",
                trigger: Annotated[Literal["manual", "smart"], Form()] = "manual",
                video_offset_ms: Annotated[int | None, Form(ge=0, le=86_400_000)] = None):
        return camera.capture(session_id, file, frame_id=frame_id, prediction_id=prediction_id,
                              condition=condition, hint=hint, trigger=trigger, video_offset_ms=video_offset_ms)

    @router.get("/sessions/{session_id}/attempts", response_model=CameraAttemptPage)
    def attempts(session_id: CameraID, limit: Annotated[int, Query(ge=1, le=100)] = 25,
                 offset: Annotated[int, Query(ge=0, le=5000)] = 0, outcome: CaptureOutcome | None = None,
                 frame_id: FrameID | None = None):
        return camera.store.attempts(session_id, limit, offset, outcome, frame_id)

    @router.get("/stats", response_model=CameraStats)
    def stats():
        return camera.stats()

    @router.get("/samples", response_model=SamplePage)
    def samples(limit: Annotated[int, Query(ge=1, le=50)] = 12, offset: Annotated[int, Query(ge=0, le=5000)] = 0,
                status: ReviewStatus | None = None, session_id: CameraID | None = None, class_id: ClassID | None = None,
                confidence: Annotated[float | None, Query(ge=0, le=1)] = None,
                priority: Annotated[float | None, Query(ge=0, le=1)] = None):
        return camera.store.samples(limit=limit, offset=offset, status=status, session_id=session_id,
                                    class_id=class_id, confidence=confidence, priority=priority)

    @router.get("/samples/{sample_id}", response_model=CameraSample)
    def sample(sample_id: CameraID):
        with camera.store.connection() as connection:
            return camera.store.sample(connection, sample_id)

    @router.get("/samples/{sample_id}/image", response_class=Response,
                responses={200: {"description": "Original bytes without annotations", "content": {
                    mime: {"schema": {"type": "string", "format": "binary"}}
                    for mime in ("image/jpeg", "image/png", "image/webp")}}})
    def image(sample_id: CameraID):
        mime, data = camera.store.image(sample_id)
        return Response(data, media_type=mime, headers=NO_CACHE)

    @router.post("/samples/{sample_id}/review", response_model=CameraSample)
    def review(sample_id: CameraID, payload: ReviewInput):
        return camera.store.review(sample_id, payload.status, payload.note)

    @router.post("/samples/{sample_id}/purge", response_model=CameraSample)
    def purge(sample_id: CameraID):
        return camera.store.purge(sample_id)

    return router
