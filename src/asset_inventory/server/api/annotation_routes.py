"""Same-origin annotation, active learning and verified export routes."""

from typing import Annotated, Literal
from collections.abc import Callable

from fastapi import APIRouter, Depends, Query, Response
from fastapi.responses import FileResponse

from asset_inventory.server.api.annotation_schemas import (
    AnnotationHistory, AnnotationImage, EditRequest, ErrorKind, ExportRequest, ExportResult, LearningReport,
    PriorityWeights, PseudoRequest, PseudoResult, QueueOrder, QueuePage, Readiness, ReviewState, SessionSource, SourcePolicy,
)
from asset_inventory.server.api.camera_routes import NO_CACHE, local_browser
from asset_inventory.server.api.camera_schemas import CameraID, ClassID
from asset_inventory.server.api.schemas import ErrorResponse
from asset_inventory.server.services.annotations import AnnotationService
from asset_inventory.server.services.learning import LearningService

Digest = Annotated[str, Query(pattern=r"^[0-9a-f]{64}$")]


def create_annotation_router(annotations: AnnotationService, on_review: Callable[[],None] | None=None) -> APIRouter:
    learning = LearningService(annotations)
    router = APIRouter(prefix="/api/v1/annotations", tags=["annotations"], dependencies=[Depends(local_browser)],
                       responses={code: {"model": ErrorResponse} for code in (403, 404, 409, 422, 429, 503, 507)})

    @router.get("/queue", response_model=QueuePage)
    def queue(limit: Annotated[int, Query(ge=1, le=40)] = 18, offset: Annotated[int, Query(ge=0, le=1800)] = 0,
              order: QueueOrder = "priority", session_id: CameraID | None = None, class_id: ClassID | None = None,
              model_id: Digest | None = None, state: ReviewState | Literal["inbox"] | None = None, error: ErrorKind | None = None,
              reason: Literal["manual", "periodic", "priority"] | None = None, representatives: bool = False,
              registered_camera_only: bool = False,
              source_group: Annotated[str | None, Query(max_length=128)] = None,
              search: Annotated[str | None, Query(max_length=100)] = None):
        return learning.queue(limit=limit, offset=offset, order=order, session_id=session_id, class_id=class_id,
                              model_id=model_id, state=state, error=error, reason=reason, representatives=representatives,
                              source_group=source_group, search=search, registered_camera_only=registered_camera_only)

    @router.get("/images/{sample_id}", response_model=AnnotationImage)
    def image(sample_id: CameraID):
        return annotations.image(sample_id)

    @router.get("/images/{sample_id}/history", response_model=AnnotationHistory)
    def history(sample_id: CameraID):
        return annotations.history(sample_id)

    @router.get("/images/{sample_id}/thumbnail", response_class=Response, responses={
        200: {"description": "Reduced JPEG preview", "content": {"image/jpeg": {"schema": {"type": "string", "format": "binary"}}}},
    })
    def thumbnail(sample_id: CameraID):
        return Response(annotations.thumbnail(sample_id), media_type="image/jpeg", headers=NO_CACHE)

    @router.post("/images/{sample_id}/review", response_model=AnnotationImage)
    def review(sample_id: CameraID, payload: EditRequest):
        result=annotations.edit(sample_id,payload)
        if on_review and payload.action != "draft":
            on_review()
        return result

    @router.get("/sessions", response_model=list[SessionSource])
    def sessions():
        return annotations.sessions()

    @router.post("/sessions/{session_id}/policy", response_model=SessionSource)
    def set_policy(session_id: CameraID, payload: SourcePolicy):
        return annotations.set_policy(session_id, payload)

    @router.post("/suggestions", response_model=PseudoResult)
    def pseudo(payload: PseudoRequest):
        return annotations.pseudo(payload)

    @router.get("/priority-weights", response_model=PriorityWeights)
    def get_weights():
        return annotations.weights()

    @router.post("/priority-weights", response_model=PriorityWeights)
    def set_weights(payload: PriorityWeights):
        return annotations.weights(payload)

    @router.get("/learning", response_model=LearningReport)
    def intelligence():
        return learning.dashboard()

    @router.get("/diagnostics")
    def diagnostics(session_id: CameraID | None = None):
        return learning.diagnostics(session_id)

    @router.get("/readiness", response_model=Readiness)
    def readiness():
        return learning.dashboard()["readiness"]

    @router.post("/exports", response_model=ExportResult, status_code=201)
    def export(payload: ExportRequest):
        return learning.export(payload)

    @router.get("/exports/{identifier}", response_class=FileResponse, responses={
        200: {"description": "Verified YOLO ZIP", "content": {"application/zip": {"schema": {"type": "string", "format": "binary"}}}},
    })
    def download(identifier: CameraID):
        return FileResponse(learning.archive(identifier), media_type="application/zip",
                            filename=f"camera-yolo-{identifier}.zip", headers=NO_CACHE)

    return router
