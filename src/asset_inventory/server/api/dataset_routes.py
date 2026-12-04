"""Dataset Manager endpoints on the existing same-origin FastAPI app."""

from typing import Literal

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from asset_inventory.learning.dataset_builder import BuildOptions, VersionID
from asset_inventory.learning.dataset_jobs import AutomationOptions, DatasetJobs
from asset_inventory.server.api.camera_routes import NO_CACHE, local_browser
from asset_inventory.server.api.camera_schemas import CameraID
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.api.schemas import Contract, ErrorResponse

Artifact = Literal["manifest","audit","class-distribution","source-groups","sampling-report","training-plan","training-readiness"]


class FieldImport(Contract):
    consent: Literal[True]


def create_dataset_router(jobs: DatasetJobs) -> APIRouter:
    router=APIRouter(prefix="/api/v1/dataset-builder",tags=["dataset-builder"],dependencies=[Depends(local_browser)],
                     responses={code:{"model":ErrorResponse} for code in (403,404,409,422,429,503,507)})

    @router.get("/sources")
    def sources() -> dict:
        return jobs.builder.sources()

    @router.get("/completion")
    def completion() -> dict:
        return jobs.builder.completion(jobs.settings().options)

    @router.get("/versions")
    def versions() -> list[dict]:
        return jobs.builder.versions()

    @router.post("/dry-run",status_code=202)
    def dry_run(options: BuildOptions) -> dict:
        return jobs.start("preview",options)

    @router.post("/audit",status_code=202)
    def audit(options: BuildOptions) -> dict:
        return jobs.start("audit",options)

    @router.post("/build",status_code=202)
    def build(options: BuildOptions) -> dict:
        return jobs.start("build",options)

    @router.get("/jobs/latest")
    def latest() -> dict | None:
        return jobs.latest()

    @router.get("/jobs/{identifier}")
    def status(identifier: CameraID) -> dict:
        return jobs.get(identifier)

    @router.get("/versions/{identifier}/{artifact}",response_class=FileResponse)
    def artifact(identifier: VersionID, artifact: Artifact):
        directory=jobs.builder.version(identifier)
        file=directory/(artifact.replace("-","_")+".json")
        if not file.is_file() or file.is_symlink() or file.resolve().parent!=directory:
            raise ApiError(404,"dataset_artifact_missing","Dataset artifact not found")
        return FileResponse(file,media_type="application/json",filename=file.name,headers=NO_CACHE)

    @router.get("/automation",response_model=AutomationOptions)
    def automation():
        return jobs.settings()

    @router.post("/automation",response_model=AutomationOptions)
    def update(settings: AutomationOptions):
        return jobs.settings(settings)

    @router.post("/field-import")
    def field_import(confirmed: FieldImport) -> dict:
        return jobs.builder.import_field()

    return router
