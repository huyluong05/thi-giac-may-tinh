"""Application factory. API startup and health checks do not load a neural model."""
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.exceptions import HTTPException
from starlette.responses import Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope

from asset_inventory.config import project_path
from asset_inventory.learning.dataset_builder import DatasetBuilder
from asset_inventory.learning.dataset_jobs import DatasetJobs
from asset_inventory.learning.continual_engine import ContinualEngine
from asset_inventory.learning.passive_samples import PassiveSamples

from asset_inventory.server.api.annotation_routes import create_annotation_router
from asset_inventory.server.api.continual_routes import create_continual_router
from asset_inventory.server.api.routes import create_router
from asset_inventory.server.api.camera_routes import create_camera_router
from asset_inventory.server.api.dataset_routes import create_dataset_router
from asset_inventory.server.api.portal_routes import portal_router
from asset_inventory.server.config import Settings
from asset_inventory.server.middleware import RequestSizeLimit
from asset_inventory.server.services.annotations import AnnotationService
from asset_inventory.server.services.inference import InferenceService
from asset_inventory.server.services.camera import CameraService
from asset_inventory.server.portal_auth import COOKIE, PortalAuth, PortalGuard
from asset_inventory.learning.knowledge_pool import KnowledgePool

logger = logging.getLogger(__name__)


def root():
    return {"message": "Asset Inventory API is running"}


def health():
    return {"status": "ok"}


class FrontendFiles(StaticFiles):
    """Revalidate static assets whose filenames stay stable across releases."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(settings=None, provider=None, *, continual=None, auth_required=True):
    settings = settings if settings is not None else Settings.from_env()
    service = InferenceService(settings, provider)
    intake=PassiveSamples(service) if auth_required else None
    camera = CameraService(service)
    annotations=AnnotationService(camera)
    jobs=DatasetJobs(DatasetBuilder(annotations,staging=settings.dataset_staging,passive=intake))
    engine=continual or ContinualEngine(jobs,service.provider,
        managed=settings.model_path is None and settings.camera_dir is None and settings.dataset_staging is None,
        passive=intake,knowledge=KnowledgePool(jobs.builder.root) if auth_required else None,
        require_session=auth_required)
    if intake:
        intake.wake=engine.notify
        intake.can_collect=lambda source:engine.allows("camera" if source in ("camera","video") else "collect")
        intake.daily_limit=lambda:engine.settings().daily_user_samples
        intake.can_label=lambda:engine.allows("label")
    jobs.automatic_allowed=lambda:not engine.managed and not engine.require_session
    auth=PortalAuth(service.store.database,registration=settings.allow_registration)

    def reviewed():
        jobs.notify()
        engine.notify()

    @asynccontextmanager
    async def lifespan(app):
        if auth_required:
            from starlette.concurrency import run_in_threadpool

            await run_in_threadpool(auth.initialize)
            await run_in_threadpool(intake.initialize)
        jobs.notify()
        engine.start()
        try:
            yield
        finally:
            engine.close()
            jobs.close()

    application = FastAPI(title="Asset Inventory API", version="1.0.0",
                          description="Upload images, detect assets, and aggregate inventory. Bounding boxes use source-image pixels.",
                          lifespan=lifespan)
    application.state.service = service
    application.state.settings = settings
    application.state.portal_auth = auth
    application.add_api_route("/health", health, tags=["health"])
    application.include_router(create_router(service,passive=intake))
    application.state.dataset_jobs=jobs
    application.state.continual_engine=engine
    application.include_router(create_camera_router(camera,passive=intake))
    application.include_router(create_annotation_router(annotations,reviewed))
    application.include_router(create_dataset_router(jobs))
    application.include_router(create_continual_router(engine))
    application.include_router(portal_router(auth,service,camera,engine,passive=intake))
    frontend = project_path("frontend/web")
    portals = project_path("frontend/portals")
    if auth_required:
        page_headers={"Cache-Control":"no-store","X-Content-Type-Options":"nosniff",
                "Referrer-Policy":"same-origin","X-Frame-Options":"DENY",
                "Content-Security-Policy":"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"}

        def page(name):
            return FileResponse(portals/name, headers=page_headers)

        def public_page(name, *, closed_status=200):
            if auth.registration:
                return page(name)
            content = (portals/name).read_text(encoding="utf-8")
            return HTMLResponse(content.replace('data-registration="open"', 'data-registration="closed"'),
                                status_code=closed_status, headers=page_headers)

        @application.get("/",include_in_schema=False)
        def landing():
            return public_page("landing.html")

        @application.get("/login/",include_in_schema=False)
        def login_page():
            return public_page("login.html")

        @application.get("/register/",include_in_schema=False)
        def register_page():
            return public_page("register.html", closed_status=403)

        @application.get("/ui/",include_in_schema=False)
        def user_portal():
            return page("user.html")

        def admin_signin(status_code=200):
            name = "admin-login.html"
            if status_code == 200:
                return page(name)
            content = (portals/name).read_text(encoding="utf-8")
            return HTMLResponse(content.replace('id="admin-access-denied" hidden', 'id="admin-access-denied"'),
                                status_code=status_code,headers=page_headers)

        @application.get("/admin/login/",include_in_schema=False)
        def admin_login_page():
            return admin_signin()

        @application.get("/admin/",include_in_schema=False)
        def admin_portal():
            return page("admin.html")

        application.add_middleware(PortalGuard,auth=auth,admin_signin=admin_signin)
    else:
        application.add_api_route("/", root, tags=["health"])
        application.mount("/ui", FrontendFiles(directory=frontend, html=True), name="ui")
    application.mount("/studio-static", FrontendFiles(directory=frontend),name="studio-static")

    openapi=application.openapi
    def portal_openapi():
        schema=openapi()
        schema.setdefault("components",{}).setdefault("securitySchemes",{})["PortalSession"]={
            "type":"apiKey","in":"cookie","name":COOKIE}
        public_auth={"/api/v1/auth/login","/api/v1/auth/register","/api/v1/auth/config"}
        for path,methods in schema["paths"].items():
            if not path.startswith("/api/v1/"):
                continue
            for verb,operation in methods.items():
                if path in public_auth:
                    if verb=="post" and not any(p.get("name")=="X-Asset-Request" for p in operation.get("parameters",[])):
                        operation.setdefault("parameters",[]).append({"name":"X-Asset-Request","in":"header","required":True,
                                                                    "schema":{"type":"string","const":"portal"}})
                    continue
                operation["security"]=[{"PortalSession":[]}]
                if verb in ("post","put","patch","delete") and not any(
                    p.get("name")=="X-Asset-CSRF" for p in operation.get("parameters",[])):
                    operation.setdefault("parameters",[]).append({"name":"X-Asset-CSRF","in":"header","required":True,"schema":{"type":"string"}})
        return schema
    application.openapi=portal_openapi

    @application.exception_handler(HTTPException)
    async def http_error(request: Request, exc):
        detail = exc.detail if isinstance(exc.detail, dict) else {"code": f"http_{exc.status_code}", "message": str(exc.detail)}
        return JSONResponse({"error": detail}, status_code=exc.status_code, headers=exc.headers)

    @application.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc):
        details = [{"location": list(row["loc"]), "message": row["msg"], "type": row["type"]} for row in exc.errors()]
        return JSONResponse({"error": {"code": "validation_error", "message": "Invalid request", "details": details}}, status_code=422)

    @application.exception_handler(Exception)
    async def unexpected_error(request: Request, exc):
        logger.error("Unhandled API error", exc_info=(type(exc), exc, exc.__traceback__))
        response = JSONResponse({"error": {"code": "internal_error", "message": "Unable to process this request"}}, status_code=500)
        origin = request.headers.get("origin")
        if origin in settings.cors_origins:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Vary"] = "Origin"
        return response

    application.add_middleware(RequestSizeLimit, max_bytes=settings.max_request_bytes)
    application.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_credentials=False,
                               allow_methods=["GET", "POST"], allow_headers=["Content-Type"], expose_headers=["Location"])
    return application


app = create_app()
