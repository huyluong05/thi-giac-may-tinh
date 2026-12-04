"""Accounts, administrator activity, and consent-based review intake."""
from dataclasses import asdict
import json
from mimetypes import guess_type
from typing import Annotated, Literal

from fastapi import APIRouter, Query, Request, Response, UploadFile
from pydantic import Field
from starlette.datastructures import Headers

from asset_inventory.server.api.camera_schemas import CameraID, StartSession
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.api.schemas import Contract, ErrorResponse, ModelInfo
from asset_inventory.server.portal_auth import COOKIE, LIFETIME
from asset_inventory.server.services.workspace import json_file, mapping

Role = Literal["USER", "ADMIN"]
Username = Annotated[str, Field(min_length=3,max_length=64)]
DisplayName = Annotated[str, Field(min_length=1,max_length=80)]
Password = Annotated[str, Field(min_length=12,max_length=128)]


class Login(Contract):
    username: Username
    password: Annotated[str, Field(min_length=1,max_length=128)]
    portal: Literal["admin"] | None = None


class Account(Contract):
    username: Username
    display_name: DisplayName
    password: Password


class AdminAccount(Account):
    role: Role = "USER"


class AccountPolicy(Contract):
    role: Role
    active: bool
    revoke_sessions: bool = False


class Profile(Contract):
    display_name: DisplayName


class PasswordChange(Contract):
    current: Annotated[str, Field(min_length=1,max_length=128)]
    password: Password


class LearningConsent(Contract):
    enabled: bool


class Review(Contract):
    status: Literal["pending_review","reviewing","accepted","rejected","processed"]
    send_to_annotation: bool = False


class SessionView(Contract):
    id: CameraID
    username: str
    display_name: str
    role: Role
    csrf: str


class AccountView(Contract):
    id: CameraID
    username: str
    display_name: str
    role: Role
    active: bool
    created_at: int | None = None


class AccountList(Contract):
    items: list[AccountView]
    total: int


class AuditRow(Contract):
    id: int
    timestamp: int
    action: str
    target: str | None
    username: str | None


class AuditList(Contract):
    items: list[AuditRow]
    total: int


class RegistryView(Contract):
    current: ModelInfo
    registered_at: str | None
    previous_sha256: str | None
    releases: list[dict]


class ReviewResult(Contract):
    status: Literal["pending_review","reviewing","accepted","rejected","processed"]
    annotation_sample: CameraID | None


def portal_router(auth, service, camera, engine, *, passive=None):
    router=APIRouter(prefix="/api/v1",tags=["portals"],
                     responses={code:{"model":ErrorResponse} for code in (401,403,409,422,429,503)})

    def cookie_options(request):
        return {"secure":request.url.scheme=="https","httponly":True,"samesite":"lax","path":"/"}

    @router.get("/auth/config")
    def config(response: Response) -> dict[str,bool]:
        response.headers["Cache-Control"]="no-store"
        return {"registration":auth.registration}

    @router.post("/auth/login",response_model=SessionView)
    def login(request: Request,response: Response,payload: Login):
        token,actor=auth.login(payload.username,payload.password,request.client.host if request.client else "local",
                               request.cookies.get(COOKIE),require_admin=payload.portal=="admin")
        response.set_cookie(COOKIE,token,max_age=LIFETIME,**cookie_options(request))
        response.headers["Cache-Control"]="no-store"
        return asdict(actor)

    @router.post("/auth/register",status_code=201,response_model=AccountView)
    def register(request: Request,payload: Account):
        if not auth.registration:
            raise ApiError(403,"registration_disabled","Đăng ký hiện đang đóng. Hãy liên hệ quản trị viên để được cấp tài khoản.")
        auth.limit("register",request.client.host if request.client else "local",5)
        return auth.create(payload.username,payload.display_name,payload.password,"USER")

    @router.get("/auth/me",response_model=SessionView)
    def me(request: Request):
        return asdict(request.state.actor)

    if passive:
        @router.get("/auth/learning-consent",response_model=LearningConsent)
        def learning_consent(request: Request):
            return {"enabled":passive.consent(request.state.actor.id)}

        @router.post("/auth/learning-consent",response_model=LearningConsent)
        def set_learning_consent(request: Request,payload: LearningConsent):
            return {"enabled":passive.consent(request.state.actor.id,payload.enabled)}

    @router.post("/auth/logout")
    def logout(request: Request,response: Response) -> dict[str,bool]:
        auth.logout(request.cookies[COOKIE],request.state.actor)
        response.delete_cookie(COOKIE,**cookie_options(request))
        return {"signed_out":True}

    @router.post("/auth/profile")
    def profile(request: Request,payload: Profile) -> dict[str,bool]:
        auth.profile(request.state.actor,payload.display_name)
        return {"saved":True}

    @router.post("/auth/password")
    def password(request: Request,response: Response,payload: PasswordChange) -> dict[str,bool]:
        auth.limit("password",request.state.actor.id,8)
        auth.password(request.state.actor,payload.current,payload.password)
        response.delete_cookie(COOKIE,**cookie_options(request))
        return {"saved":True,"sign_in_again":True}

    @router.get("/admin/accounts",response_model=AccountList)
    def accounts(q: Annotated[str,Query(max_length=80)]="",role: Role | None=None,active: bool | None=None,
                 offset: Annotated[int,Query(ge=0,le=50000)]=0):
        return auth.accounts(q.strip(),role,active,offset)

    @router.post("/admin/accounts",status_code=201,response_model=AccountView)
    def create_account(request: Request,payload: AdminAccount):
        return auth.create(payload.username,payload.display_name,payload.password,payload.role,request.state.actor.id)

    @router.post("/admin/accounts/{identifier}")
    def update_account(request: Request,identifier: CameraID,payload: AccountPolicy) -> dict[str,bool]:
        auth.update(request.state.actor,identifier,payload.role,payload.active,payload.revoke_sessions)
        return {"saved":True}

    @router.get("/admin/audit",response_model=AuditList)
    def audit(q: Annotated[str,Query(max_length=100)]="",offset: Annotated[int,Query(ge=0,le=50000)]=0):
        with auth.database.connection() as db:
            source=" FROM portal_audit a LEFT JOIN portal_users u ON u.id=a.actor WHERE instr(a.action,?) OR instr(u.username,?)"
            rows=db.execute("SELECT a.id,a.timestamp,a.action,a.target,u.username"+source+" ORDER BY a.id DESC LIMIT 25 OFFSET ?",(q,q,offset))
            return {"items":[dict(row) for row in rows],"total":db.execute("SELECT count(*)"+source,(q,q)).fetchone()[0]}

    @router.get("/admin/registry",response_model=RegistryView)
    def registry():
        folder=engine.root/"models"
        data=mapping(json_file(folder,folder/"registry.json"))
        return {"current": service.provider.info(), "registered_at":data.get("updated_at"),
                "previous_sha256":data.get("previous_sha256"),"releases":engine.release.history()[:25]}

    @router.get("/admin/feedback/inbox")
    def feedback_inbox() -> dict[str,int]:
        with auth.database.connection() as db:
            pending=db.execute("SELECT count(*) FROM feedback WHERE review_status IN ('pending_review','reviewing')").fetchone()[0]
        return {"pending":pending}

    @router.post("/admin/feedback/{identifier}/review",response_model=ReviewResult)
    def review(request: Request,identifier: CameraID,payload: Review):
        with auth.database.connection() as db:
            row=db.execute("SELECT * FROM feedback WHERE id=?",(identifier,)).fetchone()
        if not row:
            raise ApiError(404,"feedback_missing","Không tìm thấy phản hồi.")
        details=json.loads(row["payload_json"])
        sample=row["annotation_sample"]
        if payload.send_to_annotation:
            if payload.status!="accepted" or details.get("learning_consent") is not True:
                raise ApiError(409,"feedback_consent_required","Cần xác nhận phản hồi và có sự đồng ý dùng ảnh để cải thiện AI.")
            if not sample:
                image=service.store.artifact(row["job_id"],row["image_id"],"original")
                session=camera.start(StartSession(request_id=identifier,name="Phản hồi " + identifier[:8],
                    mode="smart",source="feedback-"+row["job_id"],collection_split="train",consent=True))
                with image.open("rb") as stream:
                    captured=camera.capture(session["id"],UploadFile(stream,filename=image.name,
                        headers=Headers({"content-type":guess_type(image.name)[0] or "application/octet-stream"})),
                        frame_id=identifier,prediction_id=None,condition=None,hint="object",trigger="manual")
                if captured["outcome"]!="saved" or not captured["sample"]:
                    camera.control(session["id"],"end")
                    raise ApiError(409,"feedback_intake_rejected","Ảnh trùng hoặc chưa đạt kiểm tra ảnh nguồn.")
                sample=captured["sample"]["id"]
                camera.control(session["id"],"end")
        with auth.database.connection() as db:
            db.execute("UPDATE feedback SET review_status=?,annotation_sample=coalesce(?,annotation_sample) WHERE id=?",
                       (payload.status,sample,identifier))
            auth.record(db,request.state.actor.id,"feedback_reviewed",identifier)
        return {"status":payload.status,"annotation_sample":sample}

    return router
