"""Same-origin controls for managed training rounds and release history."""

from typing import Annotated, Literal
from collections import Counter

from fastapi import APIRouter, Depends, Header, Path, Request
from fastapi.responses import FileResponse

from asset_inventory.learning.continual_engine import ContinualEngine
from asset_inventory.learning.continual_policy import AcquisitionSource, AutonomyMode, LearningPolicy
from asset_inventory.learning.learning_sessions import SessionSpec
from asset_inventory.server.api.camera_routes import NO_CACHE, local_browser
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.api.schemas import Contract, ErrorResponse


class LearningCommand(Contract):
    action: Literal["enable","pause","disable","check","build","experimental","cancel","rollback",
                    "autonomous","autonomous_with_sources","emergency_pause","set_mode",
                    "recover_emergency","approve_promotion","set_source"]
    mode: AutonomyMode | None = None
    source: AcquisitionSource | None = None
    source_enabled: bool | None = None


class LearningSessionCommand(Contract):
    action: Literal["pause","resume","stop"]


def policy_actor(request: Request) -> str:
    return getattr(getattr(request.state,"actor",None),"id","operator")


def create_continual_router(engine: ContinualEngine) -> APIRouter:
    router=APIRouter(prefix="/api/v1/continual-learning",tags=["continual-learning"],dependencies=[Depends(local_browser)],
                     responses={code:{"model":ErrorResponse} for code in (403,404,409,422)})

    @router.get("/status")
    def status() -> dict:
        return engine.status()

    @router.get("/decision")
    def decision() -> dict:
        return engine.decision()

    @router.get("/sessions")
    def sessions() -> dict:
        return engine.session_status()

    @router.post("/sessions",status_code=201)
    def start_session(request: Request,payload: SessionSpec) -> dict:
        return engine.change_session(actor=policy_actor(request),spec=payload)

    @router.post("/sessions/{identifier}/control")
    def control_session(request: Request,identifier: Annotated[str,Path(pattern=r"^[0-9a-f]{32}$")],
                        payload: LearningSessionCommand) -> dict:
        return engine.change_session(actor=policy_actor(request),identifier=identifier,action=payload.action)

    @router.get("/knowledge")
    def knowledge() -> dict:
        status=engine.knowledge.status() if engine.knowledge else {"sources":[],"events":[],"budget":{}}
        intake=engine.passive.status() if engine.passive else None
        policy=engine.settings()
        experiments=[]
        for job in engine.store.rounds(25):
            receipts=job.get("external_receipts",{})
            if receipts:
                benchmark=(job.get("selection_gate") or {}).get("benchmarks",{}).get("real_validation",{})
                experiments.append({"round":job["id"],"state":job["state"],
                                    "source_mix":dict(Counter(item["source"] for item in receipts.values())),
                                    "validation_map50_gain":benchmark.get("mAP50_gain"),
                                    "scope":"combined_training_data"})
        return {**status,"user_contributions":intake.get("by_source",{}) if intake else {},
                "source_experiments":experiments,
                "policy":{"enabled":policy.acquisition_enabled,"autonomous":policy.enabled,
                          "paused":policy.paused,"sources":policy.acquisition_sources,
                          "managed":engine.managed,"mode":policy.autonomy_mode,
                          "discovery_allowed":engine.allows("discover",policy),"download_allowed":engine.allows("download",policy),
                          "budget_mib":policy.acquisition_budget_mib}}

    @router.get("/policy",response_model=LearningPolicy)
    def policy():
        return engine.settings()

    @router.post("/policy",response_model=LearningPolicy)
    def save_policy(request: Request,value: LearningPolicy,
                    x_asset_policy_revision: Annotated[int | None,Header(ge=0)]=None):
        return engine.settings(value,actor=policy_actor(request),expected_revision=x_asset_policy_revision)

    @router.post("/commands")
    def command(request: Request,payload: LearningCommand) -> dict:
        return engine.request(payload.action,mode=payload.mode,actor=policy_actor(request),
                              source=payload.source,source_enabled=payload.source_enabled)

    @router.get("/samples/{identifier}")
    def inspect_sample(identifier: Annotated[str,Path(pattern=r"^[0-9a-f]{32}$")]) -> dict:
        if not engine.passive:
            raise ApiError(404,"passive_samples_unavailable","Kho mẫu học chưa được cấu hình.")
        return engine.passive.inspect(identifier)

    @router.get("/rounds/{identifier}/{kind}",response_class=FileResponse)
    def artifact(identifier: Annotated[str,Path(pattern=r"^round_[0-9]{3,9}$")],
                 kind: Literal["log","baseline","validation","confirmation"]):
        file=engine.artifact(identifier,kind)
        return FileResponse(file,media_type="text/plain" if kind=="log" else "application/json",
                            filename=file.name,headers=NO_CACHE)

    return router
