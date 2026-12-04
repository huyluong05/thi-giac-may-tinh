"""Coordinate resumable rounds, managed processes, evidence gates and publication."""

from datetime import datetime, timedelta, timezone
from contextlib import contextmanager, nullcontext
from pathlib import Path
from threading import Event, Thread
from time import monotonic
from uuid import uuid4
import csv
import logging
import math
import os
import re
import subprocess
import sys

from asset_inventory.config import CLASS_NAMES
from asset_inventory.learning.continual_data import benchmark_missing, fold_records, holdout_identity, holdout_members, snapshot
from asset_inventory.learning.continual_policy import LearningPolicy, diagnose, evaluate_gate, round_feedback
from asset_inventory.learning.continual_store import ContinualStore, read, write
from asset_inventory.learning.dataset_builder import BuildOptions, encode, sha, utc
from asset_inventory.learning.dataset_io import sha256
from asset_inventory.learning.learning_sessions import LearningSessions, PROFILES, job_session_allows, session_gpu_seconds
from asset_inventory.learning.model_release import ModelRelease
from asset_inventory.learning.passive_samples import calibrated_thresholds
from asset_inventory.learning.training_plan import resources
from asset_inventory.learning.training_plan import baseline
from asset_inventory.runtime.file_lock import file_lock
from asset_inventory.server.api.errors import ApiError

logger=logging.getLogger(__name__)
TERMINAL={"COMPLETED","FAILED","PROMOTION_REJECTED","CANCELLED","ROLLED_BACK"}
ACTIVE={"baseline":"EVALUATING","fit":"TRAINING","evaluate":"EVALUATING","confirm":"EVALUATING"}


def telemetry(folder: Path) -> dict:
    """Read only actual CSV metrics and observed epoch intervals."""
    path=folder/"fit/results.csv"
    if not path.is_file():
        return {}
    try:
        with path.open(encoding="utf-8-sig",newline="") as stream:
            rows=list(csv.DictReader(stream))
        cleaned=[]
        for row in rows:
            numbers={}
            for key, value in row.items():
                if key is not None and value:
                    try:
                        number=float(value)
                        if math.isfinite(number):
                            numbers[key.strip()]=number
                    except ValueError:
                        pass
            if "epoch" in numbers:
                cleaned.append(numbers)
        if not cleaned:
            return {}
        last=cleaned[-1]
        recent=cleaned[-6:]
        intervals=[right["time"]-left["time"] for left,right in zip(recent,recent[1:])
                   if "time" in left and "time" in right and right["epoch"]==left["epoch"]+1 and right["time"]>left["time"]]
        return {"latest":last,"observed_epoch_seconds":sorted(intervals)[len(intervals)//2] if intervals else None}
    except OSError:
        return {}


class ContinualEngine:
    """A single scheduler lease plus a worker-owned GPU lease survives server restarts."""

    def __init__(self, datasets, provider, *, root=None, launch=None, inspection=resources, managed=True, passive=None,
                 knowledge=None, require_session=False):
        self.datasets,self.provider=datasets,provider
        self.root=(root or datasets.builder.root).resolve()
        self.store=ContinualStore(self.root/"runs/continual_learning")
        self.require_session=require_session
        self.sessions=LearningSessions(self.store.root)
        if managed:
            self.datasets.build_guard=self._dataset_guard
        if require_session:
            self.datasets.build_authorization=self._bind_build
        self.datasets.builder.opened_holdouts=lambda:set(read(self.store.root/"holdouts.json",{}))
        self.release=ModelRelease(self.root,self.store.root/"releases",provider)
        self.launch=launch or self._launch
        self.inspect=inspection
        self.managed=managed
        self.passive=passive
        self.knowledge=knowledge
        if knowledge:
            self.datasets.builder.knowledge=knowledge
            self.datasets.builder.allowed_external_sources=self._allowed_public_sources
        if passive:
            passive.calibration=self._pseudo_calibration
            if knowledge and hasattr(knowledge,"teachers"):
                passive.peers=knowledge.teachers
        self._wake,self._stop=Event(),Event()
        self._knowledge_wake=Event()
        self._thread=None
        self._view=None
        self._fault=None
        self._checked_release=None
        self._created_at=utc()
        self._last_expiry=None
        if hasattr(provider,"failure_hook"):
            provider.failure_hook=self.inference_failed

    def start(self) -> None:
        if not self.managed:
            return
        if self.release.journal.is_file():
            try:
                with file_lock(self.store.root/"scheduler.lock") as acquired:
                    if acquired:
                        self._recover_release()
            except Exception:
                logger.exception("Could not recover the interrupted model release")
        self._stop.clear()
        self._thread=Thread(target=self._run,name="asset-continual-learning",daemon=True)
        self._thread.start()
        if self.knowledge:
            Thread(target=self._run_knowledge,name="asset-public-acquisition",daemon=True).start()

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        self._knowledge_wake.set()

    def notify(self) -> None:
        self._wake.set()
        self._knowledge_wake.set()

    def _run_knowledge(self) -> None:
        """Run bounded discovery independently of training leases."""
        while not self._stop.is_set():
            self._knowledge_wake.clear()
            try:
                self._knowledge_cycle(self.store.policy())
            except (OSError,ValueError,KeyError,ApiError):
                logger.exception("Public source acquisition could not run")
            self._knowledge_wake.wait(60)

    def _knowledge_cycle(self, policy: LearningPolicy, *, requested_sources=None, targets=None,
                         max_items=8, budget_mib=None, force=False) -> None:
        session=self.sessions.current() if self.require_session else None
        identifier=session["id"] if session else None
        generation=len(session["events"]) if session else 0

        def permitted(*actions):
            current=self.store.policy()
            live=self.sessions.current() if self.require_session else None
            same=not self.require_session or (live and live["id"]==identifier and len(live["events"])==generation)
            return not self._stop.is_set() and current==policy and same and all(
                self.allows(action,current,session=live) for action in actions)

        sources=self._allowed_public_sources()
        if requested_sources is not None:
            sources=[name for name in sources if name in requested_sources]
        if permitted("discover") and sources:
            parent=baseline(self.root)
            if parent["valid"]:
                weak=diagnose(parent.get("optimization_evaluation"),self._feedback())["weak_classes"]
                coverage=(self._view or {}).get("collection",{}).get("missing_by_split",{}).get("train",[])
                picks=targets or list(dict.fromkeys([row["name"] for row in weak]+coverage+list(CLASS_NAMES.values())))
                before=self.knowledge.status()["events"][:1]
                quotas={}
                if session:
                    @contextmanager
                    def reserve_guard(action,amount=0,source=None):
                        with file_lock(self.store.root/"command.lock") as owned:
                            if not owned or not permitted(action) or not self.sessions.reserve(identifier,action,amount,source):
                                from asset_inventory.learning.knowledge_transport import TransportError
                                raise TransportError("session_acquisition_budget_or_permission")
                            yield
                    def reserve(action,amount=0,source=None):
                        with reserve_guard(action,amount,source):
                            pass
                    quotas={"reserve_transfer":lambda amount:reserve("discover",amount),
                            "reserve_image":lambda name:reserve("download",source=name),
                            "save_guard":lambda amount:reserve_guard("download",amount)}
                after=self.knowledge.collect(sources=sources,targets=picks,max_items=max_items,force=force,
                    budget_mib=min(policy.acquisition_budget_mib,budget_mib or policy.acquisition_budget_mib),
                    can_continue=lambda:permitted("discover"),
                    can_download=lambda:permitted("download"),
                    min_free_mib=policy.min_free_disk_mib,cache_mib=policy.source_cache_mib,
                    per_source=policy.source_image_limit,**quotas)
                if after["events"][:1]!=before:
                    self._wake.set()
        if self.passive and permitted("external_use","label") and not self._active():
            if self.knowledge.label_one(self.passive.inference,self._pseudo_calibration,sources,
                                        can_continue=lambda:permitted("external_use","label")):
                self._wake.set()

    def _recover_release(self) -> None:
        event=self.release.recover()
        if not event:
            return
        job=read(self.store.directory(event["job_id"])/"job.json")
        if job is None:
            return
        if event["action"]=="promotion":
            job["promotion"]=event
            self._end(job,"COMPLETED","candidate_promoted")
        elif event["action"] in ("rollback","automatic_rollback") and event.get("reason")!="interrupted_publication":
            job["rollback"]=event
            self._end(job,"ROLLED_BACK","stable_model_restored")
        elif job["state"] not in TERMINAL:
            self._end(job,"FAILED","interrupted_promotion_rolled_back")

    def inference_failed(self, digest: str) -> None:
        self._fault=digest
        self.notify()

    def _run(self) -> None:
        delay=15
        while not self._stop.is_set():
            self._wake.clear()
            try:
                active=self.tick()
                delay=8 if active else min(120, max(15,delay*1.5))
            except Exception:
                delay=min(120,max(15,delay*2))
                logger.exception("Continual learning scheduler failed")
            self._wake.wait(delay)

    def settings(self, policy=None, *, actor="operator", expected_revision=None) -> LearningPolicy:
        if policy is None:
            return self.store.policy()
        self._check_management()
        with file_lock(self.store.root/"command.lock") as acquired:
            if not acquired:
                raise ApiError(409,"learning_command_busy","Another continual-learning control request is running")
            if self.store.policy().autonomy_mode=="EMERGENCY_STOP":
                raise ApiError(409,"learning_emergency_latched","Dùng thao tác khôi phục riêng để thoát dừng khẩn cấp.")
            if policy.operation_mode=="EMERGENCY_STOP":
                raise ApiError(409,"learning_emergency_command_required","Dùng nút dừng khẩn cấp để khóa và hủy tác vụ.")
            history=self.store.policy_history()
            if expected_revision is not None and expected_revision!=(history[0]["revision"] if history else 0):
                raise ApiError(409,"learning_policy_changed","Chính sách đã thay đổi. Tải lại trang rồi thử lại.")
            return self._save_policy(policy,actor=actor,action="update_policy")

    def _save_policy(self, policy, *, actor, action):
        self.store.save_policy(policy,actor=actor,action=action)
        self._view=None
        self.notify()
        return policy

    def allows(self, action, policy=None, *, approved=False, session=None) -> bool:
        """Intersect the global policy with the current session."""
        policy=policy or self.store.policy()
        if not policy.permits(action,approved=approved):
            return False
        if not self.require_session:
            return True
        live=session if session is not None else self.sessions.current()
        if action in ("collect","camera") and policy.collect_outside_sessions:
            return not live or live["state"] in ("EXPIRED","STOPPED") or (
                live["state"]=="ACTIVE" and "collect" in live["spec"]["operations"])
        if not live or live["state"]!="ACTIVE":
            return False
        spec=live["spec"]
        ops=set(spec["operations"])
        if action=="experiment":
            return {"build","train","evaluate"}<=ops
        if action=="external_use":
            return bool(spec["sources"])
        if action=="publish":
            return action in ops and (approved or spec["auto_promote"])
        return ("collect" if action=="camera" else action) in ops

    def session_status(self) -> dict:
        return self.sessions.summaries(self.store.rounds())

    def change_session(self, *, actor, spec=None, identifier=None, action=None) -> dict:
        self._check_management()
        with file_lock(self.store.root/"command.lock") as acquired:
            if not acquired:
                raise ApiError(409,"learning_command_busy","Đang cập nhật điều khiển học.")
            policy=self.store.policy()
            now=datetime.now(timezone.utc)
            if (spec is not None or action=="resume") and policy.autonomy_mode=="EMERGENCY_STOP":
                raise ApiError(409,"learning_emergency_latched","Cần mở khóa dừng khẩn cấp trước.")
            row=(self.sessions.start(spec,actor,now) if spec is not None else
                 self.sessions.control(identifier,action,actor,now))
            if row is None:
                raise ApiError(409,"learning_session_conflict","Phiên đang mở, đã hết hạn hoặc không cho phép thao tác này.")
            if action in ("pause","stop"):
                job=self._active()
                if job and job.get("session_id")==identifier and (job.get("attempt") or action=="stop"):
                    write(self.store.directory(job["id"])/"cancel.json",{"time":utc(),"reason":row["stop_reason"]})
            self.notify()
        return row

    def _options(self, policy):
        prior=self.datasets.settings().options
        feedback=self._feedback()
        research=diagnose(baseline(self.root).get("optimization_evaluation"),feedback)
        live=self.sessions.current() if self.require_session else None
        mode=PROFILES[live["spec"]["profile"]] if live and live["state"]=="ACTIVE" else policy.mode
        auto_strategy=research["strategy"] or ("balanced" if mode=="fast" else "auto")
        used={sid for job in self.store.rounds() for sid in job.get("pseudo_ids",())}
        digest=self.release.advertised_sha()
        samples=(self.passive.selected(digest,exclude=used,allow_camera=policy.camera_learning)
                 if self.passive and digest and policy.pseudo_fraction and policy.user_learning else [])
        external=[]
        external_token=None
        sources=self._allowed_public_sources()
        if self.knowledge and digest and policy.pseudo_fraction and sources:
            used_external={sid for job in self.store.rounds() for sid in job.get("external_receipts",{})}
            priorities=[row["name"] for row in research["weak_classes"]]
            external=self.knowledge.selected(digest,sources,priorities,exclude=used_external)
            if external:
                external_token=sha(encode(self.knowledge.evidence(external,digest,sources)))
        return BuildOptions(source=prior.source,sessions=prior.sessions,collection_goals=prior.collection_goals,
                            legacy_overlap=prior.legacy_overlap,strategy=auto_strategy if prior.strategy=="auto" else prior.strategy,
                            priority_classes=feedback["focus_classes"] or [row["name"] for row in research["weak_classes"]],
                            mode=mode,hours=policy.hours,budget=policy.replay_budget,
                            pseudo_ids=samples,pseudo_fraction=policy.pseudo_fraction,external_ids=external,
                            external_evidence_token=external_token)

    def _pseudo_calibration(self, teacher):
        """Read checksum-bound validation evidence for this exact teacher, never holdout."""
        for job in self.store.rounds():
            if job.get("experimental"):
                continue
            for kind,model_key in (("validation","candidate_sha"),("baseline","evaluation_sha")):
                expected=job.get(kind+"_report_sha")
                if not expected or job.get(model_key)!=teacher:
                    continue
                try:
                    path=self.artifact(job["id"],kind)
                    if sha256(path)!=expected:
                        continue
                    validation=read(path)["real_validation"]
                    if kind=="baseline":
                        report,calibration=validation["report"],validation.get("calibration",{})
                    else:
                        report,calibration=validation["candidate"],validation["comparison"]["calibration"]
                    if report["weights_sha256"]==teacher and report.get("split_fingerprint"):
                        thresholds=calibrated_thresholds(calibration)
                        if thresholds:
                            return thresholds,expected
                except (ApiError,OSError,KeyError,ValueError,TypeError):
                    continue
        return {},None

    def _feedback(self):
        return round_feedback(self.store.rounds(), self.release.advertised_sha())

    def _resource_view(self, policy):
        result=dict(self.inspect(self.store.root))
        training_pids=[]
        try:
            import psutil

            target=re.compile(r"(?:^|\.)train(?:_|$)|^scripts\.(?:continue_training|p2_training|refine_class_steps)$")
            for proc in psutil.process_iter(["pid","name","cmdline"]):
                args=proc.info.get("cmdline") or ()
                if not args or not re.match(r"(?:python|yolo)",proc.info.get("name") or "",re.I):
                    continue
                modules=[args[i+1] for i,item in enumerate(args[:-1]) if item=="-m"]
                if (any(target.search(module) for module in modules) or any(
                    re.match(r"^(?:train(?:_\w+)?|continue_training)\.py$",Path(arg).name,re.I) for arg in args[1:3])
                    or "train" in args and Path(args[0]).stem.lower()=="yolo"):
                    training_pids.append(proc.info["pid"])
            result["cpu_utilization"]=psutil.cpu_percent()
        except ImportError:
            result["cpu_utilization"]=None
        result["external_training_pids"]=training_pids
        gpu=result["gpu"]
        checks={"gpu_unavailable":gpu["state"]!="available" or bool(gpu.get("compute_pids")),
                "vram_below_policy":(gpu.get("free_mib") or 0)<policy.vram_mib,
                "external_training":bool(training_pids),"inference_on_gpu":self.provider.settings.device!="cpu",
                "ram_below_policy":(result.get("ram_available_bytes") or 0)<policy.min_ram_mib*1024**2,
                "disk_below_policy":result["disk_free_bytes"]<policy.min_free_disk_mib*1024**2,
                "cpu_above_policy":policy.cpu_idle_below is not None and (
                    result["cpu_utilization"] is None or result["cpu_utilization"]>policy.cpu_idle_below)}
        result["blockers"]=[name for name,blocked in checks.items() if blocked]
        result["ready"]=not result["blockers"]
        return result

    def _state(self, status, reason, *, job=None, missing=(), action=None):
        if job:
            job.update(state=status,reason=reason)
        return self.store.state(status,reason,job=job,missing=missing,next_action=action)

    def _end(self, job, status, reason):
        job.update(state=status,reason=reason,ended_at=utc())
        self._state(status,reason,job=job)
        self.store.save(job)

    def _active(self):
        return next((job for job in self.store.rounds() if job["state"] not in TERMINAL),None)

    def status(self, *, refresh=False) -> dict:
        policy=self.store.policy()
        if self._view is None or refresh:
            self._refresh(policy)
        jobs=self.store.rounds()
        releases=self.release.history()
        active=next((job for job in jobs if job["state"] not in TERMINAL),None)
        snapshot_view=read(self.store.root/"state.json") or {
            "status":"DISABLED","reason":"auto_learning_off","started_at":self._created_at,"job_id":None,
            "dataset_version":None,"model_version":None,"missing":[],"next_action":"enable",
        }
        resources=self._resource_view(policy)
        session_view=self.sessions.summaries(jobs) if self.require_session else None
        live=session_view["current"] if session_view else None
        if session_view and not active and (not live or live["state"]!="ACTIVE") and policy.autonomy_mode not in (
                "PAUSED","EMERGENCY_STOP") and snapshot_view["status"] not in ("ROLLING_BACK","ROLLED_BACK"):
            snapshot_view={**snapshot_view,"status":"WAITING_FOR_AUTHORIZATION",
                           "reason":live["stop_reason"] if live else "authorization_missing",
                           "next_action":"authorize_session"}
        elif live and live["state"]=="ACTIVE" and snapshot_view["status"] in ("WAITING_FOR_AUTHORIZATION","DISABLED"):
            if policy.autonomy_mode in ("PAUSED","EMERGENCY_STOP"):
                snapshot_view={**snapshot_view,"status":policy.autonomy_mode,
                               "reason":"emergency_stop" if policy.autonomy_mode=="EMERGENCY_STOP" else "paused_by_operator"}
            elif policy.autonomy_mode=="OBSERVATION_ONLY" or not self.allows("experiment",policy,session=live):
                snapshot_view={**snapshot_view,"status":"OBSERVING","reason":"observation_only"}
            else:
                snapshot_view={**snapshot_view,"status":"WAITING_FOR_DATA","reason":"session_checking_readiness"}
        serving_sha=self.release.advertised_sha()
        feedback=round_feedback(jobs,serving_sha)
        history=self.store.policy_history()
        passive=self.passive.status() if self.passive else None
        permissions={action:self.allows(action,policy,session=live) for action in
                     ("discover","download","collect","camera","label","build","train","evaluate","publish")}
        attempt=(active or {}).get("attempt") or {}
        phase=attempt.get("stage")
        usage=passive["states"] if passive else {}
        teachers=getattr(self.passive,"peers",None)
        available_teachers=teachers.available(serving_sha) if serving_sha and teachers else []
        agents={"supervisor":{"state":snapshot_view["status"],"reason":snapshot_view["reason"]},
                "collection":{"permitted":any(permissions[key] for key in ("collect","discover")),
                              "selected":passive["selected"] if passive else None},
                "auto_label":{"permitted":permissions["label"],"accepted":usage.get("AUTO_ACCEPTED_PSEUDO_LABEL",0),
                              "quarantined":usage.get("QUARANTINED_SAMPLE",0),"method":"verified_local_teacher",
                              "teachers":[{"sha256":peer.digest,"classes":sorted(peer.thresholds)} for peer in available_teachers]},
                "selection":{"eligible":(self._view or {}).get("eligible_pseudo"),
                             "weak_classes":feedback.get("focus_classes",[])},
                "training":{"permitted":permissions["train"],"running":phase=="fit",
                            "resource_ready":resources["ready"]},
                "evaluation":{"permitted":permissions["evaluate"],"running":phase in ("baseline","evaluate","confirm")},
                "deployment":{"permitted":permissions["publish"],"running":snapshot_view["status"] in ("PROMOTING","RELOADING"),
                              "serving_sha":serving_sha}}
        return {"state":snapshot_view,"policy":policy.model_dump(),"target_new":policy.new_target,
                "readiness":self._view,"resources":resources,"active":self._public(active) if active else None,
                "rounds":[self._public(job,metrics=False) for job in jobs[:25]],"releases":releases[:25],
                "totals":{"rounds":len(jobs),"trained":sum(job.get("training_seconds") is not None for job in jobs),
                          "promotions":sum(event["action"]=="promotion" for event in releases),
                          "rollbacks":sum("rollback" in event["action"] for event in releases)},
                "commands":self._commands(resources["ready"],active,policy),"managed":self.managed,"adaptive":feedback,
                "learning_sessions":session_view,
                "control":{"mode":policy.autonomy_mode,"revision":history[0]["revision"] if history else 0,
                           "history":history[:15],"in_schedule":policy.in_schedule(),
                           "gpu_hours_used_today":self.store.gpu_seconds(jobs)/3600,
                           "permissions":permissions},
                "passive":passive,"agents":agents,
                "decision":self.decision(feedback)}

    def decision(self, feedback=None):
        """Expose a concise explanation without letting UI polling start an experiment."""
        if self._view is None:
            self._refresh(self.store.policy())
        view=self._view or {}
        feedback=self._feedback() if feedback is None else feedback
        latest=read(self.store.root/"decision.json")
        return {"diagnosis":diagnose((view.get("baseline") or {}).get("optimization_evaluation"),feedback),
                "sources":view.get("authorized_sources",[]),"blockers":view.get("blockers",[]),
                "last_plan":{key:value for key,value in latest.items() if key!="history"} if latest else None,
                "history":latest.get("history",[]) if latest else []}

    def _remember_decision(self, view, status):
        record={"state":status,"sources":view.get("authorized_sources",[]),"blockers":view.get("blockers",[]),
                "diagnosis":diagnose((view.get("baseline") or {}).get("optimization_evaluation"),self._feedback()),
                "new_verified":view.get("new_images",0),"new_pseudo":view.get("eligible_pseudo",0)}
        path=self.store.root/"decision.json"
        previous=read(path,{})
        if {key:value for key,value in previous.items() if key not in ("at","history")}!=record:
            stamp=utc()
            entry={"at":stamp,"state":status,"blockers":record["blockers"],
                   "new_verified":record["new_verified"],"new_pseudo":record["new_pseudo"]}
            write(path,{**record,"at":stamp,"history":[entry,*previous.get("history",[])[:99]]})

    def _commands(self, available, active, policy):
        state=read(self.store.root/"state.json",{})
        review=self._view or {}
        return {"build":self.allows("build",policy) and not active and not review.get("collection_blockers",["not_checked"]),
                "experimental":self.allows("experiment",policy) and not active and
                               not review.get("blockers",["not_checked"]) and available,
                "approve_promotion":self._approval_ready(active,policy) and self.allows("publish",policy,approved=True),
                "cancel":bool(active),"rollback":not active and self._rollback_target() is not None,
                "reason":state.get("reason")}

    def _refresh(self, policy):
        options=self._options(policy)
        try:
            completion=self.datasets.builder.completion(options)
        except ApiError as error:
            self._view={"blockers":["registered_dataset_unavailable"],"collection_blockers":["registered_dataset_unavailable"],
                        "error":error.detail["code"],"camera":{},"versions":[]}
            return self._view
        processed={tuple(pair) for round_job in self.store.rounds() for pair in round_job["new_revisions"]}
        new=[pair for pair in completion["train_revisions"] if tuple(pair) not in processed]
        blockers=list(completion["readiness"]["publication_missing"])
        for role in ("real_validation","final_holdout"):
            if any(row["splits"][role]["ground_truth"]<policy.benchmark_objects
                   or row["splits"][role]["source_groups"]<policy.benchmark_groups for row in completion["collection"]["classes"]):
                blockers.append(role+"_benchmark_diversity")
        if completion["quality_gate"] in ("LEAKAGE_DETECTED","DATASET_REJECTED"):
            blockers.append(completion["quality_gate"].lower())
        if not completion["baseline"]["valid"]:
            blockers.append("baseline_invalid")
        collection_blockers=list(dict.fromkeys(blockers))
        if len(new)+len(options.pseudo_ids)+len(options.external_ids)<policy.new_target:
            blockers.append("new_reviewed_images")
        if completion["readiness"].get("verified_train_groups",completion["readiness"]["camera_train_groups"])<policy.minimum_groups:
            blockers.append("independent_training_groups")
        self._view={**completion,"blockers":list(dict.fromkeys(blockers)),"collection_blockers":collection_blockers,
                    "new_images":len(new),"new_revisions":new,"eligible_pseudo":len(options.pseudo_ids),
                    "eligible_external":len(options.external_ids)}
        return self._view

    def _public(self, job, metrics=True):
        fields=("id","state","reason","created_at","ended_at","dataset_version","dataset_sha","parent_sha","evaluation_sha",
                "candidate_sha","training","training_seconds","experimental","stats","selection_gate","confirmation_gate",
                "promotion","rollback","events","attempt","adaptive","learning_metrics")
        fields+=("research",)
        result={key:job.get(key) for key in fields}
        for kind in ("baseline","validation","confirmation"):
            result[f"has_{kind}_report"]=bool(job.get(f"{kind}_report"))
        if metrics and job.get("attempt"):
            pid_file=self.store.directory(job["id"])/job["attempt"]["token"]/"process.json"
            directory=pid_file.parent
            result["process"]=read(pid_file)
            result["progress"]=read(directory/"epoch.json",{})
            fit_attempt=job.get("fit_attempt") or job["attempt"]["token"]
            result["metrics"]=telemetry(self.store.directory(job["id"])/fit_attempt)
            latest=result["metrics"].get("latest",{})
            interval=result["metrics"].get("observed_epoch_seconds")
            if interval and job["state"]=="TRAINING" and latest:
                result["metrics"]["remaining_seconds"]=max(0,job["training"]["epochs"]-latest["epoch"])*interval
        return result

    def _rollback_target(self):
        digest=self.release.advertised_sha()
        return next((event for event in self.release.history() if event["action"]=="promotion"
                     and event["after_sha"]==digest),None)

    def _approved(self, job) -> bool:
        approval=read(self.store.directory(job["id"])/"publication-approval.json",{})
        return bool(approval and approval.get("candidate")==job.get("candidate_sha")
                    and approval.get("baseline")==job.get("evaluation_sha"))

    @staticmethod
    def _approval_ready(job, policy) -> bool:
        return bool(job and not job.get("experimental") and job.get("stage") in ("confirm","promote")
                    and job.get("candidate_sha") and (job.get("selection_gate") or {}).get("passed")
                    and policy.autonomy_mode=="SUPERVISED_AUTONOMY" and policy.permits("publish",approved=True))

    def _gpu_budget_exhausted(self, policy) -> bool:
        return policy.daily_gpu_hours is not None and self.store.gpu_seconds()>=policy.daily_gpu_hours*3600

    def _expire_samples(self) -> None:
        now=monotonic()
        if self.passive and (self._last_expiry is None or now-self._last_expiry>=60):
            self.passive.expire()
            self._last_expiry=now

    def request(self, action, *, mode=None, actor="operator", source=None, source_enabled=None):
        if action=="check":
            self.notify()
            return self.status(refresh=True)
        self._check_management()
        with file_lock(self.store.root/"command.lock") as acquired:
            if not acquired:
                raise ApiError(409,"learning_command_busy","Another continual-learning control request is running")
            policy=self.store.policy()
            active=self._active()
            if policy.autonomy_mode=="EMERGENCY_STOP" and action not in ("recover_emergency","rollback","emergency_pause","cancel"):
                raise ApiError(409,"learning_emergency_latched","Chế độ dừng khẩn cấp đang khóa các tác vụ học.")
            if action=="cancel":
                if not active:
                    raise ApiError(409,"learning_no_job","There is no managed round to cancel")
                write(self.store.directory(active["id"])/"cancel.json",{"time":utc()})
            elif action=="emergency_pause":
                self._save_policy(policy.with_mode("EMERGENCY_STOP"),actor=actor,action=action)
                live=self.sessions.current() if self.require_session else None
                if live:
                    self.sessions.control(live["id"],"stop",actor,datetime.now(timezone.utc),reason="emergency_stop")
                (self.store.root/"command.json").unlink(missing_ok=True)
                if active:
                    write(self.store.directory(active["id"])/"cancel.json",{"time":utc(),"reason":"emergency_stop"})
            elif action in ("set_mode","recover_emergency"):
                if action=="recover_emergency":
                    if policy.autonomy_mode!="EMERGENCY_STOP":
                        raise ApiError(409,"learning_emergency_not_latched","Hệ thống đang ở ngoài chế độ dừng khẩn cấp.")
                    mode="PAUSED"
                if mode not in ("FULLY_AUTONOMOUS","SUPERVISED_AUTONOMY","OBSERVATION_ONLY","PAUSED"):
                    raise ApiError(422,"learning_invalid_mode","Chọn chế độ tự học hợp lệ.")
                self._save_policy(policy.with_mode(mode),actor=actor,action=action)
                if mode in ("PAUSED","OBSERVATION_ONLY"):
                    pending=self.store.root/"command.json"
                    if read(pending,{}).get("action") in ("build","experimental"):
                        pending.unlink(missing_ok=True)
            elif action=="approve_promotion":
                if not self._approval_ready(active,policy) or not self.allows("publish",policy,approved=True):
                    raise ApiError(409,"learning_no_approvable_candidate","Chưa có ứng viên đủ điều kiện để xác nhận.")
                write(self.store.directory(active["id"])/"publication-approval.json",
                      {"candidate":active["candidate_sha"],"baseline":active["evaluation_sha"],"actor":actor,"at":utc()})
            elif action=="set_source":
                from asset_inventory.learning.knowledge_pool import DEFAULT_SOURCES

                if source not in DEFAULT_SOURCES or type(source_enabled) is not bool:
                    raise ApiError(422,"learning_invalid_source","Chọn nguồn công khai và trạng thái cần áp dụng.")
                enabled=set(policy.acquisition_sources)
                if source_enabled:
                    enabled.add(source)
                else:
                    enabled.discard(source)
                self._save_policy(policy.model_copy(update={"acquisition_sources":[item for item in DEFAULT_SOURCES if item in enabled]}),
                                  actor=actor,action=f"{action}:{source}")
            elif action in ("autonomous","autonomous_with_sources"):
                updated=policy.with_mode("FULLY_AUTONOMOUS").model_copy(update={"auto_promote":True,
                    "acquisition_enabled":policy.acquisition_enabled or action=="autonomous_with_sources"})
                self._save_policy(updated,actor=actor,action=action)
            elif action in ("enable","pause","disable"):
                updated=policy.model_copy(update={"operation_mode":None,"enabled":action!="disable","paused":action=="pause"})
                self._save_policy(updated,actor=actor,action=action)
            elif action in ("build","experimental","rollback"):
                if active:
                    raise ApiError(409,"learning_job_running","Wait for the managed round to finish")
                if action=="rollback" and self._rollback_target() is None:
                    raise ApiError(409,"learning_no_restore","No managed stable model is available to restore")
                if action!="rollback":
                    if not self.allows("build" if action=="build" else "experiment",policy):
                        raise ApiError(409,"learning_action_disabled","Chính sách hiện tại chặn thao tác này.")
                    view=self._refresh(policy)
                    errors=view["blockers" if action=="experimental" else "collection_blockers"]
                    if errors or action=="experimental" and not self._resource_view(policy)["ready"]:
                        raise ApiError(409,"learning_not_ready","Missing conditions: "+", ".join(errors or ["resources"]))
                live=self.sessions.current() if self.require_session and action!="rollback" else None
                write(self.store.root/"command.json",{"action":action,"time":utc(),"session_id":live["id"] if live else None})
        self.notify()
        return {"accepted":True,"action":action}

    def tick(self) -> bool:
        if not self.managed or self._stop.is_set():
            return False
        policy=self.store.policy()
        if not self.store.root.exists() and not policy.enabled:
            self._expire_samples()
            return False
        with file_lock(self.store.root/"scheduler.lock") as acquired:
            if not acquired:
                return True
            policy=self.store.policy()
            if self.release.journal.is_file():
                self._recover_release()
            command=read(self.store.root/"command.json",{})
            action=command.get("action")
            self._watch_release()
            self._expire_samples()
            if action=="rollback" or self._fault is not None:
                return self._rollback(action=="rollback")
            job=self._active()
            if job:
                self._advance(job,policy)
                return True
            if policy.autonomy_mode in ("PAUSED","EMERGENCY_STOP"):
                self._state(policy.autonomy_mode,"emergency_stop" if policy.autonomy_mode=="EMERGENCY_STOP" else "paused_by_operator")
                return False
            live=self.sessions.current() if self.require_session else None
            if self.require_session:
                if action and (not live or command.get("session_id")!=live["id"]):
                    action=None
                if not live or live["state"]!="ACTIVE":
                    self._state("WAITING_FOR_AUTHORIZATION",live["stop_reason"] if live else "authorization_missing",
                                action="authorize_session")
                    return False
            if not policy.enabled and policy.operation_mode is None and action not in ("build","experimental"):
                self._state("DISABLED","auto_learning_off",action="enable")
                return False
            processed=(self.passive.process(allow_camera=policy.camera_learning)
                       if self.passive and policy.user_learning and self.allows("label",policy,session=live) else False)
            permission="build" if action=="build" or not action and not self.allows("experiment",policy,session=live) else "experiment"
            if not self.allows(permission,policy,session=live):
                self._state("OBSERVING" if policy.autonomy_mode=="OBSERVATION_ONLY" else "PAUSED",
                            "observation_only" if policy.autonomy_mode=="OBSERVATION_ONLY" else
                            "outside_learning_schedule" if not policy.in_schedule() else "learning_action_disabled")
                if action:
                    (self.store.root/"command.json").unlink(missing_ok=True)
                return processed
            if permission!="build" and self._gpu_budget_exhausted(policy):
                self._state("WAITING_FOR_GPU","daily_gpu_budget_exhausted",missing=["daily_gpu_budget_exhausted"])
                return False
            planned=self._plan_round(policy,"build" if permission=="build" else action,session=live)
            return planned or processed

    def _plan_round(self, policy, action, *, session=None):
        history=self.store.rounds() if session and action!="build" else []
        rounds=[job for job in history if job.get("session_id")==session["id"]]
        if rounds and (len(rounds)>=session["spec"]["max_rounds"] or action=="experimental" and
                       sum(job["experimental"] for job in rounds)>=session["spec"]["max_experiments"]):
            self._state("WAITING_FOR_DATA","session_round_budget",action="review_session")
            return False
        if session and action=="experimental" and not session["spec"]["max_experiments"]:
            self._state("WAITING_FOR_DATA","session_round_budget",action="review_session")
            return False
        if action!="build":
            cutoff=datetime.now(timezone.utc)-timedelta(days=7)
            recent=[job for job in self.store.rounds() if datetime.fromisoformat(job["created_at"])>=cutoff]
            if len(recent)>=policy.weekly_rounds:
                self._state("WAITING_FOR_DATA","weekly_round_budget",missing=["weekly_round_budget"],action="wait_for_budget")
                if action:
                    (self.store.root/"command.json").unlink(missing_ok=True)
                return False
        view=self._refresh(policy)
        blockers=view["collection_blockers"] if action=="build" else view["blockers"]
        if blockers:
            if action:
                (self.store.root/"command.json").unlink(missing_ok=True)
            state=("DATASET_REJECTED" if {"leakage_detected","dataset_rejected","baseline_invalid"}.intersection(blockers)
                   else "WAITING_FOR_REVIEW" if view.get("camera",{}).get("pending")
                   else "WAITING_FOR_VALIDATION" if "real_validation_benchmark_diversity" in blockers
                   else "WAITING_FOR_HOLDOUT" if "final_holdout_benchmark_diversity" in blockers else "WAITING_FOR_DATA")
            prior=read(self.store.root/"state.json",{})
            if prior.get("status") not in TERMINAL or view.get("new_images",0):
                self._state(state,blockers[0],missing=blockers,action="collect_or_review")
            self._remember_decision(view,state)
            return False
        self._remember_decision(view,"PREPARING_EXPERIMENT")
        options=self._options(policy)
        selected=self._dataset(view,options,policy,session=session)
        if not selected:
            return read(self.store.root/"state.json",{}).get("status")!="DATASET_REJECTED"
        if action=="build":
            (self.store.root/"command.json").unlink(missing_ok=True)
            if view["blockers"]:
                self._state("WAITING_FOR_DATA","dataset_built",missing=view["blockers"],action="collect_or_review")
            elif not self._resource_view(policy)["ready"]:
                self._state("WAITING_FOR_GPU","dataset_built",missing=["gpu_vram_ram_or_disk"],action="wait_for_resources")
            else:
                self._state("READY_FOR_TRAINING","dataset_built",action="enable")
            return False
        if not self._resource_view(policy)["ready"]:
            self._state("WAITING_FOR_GPU","gpu_vram_ram_or_disk",action="wait_for_resources")
            return False
        try:
            root=self.datasets.builder.version(selected["id"])
            manifest,plan,_=snapshot(root,selected["manifest_sha256"],verify=False)
            folds=fold_records(root,manifest)
            missing=benchmark_missing(folds,policy)
            if self.store.holdout_overlap(holdout_members(folds["train"] + folds["real_validation"] + folds["regression"])):
                missing.append("previous_holdout_source_reused")
            if action!="experimental" and self.store.holdout_overlap(holdout_members(folds["final_holdout"])):
                missing.append("final_holdout_already_used")
            new_set={tuple(pair) for pair in view["new_revisions"]}
            new=[(row["source_id"],row["annotation_revision"]) for row in folds["train"]
                 if (row["source_id"],row["annotation_revision"]) in new_set]
            camera=[row for row in folds["train"] if row["origin"]=="camera"]
            verified=[row for row in folds["train"] if row["origin"] in ("camera","trusted")]
            grants={row["trusted_bundle"]:row["trusted_grant"] for rows in folds.values()
                    for row in rows if row["origin"]=="trusted"}
            if grants and not self.datasets.builder.authorizations_current(grants):
                missing.append("source_authorization_changed")
            pseudo=[row for row in folds["train"] if row["origin"]=="pseudo"]
            external=[row for row in folds["train"] if row["origin"]=="external"]
            external_receipts={row["source_id"].removeprefix("external:"):row["external_evidence"] for row in external}
            if external_receipts and (not self.knowledge or not self.knowledge.authorized(
                    external_receipts,manifest["baseline_model_sha256"],policy.acquisition_sources)):
                missing.append("source_authorization_changed")
            passive_ids=[row["source_id"].removeprefix("passive:") for row in pseudo]
            feedback=self._feedback()
            new_groups={row["independent_source_group"] for row in verified
                        if (row["source_id"],row["annotation_revision"]) in new_set}
            source_history={row["independent_source_group"] for row in verified
                            if (row["source_id"],row["annotation_revision"]) not in new_set}
            new_groups.difference_update(source_history)
            if feedback["require_new_sources"]:
                if len(new_groups)<policy.minimum_groups:
                    self._state("WAITING_FOR_DATA","adaptive_new_sources_required",missing=["adaptive_new_sources_required"],
                                action="collect_or_review")
                    (self.store.root/"command.json").unlink(missing_ok=True)
                    return False
            if len(new)+len(pseudo)+len(external)<policy.new_target or len({row["independent_source_group"] for row in verified})<policy.minimum_groups:
                missing.append("insufficient_verified_source_diversity")
            if missing:
                self._state("DATASET_REJECTED","snapshot_readiness",missing=missing)
                (self.store.root/"command.json").unlink(missing_ok=True)
                return False
            if not plan["observed_epoch_seconds"] or not plan["estimated_epoch_seconds"] or plan["epochs"]<1:
                self._state("WAITING_FOR_DATA","training_budget_uncalibrated",missing=["epoch_telemetry"])
                return False
            hours=policy.hours
            if session:
                remaining=(datetime.fromisoformat(session["expires_at"])-datetime.now(timezone.utc)).total_seconds()
                gpu_left=session["spec"]["gpu_minutes"]*60-session_gpu_seconds(rounds)
                hours=min(hours,remaining/3600,gpu_left/3600)
            epochs=min(40,plan["epochs"])
            if session:
                epochs=min(epochs,int(max(0,hours)*.8*3600/plan["estimated_epoch_seconds"]))
            if epochs<1:
                self._state("WAITING_FOR_GPU","session_time_budget",action="review_session")
                return False
            budget={"epochs":epochs,"imgsz":plan["imgsz"],"batch":max(1,min(int(plan["batch"]),4)),
                    "patience":plan["patience"],"lr0":plan["lr0"]*feedback["lr_factor"],"optimizer":plan["optimizer"],"amp":plan["amp"],
                    "augmentation":plan["augmentation"],"training_hours":hours*.8,"evaluation_hours":hours*.2,
                    "evaluation_seconds":hours*.2*3600,
                    "epoch_seconds":plan["estimated_epoch_seconds"],"validation_seconds":round(plan["estimated_epoch_seconds"]*.15,2),
                    "total_budget_hours":hours}
            from asset_inventory.server.services.learning import LearningService

            ranking=LearningService(self.datasets.builder.annotations).adaptive_ranking(manifest["baseline_model_sha256"])
            scored=(view["baseline"].get("optimization_evaluation") or {}).get("per_class",{})
            weak=sorted((name for name,row in scored.items() if row.get("map50") is not None),
                        key=lambda name:min(value for value in (scored[name]["map50"],scored[name].get("recall"))
                                            if value is not None))[:3]
            repeatable={key:value for key,value in budget.items() if key not in
                        ("training_hours","evaluation_hours","evaluation_seconds","total_budget_hours")}
            signature=sha(encode([manifest["baseline_model_sha256"],selected["manifest_sha256"],repeatable,action=="experimental"]))
            if any((round_job.get("research") or {}).get("signature")==signature for round_job in self.store.rounds()):
                self._state("WAITING_FOR_DATA","experiment_already_attempted",missing=["experiment_already_attempted"],action="wait_for_new_inputs")
                (self.store.root/"command.json").unlink(missing_ok=True)
                return False
            recipe={"state":"READY_FOR_TRAINING","dataset_version":root.name,"dataset_sha":selected["manifest_sha256"],
                                   "dataset_path":str(root),"parent_sha":manifest["baseline_model_sha256"],
                                   "evaluation_sha":manifest["baseline_model_sha256"],"training":budget,"policy":policy.model_dump(),
                                   "stage":"baseline","attempt":None,"retries":{},"experimental":action=="experimental",
                                   "session_id":session["id"] if session else None,"session_required":self.require_session,
                                   "adaptive":{**feedback,"replay_used":manifest["strategy"],"lr0_before":plan["lr0"],
                                               "seed":42,"new_source_groups":len(new_groups),"ranking":ranking,"weak_classes":weak},
                                   "new_revisions":new,"smoke_image":str(root/folds["real_validation"][0]["image"]),
                                   "source_grants":grants,
                                   "external_receipts":external_receipts,
                                   "research":{**diagnose(view["baseline"].get("optimization_evaluation"),feedback),"signature":signature,
                                               "objective":"improve_real_validation_and_preserve_historical_classes",
                                               "dataset":root.name,"baseline":manifest["baseline_model_sha256"],
                                               "method":manifest["strategy"],"max_hours":hours,
                                               "gate":{"min_map50_gain":policy.min_gain,"max_class_drop":policy.max_ap_drop},
                                               "evaluation":{"selection":["regression","real_validation"],"confirmation":"final_holdout"},
                                               "stop":["budget","unavailable_source","quality_gate","operator_pause"]},
                                   "pseudo_ids":passive_ids,
                                   "stats":{"new_images":len(new),"camera_train":len(camera),"pseudo_train":len(pseudo),
                                            "trusted_train":len(verified)-len(camera),"external_train":len(external),
                                            "replay":len(folds["train"])-len(verified)-len(pseudo)-len(external),
                                            "source_groups":len({row["independent_source_group"] for row in verified})}}
            with file_lock(self.store.root/"command.lock") as acquired:
                if not acquired or self._stop.is_set() or self.store.policy()!=policy:
                    return False
                if session:
                    current=self.sessions.current()
                    if not self.allows("experiment",policy,session=current) or current["id"]!=session["id"] or current["events"]!=session["events"]:
                        return False
                history=self.store.policy_history()
                recipe["policy_revision"]=history[0]["revision"] if history else 0
                job=self.store.create(recipe)
                if action:
                    (self.store.root/"command.json").unlink(missing_ok=True)
                self._state("READY_FOR_TRAINING","verified_snapshot_and_gpu",job=job,action="fine_tune")
                return True
        except (ApiError,OSError,ValueError,TypeError,KeyError,IndexError):
            logger.exception("Continual dataset validation failed")
            self._state("DATASET_REJECTED","snapshot_validation_failed",missing=["verified_snapshot"])
            (self.store.root/"command.json").unlink(missing_ok=True)
            return False

    def _dataset(self, view, options, policy, *, session=None):
        builder=self.datasets.builder
        token=[view["historical_manifest_sha256"],view["camera_revision_token"],view["baseline"]["checksum"],
               view["baseline"]["source_manifest_sha256"],view.get("authorized_source_token"),
               view.get("holdout_retirement_token"),options.model_dump()]
        for item in view["versions"]:
            manifest=read(builder.version(item["id"])/"manifest.json",{})
            if [manifest.get("historical_manifest_sha256"),manifest.get("camera_revision_token"),
                manifest.get("baseline_model_sha256"),manifest.get("baseline_training_manifest_sha256"),
                manifest.get("authorized_source_token"),
                manifest.get("holdout_retirement_token"),
                {"priority_classes":[],"pseudo_ids":[],"pseudo_fraction":.05,"external_ids":[],"external_evidence_token":None,
                 **(manifest.get("build_options") or {})}]==token:
                return item
        path=self.store.root/"dataset-request.json"
        request=read(path,{})
        retry=0
        session_token=[session["id"],len(session["events"])] if session else None
        if request.get("token")==token and request.get("session")==session_token:
            try:
                job=self.datasets.get(request["id"])
            except ApiError:
                job=None
            if job and job["status"]=="running":
                self._state("DATASET_AUDITING","phase03_builder_is_verifying_bytes",action="wait_for_audit")
                return None
            retry=request["retry"]+1
            if retry>policy.retries or job and job.get("result") and not job["result"].get("version"):
                self._state("DATASET_REJECTED","builder_did_not_publish",missing=["passed_dataset_audit"])
                return None
        try:
            job=self.datasets.start("build",options,session_token=session_token) if session else self.datasets.start("build",options)
        except ApiError as error:
            if error.status_code!=429:
                raise
            self._state("DATASET_BUILDING","dataset_builder_busy",action="wait_for_audit")
            return None
        write(path,{"token":token,"id":job["id"],"retry":retry,"session":session_token})
        self._state("DATASET_BUILDING","phase03_builder_requested",action="wait_for_audit")
        return None

    def _launch(self, job, directory):
        import psutil

        args=[sys.executable,"-B","-u","-m","scripts.continual_worker","--workspace",str(self.root),
              "--round",job["id"],"--attempt",directory.name]
        flags=getattr(subprocess,"CREATE_NO_WINDOW",0)
        kwargs={"creationflags":flags} if os.name=="nt" else {"start_new_session":True}
        with (directory/"worker.log").open("ab",buffering=0) as log:
            config=directory/"ultralytics"
            config.mkdir(exist_ok=True)
            worker_env={**os.environ,"YOLO_CONFIG_DIR":str(config)}
            process=subprocess.Popen(args,cwd=self.root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                     env=worker_env,**kwargs)
        try:
            return {"pid":process.pid,"created":psutil.Process(process.pid).create_time(),"token":directory.name}
        except psutil.NoSuchProcess:
            return None

    @staticmethod
    def _alive(identity):
        if not identity:
            return False
        import psutil

        try:
            process=psutil.Process(identity["pid"])
            return (abs(process.create_time()-identity["created"])<.05 and identity["token"] in process.cmdline()
                    and process.status()!=psutil.STATUS_ZOMBIE)
        except (psutil.NoSuchProcess,psutil.AccessDenied):
            return False

    def _parent_snapshot(self, job, destination, digest):
        from scripts.continual_worker import copy_verified

        if destination.is_file():
            if sha256(destination)!=digest:
                raise ValueError("Immutable parent snapshot changed")
            return
        if read(self.release.registry,{}).get("sha256")!=digest:
            raise ValueError("Registry changed before copying the parent")
        stage=destination.with_suffix(".pending.pt")
        try:
            copy_verified(self.release.weights,stage,digest)
            stage.replace(destination)
        finally:
            stage.unlink(missing_ok=True)

    def _advance(self, job, policy):
        folder=self.store.directory(job["id"])
        stage=job["stage"]
        attempt=job.get("attempt")
        if self.require_session:
            live=self.sessions.current()
            if not live or live["id"]!=job.get("session_id") or live["state"]!="ACTIVE":
                reason=live.get("stop_reason") if live and live["id"]==job.get("session_id") else "authorization_missing"
                if attempt and not (folder/"cancel.json").is_file():
                    write(folder/"cancel.json",{"time":utc(),"reason":reason})
                elif not attempt:
                    if live and live["state"]=="PAUSED" and live["id"]==job.get("session_id"):
                        self._state("PAUSED",reason,job=job,action="resume_session")
                    else:
                        self._end(job,"CANCELLED",reason)
                    return
        if not self._sources_current(job):
            if attempt:
                write(folder/"cancel.json",{"time":utc(),"reason":"source_authorization_changed"})
            else:
                self._end(job,"CANCELLED","source_authorization_changed")
                return
        if job.get("pseudo_ids") and (not policy.user_learning or not self.passive or
                                      not self.passive.authorized(job["pseudo_ids"],allow_camera=policy.camera_learning)):
            if attempt:
                write(folder/"cancel.json",{"time":utc(),"reason":"training_consent_withdrawn"})
            else:
                self._end(job,"CANCELLED","training_consent_withdrawn")
                return
        if attempt:
            allowed=policy.permits("train" if stage=="fit" else "evaluate")
            if stage=="confirm":
                allowed=allowed and policy.permits("publish",approved=self._approved(job))
            if not allowed and not (folder/"cancel.json").is_file():
                write(folder/"cancel.json",{"time":utc(),"reason":"runtime_permission_revoked"})
            rundir=folder/attempt["token"]
            try:
                result=read(rundir/"result.json")
            except (OSError,ValueError):
                result={"status":"failed","reason":"invalid_worker_result"}
            if not result:
                alive=self._alive(read(rundir/"process.json") or attempt.get("process"))
                issued=datetime.fromisoformat(attempt["issued_at"])
                if alive or (datetime.now(timezone.utc)-issued).total_seconds()<45:
                    return
                result={"status":"failed","reason":"worker_interrupted"}
            cancellation=read(folder/"cancel.json")
            if cancellation:
                result={"status":"cancelled","reason":cancellation.get("reason","cancelled_by_operator")}
            self._finish_attempt(job,rundir,result)
            return
        if not self._stage_allowed(job,policy):
            return
        registry=read(self.release.registry,{})
        promotion=next((event for event in self.release.history() if event["action"]=="promotion"
                        and event["job_id"]==job["id"] and event["after_sha"]==registry.get("sha256")),None)
        if promotion:
            job["promotion"]=promotion
            self._end(job,"COMPLETED","candidate_promoted")
            return
        if registry.get("sha256")!=job["evaluation_sha"]:
            self._changed_parent(job,registry)
            return
        if stage=="promote":
            self._promote(job,policy)
            return
        if self._gpu_budget_exhausted(policy):
            self._state("WAITING_FOR_GPU","daily_gpu_budget_exhausted",job=job)
            return
        if not self._resource_view(policy)["ready"]:
            self._state("WAITING_FOR_GPU","gpu_vram_ram_or_disk",job=job,action="wait_for_resources")
            return
        try:
            digest=job["parent_sha"] if stage=="fit" else job["evaluation_sha"]
            checkpoint=folder/("parent.pt" if stage=="fit" else f"evaluation-{digest}.pt")
            if self.require_session and not checkpoint.is_file():
                with file_lock(self.store.root/"command.lock") as acquired:
                    if not acquired or not self._stage_allowed(job,self.store.policy()):
                        return
                    capability="train" if stage=="fit" else "evaluate"
                    if not self.sessions.reserve(job["session_id"],capability,self.release.weights.stat().st_size):
                        self._end(job,"CANCELLED","session_storage_budget")
                        return
            self._parent_snapshot(job,checkpoint,digest)
            with file_lock(self.store.root/"command.lock") as acquired:
                if acquired and self._stage_allowed(job,self.store.policy()):
                    self._start_attempt(job,folder,stage)
        except (KeyError,OSError,ValueError,TypeError):
            logger.exception("Continual worker launch failed")
            if job["attempt"]:
                self._consume(job,{"status":"failed","reason":"worker_launch_failed"})
            else:
                self._end(job,"FAILED","checkpoint_or_snapshot_unavailable")

    def _stage_allowed(self, job, policy) -> bool:
        cancellation=read(self.store.directory(job["id"])/"cancel.json")
        if cancellation:
            self._end(job,"CANCELLED",cancellation.get("reason","cancelled_by_operator"))
            return False
        action="train" if job["stage"]=="fit" else "evaluate"
        live=self.sessions.current() if self.require_session else None
        if self.require_session and not job_session_allows(live,job,action):
            return False
        if not self.allows(action,policy,session=live):
            self._state("PAUSED","paused_by_operator" if policy.paused or not policy.enabled else "learning_action_disabled",
                        job=job,action="enable")
            return False
        if job["stage"] in ("confirm","promote") and not self.allows("publish",policy,approved=self._approved(job),session=live):
            self._state("QUALITY_GATE_CHECKING","automatic_promotion_off_holdout_preserved",job=job,action="enable_promotion")
            return False
        if job.get("retry_not_before") and datetime.now(timezone.utc)<datetime.fromisoformat(job["retry_not_before"]):
            return False
        return True

    def _start_attempt(self, job, folder, stage):
        """Reserve holdout and launch only while operator permission is serialized."""
        if self._stop.is_set():
            return
        if self.require_session:
            live=self.sessions.current()
            if not live or live["id"]!=job.get("session_id"):
                return
            gpu_seconds=session_gpu_seconds([row for row in self.store.rounds() if row.get("session_id")==live["id"]])
            if gpu_seconds>=live["spec"]["gpu_minutes"]*60:
                self._end(job,"CANCELLED","session_gpu_budget_exhausted")
                return
            job["session_gpu_used_seconds"]=gpu_seconds
            action="train" if stage=="fit" else "evaluate"
            # Reserve output headroom before starting a worker. Use conservative checkpoint multiples.
            artifact_bytes=self.release.weights.stat().st_size*(8 if stage=="fit" else 2)+32*1024**2
            if not self.sessions.reserve(live["id"],action,artifact_bytes):
                self._end(job,"CANCELLED","session_storage_budget")
                return
        if stage=="confirm":
            self._state("QUALITY_GATE_CHECKING","reserve_locked_holdout",job=job,action="confirm")
            root=Path(job["dataset_path"])
            manifest,_,_=snapshot(root,job["dataset_sha"],verify=False)
            rows=[row for row in manifest["records"] if row["split"]=="final_holdout"]
            if not self.store.reserve_holdout(job,{"id":holdout_identity(rows),"members":sorted(holdout_members(rows))}):
                self._end(job,"PROMOTION_REJECTED","final_holdout_already_used")
                return
            job["holdout_opened"]=True
        token=uuid4().hex
        directory=folder/token
        directory.mkdir()
        job["attempt"]={"token":token,"stage":stage,"issued_at":utc(),"process":None}
        job["state"]=ACTIVE[stage]
        if stage=="fit":
            job["fit_attempt"]=token
        self._state(ACTIVE[stage],stage,job=job)
        self.store.save(job)
        job["attempt"]["process"]=self.launch(job,directory)
        self.store.save(job)

    def _finish_attempt(self, job, directory, result):
        """Validate returned files before clearing the attempt or publishing a state."""
        try:
            status=result["status"]
            if status not in ("complete","failed","cancelled","gpu_wait"):
                raise ValueError("Unknown worker status")
            if status=="complete":
                stage=job["stage"]
                key="candidate" if stage=="fit" else "evaluation"
                path=Path(result[key]).resolve(strict=True)
                if path.parent!=directory.resolve() or path.name!=("candidate.pt" if stage=="fit" else "evaluation.json"):
                    raise ValueError("Worker artifact is not inside its attempt")
                result["artifact_sha"]=sha256(path)
                elapsed=result["elapsed_seconds"]
                if not isinstance(elapsed,(int,float)) or not math.isfinite(elapsed) or elapsed<0:
                    raise ValueError("Invalid worker elapsed time")
                if stage=="fit" and result["candidate_sha"]!=result["artifact_sha"]:
                    raise ValueError("Candidate checksum differs")
                if stage in ("evaluate","confirm") and type(result["decision"]["passed"]) is not bool:
                    raise ValueError("Invalid worker decision")
                if stage=="evaluate":
                    candidate=read(path)["real_validation"]["candidate"]
                    if candidate["weights_sha256"]!=job["candidate_sha"]:
                        raise ValueError("Real-validation metrics identify a different candidate")
                    result["learning_metrics"]={"scope":"real_validation","metrics":candidate["metrics"],
                        "per_class_ap50":{name:row["map50"] for name,row in candidate["per_class"].items()},
                        "false_positive":candidate.get("false_positive"),"false_negative":candidate.get("false_negative"),
                        "inference_ms":candidate.get("speed_ms",{}).get("inference"),
                        "split_fingerprint":candidate["split_fingerprint"]}
            elif not isinstance(result["reason"],str):
                raise ValueError("Missing worker failure reason")
        except (TypeError,KeyError,ValueError,OSError):
            result={"status":"failed","reason":"invalid_worker_artifact"}
        if result["status"]!="gpu_wait" and (job.get("attempt") or {}).get("issued_at"):
            job.setdefault("gpu_attempts",[]).append([job["attempt"]["issued_at"],utc()])
        self._consume(job,result)

    def _consume(self, job, result):
        stage=job["stage"]
        job["last_attempt"]=job["attempt"]["token"]
        job["attempt"]=None
        status=result["status"]
        if status=="cancelled":
            self._end(job,"CANCELLED",result["reason"])
        elif status=="gpu_wait":
            self._state("WAITING_FOR_GPU",result["reason"],job=job,action="wait_for_resources")
        elif status=="failed":
            retries=job["retries"].get(stage,0)
            if stage=="confirm" or retries>=LearningPolicy.model_validate(job["policy"]).retries:
                self._end(job,"FAILED",result["reason"])
            else:
                job["retries"][stage]=retries+1
                job["retry_not_before"]=(datetime.now(timezone.utc)+timedelta(seconds=30*2**retries)).isoformat()
                if stage=="fit" and result["reason"]=="OutOfMemoryError":
                    training=job["training"]
                    training["fit_batch"]=max(1,training.get("fit_batch",training["batch"])//2)
                self._state("READY_FOR_TRAINING","bounded_retry_"+stage,job=job)
        elif stage=="fit":
            job.update(candidate=result["candidate"],candidate_sha=result["candidate_sha"],stage="evaluate",
                       training_seconds=result["elapsed_seconds"])
        elif stage=="baseline":
            job.update(baseline_report=result["evaluation"],baseline_report_sha=result["artifact_sha"],stage="fit",
                       evaluation_seconds=job.get("evaluation_seconds",0)+result["elapsed_seconds"])
        else:
            self._state("QUALITY_GATE_CHECKING",stage,job=job)
            key="selection" if stage=="evaluate" else "confirmation"
            job[key+"_gate"]=result["decision"]
            report="validation_report" if stage=="evaluate" else "confirmation_report"
            job[report]=result["evaluation"]
            job[report+"_sha"]=result["artifact_sha"]
            if stage=="evaluate":
                job["learning_metrics"]=result["learning_metrics"]
            job["evaluation_seconds"]=job.get("evaluation_seconds",0)+result["elapsed_seconds"]
            if not result["decision"]["passed"]:
                self._end(job,"PROMOTION_REJECTED",key+"_gate_failed")
            elif job["experimental"]:
                self._end(job,"COMPLETED","experimental_candidate_evaluated")
            else:
                job["stage"]="confirm" if stage=="evaluate" else "promote"
        self.store.save(job)

    def _changed_parent(self, job, registry):
        """Re-evaluate a finished student only against a baseline with provable disjoint inputs."""
        if job.get("holdout_opened"):
            self._end(job,"PROMOTION_REJECTED","baseline_changed_after_holdout")
            return
        if not job.get("candidate") or job.get("rebased"):
            self._end(job,"PROMOTION_REJECTED","serving_model_changed")
            return
        try:
            new_root=Path(registry["continual_dataset_manifest"]).resolve().parent
            if self.datasets.builder.version(new_root.name)!=new_root:
                raise ValueError("Replacement baseline lacks a managed training manifest")
            learned,_,_=snapshot(new_root,registry["continual_dataset_sha"],verify=True)
            root=Path(job["dataset_path"])
            original,_,_=snapshot(root,job["dataset_sha"],verify=True)
            from asset_inventory.learning.continual_rebase import verify_rebase
            verify_rebase(new_root,learned,root,original)
            for reference in registry.get("continual_training_history",()):
                previous=Path(reference["manifest"]).resolve(strict=True).parent
                if self.datasets.builder.version(previous.name)!=previous:
                    raise ValueError("Replacement baseline lineage is outside managed staging")
                history,_,_=snapshot(previous,reference["sha256"],verify=True)
                verify_rebase(previous,history,root,original)
            if sha256(self.release.weights)!=registry["sha256"]:
                raise ValueError("Serving model registry changed")
            job.update(evaluation_sha=registry["sha256"],stage="evaluate",rebased=True)
            job.pop("confirmation_gate",None)
            self._state("EVALUATING","paired_re_evaluation_against_new_baseline",job=job)
            self.store.save(job)
        except (ApiError,KeyError,OSError,ValueError,TypeError):
            self._end(job,"PROMOTION_REJECTED","new_baseline_independence_unverified")

    def _promote(self, job, policy):
        if not self.allows("publish",policy,approved=self._approved(job)):
            self._state("QUALITY_GATE_CHECKING","automatic_promotion_off_holdout_preserved",job=job)
            return
        if self.provider.settings.model_path or os.environ.get("ASSET_MODEL_PATH"):
            self._end(job,"PROMOTION_REJECTED","serving_model_path_override")
            return
        try:
            if any(event["job_id"]==job["id"] and event["action"]=="automatic_rollback" for event in self.release.history()):
                self._end(job,"FAILED","publication_previously_rolled_back")
                return
            for report in ("validation_report","confirmation_report"):
                path=Path(job[report]).resolve(strict=True)
                if not path.is_relative_to(self.store.directory(job["id"])) or sha256(path)!=job[report+"_sha"]:
                    raise ValueError("Evaluation evidence changed")
            snapshot(Path(job["dataset_path"]),job["dataset_sha"],verify=True)
            frozen=LearningPolicy.frozen(job["policy"])
            selection=evaluate_gate(read(Path(job["validation_report"])),job["evaluation_sha"],job["candidate_sha"],frozen,require_stability=True)
            confirmation=evaluate_gate(read(Path(job["confirmation_report"])),job["evaluation_sha"],job["candidate_sha"],frozen,
                                       confirmation=True,require_stability=True)
            if not selection["passed"] or not confirmation["passed"]:
                self._end(job,"PROMOTION_REJECTED","current_publication_policy_failed")
                return
            with file_lock(self.store.root/"command.lock") as acquired:
                if not acquired:
                    return
                current=self.store.policy()
                if not self._stage_allowed(job,current):
                    return
                if not current.permits("publish",approved=self._approved(job)):
                    return
                selection=evaluate_gate(read(Path(job["validation_report"])),job["evaluation_sha"],job["candidate_sha"],
                                        current,require_stability=True)
                confirmation=evaluate_gate(read(Path(job["confirmation_report"])),job["evaluation_sha"],job["candidate_sha"],
                                           current,confirmation=True,require_stability=True)
                if not selection["passed"] or not confirmation["passed"]:
                    self._end(job,"PROMOTION_REJECTED","current_publication_policy_failed")
                    return
                self._state("PROMOTING","verified_candidate_and_holdout",job=job,action="hot_reload")
                def reload_status():
                    self._state("RELOADING","activate_verified_handle",job=job)
                if self.require_session:
                    job["promotion"]=self.release.promote(job,reload_status,
                        guard=lambda:self._publication_guard(job), before_install=lambda:self._require_publication(job))
                elif job.get("pseudo_ids") or job.get("source_grants") or job.get("external_receipts"):
                    job["promotion"]=self.release.promote(job,reload_status,
                        guard=lambda:self._publication_guard(job))
                else:
                    job["promotion"]=self.release.promote(job,reload_status)
                self._end(job,"COMPLETED","candidate_promoted")
        except ApiError as error:
            if error.detail["code"] in ("training_consent_withdrawn","source_authorization_changed","learning_session_revoked"):
                self._end(job,"CANCELLED",error.detail["code"])
            else:
                logger.exception("Model publication failed")
                self._end(job,"FAILED","publication_or_smoke_failed")
        except BlockingIOError:
            self._state("PROMOTING","waiting_for_model_release_lock",job=job)
        except Exception:
            logger.exception("Model publication failed")
            self._end(job,"FAILED","publication_or_smoke_failed")

    def _sources_current(self, job) -> bool:
        grants=job.get("source_grants",{})
        if grants and not self.datasets.builder.authorizations_current(grants):
            return False
        receipts=job.get("external_receipts",{})
        return not receipts or bool(self.knowledge and self.knowledge.authorized(
            receipts,job["parent_sha"],self._allowed_public_sources()))

    def _allowed_public_sources(self) -> list[str]:
        policy=self.store.policy()
        live=self.sessions.current() if self.require_session else None
        if not self.allows("external_use",policy,session=live):
            return []
        return [name for name in policy.acquisition_sources if not live or name in live["spec"]["sources"]]

    def _bind_build(self, session_token):
        """Pin authorization when the request is submitted, including direct admin builds."""
        self._check_management()
        live=self.sessions.current()
        if not self.allows("build",session=live):
            raise ApiError(409,"learning_session_required","Cần cấp quyền tạo dataset trong phiên đang hoạt động.")
        token=[live["id"],len(live["events"])]
        if session_token is not None and session_token!=token:
            raise ApiError(409,"learning_session_revoked","Quyền tạo dataset của phiên đã thay đổi.")
        return lambda amount=0:self._dataset_guard(token,amount)

    @contextmanager
    def _dataset_guard(self, session_token=None, reserve_bytes=0):
        with file_lock(self.store.root/"command.lock") as acquired:
            if not acquired:
                raise ApiError(409,"learning_command_busy","Chính sách đang được cập nhật.")
            policy=self.store.policy()
            if not self.allows("build",policy):
                raise ApiError(409,"learning_action_disabled","Chính sách hiện tại chặn tạo dataset.")
            if self.inspect(self.datasets.builder.staging)["disk_free_bytes"]<policy.min_free_disk_mib*1024**2:
                raise ApiError(507,"learning_storage_budget","Dung lượng trống thấp hơn giới hạn của chính sách.")
            if self.require_session:
                live=self.sessions.current()
                if not live or [live["id"],len(live["events"])]!=session_token or live["state"]!="ACTIVE":
                    raise ApiError(409,"learning_session_revoked","Quyền tạo dataset của phiên đã thay đổi.")
                if reserve_bytes and not self.sessions.reserve(live["id"],"build",reserve_bytes):
                    raise ApiError(507,"learning_session_storage_budget","Dataset vượt ngân sách lưu trữ của phiên.")
            yield

    def _require_publication(self, job):
        if self.require_session:
            policy=self.store.policy()
            approved=self._approved(job)
            if not self.allows("publish",policy,approved=approved) or not job_session_allows(
                    self.sessions.current(),job,"publish",supervised=approved):
                raise ApiError(409,"learning_session_revoked","Quyền phát hành của phiên đã hết hiệu lực.")

    @contextmanager
    def _publication_guard(self, job):
        self._require_publication(job)
        ids=job.get("pseudo_ids")
        if ids and not self.passive:
            raise ApiError(409,"training_consent_withdrawn","Không thể xác minh lại quyền dùng ảnh đóng góp.")
        with (self.passive.publication_guard(ids) if ids else nullcontext()):
            if not self._sources_current(job):
                raise ApiError(409,"source_authorization_changed","Quyền sử dụng nguồn đã thay đổi trong vòng học.")
            yield

    def _rollback(self, manual):
        fault,self._fault=self._fault,None
        target=self._rollback_target()
        if not manual and target is None and self.release.advertised_sha() is None:
            latest=next(iter(self.release.history()),None)
            if latest and latest["action"]=="promotion" and fault in ("",latest["after_sha"]):
                target=latest
        if manual:
            (self.store.root/"command.json").unlink(missing_ok=True)
        if not target or not manual and fault not in ("",target["after_sha"]):
            return False
        job=read(self.store.directory(target["job_id"])/"job.json")
        if not job:
            return False
        try:
            image=Path(job["smoke_image"])
            if not manual:
                try:
                    if self.release.advertised_sha()!=target["after_sha"]:
                        raise ValueError("Serving registry is missing or unreadable")
                    self.release._smoke(self.provider.prepare_handle(self.release.weights,target["after_sha"]),image)
                    return False
                except Exception:
                    logger.warning("Serving model failed health smoke",exc_info=True)
            self._state("ROLLING_BACK","operator_requested" if manual else "serving_health_failed",job=job)
            job["rollback"]=self.release.rollback(target,image,automatic=not manual)
            self._end(job,"ROLLED_BACK","stable_model_restored")
        except Exception:
            logger.exception("Model rollback failed")
            self._state("FAILED","rollback_failed",job=job)
        return False

    def _watch_release(self) -> None:
        event=next(iter(self.release.history()),None)
        if not event or event["action"]!="promotion":
            return
        current=self.release.advertised_sha()
        if current not in (None,event["after_sha"]):
            return
        try:
            stat=self.release.weights.stat()
            stamp=(event["after_sha"],stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,current)
            if stamp!=self._checked_release and (current is None or sha256(self.release.weights)!=event["after_sha"]):
                self._fault=event["after_sha"]
            self._checked_release=stamp
        except OSError:
            self._fault=event["after_sha"]

    def artifact(self, identifier: str, kind: str) -> Path:
        folder=self.store.directory(identifier)
        job=read(folder/"job.json",{})
        if kind=="log":
            token=(job.get("attempt") or {}).get("token") or job.get("last_attempt") or job.get("fit_attempt")
            path=folder/(token or "no-attempt")/"worker.log"
        else:
            path=Path(job.get(kind+"_report",""))
        if not path.is_file() or not path.resolve().is_relative_to(folder):
            raise ApiError(404,"learning_artifact_missing","This round has no requested artifact")
        return path

    def _check_management(self):
        if not self.managed:
            raise ApiError(409,"learning_management_unavailable","This service uses an isolated or overridden runtime")
