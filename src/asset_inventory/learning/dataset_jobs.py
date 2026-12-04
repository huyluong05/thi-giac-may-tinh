"""Bound dataset jobs to one CPU worker and debounce optional automatic preparation."""

from __future__ import annotations

from threading import Lock, Thread, Timer
from uuid import uuid4

from pydantic import Field

from asset_inventory.learning.dataset_builder import BuildOptions, DatasetBuilder
from asset_inventory.runtime.json_files import utc, write
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.api.schemas import Contract


class AutomationOptions(Contract):
    enabled: bool = False
    build: bool = False
    options: BuildOptions = Field(default_factory=lambda: BuildOptions(legacy_overlap="quarantine"))


def summary(report: dict) -> dict:
    """Bound the UI response while retaining complete audit files in the snapshot."""
    audit=report["audit"]
    sample=report["sampling"]
    return {**report,"audit":{**{key:value for key,value in audit.items() if key not in (
                "issues","unresolved","collisions","metadata_collisions","group_assignments","duplicate_assignments","quarantined")},
                "issues":audit["issues"][:100],"issue_count":len(audit["issues"]),
                "unresolved":audit["unresolved"][:30],"unresolved_count":len(audit["unresolved"]),
                "collisions":audit["collisions"][:30],"collision_count":len(audit["collisions"]),
                "metadata_collisions":len(audit["metadata_collisions"]),
                "quarantined":dict(list(audit["quarantined"].items())[:100]),"quarantine_count":len(audit["quarantined"])},
            "sampling":{**{key:value for key,value in sample.items() if key not in ("reasons","excluded")},
                        "examples":dict(list(sample["reasons"].items())[:35]),
                        "excluded":dict(list(sample["excluded"].items())[:35])},
            "hard_example_count":len(report["hard_examples"]),"hard_examples":report["hard_examples"][:100]}


class DatasetJobs:
    """One active job plus the last few outcomes. Published versions persist on disk."""

    def __init__(self,builder: DatasetBuilder):
        self.builder=builder
        self._lock=Lock()
        self._jobs={}
        self._running=None
        self._timer=None
        self._next_auto=False
        self._closed=False
        self._auto_signature=None
        self.automatic_allowed=lambda:True
        self.build_guard=None
        self.build_authorization=None
        self._config=builder.staging/"automation.json"

    def settings(self,options: AutomationOptions | None=None) -> AutomationOptions:
        if options is not None:
            write(self._config,options.model_dump())
            if options.enabled:
                self.notify()
            return options
        if not self._config.is_file():
            return AutomationOptions()
        return AutomationOptions.model_validate_json(self._config.read_bytes())

    def notify(self) -> None:
        try:
            if not self.automatic_allowed() or not self.settings().enabled:
                return
        except (ValueError,OSError):
            return
        with self._lock:
            if self._closed:
                return
            if self._timer:
                self._timer.cancel()
            self._timer=Timer(20,self._run_auto)
            self._timer.daemon=True
            self._timer.start()

    def _run_auto(self):
        with self._lock:
            self._timer=None
            if self._closed:
                return
            if self._running:
                self._next_auto=True
                return
        policy=self.settings()
        if policy.enabled and self.automatic_allowed():
            try:
                self.start("auto",policy.options,auto_build=policy.build)
            except ApiError as error:
                if error.status_code==429:
                    self.notify()

    def start(self,action: str,options: BuildOptions,*,auto_build=False,session_token=None) -> dict:
        authorization=self.build_authorization(session_token) if self.build_authorization and action=="build" else None
        fingerprint=(action,options.model_dump_json(),auto_build,session_token)
        with self._lock:
            if self._closed:
                raise ApiError(503,"dataset_job_shutdown","Dataset preparation is stopping")
            if self._running:
                job=self._jobs[self._running]
                if job["fingerprint"]==fingerprint:
                    return self.report(job)
                raise ApiError(429,"dataset_job_busy","Another dataset audit or build is running")
            while len(self._jobs)>=8:
                self._jobs.pop(next(iter(self._jobs)))
            jid=uuid4().hex
            job={"id":jid,"status":"running","action":action,"created_at":utc(),"fingerprint":fingerprint,
                 "options":options.model_dump()}
            self._jobs[jid]=job
            self._running=jid
            Thread(target=self._run,args=(job,options,auto_build,authorization),daemon=True,name="asset-dataset-builder").start()
            return self.report(job)

    @staticmethod
    def report(job) -> dict:
        return {key:value for key,value in job.items() if key!="fingerprint"}

    def get(self,identifier: str) -> dict:
        with self._lock:
            if identifier not in self._jobs:
                raise ApiError(404,"dataset_job_missing","Dataset job was not found in this server session")
            return self.report(self._jobs[identifier])

    def latest(self) -> dict | None:
        with self._lock:
            return self.report(next(reversed(self._jobs.values()))) if self._jobs else None

    def _run(self,job,options,auto_build,authorization):
        updates={}
        try:
            action=job["action"]
            guard=authorization or self.build_guard
            if action=="build" and guard:
                with guard():
                    pass
            if action=="auto":
                preview=self.builder.prepare(options)
                token=(options.model_dump_json(),preview["camera_revision_token"],preview["historical_manifest_sha256"],
                       preview["baseline"]["checksum"])
                run_build=(auto_build and preview["quality_gate"]=="REVIEW_REQUIRED" and
                           not preview["readiness"]["publication_missing"] and token!=self._auto_signature)
                result=self.builder.prepare(options,materialize=True,commit_guard=guard) if run_build else preview
                if result.get("version"):
                    self._auto_signature=token
            else:
                result=self.builder.prepare(options,deep=action in ("audit","preview"),materialize=action=="build",commit_guard=guard,
                                            materialization_guard=authorization)
            updates={"status":"complete","result":summary(result)}
        except ApiError as error:
            updates={"status":"failed","error":error.detail}
        except Exception:
            import logging
            logging.getLogger(__name__).exception("Dataset job failed")
            updates={"status":"failed","error":{"code":"dataset_job_failed","message":"Dataset job failed before publication"}}
        finally:
            with self._lock:
                job.update(updates,finished_at=utc())
                self._running=None
                repeat=self._next_auto
                self._next_auto=False
            if repeat:
                self.notify()

    def close(self):
        with self._lock:
            self._closed=True
            if self._timer:
                self._timer.cancel()
