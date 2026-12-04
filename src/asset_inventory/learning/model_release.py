"""Publish the existing runtime checkpoint and registry as a recoverable pair."""

from contextlib import nullcontext
from pathlib import Path
from time import sleep
from uuid import uuid4
import json
import shutil

from asset_inventory.learning.continual_policy import AP
from asset_inventory.learning.continual_store import read, write
from asset_inventory.learning.dataset_builder import utc
from asset_inventory.learning.dataset_io import sha256
from asset_inventory.learning.training_plan import baseline
from asset_inventory.runtime.file_lock import file_lock


def replace_checkpoint(source: Path, target: Path) -> None:
    """Retry a transient Windows sharing violation without an in-place overwrite."""
    for attempt in range(6):
        try:
            source.replace(target)
            return
        except PermissionError:
            if attempt==5:
                raise
            sleep(.12*(attempt+1))


class ModelRelease:
    """Archive and journal paired replacements before making the provider switch."""

    def __init__(self, root: Path, directory: Path, provider):
        self.root,self.directory,self.provider=root,directory,provider
        self.weights=root/"models/best_asset_model.pt"
        self.registry=root/"models/registry.json"
        self.journal=directory/"transaction.json"
        self.lock=root/"models/.asset-release.lock"

    def history(self) -> list[dict]:
        return read(self.directory/"history.json",[])

    def advertised_sha(self):
        try:
            return read(self.registry,{}).get("sha256")
        except (ValueError,OSError,AttributeError):
            return None

    def _event(self, event):
        history=self.history()
        if not any(row["id"]==event["id"] and row["action"]==event["action"] for row in history):
            write(self.directory/"history.json",[event,*history])

    @staticmethod
    def _smoke(handle, image: Path) -> None:
        result=handle.detector.detect(image,conf=.25,imgsz=handle.info.image_size,retain_raw=False)
        if not isinstance(result.get("detections"),list):
            raise ValueError("Candidate did not produce a detection response")

    def _backup(self, directory: Path) -> dict:
        directory.mkdir(parents=True,exist_ok=False)
        registry=read(self.registry)
        for source, name in ((self.weights,"weights.pt"),(self.registry,"registry.json")):
            shutil.copyfile(source,directory/name)
        digest=sha256(directory/"weights.pt")
        if registry["sha256"]!=digest or sha256(self.weights)!=digest or read(directory/"registry.json")!=registry:
            raise ValueError("Could not verify the stable checkpoint backup")
        return {"weights":str(directory/"weights.pt"),"registry":str(directory/"registry.json"),
                "sha":digest,"registry_sha":sha256(directory/"registry.json")}

    def _install(self, weights: Path, registry: Path) -> None:
        stage=self.weights.parent/(".asset-"+uuid4().hex+".pt")
        metadata=self.weights.parent/(".asset-"+uuid4().hex+".json")
        try:
            shutil.copyfile(weights,stage)
            shutil.copyfile(registry,metadata)
            if sha256(stage)!=read(metadata)["sha256"]:
                raise ValueError("Replacement checkpoint does not match its registry")
            replace_checkpoint(stage,self.weights)
            replace_checkpoint(metadata,self.registry)
        finally:
            stage.unlink(missing_ok=True)
            metadata.unlink(missing_ok=True)

    def _restore_current_transaction(self, data: dict, *, reason: str) -> dict:
        backup=data["backup"]
        checkpoint,registry=Path(backup["weights"]),Path(backup["registry"])
        if (not checkpoint.resolve().is_relative_to(self.directory.resolve()) or not registry.resolve().is_relative_to(self.directory.resolve())
                or sha256(registry)!=backup["registry_sha"] or sha256(checkpoint)!=backup["sha"]):
            raise ValueError("Recovery checkpoint or registry failed verification")
        self._install(checkpoint,registry)
        event={**data["event"],"action":"automatic_rollback","reason":reason,"restored_sha":backup["sha"],"time":utc()}
        self._event(event)
        self.journal.unlink()
        return event

    def recover(self) -> dict | None:
        if not self.journal.is_file():
            return None
        with file_lock(self.lock) as acquired, self.provider.publication():
            if not acquired:
                return None
            data=read(self.journal)
            if data:
                event=data["event"]
                expected=event.get("restored_sha",event.get("after_sha"))
                if data.get("committed") and self.advertised_sha()==expected and self.weights.is_file() and sha256(self.weights)==expected:
                    self._event(event)
                    self.journal.unlink()
                    return event
                return self._restore_current_transaction(data,reason="interrupted_publication")
        return None

    def promote(self, job: dict, on_reload, *, guard=None, before_install=None) -> dict:
        if not job["selection_gate"]["passed"] or not job["confirmation_gate"]["passed"] or job["experimental"]:
            raise ValueError("Model promotion requires both gates")
        candidate=Path(job["candidate"]).resolve(strict=True)
        image=Path(job["smoke_image"])
        handle=self.provider.prepare_handle(candidate,job["candidate_sha"])
        self._smoke(handle,image)
        before,after=job["evaluation_sha"],job["candidate_sha"]
        event={"id":uuid4().hex,"action":"promotion","job_id":job["id"],"dataset_version":job["dataset_version"],
               "dataset_sha":job["dataset_sha"],"before_sha":before,"after_sha":after,"time":utc()}
        run=self.directory/event["id"]
        pair=read(Path(job["validation_report"]))
        held=read(Path(job["confirmation_report"]))["final_holdout"]["candidate"]
        config={"default_model":"models/best_asset_model.pt","sha256":after,"source_checkpoint":str(candidate),
                "source_sha256":after,"previous_sha256":before,"continual_dataset_manifest":str(Path(job["dataset_path"])/"manifest.json"),
                "continual_dataset_sha":job["dataset_sha"],
                "final_holdout_report":job["confirmation_report"],"final_holdout_report_sha256":job["confirmation_report_sha"],"target":.98,
                "target_scope":"each_class","target_met":job["confirmation_gate"]["research_target_met"],
                "independent_goal_certification":job["confirmation_gate"]["research_target_met"],
                "continual_holdout_summary":{"mAP50":held["metrics"][AP],"minimum_ap50":min(v["map50"] for v in held["per_class"].values())},
                "decision":{"selection":job["selection_gate"],"confirmation":job["confirmation_gate"]},"updated_at":utc()}
        serving_reports=self.root/"reports/continual_learning/phase_04_05"/job["id"]
        for field,role in (("validation_report","real_validation"),("reference_report","regression")):
            report=serving_reports/(role+".json")
            write(report,pair[role]["candidate"])
            config[field]=str(report.relative_to(self.root))
        with file_lock(self.lock) as acquired, self.provider.publication(), (guard() if guard else nullcontext()):
            if not acquired:
                raise BlockingIOError("Another process is publishing the model")
            if self.journal.exists() or read(self.registry,{}).get("sha256")!=before or sha256(self.weights)!=before:
                raise ValueError("Serving model version changed before promotion")
            backup=self._backup(run)
            event["backup"]=backup
            parent=baseline(self.root)
            config["previous_model"]=backup["weights"]
            config["continual_historical_source"]=parent.get("source_data")
            config["continual_training_history"]=parent.get("training_lineage",[])
            write(run/"next.json",config)
            transaction={"backup":backup,"event":event}
            if before_install:
                before_install()
            write(self.journal,transaction)
            try:
                self._install(candidate,run/"next.json")
                on_reload()
                active=self.provider.activate_prepared(handle)
                self._smoke(active,image)
            except Exception:
                self._restore_current_transaction(transaction,reason="promotion_or_smoke_failed")
                self.provider.get()
                raise
            write(self.journal,{**transaction,"committed":True})
            self._event(event)
            self.journal.unlink()
        return event

    def rollback(self, event: dict, image: Path, *, automatic: bool) -> dict:
        backup=event["backup"]
        checkpoint,registry=Path(backup["weights"]),Path(backup["registry"])
        if (not checkpoint.resolve().is_relative_to(self.directory.resolve()) or not registry.resolve().is_relative_to(self.directory.resolve())
                or sha256(registry)!=backup["registry_sha"]):
            raise ValueError("Archived registry failed validation")
        handle=self.provider.prepare_handle(checkpoint,backup["sha"])
        self._smoke(handle,image)
        operation={"id":uuid4().hex,"action":"automatic_rollback" if automatic else "rollback",
                   "job_id":event["job_id"],"time":utc(),"before_sha":event["after_sha"],"restored_sha":backup["sha"]}
        with file_lock(self.lock) as acquired, self.provider.publication():
            if not acquired:
                raise BlockingIOError("Another process is publishing the model")
            advertised=self.advertised_sha()
            if self.journal.exists() or (advertised!=event["after_sha"] and not (automatic and advertised is None)):
                raise ValueError("Serving model changed before rollback")
            if automatic and (advertised is None or not self.weights.is_file() or sha256(self.weights)!=event["after_sha"]):
                transaction={"backup":backup,"event":operation}
                write(self.journal,transaction)
                self._install(checkpoint,registry)
                self._smoke(self.provider.activate_prepared(handle),image)
                write(self.journal,{**transaction,"committed":True})
                self._event(operation)
                self.journal.unlink()
            else:
                previous=self._backup(self.directory/operation["id"])
                transaction={"backup":previous,"event":operation}
                write(self.journal,transaction)
                try:
                    self._install(checkpoint,registry)
                    self._smoke(self.provider.activate_prepared(handle),image)
                except Exception:
                    self._restore_current_transaction(transaction,reason="rollback_change_failed")
                    self.provider.get()
                    raise
                write(self.journal,{**transaction,"committed":True})
                self._event(operation)
                self.journal.unlink()
            self._event(operation)
        return operation
