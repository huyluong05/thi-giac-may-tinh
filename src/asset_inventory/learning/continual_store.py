"""Durable filesystem records for continual learning, separate from application SQLite."""

from pathlib import Path
from datetime import datetime, timedelta, timezone
from uuid import uuid4
import re

from asset_inventory.learning.continual_policy import LearningPolicy
from asset_inventory.runtime.json_files import read, utc, write

ROUND_ID = re.compile(r"round_[0-9]{3,9}")

class ContinualStore:
    """The scheduler lock serializes writers. Each worker owns its attempt files."""

    def __init__(self, root: Path):
        self.root=root

    def directory(self, identifier: str) -> Path:
        if not ROUND_ID.fullmatch(identifier):
            raise ValueError("Invalid continual learning round")
        path=self.root/identifier
        if path.is_symlink() or path.resolve().parent!=self.root.resolve():
            raise ValueError("Invalid continual learning directory")
        return path

    def rounds(self, limit: int | None=None) -> list[dict]:
        folders=sorted((path for path in self.root.glob("round_*") if ROUND_ID.fullmatch(path.name)),
                       key=lambda path:int(path.name.split("_")[1]),reverse=True)
        return [job for path in folders[:limit] if (job:=read(self.directory(path.name)/"job.json")) is not None]

    def create(self, job: dict) -> dict:
        identifiers=[int(path.name.split("_")[1]) for path in self.root.glob("round_*") if ROUND_ID.fullmatch(path.name)]
        job={"id":f"round_{max(identifiers,default=0)+1:03d}","created_at":utc(),"events":[],**job}
        self.directory(job["id"]).mkdir(parents=True)
        return self.save(job)

    def save(self, job: dict) -> dict:
        write(self.directory(job["id"])/"job.json",job)
        return job

    def state(self, status: str, reason: str, *, job=None, missing=(), next_action=None) -> dict:
        previous=read(self.root/"state.json",{})
        value={"status":status,"reason":reason,"job_id":job["id"] if job else None,
               "dataset_version":job.get("dataset_version") if job else None,
               "model_version":job.get("evaluation_sha") if job else None,
               "missing":list(missing),"next_action":next_action}
        value["started_at"]=previous.get("started_at",utc()) if all(previous.get(key)==item for key,item in value.items()) else utc()
        if value!=previous:
            write(self.root/"state.json",value)
        if job and (not job["events"] or job["events"][-1]["status"]!=status):
            job["events"].append(value)
            self.save(job)
        return value

    def policy(self) -> LearningPolicy:
        data=read(self.root/"policy.json",{})
        return LearningPolicy.model_validate({key:value for key,value in data.items() if key!="_audit"})

    def policy_history(self) -> list[dict]:
        return read(self.root/"policy.json",{}).get("_audit",[])

    def save_policy(self, policy: LearningPolicy, *, actor: str, action: str) -> None:
        """Commit access settings and their revision together under the command lease."""
        path=self.root/"policy.json"
        previous=read(path,{})
        history=previous.pop("_audit",[])
        current=policy.model_dump()
        old=LearningPolicy.model_validate(previous)
        changed=[key for key,value in current.items() if value!=getattr(old,key)]
        if not changed and history:
            return
        event={"id":uuid4().hex,"at":utc(),"actor_type":"ADMIN","actor":actor,"action":action,
               "revision":history[0]["revision"]+1 if history else 1,"mode":policy.autonomy_mode,
               "previous_mode":old.autonomy_mode,"changed":changed}
        write(path,{**current,"_audit":[event,*history[:199]]})

    def gpu_seconds(self, jobs: list[dict] | None = None, *, now: datetime | None = None) -> float:
        """Count managed GPU-lease time overlapping the current UTC day."""
        now=now or datetime.now(timezone.utc)
        midnight=now.replace(hour=0,minute=0,second=0,microsecond=0)
        total=0.
        for job in self.rounds() if jobs is None else jobs:
            intervals=list(job.get("gpu_attempts",[]))
            if not intervals and job.get("ended_at"):
                seconds=(job.get("training_seconds") or 0)+(job.get("evaluation_seconds") or 0)
                end=datetime.fromisoformat(job["ended_at"])
                intervals.append([(end-timedelta(seconds=seconds)).isoformat(),end.isoformat()])
            if (attempt:=job.get("attempt")) and attempt.get("issued_at"):
                intervals.append([attempt["issued_at"],now.isoformat()])
            for start, end in intervals:
                total+=max(0.,(min(now,datetime.fromisoformat(end))-max(midnight,datetime.fromisoformat(start))).total_seconds())
        return total

    def holdout_overlap(self, members: set[str]) -> bool:
        """Protect previously opened confirmation data from future selection and training."""
        ledger = read(self.root / "holdouts.json", {})
        return not members.isdisjoint(ledger)

    def reserve_holdout(self, job: dict, identities: dict) -> bool:
        """Never reuse an evaluated image or source for another candidate's confirmation."""
        path=self.root/"holdouts.json"
        ledger=read(path,{})
        keys=identities["members"]+["set:"+identities["id"]]
        owner={"job":job["id"],"candidate":job["candidate_sha"]}
        if any(key in ledger and ledger[key]!=owner for key in keys):
            return False
        ledger.update(dict.fromkeys(keys,owner))
        write(path,ledger)
        return True
