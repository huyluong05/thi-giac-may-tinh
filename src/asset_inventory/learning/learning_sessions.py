"""Store time-limited learning authorization and its usage ledger."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import Field, model_validator

from asset_inventory.learning.continual_policy import AcquisitionSource
from asset_inventory.runtime.json_files import read, write
from asset_inventory.server.api.schemas import Contract

Operation = Literal["discover", "download", "collect", "label", "build", "train", "evaluate", "publish"]
PROFILES = {"ACCELERATED": "fast", "BALANCED": "balanced", "MAXIMUM_QUALITY": "max_quality"}
MIB = 1024**2


class SessionSpec(Contract):
    """Capabilities and maximum usage explicitly authorized by an administrator."""

    profile: Literal["ACCELERATED", "BALANCED", "MAXIMUM_QUALITY"] = "BALANCED"
    minutes: int = Field(ge=1, le=10080)
    gpu_minutes: int = Field(ge=0, le=10080)
    download_mib: int = Field(ge=0, le=2048)
    storage_mib: int = Field(ge=0, le=262144)
    samples_per_source: int = Field(ge=1, le=200)
    max_rounds: int = Field(ge=1, le=14)
    max_experiments: int = Field(ge=0, le=14)
    sources: list[AcquisitionSource] = Field(max_length=7)
    operations: list[Operation] = Field(min_length=1, max_length=8)
    auto_promote: bool = False

    @model_validator(mode="after")
    def coherent(self) -> "SessionSpec":
        ops = set(self.operations)
        if len(ops) != len(self.operations) or len(set(self.sources)) != len(self.sources):
            raise ValueError("Session operations and sources must be unique")
        if self.gpu_minutes > self.minutes or self.max_experiments > self.max_rounds:
            raise ValueError("GPU and experiment budgets must fit inside session limits")
        if ops & {"discover", "download"} and (not self.sources or not self.download_mib):
            raise ValueError("External acquisition needs sources and a transfer budget")
        if "download" in ops and "discover" not in ops:
            raise ValueError("Downloading requires discovery permission")
        if ops & {"download", "build", "train", "evaluate"} and not self.storage_mib:
            raise ValueError("Writing artifacts requires a storage budget")
        if ops & {"train", "evaluate"} and not self.gpu_minutes:
            raise ValueError("GPU operations require a GPU budget")
        if "publish" in ops and "evaluate" not in ops:
            raise ValueError("Publication requires evaluation permission")
        if self.auto_promote and "publish" not in ops:
            raise ValueError("Automatic promotion requires publication permission")
        return self


class LearningSessions:
    """Use atomic writes. All production writers hold the engine command lock."""

    def __init__(self, root: Path):
        self.path = root / "sessions.json"

    def _ledger(self) -> dict:
        return read(self.path, {"current": None, "sessions": {}})

    @staticmethod
    def _effective(row: dict | None, now: datetime) -> dict | None:
        if row and row["state"] in ("ACTIVE", "PAUSED") and now >= datetime.fromisoformat(row["expires_at"]):
            return {**row, "state": "EXPIRED", "stop_reason": "authorization_expired", "ended_at": row["expires_at"]}
        return row

    def current(self, now: datetime | None = None) -> dict | None:
        data = self._ledger()
        return self._effective(data["sessions"].get(data["current"]), now or datetime.now(timezone.utc))

    def start(self, spec: SessionSpec, actor: str, now: datetime) -> dict | None:
        data = self._ledger()
        previous = self._effective(data["sessions"].get(data["current"]), now)
        if previous and previous["state"] in ("ACTIVE", "PAUSED"):
            return None
        if previous:
            data["sessions"][previous["id"]] = previous
        stamp = now.isoformat()
        row = {"id": uuid4().hex, "actor": actor, "authorized_at": stamp, "started_at": stamp,
               "expires_at": (now + timedelta(minutes=spec.minutes)).isoformat(),
               "state": "ACTIVE", "stop_reason": None, "ended_at": None, "spec": spec.model_dump(),
               "reserved_transfer_bytes": 0, "reserved_storage_bytes": 0, "download_attempts": {},
               "events": [{"action": "start", "actor": actor, "at": stamp}]}
        data["current"] = row["id"]
        data["sessions"][row["id"]] = row
        write(self.path, data)
        return row

    def control(self, identifier: str, action: str, actor: str, now: datetime, *, reason: str | None = None) -> dict | None:
        data = self._ledger()
        row = self._effective(data["sessions"].get(data["current"]), now)
        before = {"pause": {"ACTIVE"}, "resume": {"PAUSED"}, "stop": {"ACTIVE", "PAUSED"}}
        if not row or row["id"] != identifier or row["state"] not in before[action]:
            return None
        stamp = now.isoformat()
        row["state"] = {"pause": "PAUSED", "resume": "ACTIVE", "stop": "STOPPED"}[action]
        row["stop_reason"] = reason or {"pause": "paused_by_admin", "resume": None, "stop": "stopped_by_admin"}[action]
        row["ended_at"] = stamp if action == "stop" else None
        row["events"].append({"action": action, "actor": actor, "at": stamp})
        write(self.path, data)
        return row

    def reserve(self, identifier: str, action: str, amount: int = 0, source: str | None = None) -> bool:
        """Debit requested transfer/storage or an image attempt before doing work."""
        data = self._ledger()
        row = self._effective(data["sessions"].get(data["current"]), datetime.now(timezone.utc))
        if not row or row["id"] != identifier or row["state"] != "ACTIVE" or action not in row["spec"]["operations"]:
            return False
        spec = row["spec"]
        if source is not None:
            count = row["download_attempts"].get(source, 0)
            if source not in spec["sources"] or count >= spec["samples_per_source"]:
                return False
            row["download_attempts"][source] = count + 1
        else:
            kind = "transfer" if action == "discover" else "storage"
            limit = spec["download_mib" if kind == "transfer" else "storage_mib"] * MIB
            key = f"reserved_{kind}_bytes"
            if amount < 0 or row[key] + amount > limit:
                return False
            row[key] += amount
        write(self.path, data)
        return True

    def summaries(self, jobs: list[dict]) -> dict:
        now = datetime.now(timezone.utc)
        data = self._ledger()
        rows = []
        for record in reversed(list(data["sessions"].values())[-20:]):
            row = self._effective(record, now)
            rounds = [job for job in jobs if job.get("session_id") == row["id"]]
            remaining = max(0, (datetime.fromisoformat(row["expires_at"])-now).total_seconds())
            rows.append({**row, "seconds_remaining": int(remaining) if row["state"] in ("ACTIVE", "PAUSED") else 0,
                         "gpu_seconds": session_gpu_seconds(rounds, now),
                         "rounds": [{"id": job["id"], "state": job["state"], "stage": job["stage"],
                                     "result": job.get("reason"), "experimental": job.get("experimental", False)} for job in rounds]})
        return {"current": next((row for row in rows if row["id"] == data["current"]), None),
                "history": rows, "server_time": now.isoformat()}


def session_gpu_seconds(jobs: list[dict], now: datetime | None = None) -> float:
    """Count managed GPU attempt wall time across UTC day boundaries."""
    now = now or datetime.now(timezone.utc)
    total = 0.0
    for job in jobs:
        total += sum(max(0.0, (min(now, datetime.fromisoformat(end))-datetime.fromisoformat(start)).total_seconds())
                     for start, end in job.get("gpu_attempts", []))
        attempt = job.get("attempt")
        if attempt and attempt.get("issued_at"):
            total += max(0.0, (now-datetime.fromisoformat(attempt["issued_at"])).total_seconds())
    return total


def job_session_allows(session: dict | None, job: dict, action: str, *, supervised: bool = False) -> bool:
    """Validate a round's bound session and source scope before a job step."""
    if not session or session["state"] != "ACTIVE" or session["id"] != job.get("session_id"):
        return False
    spec = session["spec"]
    return (action in spec["operations"]
            and (action != "publish" or spec["auto_promote"] or supervised)
            and all(item["source"] in spec["sources"] for item in job.get("external_receipts", {}).values()))
