"""Serialize dataset publishers and expose a graceful stop at source-bundle boundaries."""
from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
from typing import Callable, Iterator, Any

from asset_inventory.config import project_path
from scripts.data.workflow import write_json


def initialized_storage(config: dict) -> Path:
    """Require a previously initialized, dedicated inventory before any acquisition writes."""
    storage=Path(config["storage_root"]).resolve()
    if storage==Path(storage.anchor) or not (storage / "inventory.sqlite").is_file():
        raise ValueError("Initialize a dedicated dataset pool before acquisition")
    with closing(sqlite3.connect((storage / "inventory.sqlite").as_uri()+"?mode=ro",uri=True)) as database:
        marker=database.execute("SELECT value FROM metadata WHERE key='input_signature'").fetchone()
    if not marker or not marker[0]:
        raise ValueError("Dataset pool has no initialization signature")
    return storage


@contextmanager
def publisher_lock(storage: Path) -> Iterator[None]:
    """Allow one publisher per pool; the OS releases the lock if its process exits."""
    path=storage / "publisher.lock"
    with path.open("a+b") as stream:
        if path.stat().st_size==0:
            stream.write(b"0");stream.flush()
        stream.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("Another dataset publisher is running; request a graceful stop before changing the pool") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(),fcntl.LOCK_UN)


def run_publisher(config: dict, function: Callable[...,Any], *args: Any) -> Any:
    """Resume an explicitly requested acquisition with exclusive publishing access."""
    storage=initialized_storage(config)
    with publisher_lock(storage):
        (storage / "stop_requested").unlink(missing_ok=True)
        state={"pid":os.getpid(),"phase":function.__module__+"."+function.__name__,
               "started_at_utc":datetime.now(timezone.utc).isoformat(),"storage":str(storage),"state":"running"}
        path=project_path("reports/dataset_5000/process.json")
        write_json(path,state)
        print("Dataset phase started",state["phase"],state["started_at_utc"],"PID",state["pid"],flush=True)
        try:
            result=function(config,*args)
        except BaseException as error:
            write_json(path,{**state,"state":"failed","error":str(error)})
            raise
        write_json(path,{**state,"state":"finished","finished_at_utc":datetime.now(timezone.utc).isoformat()})
        return result


def request_stop(config: dict) -> None:
    """Request a stop after the current source bundle; preserve pending work for resume."""
    storage=initialized_storage(config)
    (storage / "stop_requested").write_text("Stop after the current verified bundle.\n",encoding="utf-8")
    print("Graceful stop requested; verified files and pending source photos are preserved.",flush=True)
