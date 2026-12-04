"""Read and atomically publish JSON files used by the local runtime."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import sleep
from uuid import uuid4


def encode(value) -> bytes:
    return (json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _with_sharing_retry(operation, *args):
    """Allow a short Windows overlap between atomic replacement and open handles."""
    for delay in (.01,.02,.04,.08):
        try:
            return operation(*args)
        except PermissionError:
            if os.name!="nt":
                raise
            sleep(delay)
    return operation(*args)


def read(path: Path, default=None):
    try:
        return json.loads(_with_sharing_retry(path.read_bytes))
    except FileNotFoundError:
        return default


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.parent/("."+uuid4().hex+".tmp")
    try:
        with pending.open("xb") as stream:
            stream.write(encode(value))
            stream.flush()
            os.fsync(stream.fileno())
        _with_sharing_retry(pending.replace,path)
    finally:
        pending.unlink(missing_ok=True)
