"""Save checkpoint headroom with NTFS compression while retaining metadata paths and exact bytes."""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import subprocess
import time

from asset_inventory.config import project_path
from scripts.data.common import sha256
from scripts.data.workflow import read_json, write_json


def allocated_bytes(path: Path) -> int:
    """Read NTFS storage size without opening or changing image or checkpoint content."""
    library = ctypes.WinDLL("kernel32", use_last_error=True)
    query = library.GetCompressedFileSizeW
    query.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
    query.restype = wintypes.DWORD
    high = wintypes.DWORD(0)
    ctypes.set_last_error(0)
    low = query(str(path), ctypes.byref(high))
    if low == 0xFFFFFFFF and ctypes.get_last_error():
        raise ctypes.WinError(ctypes.get_last_error())
    return (high.value << 32) | low


def write_report(report: Path, result: dict) -> None:
    """Retry transient Windows file-watcher locks; propagate persistent failures."""
    for attempt in range(5):
        try:
            write_json(report, result)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.1*(attempt+1))


def compress(report: Path, resume: bool = False) -> dict:
    """Compress generated JSON only; skip the active run and keep a SHA proof for each file."""
    if os.name != "nt":
        raise ValueError("This storage optimization requires Windows NTFS")
    recovered = None
    if report.exists():
        old = read_json(report)
        if not old["complete"]:
            if not resume:
                raise ValueError("Inspect the incomplete metadata compression report before retrying with --resume")
            partial = report.with_suffix(report.suffix+".partial")
            recovered = read_json(partial) if partial.exists() else old
            if recovered["files"][:len(old["files"])] != old["files"]:
                raise ValueError("Incomplete compression journal diverges from its last committed entries")
            old = recovered
        if any(sha256(Path(row["path"])) != row["sha256"] for row in old["files"]):
            raise ValueError("A previously verified metadata file changed")
        if old["complete"]:
            return old
    root = project_path("data/work").resolve(strict=True)
    paths = set(root.glob("*/provenance.json")) | set(root.glob("*/stage.json"))
    paths |= set((root/"standard_v2").glob("*/stage.json"))
    result = recovered or {"files": [], "complete": False, "method": "NTFS lossless file compression",
              "raw_data_modified": False, "runtime_modified": False, "active_training_view_modified": False}
    processed = {row["path"] for row in result["files"]}
    for path in sorted(paths):
        relative = path.relative_to(root)
        if path.is_symlink() or not path.resolve(strict=True).is_relative_to(root):
            raise ValueError("Metadata path is outside generated workspace storage")
        if relative.parts[0] == "sources" or path.stat().st_size < 1024**2:
            continue
        if str(path) in processed:
            continue
        plan_path = project_path("reports/"+relative.parts[0]+"/plan.json")
        if plan_path.exists() and read_json(plan_path)["status"] in {"prepared", "training", "worker_interrupted"}:
            continue
        digest, before = sha256(path), allocated_bytes(path)
        subprocess.run(["compact.exe", "/C", "/I", "/Q", str(path)], check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        after = allocated_bytes(path)
        if sha256(path) != digest:
            raise ValueError("Metadata bytes changed during compression")
        result["files"].append({"path": str(path), "sha256": digest, "bytes_before": before,
                                "bytes_after": after, "recovered_bytes": before-after})
        write_report(report, result)
    result.update(complete=True, recovered_bytes=sum(r["recovered_bytes"] for r in result["files"]))
    if recovered:
        result["journal_recovered_after_transient_windows_lock"] = True
    write_report(report, result)
    print("METADATA_COMPRESSED", len(result["files"]), "files; exact bytes retained; recovered MiB",
          round(result["recovered_bytes"]/2**20, 2), flush=True)
    return result


def main() -> None:
    """Apply reversible file compression to old generated metadata, with no deletions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report", type=Path, default=Path("reports/lvis_rare_full_20261109/metadata_compression.json"))
    args = parser.parse_args()
    compress(project_path(args.report), args.resume)


if __name__ == "__main__":
    main()
