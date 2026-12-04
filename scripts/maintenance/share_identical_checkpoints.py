"""Recover space by sharing byte-identical immutable training snapshots on one volume."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import argparse
import os

from asset_inventory.config import project_path
from scripts.data.common import sha256
from scripts.data.workflow import write_json


def share_snapshots(root: Path, report: Path) -> dict:
    """Keep every pathname and byte; atomically replace duplicate snapshots with hard links."""
    root = root.resolve(strict=True)
    groups: dict[str, list[Path]] = defaultdict(list)
    # Only top-level frozen snapshots. Optimizer/best/last files may be rewritten on resume.
    for path in sorted(root.glob("*/*.pt")):
        if path.is_symlink() or not path.resolve(strict=True).is_relative_to(root):
            raise ValueError(f"Snapshot outside the training root: {path}")
        groups[sha256(path)].append(path)
    actions: list[dict] = []
    for digest, paths in groups.items():
        keeper = paths[0]
        for duplicate in paths[1:]:
            if os.path.samefile(keeper, duplicate):
                continue
            if sha256(keeper) != digest or sha256(duplicate) != digest:
                raise ValueError("Snapshot changed during deduplication")
            temporary = duplicate.with_name(duplicate.name + ".hardlink.pending")
            if temporary.exists():
                raise FileExistsError(temporary)
            os.link(keeper, temporary)
            try:
                if sha256(temporary) != digest or sha256(duplicate) != digest:
                    raise ValueError("Snapshot changed before replacement")
                os.replace(temporary, duplicate)
            finally:
                if temporary.exists():
                    temporary.unlink()
            if not os.path.samefile(keeper, duplicate) or sha256(duplicate) != digest:
                raise RuntimeError("Hard-link verification failed")
            actions.append({"path": str(duplicate), "shared_with": str(keeper),
                            "sha256": digest, "bytes_recovered": keeper.stat().st_size})
            write_json(report, {"actions": actions, "complete": False})
    result = {"actions": actions, "complete": True,
              "bytes_recovered": sum(row["bytes_recovered"] for row in actions),
              "original_data_modified": False, "runtime_model_modified": False,
              "caution": "Frozen snapshots share storage. Replace snapshots atomically; do not edit them in place."}
    # Preserve the recovery audit on idempotent reruns.
    if actions or not report.exists():
        write_json(report, result)
    return result


def main() -> None:
    """Deduplicate workspace training artifacts only; never touch raw data or the runtime model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", required=True)
    args = parser.parse_args()
    if args.apply:
        result = share_snapshots(project_path("runs/training"),
                                 project_path("reports/checkpoint_storage_sharing.json"))
        print(f"Verified snapshots shared: {len(result['actions'])}; recovered MiB: {result['bytes_recovered']/2**20:.2f}")


if __name__ == "__main__":
    main()
