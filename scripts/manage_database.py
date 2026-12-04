"""Inspect, import or back up local SQLite results without loading a detection model."""
import argparse
import json
from pathlib import Path
import sqlite3

from asset_inventory.server.config import Settings
from asset_inventory.server.storage import ResultStore


def backup(source: Path, destination: Path) -> None:
    """Use SQLite's live backup API so committed WAL transactions are included."""
    source, destination = source.resolve(strict=True), destination.resolve()
    if destination.exists() or source == destination:
        raise FileExistsError("Choose a new backup file; existing files are preserved")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(source.as_uri() + "?mode=ro", uri=True) as original:
        with sqlite3.connect(destination) as target:
            original.backup(target)
            if target.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Backup integrity verification failed")


def main() -> None:
    """Run an explicit maintenance action against the configured local database."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("info", "import-legacy", "backup"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    store = ResultStore(Settings.from_env())
    if args.action == "backup":
        if args.output is None:
            parser.error("backup requires --output")
        backup(store.database.path, args.output)
        print("Backup verified:", args.output)
    else:
        errors = store.import_legacy()
        print(json.dumps({**store.stats(), "legacy_import_errors": errors}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
