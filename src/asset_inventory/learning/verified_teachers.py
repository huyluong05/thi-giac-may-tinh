"""Load a locally authorized YOLO teacher only after matching calibration evidence."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re

from asset_inventory.learning.dataset_audit import contained_file
from asset_inventory.learning.dataset_io import sha256 as file_digest
from asset_inventory.learning.passive_samples import calibrated_thresholds

SHA=re.compile(r"[a-f0-9]{64}")


@dataclass(frozen=True)
class Teacher:
    weights: Path
    digest: str
    calibration: str
    thresholds: dict[int,float]


@lru_cache(maxsize=2)
def _weight_digest(path: Path, stamp: tuple[int,int,int]) -> str:
    return file_digest(path)


class TeacherRegistry:
    """Trust an explicit local registry and report, rather than remote model links."""

    def __init__(self, root: Path):
        self.root=root
        self.handle=None
        self.identity=None

    def available(self, main: str) -> list[Teacher]:
        folder=(self.root/"models/teachers").resolve()
        if not folder.is_relative_to(self.root) or not folder.is_dir():
            return []
        try:
            registry=json.loads(contained_file(folder/"registry.json",folder,64*1024))
            entries=registry["teachers"]
            if registry.get("schema")!=1 or not isinstance(entries,list) or len(entries)>5:
                return []
        except (OSError,KeyError,ValueError,TypeError):
            return []
        verified=[]
        for entry in entries:
            try:
                weights=(folder/entry["weights"]).resolve(strict=True)
                expected=entry["sha256"]
                if (not weights.is_relative_to(folder) or weights.suffix!=".pt" or not SHA.fullmatch(expected)
                        or expected==main or entry["framework"]!="ultralytics-yolo"
                        or entry["license"] not in ("INTERNAL-AUTHORIZED","AGPL-3.0-only","Apache-2.0")
                        or not entry["authorization"].strip() or not entry["provenance"].strip()
                        or entry.get("independent_from")!=main):
                    continue
                raw=contained_file(folder/entry["calibration"],folder,2*1024**2)
                evidence=sha256(raw).hexdigest()
                proof=json.loads(raw)
                if (evidence!=entry["calibration_sha256"] or proof.get("model_sha256")!=expected
                        or not SHA.fullmatch(proof.get("split_fingerprint") or "")):
                    continue
                thresholds=calibrated_thresholds(proof)
                if not thresholds:
                    continue
                info=weights.stat()
                if 0<info.st_size<=128*1024**2 and _weight_digest(weights,(info.st_size,info.st_mtime_ns,info.st_ctime_ns))==expected:
                    verified.append(Teacher(weights,expected,evidence,thresholds))
            except (OSError,KeyError,ValueError,TypeError,AttributeError):
                continue
        return verified

    def load(self, teacher: Teacher, provider):
        if self.identity!=teacher.digest:
            self.handle=provider.prepare_handle(teacher.weights,teacher.digest)
            self.identity=teacher.digest
        return self.handle
