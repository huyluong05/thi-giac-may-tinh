"""Discover pinned, explicitly permitted YOLO bundles without modifying source files."""

from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import re

from asset_inventory.config import CLASS_NAMES
from asset_inventory.learning.dataset_audit import FORMAT, MAX_LABEL_BYTES, contained_file, labels
from asset_inventory.learning.dataset_sources import Sample

ROLES = frozenset(("train","real_validation","final_holdout"))
OPEN_LICENSES = frozenset(("CC0-1.0","CC-BY-4.0","CC-BY-3.0","PDDL-1.0","ODC-BY-1.0"))
SHA = re.compile(r"[a-f0-9]{64}")
IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9._-]{0,79}")
ROOT = Path("data/learning_sources")
IMAGE_SUFFIXES = frozenset(FORMAT.values()) | {".jpeg",".tiff"}


@dataclass
class Discovery:
    token: str | None = None
    rows: list[Sample] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    grants: dict[str,str] = field(default_factory=dict)


def _relative(root: Path, value: str) -> Path:
    name=Path(value)
    if name.anchor or ".." in name.parts:
        raise ValueError("source_path_invalid")
    path=(root/name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("source_path_invalid")
    return path


def _name(value: str) -> str:
    if not isinstance(value,str) or not IDENTIFIER.fullmatch(value):
        raise ValueError("source_identity_invalid")
    return value


def _digest(value: str) -> str:
    if not isinstance(value,str) or not SHA.fullmatch(value):
        raise ValueError("source_digest_invalid")
    return value


def _authorization(entry: dict) -> str:
    permit=entry.get("authorization")
    if not isinstance(permit,str) or not 4<=len(permit.strip())<=200:
        raise ValueError("authorization_missing")
    license_id=entry["license"]
    if license_id!="INTERNAL-AUTHORIZED" and license_id not in OPEN_LICENSES:
        raise ValueError("license_not_allowed")
    roles=entry.get("roles")
    if not isinstance(roles,list) or not roles or not set(roles)<=ROLES:
        raise ValueError("roles_not_authorized")
    if set(roles)-{"train"} and (entry.get("kind")!="field" or not _name(entry.get("evaluation_domain"))):
        raise ValueError("benchmark_domain_unverified")
    if entry.get("kind") not in ("field","public","internal"):
        raise ValueError("source_kind_invalid")
    return license_id


def _bundle(base: Path, entry: dict) -> tuple[Path,bytes,str]:
    _authorization(entry)
    path=_relative(base,entry["manifest"])
    if path.parent.parent!=base or path.parent.name!=_name(entry["id"]):
        raise ValueError("bundle_path_invalid")
    source=contained_file(path,path.parent,8*1024**2)
    if sha256(source).hexdigest()!=_digest(entry["manifest_sha256"]):
        raise ValueError("manifest_checksum_mismatch")
    grant=sha256(json.dumps(entry,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    return path,source,grant


def grants_current(root: Path, grants: dict[str,str]) -> bool:
    """Recheck registry grants and manifests before work or publication, without decoding labels."""
    base=(root/ROOT).resolve()
    try:
        if not base.is_relative_to(root.resolve()):
            return False
        data=json.loads(contained_file(base/"catalog.json",base,256*1024))
        entries=data["sources"]
        if data["schema"]!=1 or not isinstance(entries,list) or len(entries)>20:
            return False
        by_name={_name(entry["id"]):entry for entry in entries}
        return len(by_name)==len(entries) and all(_bundle(base,by_name[key])[2]==value for key,value in grants.items())
    except (ValueError,TypeError,KeyError,OSError,AttributeError):
        return False


def _sample(entry: dict, row: dict, folder: Path, bundle: str, grant: str) -> Sample:
    role=row["split"]
    if role not in entry["roles"] or row.get("label_provenance")!="trusted_ground_truth":
        raise ValueError("sample_not_authorized")
    image,label=(_relative(folder,row[key]) for key in ("image","label"))
    if image.suffix.lower() not in IMAGE_SUFFIXES or label.suffix.lower()!=".txt":
        raise ValueError("source_format_invalid")
    image_sha,label_sha=(_digest(row[key]) for key in ("image_sha256","label_sha256"))
    raw=contained_file(label,folder,MAX_LABEL_BYTES)
    if sha256(raw).hexdigest()!=label_sha:
        raise ValueError("label_checksum_mismatch")
    boxes=labels(raw)
    negative=row.get("negative")
    if (not boxes and (role!="train" or negative not in ("background","hard_negative"))) or (boxes and negative):
        raise ValueError("negative_unverified")
    namespace=_name(entry["source_namespace"])
    group=_name(row["source_group"])
    links=("registered:"+namespace+":"+group,)
    asset=row.get("physical_asset_id")
    if asset:
        asset=_name(asset)
        links+=("physical-asset:"+asset,)
    identifier="trusted:"+bundle+":"+sha256((image_sha+label_sha+role+group).encode()).hexdigest()[:24]
    return Sample(identifier,role,"trusted",image,label,image_sha,label_sha,boxes,links,image.suffix.lower(),
                  (True,)*len(CLASS_NAMES),revision=1,negative=negative,physical_asset=asset,
                  trusted_bundle=bundle,trusted_grant=grant,trusted_license=entry["license"],
                  evaluation_domain=entry.get("evaluation_domain"))


def discover(root: Path) -> Discovery:
    """Read only the authorized catalog; even a public benchmark needs domain evidence."""
    result=Discovery()
    base=(root/ROOT).resolve()
    catalog=base/"catalog.json"
    if not catalog.is_file():
        return result
    try:
        if not base.is_relative_to(root.resolve()):
            raise ValueError("catalog_outside_workspace")
        raw=contained_file(catalog,base,256*1024)
        result.token=sha256(raw).hexdigest()
        config=json.loads(raw)
        entries=config["sources"]
        if config.get("schema")!=1 or not isinstance(entries,list) or len(entries)>20:
            raise ValueError("catalog_schema_invalid")
        names=[_name(entry["id"]) for entry in entries]
        if len(names)!=len(set(names)):
            raise ValueError("duplicate_source_identity")
    except (ValueError,TypeError,KeyError,OSError,AttributeError):
        result.sources.append({"id":"catalog","status":"rejected","reason":"catalog_invalid","images":0})
        return result
    remaining=6000
    for entry in entries:
        identifier=entry["id"]
        try:
            path,source,grant=_bundle(base,entry)
            data=json.loads(source)
            if data.get("schema")!=1 or data["classes"]!=list(CLASS_NAMES.values()):
                raise ValueError("class_mapping_invalid")
            records=data["records"]
            if not isinstance(records,list) or len(records)>remaining:
                raise ValueError("source_budget_exceeded")
            rows,skipped,seen=[],0,set()
            for record in records:
                try:
                    sample=_sample(entry,record,path.parent,identifier,grant)
                    if sample.id in seen:
                        raise ValueError("sample_duplicate")
                    seen.add(sample.id)
                    rows.append(sample)
                except (KeyError,OSError,TypeError,ValueError,AttributeError):
                    skipped+=1
            remaining-=len(records)
            result.rows.extend(rows)
            if rows:
                result.grants[identifier]=grant
            result.sources.append({"id":identifier,"status":"available" if rows else "empty",
                                   "license":entry["license"],"images":len(rows),"quarantined":skipped})
        except (ValueError,TypeError,KeyError,OSError,AttributeError) as error:
            reason=str(error)
            result.sources.append({"id":identifier,"status":"rejected",
                                   "reason":reason if re.fullmatch(r"[a-z_]+",reason) else "bundle_invalid","images":0})
    # Include the accepted rows so an atomically mounted/removed bundle invalidates old builds.
    result.token=sha256(json.dumps([result.token,sorted(row.id for row in result.rows),
                                     sorted(result.grants.items())]).encode()).hexdigest()
    return result
