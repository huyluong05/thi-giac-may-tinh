"""Acquire verified public images into a bounded, resumable train-only learning pool."""

from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
import logging
from pathlib import Path
import re
import shutil

from PIL import Image, ImageOps

from asset_inventory.config import CLASS_NAMES
from asset_inventory.learning.continual_store import read, write
from asset_inventory.learning.dataset_audit import MAX_IMAGE_BYTES, contained_file, labels
from asset_inventory.learning.dataset_sources import Sample
from asset_inventory.learning.knowledge_adapters import LICENSES, QUERY_TERMS, Candidate, adapters, license_id
from asset_inventory.learning.knowledge_transport import MIB, PublicTransport, TransportError
from asset_inventory.learning.passive_samples import VALIDATION_CONFIG, choose_peer, verify_teacher_pair
from asset_inventory.learning.verified_teachers import TeacherRegistry
from asset_inventory.runtime.file_lock import file_lock
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.services.camera_quality import CameraImage, hash_distance, image_quality

logger=logging.getLogger(__name__)
SOURCE_INFO={
    "wikimedia":("Wikimedia Commons","https://commons.wikimedia.org/","PUBLIC_UNLABELED_IMAGE"),
    "openverse":("Openverse","https://api.openverse.org/v1/","PUBLIC_UNLABELED_IMAGE"),
    "openimages-v7":("Open Images V7","https://storage.googleapis.com/openimages/web/download_v7.html","PUBLIC_ANNOTATED_DATASET"),
    "coco":("COCO","https://cocodataset.org/","PUBLIC_ANNOTATED_DATASET"),
    "lvis":("LVIS","https://www.lvisdataset.org/","PUBLIC_ANNOTATED_DATASET"),
    "objects365":("Objects365","https://www.objects365.org/download.html","PUBLIC_ANNOTATED_DATASET"),
    "dataset-discovery":("Hugging Face Datasets","https://huggingface.co/datasets","DATASET_DISCOVERY"),
    "kaggle":("Kaggle","https://www.kaggle.com/datasets","DATASET_DISCOVERY"),
    "roboflow":("Roboflow Universe","https://universe.roboflow.com/","DATASET_DISCOVERY"),
    "sun-rgbd":("SUN RGB-D","https://rgbd.cs.princeton.edu/","DATASET_DISCOVERY"),
    "ade20k":("ADE20K","https://ade20k.csail.mit.edu/terms/","DATASET_DISCOVERY"),
    "visual-genome":("Visual Genome","https://visualgenome.org/api/v0","DATASET_DISCOVERY"),
}
DEFAULT_SOURCES=("wikimedia","openverse","openimages-v7","coco","lvis","objects365","dataset-discovery")
ID=re.compile(r"[a-f0-9]{32}")
HASH=re.compile(r"[a-f0-9]{64}")
MAX_DOWNLOAD=4*MIB
MAX_STORAGE=384*MIB
MAX_ITEMS=400


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def normalize(data: bytes, candidate: Candidate) -> tuple[bytes,int,int,str,float]:
    """Decode an image with bounds and remove unneeded metadata."""
    with Image.open(BytesIO(data)) as original:
        width,height=original.size
        if (original.format not in ("JPEG","PNG","WEBP") or getattr(original,"is_animated",False)
                or min(width,height)<256 or width*height>12_000_000):
            raise ValueError("invalid_image_geometry")
        orientation=original.getexif().get(274,1)
        if candidate.label and (orientation!=1 or candidate.geometry not in (None,original.size)):
            raise ValueError("annotation_image_geometry_mismatch")
        image=ImageOps.exif_transpose(original).convert("RGB")
        image.thumbnail((1280,1280))
        result=BytesIO()
        image.save(result,format="JPEG",quality=90)
        normalized=result.getvalue()
    check,perceptual,problem=image_quality(CameraImage(normalized,image,"image/jpeg",digest(normalized)),VALIDATION_CONFIG)
    if problem or check.brightness>225:
        raise ValueError(problem or "overexposed")
    return normalized,image.width,image.height,perceptual,check.brightness


class KnowledgePool:
    """Persist attribution, download decisions, and label state beside normalized samples."""

    def __init__(self, root: Path, *, factory=None, transport=PublicTransport):
        self.root=root.resolve()
        self.folder=self.root/"data/knowledge_pool"
        self.source_adapters=factory if factory is not None else adapters(self.root)
        self.transport=transport
        self.teachers=TeacherRegistry(self.root)

    def _record(self, identifier: str) -> dict | None:
        if not ID.fullmatch(identifier):
            return None
        try:
            record_path=self.folder/"assets"/(identifier+".json")
            record=json.loads(contained_file(record_path,self.folder,256*1024))
            if (record and record.get("id")==identifier and record.get("source") in self.source_adapters
                    and record.get("license") in LICENSES and license_id(record["license_url"])==record["license"]
                    and record.get("creator") and re.fullmatch(r"[a-z0-9-]+:[a-zA-Z0-9_-]+",record["identity"])
                    and HASH.fullmatch(record["image_sha256"]) and HASH.fullmatch(record["original_sha256"])):
                return record
        except (OSError,KeyError,TypeError,ValueError):
            pass
        return None

    def records(self) -> list[dict]:
        return [row for file in sorted((self.folder/"assets").glob("*.json"))[:MAX_ITEMS]
                if (row:=self._record(file.stem)) is not None]

    def _save(self, candidate: Candidate, data: bytes, asset: str, known: list[dict], *, save_guard=None) -> dict:
        raw_sha=digest(data)
        image,width,height,perceptual,brightness=normalize(data,candidate)
        current={
            "id":digest(candidate.identity.encode())[:32],"source":candidate.source,"source_id":candidate.source_id,
            "identity":candidate.identity,"version":candidate.version,"target":asset,"title":candidate.title,
            "landing":candidate.landing,"download":candidate.download,"license":candidate.license,
            "license_url":candidate.license_url,"creator":candidate.creator,"original_sha256":raw_sha,
            "image_sha256":digest(image),"bytes":len(image),"original_bytes":len(data),
            "width":width,"height":height,"perceptual":perceptual,"brightness":brightness,
            "acquired_at":utc_now().isoformat(),"state":"WAITING_FOR_CALIBRATION",
        }
        if any(row["original_sha256"]==raw_sha or row["image_sha256"]==current["image_sha256"] for row in known):
            raise ValueError("exact_duplicate")
        if any(abs(width*row["height"]/(height*row["width"])-1)<=.1 and abs(brightness-row["brightness"])<=24
               and hash_distance(perceptual,row["perceptual"])<=4 for row in known):
            raise ValueError("near_duplicate")
        if candidate.label:
            if not labels(candidate.label) or not candidate.annotation_license:
                raise ValueError("annotation_unverified")
            current.update(state="SOURCE_ANNOTATED_LABEL",label=candidate.label.decode("utf-8"),
                           label_sha256=digest(candidate.label),annotation_license=candidate.annotation_license)
        picture=self.folder/"assets"/(current["id"]+".jpg")
        with (save_guard(len(image)+len(json.dumps(current,ensure_ascii=False).encode())+4096)
              if save_guard else nullcontext()):
            with picture.with_suffix(".tmp").open("wb") as stream:
                stream.write(image)
            picture.with_suffix(".tmp").replace(picture)
            write(picture.with_suffix(".json"),current)
        return current

    def collect(self, *, sources: list[str], targets: list[str], max_items: int=8,
                budget_mib: int=24, force: bool=False, can_continue=lambda:True, can_download=lambda:True,
                min_free_mib: int=1024, cache_mib: int=384, per_source: int | None=None,
                reserve_transfer=None, reserve_image=None, save_guard=None) -> dict:
        """Run one bounded acquisition pass, keeping independent cooldowns per source."""
        if self.folder.is_symlink() or not self.folder.resolve().is_relative_to(self.root):
            raise ValueError("invalid_knowledge_root")
        available={name:self.source_adapters[name] for name in sources if name in self.source_adapters}
        picks=list(dict.fromkeys(name for name in targets if name in CLASS_NAMES.values()))
        if not picks or not available or max_items<=0 or budget_mib<=0 or not can_continue():
            return self.status()
        if shutil.disk_usage(self.root).free<min_free_mib*MIB:
            return self.status(reason="low_disk_space")
        with file_lock(self.folder/"acquire.lock") as owned:
            if owned:
                self._collect(available,picks,min(max_items,20),min(budget_mib,128)*MIB,force,can_continue,
                              can_download,min_free_mib*MIB,cache_mib*MIB,per_source or max(1,max_items//2),
                              reserve_transfer,reserve_image,save_guard)
        return self.status()

    def _collect(self, available, picks, max_items, byte_limit, force, can_continue,
                 can_download, minimum_free, cache_limit, per_source, reserve_transfer, reserve_image, save_guard):
        folder=self.folder
        for child in ("assets","partial"):
            directory=folder/child
            if directory.is_symlink() or not directory.resolve().is_relative_to(folder):
                raise ValueError("invalid_knowledge_subdirectory")
            directory.mkdir(exist_ok=True)
        state_path=folder/"status.json"
        state=read(state_path,{})
        now=utc_now()
        day=now.date().isoformat()
        ledger=state.setdefault("budget",{})
        if ledger.get("day")!=day:
            ledger.update(day=day,reserved_bytes=0)
        used=0
        events=state.setdefault("events",[])
        activity=state.setdefault("sources",{})
        known=self.records()
        stored=sum(row["bytes"] for row in known)
        retained={row["identity"] for row in known}
        imported=0

        def reserve(amount):
            nonlocal used
            if not can_continue():
                raise TransportError("learning_paused")
            if shutil.disk_usage(self.root).free<minimum_free+amount:
                raise TransportError("low_disk_space")
            if used+amount>byte_limit or ledger["reserved_bytes"]+amount>byte_limit*2:
                raise TransportError("download_budget_exhausted")
            if reserve_transfer:
                reserve_transfer(amount)
            used+=amount
            ledger["reserved_bytes"]+=amount
            write(state_path,state)

        ordered=sorted(available,key=lambda name:(activity.get(name,{}).get("last_checked",""),
                        -activity.get(name,{}).get("accepted",0)/max(1,activity.get(name,{}).get("downloaded",0))))
        transport=self.transport(reserve)
        for index,name in enumerate(ordered):
            if not can_continue():
                break
            row=activity.setdefault(name,{})
            retry=row.get("next_check")
            if retry and now<datetime.fromisoformat(retry) and (not force or row.get("reason")=="rate_limited"):
                continue
            sequence=row.get("checks",0)
            asset=picks[(index+sequence)%len(picks)]
            query=QUERY_TERMS[asset][sequence//max(len(picks),1)%len(QUERY_TERMS[asset])]
            event={"source":name,"class":asset,"query":query,"at":now.isoformat(),
                   "found":0,"downloaded":0,"downloaded_bytes":0,"accepted":0,"filtered":{}}
            rejected=Counter()
            next_check=now+timedelta(hours=6)
            try:
                result=available[name].search(asset,query,8,transport)
                event.update(found=result.found,metadata=result.metadata,reason=result.reason,
                             status="discovered" if result.found else "checked")
                rejected["unlicensed_or_unverified_metadata"]=max(0,min(result.found,8)-len(result.candidates))
                for candidate in result.candidates[:8]:
                    if not can_download():
                        event["reason"]="external_download_disabled"
                        break
                    if (imported>=max_items or event["accepted"]>=per_source
                            or len(known)>=MAX_ITEMS or stored+MAX_DOWNLOAD>cache_limit):
                        break
                    if candidate.identity in retained:
                        rejected["source_duplicate"]+=1
                        continue
                    if candidate.size and not 0<candidate.size<=MAX_DOWNLOAD:
                        rejected["image_over_budget"]+=1
                        continue
                    content=None
                    try:
                        if reserve_image:
                            reserve_image(name)
                        key=digest(candidate.download.encode())[:32]
                        content=transport.image(candidate.download,candidate.hosts,folder/"partial"/(key+".part"),MAX_DOWNLOAD)
                        event["downloaded"]+=1
                        event["downloaded_bytes"]+=len(content)
                        if not can_continue() or not can_download():
                            raise TransportError("learning_paused")
                        record=self._save(candidate,content,asset,known,save_guard=save_guard)
                        event["accepted"]+=1
                        retained.add(candidate.identity)
                        known.append(record)
                        imported+=1
                        stored+=record["bytes"]
                    except TransportError as error:
                        rejected[str(error)]+=1
                        if str(error) in ("rate_limited","download_budget_exhausted","learning_paused","network_unavailable",
                                          "session_acquisition_budget_or_permission"):
                            raise
                    except (OSError,ValueError,Image.DecompressionBombError) as error:
                        message=str(error)
                        rejected[message if re.fullmatch(r"[a-z_]+",message) else "image_invalid"]+=1
                if event["accepted"]:
                    event.update(status="ingested",reason=None)
            except TransportError as error:
                event.update(status="waiting",reason=str(error))
                if error.retry_at:
                    next_check=max(next_check,datetime.fromisoformat(error.retry_at))
            except (OSError,KeyError,ValueError,TypeError) as error:
                logger.info("Source %s metadata failed validation: %s",name,type(error).__name__)
                event.update(status="waiting",reason="source_metadata_invalid")
            event["filtered"]={code:count for code,count in rejected.items() if count}
            row.update(status=event["status"],reason=event.get("reason"),last_checked=event["at"],
                       checks=sequence+1,next_check=next_check.isoformat(),metadata=event.get("metadata"))
            for key in ("found","downloaded","downloaded_bytes","accepted"):
                row[key]=row.get(key,0)+event[key]
            row["filtered"]=dict(Counter(row.get("filtered",{}))+rejected)
            if event["accepted"]:
                row["last_import"]=event["at"]
            events.insert(0,event)
            del events[40:]
            write(state_path,state)
        expire=now.timestamp()-2*86400
        for file in (folder/"partial").glob("*"):
            if re.fullmatch(r"[a-f0-9]{32}\.(part|etag)",file.name) and file.stat().st_mtime<expire:
                file.unlink(missing_ok=True)

    def sample(self, identifier: str, baseline: str, sources: list[str]) -> Sample | None:
        row=self._record(identifier)
        if not row or row["source"] not in sources:
            return None
        provenance=row["state"]
        if provenance=="EXTERNAL_PSEUDO_LABEL":
            if row.get("teacher")!=baseline or (row.get("secondary_teacher"),row.get("secondary_calibration")) not in {
                    (teacher.digest,teacher.calibration) for teacher in self.teachers.available(baseline)}:
                return None
        if provenance not in ("SOURCE_ANNOTATED_LABEL","EXTERNAL_PSEUDO_LABEL"):
            return None
        raw=row.get("label","").encode()
        if digest(raw)!=row.get("label_sha256"):
            return None
        image=self.folder/"assets"/(identifier+".jpg")
        if not image.is_file() or not image.resolve().is_relative_to(self.folder):
            return None
        class_boxes=labels(raw)
        evidence={key:row[key] for key in ("source","source_id","identity","version","landing","download","license","license_url",
                                          "creator","original_sha256","image_sha256","label_sha256","state")}
        evidence.update(annotation_license=row.get("annotation_license"),teacher=row.get("teacher"),calibration=row.get("calibration"),
                        secondary_teacher=row.get("secondary_teacher"),secondary_calibration=row.get("secondary_calibration"))
        return Sample("external:"+identifier,"train","external",image,None,row["image_sha256"],row["label_sha256"],
                      class_boxes,("identity:"+row["identity"],"download:"+row["download"]),".jpg",
                      (False,)*len(CLASS_NAMES),revision=1,external_evidence=evidence)

    def load(self, row: Sample) -> tuple[bytes,bytes]:
        record=self._record(row.id.removeprefix("external:"))
        if not record or not row.image:
            raise ValueError("external_source_unavailable")
        return contained_file(row.image,self.folder.resolve(),MAX_IMAGE_BYTES),record["label"].encode()

    def selected(self, baseline: str, sources: list[str], priorities: list[str], limit: int=60, *, exclude=()) -> list[str]:
        ranks={name:index for index,name in enumerate(priorities)}
        rows=sorted(self.records(),key=lambda row:(row["state"]!="SOURCE_ANNOTATED_LABEL",
                    ranks.get(row["target"],10),row["source"],row["id"]))
        count=Counter()
        chosen=[]
        for row in rows:
            if row["id"] in exclude or count[row["source"]]>=20 or not self.sample(row["id"],baseline,sources):
                continue
            chosen.append(row["id"])
            count[row["source"]]+=1
            if len(chosen)>=limit:
                break
        return chosen

    def authorized(self, evidence: dict[str,dict], baseline: str, sources: list[str]) -> bool:
        try:
            return all((sample:=self.sample(identifier,baseline,sources)) is not None and sample.external_evidence==expected
                       for identifier, expected in evidence.items())
        except (OSError,KeyError,TypeError,ValueError):
            return False

    def evidence(self, identifiers: list[str], baseline: str, sources: list[str]) -> dict[str,dict]:
        return {identifier:sample.external_evidence for identifier in identifiers
                if (sample:=self.sample(identifier,baseline,sources)) and sample.external_evidence}

    def label_one(self, inference, calibration, sources: list[str], *, can_continue=lambda:True) -> bool:
        """Use calibrated serving predictions and cross-view agreement only in idle CPU slots."""
        if inference.settings.device!="cpu" or not can_continue():
            return False
        baseline=inference.provider.info().model_id
        thresholds,proof=calibration(baseline)
        if not thresholds or not proof:
            return False
        teacher=choose_peer(self.teachers,baseline,thresholds)
        if not teacher:
            return False
        with file_lock(self.folder/"acquire.lock") as owned:
            if not owned:
                return False
            rows=[row for row in self.records() if row["source"] in sources and
                  row["state"] in ("WAITING_FOR_CALIBRATION","EXTERNAL_PSEUDO_LABEL","QUARANTINED") and
                  (row.get("teacher"),row.get("calibration"),row.get("secondary_teacher"),row.get("secondary_calibration"))
                  !=(baseline,proof,teacher.digest,teacher.calibration)]
            if not rows:
                return False
            row=rows[0]
            picture=self.folder/"assets"/(row["id"]+".jpg")
            try:
                import numpy as np

                with Image.open(picture) as image:
                    pixels=np.asarray(image.convert("RGB"))[:,:,::-1].copy()
                with inference.camera_slot():
                    reason,raw=verify_teacher_pair(inference,self.teachers,baseline,teacher,pixels,thresholds)
                if raw and row["target"] not in {CLASS_NAMES[box[0]] for box in labels(raw)}:
                    reason,raw="search_target_unconfirmed",None
            except ApiError:
                return False
            except (OSError,ValueError,TypeError,KeyError,RuntimeError):
                reason,raw="invalid_prediction",None
            if not can_continue():
                return False
            row.update(teacher=baseline,calibration=proof,label=raw.decode() if raw else "",
                       secondary_teacher=teacher.digest,secondary_calibration=teacher.calibration,
                       label_sha256=digest(raw) if raw else None,reason=reason,
                       state="EXTERNAL_PSEUDO_LABEL" if raw else "QUARANTINED")
            write(picture.with_suffix(".json"),row)
            return True

    def status(self, reason=None) -> dict:
        state=read(self.folder/"status.json",{})
        catalog=state.get("sources",{})
        records=self.records()
        rows=[]
        for name,(label,url,kind) in SOURCE_INFO.items():
            source_rows=[row for row in records if row["source"]==name]
            activity=catalog.get(name,{})
            default="authorization_required" if name not in self.source_adapters else "not_checked"
            rows.append({**activity,"id":name,"name":label,"official_url":url,"type":kind,
                         "status":activity.get("status",default),"pool":len(source_rows),
                         "licenses":dict(Counter(row["license"] for row in source_rows)),
                         "label_states":dict(Counter(row["state"] for row in source_rows)),
                         "storage_bytes":sum(row["bytes"] for row in source_rows)})
        return {"sources":rows,"events":state.get("events",[]),"budget":state.get("budget",{}),"reason":reason}
