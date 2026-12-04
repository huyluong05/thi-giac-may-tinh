"""Opt-in image reservoir and conservative, train-only pseudo-label verification."""

from collections import Counter
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite, sqrt
from sqlite3 import Error as SQLiteError
from threading import Lock
from time import time, time_ns
from uuid import uuid4
import logging

from PIL import Image, ImageOps

from asset_inventory.config import CLASS_NAMES
from asset_inventory.server.api.camera_schemas import CollectionConfig
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.services.camera_quality import CameraImage, hash_distance, image_quality, score_sample

logger = logging.getLogger(__name__)
DAY = 86400
RETENTION = 30 * DAY
MAX_BYTES = 1024**2
MAX_SAMPLES = 500
VALIDATION_CONFIG = CollectionConfig(blur_floor=30, brightness_floor=25)
ELIGIBLE = "AUTO_ACCEPTED_PSEUDO_LABEL"
QUARANTINE = "QUARANTINED_SAMPLE"


def calibrated_thresholds(calibration: dict) -> dict[int, float]:
    """Admit thresholds with precision support and a 95% Wilson lower bound."""
    if calibration.get("scope") != "real_validation_diagnostic_ap50_matches":
        return {}
    result = {}
    for cid, name in CLASS_NAMES.items():
        row = calibration.get("classes", {}).get(name, {})
        if row.get("groups", 0) < 3:
            continue
        for measurement in row.get("precision_recall_f1_curve", []):
            n, p, threshold = (measurement[k] for k in ("detections", "precision", "confidence"))
            if not n >= 30 or not 0 <= p <= 1 or not .65 <= threshold <= .95:
                continue
            z2 = 1.96**2
            lower = (p + z2/(2*n) - 1.96*sqrt((p*(1-p)+z2/(4*n))/n))/(1+z2/n)
            if lower >= .85:
                result[cid] = min(result.get(cid, 1.), threshold)
    return result


def _boxes(predictions: list[dict], width: int, height: int, mirrored: bool) -> list:
    rows = []
    for item in predictions:
        cid, conf, bbox = item["class_id"], item["confidence"], item["bbox"]
        x1, y1, x2, y2 = (bbox[key] for key in ("x1", "y1", "x2", "y2"))
        if (cid not in CLASS_NAMES or not all(isfinite(v) for v in (x1,y1,x2,y2,conf))
                or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height and 0 <= conf <= 1)):
            raise ValueError("invalid_box")
        if mirrored:
            x1, x2 = width-x2, width-x1
        rows.append((cid, conf, (x1,y1,x2,y2)))
    return rows


def _iou(left: tuple, right: tuple) -> float:
    x1,y1,x2,y2 = left
    a1,b1,a2,b2 = right
    overlap = max(0,min(x2,a2)-max(x1,a1))*max(0,min(y2,b2)-max(y1,b1))
    return overlap / ((x2-x1)*(y2-y1)+(a2-a1)*(b2-b1)-overlap)


def verify_views(original: list[dict], mirror: list[dict], width: int, height: int,
                 thresholds: dict[int, float], *, other_thresholds: dict[int,float] | None=None) -> tuple[str, bytes | None]:
    """Require every box to agree. Never turn a detector miss into a train negative."""
    left, right = _boxes(original,width,height,False), _boxes(mirror,width,height,True)
    if not left and not right:
        return "unconfirmed_background", None
    if len(left)!=len(right):
        return "possible_missed_object", None
    matched = []
    other_thresholds=thresholds if other_thresholds is None else other_thresholds
    for cid,confidence,box in sorted(left,key=lambda row:-row[1]):
        if cid not in thresholds or cid not in other_thresholds:
            return "independent_calibration_missing", None
        candidates=[(overlap,index) for index,(other,score,target) in enumerate(right)
                    if other==cid and confidence>=thresholds[cid] and score>=other_thresholds[cid]
                    and (overlap:=_iou(box,target))>=.7]
        if not candidates:
            return "prediction_disagreement", None
        _,index=max(candidates)
        right.pop(index)
        x1,y1,x2,y2=box
        if min(x2-x1,y2-y1)<12:
            return "box_too_small_for_pseudo_label", None
        values=((x1+x2)/(2*width),(y1+y2)/(2*height),(x2-x1)/width,(y2-y1)/height)
        matched.append(f"{cid} " + " ".join(f"{value:.8f}" for value in values))
    return "matched_calibrated_views", ("\n".join(matched)+"\n").encode()


def choose_peer(registry, baseline, thresholds):
    """Select a checksum-bound peer with overlapping independently calibrated classes."""
    return min((peer for peer in registry.available(baseline) if peer.thresholds.keys() & thresholds.keys()),
               key=lambda peer:(-len(peer.thresholds.keys() & thresholds.keys()),peer.digest),default=None)


def verify_teacher_pair(inference, registry, baseline, peer, pixels, thresholds):
    """Require agreement both across views and across two different checkpoints."""
    import numpy as np

    handle=inference.provider.get()
    if handle.info.model_id!=baseline:
        raise ApiError(409,"label_baseline_changed","Model phục vụ đã đổi trước khi xác minh ảnh.")
    height,width=pixels.shape[:2]
    args={"conf":.25,"imgsz":inference.settings.image_size,"retain_raw":False}
    flipped=np.ascontiguousarray(pixels[:,::-1])
    original=handle.detector.detect(pixels,**args)["detections"]
    mirror=handle.detector.detect(flipped,detail=True,**args)["detections"]
    reason,label=verify_views(original,mirror,width,height,thresholds)
    if not label:
        return reason,None
    alternate=registry.load(peer,inference.provider).detector.detect(flipped,**args)["detections"]
    reason,label=verify_views(original,alternate,width,height,thresholds,other_thresholds=peer.thresholds)
    return ("matched_independent_teacher" if label else reason),label


class PassiveSamples:
    """Persist permissions, selected image bytes, and decisions in inventory SQLite."""

    def __init__(self, inference):
        self.inference=inference
        self.db=inference.store.database
        self.wake=lambda:None
        self.can_collect=lambda _source:True
        self.daily_limit=lambda:20
        self.can_label=lambda:True
        self.calibration=lambda _digest: ({},None)
        self.peers=None
        self.consent_lock=Lock()

    def initialize(self) -> None:
        with self.db.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS learning_consent (
                    owner TEXT PRIMARY KEY, enabled INTEGER NOT NULL, updated INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS passive_samples (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL, source TEXT NOT NULL, source_ref TEXT NOT NULL,
                    image_sha TEXT NOT NULL UNIQUE, perceptual TEXT NOT NULL, width INTEGER NOT NULL,
                    height INTEGER NOT NULL, brightness REAL NOT NULL, selected INTEGER NOT NULL,
                    observation_model TEXT NOT NULL, teacher TEXT, evidence TEXT, image BLOB, label BLOB,
                    state TEXT NOT NULL, reason TEXT NOT NULL, decided INTEGER);
                CREATE INDEX IF NOT EXISTS passive_samples_owner ON passive_samples(owner,selected);
                CREATE INDEX IF NOT EXISTS passive_samples_state ON passive_samples(state,selected);
                CREATE TABLE IF NOT EXISTS passive_outcomes (reason TEXT PRIMARY KEY, total INTEGER NOT NULL);
            """)
            db.execute("BEGIN IMMEDIATE")
            columns={row["name"] for row in db.execute("PRAGMA table_info(passive_samples)")}
            if "priority" not in columns:
                db.execute("ALTER TABLE passive_samples ADD COLUMN priority REAL NOT NULL DEFAULT 0")
            if "signals" not in columns:
                db.execute("ALTER TABLE passive_samples ADD COLUMN signals TEXT NOT NULL DEFAULT '[]'")
            if "peer" not in columns:
                db.execute("ALTER TABLE passive_samples ADD COLUMN peer TEXT")
            if "peer_evidence" not in columns:
                db.execute("ALTER TABLE passive_samples ADD COLUMN peer_evidence TEXT")
                db.execute("""UPDATE passive_samples SET state=?,reason='independent_teacher_missing'
                              WHERE state=? AND peer IS NULL""",(QUARANTINE,ELIGIBLE))

    @staticmethod
    def _enabled(db, owner: str) -> bool:
        row=db.execute("SELECT enabled FROM learning_consent WHERE owner=?",(owner,)).fetchone()
        return bool(row and row[0])

    @staticmethod
    def _version(db, owner: str) -> int | None:
        row=db.execute("SELECT updated FROM learning_consent WHERE owner=? AND enabled=1",(owner,)).fetchone()
        return row[0] if row else None

    def consent_version(self, owner: str) -> int | None:
        try:
            with self.db.connection() as db:
                return self._version(db,owner)
        except (OSError,SQLiteError):
            logger.debug("Could not verify consent before background intake",exc_info=True)
            return None

    def consent(self, owner: str, enabled: bool | None = None) -> bool:
        with (self.consent_lock if enabled is not None else nullcontext()), self.db.connection() as db:
            if enabled is not None:
                db.execute("BEGIN IMMEDIATE")
                stamp=int(time())
                db.execute("INSERT INTO learning_consent VALUES (?,?,?) ON CONFLICT(owner) DO UPDATE SET enabled=excluded.enabled, updated=excluded.updated",
                           (owner,int(enabled),time_ns()))
                if not enabled:
                    db.execute("""UPDATE passive_samples SET image=NULL,label=NULL,state='REVOKED',reason='consent_revoked',decided=?
                                  WHERE owner=? AND image IS NOT NULL""",(stamp,owner))
            value=self._enabled(db,owner)
        if enabled is not None:
            self.wake()
        return value

    @staticmethod
    def _record(db, reason: str) -> None:
        db.execute("INSERT INTO passive_outcomes VALUES (?,1) ON CONFLICT(reason) DO UPDATE SET total=total+1",(reason,))

    def _available(self, db, owner: str, now: int, interval: int) -> bool:
        amount,last=db.execute("SELECT count(*),max(selected) FROM passive_samples WHERE owner=? AND selected>=?",
                               (owner,now-DAY)).fetchone()
        return amount<self.daily_limit() and (last is None or now-last>=interval)

    def observe(self, owner: str, source: str, ref: str, picture: Image.Image, model: str, *, detections=(), ap50=None,
                grant: int | None=None) -> None:
        """Select one frame per temporal window, with novelty and image quality bounds."""
        if not self.can_collect(source):
            return
        now=int(time())
        interval=20 if source in ("camera","video") else 0
        with self.db.connection() as db:
            version=self._version(db,owner)
            if not self.can_collect(source) or version is None or grant not in (None,version) or not self._available(db,owner,now,interval):
                return
        source_area=picture.width*picture.height
        picture=picture.convert("RGB")
        picture.thumbnail((1280,1280))
        content=BytesIO()
        picture.save(content,format="JPEG",quality=90)
        data=content.getvalue()
        digest=sha256(data).hexdigest()
        frame=CameraImage(data,picture,"image/jpeg",digest)
        quality,phash,problem=image_quality(frame,VALIDATION_CONFIG)
        rejected=problem or ("overexposed" if quality.brightness>225 else None)
        with self.db.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            version=self._version(db,owner)
            if not self.can_collect(source) or version is None or grant not in (None,version) or not self._available(db,owner,now,interval):
                return
            if rejected or len(data)>MAX_BYTES:
                self._record(db,rejected or "image_exceeds_reservoir_limit")
                return
            if db.execute("SELECT 1 FROM passive_samples WHERE image_sha=?",(digest,)).fetchone():
                self._record(db,"exact_duplicate")
                return
            existing=db.execute("SELECT width,height,brightness,perceptual FROM passive_samples WHERE image IS NOT NULL").fetchall()
            if len(existing)>=MAX_SAMPLES:
                self._record(db,"reservoir_full")
                return
            width,height=frame.size
            distances=[hash_distance(phash,row["perceptual"]) for row in existing
                       if abs(width*row["height"]/(height*row["width"])-1)<=.1 and abs(quality.brightness-row["brightness"])<=24]
            distance=min(distances,default=None)
            if distance is not None and distance<=4:
                self._record(db,"near_duplicate")
                return
            weakest=min((ap50[item.class_name] for item in detections
                         if ap50 and ap50.get(item.class_name) is not None),default=None)
            priority=score_sample(detections,source_area,distance,weakest,None,hint="object",
                                  new_condition=False,config=VALIDATION_CONFIG,quality=quality)
            db.execute("""INSERT INTO passive_samples
                (id,owner,source,source_ref,image_sha,perceptual,width,height,brightness,selected,observation_model,image,state,reason,priority,signals)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (uuid4().hex,owner,source,ref,digest,phash,width,height,quality.brightness,now,model,data,"PENDING","selected",
                 priority.score or 0,json.dumps(priority.reasons)))
        self.wake()

    def observe_job(self, result, owner: str | None, grant: int | None=None) -> None:
        if not owner:
            return
        try:
            if not self.consent(owner):
                return
            model=self.inference.provider.info()
            performance=model.evaluation.per_class_ap50 if model.model_id==result.model_id and model.evaluation else None
            for item in result.images:
                path=self.inference.store.artifact(result.id,item.image_id,"original",owner)
                with Image.open(path) as image:
                    self.observe(owner,result.source if result.kind=="inventory" else "detection",result.id,
                                 ImageOps.exif_transpose(image),result.model_id,detections=item.detections,ap50=performance,grant=grant)
        except Exception:
            logger.debug("Could not select a supplemental learning image",exc_info=True)

    def observe_frame(self, owner: str, ref: str, frame: CameraImage, response, ap50, grant: int | None=None,
                      *, source="camera") -> None:
        try:
            self.observe(owner,source,ref,frame.picture,response.model_id,detections=response.detections,ap50=ap50,grant=grant)
        except Exception:
            logger.debug("Could not select a supplemental camera frame",exc_info=True)

    def prioritize_feedback(self, owner: str, job: str, grant: int) -> None:
        """Use a feedback event only to prioritize prior opt-in images from its owner."""
        if not self.can_collect("feedback"):
            return
        try:
            with self.db.connection() as db:
                db.execute("BEGIN IMMEDIATE")
                if self._version(db,owner)!=grant:
                    return
                changed=False
                for row in db.execute("""SELECT id,signals FROM passive_samples WHERE owner=? AND source_ref=?
                                         AND state='PENDING' AND image IS NOT NULL""",(owner,job)).fetchall():
                    signals=json.loads(row["signals"])
                    if "user_feedback" not in signals:
                        db.execute("UPDATE passive_samples SET signals=?,priority=min(1,priority+.15) WHERE id=?",
                                   (json.dumps([*signals,"user_feedback"]),row["id"]))
                        changed=True
                if changed:
                    self._record(db,"feedback_prioritized")
            if changed:
                self.wake()
        except (OSError,SQLiteError,ValueError):
            logger.debug("Could not prioritize consented feedback",exc_info=True)

    def expire(self) -> None:
        with self.db.connection() as db:
            cutoff=int(time())-RETENTION
            db.execute("""UPDATE passive_samples SET image=NULL,label=NULL,state='EXPIRED',reason='retention_elapsed',decided=?
                          WHERE selected<? AND image IS NOT NULL""",(int(time()),cutoff))

    def process(self, *, allow_camera=True) -> bool:
        """Use a single nonblocking CPU slot so interactive inference takes priority."""
        if self.inference.settings.device!="cpu" or not self.can_label():
            return False
        with self.db.connection() as db:
            row=db.execute("""SELECT s.* FROM passive_samples s JOIN learning_consent c ON c.owner=s.owner
                             WHERE s.state='PENDING' AND c.enabled=1 AND (? OR s.source NOT IN ('camera','video'))
                             ORDER BY s.priority DESC,s.selected,s.id LIMIT 1""",(allow_camera,)).fetchone()
            waiting=db.execute("""SELECT 1 FROM passive_samples
                                  WHERE state IN (?,?) LIMIT 1""",
                               (QUARANTINE,ELIGIBLE)).fetchone() if row is None else None
        if row is None and not waiting:
            return False
        try:
            teacher=self.inference.provider.info().model_id
        except ApiError:
            return False
        thresholds,evidence=self.calibration(teacher)
        peer=choose_peer(self.peers,teacher,thresholds) if self.peers and thresholds and evidence else None
        if row is None:
            if not peer:
                return False
            with self.db.connection() as db:
                row=db.execute("""SELECT s.* FROM passive_samples s JOIN learning_consent c ON c.owner=s.owner
                                 WHERE s.state IN (?,?) AND c.enabled=1
                                 AND (? OR s.source NOT IN ('camera','video'))
                                 AND (coalesce(s.teacher,'')!=? OR coalesce(s.evidence,'')!=?
                                      OR coalesce(s.peer,'')!=? OR coalesce(s.peer_evidence,'')!=?)
                                 ORDER BY s.priority DESC,s.selected,s.id LIMIT 1""",
                               (QUARANTINE,ELIGIBLE,allow_camera,teacher,evidence,peer.digest,peer.calibration)).fetchone()
            if row is None:
                return False
        reason="independent_teacher_missing" if thresholds and evidence else "independent_calibration_missing"
        label=None
        if peer:
            try:
                import numpy as np

                with Image.open(BytesIO(row["image"])) as picture:
                    pixels=np.asarray(picture.convert("RGB"))[:,:,::-1].copy()
                with self.inference.camera_slot():
                    reason,label=verify_teacher_pair(self.inference,self.peers,teacher,peer,pixels,thresholds)
            except ApiError:
                return False
            except (OSError,ValueError,KeyError,TypeError,RuntimeError):
                logger.exception("Supplemental sample verification failed")
                reason="invalid_prediction"
        if not self.can_collect(row["source"]) or not self.can_label():
            return False
        with self.db.connection() as db:
            db.execute("""UPDATE passive_samples SET teacher=?,evidence=?,peer=?,peer_evidence=?,label=?,state=?,reason=?,decided=?
                          WHERE id=? AND state=? AND EXISTS(
                              SELECT 1 FROM learning_consent WHERE owner=passive_samples.owner AND enabled=1)""",
                       (teacher,evidence,peer.digest if peer else None,peer.calibration if peer else None,
                        label,ELIGIBLE if label else QUARANTINE,reason,int(time()),row["id"],row["state"]))
        return True

    def selected(self, teacher: str, limit: int=250, *, exclude=(), allow_camera=True) -> list[str]:
        """Limit any contributor to four images and require three contributor groups."""
        with self.db.connection() as db:
            rows=db.execute("""SELECT s.id,s.owner,s.peer,s.peer_evidence FROM passive_samples s JOIN learning_consent c ON c.owner=s.owner
                               WHERE s.state=? AND s.teacher=? AND s.evidence IS NOT NULL AND c.enabled=1
                               AND (? OR s.source NOT IN ('camera','video'))
                               ORDER BY s.priority DESC,s.selected DESC,s.id LIMIT ?""",(ELIGIBLE,teacher,allow_camera,MAX_SAMPLES))
            rows=list(rows)
        proofs=self._peer_proofs(teacher) if rows else set()
        counts=Counter()
        chosen=[]
        for row in rows:
            if ((row["peer"],row["peer_evidence"]) in proofs and row["id"] not in exclude
                    and counts[row["owner"]]<4 and len(chosen)<limit):
                counts[row["owner"]]+=1
                chosen.append(row["id"])
        return chosen if len(counts)>=3 else []

    def record(self, identifier: str) -> dict | None:
        with self.db.connection() as db:
            row=db.execute("""SELECT s.* FROM passive_samples s JOIN learning_consent c ON c.owner=s.owner
                             WHERE s.id=? AND s.state=? AND s.evidence IS NOT NULL AND c.enabled=1""",
                           (identifier,ELIGIBLE)).fetchone()
            return dict(row) if row and row["peer"] and row["peer_evidence"] else None

    def _peer_proofs(self, baseline: str) -> set[tuple[str,str]]:
        return {(peer.digest,peer.calibration) for peer in self.peers.available(baseline)} if self.peers else set()

    def authorized(self, ids: list[str], *, allow_camera=True) -> bool:
        if not ids:
            return True
        with self.db.connection() as db:
            rows=db.execute("""SELECT s.teacher,s.peer,s.peer_evidence FROM passive_samples s JOIN learning_consent c ON c.owner=s.owner
                                WHERE c.enabled=1 AND s.state=? AND (? OR s.source NOT IN ('camera','video'))
                                AND s.id IN ("""+",".join("?" for _ in ids)+")",
                             (ELIGIBLE,allow_camera,*ids)).fetchall()
        if len(rows)!=len(set(ids)):
            return False
        by_baseline={teacher:self._peer_proofs(teacher) for teacher in {row["teacher"] for row in rows} if teacher}
        return all((row["peer"],row["peer_evidence"]) in by_baseline.get(row["teacher"],()) for row in rows)

    @contextmanager
    def publication_guard(self, ids: list[str]):
        """Serialize withdrawal and the short publication transaction."""
        with self.consent_lock:
            if not self.authorized(ids):
                raise ApiError(409,"training_consent_withdrawn","Permission to use a supplementary image was withdrawn")
            yield

    def status(self) -> dict:
        with self.db.connection() as db:
            states=dict(db.execute("SELECT state,count(*) FROM passive_samples GROUP BY state").fetchall())
            by_source={}
            for source,state,count in db.execute("SELECT source,state,count(*) FROM passive_samples GROUP BY source,state"):
                by_source.setdefault(source,{})[state]=count
            rejected=dict(db.execute("SELECT reason,total FROM passive_outcomes").fetchall())
            events=[dict(row) for row in db.execute("""SELECT id,source,state,reason,selected,decided,teacher,evidence,peer,peer_evidence FROM passive_samples
                                                      ORDER BY coalesce(decided,selected) DESC,id LIMIT 16""")]
        return {"selected":sum(states.values()),"states":states,"by_source":by_source,"filtered":rejected,"events":events}

    def inspect(self, identifier: str) -> dict:
        with self.db.connection() as db:
            row=db.execute("""SELECT id,source,state,reason,selected,decided,width,height,observation_model,teacher,evidence,peer,peer_evidence,label,priority,signals
                              FROM passive_samples WHERE id=?""",(identifier,)).fetchone()
            if row is None:
                raise ApiError(404,"passive_sample_missing","Không tìm thấy mẫu học.")
            result=dict(row)
        result["label"]=result["label"].decode() if result["label"] else None
        result["signals"]=json.loads(result["signals"])
        return result
