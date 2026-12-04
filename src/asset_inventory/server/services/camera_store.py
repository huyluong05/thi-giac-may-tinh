"""Atomic local storage for camera samples, review metadata and session totals."""
import json
from pathlib import Path
from sqlite3 import Connection
from uuid import uuid4

from asset_inventory.config import CLASS_NAMES
from asset_inventory.server.api.camera_schemas import CameraSample, CameraSession, StartSession
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.database import Database

SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS camera_sessions (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, mode TEXT NOT NULL, source TEXT NOT NULL,
    asset_code TEXT NOT NULL, target_class_id INTEGER, config TEXT NOT NULL,
    started_at TEXT NOT NULL, ended_at TEXT, state TEXT NOT NULL, auto_enabled INTEGER NOT NULL DEFAULT 0,
    frames_processed INTEGER NOT NULL DEFAULT 0, model_id TEXT, last_auto REAL, last_periodic REAL
);
CREATE INDEX IF NOT EXISTS camera_sessions_started ON camera_sessions(started_at DESC,id DESC);
CREATE TABLE IF NOT EXISTS camera_samples (
    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES camera_sessions(id),
    frame_id TEXT NOT NULL, created_at TEXT NOT NULL, sha256 TEXT NOT NULL UNIQUE,
    perceptual_hash TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
    brightness REAL NOT NULL, quality_warning INTEGER NOT NULL, condition TEXT, physical_group TEXT,
    max_confidence REAL, priority REAL, status TEXT NOT NULL DEFAULT 'pending_review',
    review_note TEXT NOT NULL DEFAULT '', metadata TEXT NOT NULL,
    UNIQUE(session_id,frame_id)
);
CREATE INDEX IF NOT EXISTS camera_samples_recent ON camera_samples(created_at DESC,id DESC);
CREATE INDEX IF NOT EXISTS camera_samples_session ON camera_samples(session_id,condition);
CREATE TABLE IF NOT EXISTS camera_images (
    sample_id TEXT PRIMARY KEY REFERENCES camera_samples(id), mime TEXT NOT NULL, original BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS camera_classes (
    sample_id TEXT REFERENCES camera_samples(id), class_id INTEGER NOT NULL CHECK(class_id BETWEEN 0 AND 9),
    PRIMARY KEY(sample_id,class_id)
);
CREATE INDEX IF NOT EXISTS camera_classes_by_id ON camera_classes(class_id,sample_id);
CREATE TABLE IF NOT EXISTS camera_attempts (
    session_id TEXT REFERENCES camera_sessions(id), frame_id TEXT NOT NULL, sha256 TEXT NOT NULL,
    outcome TEXT NOT NULL, reason TEXT NOT NULL, response TEXT NOT NULL, sample_id TEXT REFERENCES camera_samples(id),
    PRIMARY KEY(session_id,frame_id)
);
CREATE TABLE IF NOT EXISTS annotation_sources (
    session_id TEXT PRIMARY KEY REFERENCES camera_sessions(id),
    split TEXT NOT NULL CHECK(split IN ('train','val','holdout')), location TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS annotation_suggestions (
    id TEXT PRIMARY KEY, sample_id TEXT NOT NULL REFERENCES camera_samples(id),
    model_id TEXT NOT NULL, created_at TEXT NOT NULL, boxes TEXT NOT NULL,
    UNIQUE(sample_id, model_id)
);
CREATE INDEX IF NOT EXISTS annotation_suggestions_sample ON annotation_suggestions(sample_id,created_at);
CREATE TABLE IF NOT EXISTS annotation_revisions (
    sample_id TEXT NOT NULL REFERENCES camera_samples(id), revision INTEGER NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('draft','approved','negative','rejected')),
    created_at TEXT NOT NULL, data TEXT NOT NULL, PRIMARY KEY(sample_id,revision)
);
CREATE TABLE IF NOT EXISTS annotation_audit (
    id INTEGER PRIMARY KEY, sample_id TEXT NOT NULL REFERENCES camera_samples(id),
    created_at TEXT NOT NULL, action TEXT NOT NULL, reason TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS annotation_settings (
    key TEXT PRIMARY KEY, value TEXT NOT NULL
);
PRAGMA user_version=1;
COMMIT;
"""


class CameraStore(Database):
    """Store original bytes separately from annotations in a dedicated SQLite file."""

    def __init__(self, path: Path):
        super().__init__(path, schema=SCHEMA)

    def _connect(self) -> Connection:
        connection = super()._connect()
        connection.execute("PRAGMA secure_delete=ON")
        return connection

    def get_session(self, connection: Connection, identifier: str):
        row = connection.execute("SELECT * FROM camera_sessions WHERE id=?", (identifier,)).fetchone()
        if row is None:
            raise ApiError(404, "camera_session_not_found", "Collection session not found")
        return row

    def session(self, connection: Connection, identifier: str) -> dict:
        row = self.get_session(connection, identifier)
        attempts = dict(connection.execute(
            "SELECT outcome,count(*) FROM camera_attempts WHERE session_id=? GROUP BY outcome", (identifier,)).fetchall())
        pending = connection.execute(
            """SELECT count(*) FROM camera_samples s WHERE session_id=? AND status IN ('pending_review','needs_detailed_review')
               AND coalesce((SELECT state FROM annotation_revisions r WHERE r.sample_id=s.id
                             ORDER BY revision DESC LIMIT 1),'pending') IN ('pending','draft')""",
            (identifier,)).fetchone()[0]
        policy=connection.execute("SELECT split FROM annotation_sources WHERE session_id=?", (identifier,)).fetchone()
        return CameraSession(
            **{key: row[key] for key in ("id", "name", "mode", "source", "asset_code", "target_class_id",
                                        "started_at", "ended_at", "state", "frames_processed", "model_id")},
            config=json.loads(row["config"]), auto_enabled=bool(row["auto_enabled"]),
            saved=attempts.get("saved", 0), rejected_attempts=sum(count for outcome, count in attempts.items() if outcome != "saved"),
            near_duplicates=attempts.get("near_duplicate", 0), exact_duplicates=attempts.get("exact_duplicate", 0),
            pending=pending, collection_split=policy["split"] if policy else None).model_dump()

    def start(self, payload: StartSession, now: str) -> dict:
        identifier = payload.request_id or uuid4().hex
        fields = (payload.name, payload.mode, payload.source, payload.asset_code.strip(),
                  payload.target_class_id, payload.config.model_dump_json())
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if payload.request_id:
                existing = connection.execute(
                    "SELECT name,mode,source,asset_code,target_class_id,config FROM camera_sessions WHERE id=?",
                    (identifier,)).fetchone()
                if existing is not None:
                    if tuple(existing) != fields:
                        raise ApiError(409, "camera_session_conflict", "Request ID belongs to different session settings")
                    policy = connection.execute("SELECT split,location FROM annotation_sources WHERE session_id=?",
                                                (identifier,)).fetchone()
                    if payload.collection_split is not None and (
                            policy is None or tuple(policy) != (payload.collection_split, payload.location.strip())):
                        raise ApiError(409, "camera_session_conflict", "Request ID belongs to a different collection policy")
                    return self.session(connection, identifier)
            if connection.execute("SELECT count(*) FROM camera_sessions").fetchone()[0] >= 1000:
                raise ApiError(409, "camera_session_limit", "Collection session limit reached")
            if payload.source.startswith("video-") and payload.collection_split is not None and connection.execute(
                """SELECT 1 FROM camera_sessions c JOIN annotation_sources p ON p.session_id=c.id
                   WHERE c.source=? AND p.split<>? LIMIT 1""", (payload.source,payload.collection_split)
            ).fetchone():
                raise ApiError(409, "camera_video_split_conflict", "This video already belongs to another collection split")
            connection.execute("""INSERT INTO camera_sessions
                (id,name,mode,source,asset_code,target_class_id,config,started_at,state)
                VALUES (?,?,?,?,?,?,?,?,'active')""",
                (identifier, *fields, now))
            if payload.collection_split is not None:
                connection.execute("INSERT INTO annotation_sources VALUES (?,?,?)",
                                   (identifier, payload.collection_split, payload.location.strip()))
            return self.session(connection, identifier)

    def sessions(self, limit: int, offset: int) -> dict:
        with self.connection() as connection:
            connection.execute("BEGIN")
            identifiers = connection.execute(
                "SELECT id FROM camera_sessions ORDER BY started_at DESC,id DESC LIMIT ? OFFSET ?", (limit, offset)).fetchall()
            return {"items": [self.session(connection, row["id"]) for row in identifiers],
                    "total": connection.execute("SELECT count(*) FROM camera_sessions").fetchone()[0]}

    def control(self, identifier: str, action: str, now: str) -> dict:
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = self.get_session(connection, identifier)
            if row["state"] == "ended" and action != "end":
                raise ApiError(409, "camera_session_ended", "This collection session has ended")
            if action == "end":
                connection.execute(
                    "UPDATE camera_sessions SET state='ended', ended_at=coalesce(ended_at,?), auto_enabled=0 WHERE id=?", (now, identifier))
            elif action == "pause":
                connection.execute("UPDATE camera_sessions SET state='paused', auto_enabled=0 WHERE id=?", (identifier,))
            elif action == "resume":
                connection.execute("UPDATE camera_sessions SET state='active' WHERE id=?", (identifier,))
            elif action == "enable_auto":
                if row["state"] != "active" or row["mode"] != "smart":
                    raise ApiError(409, "camera_auto_unavailable", "Automatic sampling needs an active Smart session")
                if not row["auto_enabled"]:
                    connection.execute("UPDATE camera_sessions SET auto_enabled=1,last_auto=NULL,last_periodic=NULL WHERE id=?", (identifier,))
            else:
                connection.execute("UPDATE camera_sessions SET auto_enabled=0 WHERE id=?", (identifier,))
            return self.session(connection, identifier)

    def note_frame(self, identifier: str, model_id: str):
        with self.connection() as connection:
            connection.execute(
                "UPDATE camera_sessions SET frames_processed=frames_processed+1,model_id=? WHERE id=? AND state='active'",
                (model_id, identifier))

    def record_attempt(self, connection: Connection, session_id: str, frame_id: str, digest: str,
                       details: dict, sample_id: str | None, created_at: str):
        snapshot = {**details, "created_at": created_at}
        connection.execute("INSERT INTO camera_attempts VALUES (?,?,?,?,?,?,?)",
                           (session_id, frame_id, digest, details["outcome"], details["reason"], json.dumps(snapshot), sample_id))

    def attempts(self, identifier: str, limit: int, offset: int, outcome: str | None,
                 frame_id: str | None = None) -> dict:
        with self.connection() as connection:
            connection.execute("BEGIN")
            self.get_session(connection, identifier)
            where, params = " WHERE session_id=?", [identifier]
            if outcome:
                where += " AND outcome=?"
                params.append(outcome)
            if frame_id is not None:
                where += " AND frame_id=?"
                params.append(frame_id)
            total = connection.execute("SELECT count(*) FROM camera_attempts" + where, params).fetchone()[0]
            rows = connection.execute("SELECT frame_id,outcome,reason,response,sample_id FROM camera_attempts" +
                                      where + " ORDER BY rowid DESC LIMIT ? OFFSET ?", [*params, limit, offset])
            items = []
            for row in rows:
                details = json.loads(row["response"])
                items.append({key: row[key] for key in ("frame_id", "outcome", "reason", "sample_id")} |
                             {key: details.get(key) for key in ("created_at", "quality", "priority")})
            return {"items": items, "total": total, "offset": offset}

    def sample(self, connection: Connection, identifier: str) -> dict:
        row = connection.execute(
            """SELECT s.metadata,s.status,s.review_note,i.sample_id AS image_exists FROM camera_samples s
               LEFT JOIN camera_images i ON i.sample_id=s.id WHERE s.id=?""", (identifier,)).fetchone()
        if row is None:
            raise ApiError(404, "camera_sample_not_found", "Collected image not found")
        return self._sample_row(row, identifier)

    @staticmethod
    def _sample_row(row, identifier):
        data = json.loads(row["metadata"])
        return CameraSample(**data, review_status=row["status"], review_note=row["review_note"],
                            image_url=f"/api/v1/camera/samples/{identifier}/image" if row["image_exists"] else None).model_dump()

    def samples(self, *, offset, limit, status=None, session_id=None, class_id=None, confidence=None, priority=None) -> dict:
        rules, values = [], []
        for column, value in (("s.status", status), ("s.session_id", session_id)):
            if value is not None:
                rules.append(column + "=?")
                values.append(value)
        if class_id is not None:
            rules.append("EXISTS (SELECT 1 FROM camera_classes c WHERE c.sample_id=s.id AND c.class_id=?)")
            values.append(class_id)
        if class_id is not None and confidence is not None:
            rules.append("""EXISTS (SELECT 1 FROM json_each(s.metadata,'$.detections') d
                WHERE json_extract(d.value,'$.class_id')=? AND json_extract(d.value,'$.confidence')>=?)""")
            values.extend((class_id, confidence))
        elif confidence is not None:
            rules.append("s.max_confidence>=?")
            values.append(confidence)
        if priority is not None:
            rules.append("s.priority>=?")
            values.append(priority)
        where = " WHERE " + " AND ".join(rules) if rules else ""
        with self.connection() as connection:
            connection.execute("BEGIN")
            total = connection.execute("SELECT count(*) FROM camera_samples s" + where, values).fetchone()[0]
            rows = connection.execute(
                """SELECT s.id,s.metadata,s.status,s.review_note,i.sample_id AS image_exists
                   FROM camera_samples s LEFT JOIN camera_images i ON s.id=i.sample_id""" +
                where + " ORDER BY s.created_at DESC,s.id DESC LIMIT ? OFFSET ?", [*values, limit, offset]).fetchall()
            return {"items": [self._sample_row(row, row["id"]) for row in rows], "total": total, "offset": offset}

    def image(self, identifier: str) -> tuple[str, bytes]:
        with self.connection() as connection:
            row = connection.execute("SELECT mime,original FROM camera_images WHERE sample_id=?", (identifier,)).fetchone()
            if row is None:
                raise ApiError(404, "camera_sample_not_found", "Collected image not found")
            return row["mime"], row["original"]

    def review(self, identifier: str, status: str, note: str) -> dict:
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self.sample(connection, identifier)
            if connection.execute("SELECT 1 FROM annotation_revisions WHERE sample_id=? LIMIT 1", (identifier,)).fetchone():
                raise ApiError(409, "annotation_managed", "Change the reviewed status in Annotation Studio")
            if connection.execute("SELECT 1 FROM camera_images WHERE sample_id=?", (identifier,)).fetchone() is None:
                raise ApiError(409, "camera_image_removed", "The original image has been removed")
            connection.execute("UPDATE camera_samples SET status=?, review_note=? WHERE id=?", (status, note.strip(), identifier))
            return self.sample(connection, identifier)

    def purge(self, identifier: str) -> dict:
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            sample = self.sample(connection, identifier)
            latest = connection.execute("SELECT state FROM annotation_revisions WHERE sample_id=? ORDER BY revision DESC LIMIT 1",
                                        (identifier,)).fetchone()
            if latest is not None and latest["state"] != "rejected":
                raise ApiError(409, "annotation_managed", "Reject this sample in Annotation Studio before removing its image")
            if sample["review_status"] != "rejected":
                raise ApiError(409, "camera_reject_first", "Reject this collected image before removing its bytes")
            connection.execute("DELETE FROM camera_images WHERE sample_id=?", (identifier,))
            return self.sample(connection, identifier)

    def stats(self, model_id: str | None, ap50: dict) -> dict:
        with self.connection() as connection:
            connection.execute("BEGIN")
            classes = {}
            for class_id, name in CLASS_NAMES.items():
                classes[class_id] = {"class_id": class_id, "class_name": name, "samples": 0, "pending": 0,
                    "rejected": 0, "verified": 0, "near_duplicates": 0, "sessions": 0, "physical_assets": 0,
                    "conditions": {}, "quality_warnings": 0, "ap50": ap50.get(name)}
            for row in connection.execute("""
                SELECT c.class_id,count(*) samples,sum(s.status IN ('pending_review','needs_detailed_review')) pending,
                       sum(s.status='rejected') rejected,count(DISTINCT s.session_id) sessions,
                       count(DISTINCT s.physical_group) physical_assets,sum(s.quality_warning) quality_warnings
                FROM camera_classes c JOIN camera_samples s ON s.id=c.sample_id GROUP BY c.class_id"""):
                classes[row["class_id"]].update(dict(row))
            for cid, condition, count in connection.execute("""
                SELECT c.class_id,s.condition,count(*) FROM camera_classes c JOIN camera_samples s ON s.id=c.sample_id
                WHERE s.condition IS NOT NULL AND s.status<>'rejected' GROUP BY c.class_id,s.condition"""):
                classes[cid]["conditions"][condition] = count
            for cid, verified in connection.execute("""
                SELECT json_extract(box.value,'$.class_id'),count(DISTINCT r.sample_id)
                FROM annotation_revisions r, json_each(r.data,'$.boxes') box
                WHERE r.state='approved' AND r.revision=(
                  SELECT max(previous.revision) FROM annotation_revisions previous WHERE previous.sample_id=r.sample_id)
                GROUP BY json_extract(box.value,'$.class_id')"""):
                classes[cid]["verified"] = verified
            for cid, count in connection.execute("""
                SELECT s.target_class_id,count(*) FROM camera_attempts a JOIN camera_sessions s ON s.id=a.session_id
                WHERE a.outcome='near_duplicate' AND s.target_class_id IS NOT NULL GROUP BY s.target_class_id"""):
                classes[cid]["near_duplicates"] = count
            outcomes = dict(connection.execute("SELECT outcome,count(*) FROM camera_attempts GROUP BY outcome").fetchall())
            pending = connection.execute("""SELECT count(*) FROM camera_samples s
                WHERE status IN ('pending_review','needs_detailed_review') AND coalesce((
                  SELECT state FROM annotation_revisions r WHERE r.sample_id=s.id ORDER BY revision DESC LIMIT 1
                ),'pending') IN ('pending','draft')""").fetchone()[0]
            size = connection.execute("SELECT coalesce(sum(length(original)),0) FROM camera_images").fetchone()[0]
        return {"classes": list(classes.values()), "samples": outcomes.get("saved", 0), "images_pending": pending,
                "rejected_attempts": sum(count for outcome, count in outcomes.items() if outcome != "saved"),
                "near_duplicates": outcomes.get("near_duplicate", 0), "exact_duplicates": outcomes.get("exact_duplicate", 0),
                "bytes_used": size, "model_id": model_id}
