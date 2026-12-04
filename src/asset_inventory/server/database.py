"""SQLite persistence for immutable predictions and separately recorded user feedback."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from threading import Lock
from typing import Iterator

from asset_inventory.config import CLASS_NAMES
from asset_inventory.server.api.errors import ApiError
from asset_inventory.server.api.schemas import JobResult


SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, created_at TEXT NOT NULL,
    model_id TEXT NOT NULL, number_of_images INTEGER NOT NULL,
    raw_total INTEGER NOT NULL, inventory_total INTEGER NOT NULL,
    result_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_created ON jobs(created_at DESC, id DESC);
CREATE TABLE IF NOT EXISTS images (
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    image_id TEXT NOT NULL, filename TEXT NOT NULL, width INTEGER NOT NULL,
    height INTEGER NOT NULL, total INTEGER NOT NULL,
    PRIMARY KEY(job_id, image_id)
);
CREATE TABLE IF NOT EXISTS detections (
    job_id TEXT NOT NULL, image_id TEXT NOT NULL, detection_index INTEGER NOT NULL,
    class_id INTEGER NOT NULL CHECK(class_id BETWEEN 0 AND 9),
    confidence REAL NOT NULL CHECK(confidence BETWEEN 0 AND 1),
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
    PRIMARY KEY(job_id, image_id, detection_index),
    FOREIGN KEY(job_id, image_id) REFERENCES images(job_id, image_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS detections_class_job ON detections(class_id, job_id);
CREATE TABLE IF NOT EXISTS feedback (
    id TEXT PRIMARY KEY, job_id TEXT NOT NULL, image_id TEXT NOT NULL,
    created_at TEXT NOT NULL, payload_json TEXT NOT NULL,
    FOREIGN KEY(job_id, image_id) REFERENCES images(job_id, image_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS feedback_job ON feedback(job_id, created_at, id);
CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
PRAGMA user_version=1;
COMMIT;
"""


class Database:
    """Use short, separate connections with transactions, WAL and bounded lock waits."""

    def __init__(self, path: Path, *, schema: str = SCHEMA):
        self.path = path.resolve()
        self._schema = schema
        self._initialized = False
        self._lock = Lock()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=10000")
        return connection

    def _initialize(self) -> None:
        with self._lock:
            if self._initialized:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = self._connect()
            try:
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                if version not in (0, 1):
                    raise ApiError(503, "database_version_unsupported", "Database schema requires a newer application")
                connection.execute("PRAGMA journal_mode=WAL")
                connection.executescript(self._schema)
                self._initialized = True
            finally:
                connection.close()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Commit writes or roll them back and keep private database paths out of errors."""
        connection = None
        try:
            self._initialize()
            connection = self._connect()
            with connection:
                yield connection
        except (sqlite3.Error, OSError) as exc:
            raise ApiError(503, "database_unavailable", "Stored results are temporarily unavailable") from exc
        finally:
            if connection is not None:
                connection.close()

    def save(self, result: JobResult, owner: str | None = None) -> bool:
        """Insert a complete prediction atomically; repeated imports never rewrite it."""
        with self.connection() as connection:
            inserted = connection.execute(
                "INSERT OR IGNORE INTO jobs (id,kind,created_at,model_id,number_of_images,raw_total,inventory_total,result_json) VALUES (?,?,?,?,?,?,?,?)",
                (result.id, result.kind, result.created_at, result.model_id, result.number_of_images,
                 result.raw_total, result.inventory_total, result.model_dump_json()),
            ).rowcount
            if not inserted:
                return False
            if owner is not None:
                connection.execute("UPDATE jobs SET owner_id=? WHERE id=?", (owner,result.id))
            for image in result.images:
                connection.execute("INSERT INTO images VALUES (?,?,?,?,?,?)",
                                   (result.id, image.image_id, image.filename, image.width, image.height, image.total))
                connection.executemany("INSERT INTO detections VALUES (?,?,?,?,?,?,?,?,?)", [
                    (result.id, image.image_id, index, d.class_id, d.confidence,
                     d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2)
                    for index, d in enumerate(image.detections)
                ])
            return True

    def get(self, job_id: str, owner: str | None = None) -> JobResult | None:
        """Read the original prediction snapshot without applying user corrections to it."""
        with self.connection() as connection:
            clause, params = self.owner_scope(owner)
            row = connection.execute("SELECT result_json FROM jobs j WHERE j.id=?" + clause, (job_id,*params)).fetchone()
            return JobResult.model_validate_json(row[0]) if row else None

    def metadata(self, key: str, value: str | None = None) -> str | None:
        """Persist small migration markers without tying them to process lifetime."""
        with self.connection() as connection:
            if value is not None:
                connection.execute("INSERT OR REPLACE INTO metadata VALUES (?,?)", (key, value))
            row = connection.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
            return row[0] if row else None

    def history(self, query: str, class_id: int | None, limit: int, offset: int, *,
                kind: str | None = None, model_id: str | None = None, start: str | None = None,
                end: str | None = None, sort: str = "newest", owner: str | None = None) -> dict:
        """Filter by literal filenames or job ID and return stable, paginated summaries."""
        conditions, values = [], []
        if query:
            escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            conditions.append("(j.id LIKE ? ESCAPE '\\' OR json_extract(j.result_json,'$.title') LIKE ? ESCAPE '\\' OR EXISTS (SELECT 1 FROM images i WHERE i.job_id=j.id AND i.filename LIKE ? ESCAPE '\\'))")
            values.extend([f"%{escaped}%"] * 3)
        if class_id is not None:
            conditions.append("EXISTS (SELECT 1 FROM detections d WHERE d.job_id=j.id AND d.class_id=?)")
            values.append(class_id)
        for clause, value in (("j.kind=?", kind), ("j.model_id=?", model_id),
                              ("j.created_at>=?", start), ("j.created_at<?", end), ("j.owner_id=?",owner)):
            if value is not None:
                conditions.append(clause)
                values.append(value)
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        order = " DESC" if sort == "newest" else " ASC"
        with self.connection() as connection:
            connection.execute("BEGIN")
            total = connection.execute("SELECT count(*) FROM jobs j" + where, values).fetchone()[0]
            jobs = connection.execute("""SELECT j.id,j.kind,j.created_at,j.model_id,j.number_of_images,j.raw_total,j.inventory_total,
                                      coalesce(json_extract(j.result_json,'$.title'),'') AS title,
                                      coalesce(json_extract(j.result_json,'$.source'),'upload') AS source FROM jobs j""" +
                                      where + f" ORDER BY j.created_at{order},j.id{order} LIMIT ? OFFSET ?",
                                      [*values, limit, offset]).fetchall()
            items = []
            for row in jobs:
                images = connection.execute("SELECT image_id,filename FROM images WHERE job_id=? ORDER BY image_id", (row["id"],)).fetchall()
                extra = " AND (submitted_by=? OR submitted_by IS NULL)" if owner is not None else ""
                feedback_count = connection.execute("SELECT count(*) FROM feedback WHERE job_id=?"+extra,
                                                   (row["id"],owner) if extra else (row["id"],)).fetchone()[0]
                items.append({**{key: row[key] for key in ("id", "kind", "created_at", "model_id", "number_of_images", "raw_total", "inventory_total")},
                              "files": [i["filename"] for i in images], "feedback_count": feedback_count,
                              "title": row["title"], "source": row["source"],
                              "thumbnail_url": f"/api/v1/results/{row['id']}/images/{images[0]['image_id']}/annotated" if images else None})
            return {"items": items, "total": total, "limit": limit, "offset": offset}

    @staticmethod
    def owner_scope(owner):
        return (" AND j.owner_id=?", (owner,)) if owner is not None else ("", ())

    def activity(self, start: str, end: str, timezone_minutes: int, owner=None) -> list[dict]:
        """Count persisted jobs, images and predictions in local calendar-day buckets."""
        with self.connection() as connection:
            clause,params = self.owner_scope(owner)
            rows = connection.execute(
                """SELECT date(created_at, ?) AS day, count(*) AS jobs,
                          sum(number_of_images) AS images, sum(raw_total) AS detections
                   FROM jobs j WHERE created_at>=? AND created_at<?"""+clause+" GROUP BY day ORDER BY day",
                (f"{timezone_minutes:+d} minutes", start, end,*params),
            )
            return [dict(row) for row in rows]

    def stats(self, owner=None) -> dict:
        """Count saved predictions; these counts are not accuracy measurements."""
        with self.connection() as connection:
            connection.execute("BEGIN")
            clause,params = self.owner_scope(owner)
            row = connection.execute("SELECT count(*),coalesce(sum(number_of_images),0),coalesce(sum(raw_total),0),count(*) FILTER (WHERE kind='inventory') FROM jobs j WHERE 1=1"+clause,params).fetchone()
            counts = {name: 0 for name in CLASS_NAMES.values()}
            for cid, count in connection.execute("SELECT class_id,count(*) FROM detections d JOIN jobs j ON j.id=d.job_id WHERE 1=1"+clause+" GROUP BY class_id",params):
                counts[CLASS_NAMES[cid]] = count
            feedback_owner = " AND (f.submitted_by=? OR f.submitted_by IS NULL)" if owner is not None else ""
            return {"jobs": row[0], "images": row[1], "detections": row[2], "inventories":row[3], "counts": counts,
                    "feedback": connection.execute("SELECT count(*) FROM feedback f JOIN jobs j ON j.id=f.job_id WHERE 1=1"+clause+feedback_owner,
                                                   (*params, owner) if feedback_owner else params).fetchone()[0]}

    def add_feedback(self, job_id: str, payload: dict, actor=None) -> dict:
        """Make repeated submissions idempotent and retain predictions unchanged."""
        with self.connection() as connection:
            # Claim the write transaction before checking the idempotency key.
            connection.execute("BEGIN IMMEDIATE")
            old = connection.execute("SELECT * FROM feedback WHERE id=?", (payload["id"],)).fetchone()
            encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
            if old:
                prior_payload=json.loads(old["payload_json"])
                prior_payload.setdefault("learning_consent",False)
                if old["job_id"] != job_id or prior_payload != payload or (actor and old["submitted_by"]!=actor):
                    raise ApiError(409, "feedback_conflict", "This feedback identifier has already been used")
                created = old["created_at"]
            else:
                created = datetime.now(timezone.utc).isoformat()
                connection.execute("INSERT INTO feedback (id,job_id,image_id,created_at,payload_json) VALUES (?,?,?,?,?)",
                                   (payload["id"], job_id, payload["image_id"], created, encoded))
                if actor:
                    connection.execute("UPDATE feedback SET submitted_by=? WHERE id=?",(actor,payload["id"]))
            return {**payload, "job_id": job_id, "created_at": created,
                    "status": old["review_status"] if old and "review_status" in old.keys() else "pending_review"}

    def feedback(self, job_id: str | None, limit: int = 100, offset: int = 0, owner=None) -> dict:
        """Return submitted issues separately from model detections."""
        where = " WHERE f.job_id=?" if job_id else " WHERE 1=1"
        args = [job_id] if job_id else []
        clause,params=self.owner_scope(owner)
        if owner is not None:
            clause += " AND (f.submitted_by=? OR f.submitted_by IS NULL)"
            params = (*params,owner)
        source=" FROM feedback f JOIN jobs j ON j.id=f.job_id"+where+clause
        with self.connection() as connection:
            connection.execute("BEGIN")
            items = [{**json.loads(r["payload_json"]), "job_id": r["job_id"], "created_at": r["created_at"],
                      "status": r["review_status"] if "review_status" in r.keys() else "pending_review",
                      "annotation_sample":r["annotation_sample"] if owner is None and "annotation_sample" in r.keys() else None,
                      "submitted_by":r["submitted_by"] if owner is None and "submitted_by" in r.keys() else None}
                     for r in connection.execute("SELECT f.*"+source+" ORDER BY f.created_at DESC,f.id DESC LIMIT ? OFFSET ?", [*args,*params,limit,offset])]
            total = connection.execute("SELECT count(*)"+source,[*args,*params]).fetchone()[0]
            return {"items": items, "total": total, "limit": limit, "offset": offset}
