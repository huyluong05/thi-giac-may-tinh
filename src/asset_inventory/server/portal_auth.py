"""Same-origin account sessions and the permission boundary for both portals."""
from dataclasses import dataclass
from hashlib import sha256, scrypt
from hmac import compare_digest
import re
import secrets
import sqlite3
from threading import BoundedSemaphore, Lock
from time import time
from uuid import uuid4

from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, RedirectResponse

from asset_inventory.server.api.errors import ApiError

COOKIE = "asset_session"
LIFETIME = 12 * 3600
PASSWORD_SLOTS = BoundedSemaphore(2)
USER_SEGMENTS = frozenset(("classes", "workspace", "detections", "inventories", "feedback",
                           "auth/me", "auth/logout", "auth/password", "auth/profile", "auth/learning-consent",
                           "camera/config", "camera/frames"))
USER_RESULT = re.compile(r"results(?:/(?:stats|activity|[0-9a-f]{32}(?:/feedback|/images/[0-9]{4}/(?:original|annotated))?))?")
SESSION_FORMAT = re.compile(r"[A-Za-z0-9_-]{43}")
MIGRATION = (
    "CREATE TABLE IF NOT EXISTS portal_users (id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL, display_name TEXT NOT NULL, password TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('USER','ADMIN')), active INTEGER NOT NULL DEFAULT 1, created_at INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS portal_sessions (token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES portal_users(id), expires_at INTEGER NOT NULL)",
    "CREATE INDEX IF NOT EXISTS portal_sessions_user ON portal_sessions(user_id)",
    "CREATE TABLE IF NOT EXISTS portal_login (key TEXT NOT NULL, attempted_at INTEGER NOT NULL)",
    "CREATE INDEX IF NOT EXISTS portal_login_key ON portal_login(key, attempted_at)",
    "CREATE TABLE IF NOT EXISTS portal_audit (id INTEGER PRIMARY KEY, timestamp INTEGER NOT NULL, actor TEXT, action TEXT NOT NULL, target TEXT)",
    "CREATE INDEX IF NOT EXISTS jobs_owner_created ON jobs(owner_id, created_at DESC)",
)


def hash_password(value: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    with PASSWORD_SLOTS:
        digest = scrypt(value.encode(), salt=bytes.fromhex(salt), n=65536, r=8, p=1, maxmem=96*1024**2)
    return salt + ":" + digest.hex()


def token_key(token: str, purpose: str = "session") -> str:
    return sha256(f"{purpose}:{token}".encode()).hexdigest()


@dataclass(frozen=True)
class Actor:
    id: str
    username: str
    display_name: str
    role: str
    csrf: str

    @property
    def owner_filter(self) -> str | None:
        return None if self.role == "ADMIN" else self.id


def owner_filter(request) -> str | None:
    actor = getattr(request.state, "actor", None)
    if actor and request.headers.get("x-asset-portal") == "user":
        return actor.id
    return actor.owner_filter if actor else None


class PortalAuth:
    """Store password digests, revocable sessions and an audit trail in the existing inventory DB."""

    def __init__(self, database, *, registration=False):
        self.database = database
        self.registration = registration
        self.initialized = False
        self.lock = Lock()

    def initialize(self) -> None:
        with self.lock:
            if self.initialized:
                return
            existing = self.database.path.is_file()
            with self.database.connection() as db:
                db.execute("BEGIN IMMEDIATE")
                migrated = db.execute("SELECT 1 FROM metadata WHERE key='portal_schema_v1'").fetchone()
                if not migrated:
                    if existing:
                        backup = self.database.path.with_name(self.database.path.name + ".pre-portals.bak")
                        temporary = backup.with_suffix(".pending")
                        if not backup.exists():
                            with sqlite3.connect(self.database.path) as reader, sqlite3.connect(temporary) as copy:
                                reader.backup(copy)
                            # Windows requires closed handles before renaming an SQLite file.
                            copy.close()
                            reader.close()
                            temporary.replace(backup)
                    for table, name, spec in (("jobs", "owner_id", "TEXT"), ("feedback", "submitted_by", "TEXT"),
                                               ("feedback", "review_status", "TEXT NOT NULL DEFAULT 'pending_review'"),
                                               ("feedback", "annotation_sample", "TEXT")):
                        if name not in {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}:
                            db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {spec}")
                    for query in MIGRATION:
                        db.execute(query)
                    db.execute("INSERT INTO metadata VALUES ('portal_schema_v1','1')")
            self.initialized = True

    @staticmethod
    def record(db, actor, action: str, target: str | None = None) -> None:
        db.execute("INSERT INTO portal_audit(timestamp,actor,action,target) VALUES (?,?,?,?)",
                   (int(time()), actor, action, target))

    def create(self, username, display_name, password, role, actor=None) -> dict:
        self.initialize()
        username = username.strip().casefold()
        if not re.fullmatch(r"[a-z0-9][a-z0-9_.@+-]{2,63}", username) or not display_name.strip():
            raise ApiError(422, "invalid_account", "Tên đăng nhập từ 3–64 ký tự và cần có tên hiển thị.")
        if not 12 <= len(password) <= 128:
            raise ApiError(422, "invalid_password", "Mật khẩu cần từ 12 đến 128 ký tự.")
        credential = hash_password(password)
        identifier = uuid4().hex
        with self.database.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM portal_users WHERE username=?", (username,)).fetchone():
                raise ApiError(409, "account_exists", "Tên đăng nhập đã được sử dụng.")
            db.execute("INSERT INTO portal_users VALUES (?,?,?,?,?,1,?)",
                       (identifier,username,display_name.strip(),credential,role,int(time())))
            self.record(db, actor, "account_created", identifier)
        return {"id":identifier,"username":username,"display_name":display_name.strip(),"role":role,"active":True}

    def limit(self, prefix: str, ip: str, limit: int = 20) -> None:
        self.initialize()
        now = int(time())
        key = token_key(ip, prefix)
        with self.database.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM portal_login WHERE attempted_at<?", (now-300,))
            if db.execute("SELECT count(*) FROM portal_login WHERE key=?", (key,)).fetchone()[0] >= limit:
                raise ApiError(429, "login_limited", "Có quá nhiều yêu cầu. Vui lòng thử lại sau 5 phút.")
            db.execute("INSERT INTO portal_login VALUES (?,?)", (key,now))

    def login(self, username, password, ip, previous=None, *, require_admin=False):
        self.limit("login", ip)
        with self.database.connection() as db:
            row = db.execute("SELECT * FROM portal_users WHERE username=?", (username.strip().casefold(),)).fetchone()
        saved = row["password"] if row else ("0" * 32 + ":" + "0" * 128)
        if not compare_digest(hash_password(password, saved.partition(":")[0]), saved) or not row or not row["active"]:
            raise ApiError(401, "credentials_invalid", "Tên đăng nhập hoặc mật khẩu chưa đúng.")
        token = secrets.token_urlsafe(32)
        with self.database.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT * FROM portal_users WHERE id=? AND active=1", (row["id"],)).fetchone()
            if not current or current["password"] != saved:
                raise ApiError(401, "credentials_invalid", "Tên đăng nhập hoặc mật khẩu chưa đúng.")
            if require_admin and current["role"] != "ADMIN":
                raise ApiError(403, "admin_required", "Tài khoản này dùng cho cổng kiểm kê. Hãy đăng nhập bằng tài khoản Admin.")
            if previous:
                db.execute("DELETE FROM portal_sessions WHERE token_hash=?", (token_key(previous),))
            db.execute("DELETE FROM portal_sessions WHERE expires_at<=?", (int(time()),))
            db.execute("INSERT INTO portal_sessions VALUES (?,?,?)", (token_key(token), row["id"], int(time())+LIFETIME))
            self.record(db, row["id"], "login")
        return token, self._actor(current, token)

    @staticmethod
    def _actor(row, token):
        return Actor(row["id"], row["username"], row["display_name"], row["role"], token_key(token, "csrf"))

    def resolve(self, token: str | None):
        if not token or not SESSION_FORMAT.fullmatch(token):
            return None
        self.initialize()
        with self.database.connection() as db:
            row = db.execute("SELECT u.* FROM portal_users u JOIN portal_sessions s ON s.user_id=u.id "
                             "WHERE s.token_hash=? AND s.expires_at>? AND u.active=1", (token_key(token),int(time()))).fetchone()
            return self._actor(row, token) if row else None

    def logout(self, token, actor):
        with self.database.connection() as db:
            db.execute("DELETE FROM portal_sessions WHERE token_hash=?", (token_key(token),))
            self.record(db, actor.id, "logout")

    def profile(self, actor, display_name):
        if not display_name.strip():
            raise ApiError(422,"invalid_account","Cần có tên hiển thị.")
        with self.database.connection() as db:
            db.execute("UPDATE portal_users SET display_name=? WHERE id=?", (display_name.strip(),actor.id))
            self.record(db,actor.id,"profile_updated")

    def password(self, actor, current, replacement):
        with self.database.connection() as db:
            saved = db.execute("SELECT password FROM portal_users WHERE id=?", (actor.id,)).fetchone()[0]
        if not compare_digest(hash_password(current,saved.partition(":")[0]),saved):
            raise ApiError(422,"credentials_invalid","Mật khẩu hiện tại chưa đúng.")
        hashed = hash_password(replacement)
        with self.database.connection() as db:
            changed = db.execute("UPDATE portal_users SET password=? WHERE id=? AND password=?", (hashed,actor.id,saved)).rowcount
            if not changed:
                raise ApiError(409,"password_changed","Mật khẩu vừa thay đổi. Vui lòng đăng nhập lại.")
            db.execute("DELETE FROM portal_sessions WHERE user_id=?", (actor.id,))
            self.record(db,actor.id,"password_changed")

    def accounts(self, query, role, active, offset):
        conditions = [("instr(username,?) OR instr(lower(display_name),?)", (query.casefold(),)*2)] if query else []
        conditions += [(clause,(value,)) for clause,value in (("role=?",role),("active=?",active)) if value is not None]
        where = " WHERE " + " AND ".join(f"({expr})" for expr,_ in conditions) if conditions else ""
        params = [value for _,values in conditions for value in values]
        with self.database.connection() as db:
            items = db.execute("SELECT id,username,display_name,role,active,created_at FROM portal_users"+where+
                               " ORDER BY username LIMIT 25 OFFSET ?",[*params,offset])
            return {"items":[dict(row) for row in items],"total":db.execute("SELECT count(*) FROM portal_users"+where,params).fetchone()[0]}

    def update(self, actor, identifier, role, active, revoke):
        with self.database.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT role,active FROM portal_users WHERE id=?",(identifier,)).fetchone()
            if not row:
                raise ApiError(404,"account_missing","Không tìm thấy tài khoản.")
            if row["role"]=="ADMIN" and row["active"] and (role!="ADMIN" or not active) and db.execute(
                    "SELECT count(*) FROM portal_users WHERE role='ADMIN' AND active=1").fetchone()[0] == 1:
                raise ApiError(409,"last_admin","Cần giữ ít nhất một quản trị viên có thể đăng nhập.")
            db.execute("UPDATE portal_users SET role=?, active=? WHERE id=?",(role,int(active),identifier))
            if revoke or (role,int(active)) != (row["role"],row["active"]):
                db.execute("DELETE FROM portal_sessions WHERE user_id=?",(identifier,))
            self.record(db,actor.id,"account_policy_updated",identifier)

    def audit_request(self, actor, relative):
        with self.database.connection() as db:
            self.record(db,actor.id,"requested:"+relative[:160])


class PortalGuard(BaseHTTPMiddleware):
    """Fail closed for additional API and admin routes unless explicitly public or user-scoped."""

    def __init__(self, app, *, auth, admin_signin):
        super().__init__(app)
        self.auth = auth
        self.admin_signin = admin_signin

    async def dispatch(self, request, call_next):
        path = request.url.path.rstrip("/")
        if path == "/admin/login":
            return await call_next(request)
        api = path == "/api/v1" or path.startswith("/api/v1/")
        admin = path == "/admin" or path.startswith("/admin/")
        user = path == "/ui" or path.startswith("/ui/")
        if not (api or admin or user):
            return await call_next(request)
        relative = path.removeprefix("/api/v1/")
        unsafe = request.method not in ("GET","HEAD","OPTIONS")
        origin = request.headers.get("origin")
        cross_site = request.headers.get("sec-fetch-site") not in (None,"none","same-origin")
        if api and (cross_site or (origin and origin != str(request.base_url).rstrip("/"))):
            return self.error(403,"origin_denied","Yêu cầu cần đến từ cùng địa chỉ Asset Studio.")
        if api and relative in ("auth/login","auth/register","auth/config"):
            if unsafe and request.headers.get("x-asset-request") != "portal":
                return self.error(403,"csrf_missing","Phiên yêu cầu không hợp lệ.")
            return await call_next(request)
        try:
            actor = await run_in_threadpool(self.auth.resolve,request.cookies.get(COOKIE))
        except ApiError as exc:
            return self.error(exc.status_code,exc.detail["code"],exc.detail["message"])
        if not actor:
            if api:
                return self.error(401,"login_required","Vui lòng đăng nhập.")
            return RedirectResponse("/admin/login/" if admin else "/login/",303,headers={"Cache-Control":"no-store"})
        user_api = relative in USER_SEGMENTS or USER_RESULT.fullmatch(relative) is not None
        if actor.role != "ADMIN":
            if admin:
                return await run_in_threadpool(self.admin_signin,403)
            if api and not user_api:
                return self.error(403,"admin_required","Chức năng này cần quyền quản trị.")
        if api and unsafe and not compare_digest(str(request.headers.get("x-asset-csrf", "")).encode(), actor.csrf.encode()):
            return self.error(403,"csrf_missing","Phiên yêu cầu không hợp lệ. Vui lòng tải lại trang.")
        request.state.actor = actor
        if api and unsafe and not user_api and not relative.startswith("admin/"):
            try:
                await run_in_threadpool(self.auth.audit_request,actor,relative)
            except ApiError as exc:
                return self.error(exc.status_code,exc.detail["code"],exc.detail["message"])
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @staticmethod
    def error(status, code, message):
        return JSONResponse({"error":{"code":code,"message":message}},status,headers={"Cache-Control":"no-store"})
