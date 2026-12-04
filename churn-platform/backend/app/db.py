"""Per-client storage: companies, users, sessions, model registry, audit trail (SQLite)."""
import os, re, json, hashlib, hmac, secrets, time, threading
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

DATA = Path(os.getenv("DATA_DIR") or Path(__file__).resolve().parents[2] / "data"); DATA.mkdir(parents=True, exist_ok=True)
DEFAULT_CFG = {"high_threshold": 0.50, "medium_threshold": 0.25, "max_retries": 3}
_L = threading.RLock(); _C = sqlite3.connect(DATA / "app.db", check_same_thread=False); _C.row_factory = sqlite3.Row
_C.executescript("""
CREATE TABLE IF NOT EXISTS clients(id INTEGER PRIMARY KEY, name TEXT UNIQUE COLLATE NOCASE, config TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, client_id INTEGER, username TEXT COLLATE NOCASE, salt BLOB, pw TEXT, role TEXT, UNIQUE(client_id, username));
CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, user_id INTEGER, expires REAL);
CREATE TABLE IF NOT EXISTS models(id INTEGER PRIMARY KEY, client_id INTEGER, version TEXT, path TEXT, active INTEGER, summary TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, client_id INTEGER, ts TEXT, actor TEXT, event TEXT, job_id TEXT, detail TEXT);
CREATE INDEX IF NOT EXISTS ix_audit ON audit(client_id, id);""")
now = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")

def q(sql, a=(), one=False, write=False):
    with _L:
        cur = _C.execute(sql, a)
        if write: _C.commit(); return cur.lastrowid
        rows = cur.fetchall()
    return (rows[0] if rows else None) if one else rows

_hash = lambda pw, salt: hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 200_000).hex()
_FAILS: dict = {}

def register(company, username, password):
    company, username = company.strip(), username.strip()
    if not 2 <= len(company) <= 60: raise ValueError("Company name must be 2-60 characters.")
    if not re.fullmatch(r"[A-Za-z0-9._@-]{3,40}", username): raise ValueError("Username: 3-40 letters, digits or . _ @ -")
    if len(password) < 8: raise ValueError("Password must be at least 8 characters.")
    if q("SELECT 1 FROM clients WHERE name=?", (company,), one=True): raise ValueError("This company is already registered. Sign in, or ask your company admin.")
    cid = q("INSERT INTO clients(name,config,created) VALUES(?,?,?)", (company, json.dumps(DEFAULT_CFG), now()), write=True)
    salt = secrets.token_bytes(16)
    q("INSERT INTO users(client_id,username,salt,pw,role) VALUES(?,?,?,?,?)", (cid, username, salt, _hash(password, salt), "admin"), write=True)
    log(cid, username, "register", None, company=company); return cid

def login(company, username, password):
    key = (company.strip().lower(), username.strip().lower()); f = _FAILS.get(key, (0, 0))
    if f[0] >= 5 and time.time() < f[1]: raise PermissionError("Too many failed attempts. Try again in a few minutes.")
    r = q("SELECT u.*, c.name company FROM users u JOIN clients c ON c.id=u.client_id WHERE c.name=? AND u.username=?", (company.strip(), username.strip()), one=True)
    ok = r is not None and hmac.compare_digest(_hash(password, r["salt"]), r["pw"])
    if not ok:
        _FAILS[key] = (f[0] + 1, time.time() + 300); raise PermissionError("Invalid company, username or password.")
    _FAILS.pop(key, None); tok = secrets.token_urlsafe(32)
    q("INSERT INTO sessions VALUES(?,?,?)", (hashlib.sha256(tok.encode()).hexdigest(), r["id"], time.time() + 12 * 3600), write=True)
    log(r["client_id"], r["username"], "login", None); return tok, dict(company=r["company"], username=r["username"], role=r["role"])

def user_from_token(tok):
    r = q("SELECT s.expires, u.id user_id, u.client_id, u.username, u.role, c.name company FROM sessions s JOIN users u ON u.id=s.user_id JOIN clients c ON c.id=u.client_id WHERE s.token=?", (hashlib.sha256(tok.encode()).hexdigest(),), one=True)
    return dict(r) if r and r["expires"] > time.time() else None

def logout(tok): q("DELETE FROM sessions WHERE token=?", (hashlib.sha256(tok.encode()).hexdigest(),), write=True)
def get_config(cid): return {**DEFAULT_CFG, **json.loads(q("SELECT config FROM clients WHERE id=?", (cid,), one=True)["config"])}
def set_config(cid, cfg): q("UPDATE clients SET config=? WHERE id=?", (json.dumps(cfg), cid), write=True)

def add_model(cid, version, path, summary):
    q("UPDATE models SET active=0 WHERE client_id=?", (cid,), write=True)
    q("INSERT INTO models(client_id,version,path,active,summary,created) VALUES(?,?,?,?,?,?)", (cid, version, str(path), 1, json.dumps(summary, default=str), now()), write=True)
def active_model(cid): return q("SELECT * FROM models WHERE client_id=? AND active=1", (cid,), one=True)
def list_models(cid): return [dict(r, summary=json.loads(r["summary"])) for r in q("SELECT id,version,active,summary,created FROM models WHERE client_id=? ORDER BY id DESC", (cid,))]

def log(cid, actor, event, job_id=None, **detail):
    q("INSERT INTO audit(client_id,ts,actor,event,job_id,detail) VALUES(?,?,?,?,?,?)", (cid, now(), actor, event, job_id, json.dumps(detail, default=str)), write=True)
def list_audit(cid, job_id=None, limit=300):
    sql, a = "SELECT * FROM audit WHERE client_id=?" + (" AND job_id=?" if job_id else "") + " ORDER BY id DESC LIMIT ?", ((cid, job_id, limit) if job_id else (cid, limit))
    return [dict(r, detail=json.loads(r["detail"] or "{}")) for r in q(sql, a)]
