import io, os, csv, uuid, joblib
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException, Header, Depends
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from . import db
from .agents import PipelineOrchestrator, HOOKS, deliver, now
from .explain import explain

app = FastAPI(title="Churn Prediction System"); ORCH = PipelineOrchestrator(); JOBS: dict = {}
STATIC = Path(__file__).parent / "static"; SAMPLES = Path(os.getenv("SAMPLES_DIR") or Path(__file__).resolve().parents[2] / "sample_data")
cdir = lambda cid, sub: (db.DATA / "clients" / str(cid) / sub)

# ---- persistence + audit hooks used by the orchestrator ----
def _persist(job):
    try:
        p = cdir(job["client_id"], "jobs"); p.mkdir(parents=True, exist_ok=True); joblib.dump({k: v for k, v in job.items() if k != "raw"}, p / f"{job['id']}.pkl")
    except Exception: pass
def _audit(job, event, kw): db.log(job["client_id"], kw.get("actor") or job.get("created_by"), event, job["id"], **{k: v for k, v in kw.items() if k != "actor"})
def _model(job, b):
    p = cdir(job["client_id"], "models"); p.mkdir(parents=True, exist_ok=True); path = p / f"{b['version']}.joblib"; joblib.dump(b, path)
    m = b["metrics"]; db.add_model(job["client_id"], b["version"], path, dict(best=m["selected"], metrics=m["held_out"][m["selected"]], tested=len(m["held_out"]), domain=b["domain"], rows=b["n_rows"], trained_by=job["created_by"], job_id=job["id"]))
HOOKS.update(audit=_audit, save=_persist, model=_model)
for p in db.DATA.glob("clients/*/jobs/*.pkl"):
    try:
        j = joblib.load(p)
        if j["state"] in ("Queued", "Processing"): j.update(state="Failed", reason="Server restarted while processing; please upload again.")
        JOBS[j["id"]] = j
    except Exception: pass

# ---- auth ----
def user(authorization: str = Header(default=None)):
    u = db.user_from_token(authorization[7:]) if authorization and authorization.startswith("Bearer ") else None
    if not u: raise HTTPException(401, "Please sign in")
    return u
def J(jid, u):
    j = JOBS.get(jid)
    if not j or j["client_id"] != u["client_id"]: raise HTTPException(404, "Job not found")   # clients can never see each other's jobs
    return j
class Cred(BaseModel):
    company: str; username: str; password: str
@app.post("/api/auth/register")
def register(c: Cred):
    try: db.register(c.company, c.username, c.password)
    except ValueError as e: raise HTTPException(400, str(e))
    return login(c)
@app.post("/api/auth/login")
def login(c: Cred):
    try: tok, info = db.login(c.company, c.username, c.password)
    except PermissionError as e: raise HTTPException(401, str(e))
    return {"token": tok, **info}
@app.post("/api/auth/logout")
def logout(authorization: str = Header(default=None)):
    if authorization: db.logout(authorization[7:])
    return {"ok": True}
@app.get("/api/me")
def me(u=Depends(user)): return {k: u[k] for k in ("company", "username", "role")} | {"active_model": (db.list_models(u["client_id"]) or [None])[0]}

# ---- train / predict ----
async def _start(kind, bg, file, u):
    if not file.filename.lower().endswith(".csv"): raise HTTPException(400, "Please upload a .csv file")
    data = await file.read()
    if len(data) > 25_000_000: raise HTTPException(413, "File too large (max 25 MB)")
    try: df = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")
    except Exception as e: raise HTTPException(400, f"Cannot parse CSV: {e}")
    cid, jid = u["client_id"], uuid.uuid4().hex[:10]
    job = dict(id=jid, client_id=cid, kind=kind, state="Queued", created=now(), filename=file.filename, raw=df, audit=[], deliveries={}, created_by=u["username"], config=db.get_config(cid), model_version=None)
    JOBS[jid] = job; db.log(cid, u["username"], f"{kind}_requested", jid, filename=file.filename, rows=len(df))
    m = db.active_model(cid) if kind == "predict" else None
    bg.add_task(ORCH.run_workflow, job, joblib.load(m["path"]) if m else None); return {"job_id": jid}
@app.post("/api/train")
async def train(bg: BackgroundTasks, file: UploadFile = File(...), u=Depends(user)): return await _start("train", bg, file, u)
@app.post("/api/predict")
async def predict(bg: BackgroundTasks, file: UploadFile = File(...), u=Depends(user)): return await _start("predict", bg, file, u)

@app.get("/api/jobs")
def jobs(u=Depends(user)):
    L = [j for j in JOBS.values() if j["client_id"] == u["client_id"]]
    return [{k: j.get(k) for k in ("id", "kind", "state", "filename", "created", "model_version", "created_by", "reason")} for j in sorted(L, key=lambda j: j["created"], reverse=True)]
@app.get("/api/models")
def models(u=Depends(user)): return db.list_models(u["client_id"])
@app.get("/api/jobs/{jid}")
def job_status(jid: str, u=Depends(user)):
    j = J(jid, u); return {k: j.get(k) for k in ["id", "kind", "state", "reason", "filename", "created", "finished", "dashboard", "train_result", "model_version"]}
@app.get("/api/jobs/{jid}/customers")
def customers(jid: str, level: str = None, u=Depends(user)):
    j = J(jid, u); out = []
    for a in j.get("assessments", []):
        if level and a["risk_level"] != level: continue
        out.append({**a, "offer": j["offers"].get(a["customer_id"])})   # contact details never exposed
    return sorted(out, key=lambda a: -a["churn_score"])

class Approve(BaseModel):
    customer_ids: list[str]
@app.post("/api/jobs/{jid}/approve")
def approve(jid: str, body: Approve, u=Depends(user)):
    j = J(jid, u); n = 0
    for c in body.customer_ids:
        o = j["offers"].get(c)
        if o and o["status"] == "Pending": o.update(status="Approved", approval_id=f"APR-{uuid.uuid4().hex[:6]}"); n += 1
    ORCH.audit(j, "offers_approved", count=n, approver=u["username"], actor=u["username"]); _persist(j); return {"approved": n}
@app.post("/api/jobs/{jid}/deliver")
def do_deliver(jid: str, u=Depends(user)):
    j = J(jid, u); res = [deliver(j, c) for c, o in j["offers"].items() if o["status"] == "Approved"]
    if j["state"] == "Awaiting approval" and res: j["state"] = "Completed"; j["finished"] = now()
    _persist(j); return {"processed": len(res), "note": "Delivery is SIMULATED; no real message was sent."}
@app.post("/api/jobs/{jid}/send-test")
def send_test(jid: str, u=Depends(user)):
    j = J(jid, u); ORCH.audit(j, "send_test", actor=u["username"]); return {"status": "Simulated test message generated (nothing was sent)."}
@app.post("/api/jobs/{jid}/cancel")
def cancel(jid: str, u=Depends(user)):
    j = J(jid, u); j.update(state="Cancelled", reason="Cancelled by user", finished=now()); ORCH.audit(j, "cancelled", actor=u["username"]); _persist(j); return {"state": "Cancelled"}
@app.get("/api/jobs/{jid}/export.csv")
def export(jid: str, u=Depends(user)):
    j = J(jid, u); buf = io.StringIO(); w = csv.writer(buf)
    w.writerow(["customer_id", "plan", "churn_score", "risk_level", "top_factors", "offer", "status", "model_version"])
    for a in j.get("assessments", []):
        o = j["offers"].get(a["customer_id"], {})
        w.writerow([a["customer_id"], a["plan"], a["churn_score"], a["risk_level"], "; ".join(f"{f['direction']} {f['feature']}" for f in a["top_factors"]), o.get("offer_type", ""), o.get("status", ""), a["model_version"]])
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv", headers={"Content-Disposition": f"attachment; filename=churn_{jid}.csv"})

@app.get("/api/audit")
def audit_all(job_id: str = None, u=Depends(user)):
    if job_id: J(job_id, u)
    return [explain(r) for r in db.list_audit(u["client_id"], job_id)]
@app.get("/api/config")
def get_cfg(u=Depends(user)): return db.get_config(u["client_id"])
class Cfg(BaseModel):
    high_threshold: float; medium_threshold: float
@app.post("/api/config")
def set_cfg(c: Cfg, u=Depends(user)):
    if not 0 < c.medium_threshold < c.high_threshold <= 1: raise HTTPException(400, "Thresholds must satisfy 0 < medium < high <= 1")
    cfg = {**db.get_config(u["client_id"]), **c.model_dump()}; db.set_config(u["client_id"], cfg); db.log(u["client_id"], u["username"], "config_changed", None, **c.model_dump()); return cfg
@app.get("/api/samples")
def samples(u=Depends(user)): return sorted(p.name for p in SAMPLES.glob("*.csv")) if SAMPLES.exists() else []
@app.get("/api/samples/{name}")
def sample(name: str, u=Depends(user)):
    p = SAMPLES / name
    if "/" in name or "\\" in name or not p.is_file(): raise HTTPException(404, "No such sample")
    return FileResponse(p, media_type="text/csv", filename=name)
@app.get("/api/health")
def health(): return {"ok": True}
@app.get("/")
def index(): return FileResponse(STATIC / "index.html")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
