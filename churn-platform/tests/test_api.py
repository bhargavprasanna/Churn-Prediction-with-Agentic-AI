import sys, os, time, pathlib, tempfile, pytest
os.environ["DATA_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "backend"))
from fastapi.testclient import TestClient
from app.main import app
c = TestClient(app); D = pathlib.Path(__file__).parents[1] / "sample_data"
def reg(co, user="admin"):
    r = c.post("/api/auth/register", json={"company": co, "username": user, "password": "Passw0rd!x"}); assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["token"]}
def run(path, name, h, name_file=None):
    jid = c.post(f"/api/{path}", files={"file": (name, open(D / name, "rb"), "text/csv")}, headers=h).json()["job_id"]
    for _ in range(400):
        j = c.get(f"/api/jobs/{jid}", headers=h).json()
        if j["state"] in ("Awaiting approval", "Completed", "Failed"): return jid, j
        time.sleep(.5)
A = reg("Acme Music"); B = reg("Beta Video")

def test_auth():
    assert c.get("/api/jobs").status_code == 401
    assert c.post("/api/auth/login", json={"company": "Acme Music", "username": "admin", "password": "wrong"}).status_code == 401
    assert c.post("/api/auth/register", json={"company": "acme music", "username": "x1x", "password": "Passw0rd!x"}).status_code == 400

@pytest.mark.parametrize("dom", ["spotify", "netflix", "amazon", "saas"])
def test_train_then_predict(dom):
    h = A if dom in ("spotify", "saas") else B
    _, t = run("train", f"{dom}_train.csv", h); assert t["state"] == "Completed", t
    ho = t["train_result"]["metrics"]; best = ho["held_out"][ho["selected"]]
    assert len(ho["held_out"]) >= 7; print(f"\n{dom}: best={ho['selected']} acc={best['accuracy']} bal={best['balanced_accuracy']} recall={best['recall']} auc={best['roc_auc']}")
    jid, p = run("predict", f"{dom}_predict.csv", h); assert p["state"] == "Awaiting approval", p
    assert p["dashboard"]["model"]["mode"] == "trained_model" and p["dashboard"]["domain"] and p["dashboard"]["customers_scored"] == 300
    rows = c.get(f"/api/jobs/{jid}/customers", headers=h).json(); assert not any("email" in str(r).lower() for r in rows[:5])
    print("  ", p["dashboard"]["high"], "high /", p["dashboard"]["medium"], "medium; avg", p["dashboard"]["avg_score"], "; offer:", next(r for r in rows if r["offer"])["offer"]["offer_type"])

def test_isolation_and_flow():
    jid, _ = run("predict", "saas_predict.csv", A)
    assert c.get(f"/api/jobs/{jid}", headers=B).status_code == 404 and c.get(f"/api/jobs/{jid}/audit", headers=B).status_code in (404,)
    assert jid not in [j["id"] for j in c.get("/api/jobs", headers=B).json()]
    ids = [r["customer_id"] for r in c.get(f"/api/jobs/{jid}/customers", headers=A).json() if r["offer"]][:6]
    assert c.post(f"/api/jobs/{jid}/approve", json={"customer_ids": ids}, headers=A).json()["approved"] == len(ids)
    assert c.post(f"/api/jobs/{jid}/deliver", headers=A).json()["processed"] == len(ids)
    log = c.get("/api/audit", headers=A).json(); assert all(e["title"] and e["explanation"] for e in log); assert any(e["event"] == "offers_approved" for e in log)
    assert not any(e["job_id"] == jid for e in c.get("/api/audit", headers=B).json())

def test_predict_rejects_wrong_file_and_cold_start():
    C = reg("Gamma Co"); _, p = run("predict", "spotify_predict.csv", C); assert p["dashboard"]["model"]["mode"] == "rule_based_fallback"
    _, t = run("train", "spotify_predict.csv", C); assert t["state"] == "Failed" and "churn label" in t["reason"]
    _, t = run("train", "saas_train.csv", C); assert t["state"] == "Completed"
    _, p = run("predict", "netflix_predict.csv", C); assert p["state"] == "Failed" and "does not match" in p["reason"], p
