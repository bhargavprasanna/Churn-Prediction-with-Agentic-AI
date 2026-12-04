"""API tests: auth, uploads, train/predict, approval + delivery, isolation between companies, config, audit."""
import time, pytest
from conftest import make_df

# ---------- basics ----------
def test_health_and_ui(client):
    assert client.get("/api/health").json() == {"ok": True}
    r = client.get("/"); assert r.status_code == 200 and "Churn Prediction System" in r.text

# ---------- auth ----------
def test_protected_endpoints_need_login(client):
    for path in ["/api/me", "/api/jobs", "/api/models", "/api/audit", "/api/config"]: assert client.get(path).status_code == 401
    assert client.get("/api/me", headers={"Authorization": "Bearer nonsense"}).status_code == 401

@pytest.mark.parametrize("body,msg", [
    ({"company": "X", "username": "adminuser", "password": "Passw0rd!x"}, "Company name"),
    ({"company": "Valid Co", "username": "a b", "password": "Passw0rd!x"}, "Username"),
    ({"company": "Valid Co", "username": "adminuser", "password": "short"}, "Password")])
def test_register_validation(client, body, msg):
    r = client.post("/api/auth/register", json=body); assert r.status_code == 400 and msg in r.json()["detail"]

def test_register_login_logout(api, client):
    h, co = api.register("AuthCo")
    me = client.get("/api/me", headers=h).json(); assert me["company"] == co and me["role"] == "admin" and me["active_model"] is None
    assert client.post("/api/auth/register", json={"company": co.upper(), "username": "other1", "password": "Passw0rd!x"}).status_code == 400   # case-insensitive duplicate
    ok = client.post("/api/auth/login", json={"company": co, "username": "admin", "password": "Passw0rd!x"}); assert ok.status_code == 200 and ok.json()["token"]
    assert client.post("/api/auth/logout", headers=h).status_code == 200
    assert client.get("/api/me", headers=h).status_code == 401                         # token invalid after logout

def test_wrong_password_and_lockout(api, client):
    _, co = api.register("LockCo"); bad = {"company": co, "username": "admin", "password": "wrong-password"}
    for _ in range(5): assert client.post("/api/auth/login", json=bad).status_code == 401
    r = client.post("/api/auth/login", json={**bad, "password": "Passw0rd!x"})      # even the correct password is refused while locked
    assert r.status_code == 401 and "Too many" in r.json()["detail"]

# ---------- uploads ----------
def test_upload_validation(client, trained):
    h = trained[0]
    assert client.post("/api/train", files={"file": ("data.txt", "a,b", "text/plain")}, headers=h).status_code == 400
    r = client.post("/api/predict", files={"file": ("empty.csv", b"", "text/csv")}, headers=h); assert r.status_code == 400 and "parse" in r.json()["detail"].lower()

def test_train_requires_label(api, trained):
    _, job = api.run("train", trained[0], make_df(100, 3, label=False)); assert job["state"] == "Failed" and "churn label" in job["reason"]

def test_train_needs_enough_rows(api, trained):
    _, job = api.run("train", trained[0], make_df(30, 4)); assert job["state"] == "Failed" and "at least 50" in job["reason"]

# ---------- training result ----------
def test_training_result(client, trained):
    h, _, job = trained; t = job["train_result"]; mt = t["metrics"]
    assert t["version"].startswith("v") and t["domain"] == "music_streaming" and t["rows"] == 400
    assert len(mt["held_out"]) == 8 and mt["selected"] in mt["held_out"]
    assert mt["held_out"][mt["selected"]]["cv_auc"] == max(v["cv_auc"] for v in mt["held_out"].values())
    assert mt["held_out"][mt["selected"]]["roc_auc"] > 0.65
    assert t["top_features"] and "Email" not in str(t["top_features"])        # contact data never used as a feature
    models = client.get("/api/models", headers=h).json(); assert models[0]["active"] == 1 and models[0]["version"] == t["version"]
    assert client.get("/api/me", headers=h).json()["active_model"]["version"] == t["version"]

# ---------- prediction ----------
def test_prediction_dashboard(trained, predict_job):
    d = predict_job[2]["dashboard"]; assert d["customers_scored"] == 120 and d["high"] + d["medium"] + d["low"] == 120
    assert d["model"]["mode"] == "trained_model" and d["model"]["version"] == trained[2]["train_result"]["version"]
    assert d["insights"] and len(d["score_hist"]) == 10 and d["drift"]["status"] in ("stable", "possible drift")

def test_customers_sorted_and_no_contact_leak(client, predict_job):
    h, jid, _ = predict_job; r = client.get(f"/api/jobs/{jid}/customers", headers=h); rows = r.json()
    scores = [x["churn_score"] for x in rows]; assert scores == sorted(scores, reverse=True) and len(rows) == 120
    assert "@example.com" not in r.text and "+91987" not in r.text and not any("email" in x for x in rows)
    assert all(x["offer"] for x in rows if x["risk_level"] != "Low") and all(x["offer"] is None for x in rows if x["risk_level"] == "Low")
    assert client.get(f"/api/jobs/{jid}/customers?level=High", headers=h).json() == [x for x in rows if x["risk_level"] == "High"]

def test_prediction_with_wrong_columns_fails(api, trained):
    import pandas as pd
    _, job = api.run("predict", trained[0], pd.DataFrame({"UserID": [f"u{i}" for i in range(20)], "Other": range(20)}))
    assert job["state"] == "Failed" and "does not match" in job["reason"]

def test_prediction_without_model_uses_rules(api):
    h, _ = api.register("NoModel"); _, job = api.run("predict", h, make_df(60, 5, label=False))
    assert job["state"] == "Awaiting approval" and job["dashboard"]["model"]["mode"] == "rule_based_fallback"

# ---------- approval and delivery ----------
def test_deliver_requires_approval(client, predict_job):
    h, jid, _ = predict_job; assert client.post(f"/api/jobs/{jid}/deliver", headers=h).json()["processed"] == 0

def test_approve_and_deliver_flow(client, predict_job):
    h, jid, _ = predict_job; rows = client.get(f"/api/jobs/{jid}/customers", headers=h).json(); ids = [r["customer_id"] for r in rows if r["offer"]][:6]
    assert client.post(f"/api/jobs/{jid}/approve", json={"customer_ids": ids + ["not-a-customer"]}, headers=h).json()["approved"] == 6
    assert client.post(f"/api/jobs/{jid}/approve", json={"customer_ids": ids}, headers=h).json()["approved"] == 0     # cannot approve twice
    assert client.post(f"/api/jobs/{jid}/deliver", headers=h).json()["processed"] == 6
    after = {r["customer_id"]: r["offer"]["status"] for r in client.get(f"/api/jobs/{jid}/customers", headers=h).json() if r["offer"]}
    assert {after[i] for i in ids} <= {"Sent (simulated)", "Skipped: no consent", "Skipped: no valid contact"}
    assert sum(s == "Pending" for s in after.values()) == len(after) - 6                   # unapproved offers untouched
    assert client.post(f"/api/jobs/{jid}/deliver", headers=h).json()["processed"] == 0                                 # idempotent
    assert client.get(f"/api/jobs/{jid}", headers=h).json()["state"] == "Completed"

def test_send_test_and_cancel(client, predict_job):
    h, jid, _ = predict_job; assert "nothing was sent" in client.post(f"/api/jobs/{jid}/send-test", headers=h).json()["status"].lower()
    assert client.post(f"/api/jobs/{jid}/cancel", headers=h).json()["state"] == "Cancelled"
    assert client.get(f"/api/jobs/{jid}", headers=h).json()["state"] == "Cancelled"

def test_export_csv(client, predict_job):
    h, jid, _ = predict_job; r = client.get(f"/api/jobs/{jid}/export.csv", headers=h)
    lines = r.text.strip().splitlines(); assert r.headers["content-type"].startswith("text/csv") and lines[0].startswith("customer_id,plan,churn_score,risk_level") and len(lines) == 121
    assert "@example.com" not in r.text

# ---------- isolation between companies ----------
def test_companies_cannot_see_each_other(api, client, trained, predict_job):
    h_a, jid, _ = predict_job; h_b, _ = api.register("Other")
    assert client.get(f"/api/jobs/{jid}", headers=h_b).status_code == 404
    for sub in ("customers", "export.csv"): assert client.get(f"/api/jobs/{jid}/{sub}", headers=h_b).status_code == 404
    assert client.post(f"/api/jobs/{jid}/approve", json={"customer_ids": ["x"]}, headers=h_b).status_code == 404
    assert client.get("/api/jobs", headers=h_b).json() == [] and client.get("/api/models", headers=h_b).json() == []
    assert client.get(f"/api/audit?job_id={jid}", headers=h_b).status_code == 404 and client.get("/api/audit", headers=h_b).json() != client.get("/api/audit", headers=h_a).json()
    assert jid in [j["id"] for j in client.get("/api/jobs", headers=h_a).json()]

# ---------- settings ----------
def test_config_validation_and_effect(api, client, trained):
    h = trained[0]; assert client.get("/api/config", headers=h).json()["high_threshold"] == 0.5
    assert client.post("/api/config", json={"high_threshold": 0.2, "medium_threshold": 0.4}, headers=h).status_code == 400
    assert client.post("/api/config", json={"high_threshold": 1.5, "medium_threshold": 0.4}, headers=h).status_code == 400
    try:
        _, base = api.run("predict", h, make_df(120, 6, label=False))
        assert client.post("/api/config", json={"high_threshold": 0.999, "medium_threshold": 0.998}, headers=h).status_code == 200
        _, strict = api.run("predict", h, make_df(120, 6, label=False))
        assert strict["dashboard"]["high"] <= base["dashboard"]["high"] and strict["dashboard"]["high"] + strict["dashboard"]["medium"] <= base["dashboard"]["high"] + base["dashboard"]["medium"]
        assert any(e["event"] == "config_changed" and "0.999" in e["explanation"] for e in client.get("/api/audit", headers=h).json())
    finally: client.post("/api/config", json={"high_threshold": 0.5, "medium_threshold": 0.25}, headers=h)

# ---------- audit ----------
def test_audit_is_explained_and_filterable(client, trained, predict_job):
    h, jid, _ = predict_job; log = client.get("/api/audit", headers=h).json(); events = {e["event"] for e in log}
    assert {"train_requested", "model_trained", "predict_requested", "scored", "DataAgent_ok", "MLAgent_ok"} <= events
    assert all(e["title"] and len(e["explanation"]) > 20 and e["ts"] for e in log) and "?" not in "".join(e["explanation"] for e in log if e["event"] == "model_trained")
    one = client.get(f"/api/audit?job_id={jid}", headers=h).json(); assert one and all(e["job_id"] == jid for e in one)
    assert next(e for e in log if e["event"] == "model_trained")["actor"] == "admin"

# ---------- samples ----------
def test_samples(client, trained):
    h = trained[0]; names = client.get("/api/samples", headers=h).json(); assert "spotify_train.csv" in names and "spotify_predict.csv" in names
    r = client.get("/api/samples/spotify_train.csv", headers=h); assert r.status_code == 200 and r.text.startswith("UserID")
    for bad in ("../main.py", "..%2Fmain.py", "nope.csv"): assert client.get(f"/api/samples/{bad}", headers=h).status_code == 404
