"""Tests for accounts, sessions, per-company settings, model registry, audit storage and audit explanations."""
import uuid, pytest
import conftest  # noqa: sets a temporary DATA_DIR before the database module is imported
from app import db
from app.explain import explain, E
co = lambda: f"Db Co {uuid.uuid4().hex[:8]}"
def acct(pw="Passw0rd!x"): c = co(); return c, db.register(c, "alice", pw)

def test_register_stores_a_salted_hash_not_the_password():
    c, cid = acct("Passw0rd!x"); u = db.q("SELECT * FROM users WHERE client_id=?", (cid,), one=True)
    assert u["role"] == "admin" and u["pw"] != "Passw0rd!x" and len(u["pw"]) == 64 and len(u["salt"]) == 16
    c2, cid2 = acct("Passw0rd!x"); assert db.q("SELECT pw FROM users WHERE client_id=?", (cid2,), one=True)["pw"] != u["pw"]   # same password, different salt

@pytest.mark.parametrize("company,user,pw,msg", [("X", "alice", "Passw0rd!x", "Company"), ("Okay Co", "a!", "Passw0rd!x", "Username"), ("Okay Co", "alice", "short", "Password")])
def test_register_rejects_bad_input(company, user, pw, msg):
    with pytest.raises(ValueError, match=msg): db.register(company, user, pw)
def test_duplicate_company_is_case_insensitive():
    c, _ = acct()
    with pytest.raises(ValueError, match="already registered"): db.register(c.upper(), "bob12", "Passw0rd!x")

def test_login_errors_do_not_reveal_which_part_was_wrong():
    c, _ = acct(); msgs = []
    for args in [(c, "alice", "wrong-pass"), (c, "nobody", "Passw0rd!x"), ("No Such Company", "alice", "Passw0rd!x")]:
        with pytest.raises(PermissionError) as e: db.login(*args)
        msgs.append(str(e.value))
    assert len(set(msgs)) == 1

def test_login_lockout_after_five_failures():
    c, _ = acct()
    for _ in range(5):
        with pytest.raises(PermissionError, match="Invalid"): db.login(c, "alice", "bad-password")
    with pytest.raises(PermissionError, match="Too many"): db.login(c, "alice", "Passw0rd!x")

def test_session_lifecycle():
    c, cid = acct(); tok, info = db.login(c, "alice", "Passw0rd!x"); assert info["role"] == "admin"
    u = db.user_from_token(tok); assert u["client_id"] == cid and u["username"] == "alice" and u["company"] == c
    assert tok not in str([dict(r) for r in db.q("SELECT token FROM sessions")])                                                    # only a hash is stored
    assert db.user_from_token("garbage") is None
    db.q("UPDATE sessions SET expires=0 WHERE token=?", (__import__("hashlib").sha256(tok.encode()).hexdigest(),), write=True); assert db.user_from_token(tok) is None   # expired
    tok2, _ = db.login(c, "alice", "Passw0rd!x"); db.logout(tok2); assert db.user_from_token(tok2) is None

def test_config_defaults_and_update_are_per_company():
    _, a = acct(); _, b = acct(); assert db.get_config(a) == db.DEFAULT_CFG
    db.set_config(a, {**db.DEFAULT_CFG, "high_threshold": .8}); assert db.get_config(a)["high_threshold"] == .8 and db.get_config(b)["high_threshold"] == .5

def test_model_registry_keeps_one_active_version_per_company():
    _, a = acct(); _, b = acct(); assert db.active_model(a) is None
    db.add_model(a, "v1", "/tmp/v1", {"best": "svm"}); db.add_model(a, "v2", "/tmp/v2", {"best": "random_forest"}); db.add_model(b, "vb", "/tmp/vb", {"best": "naive_bayes"})
    assert db.active_model(a)["version"] == "v2" and db.active_model(b)["version"] == "vb"
    L = db.list_models(a); assert [m["version"] for m in L] == ["v2", "v1"] and [m["active"] for m in L] == [1, 0] and L[0]["summary"]["best"] == "random_forest"

def test_audit_is_ordered_filtered_and_isolated():
    _, a = acct(); _, b = acct(); db.log(a, "alice", "first", "job1", n=1); db.log(a, "alice", "second", "job2"); db.log(b, "bob", "other")
    L = db.list_audit(a); assert [e["event"] for e in L][:3] == ["second", "first", "register"] and L[1]["detail"] == {"n": 1}
    assert [e["event"] for e in db.list_audit(a, "job1")] == ["first"] and all(e["actor"] != "bob" for e in L)

# ---------- explain.py ----------
def test_every_known_event_has_title_and_text():
    for ev, (title, text) in E.items(): assert title and len(text) > 15, ev
def test_explain_fills_details_and_tolerates_gaps():
    e = explain({"ts": "t", "actor": "a", "event": "offers_approved", "job_id": "j", "detail": {"approver": "alice", "count": 3}}); assert "alice approved 3 offers" in e["explanation"] and e["title"] == "Offers approved"
    assert "?" in explain({"ts": "t", "actor": "a", "event": "offers_approved", "job_id": None, "detail": {}})["explanation"]           # missing detail never crashes
def test_explain_retry_and_unknown_events():
    r = explain({"ts": "t", "actor": None, "event": "MLAgent_retry_2", "job_id": None, "detail": {}}); assert r["title"] == "Agent retried" and "MLAgent" in r["explanation"] and "attempt 2" in r["explanation"]
    u = explain({"ts": "t", "actor": None, "event": "some_new_event", "job_id": None, "detail": {}}); assert u["title"] == "Some new event" and u["explanation"]
