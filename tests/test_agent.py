"""Unit tests for the agents (no HTTP): data preparation, ML, risk, offers, visuals, orchestrator, delivery."""
import numpy as np, pandas as pd, pytest
from conftest import make_df
from app import agents as A
from app.agents import (DataAgent, MLAgent, RiskAgent, OfferAgent, VisualAgent, PipelineOrchestrator, ValidationError, TransientError,
                        toks, infer_sign, detect_domain, detect_roles, plan_tier, driver_offer, f1_threshold, make_models, deliver)
CFG = {"high_threshold": .5, "medium_threshold": .25, "max_retries": 3}

@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for k in ("audit", "save", "model"): monkeypatch.setitem(A.HOOKS, k, None)       # no database / disk writes
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)                          # never call the LLM in tests
    monkeypatch.setattr(A.time, "sleep", lambda s: None)
def data(df, kind="train", spec=None):
    ctx = {"raw": df, "kind": kind, "config": CFG}
    if spec: ctx["spec"] = spec
    return DataAgent().execute(ctx)

# ---------- helpers ----------
def test_toks_splits_camel_and_snake_case():
    assert toks("UserID") == ["user", "id"] and toks("customerID") == ["customer", "id"] and toks("listening_time_hrs") == ["listening", "time", "hrs"]

@pytest.mark.parametrize("col,sign", [("AdsListened", 1), ("support_tickets", 1), ("days_since_last_order", 1), ("returns", 1), ("payment_issues", 1),
                                      ("ListeningTimeHrs", -1), ("orders_placed", -1), ("logins_30d", -1), ("tenure_months", -1), ("random_col", 0)])
def test_infer_sign(col, sign): assert infer_sign(col) == sign

@pytest.mark.parametrize("cols,dom", [(["ListeningTimeHrs", "SongsPlayed", "AdsListened"], "music_streaming"), (["movies_watched", "devices_used", "watch_time_hrs"], "video_streaming"),
                                      (["orders_placed", "cart_abandon_rate", "returns"], "e_commerce"), (["foo", "bar"], "generic_subscription")])
def test_detect_domain(cols, dom): assert detect_domain(cols) == dom

def test_detect_roles():
    r = detect_roles(make_df(50)); assert (r["UserID"], r["Email"], r["Phone"], r["MarketingConsent"], r["SubscriptionType"], r["MonthlyFee"], r["IsChurned"]) == ("id", "email", "phone", "consent", "plan", "revenue", "label")

# ---------- DataAgent ----------
def test_fit_builds_numeric_features_and_protects_contacts():
    ctx = data(make_df(100)); X = ctx["X"]
    assert not X.isna().any().any() and all(pd.api.types.is_numeric_dtype(t) for t in X.dtypes)
    assert not {"Email", "Phone", "UserID", "Name", "IsChurned", "MarketingConsent"} & set(X.columns)
    assert "ListeningTimeHrs" in X.columns and any(c.startswith("SubscriptionType__") for c in X.columns)
    assert "Name" in ctx["spec"]["dropped"]                                                           # high-cardinality text (likely PII) dropped
    c = ctx["contacts"][ctx["ids"][0]]; assert c["email"].endswith("@example.com") and "consent" in c  # contacts kept in a separate store
    assert ctx["domain"] == "music_streaming" and ctx["revenue_col"] == "MonthlyFee" and ctx["signs"]["AdsListened"] == 1

def test_labels_are_normalised():
    df = make_df(80); df["IsChurned"] = np.where(df["IsChurned"] == 1, "Yes", "No"); y = data(df)["y"]; assert set(y.unique()) == {0, 1}

def test_duplicates_removed_and_ids_generated():
    df = make_df(60); ctx = data(pd.concat([df, df.head(10)])); assert len(ctx["ids"]) == 60 and any("duplicate" in l for l in ctx["quality"]["log"])
    ctx = data(df.drop(columns="UserID")); assert ctx["ids"][0] == "row0" and any("generated" in l for l in ctx["quality"]["log"])

def test_missing_values_dates_and_constants():
    df = make_df(60); df.loc[:9, "ListeningTimeHrs"] = np.nan; df["LastLogin"] = pd.date_range("2026-01-01", periods=60).astype(str); df["Const"] = 1
    ctx = data(df); X = ctx["X"]; assert not X.isna().any().any() and ctx["quality"]["missing_values"] >= 10
    assert "LastLogin" in X.columns and "Const" not in X.columns and X["LastLogin"].max() == 59

def test_train_without_label_is_rejected():
    with pytest.raises(ValidationError, match="churn label"): data(make_df(60, label=False))
def test_too_few_rows_is_rejected():
    with pytest.raises(ValidationError, match="at least 5"): data(make_df(3))

def test_apply_mode_matches_training_schema():
    spec = data(make_df(100))["spec"]; new = make_df(30, 7, label=True).sample(frac=1, random_state=1); new["Extra"] = 5; new.loc[new.index[0], "SubscriptionType"] = "Mystery"
    ctx = data(new, "predict", spec); assert list(ctx["X"].columns) == spec["columns"] and ctx["y"] is None and any("ignored" in l for l in ctx["quality"]["log"])
    plan_cols = [c for c in ctx["X"].columns if c.startswith("SubscriptionType__")]
    assert ctx["X"].iloc[0][plan_cols].sum() == 0                                                     # first row has the unseen plan: all zeros

def test_apply_mode_fills_a_few_missing_columns_but_rejects_mismatched_file():
    spec = data(make_df(100))["spec"]; ok = data(make_df(30, 8, label=False).drop(columns=["AppOpens"]), "predict", spec)
    assert "AppOpens" in ok["X"].columns and any("missing" in l for l in ok["quality"]["log"])
    with pytest.raises(ValidationError, match="does not match"): data(pd.DataFrame({"UserID": range(20), "Other": range(20)}), "predict", spec)

# ---------- MLAgent ----------
@pytest.fixture(scope="module")
def trained_ctx():
    pytest.importorskip("sklearn"); ctx = data(make_df(300, 11)); return MLAgent().execute(ctx)

def test_training_compares_eight_models_and_picks_best_by_cv(trained_ctx):
    mt = trained_ctx["bundle"]["metrics"]; ho = mt["held_out"]
    assert set(ho) == {"random_forest", "extra_trees", "gradient_boosting", "logistic_regression", "naive_bayes", "svm", "ensemble_voting", "ensemble_stacking"}
    assert ho[mt["selected"]]["cv_auc"] == max(v["cv_auc"] for v in ho.values()) and ho[mt["selected"]]["roc_auc"] > 0.65
    assert all(.05 <= v["threshold"] <= .95 and 0 <= v["accuracy"] <= 1 for v in ho.values()) and mt["n_train"] + mt["n_test"] == 300

def test_bundle_contents_and_calibration(trained_ctx):
    b = trained_ctx["bundle"]; p = b["model"].predict_proba(trained_ctx["X"])[:, 1]
    assert {"model", "columns", "spec", "imp", "sign", "mu", "sd", "metrics", "version", "trained_at", "train_mean_score", "top_features"} <= set(b) and b["version"].startswith("v")
    assert np.all((p >= 0) & (p <= 1)) and abs(p.mean() - trained_ctx["y"].mean()) < .1                    # calibrated: average score ~ real churn rate
    assert abs(b["imp"].sum() - 1) < 1e-6 and len(b["top_features"]) <= 10

def test_prediction_uses_saved_bundle(trained_ctx):
    b = trained_ctx["bundle"]; ctx = data(make_df(80, 12, label=False), "predict", b["spec"]); ctx["bundle"] = b; out = MLAgent().execute(ctx)
    assert len(out["probs"]) == 80 and out["model"]["version"] == b["version"] and out["model"]["mode"] == "trained_model" and out["drift"]["status"] in ("stable", "possible drift")
    assert out["contrib"].shape == out["X"].shape

def test_training_rejects_tiny_or_single_class_data():
    with pytest.raises(ValidationError, match="Training needs"): MLAgent().execute(data(make_df(30, 13)))
    df = make_df(200, 14); df["IsChurned"] = 0
    with pytest.raises(ValidationError, match="Training needs"): MLAgent().execute(data(df))

def test_cold_start_rules_rank_risky_customers_higher():
    df = make_df(200, 15); truth = df.pop("IsChurned"); out = MLAgent().execute(data(df, "predict"))
    assert out["model"]["mode"] == "rule_based_fallback" and np.all((out["probs"] >= 0) & (out["probs"] <= 1)) and np.corrcoef(out["probs"], truth)[0, 1] > .2
def test_cold_start_without_known_signals_is_rejected():
    r = np.random.default_rng(1); df = pd.DataFrame({"id": range(30), "foo": r.random(30), "bar": r.random(30)})
    with pytest.raises(ValidationError, match="No trained model"): MLAgent().execute(data(df, "predict"))

def test_f1_threshold_and_model_menu():
    thr = f1_threshold(np.array([0, 0, 1, 1]), np.array([.1, .2, .8, .9])); assert .05 <= thr <= .95 and ((np.array([.1, .2, .8, .9]) >= thr).astype(int) == [0, 0, 1, 1]).all()
    assert {"svm", "ensemble_stacking", "ensemble_voting"} <= set(make_models(500)) and not {"svm", "ensemble_stacking"} & set(make_models(5000)) and "ensemble_voting" in make_models(5000)

# ---------- RiskAgent ----------
def test_risk_levels_and_factors():
    ctx = dict(ids=["a", "b", "c"], probs=np.array([.9, .3, .05]), X=pd.DataFrame(np.zeros((3, 2)), columns=["f1", "f2"]), plan=np.array(["p"] * 3), revenue=None, config=CFG, model={"version": "m"},
               contrib=np.array([[.2, -.1], [.1, .05], [0, 0]]), Zvals=np.array([[1., 1.], [-1., 1.], [0., 0.]]))
    out = RiskAgent().execute(ctx)["assessments"]
    assert [x["risk_level"] for x in out] == ["High", "Medium", "Low"] and [f["feature"] for f in out[0]["top_factors"]] == ["f1"]   # negative contribution not shown
    assert out[1]["top_factors"][0] == {"feature": "f1", "direction": "low", "impact": .1} and out[2]["top_factors"] == []

# ---------- OfferAgent ----------
def test_plan_tier_and_driver_offers():
    assert (plan_tier("Free"), plan_tier("Silver"), plan_tier("Premium"), plan_tier("Enterprise")) == (0, 1, 2, 2)
    for feat, dom, want in [("AdsListened", "music_streaming", "Ad-free week"), ("payment_issues", "x", "Flexible payment plan"), ("support_tickets", "x", "Priority support callback"), ("devices_used", "x", "Extra device/profile slot"),
                            ("ListeningTimeHrs", "music_streaming", "Personalised playlist refresh"), ("watch_time_hrs", "video_streaming", "Curated watchlist + recommendations"),
                            ("orders_placed", "e_commerce", "Free-shipping coupon on next order"), ("watch_time", "generic", "Guided feature walkthrough"), ("zzz", "x", "Account health check-in")]:
        assert driver_offer(feat, dom) == want

def _assess(plan, level, feat, rev=100.0): return dict(customer_id=plan, plan=plan, churn_score=.8, risk_level=level, top_factors=[{"feature": feat, "direction": "high", "impact": .3}], monthly_charges=rev, model_version="m")
def test_offers_scale_with_plan_and_risk():
    ctx = dict(assessments=[_assess("Free", "High", "AdsListened"), _assess("Premium", "High", "AdsListened"), _assess("Premium", "Low", "AdsListened"), _assess("Silver", "Medium", "payment_issues")], domain="music_streaming")
    o = OfferAgent().execute(ctx)["offers"]
    assert o["Free"]["offer_type"] == "Ad-free week + 1-month premium upgrade trial" and o["Free"]["estimated_cost"] == 15.0 and o["Free"]["status"] == "Pending"
    assert "25% loyalty credit" in o["Premium"]["offer_type"] and o["Premium"]["plan_tier"] == "premium" and "not a guarantee" in o["Premium"]["rationale"]
    assert "Silver" in o and o["Silver"]["offer_type"].startswith("Flexible payment plan + 10% renewal discount") and len(o) == 3   # Low-risk customer gets no offer

# ---------- VisualAgent + full prediction pipeline ----------
def test_dashboard_from_rule_based_pipeline():
    ctx = {"raw": make_df(120, 16, label=False), "kind": "predict", "config": CFG}
    for ag in (DataAgent(), MLAgent(), RiskAgent(), OfferAgent(), VisualAgent()): ctx = ag.execute(ctx)
    d = ctx["dashboard"]; assert d["customers_scored"] == 120 and d["high"] + d["medium"] + d["low"] == 120 and sum(d["score_hist"]) == 120 and len(d["score_hist"]) == 10
    assert [p["avg_score"] for p in d["by_plan"]] == sorted((p["avg_score"] for p in d["by_plan"]), reverse=True) and "MonthlyFee" in d["revenue_at_risk"]
    assert len(d["insights"]) >= 3 and d["drift"]["status"] == "n/a" and d["domain"] == "music_streaming"
def test_revenue_at_risk_unavailable_without_revenue_column():
    ctx = {"raw": make_df(80, 17, label=False).drop(columns="MonthlyFee"), "kind": "predict", "config": CFG}
    for ag in (DataAgent(), MLAgent(), RiskAgent(), OfferAgent(), VisualAgent()): ctx = ag.execute(ctx)
    assert "unavailable" in ctx["dashboard"]["revenue_at_risk"].lower()

# ---------- Orchestrator ----------
class Fake(A.Agent):
    name = "Fake"
    def __init__(self, fail_times=0, exc=TransientError): self.calls, self.fail_times, self.exc = 0, fail_times, exc
    def execute(self, ctx):
        self.calls += 1
        if self.calls <= self.fail_times: raise self.exc("boom")
        ctx.update(assessments=[], offers={}, dashboard={}, contacts={}, model={"version": "x"}); return ctx
def job(df=None): return dict(id="j1", client_id=0, kind="predict", state="Queued", raw=df if df is not None else make_df(10), audit=[], config=dict(CFG), created_by="t", deliveries={})
events = lambda j: [e["event"] for e in j["audit"]]

def test_transient_failures_are_retried(monkeypatch):
    ag = Fake(fail_times=2); monkeypatch.setattr(A, "PREDICT_AGENTS", [ag]); j = job(); PipelineOrchestrator().run_workflow(j)
    assert ag.calls == 3 and j["state"] == "Awaiting approval" and {"Fake_retry_1", "Fake_retry_2", "Fake_ok", "scored"} <= set(events(j))
def test_retries_are_bounded(monkeypatch):
    ag = Fake(fail_times=99); monkeypatch.setattr(A, "PREDICT_AGENTS", [ag]); j = job(); PipelineOrchestrator().run_workflow(j)
    assert ag.calls == 3 and j["state"] == "Failed" and "failed after 3 attempts" in j["reason"] and j["finished"]
def test_validation_errors_are_not_retried(monkeypatch):
    ag = Fake(fail_times=99, exc=ValidationError); monkeypatch.setattr(A, "PREDICT_AGENTS", [ag]); j = job(); PipelineOrchestrator().run_workflow(j)
    assert ag.calls == 1 and j["state"] == "Failed" and j["reason"] == "boom" and "failed" in events(j)
def test_real_pipeline_fails_cleanly_on_bad_file():
    j = job(make_df(3, label=False)); PipelineOrchestrator().run_workflow(j); assert j["state"] == "Failed" and "at least 5" in j["reason"] and "raw" not in j
def test_cancelled_job_stops(monkeypatch):
    j = job()
    class Canceller(Fake):
        def execute(self, ctx): j["state"] = "Cancelled"; return super().execute(ctx)      # a user cancels while the first agent runs
    first, second = Canceller(), Fake(); monkeypatch.setattr(A, "PREDICT_AGENTS", [first, second]); PipelineOrchestrator().run_workflow(j)
    assert j["state"] == "Cancelled" and first.calls == 1 and second.calls == 0

# ---------- delivery adapter ----------
def _dj(status, **contact): return dict(id="j", client_id=0, audit=[], deliveries={}, offers={"c1": {"status": status}}, contacts={"c1": contact})
def test_delivery_rules():
    assert deliver(_dj("Pending", email="a@b.com", consent="yes"), "c1")["status"] == "Blocked: not approved"
    assert deliver(_dj("Approved", email="a@b.com", consent="no"), "c1")["status"] == "Skipped: no consent"
    assert deliver(_dj("Approved", email="", phone=float("nan"), consent="yes"), "c1")["status"] == "Skipped: no valid contact"
    j = _dj("Approved", email="a@b.com", consent="yes"); r = deliver(j, "c1"); assert r["status"] == "Simulated-sent" and r["channel"] == "email" and r["simulated"] and j["offers"]["c1"]["status"] == "Sent (simulated)"
    assert deliver(_dj("Approved", email="", phone="+919876543210", consent="Y"), "c1")["channel"] == "sms"
def test_delivery_is_idempotent():
    j = _dj("Approved", email="a@b.com", consent="yes"); first = deliver(j, "c1"); assert deliver(j, "c1") is first and events(j).count("delivery") == 1
