"""Agentic pipeline: Orchestrator + Data/ML/Risk/Offer/Visual agents (deck slides 11-14)."""
import os, re, time, hashlib
from abc import ABC, abstractmethod
from datetime import datetime, timezone
import warnings
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import precision_recall_curve, balanced_accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score, accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.inspection import permutation_importance
from sklearn.base import clone

now = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
CONFIG = {"high_threshold": 0.60, "medium_threshold": 0.35, "offer_cost_pct": 0.10, "max_retries": 3}

class ValidationError(Exception): """Bad data: actionable error, never retried."""
class TransientError(Exception): """Temporary failure: bounded retry."""

class Agent(ABC):
    name = "Agent"
    @abstractmethod
    def execute(self, ctx: dict) -> dict: ...
    def validate_output(self, ctx: dict) -> None: pass

# ---------------- Domain-adaptive helpers ----------------
def toks(c): return [t.lower() for t in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", str(c))]
POS_T = {"ad","ads","advert","adverts","complaint","complaints","ticket","tickets","late","failed","fail","issue","issues","cancel","cancelled","refund","refunds","return","returns","decline","skip","skips","skipped","inactive","overdue","dispute","downgrade","since","lapse","abandon","abandoned","error","errors","support"}
NEG_P = ("listen","watch","song","track","movie","show","episode","login","session","open","order","purchase","device","tenure","month","activity","usage","visit","stream","play","spend","engage","playlist","download","cart","review","hour","minute","duration","frequency","profile","subscri")
def infer_sign(name):
    t = toks(name)
    if any(x in POS_T for x in t): return 1
    if any(x.startswith(NEG_P) for x in t): return -1
    return 0
DOMAINS = {"music_streaming": {"listen","song","songs","track","playlist","ads","ad","music","artist"},
           "video_streaming": {"movie","movies","show","episode","watch","device","devices","profile","series"},
           "e_commerce": {"order","orders","cart","purchase","basket","returns","shipping","delivery"},
           "telecom/saas": {"tenure","charges","data","calls","sms","contract"}}
def detect_domain(cols):
    bag = {t for c in cols for t in toks(c)}; sc = {d: len(bag & k) for d, k in DOMAINS.items()}
    d = max(sc, key=sc.get); return d if sc[d] > 0 else "generic_subscription"
LABEL_T = {"churn","churned","exited","attrition","cancelled","canceled","left","target","label"}
PLAN_T = {"plan","subscription","tier","membership","package","contract"}
REV_T = {"monthly","charges","charge","mrr","arpu","revenue","fee","price","amount","spend","value"}
BIN = {"1":1,"1.0":1,"yes":1,"true":1,"y":1,"churned":1,"left":1,"cancelled":1,"0":0,"0.0":0,"no":0,"false":0,"n":0,"active":0,"stayed":0}

def detect_roles(df):
    roles, n = {}, len(df)
    for c in df.columns:
        t, s = set(toks(c)), df[c]; nu = s.nunique(dropna=True); low = str(c).lower()
        if t & {"email","mail"}: roles[c] = "email"
        elif t & {"phone","mobile","msisdn"}: roles[c] = "phone"
        elif t & {"consent","optin","opt"}: roles[c] = "consent"
        elif t & LABEL_T and nu <= 3: roles[c] = "label"
        elif (low == "id" or low.endswith("id")) and nu > .9 * n: roles[c] = "id"
        elif t & PLAN_T and nu <= 20: roles[c] = "plan"
        elif t & REV_T and pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s): roles[c] = "revenue"
        else: roles[c] = "feature"
    return roles

def llm_schema(df):
    """Agentic step: Claude interprets the schema. Only column names/dtypes/cardinality are sent (no cell values)."""
    if not os.getenv("ANTHROPIC_API_KEY"): return None
    try:
        import anthropic, json
        desc = [{"col": str(c), "dtype": str(df[c].dtype), "unique": int(df[c].nunique())} for c in df.columns]
        msg = anthropic.Anthropic().messages.create(model=os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6"), max_tokens=900, messages=[{"role": "user", "content":
            "Churn dataset schema: " + json.dumps(desc) + '\nReturn ONLY JSON: {"domain":"<business domain>","roles":{col:"id|label|plan|revenue|email|phone|consent|feature|drop"},"risk_direction":{numeric_feature_col: 1 if higher value means MORE churn risk, -1 if LESS, 0 unknown}}'}])
        txt = msg.content[0].text; return json.loads(txt[txt.index("{"): txt.rindex("}") + 1])
    except Exception: return None

class DataAgent(Agent):
    """Domain-adaptive preparation. Fit mode (training) learns the schema; apply mode (prediction) reuses the client's saved schema."""
    name = "DataAgent"
    def fit_spec(self, df, log):
        roles = detect_roles(df); domain = detect_domain(df.columns); llm = llm_schema(df); dirs = {}
        if llm:
            for c, r in (llm.get("roles") or {}).items():
                if c in df.columns and r in {"id","label","plan","revenue","email","phone","consent","feature","drop"}: roles[c] = r
            dirs = {c: int(v) for c, v in (llm.get("risk_direction") or {}).items() if c in df.columns and v in (-1, 0, 1)}
            domain = llm.get("domain") or domain; log.append("Schema interpreted with LLM assistance (names/dtypes only)")
        one = lambda r: next((c for c, v in roles.items() if v == r), None)
        spec = dict(roles=roles, domain=domain, id=one("id"), label=one("label"), plan=one("plan"), revenue=one("revenue"), email=one("email"), phone=one("phone"), consent=one("consent"),
                    dirs=dirs, feat={}, levels={}, medians={}, dropped=[], columns=[])
        skip = {c for c, v in roles.items() if v in ("id","label","email","phone","consent","drop")}
        for c in df.columns:
            if c in skip: continue
            s = df[c]
            if pd.api.types.is_bool_dtype(s): spec["feat"][c] = "bool"
            elif pd.api.types.is_numeric_dtype(s) or pd.to_numeric(s, errors="coerce").notna().mean() > .9: spec["feat"][c] = "num"
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore"); dt = pd.to_datetime(s, errors="coerce")
                if dt.notna().mean() > .9: spec["feat"][c] = "date"; log.append(f"'{c}' converted to days-since")
                elif s.nunique() <= 20: spec["feat"][c] = "cat"; spec["levels"][c] = sorted(s.dropna().astype(str).unique())
                else: spec["dropped"].append(c)
        if spec["dropped"]: log.append(f"Dropped high-cardinality text columns (likely names/PII): {spec['dropped']}")
        return spec
    def transform(self, df, spec, fit):
        cols, miss, absent = {}, 0, []
        for c, k in spec["feat"].items():
            if c in df: s = df[c]
            else: absent.append(c); s = pd.Series(np.nan, index=df.index, dtype=object if k == "cat" else float)
            if k == "cat":
                ss = s.astype(str)
                for lv in spec["levels"][c]: cols[f"{c}__{lv}"] = (ss == lv).astype(float)
            elif k == "bool": cols[c] = s.astype(str).str.strip().str.lower().isin({"true","1","1.0","yes","y"}).astype(float)
            else:
                if k == "num": v = pd.to_numeric(s, errors="coerce")
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore"); dt = pd.to_datetime(s, errors="coerce")
                    v = (dt.max() - dt).dt.days.astype(float)
                miss += int(v.isna().sum()); spec["medians"].setdefault(c, float(v.median()) if v.notna().any() else 0.0); cols[c] = v.fillna(spec["medians"][c])
        X = pd.DataFrame(cols, index=df.index)
        if fit: spec["columns"] = [c for c in X.columns if X[c].nunique() > 1]
        return X.reindex(columns=spec["columns"], fill_value=0.0), miss, absent
    def execute(self, ctx):
        df = ctx["raw"].copy(); df.columns = [str(c).strip() for c in df.columns]; log = []; spec = ctx.get("spec"); fit = spec is None
        if fit: spec = self.fit_spec(df, log)
        if len(df) < 5: raise ValidationError("Need at least 5 customer rows.")
        idc = spec["id"]
        if idc and idc in df:
            n0 = len(df); df = df.drop_duplicates(idc).reset_index(drop=True); ids = df[idc].astype(str).values
            if len(df) < n0: log.append(f"Removed {n0 - len(df)} duplicate customer rows")
        else: df = df.reset_index(drop=True); ids = np.array([f"row{i}" for i in range(len(df))]); log.append("No ID column found: generated row IDs")
        has = lambda k: spec.get(k) and spec[k] in df
        contacts = {cid: {k: df.at[i, spec[k]] for k in ("email","phone","consent") if has(k)} for i, cid in enumerate(ids)}
        y = None
        if ctx["kind"] == "train":
            if not has("label"): raise ValidationError("Training file must contain a churn label column (for example 'churn', 'churned' or 'left') with yes/no or 1/0 values.")
            y = df[spec["label"]].astype(str).str.strip().str.lower().map(BIN)
            if y.notna().sum() == 0: raise ValidationError(f"Could not read churn labels in column '{spec['label']}'. Use yes/no, true/false or 1/0.")
        elif has("label"): log.append(f"Label column '{spec['label']}' ignored for prediction")
        X, miss, absent = self.transform(df, spec, fit)
        if X.shape[1] == 0: raise ValidationError("No usable feature columns found.")
        if absent:
            if len(absent) / max(1, len(spec["feat"])) > .5: raise ValidationError(f"This file does not match the data your model was trained on. Missing columns: {absent[:8]}")
            log.append(f"Columns missing in this file were filled with training medians: {absent}")
        plan = df[spec["plan"]].astype(str).values if has("plan") else np.array(["-"] * len(df))
        rev = pd.to_numeric(df[spec["revenue"]], errors="coerce").values if has("revenue") else None
        signs = {c: spec["dirs"].get(c, infer_sign(c)) for c in X.columns if c in spec["feat"]}
        ctx.update(ids=ids, X=X, y=y, plan=plan, revenue=rev, revenue_col=spec["revenue"] if has("revenue") else None, contacts=contacts, domain=spec["domain"], signs=signs, spec=spec,
                   quality={"records": len(df), "missing_values": miss, "schema_status": "Valid", "log": log, "roles": {c: r for c, r in spec["roles"].items() if r != "feature"}, "domain": spec["domain"], "n_features": X.shape[1]})
        return ctx
    def validate_output(self, ctx): assert len(ctx["ids"]) == len(ctx["X"])

# ---------------- ML Agent: trains per client, then predicts with the client's saved model ----------------
def make_models(n):
    rf = RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced_subsample", random_state=42, n_jobs=-1)
    et = ExtraTreesClassifier(300, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)
    gb = HistGradientBoostingClassifier(learning_rate=.06, max_iter=150, max_leaf_nodes=12, l2_regularization=1.0, class_weight="balanced", random_state=42)
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=.5, max_iter=3000, class_weight="balanced"))
    nb = make_pipeline(StandardScaler(), GaussianNB())
    sv = make_pipeline(StandardScaler(), SVC(probability=True, class_weight="balanced", random_state=42))
    base = {"random_forest": rf, "extra_trees": et, "gradient_boosting": gb, "logistic_regression": lr, "naive_bayes": nb, "svm": sv}
    if n > 4000: base.pop("svm")  # SVM / stacking are slow on very large uploads
    est = list(base.items()); base["ensemble_voting"] = VotingClassifier(est, voting="soft")
    if n <= 4000: base["ensemble_stacking"] = StackingClassifier(est, final_estimator=LogisticRegression(max_iter=2000), cv=3)
    return base
def f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    if len(th) == 0: return .5
    f = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-9, None); return float(np.clip(th[int(np.argmax(f))], .05, .95))

class MLAgent(Agent):
    name = "MLAgent"
    def execute(self, ctx):
        if ctx["kind"] == "train": return self.train(ctx)
        return self.predict(ctx) if ctx.get("bundle") else self.fallback(ctx)
    def train(self, ctx):
        X, y = ctx["X"], ctx["y"]; m = y.notna(); Xl, yl = X[m], y[m].astype(int)
        if len(yl) < 50 or yl.nunique() < 2 or yl.value_counts().min() < 10:
            raise ValidationError(f"Training needs at least 50 labelled customers with at least 10 churned and 10 retained. Found {len(yl)} labelled rows ({dict(yl.value_counts())}).")
        Xtr, Xte, ytr, yte = train_test_split(Xl, yl, test_size=.25, stratify=yl, random_state=42); skf = StratifiedKFold(3, shuffle=True, random_state=42); res, fitted = {}, {}
        for k, mdl in make_models(len(Xl)).items():
            oof = cross_val_predict(mdl, Xtr, ytr, cv=skf, method="predict_proba", n_jobs=1)[:, 1]; thr = f1_threshold(ytr, oof)
            fit = clone(mdl).fit(Xtr, ytr); p = fit.predict_proba(Xte)[:, 1]; pred = (p >= thr).astype(int); fitted[k] = (mdl, fit)
            res[k] = {a: round(float(b), 3) for a, b in dict(accuracy=accuracy_score(yte, pred), balanced_accuracy=balanced_accuracy_score(yte, pred), recall=recall_score(yte, pred), precision=precision_score(yte, pred, zero_division=0),
                      f1=f1_score(yte, pred), roc_auc=roc_auc_score(yte, p), cv_auc=roc_auc_score(ytr, oof), threshold=thr).items()}
        best = max(res, key=lambda k: (res[k]["cv_auc"], res[k]["f1"]))   # chosen on cross-validation, reported on unseen test customers
        pi = permutation_importance(fitted[best][1], Xte, yte, scoring="roc_auc", n_repeats=5, random_state=42, n_jobs=1).importances_mean
        imp = np.clip(pi, 0, None); imp = imp / imp.sum() if imp.sum() > 0 else np.ones(X.shape[1]) / X.shape[1]
        final = CalibratedClassifierCV(clone(fitted[best][0]), method="sigmoid", cv=3).fit(Xl, yl)   # calibrated: score ~ real churn probability
        sign = np.array([np.sign(np.corrcoef(Xl[c], yl)[0, 1]) if Xl[c].std() > 0 else 0 for c in X.columns]); probs = final.predict_proba(X)[:, 1]
        metrics = {"selected": best, "selection_metric": "cross-validated ROC-AUC; results shown on 25% unseen customers", "held_out": res, "n_train": int(len(Xtr)), "n_test": int(len(Xte)), "churn_rate": round(float(yl.mean()), 3)}
        version = "v" + time.strftime("%Y%m%d-%H%M%S")
        ctx["bundle"] = dict(model=final, columns=list(X.columns), spec=ctx["spec"], imp=imp, sign=sign, mu=X.mean().values, sd=X.std().replace(0, 1).values, metrics=metrics, version=version,
                             trained_at=now(), train_mean_score=float(np.mean(probs)), domain=ctx["domain"], n_rows=int(len(yl)), top_features=sorted(zip(X.columns, imp.round(4).tolist()), key=lambda t: -t[1])[:10])
        ctx["model"] = dict(mode="trained_model", version=version, metrics=metrics, trained_at=now(), train_mean_score=float(np.mean(probs))); return ctx
    def predict(self, ctx):
        b = ctx["bundle"]; X = ctx["X"].reindex(columns=b["columns"], fill_value=0.0); probs = b["model"].predict_proba(X)[:, 1]; Z = (X.values - b["mu"]) / b["sd"]
        shift = abs(float(np.mean(probs)) - b["train_mean_score"])
        ctx.update(X=X, probs=probs, contrib=Z * (b["imp"] * b["sign"]), Zvals=Z, drift=dict(status="possible drift" if shift > .15 else "stable", note=f"Mean score {np.mean(probs):.2f} vs {b['train_mean_score']:.2f} at training. Retrain if the shift stays large."),
                   model=dict(mode="trained_model", version=b["version"], metrics=b["metrics"], trained_at=b["trained_at"], train_mean_score=b["train_mean_score"])); return ctx
    def fallback(self, ctx):
        X = ctx["X"]; Z = (X - X.mean()) / X.std().replace(0, 1); sg = ctx.get("signs", {}); sign = np.array([sg.get(c, 0) for c in X.columns], float); w = np.abs(sign)
        if w.sum() == 0: raise ValidationError("No trained model and no recognisable engagement/risk columns for rule-based scoring. Train a model first.")
        imp = w / w.sum(); probs = np.clip((X.rank(pct=True).values * (imp * sign)).sum(axis=1) + imp[sign < 0].sum(), 0, 1)
        ctx.update(probs=np.asarray(probs), contrib=Z.values * (imp * sign), Zvals=Z.values, model=dict(mode="rule_based_fallback", version="rules-" + time.strftime("%Y%m%d"), trained_at=now(), train_mean_score=float(np.mean(probs)),
                   metrics={"selected": "rule_based_fallback", "note": "No trained model for this company; scores are heuristic and not validated. Train a model first."})); return ctx
    def validate_output(self, ctx):
        if "probs" in ctx: assert np.all((ctx["probs"] >= 0) & (ctx["probs"] <= 1))

class RiskAgent(Agent):
    name = "RiskAgent"
    def execute(self, ctx):
        cfg, cols, out = ctx["config"], list(ctx["X"].columns), []
        for i, cid in enumerate(ctx["ids"]):
            s = float(ctx["probs"][i]); lvl = "High" if s >= cfg["high_threshold"] else "Medium" if s >= cfg["medium_threshold"] else "Low"
            order = np.argsort(-ctx["contrib"][i])[:3]
            factors = [{"feature": cols[j], "direction": "high" if ctx["Zvals"][i][j] > 0 else "low", "impact": round(float(ctx["contrib"][i][j]), 4)} for j in order if ctx["contrib"][i][j] > 0]
            rev = None if ctx["revenue"] is None or np.isnan(ctx["revenue"][i]) else float(ctx["revenue"][i])
            out.append(dict(customer_id=cid, plan=str(ctx["plan"][i]), churn_score=round(s, 3), risk_level=lvl, top_factors=factors, monthly_charges=rev, model_version=ctx["model"]["version"]))
        ctx["assessments"] = out; return ctx

# ---------------- Offer Agent: plan tier x risk level x churn driver ----------------
LOW_T, HIGH_T = {"free","trial","basic","starter","lite","student","standard","monthly"}, {"premium","pro","plus","family","annual","yearly","gold","platinum","enterprise","business","vip","unlimited","prime","duo"}
def plan_tier(p):
    t = set(toks(p)); return 2 if t & HIGH_T else 0 if t & LOW_T else 1
INCENTIVE = {("High", 0): ("1-month premium upgrade trial", .15), ("High", 1): ("20% off next 3 renewals", .20), ("High", 2): ("25% loyalty credit + dedicated success contact", .25),
             ("Medium", 0): ("bonus content / perks pack", .05), ("Medium", 1): ("10% renewal discount", .10), ("Medium", 2): ("early access + loyalty points", .08)}
def driver_offer(feature, domain):
    t = set(toks(feature))
    if t & {"ad","ads","advert","adverts"}: return "Ad-free week"
    if t & {"payment","payments","late","failed","overdue","billing"}: return "Flexible payment plan"
    if t & {"support","ticket","tickets","complaint","complaints"}: return "Priority support callback"
    if t & {"device","devices","profile","profiles"}: return "Extra device/profile slot"
    if t & {"since","inactive","recency","abandon","abandoned"} or any(x.startswith(("listen","watch","song","movie","order","login","open","session","purchase","cart")) for x in t):
        return {"music_streaming": "Personalised playlist refresh", "video_streaming": "Curated watchlist + recommendations", "e_commerce": "Free-shipping coupon on next order"}.get(domain, "Guided feature walkthrough")
    return "Account health check-in"

class OfferAgent(Agent):
    name = "OfferAgent"
    def _rationale(self, a, offer, tier):
        facts = ", ".join(f"{f['direction']} {f['feature']}" for f in a["top_factors"]) or "general risk"
        if os.getenv("ANTHROPIC_API_KEY"):  # optional LLM step; no contact data is sent
            try:
                import anthropic
                msg = anthropic.Anthropic().messages.create(model=os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6"), max_tokens=120, messages=[{"role": "user", "content":
                    f"In 2 sentences, justify offering '{offer}' to a '{a['plan']}' plan customer at {a['risk_level']} churn risk (score {a['churn_score']}). Drivers: {facts}. Do not promise retention."}])
                return msg.content[0].text.strip()
            except Exception: pass
        return f"{a['risk_level']} risk (score {a['churn_score']}) on the '{a['plan']}' plan, driven by {facts}. The offer targets the main driver and scales incentive to plan value. It is not a guarantee of retention."
    def execute(self, ctx):
        offers = {}; dom = ctx.get("domain", "")
        for a in ctx["assessments"]:
            if a["risk_level"] == "Low": a["clv_band"] = "n/a"; continue
            tier = plan_tier(a["plan"]); inc, pct = INCENTIVE[(a["risk_level"], tier)]
            main = next((driver_offer(f["feature"], dom) for f in a["top_factors"]), "Account health check-in"); m = a["monthly_charges"]
            offers[a["customer_id"]] = dict(offer_type=f"{main} + {inc}", incentive_pct=pct, plan_tier=["entry","standard","premium"][tier],
                estimated_cost=round(m * pct, 2) if m else None, rationale=self._rationale(a, f"{main} + {inc}", tier), status="Pending", approval_id=None)
        rev = [a["monthly_charges"] for a in ctx["assessments"] if a["monthly_charges"]]
        if len(rev) > 3:
            t1, t2 = np.percentile(rev, [33, 66])
            for a in ctx["assessments"]:
                m = a["monthly_charges"]; a["clv_band"] = a.get("clv_band") if a["risk_level"] == "Low" and m is None else ("n/a" if m is None else "Low" if m <= t1 else "Medium" if m <= t2 else "High")
        ctx["offers"] = offers; return ctx

# ---------------- Visual Agent: business insights ----------------
class VisualAgent(Agent):
    name = "VisualAgent"
    def execute(self, ctx):
        A = ctx["assessments"]; n = len(A); lv = lambda l: sum(a["risk_level"] == l for a in A); fc, plans = {}, {}
        for a in A:
            for f in a["top_factors"]:
                if a["risk_level"] == "High": fc[f["feature"]] = fc.get(f["feature"], 0) + 1
            p = plans.setdefault(a["plan"], dict(plan=a["plan"], customers=0, score=0.0, high=0)); p["customers"] += 1; p["score"] += a["churn_score"]; p["high"] += a["risk_level"] == "High"
        by_plan = sorted([dict(plan=p["plan"], customers=p["customers"], avg_score=round(p["score"] / p["customers"], 3), high_share=round(p["high"] / p["customers"], 3)) for p in plans.values()], key=lambda x: -x["avg_score"])
        hi = [a["monthly_charges"] for a in A if a["risk_level"] == "High" and a["monthly_charges"]]; allrev = [a["monthly_charges"] for a in A if a["monthly_charges"]]
        rc = ctx.get("revenue_col"); topf = sorted(fc.items(), key=lambda x: -x[1])[:5]; ins = []
        ins.append(f"{lv('High')} of {n} customers ({lv('High')/n:.0%}) are high risk and {lv('Medium')} are medium risk.")
        if len(by_plan) > 1: ins.append(f"The '{by_plan[0]['plan']}' plan has the highest average churn score ({by_plan[0]['avg_score']}); '{by_plan[-1]['plan']}' has the lowest ({by_plan[-1]['avg_score']}).")
        if topf: ins.append(f"Most common driver among high-risk customers: {topf[0][0]} ({topf[0][1]} customers). Target retention campaigns at it first.")
        if hi and allrev: ins.append(f"High-risk customers hold {sum(hi)/sum(allrev):.0%} of total '{rc}' (estimate, not measured revenue loss).")
        m = ctx["model"]["metrics"]
        ins.append(f"Scores come from {'the ' + m['selected'].replace('_', ' ') + ' model (best of ' + str(len(m['held_out'])) + ' models tested; held-out ROC-AUC ' + str(m['held_out'][m['selected']]['roc_auc']) + ')' if 'held_out' in m else 'transparent rules (no labels, unvalidated)'}.")
        cost = [o["estimated_cost"] for o in ctx["offers"].values() if o["estimated_cost"]]
        if cost: ins.append(f"Offering all proposed incentives would cost about {sum(cost):,.0f} per billing period at the configured rates; approve selectively.")
        hist = np.histogram([a["churn_score"] for a in A], bins=10, range=(0, 1))[0].tolist()
        ctx["dashboard"] = dict(customers_scored=n, high=lv("High"), medium=lv("Medium"), low=lv("Low"), avg_score=round(float(np.mean([a["churn_score"] for a in A])), 3),
            revenue_at_risk=(f"{sum(hi):,.0f} (estimate: sum of '{rc}' for High-risk customers)" if hi else "Estimate unavailable: no revenue field"),
            top_factors=topf, by_plan=by_plan, score_hist=hist, insights=ins, domain=ctx.get("domain"), model=ctx["model"], quality=ctx["quality"],
            drift=ctx.get("drift") or dict(status="n/a", note="Rule-based scoring has no training baseline."))
        return ctx

HOOKS = {"audit": None, "save": None, "model": None}
def audit(job, event, **kw):
    job["audit"].append({"ts": now(), "event": event, **{k: v for k, v in kw.items() if k != "actor"}})
    if HOOKS["audit"]: HOOKS["audit"](job, event, kw)
TRAIN_AGENTS = [DataAgent(), MLAgent()]; PREDICT_AGENTS = [DataAgent(), MLAgent(), RiskAgent(), OfferAgent(), VisualAgent()]

class PipelineOrchestrator:
    audit = staticmethod(audit)
    def run_workflow(self, job, bundle=None):
        job["state"] = "Processing"; audit(job, "workflow_started", kind=job["kind"]); ctx = {"raw": job.pop("raw"), "kind": job["kind"], "config": job["config"]}
        if bundle: ctx.update(bundle=bundle, spec=bundle["spec"]); job["model_version"] = bundle["version"]
        elif job["kind"] == "predict": audit(job, "no_model_fallback"); job["model_version"] = "rules"
        try:
            for ag in (TRAIN_AGENTS if job["kind"] == "train" else PREDICT_AGENTS):
                if job["state"] == "Cancelled": return
                ctx = self.handle_retry(ag, ctx, job)
            if job["kind"] == "train":
                b = ctx["bundle"]; HOOKS["model"] and HOOKS["model"](job, b); mt = b["metrics"]
                job.update(model_version=b["version"], dashboard=None, train_result=dict(version=b["version"], domain=b["domain"], rows=b["n_rows"], metrics=mt, top_features=b["top_features"], quality=ctx["quality"], trained_at=b["trained_at"]), state="Completed", finished=now())
                audit(job, "model_trained", version=b["version"], best=mt["selected"], auc=mt["held_out"][mt["selected"]]["roc_auc"], rows=b["n_rows"])
            else:
                job.update(assessments=ctx["assessments"], offers=ctx["offers"], dashboard=ctx["dashboard"], contacts=ctx["contacts"]); audit(job, "scored", n=len(ctx["assessments"]), model=ctx["model"]["version"]); job["state"] = "Awaiting approval"
        except ValidationError as e: self.fail(job, str(e))
        except Exception as e: self.fail(job, f"{type(e).__name__}: {e}")
        finally: HOOKS["save"] and HOOKS["save"](job)
    def handle_retry(self, ag, ctx, job):
        for attempt in range(1, job["config"]["max_retries"] + 1):
            try:
                ctx = ag.execute(ctx); ag.validate_output(ctx); audit(job, f"{ag.name}_ok"); return ctx
            except TransientError:
                audit(job, f"{ag.name}_retry_{attempt}"); time.sleep(0.2 * 2 ** attempt)
        raise RuntimeError(f"{ag.name} failed after {job['config']['max_retries']} attempts")
    def fail(self, job, reason): job.update(state="Failed", reason=reason, finished=now()); audit(job, "failed", reason=reason)

# --- FR-05 channel adapter: SIMULATED unless a real provider is wired in ---
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$"); PHONE_RE = re.compile(r"^\+?[0-9][0-9\- ]{7,14}$")
def deliver(job, cid):
    o, c = job["offers"][cid], job["contacts"].get(cid, {})
    key = f"{job['id']}:{cid}"                      # idempotency key
    if key in job["deliveries"]: return job["deliveries"][key]
    consent = str(c.get("consent", "")).strip().lower() in {"1", "yes", "true", "y"}
    email = "" if pd.isna(c.get("email")) else str(c.get("email") or ""); phone = "" if pd.isna(c.get("phone")) else str(c.get("phone") or "")
    if o["status"] != "Approved": r = {"status": "Blocked: not approved"}
    elif not consent: r = {"status": "Skipped: no consent"}
    elif not (EMAIL_RE.match(email) or PHONE_RE.match(phone)): r = {"status": "Skipped: no valid contact"}
    else: r = {"status": "Simulated-sent", "channel": "email" if EMAIL_RE.match(email) else "sms", "simulated": True}
    r["ts"] = now(); job["deliveries"][key] = r; o["status"] = "Sent (simulated)" if r["status"] == "Simulated-sent" else r["status"]
    audit(job, "delivery", customer=cid, result=r["status"]); return r
