"""Shared fixtures. Uses a throw-away DATA_DIR so tests never touch real company data."""
import os, sys, time, uuid, tempfile, pathlib
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="churn_test_")           # must be set BEFORE importing the app
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "backend"))
import numpy as np, pandas as pd, pytest
from fastapi.testclient import TestClient

def make_df(n=400, seed=1, label=True):
    """Music-streaming style customers with a clear link between behaviour and churn."""
    r = np.random.default_rng(seed); lt, ads, ao, sp = r.gamma(3, 10, n), r.poisson(40, n), r.poisson(60, n), r.poisson(300, n)
    z = -.05 * lt + .04 * ads - .03 * ao; z = (z - z.mean()) / z.std()
    y = (1 / (1 + np.exp(-(2.4 * z - 1.1 + r.normal(0, .5, n)))) > r.random(n)).astype(int)
    df = pd.DataFrame({"UserID": [f"U{seed}_{i}" for i in range(n)], "Name": [f"Person {seed} {i}" for i in range(n)],
        "Email": [f"p{seed}_{i}@example.com" for i in range(n)], "Phone": [f"+9198765{i:05d}" for i in range(n)], "MarketingConsent": r.choice(["yes", "no"], n, p=[.8, .2]),
        "SubscriptionType": r.choice(["Free", "Premium", "Family", "Student"], n), "ListeningTimeHrs": lt.round(1), "SongsPlayed": sp, "AdsListened": ads, "AppOpens": ao,
        "MonthlyFee": r.choice([0.0, 9.99, 14.99, 4.99], n)})
    if label: df["IsChurned"] = y
    return df

class Api:
    def __init__(self, c): self.c = c
    def register(self, prefix="Co"):
        co = f"{prefix} {uuid.uuid4().hex[:6]}"
        r = self.c.post("/api/auth/register", json={"company": co, "username": "admin", "password": "Passw0rd!x"}); assert r.status_code == 200, r.text
        return {"Authorization": "Bearer " + r.json()["token"]}, co
    def upload(self, kind, h, df, name="data.csv"):
        body = df.to_csv(index=False) if hasattr(df, "to_csv") else df
        r = self.c.post(f"/api/{kind}", files={"file": (name, body, "text/csv")}, headers=h); assert r.status_code == 200, r.text; return r.json()["job_id"]
    def wait(self, jid, h, timeout=240):
        end = time.time() + timeout
        while time.time() < end:
            j = self.c.get(f"/api/jobs/{jid}", headers=h).json()
            if j["state"] in ("Awaiting approval", "Completed", "Failed", "Cancelled"): return j
            time.sleep(.3)
        raise TimeoutError(jid)
    def run(self, kind, h, df, name="data.csv"):
        jid = self.upload(kind, h, df, name); return jid, self.wait(jid, h)

@pytest.fixture(scope="session")
def client():
    from app.main import app
    return TestClient(app)
@pytest.fixture(scope="session")
def api(client): return Api(client)
@pytest.fixture(scope="session")
def trained(api):
    """One company with a trained model, shared by all API tests (training is the slow part)."""
    h, co = api.register("Trained"); jid, job = api.run("train", h, make_df(400, 1)); assert job["state"] == "Completed", job
    return h, co, job
@pytest.fixture
def predict_job(api, trained):
    h = trained[0]; jid, job = api.run("predict", h, make_df(120, 2, label=False), "new.csv"); assert job["state"] == "Awaiting approval", job
    return h, jid, job
@pytest.fixture
def df_factory(): return make_df
