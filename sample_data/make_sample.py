"""For 4 business domains writes <name>_train.csv (WITH churn label) and <name>_predict.csv (NEW customers, NO label)."""
import numpy as np, pandas as pd
from pathlib import Path
OUT = Path(__file__).resolve().parent
def gen(domain, n, seed, label=True):
    r = np.random.default_rng(seed); eps = r.normal(0, .5, n); P = lambda z: (1 / (1 + np.exp(-(2.4 * (z - z.mean()) / z.std() - 1.1 + eps))) > r.random(n)).astype(int); k = np.arange(n) + seed * 100000
    em = [f"user{i}@example.com" if i % 9 else "" for i in k]; ph = [f"+9198765{i % 100000:05d}" for i in k]
    if domain == "saas":
        pay, sup, act, ten = r.poisson(.6, n), r.poisson(1.2, n), r.poisson(20, n), r.integers(1, 72, n); mc = np.round(r.normal(60, 25, n).clip(10), 2)
        d = pd.DataFrame(dict(customer_id=[f"C{i}" for i in k], plan=r.choice(["Basic", "Standard", "Pro", "Enterprise"], n, p=[.35, .3, .25, .1]), tenure_months=ten, monthly_charges=mc, logins_30d=act, payment_issues=pay, support_contacts=sup, email=em, phone=ph, marketing_consent=r.choice(["yes", "no"], n, p=[.8, .2])))
        d.loc[r.choice(n, max(1, n // 80)), "monthly_charges"] = np.nan; y = P(-.4 + .5*pay + .35*sup - .07*act - .02*ten); name = "churn"
    elif domain == "spotify":
        lt, sp, ads, ao = r.gamma(3, 10, n), r.poisson(300, n), r.poisson(40, n), r.poisson(60, n)
        d = pd.DataFrame(dict(UserID=[f"U{i}" for i in k], Name=[f"Person {i}" for i in k], Email=em, SubscriptionType=r.choice(["Free", "Premium", "Family", "Student"], n, p=[.45, .3, .1, .15]), ListeningTimeHrs=lt.round(1), SongsPlayed=sp, AdsListened=ads, AppOpens=ao))
        y = P(1.5 - .03*lt - .002*sp + .02*ads - .01*ao); name = "IsChurned"
    elif domain == "netflix":
        mv, lg, dv, wt = r.poisson(25, n), r.poisson(30, n), r.integers(1, 6, n), r.gamma(3, 15, n)
        d = pd.DataFrame(dict(customerID=[f"N{i}" for i in k], plan=r.choice(["Basic", "Standard", "Premium"], n), movies_watched=mv, num_logins=lg, devices_used=dv, watch_time_hrs=wt.round(1), monthly_fee=r.choice([7.99, 13.99, 19.99], n)))
        y = P(1.2 - .04*mv - .03*lg - .02*wt - .1*dv); name = "Churn"
    else:
        od, ab, rt, ds, tk = r.poisson(12, n), r.uniform(0, 1, n), r.poisson(1.5, n), r.integers(1, 200, n), r.poisson(1, n)
        d = pd.DataFrame(dict(cust_id=[f"A{i}" for i in k], membership=r.choice(["Standard", "Prime"], n, p=[.6, .4]), orders_placed=od, cart_abandon_rate=ab.round(2), returns=rt, days_since_last_order=ds, avg_order_value=np.round(r.normal(45, 15, n).clip(5), 2), support_tickets=tk))
        y = P(-1.5 - .12*od + 1.2*ab + .25*rt + .012*ds + .3*tk); name = "Left"
    if label: d[name] = np.where(y == 1, "Yes", "No") if domain == "netflix" else (y == 1 if domain == "amazon" else y)
    return d
for i, dom in enumerate(["saas", "spotify", "netflix", "amazon"], 1):
    gen(dom, 1000, i).to_csv(OUT / f"{dom}_train.csv", index=False); gen(dom, 300, 50 + i, label=False).to_csv(OUT / f"{dom}_predict.csv", index=False)
print("wrote 8 CSVs: <domain>_train.csv (with churn label) and <domain>_predict.csv (new customers, no label)")
