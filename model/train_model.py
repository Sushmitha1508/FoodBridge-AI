"""Create synthetic demand data and train the demand-forecasting model."""
import json, os, sys
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import VENUES, FEATURES, DOW

rng = np.random.default_rng(7)


def make(n=8000):
    rows = []
    for _ in range(n):
        v = str(rng.choice(VENUES)); dow = int(rng.integers(0, 7))
        d = {"venue": v, "dow": dow, "holiday": int(rng.random() < 0.08), "event": int(rng.random() < 0.12),
             "rain": int(rng.random() < 0.25), "footfall": int(rng.integers(50, 801))}
        demand = d["footfall"] * DOW[v][dow] * (0.55 if d["holiday"] else 1) * (1.25 if d["event"] else 1) \
                 * (0.85 if d["rain"] else 1)
        d["actual_demand"] = max(5, round(demand * rng.normal(1.0, 0.08)))
        rows.append(d)
    return pd.DataFrame(rows)


def enc(df):
    X = df[FEATURES].copy(); X["venue"] = X["venue"].map({v: i for i, v in enumerate(VENUES)}); return X


if __name__ == "__main__":
    df = make(); df.to_csv(f"{ROOT}/data/synthetic_demand.csv", index=False)
    print(f"Dataset generated: {len(df)} daily records")
    Xtr, Xte, ytr, yte = train_test_split(enc(df), df["actual_demand"], test_size=0.2, random_state=1)
    m = GradientBoostingRegressor(n_estimators=250, max_depth=4, learning_rate=0.08, random_state=1).fit(Xtr, ytr)
    p = m.predict(Xte)
    mape = float(np.mean(np.abs(p - yte) / yte) * 100)
    out = {"r2": round(r2_score(yte, p), 4), "mae_meals": round(mean_absolute_error(yte, p), 1), "mape_pct": round(mape, 1)}
    joblib.dump(m, f"{ROOT}/model/demand_model.joblib"); json.dump(out, open(f"{ROOT}/model/metrics.json", "w"), indent=2)
    print("Model: GradientBoostingRegressor (demand forecast, meals/day)")
    print(f"R2 score on test set : {out['r2']}")
    print(f"Mean abs. error      : {out['mae_meals']} meals/day")
    print(f"Mean abs. % error    : {out['mape_pct']}%")
    print("Saved model/demand_model.joblib")
