"""Forecasting, NGO matching (greedy optimisation) and impact tracking."""
import json, math, os, datetime as dt
import joblib, pandas as pd
from common import (VENUES, FEATURES, LOCATIONS, NGOS, MEAL_KG, CO2E_PER_KG)

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL = joblib.load(os.path.join(ROOT, "model", "demand_model.joblib"))
LOG = os.path.join(ROOT, "data", "donations.json")
SAFETY = 0.90         # donate only 90% of predicted surplus (forecast error buffer)
MAX_KM, SPEED_KMH, ROAD = 15.0, 20.0, 1.3   # delivery must stay within ~1 hour


def forecast_demand(venue, dow, holiday, event, rain, footfall):
    row = {"venue": VENUES.index(venue), "dow": dow, "holiday": holiday, "event": event,
           "rain": rain, "footfall": footfall}
    return max(5.0, float(MODEL.predict(pd.DataFrame([row], columns=FEATURES))[0]))


def haversine(a, b):
    r = 6371.0; p1, p2 = math.radians(a[0]), math.radians(b[0])
    dp, dl = p2 - p1, math.radians(b[1] - a[1])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def match(surplus, origin):
    """Greedy allocation: prefer high-need NGOs that are close; respect capacity & travel-time limit."""
    cands = []
    for n in NGOS:
        km = haversine(origin, (n["lat"], n["lon"])) * ROAD
        if km <= MAX_KM:
            cands.append((n["need"] * 2.0 - km * 0.25, km, n))
    cands.sort(key=lambda t: -t[0])
    left, out = surplus, []
    for _, km, n in cands:
        if left <= 0:
            break
        give = min(left, n["capacity"])
        out.append({"ngo": n["name"], "meals": int(give), "km": round(km, 1),
                    "eta_min": round(km / SPEED_KMH * 60), "need": n["need"], "lat": n["lat"], "lon": n["lon"]})
        left -= give
    return out, int(left)


def analyse(p):
    date = dt.date.fromisoformat(p["date"]); dow = date.weekday()
    args = dict(venue=p["venue"], holiday=p["holiday"], event=p["event"], rain=p["rain"], footfall=p["footfall"])
    demand = forecast_demand(dow=dow, **args)
    prepared = p["prepared"]
    surplus_raw = max(0.0, prepared - demand)
    donate = int(surplus_raw * SAFETY)
    origin = LOCATIONS[p["area"]]
    alloc, unplaced = match(donate, origin)
    placed = sum(a["meals"] for a in alloc)
    week = []
    for i in range(7):
        d = date + dt.timedelta(days=i)
        dm = forecast_demand(dow=d.weekday(), **{**args, "holiday": 0, "event": 0})
        week.append({"day": d.strftime("%a"), "demand": round(dm), "surplus": round(max(0, prepared - dm))})
    recommended = int(math.ceil(demand * 1.05))
    return {
        "weekday": date.strftime("%A"), "demand": round(demand), "prepared": prepared,
        "surplus": round(surplus_raw), "surplus_pct": round(100 * surplus_raw / max(1, prepared), 1),
        "donate": donate, "placed": placed, "unplaced": unplaced, "allocation": alloc,
        "recommended_prep": recommended, "saving_prep": max(0, prepared - recommended),
        "origin": {"lat": origin[0], "lon": origin[1], "name": p["area"]}, "week": week,
        "level": "High" if surplus_raw / max(1, prepared) > 0.25 else "Moderate" if surplus_raw / max(1, prepared) > 0.10 else "Low",
    }


def _read():
    try:
        return json.load(open(LOG))
    except Exception:
        return []


def record(venue, area, meals, date):
    log = _read(); log.append({"venue": venue, "area": area, "meals": int(meals), "date": date,
                               "ts": dt.datetime.now().isoformat(timespec="seconds")})
    json.dump(log, open(LOG, "w"), indent=1)
    return impact()


def impact():
    log = _read(); meals = sum(x["meals"] for x in log)
    kg = meals * MEAL_KG
    return {"donations": len(log), "meals": meals, "kg": round(kg, 1), "co2e": round(kg * CO2E_PER_KG, 1)}
