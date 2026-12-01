"""FoodBridge AI - Flask app (SDG 2: Zero Hunger)."""
import datetime as dt
from flask import Flask, jsonify, render_template, request
import engine
from chatbot import reply
from common import VENUES, VENUE_LABEL, LOCATIONS, NGOS

app = Flask(__name__)


def clean(j):
    j = j or {}
    def num(k, d, lo, hi):
        try: return int(min(hi, max(lo, float(j.get(k, d)))))
        except (TypeError, ValueError): return d
    try: dt.date.fromisoformat(j.get("date", ""))
    except ValueError: j["date"] = dt.date.today().isoformat()
    return {"venue": j.get("venue") if j.get("venue") in VENUES else "canteen",
            "area": j.get("area") if j.get("area") in LOCATIONS else "Koramangala",
            "date": j["date"], "holiday": num("holiday", 0, 0, 1), "event": num("event", 0, 0, 1),
            "rain": num("rain", 0, 0, 1), "footfall": num("footfall", 300, 10, 5000),
            "prepared": num("prepared", 300, 1, 10000)}


@app.route("/")
def index():
    return render_template("index.html", venues=[(v, VENUE_LABEL[v]) for v in VENUES], areas=list(LOCATIONS),
                           today=dt.date.today().isoformat(), impact=engine.impact())


@app.route("/api/analyse", methods=["POST"])
def analyse():
    return jsonify(engine.analyse(clean(request.get_json(silent=True))))


@app.route("/api/donate", methods=["POST"])
def donate():
    p = clean(request.get_json(silent=True)); r = engine.analyse(p)
    if r["placed"] <= 0:
        return jsonify({"error": "No surplus to donate"}), 400
    return jsonify(engine.record(p["venue"], p["area"], r["placed"], p["date"]))


@app.route("/api/chat", methods=["POST"])
def chat():
    j = request.get_json(silent=True) or {}
    out = reply(str(j.get("message", ""))[:300], clean(j.get("form")), j.get("state") if isinstance(j.get("state"), dict) else None)
    return jsonify(out)


@app.route("/api/impact")
def impact():
    return jsonify(engine.impact())


@app.route("/api/ngos")
def ngos():
    return jsonify(NGOS)


if __name__ == "__main__":
    app.run(debug=False, port=5000)
