"""FoodBot v2 - conversational assistant for FoodBridge AI.

How it works (all offline, no API needed):
 1. Intent recognition : TF-IDF (word + character n-grams, so typos are tolerated) + cosine similarity
                         against many example sentences per intent.
 2. Entity extraction  : weekday / date, meals prepared, footfall, venue, area, holiday / rain / event.
 3. Live model access  : what-if questions are run through the trained ML model and the NGO matcher.
 4. Memory             : the last scenario is returned as `state` and sent back with the next message,
                         so follow-ups such as "and on Sunday?" work.
 5. Actions            : the bot can fill the form, re-run the prediction or confirm a donation.
 6. Optional LLM       : if ANTHROPIC_API_KEY is set, questions outside FoodBot's skills go to an LLM.
"""
import datetime as dt
import json, os, re, urllib.request
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import engine
from common import VENUES, VENUE_LABEL, LOCATIONS, NGOS

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DAY_WORDS = {"monday": 0, "mon": 0, "tuesday": 1, "tue": 1, "tues": 1, "wednesday": 2, "wed": 2,
             "thursday": 3, "thu": 3, "thur": 3, "thurs": 3, "friday": 4, "fri": 4,
             "saturday": 5, "sat": 5, "sunday": 6, "sun": 6}
VENUE_WORDS = {"canteen": "canteen", "mess": "canteen", "cafeteria": "canteen", "restaurant": "restaurant",
               "cafe": "restaurant", "hotel": "hotel_buffet", "buffet": "hotel_buffet",
               "wedding": "event_hall", "banquet": "event_hall", "event hall": "event_hall", "function hall": "event_hall"}

# ----------------------------------------------------------------------------- intents
EX = {
 "greet": ["hi", "hello", "hey there", "good morning", "good evening", "namaste", "hii"],
 "thanks": ["thanks", "thank you", "thanks a lot", "great thank you", "ok thanks", "awesome thanks"],
 "bye": ["bye", "goodbye", "see you later", "that's all", "ok bye"],
 "help": ["what can you do", "help me", "how can you help", "what are your features", "what can i ask you",
          "who are you", "what is foodbot", "tell me what you can do", "commands"],
 "surplus": ["how much surplus will i have", "how much food will be left over", "how many meals will be wasted",
             "expected leftover food today", "will i have extra food", "how much waste today",
             "predict my surplus", "how much food will go to waste", "leftovers today"],
 "cook": ["how much should i cook", "how many meals should i prepare", "what is the right quantity to cook",
          "recommended cooking quantity", "how much food to make", "ideal number of meals", "what quantity should i prepare",
          "how can i avoid cooking too much", "reduce my cooking quantity"],
 "demand": ["how many people will eat", "what is the predicted demand", "how many meals will be eaten",
            "expected customers today", "forecast demand", "how much demand today"],
 "ngo": ["which ngo gets the food", "where should i donate", "who will receive the surplus food",
         "show matched ngos", "which shelter is the best match", "where will the food go", "who gets my leftover food",
         "list the ngo allocation"],
 "nearest": ["nearest ngo", "closest ngo to me", "which ngo is nearest", "ngo near my kitchen", "who is closest", "how to find the nearest ngo", "nearby ngo", "nearst ngo", "which ngo is close by"],
 "ngo_list": ["list all ngos", "show all ngos", "how many ngos are there", "which ngos are available", "ngo partners"],
 "risk": ["why is my waste risk high", "what does waste risk mean", "explain the risk level",
          "why moderate risk", "how is risk calculated", "what is low risk"],
 "best_day": ["which day has the least waste", "what is the best day", "when will i have the least surplus",
              "which day should i cook less", "lowest waste day this week", "safest day to cook more"],
 "worst_day": ["which day has the most waste", "worst day for surplus", "when will i waste the most food",
               "highest surplus day this week", "which day is the biggest risk"],
 "week": ["show weekly forecast", "forecast for this week", "what about the whole week", "weekly surplus summary",
          "next seven days prediction"],
 "factors": ["how does rain affect demand", "what is the effect of holidays", "what factors change demand",
             "does an event increase demand", "how much does weather matter", "what affects the prediction"],
 "safety": ["is it safe to donate cooked food", "food safety tips", "how long can cooked food be kept",
            "what temperature should food be", "will the food spoil", "how to pack food for donation",
            "is leftover food safe", "hygiene rules for donating food"],
 "fssai": ["fssai rules for donation", "is it legal to donate food", "who is liable if food makes someone sick",
           "do i need a licence to donate", "food donation regulations in india", "save food share food"],
 "how": ["how does this app work", "how does the prediction work", "explain the algorithm", "how do you calculate surplus",
         "how does matching work", "which model do you use", "how are ngos selected", "what technology is used"],
 "accuracy": ["how accurate is the model", "can i trust the prediction", "what is the error", "is the forecast reliable",
              "what is the r2 score", "how good is the model"],
 "data": ["is the data real", "what data was used for training", "is this synthetic data", "are the ngos real",
          "where did you get the data"],
 "reduce": ["tips to reduce food waste", "how can i waste less food", "ideas to prevent leftovers",
            "how to reduce kitchen waste", "best practices for portion planning"],
 "env": ["what is the environmental impact", "how much co2 is saved", "why does food waste matter for climate",
         "carbon footprint of wasted food", "how do you calculate co2e"],
 "my_impact": ["show my impact", "how many meals have i donated", "total food saved so far", "impact summary",
               "how much have we saved", "donation statistics"],
 "sdg": ["which sdg is this", "what is zero hunger", "why does this project matter", "purpose of this project",
         "united nations goal for this project"],
 "donate": ["confirm the donation", "donate now", "yes donate the food", "send the surplus to ngos", "make the donation",
            "go ahead and donate"],
 "apply": ["apply the recommendation", "use the recommended quantity", "set meals to the suggested amount",
           "update my meals prepared with your suggestion", "use your suggestion"],
 "whatif": ["what if i cook 400 meals", "what if it rains tomorrow", "suppose i prepare 300 meals on saturday",
            "what happens on sunday", "and on friday", "what about a holiday", "how about saturday",
            "if i make 500 meals what is the surplus", "what if there is an event"],
}
_labels, _texts = [], []
for k, v in EX.items():
    for s in v:
        _labels.append(k); _texts.append(s)
_w = TfidfVectorizer(ngram_range=(1, 2)).fit(_texts)
_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(_texts)
_Xw, _Xc = _w.transform(_texts), _c.transform(_texts)
_labels = np.array(_labels)


import difflib
STOP = {"the", "what", "how", "does", "are", "you", "can", "for", "and", "with", "this", "that", "will", "have", "get", "should",
        "which", "who", "when", "why", "was", "were", "any", "from", "into", "about", "your", "our", "its", "his", "her",
        "tell", "show", "give", "please", "whats", "is", "it", "to", "in", "of", "my", "me", "do", "so", "on", "at", "be", "an", "or"}
_VOCAB = {t for x in _texts for t in re.findall(r"[a-z']+", x) if t not in STOP and len(t) > 1}


def _grounded(m):
    toks = [t for t in re.findall(r"[a-z']+", m) if t not in STOP and len(t) > 1]
    return any(t in _VOCAB or difflib.get_close_matches(t, _VOCAB, n=1, cutoff=0.8) for t in toks)


def classify(msg):
    if not _grounded(msg):
        return "none", 0.0, ""
    s = 0.5 * cosine_similarity(_w.transform([msg]), _Xw)[0] + 0.5 * cosine_similarity(_c.transform([msg]), _Xc)[0]
    i = int(s.argmax())
    return _labels[i], float(s[i]), _texts[i]


# ----------------------------------------------------------------------------- entities
def _flag(m, pat):
    mt = re.search(pat, m)
    if not mt:
        return None
    before = m[max(0, mt.start() - 18):mt.start()]
    return 0 if re.search(r"\b(no|not|without|isn't|wont|won't|dry|zero)\b", before) else 1


def extract(msg, base_date):
    m = msg.lower(); e = {}
    d = None
    if "tomorrow" in m: d = base_date + dt.timedelta(days=1)
    elif re.search(r"\btoday\b", m): d = base_date
    elif "weekend" in m: d = base_date + dt.timedelta(days=(5 - base_date.weekday()) % 7)
    else:
        for w, i in DAY_WORDS.items():
            if re.search(rf"\b{w}\b", m):
                d = base_date + dt.timedelta(days=(i - base_date.weekday()) % 7); break
    mt = re.search(r"\b(20\d\d)-(\d\d)-(\d\d)\b", m)
    if mt:
        try: d = dt.date(int(mt.group(1)), int(mt.group(2)), int(mt.group(3)))
        except ValueError: pass
    if d: e["date"] = d.isoformat()
    f = re.search(r"(\d{1,5})\s*(?:people|customers|guests|diners|students|employees|visitors|covers|footfall)", m) \
        or re.search(r"footfall\D{0,10}(\d{1,5})", m)
    if f: e["footfall"] = int(f.group(1))
    p = re.search(r"(?:cook|cooked|cooking|prepare|prepared|preparing|make|made|making)\s+(?:about |around |roughly |nearly )?(\d{1,5})", m) \
        or re.search(r"prepared\D{0,12}(\d{1,5})", m) or re.search(r"(\d{1,5})\s*meals?", m)
    if p: e["prepared"] = int(p.group(1))
    for w, v in VENUE_WORDS.items():
        if re.search(rf"\b{w}\b", m): e["venue"] = v; break
    for a in LOCATIONS:
        if a.lower() in m: e["area"] = a; break
    for k, pat in (("holiday", r"holiday|festival"), ("rain", r"\brain\w*|monsoon|drizzle"),
                   ("event", r"\bevent(?!\s*hall)\b|function|concert|match day")):
        v = _flag(m, pat)
        if v is not None: e[k] = v
    return e


# ----------------------------------------------------------------------------- helpers
def level_text(r):
    return {"High": "High (over 25% of food prepared)", "Moderate": "Moderate (10-25%)", "Low": "Low (under 10%)"}[r["level"]]


def ngo_lines(r):
    return "\n".join(f"  {i+1}. {a['ngo']}: {a['meals']} meals, {a['km']} km, ~{a['eta_min']} min"
                     for i, a in enumerate(r["allocation"]))


def scenario_text(p, r):
    s = (f"Scenario: {VENUE_LABEL[p['venue']]} in {p['area']} on {r['weekday']} ({p['date']}), "
         f"footfall {p['footfall']}, {p['prepared']} meals prepared"
         + (", holiday" if p["holiday"] else "") + (", event nearby" if p["event"] else "") + (", rain" if p["rain"] else "") + ".\n")
    s += f"Predicted demand: {r['demand']} meals.\n"
    if r["surplus"] > 0:
        s += f"Expected surplus: {r['surplus']} meals ({r['surplus_pct']}%), risk {r['level']}.\n"
        s += f"Cooking {r['recommended_prep']} meals would avoid about {r['saving_prep']} wasted meals.\n"
        if r["placed"]:
            s += f"Donate {r['placed']} meals:\n{ngo_lines(r)}"
    else:
        s += f"No surplus expected. {'You may run short by about ' + str(r['demand'] - r['prepared']) + ' meals; consider cooking ' + str(r['recommended_prep']) + '.' if r['demand'] > r['prepared'] else 'Preparation matches demand.'}"
    return s.strip()


def R(reply, suggestions=None, **kw):
    return {"reply": reply, "suggestions": suggestions or [], **kw}


DEFAULT_SUGG = ["How much surplus today?", "What if I cook 300 meals on Saturday?", "Which NGO gets the food?", "Best day to cook less?"]


# ----------------------------------------------------------------------------- handlers
def h_whatif(msg, e, p, r, st):
    fresh = "venue" in e or len(e) >= 3 or st.get("form") != p       # new scenario vs follow-up
    base = dict(p if fresh else (st.get("params") or p))
    params = {**base, **e}
    res = engine.analyse(params)
    return R(scenario_text(params, res), ["And on Sunday?", "What if it rains?", "What if I cook 100 meals less?", "Confirm the donation"],
             state={"params": params, "form": dict(p)})


def h_set(msg, e, p, r, st):
    if not e:
        return R("Tell me what to change, for example: \u201cset meals prepared to 400\u201d or \u201cchange venue to restaurant\u201d.")
    names = {"prepared": "meals prepared", "footfall": "footfall", "date": "date", "venue": "venue", "area": "area",
             "holiday": "holiday", "rain": "rain", "event": "event"}
    txt = ", ".join(f"{names[k]} = {VENUE_LABEL[v] if k == 'venue' else v}" for k, v in e.items())
    return R(f"Done. I updated the form ({txt}) and re-ran the prediction.", ["How much surplus today?", "Which NGO gets the food?"],
             action={"set": e, "run": True})


def h_surplus(msg, e, p, r, st):
    if r["surplus"] <= 0:
        return R(f"No surplus is expected on {r['weekday']}: predicted demand is {r['demand']} meals against {r['prepared']} prepared."
                 + (f" You might even run short by {r['demand'] - r['prepared']} meals." if r["demand"] > r["prepared"] else ""),
                 ["How much should I cook?", "Show weekly forecast"])
    return R(f"On {r['weekday']} I expect about {r['surplus']} meals left over ({r['surplus_pct']}% of {r['prepared']} prepared; "
             f"predicted demand {r['demand']}). Waste risk: {r['level']}. About {r['donate']} meals can be safely offered for donation.",
             ["How much should I cook?", "Which NGO gets the food?", "Best day to cook less?"])


def h_cook(msg, e, p, r, st):
    return R(f"Predicted demand is {r['demand']} meals. With a 5% safety margin I suggest cooking about {r['recommended_prep']} meals "
             f"instead of {r['prepared']}"
             + (f", avoiding roughly {r['saving_prep']} wasted meals." if r["saving_prep"] else ". You are already close to the ideal quantity."),
             ["Apply the recommendation", "Which NGO gets the food?"])


def h_demand(msg, e, p, r, st):
    return R(f"I forecast {r['demand']} meals will be eaten on {r['weekday']} for a {VENUE_LABEL[p['venue']].lower()} with usual footfall {p['footfall']}.",
             ["How much surplus today?", "Best day to cook less?"])


def h_ngo(msg, e, p, r, st):
    if not r["allocation"]:
        return R("There is no surplus to donate right now, so no NGO has been matched. Try a higher 'meals prepared' value or ask \u201cwhat if I cook 600 meals?\u201d.")
    return R(f"Best matches for your {r['placed']} donatable meals:\n{ngo_lines(r)}\nNGOs are ranked by need level, distance and capacity, within about 1 hour of travel.",
             ["Confirm the donation", "Nearest NGO?"])


def h_nearest(msg, e, p, r, st):
    from common import NGOS as N
    o = (r["origin"]["lat"], r["origin"]["lon"])
    best = min(N, key=lambda n: engine.haversine(o, (n["lat"], n["lon"])))
    km = engine.haversine(o, (best["lat"], best["lon"])) * engine.ROAD
    return R(f"The nearest NGO to {p['area']} is {best['name']}, about {km:.1f} km away (capacity {best['capacity']} meals, need level {best['need']}/3).",
             ["List all NGOs", "Which NGO gets the food?"])


def h_ngo_list(msg, e, p, r, st):
    return R("Sample NGO partners (fictional, for demonstration):\n" + "\n".join(
        f"  \u2022 {n['name']}: capacity {n['capacity']}, need {n['need']}/3" for n in NGOS), ["Nearest NGO?", "Which NGO gets the food?"])


def h_ngo_info(msg, e, p, r, st):
    m = msg.lower()
    for n in NGOS:
        key = n["name"].split(" (")[0].lower().split()[0]
        if key in m:
            km = engine.haversine((r["origin"]["lat"], r["origin"]["lon"]), (n["lat"], n["lon"])) * engine.ROAD
            return R(f"{n['name']}: can take up to {n['capacity']} meals, need level {n['need']}/3, about {km:.1f} km from {p['area']}.")
    return None


def h_risk(msg, e, p, r, st):
    return R(f"Your waste risk is {r['level']}: surplus is {r['surplus_pct']}% of the food prepared. Risk is High above 25%, Moderate between 10% and 25%, and Low below 10%.",
             ["How much should I cook?", "Reduce food waste tips"])


def _week(p, r):
    return r["week"]


def h_best(msg, e, p, r, st):
    w = min(r["week"], key=lambda d: d["surplus"]); 
    return R(f"Cooking {r['prepared']} meals daily, the lowest surplus is on {w['day']} ({w['surplus']} meals). For waste-free days, cook less on days when the forecast demand is lower.",
             ["Which day has the most waste?", "Show weekly forecast"])


def h_worst(msg, e, p, r, st):
    w = max(r["week"], key=lambda d: d["surplus"])
    return R(f"With {r['prepared']} meals cooked every day, the highest surplus is on {w['day']} (about {w['surplus']} meals). Cook less that day or arrange a donation in advance.",
             ["Best day to cook less?", "Show weekly forecast"])


def h_week(msg, e, p, r, st):
    return R("Expected surplus for the next 7 days (same quantity cooked daily):\n" + "\n".join(
        f"  {d['day']}: demand {d['demand']}, surplus {d['surplus']}" for d in r["week"]), ["Best day to cook less?", "Which day has the most waste?"])


def h_donate(msg, e, p, r, st):
    if r["placed"] <= 0:
        return R("There is no surplus to donate for the current numbers, so I can't confirm a donation.")
    return R(f"Confirming the donation of {r['placed']} meals to {len(r['allocation'])} NGO(s). Please make sure the food is packed hygienically and handed over within about 2 hours.",
             ["Show my impact", "Food safety tips"], action={"donate": True})


def h_apply(msg, e, p, r, st):
    return R(f"Applied: meals prepared set to {r['recommended_prep']} (predicted demand + 5%). I re-ran the prediction.",
             ["How much surplus today?"], action={"set": {"prepared": r["recommended_prep"]}, "run": True})


def h_impact(msg, e, p, r, st):
    i = engine.impact()
    if not i["donations"]:
        return R("No donations have been confirmed yet. Once you confirm one, I'll show meals redirected, food saved and CO\u2082e avoided.", ["Which NGO gets the food?"])
    return R(f"So far: {i['donations']} donation(s), {i['meals']} meals redirected, {i['kg']} kg of food saved and about {i['co2e']} kg CO\u2082e avoided (approximate).")


def static(text, sugg=None):
    return lambda *a: R(text, sugg)


STATIC = {
 "greet": "Hi! I'm FoodBot. I can forecast your surplus, run what-if scenarios (e.g. \u201cwhat if I cook 400 meals on Saturday?\u201d), match NGOs and answer food-safety questions.",
 "thanks": "You're welcome! Ask me anything else about reducing food waste.",
 "bye": "Goodbye! Together we can feed people, not landfills.",
 "help": "I can:\n  \u2022 Predict your surplus and demand\n  \u2022 Suggest how much to cook\n  \u2022 Run what-if scenarios (weekday, meals, rain, holiday, venue)\n  \u2022 Match surplus to NGOs and confirm the donation\n  \u2022 Show the best/worst day of the week\n  \u2022 Answer food-safety, FSSAI and impact questions\n  \u2022 Update the form for you (\u201cset meals prepared to 400\u201d)",
 "factors": "In my model, a public holiday cuts demand by about 45%, a nearby event raises it by about 25%, and rain lowers it by about 15%. Weekday matters a lot too: weekends are busy for restaurants and event halls, and quiet for canteens.",
 "safety": "General food-safety rules: keep hot food above 60\u00b0C and chilled food below 5\u00b0C, hand over cooked food within about 2 hours, use clean covered containers, label them with the cooking time, and never donate food that was already served. Always follow local FSSAI guidance.",
 "fssai": "In India, FSSAI promotes surplus food donation (for example through its Save Food, Share Food initiative). Check the latest FSSAI guidelines, keep records of donations and make sure the receiving NGO can handle cooked food safely. I'm not a lawyer, so confirm liability questions with FSSAI or a legal adviser.",
 "how": "I forecast demand with a Gradient Boosting model using weekday, holiday, event, rain, venue type and footfall. Surplus = meals prepared \u2212 predicted demand. Only 90% of that is offered for donation (a safety buffer), then a greedy optimiser matches it to NGOs by need level, distance and capacity, within about 1 hour of travel.",
 "accuracy": "On held-out test data the model scores R\u00b2 \u2248 0.97 with an average error of about 29 meals per day (about 11%). It was trained on synthetic data, so real kitchen sales history would make it more accurate.",
 "data": "The training data and the NGO list are synthetic/sample data created for this prototype. A real deployment needs your kitchen's own sales or attendance history and verified NGO partners.",
 "reduce": "Cook in smaller batches through the day, track daily sales, plan for holidays, rain and events, offer smaller portion options, cook to the forecast rather than the maximum, and pre-arrange a donation partner for predictable surplus.",
 "env": "Wasted food carries the emissions of growing, cooking and disposing of it. I estimate 0.4 kg of food per meal and about 2.5 kg CO\u2082e per kg of food diverted from landfill. These are approximate values.",
 "sdg": "This project supports UN SDG 2 (Zero Hunger) and target 12.3 on halving food waste, by connecting surplus food with people who need it.",
}
HANDLERS = {"surplus": h_surplus, "cook": h_cook, "demand": h_demand, "ngo": h_ngo, "nearest": h_nearest, "ngo_list": h_ngo_list,
            "risk": h_risk, "best_day": h_best, "worst_day": h_worst, "week": h_week, "my_impact": h_impact,
            "donate": h_donate, "apply": h_apply, "whatif": h_whatif}
STATIC_SUGG = {"safety": ["FSSAI rules?", "Reduce food waste tips"], "how": ["How accurate is the model?", "Is the data real?"]}


def llm_reply(msg, ctx):
    """Optional: free-form answers via the Anthropic API if ANTHROPIC_API_KEY is set. Falls back silently."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    try:
        body = {"model": os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6"), "max_tokens": 300,
                "system": "You are FoodBot, an assistant inside FoodBridge AI, an app that reduces food waste and donates surplus "
                          "cooked food to NGOs in India. Answer briefly (max 4 sentences) and only about food waste, food safety, "
                          "donation and this app. If unsure, say so. Current app state: " + json.dumps(ctx)[:1500],
                "messages": [{"role": "user", "content": msg}]}
        req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"})
        out = json.load(urllib.request.urlopen(req, timeout=8))
        return "".join(b.get("text", "") for b in out["content"]).strip() or None
    except Exception:
        return None


def reply(msg, params, state=None):
    """params: validated form values (dict). state: memory returned by the previous reply."""
    state = state or {}
    msg = (msg or "").strip()
    if not msg:
        return R("Type a question, or tap one of the suggestions below.", DEFAULT_SUGG)
    base_date = dt.date.fromisoformat(params["date"])
    e = extract(msg, base_date)
    r = engine.analyse(params)
    m = msg.lower()
    intent, score, nearest = classify(m)

    # 1) commands that change the form
    if re.match(r"\s*(please\s+)?(set|change|update|put|use)\b", m) and e:
        return h_set(msg, e, params, r, state)
    # 2) what-if: entities present + question about outcome, or follow-up cue
    if re.search(r"\btoday\b", m) and e.get("date") == base_date.isoformat() and not re.search(r"\b(what if|suppose|if i)\b", m):
        e.pop("date")                      # plain "today" is not a scenario change
    cue = re.search(r"\b(what if|suppose|if i|if we|and on|how about|what about|and if|and for|then)\b", m) or m.startswith("and ")
    asks = intent in ("surplus", "cook", "ngo", "demand", "whatif", "risk")
    if e and (cue or intent == "whatif" or (asks and score > 0.2)):
        return h_whatif(msg, e, params, r, state)
    # 3) NGO by name
    if re.search(r"\b(asha|annapurna|seva|hope|roshni|disha|karuna)\b", m):
        out = h_ngo_info(msg, e, params, r, state)
        if out: return out
    # 4) normal intents
    if score >= 0.22:
        if intent in HANDLERS:
            return HANDLERS[intent](msg, e, params, r, state)
        return R(STATIC[intent], STATIC_SUGG.get(intent, DEFAULT_SUGG))
    # 5) optional LLM, otherwise graceful fallback
    ans = llm_reply(msg, {k: r[k] for k in ("weekday", "demand", "prepared", "surplus", "level", "recommended_prep")})
    if ans:
        return R(ans, DEFAULT_SUGG, source="llm")
    hint = f" Did you mean: \u201c{nearest.capitalize()}?\u201d" if score >= 0.12 else ""
    return R("I'm not sure I understood that." + hint + " I can help with surplus, how much to cook, what-if scenarios, NGO matching and food safety.", DEFAULT_SUGG)
