import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import engine
from app import app


def test_more_prepared_means_more_surplus():
    c = app.test_client()
    a = c.post("/api/analyse", json={"prepared": 300}).get_json()
    b = c.post("/api/analyse", json={"prepared": 600}).get_json()
    assert b["surplus"] > a["surplus"]


def test_holiday_lowers_demand():
    c = app.test_client()
    n = c.post("/api/analyse", json={"date": "2026-12-02", "holiday": 0}).get_json()["demand"]
    h = c.post("/api/analyse", json={"date": "2026-12-02", "holiday": 1}).get_json()["demand"]
    assert h < n


def test_allocation_respects_capacity_and_total():
    alloc, left = engine.match(500, (12.9352, 77.6245))
    assert sum(a["meals"] for a in alloc) + left == 500
    assert all(a["meals"] > 0 for a in alloc)


def test_no_prediction_below_zero():
    r = app.test_client().post("/api/analyse", json={"prepared": 1}).get_json()
    assert r["surplus"] == 0 and r["allocation"] == []


FORM = {"venue": "canteen", "area": "Koramangala", "date": "2026-12-02", "footfall": 400, "prepared": 520}


def chat(msg, state=None, form=FORM):
    return app.test_client().post("/api/chat", json={"message": msg, "form": form, "state": state}).get_json()


def test_chat_surplus_matches_model():
    truth = app.test_client().post("/api/analyse", json=FORM).get_json()["surplus"]
    assert str(truth) in chat("how much surplus will I have today")["reply"]


def test_chat_handles_typos():
    assert "left over" in chat("how mutch surplas will i have")["reply"]
    assert "60" in chat("wat is food safty")["reply"]


def test_chat_whatif_and_followup_memory():
    a = chat("what if I cook 300 meals on Saturday?")
    assert "Saturday" in a["reply"] and "300 meals prepared" in a["reply"]
    b = chat("and on sunday?", state=a["state"])
    assert "Sunday" in b["reply"] and "300 meals prepared" in b["reply"]


def test_chat_set_form_action():
    r = chat("set meals prepared to 400")
    assert r["action"]["set"]["prepared"] == 400 and r["action"]["run"]


def test_chat_apply_and_donate_actions():
    assert chat("apply your suggestion")["action"]["set"]["prepared"] > 0
    assert chat("donate now")["action"]["donate"] is True


def test_chat_ngo_and_unknown():
    assert "Asha" in chat("tell me about asha shelter")["reply"]
    assert "not sure" in chat("what is the capital of france")["reply"].lower()


def test_chat_new_scenario_does_not_inherit_old_flags():
    a = chat("what if it rains on friday")
    b = chat("restaurant in whitefield on friday with 200 people cooking 250 meals", state=a["state"])
    assert "rain" not in b["reply"].split("Predicted")[0]
