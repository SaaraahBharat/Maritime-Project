"""Operations layer: accounts, zones, alerts/escalation, audit chain, AIS picture."""

import time

import pytest


@pytest.fixture()
def ops(tmp_path, monkeypatch):
    from mdi.ops import store

    monkeypatch.setattr(store, "DB_PATH", tmp_path / "ops.db")
    store.init()
    return store


def test_password_login_and_token(ops):
    from fastapi import HTTPException

    from mdi.ops import auth

    auth.create_user("op.test", "s3cret-pass", "Test", "operator", "west")
    out = auth.login("op.test", "s3cret-pass")
    assert auth.read_token(out["token"])["region"] == "west"
    with pytest.raises(HTTPException):
        auth.login("op.test", "wrong")
    with pytest.raises(HTTPException):
        auth.read_token(out["token"][:-2] + "xx")  # tampered signature


def test_region_scoping():
    from mdi.ops import auth

    op = {"username": "a", "role": "operator", "region": "west"}
    assert auth.can_edit(op, "west") and not auth.can_edit(op, "east")
    assert auth.can_view({"username": "n", "role": "liaison", "region": "hq"}, "east")
    assert not auth.can_edit({"username": "n", "role": "liaison", "region": "hq"}, "east")


@pytest.mark.parametrize("lat,lon,zone", [(18.9, 72.5, "Maharashtra"), (13.0, 80.5, "Tamil Nadu North"),
                                          (11.6, 92.8, "South Andaman")])
def test_zone_lookup(lat, lon, zone):
    from mdi.ops import zones

    assert zones.locate(lat, lon)["zone"] == zone


def test_zone_thresholds():
    from mdi.ops import zones

    assert not zones.locate(40.0, 75.0)["valid"]  # outside validity box
    border = zones.locate(20.05, 70.0)  # Gujarat / Maharashtra border
    assert border["neighbours"] and any("both zones" in f for f in border["flags"])
    cross = zones.drift_crossings([[20.1, 70.0]] * 50 + [[19.9, 70.0]] * 50, "Gujarat")
    assert cross and cross[0]["zone"] == "Maharashtra"


def test_alert_escalation_and_ack(ops):
    from mdi.ops import alerts

    a = alerts.raise_alert("DISTRESS", "critical", "test", "INC-1", ["west"])
    assert alerts.escalate_due(now=a["created"] + 61)[0]["escalation"] == 1
    assert alerts.escalate_due(now=a["created"] + 181)[0]["escalation"] == 2
    alerts.acknowledge(a["id"], "op.test")
    assert alerts.open_alerts("west") == []


def test_alert_dedup_and_distress_until_acked(ops):
    from mdi.ops import alerts

    assert alerts.raise_alert("WARNING", "zone", "x", "INC-2", ["west"])
    assert alerts.raise_alert("WARNING", "zone", "x", "INC-2", ["west"]) is None
    a = alerts.raise_alert("DISTRESS", "critical", "x", "INC-2", ["west"])
    assert alerts.raise_alert("DISTRESS", "critical", "x", "INC-2", ["west"]) is None  # still open: no duplicate
    alerts.acknowledge(a["id"], "op")
    assert alerts.raise_alert("DISTRESS", "critical", "x", "INC-3", ["west"])  # new distress always gets through


def test_alert_reaches_every_region(ops):
    from mdi.ops import alerts

    alerts.raise_alert("URGENT", "handover", "x", "INC-4", ["east", "west"])
    assert len(alerts.open_alerts("east")) == 1 and len(alerts.open_alerts("west")) == 1


def test_audit_chain_detects_tampering(ops):
    ops.audit("u", "login")
    ops.audit("u", "edit_field", "INC-1", {"field": "pob", "to": 7})
    assert ops.verify_audit()["ok"]
    ops.execute("UPDATE audit SET payload='{}' WHERE id=2")
    assert not ops.verify_audit()["ok"]


def test_ais_picture():
    from mdi.ops.ais import Fleet

    f = Fleet(n=60, seed=3)
    snap = f.snapshot()
    assert len(snap) == 60 and len(f.dark()) == 3
    near = f.near(18.9, 72.5, radius_nm=200)
    assert near == sorted(near, key=lambda r: r["distance_nm"])
    d = f.detail(snap[0]["mmsi"])
    assert len(d["track"]) > 10


def test_live_metrics_flip_flops():
    from mdi.ops.live import CallMetrics

    m = CallMetrics()
    m.observe({"fields": {"pob": {"value": 5}}, "severity": "HIGH"}, [{"level": "URGENT"}])
    m.observe({"fields": {"pob": {"value": 6}, "position": {"value": {"lat": 1}}}}, [])
    s = m.summary()
    assert s["field_flip_flops"] == {"pob": 1} and s["time_to_alert_s"] is not None and s["time_to_position_s"] is not None


def _report(vessel, lat, lon, sev="HIGH", mmsi=None, pob=None):
    f = {"vessel_name": {"value": vessel, "confidence": 0.9}, "position": {"value": {"lat": lat, "lon": lon}, "confidence": 0.9}}
    if mmsi:
        f["mmsi"] = {"value": mmsi, "confidence": 1.0}
    if pob:
        f["pob"] = {"value": pob, "confidence": 1.0}
    return {"fields": f, "severity": sev, "missing_fields": [], "call_status": "active"}


def test_repeat_call_is_merged_and_never_lowers_severity(ops):
    from mdi.ops import incidents

    a = incidents.upsert(_report("Sea Hawk", 18.9, 72.5, "CRITICAL", pob=6), "CALLER: first", "op")
    b = incidents.upsert(_report("Sea Hawke", 18.91, 72.51, "HIGH"), "CALLER: second", "op")  # ASR misspelling
    assert b["id"] == a["id"] and b["calls"] == 2
    assert b["report"]["severity"] == "CRITICAL" and b["report"]["fields"]["pob"]["value"] == 6
    c = incidents.upsert(_report("Lakshmi", 13.0, 80.5), "CALLER: other", "op")
    assert c["id"] != a["id"]


def test_handover_summary(ops):
    from mdi.ops import auth, incidents

    auth.create_user("op", "pw-123456", "Op", "operator", "west")
    incidents.upsert(_report("Sea Hawk", 18.9, 72.5, "CRITICAL"), "CALLER: x", "op")
    s = incidents.handover_summary({"username": "op", "role": "operator", "region": "west"})
    assert s["counts"]["open"] == 1 and s["counts"]["critical"] == 1


def test_planner_sizes_rescue_and_respects_busy_assets():
    from mdi.ops import planner
    from mdi.response import engine

    assets = engine.coast_guard_assets()
    rep = _report("Sagar Rani", 13.25, 80.5, "CRITICAL", pob=12)
    rep["fields"]["incident_types"] = {"value": ["capsizing"], "confidence": 1.0}
    p = planner.plan(rep, 13.25, 80.5, assets, busy=set())
    roles = {u["role"] for u in p["units"]}
    assert {"helicopter rescue", "fast rescue boat", "patrol ship"} <= roles and p["kind"] == "rescue"
    first = p["units"][0]["asset"]
    p2 = planner.plan(rep, 13.25, 80.5, assets, busy={first})
    assert first not in {u["asset"] for u in p2["units"]}


def test_planner_needs_position_and_handles_cancellation():
    from mdi.ops import planner

    rep = _report("X", 0, 0)
    assert planner.plan(rep, None, None, [], set())["kind"] == "need_position"
    rep["call_status"] = "cancellation_requested"
    assert planner.plan(rep, 13, 80, [], set())["kind"] == "cancelled"


def test_planner_grounds_helicopters_in_high_wind():
    from mdi.ops import planner
    from mdi.response import engine

    rep = _report("Blue Heron", 15.33, 73.42, "HIGH", pob=4)
    rep["fields"]["incident_types"] = {"value": ["man_overboard"], "confidence": 1.0}
    p = planner.plan(rep, 15.33, 73.42, engine.coast_guard_assets(), set(), {"wind_kn": 55})
    assert all(u["kind"] != "helicopter" for u in p["units"]) and p["notes"]


def test_every_coastal_zone_has_languages_with_translation():
    from mdi.ops import languages, zones

    for name, *_ in zones.ZONES:
        langs = languages.expected(name)
        assert langs, name
        assert all(languages.nllb_code(c) for c in langs)
    assert {"gu", "mr", "kok", "kn", "ml", "ta", "te", "or", "bn"} <= set(languages.LANGUAGES)


def test_bayesian_search_update_and_pos():
    import numpy as np

    from mdi.ops import search

    rng = np.random.default_rng(0)
    pts = np.column_stack([13.25 + rng.normal(0, 0.03, 2000), 80.5 + rng.normal(0, 0.03, 2000)])
    st = search.create(pts, (13.25, 80.5), 3.0, "person", seed=1)
    st["truth"] = 0  # park the casualty in a corner so the first searches miss
    p0 = np.array(st["post"])
    nxt = search.next_area(st, "helicopter")
    rec = search.sweep(st, "helicopter", "heli", rng=np.random.default_rng(5))
    post = np.array(st["post"]).reshape(search.N, search.N)
    i, j, k = nxt["i"], nxt["j"], nxt["k"]
    assert not rec["found"] and abs(post.sum() - 1) < 1e-6
    assert post[i:i + k, j:j + k].sum() < p0.reshape(search.N, search.N)[i:i + k, j:j + k].sum()  # searched box drops
    assert abs(rec["pos_after"] - nxt["expected_gain"]) < 1e-3  # POS = mass removed = prior*POD
    assert 0 < search.pod("boat", "person") < search.pod("helicopter", "craft") < 1


def test_drift_statistics():
    import numpy as np

    from scripts.monitoring_demo import cusum_lower, psi

    rng = np.random.default_rng(0)
    ref = rng.normal(0.8, 0.05, 2000)
    assert psi(ref, rng.normal(0.8, 0.05, 500)) < 0.1  # same distribution: stable
    assert psi(ref, rng.normal(0.7, 0.05, 500)) > 0.25  # shifted: act
    stream = np.concatenate([rng.normal(0.8, 0.05, 300), rng.normal(0.72, 0.05, 100)])
    _, alarm = cusum_lower(stream, 0.8, 0.05)
    assert alarm is not None and 300 <= alarm < 320  # fires soon after the change, not before


def test_region_transfer_when_drift_crosses(ops, monkeypatch):
    """A casualty off Kanyakumari in Kochi's region drifts east into Tuticorin's: the system
    proposes a transfer, only the receiving region can accept, and the old owner keeps watching."""
    monkeypatch.setenv("MDI_OFFLINE", "1")
    from mdi.ops import auth, incidents

    auth.create_user("op.w", "pw-123456", "W", "operator", "west")
    auth.create_user("op.e", "pw-123456", "E", "operator", "east")
    inc = incidents.upsert(_report("Kanni Amman", 6.0, 77.45, "LOW"), "CALLER: x", "op.w")
    assert inc["region"] == "west"
    t = incidents.drift_region_check(inc["id"])
    assert t and t["to_region"] == "east" and t["status"] == "proposed"
    assert incidents.drift_region_check(inc["id"])["id"] == t["id"]  # proposed once, not repeatedly
    west = {"username": "op.w", "role": "operator", "region": "west"}
    east = {"username": "op.e", "role": "operator", "region": "east"}
    assert [x["id"] for x in incidents.transfers_for(east)] == [t["id"]]
    with pytest.raises(PermissionError):
        incidents.decide_transfer(t["id"], west, True)  # the sender cannot accept for the receiver
    done = incidents.decide_transfer(t["id"], east, True)
    assert done["status"] == "accepted" and incidents.get(inc["id"])["region"] == "east"
    assert inc["id"] in [i["id"] for i in incidents.list_for(west)]  # previous owner keeps visibility
    with pytest.raises(ValueError):
        incidents.decide_transfer(t["id"], east, False)  # already decided


def test_no_transfer_when_drift_stays_in_region(ops, monkeypatch):
    monkeypatch.setenv("MDI_OFFLINE", "1")
    from mdi.ops import incidents

    inc = incidents.upsert(_report("Sea Hawk", 18.9, 72.5), "CALLER: x", "op")
    assert incidents.drift_region_check(inc["id"]) is None
