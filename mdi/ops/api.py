"""Operations endpoints: sign-in, zones, AIS radar, incidents, alerts, audit, live calls."""

from __future__ import annotations

import asyncio
import json

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from mdi.ops import alerts, auth, incidents, live, store, zones
from mdi.ops.ais import fleet

router = APIRouter()
EDITOR = auth.require_any("edit_own_region", "edit_any_region")


class LoginIn(BaseModel):
    username: str
    password: str


class IncidentIn(BaseModel):
    transcript: str
    report: dict
    incident_id: str | None = None
    source: str = "console"


class FieldEdit(BaseModel):
    field: str
    value: object


class StatusIn(BaseModel):
    status: str
    note: str = ""


class ReasonIn(BaseModel):
    reason: str


def startup() -> None:
    store.init()
    auth.seed_users()


# --- auth ----------------------------------------------------------------------------

@router.post("/api/auth/login")
def login(body: LoginIn) -> dict:
    return auth.login(body.username.strip().lower(), body.password)


@router.get("/api/auth/me")
def me(user: dict = Depends(auth.current_user)) -> dict:
    return auth.public(user)


# --- zones ---------------------------------------------------------------------------

@router.get("/api/zones")
def get_zones() -> dict:
    return zones.geojson()


@router.get("/api/languages")
def languages() -> list[dict]:
    from mdi.ops.languages import catalogue

    return catalogue()


@router.get("/api/zones/locate")
def locate(lat: float, lon: float) -> dict:
    return zones.locate(lat, lon)


# --- radar ---------------------------------------------------------------------------

@router.get("/api/vessels")
def vessels(user: dict = Depends(auth.current_user)) -> dict:
    snap = fleet().snapshot()
    return {"source": "simulated AIS", "count": len(snap), "vessels": snap}


@router.get("/api/vessels/dark")
def dark(user: dict = Depends(auth.current_user)) -> list[dict]:
    return fleet().dark()


@router.get("/api/vessels/near")
def near(lat: float, lon: float, radius_nm: float = 30.0, user: dict = Depends(auth.current_user)) -> list[dict]:
    return fleet().near(lat, lon, radius_nm)


@router.get("/api/vessels/{mmsi}/card")
def vessel_card(mmsi: str, user: dict = Depends(auth.current_user)) -> dict:
    d = fleet().plain(mmsi, incidents.list_for(user))
    if d is None:
        raise HTTPException(404, "unknown MMSI")
    return d


@router.get("/api/vessels/{mmsi}")
def vessel(mmsi: str, user: dict = Depends(auth.current_user)) -> dict:
    d = fleet().detail(mmsi)
    if d is None:
        raise HTTPException(404, "unknown MMSI")
    d["nearby_incidents"] = [i for i in incidents.list_for(user) if i["lat"] is not None
                             and abs(i["lat"] - d["lat"]) < 1 and abs(i["lon"] - d["lon"]) < 1]
    return d


# --- incidents -----------------------------------------------------------------------

@router.get("/api/incidents")
def list_incidents(closed: bool = False, user: dict = Depends(auth.current_user)) -> list[dict]:
    return incidents.list_for(user, closed)


def _get_visible(iid: str, user: dict) -> dict:
    inc = incidents.get(iid)
    if inc is None:
        raise HTTPException(404, "unknown incident")
    if not auth.can_view(user, inc["region"], iid):
        raise HTTPException(403, f"incident belongs to {inc['region']}: use break-glass with a reason")
    return inc


@router.post("/api/incidents")
def create_incident(body: IncidentIn, user: dict = Depends(EDITOR)) -> dict:
    return incidents.upsert(body.report, body.transcript, user["username"], body.incident_id, body.source)


@router.get("/api/incidents/{iid}")
def get_incident(iid: str, user: dict = Depends(auth.current_user)) -> dict:
    inc = _get_visible(iid, user)
    pos = inc.get("lat")
    inc["nearby_vessels"] = fleet().near(inc["lat"], inc["lon"]) if pos is not None else []
    inc["alert_history"] = store.rows("SELECT * FROM alerts WHERE incident_id=? ORDER BY created DESC", (iid,))
    return inc


@router.patch("/api/incidents/{iid}/field")
def edit_field(iid: str, body: FieldEdit, user: dict = Depends(auth.current_user)) -> dict:
    inc = _get_visible(iid, user)
    if not auth.can_edit(user, inc["region"], iid):
        raise HTTPException(403, "read-only for your role or region")
    return incidents.edit_field(iid, body.field, body.value, user["username"])


@router.post("/api/incidents/{iid}/status")
def set_status(iid: str, body: StatusIn, user: dict = Depends(auth.current_user)) -> dict:
    inc = _get_visible(iid, user)
    if not auth.can_edit(user, inc["region"], iid):
        raise HTTPException(403, "read-only for your role or region")
    if inc["status"] == "cancellation_requested" and body.status == "closed" and not auth.can(user, "confirm_cancellation"):
        raise HTTPException(403, "a supervisor must confirm a cancelled distress before it is closed")
    return incidents.set_status(iid, body.status, user["username"], body.note)


@router.post("/api/incidents/{iid}/break-glass")
def break_glass(iid: str, body: ReasonIn, user: dict = Depends(auth.require("edit_own_region"))) -> dict:
    if len(body.reason.strip()) < 10:
        raise HTTPException(422, "give a reason of at least 10 characters")
    if incidents.get(iid) is None:
        raise HTTPException(404, "unknown incident")
    return incidents.break_glass(iid, user, body.reason.strip())


class AutopilotIn(BaseModel):
    interval_s: float = 20.0
    call_ids: list[str] | None = None


class DecisionIn(BaseModel):
    action: str  # send | hold | resolve


@router.get("/api/autopilot")
def autopilot_status(user: dict = Depends(auth.current_user)) -> dict:
    from mdi.ops.autopilot import pilot

    return pilot.status()


@router.post("/api/autopilot/start")
async def autopilot_start(body: AutopilotIn, user: dict = Depends(EDITOR)) -> dict:
    from mdi.ops.autopilot import pilot

    return pilot.start(body.interval_s, body.call_ids, user)


@router.post("/api/autopilot/end-call")
def autopilot_end_call(user: dict = Depends(EDITOR)) -> dict:
    from mdi.ops.autopilot import pilot

    return pilot.end_call(user["username"])


@router.post("/api/autopilot/stop")
def autopilot_stop(user: dict = Depends(auth.current_user)) -> dict:
    from mdi.ops.autopilot import pilot

    return pilot.stop()


@router.post("/api/incidents/{iid}/decision")
def decide(iid: str, body: DecisionIn, user: dict = Depends(EDITOR)) -> dict:
    from mdi.ops.autopilot import pilot

    if body.action not in ("send", "hold", "resolve"):
        raise HTTPException(422, "action must be send, hold or resolve")
    try:
        return pilot.decide(iid, body.action, user["username"])
    except KeyError:
        raise HTTPException(404, "unknown incident")


class SweepIn(BaseModel):
    kind: str = "helicopter"
    unit: str = "operator-tasked unit"


@router.get("/api/incidents/{iid}/search")
def get_search(iid: str, user: dict = Depends(auth.current_user)) -> dict:
    from mdi.ops import search
    from mdi.ops.autopilot import search_state

    _get_visible(iid, user)
    state = search_state(iid)
    if state is None:
        raise HTTPException(422, "no position yet")
    return search.public(state)


@router.post("/api/incidents/{iid}/search/sweep")
def post_sweep(iid: str, body: SweepIn, user: dict = Depends(EDITOR)) -> dict:
    """Record an unsuccessful (or successful) search of the next best box for this unit type."""
    from mdi.ops import search
    from mdi.ops.autopilot import run_sweep

    _get_visible(iid, user)
    if body.kind not in search.SWEEP_NM:
        raise HTTPException(422, f"unit kind must be one of {list(search.SWEEP_NM)}")
    state = run_sweep(iid, body.kind, body.unit)
    if state is None:
        raise HTTPException(422, "no position yet")
    out = search.public(state, [body.kind])
    alerts.hub.send_soon({"type": "search", "incident_id": iid, "search": out, "regions": None})
    return out


@router.post("/api/demo/reset")
def demo_reset(user: dict = Depends(EDITOR)) -> dict:
    """Clear incidents, alerts and dispatches (accounts and the audit log are kept)."""
    from mdi.ops.autopilot import pilot

    pilot.stop(cancel=True)
    pilot.dispatches.clear()
    pilot.handled = 0
    pilot.queue = []
    store.execute("DELETE FROM incidents")
    store.execute("DELETE FROM alerts")
    store.execute("DELETE FROM grants")
    store.execute("DELETE FROM handovers")
    store.execute("DELETE FROM transfers")
    store.audit(user["username"], "demo_reset")
    alerts.hub.send_soon({"type": "reset", "regions": None})
    return {"ok": True}


@router.get("/api/report/{name}")
def report(name: str, user: dict = Depends(auth.current_user)) -> dict:
    """Experiment results shown on the Models page (whitelisted files in reports/)."""
    allowed = {"active_learning", "monitoring", "safety_eval"}
    if name not in allowed:
        raise HTTPException(404, "unknown report")
    p = store.ROOT / "reports" / f"{name}.json"
    if not p.exists():
        raise HTTPException(404, "not generated yet")
    return json.loads(p.read_text())


@router.get("/api/monitoring")
def monitoring(user: dict = Depends(auth.current_user)) -> dict:
    from mdi.ops.monitoring import live_status

    return live_status()


class TransferIn(BaseModel):
    to_region: str
    reason: str = "transferred by the operator"


@router.get("/api/transfers")
def transfers(user: dict = Depends(auth.current_user)) -> list[dict]:
    return incidents.transfers_for(user)


@router.get("/api/incidents/{iid}/transfer_options")
def transfer_options(iid: str, user: dict = Depends(auth.current_user)) -> list[dict]:
    _get_visible(iid, user)
    return incidents.transfer_options(iid)


@router.post("/api/incidents/{iid}/transfer")
def transfer(iid: str, body: TransferIn, user: dict = Depends(EDITOR)) -> dict:
    inc = _get_visible(iid, user)
    if not auth.can_edit(user, inc["region"], iid):
        raise HTTPException(403, "only the owning MRCC can hand this case over")
    t = incidents.propose_transfer(iid, body.to_region, body.reason, user["username"])
    if t is None:
        raise HTTPException(422, "pick another MRCC region")
    return t


@router.post("/api/transfers/{tid}/{decision}")
def decide_transfer(tid: int, decision: str, user: dict = Depends(EDITOR)) -> dict:
    if decision not in ("accept", "decline"):
        raise HTTPException(422, "accept or decline")
    try:
        return incidents.decide_transfer(tid, user, decision == "accept")
    except KeyError:
        raise HTTPException(404, "unknown transfer")
    except PermissionError as e:
        raise HTTPException(403, str(e))
    except ValueError as e:
        raise HTTPException(409, str(e))


class HandoverIn(BaseModel):
    note: str = ""


@router.get("/api/handover")
def handover(user: dict = Depends(auth.current_user)) -> dict:
    """The summary the outgoing officer reviews, plus any handover waiting for this officer."""
    s = incidents.handover_summary(user)
    s["pending"] = incidents.pending_handover(user)
    return s


@router.post("/api/handover")
def handover_start(body: HandoverIn, user: dict = Depends(EDITOR)) -> dict:
    return incidents.start_handover(user, body.note)


@router.post("/api/handover/{hid}/accept")
def handover_accept(hid: int, user: dict = Depends(EDITOR)) -> dict:
    try:
        return incidents.accept_handover(hid, user)
    except KeyError:
        raise HTTPException(404, "unknown handover")
    except PermissionError as e:
        raise HTTPException(403, str(e))
    except ValueError as e:
        raise HTTPException(409, str(e))


# --- alerts / audit --------------------------------------------------------------------

@router.get("/api/alerts")
def get_alerts(user: dict = Depends(auth.current_user)) -> dict:
    region = None if user["region"] == "hq" else user["region"]
    recent = store.rows("SELECT * FROM alerts" + (" WHERE region=?" if region else "") + " ORDER BY created DESC LIMIT 60",
                        (region,) if region else ())
    return {"open": alerts.open_alerts(region), "recent": recent, "ack_timeout_s": alerts.ACK_TIMEOUT_S}


@router.post("/api/alerts/{aid}/ack")
def ack(aid: int, user: dict = Depends(auth.require("ack_alerts"))) -> dict:
    return alerts.acknowledge(aid, user["username"])


@router.get("/api/audit")
def audit_log(limit: int = 100, user: dict = Depends(auth.current_user)) -> dict:
    if not (auth.can(user, "read_audit") or auth.can(user, "manage_users")):
        raise HTTPException(403, "auditors and admins only")
    return {"verify": store.verify_audit(),
            "entries": store.rows("SELECT id, ts, username, action, target, payload FROM audit ORDER BY id DESC LIMIT ?", (limit,))}


# --- WebSockets --------------------------------------------------------------------------

def _ws_user(token: str | None) -> dict:
    claims = auth.read_token(token or "")
    u = store.rows("SELECT username, name, role, region FROM users WHERE username=?", (claims["sub"],))
    if not u:
        raise HTTPException(401, "unknown user")
    return u[0]


async def _ws_auth(ws: WebSocket) -> dict | None:
    """Accept, then expect {"token": ...} as the first message (keeps tokens out of URLs and access logs)."""
    await ws.accept()
    try:
        first = json.loads(await asyncio.wait_for(ws.receive_text(), timeout=10))
        return _ws_user(first.get("token"))
    except Exception:
        await ws.close(code=4401)
        return None


@router.websocket("/ws/events")
async def ws_events(ws: WebSocket):
    user = await _ws_auth(ws)
    if user is None:
        return
    alerts.hub.clients[id(ws)] = (ws, user)
    alerts.hub.loop = asyncio.get_running_loop()
    try:
        while True:
            await ws.receive_text()  # keep-alive pings from the client
    except WebSocketDisconnect:
        pass
    finally:
        alerts.hub.clients.pop(id(ws), None)


@router.websocket("/ws/live")
async def ws_live(ws: WebSocket, call_id: str | None = None, mode: str = "text",
                  speed: float = 1.0, loss: float = 0.0, jitter_ms: float = 0.0, delay_ms: float = 0.0,
                  language: str = "en"):
    """Live call. mode=text|audio replays a stored call; mode=mic receives float32 16 kHz PCM frames."""
    user = await _ws_auth(ws)
    if user is None:
        return
    from mdi.api import ROOT, audio_manifest, calls

    async def send(ev: dict) -> None:
        await ws.send_text(json.dumps(ev, default=str))

    call = live.LiveCall(send, user, language)
    try:
        if mode == "mic":
            rec = live.StreamingRecognizer(language)

            async def frames():
                while True:
                    msg = await ws.receive()
                    if msg.get("bytes"):
                        yield np.frombuffer(msg["bytes"], dtype=np.float32)
                    elif msg.get("text") == "end" or msg.get("type") == "websocket.disconnect":
                        return

            await send({"type": "ready", "mode": "mic", "t": 0})
            await live.stream_frames(call, frames(), "CALLER", rec)
            await call.done()
        else:
            d = calls().get(call_id or "")
            if d is None:
                await send({"type": "error", "message": "unknown call"})
                return
            m = audio_manifest().get(call_id)
            if mode == "audio" and m:
                await send({"type": "ready", "mode": "audio", "call_id": call_id, "t": 0})
                call.language = d["language"]
                await live.replay_audio(call, m["turns"], ROOT, speed, loss, jitter_ms, delay_ms)
            else:
                await send({"type": "ready", "mode": "text", "call_id": call_id, "t": 0})
                await live.replay_text(call, d["transcript"], speed=speed)
    except WebSocketDisconnect:
        return
    except Exception as e:  # report, never crash the socket silently
        try:
            await send({"type": "error", "message": f"{type(e).__name__}: {e}"})
        except Exception:
            pass
    finally:
        try:
            await ws.close()
        except Exception:
            pass


async def run_background() -> None:
    asyncio.get_running_loop().create_task(alerts.escalation_loop())
