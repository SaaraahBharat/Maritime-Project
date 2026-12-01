"""Control-room autopilot: calls arrive on their own, everything up to the decision is automatic.

    incoming audio -> live ASR -> extraction + safety layer -> incident (zone, alerts)
                   -> response plan (units, ships to alert, search area, advice)
                   -> controller clicks Send / Hold / Resolved
                   -> dispatched units move on the map until they are on scene

Units travel at their real speed multiplied by DISPATCH_SPEEDUP so a 30-minute
transit takes a minute in the demo. Nothing is dispatched without the Send click.
"""

from __future__ import annotations

import asyncio
import json
import math
import time

from mdi.data.spoken import haversine_nm
from mdi.ops import alerts, incidents, live, planner, store

DISPATCH_SPEEDUP = 60.0
SYSTEM_USER = {"username": "autopilot", "name": "Autopilot", "role": "operator", "region": "hq"}


class Autopilot:
    def __init__(self) -> None:
        self.running = False
        self.task: asyncio.Task | None = None
        self.mover: asyncio.Task | None = None
        self.queue: list[str] = []
        self.interval_s = 20.0
        self.current: str | None = None
        self.dispatches: dict[str, dict] = {}  # asset name -> {incident_id, from, to, start, eta_s, arrived}
        self.handled = 0
        self.user = SYSTEM_USER
        self.last_sweep: dict[str, float] = {}
        self.call_task: asyncio.Task | None = None

    # --- broadcast ---------------------------------------------------------------
    async def emit(self, ev: dict) -> None:
        await alerts.hub.send({**ev, "regions": None})

    def status(self) -> dict:
        return {"running": self.running, "current_call": self.current, "queue": len(self.queue),
                "interval_s": self.interval_s, "handled": self.handled, "speedup": DISPATCH_SPEEDUP,
                "dispatches": self.dispatch_view()}

    # --- call feed ---------------------------------------------------------------
    def _default_queue(self) -> list[str]:
        from mdi.api import audio_manifest

        am = audio_manifest()
        demo = sorted(k for k in am if k.startswith("demo-"))
        return demo or sorted(am)

    def start(self, interval_s: float = 20.0, call_ids: list[str] | None = None, user: dict | None = None) -> dict:
        """Calls are received by the watch of the controller who pressed Start (their MRCC keeps
        access and gets handover alerts when the casualty is in another region)."""
        self.interval_s = interval_s
        if user:
            self.user = user
        if call_ids:
            self.queue = list(call_ids)
        elif not self.queue:
            self.queue = self._default_queue()
        self.running = True
        loop = asyncio.get_running_loop()
        if self.task is None or self.task.done():  # resuming a paused watch reuses the same loop
            self.task = loop.create_task(self._run())
            if self.mover is None or self.mover.done():
                self.mover = loop.create_task(self._move_units())
        store.audit("autopilot", "autopilot_start", "", {"queue": len(self.queue)})
        return self.status()

    def end_call(self, user: str) -> dict:
        """The operator ends the call in progress now; what was heard so far stays with the incident."""
        if self.call_task and not self.call_task.done():
            store.audit(user, "end_call", self.current or "")
            self.call_task.cancel()
        return self.status()

    def stop(self, cancel: bool = False) -> dict:
        """Pause after the current call; cancel=True also abandons the call in progress."""
        self.running = False
        if cancel and self.task and not self.task.done():
            self.task.cancel()
            self.current = None
        store.audit("autopilot", "autopilot_stop")
        return self.status()

    async def _run(self) -> None:
        await self.emit({"type": "autopilot", "status": self.status()})
        while self.running and self.queue:
            cid = self.queue.pop(0)
            self.call_task = asyncio.get_running_loop().create_task(self._handle_call(cid))
            try:
                await self.call_task
            except asyncio.CancelledError:
                if self.task and self.task.cancelling():  # the whole watch was stopped (reset)
                    raise
                await self.emit({"type": "autocall", "call_id": cid, "event": {"type": "ended", "by": "operator", "t": 0}})
            except Exception as e:  # one bad call must not stop the watch
                await self.emit({"type": "autocall", "call_id": cid, "event": {"type": "error", "message": str(e)}})
            self.current = None
            self.handled += 1
            await self.emit({"type": "autopilot", "status": self.status()})
            while not self.running and self.queue:  # paused: wait here instead of exiting
                await asyncio.sleep(0.5)
            for _ in range(int(self.interval_s)):
                await asyncio.sleep(1)
        self.running = False
        await self.emit({"type": "autopilot", "status": self.status()})

    async def _handle_call(self, cid: str) -> None:
        from mdi.api import ROOT, audio_manifest

        m = audio_manifest()[cid]
        self.current = cid
        await self.emit({"type": "autopilot", "status": self.status()})
        state = {"incident": None, "planned_for": None}

        async def send(ev: dict) -> None:
            # the card must know its incident before the plan for it arrives
            await self.emit({"type": "autocall", "call_id": cid, "audio": f"/api/audio/{cid}", "event": ev})
            if ev["type"] == "report":
                state["incident"] = ev["incident_id"]
                await self._replan(ev["incident_id"], ev["report"], state)

        call = live.LiveCall(send, self.user, m.get("language", "en"))
        await self.emit({"type": "autocall", "call_id": cid, "audio": f"/api/audio/{cid}",
                         "event": {"type": "incoming", "language": m.get("language"), "t": 0}})
        await live.replay_audio(call, m["turns"], ROOT, asr_speakers={"CALLER"})

    async def _replan(self, iid: str, report: dict, state: dict) -> None:
        from mdi.api import assets, conditions, response, ResponseIn
        from mdi.ops.ais import fleet

        inc = incidents.get(iid)
        if inc is None:
            return
        key = json.dumps([report.get("severity"), inc["lat"], inc["lon"],
                          (report["fields"].get("incident_types") or {}).get("value"),
                          (report["fields"].get("pob") or {}).get("value")], default=str)
        if key == state["planned_for"]:
            return
        state["planned_for"] = key
        search, cond, near = None, None, []
        if inc["lat"] is not None:
            unc = (report["fields"].get("position") or {}).get("value", {}).get("uncertainty_nm", 0.5)
            r = await asyncio.to_thread(response, ResponseIn(lat=inc["lat"], lon=inc["lon"], uncertainty_nm=unc, hours=1.0))
            search = {"lat": r["area"]["lat"], "lon": r["area"]["lon"], "r90_nm": round(r["area"]["r90_nm"], 1),
                      "drift_nm": r["drift_nm"]}
            cond = r["conditions"]
            near = fleet().near(inc["lat"], inc["lon"], 25)
        busy = {a for a, d in self.dispatches.items() if not d.get("released")}
        loc = inc.get("location") or {}
        plausible = inc["lat"] is not None and loc.get("valid", True) and not any("outside" in f for f in loc.get("flags", []))
        p = planner.plan(report, inc["lat"] if plausible else None, inc["lon"] if plausible else None, assets(), busy, cond, near, search)
        if inc["lat"] is not None and not plausible:
            p["headline"] = (report["fields"].get("vessel_name") or {}).get("value") or "Unknown vessel"
            p["advice"] = "Heard position is outside the Indian search region: read the position back to the caller before sending units."
        # a corrected position re-routes units already under way
        for d in self.dispatches.values():
            if d["incident_id"] == iid and not d.get("released") and plausible and d["to"] != [inc["lat"], inc["lon"]]:
                d["to"] = [inc["lat"], inc["lon"]]
                d["rerouted"] = True
        set_plan(iid, p)
        await self.emit({"type": "plan", "incident_id": iid, "plan": p})
        if plausible:
            await asyncio.to_thread(incidents.drift_region_check, iid)

    # --- decisions -----------------------------------------------------------------
    def decide(self, iid: str, action: str, user: str) -> dict:
        inc = incidents.get(iid)
        if inc is None:
            raise KeyError(iid)
        p = inc.get("plan") or {}
        now = time.time()
        for a in store.rows("SELECT id FROM alerts WHERE incident_id=? AND acked_by IS NULL", (iid,)):
            alerts.acknowledge(a["id"], user)  # a decision on the incident acknowledges its alarms
        if action == "send":
            for u in p.get("units", []):
                if u["asset"] in self.dispatches and not self.dispatches[u["asset"]].get("released"):
                    continue
                d_nm = haversine_nm(u["from"][0], u["from"][1], inc["lat"], inc["lon"])
                eta_s = max(8.0, u["eta_min"] * 60 / DISPATCH_SPEEDUP)
                self.dispatches[u["asset"]] = {"incident_id": iid, "kind": u["kind"], "role": u["role"], "from": u["from"],
                                               "to": [inc["lat"], inc["lon"]], "start": now, "eta_s": eta_s,
                                               "distance_nm": round(d_nm, 1), "arrived": False}
            incidents.set_status(iid, "assigned", user, "plan approved")
            store.audit(user, "dispatch", iid, {"units": [u["asset"] for u in p.get("units", [])],
                                                "alert_ships": [s["name"] for s in p.get("alert_ships", [])]})
        elif action == "hold":
            incidents.set_status(iid, "hold", user, "held by controller")
        elif action == "resolve":
            for d in self.dispatches.values():
                if d["incident_id"] == iid:
                    d["released"] = True
            incidents.set_status(iid, "closed", user, "resolved by controller")
        else:
            raise ValueError(action)
        alerts.hub.send_soon({"type": "dispatch", "dispatches": self.dispatch_view(), "regions": None})
        return incidents.get(iid)

    def dispatch_view(self) -> list[dict]:
        now, out = time.time(), []
        for name, d in self.dispatches.items():
            if d.get("released"):
                continue
            frac = min(1.0, (now - d["start"]) / d["eta_s"])
            lat = d["from"][0] + (d["to"][0] - d["from"][0]) * frac
            lon = d["from"][1] + (d["to"][1] - d["from"][1]) * frac
            out.append({"asset": name, "incident_id": d["incident_id"], "kind": d["kind"], "role": d["role"],
                        "lat": round(lat, 4), "lon": round(lon, 4), "progress": round(frac, 3),
                        "eta_s": max(0, round(d["eta_s"] - (now - d["start"]))), "arrived": frac >= 1.0})
        return out

    async def _search_tick(self, view: list[dict]) -> None:
        """Units on scene at a life-threatening incident search the next best box every few seconds."""
        from mdi.ops import search

        now = time.time()
        on_scene: dict[str, list[dict]] = {}
        for v in view:
            if v["arrived"]:
                on_scene.setdefault(v["incident_id"], []).append(v)
        for iid, units in on_scene.items():
            inc = incidents.get(iid)
            if not inc or (inc.get("plan") or {}).get("kind") != "rescue" or inc["status"] == "closed":
                continue
            if now - self.last_sweep.get(iid, 0) < SWEEP_EVERY_S:
                continue
            state = await asyncio.to_thread(search_state, iid)
            if state is None or state.get("found"):
                continue
            n = len(state["sweeps"])
            u = units[n % len(units)]
            state = await asyncio.to_thread(run_sweep, iid, u["kind"], u["asset"])
            self.last_sweep[iid] = now
            await self.emit({"type": "search", "incident_id": iid,
                             "search": search.public(state, [x["kind"] for x in units])})

    async def _move_units(self) -> None:
        while True:
            view = self.dispatch_view()
            try:
                await self._search_tick(view)
            except Exception:
                pass
            for v in view:
                d = self.dispatches[v["asset"]]
                if v["arrived"] and not d["arrived"]:
                    d["arrived"] = True
                    inc = incidents.get(v["incident_id"])
                    if inc and inc["status"] == "assigned":
                        incidents.set_status(v["incident_id"], "on_scene", "autopilot", f"{v['asset']} on scene")
                    alerts.raise_alert("INFO", f"on_scene:{v['asset']}", f"{v['asset']} is on scene", v["incident_id"],
                                       [inc["region"]] if inc else ["hq"])
            if view:
                await self.emit({"type": "dispatch", "dispatches": view})
            await asyncio.sleep(1.5)


SWEEP_EVERY_S = 5.0
PERSON_TYPES = {"man_overboard", "capsizing", "collision"}


def search_state(iid: str, create: bool = True) -> dict | None:
    """The incident's Bayesian search map, built on first use from the drift model."""
    from mdi.api import conditions
    from mdi.ops import search
    from mdi.response import engine

    inc = incidents.get(iid)
    if inc is None or inc["lat"] is None:
        return None
    if inc.get("search") or not create:
        return inc.get("search")
    types = set(((inc.get("report") or {}).get("fields", {}).get("incident_types") or {}).get("value") or [])
    target = "person" if types & PERSON_TYPES else "craft"
    unc = ((inc["report"]["fields"].get("position") or {}).get("value") or {}).get("uncertainty_nm", 0.5)
    hours = 2.0
    cond = conditions(round(inc["lat"], 2), round(inc["lon"], 2))
    pts = engine.drift_particles(inc["lat"], inc["lon"], hours, cond, "person_in_water" if target == "person" else None,
                                 unc, n=1500, seed=7)
    area = engine.search_area(pts)
    r90 = max(area["r90_nm"], (engine.calibrated_radius90(hours) or 0) + unc)
    seed = sum(map(ord, iid)) % 10_000
    state = search.create(pts, (area["lat"], area["lon"]), r90, target, seed=seed)
    set_field(iid, "search", state)
    return state


def set_field(iid: str, key: str, value) -> None:
    r = store.rows("SELECT data FROM incidents WHERE id=?", (iid,))
    if r:
        data = json.loads(r[0]["data"])
        data[key] = value
        store.execute("UPDATE incidents SET data=? WHERE id=?", (json.dumps(data), iid))


def run_sweep(iid: str, kind: str, unit: str) -> dict | None:
    from mdi.ops import search

    state = search_state(iid)
    if state is None or state.get("found"):
        return state
    rec = search.sweep(state, kind, unit)
    set_field(iid, "search", state)
    store.audit("autopilot", "search_sweep", iid, {k: rec[k] for k in ("unit", "kind", "pod", "found", "pos_after")})
    if rec.get("found"):
        inc = incidents.get(iid)
        f = state["found"]
        alerts.raise_alert("URGENT", "located", f"{unit} has located the casualty at {f['lat']:.3f}, {f['lon']:.3f}: recover survivors",
                           iid, [inc["region"]] if inc else ["hq"])
    return state


def set_plan(iid: str, plan: dict) -> None:
    r = store.rows("SELECT data FROM incidents WHERE id=?", (iid,))
    if r:
        data = json.loads(r[0]["data"])
        data["plan"] = plan
        store.execute("UPDATE incidents SET data=? WHERE id=?", (json.dumps(data), iid))


pilot = Autopilot()
