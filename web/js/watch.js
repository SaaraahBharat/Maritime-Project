/* Watch: the one screen a controller needs. Calls arrive, the system listens, understands
   and plans; the controller only presses Send, Hold or Resolved. */
"use strict";

const W = { map: null, cards: {}, byIncident: {}, audio: null, running: false, dispatches: [], ready: false, search: {} };
const KIND_LABEL = { helicopter: "Helicopter", boat: "Rescue boat", ship: "Patrol ship", vessel_of_opportunity: "Nearby ship" };

function mapStyle() {
  const dark = document.documentElement.dataset.theme === "dark";
  return { version: 8, sources: { land: { type: "geojson", data: "/data/land.geojson" } }, layers: [
    { id: "sea", type: "background", paint: { "background-color": dark ? "#0f1720" : "#e6edf1" } },
    { id: "land", type: "fill", source: "land", paint: { "fill-color": dark ? "#1b2733" : "#fbf8f1" } },
    { id: "coast", type: "line", source: "land", paint: { "line-color": dark ? "#2c3c4d" : "#d5ccb8", "line-width": 0.7 } },
  ] };
}

function fmtClock(s) { s = Math.max(0, Math.round(s)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; }

/* --- cards --- */
function card(callId) {
  if (W.cards[callId]) return W.cards[callId];
  const el = document.createElement("article");
  el.className = "wcard incoming";
  el.innerHTML = `<div class="wtop"><span class="wdot"></span><b class="wstate">Incoming call</b><span class="wclock mono">0:00</span><span class="wsev"></span></div>
    <p class="whead">Listening…</p><p class="wsub"></p><div class="wtx"></div><div class="wplan"></div><div class="wbtns"></div>`;
  $("#watch-cards").prepend(el);
  $("#watch-empty").hidden = true;
  const c = { el, callId, start: Date.now(), incident: null, report: null, plan: null, status: "incoming", lines: [] };
  c.timer = setInterval(() => { if (c.status === "incoming") el.querySelector(".wclock").textContent = fmtClock((Date.now() - c.start) / 1000); }, 500);
  W.cards[callId] = c;
  return c;
}

function renderCard(c) {
  const el = c.el, rep = c.report, f = rep?.fields || {};
  const sd = el.querySelector(".sar-wrap");
  if (sd) c.sarOpen = sd.open;
  const sev = rep?.severity;
  el.querySelector(".wsev").innerHTML = sev && sev !== "UNKNOWN" ? `<span class="pill ${sev}">${sev.toLowerCase()}</span>` : "";
  if (rep) {
    const vessel = f.vessel_name?.value || "Unknown vessel";
    const what = (f.incident_types?.value || []).map((t) => t.replaceAll("_", " ")).join(", ") || "distress";
    const pob = f.pob?.value;
    el.querySelector(".whead").textContent = `${vessel} · ${what}${pob ? ` · ${pob} people` : ""}`;
    el.querySelector(".wsub").textContent = f.position ? `${fmtPos(f.position.value)}${c.zone ? " · " + c.zone : ""}` : "Position not heard yet";
  }
  const LANG = LANG_NAME;
  el.querySelector(".wtx").innerHTML = c.lines.slice(-2).map((l) => l.native
    ? `<p><span>Caller · ${LANG[l.lang] || l.lang}</span>${esc(l.native)}</p><p class="tr"><span>English</span>${esc(l.text)}</p>`
    : `<p class="${l.partial ? "partial" : ""}"><span>${l.speaker === "CALLER" ? "Caller" : "MRCC"}</span>${esc(l.text)}</p>`).join("");
  const p = c.plan;
  const states = { incoming: "Incoming call", analysed: "Plan ready", assigned: "Help on the way", on_scene: "On scene", hold: "On hold", closed: "Resolved" };
  el.querySelector(".wstate").textContent = states[c.status] || c.status;
  el.className = `wcard ${c.status}`;
  if (p) {
    const units = (p.units || []).map((u) => {
      const d = W.dispatches.find((x) => x.asset === u.asset && x.incident_id === c.incident);
      const prog = d ? `<span class="bar"><i style="width:${Math.round(d.progress * 100)}%"></i></span><em>${d.arrived ? "on scene" : fmtClock(d.eta_s * 60) + " left"}</em>` : `<em>${u.eta_min} min</em>`;
      return `<li><span class="u">${esc(KIND_LABEL[u.kind] || u.kind)}<small>${esc(u.asset.replace(/^ICG \w+ /, "").replace(/[()]/g, ""))}</small></span>${prog}</li>`;
    }).join("");
    const ships = (p.alert_ships || []).length ? `<li class="ships"><span class="u">Alert nearby ships<small>${p.alert_ships.map((s) => esc(s.name)).join(", ")}</small></span><em>${p.alert_ships[0].eta_min} min</em></li>` : "";
    el.querySelector(".wplan").innerHTML = p.kind === "need_position" || p.kind === "cancelled"
      ? `<p class="wsay">${esc(p.advice)}</p>`
      : `<ul class="wunits">${units}${ships}</ul>${p.search ? `<p class="wmeta">Search ${p.search.r90_nm} nm around the drift point · drifted ${p.search.drift_nm} nm in 1 h</p>` : ""}${searchLine(c.search)}<p class="wsay"><span>Tell the caller</span>${esc(p.advice)}</p>${p.sar ? `<details class="sar-wrap"${c.sarOpen ? " open" : ""}><summary>Full SAR plan</summary>${sarHtml(p.sar)}</details>` : ""}`;
  }
  const b = el.querySelector(".wbtns");
  if (c.status === "incoming" && canEdit()) {
    b.innerHTML = `<button class="btn danger-ghost" data-endcall>End call</button>`;
    return;
  }
  if (!canEdit()) { b.innerHTML = c.incident ? `<button class="link" data-open="${esc(c.incident)}">details</button>` : ""; return; }
  if (!c.incident || c.status === "closed") { b.innerHTML = c.status === "closed" ? `<span class="muted">Closed</span>` : ""; return; }
  const canSend = p && (p.units || []).length && !["assigned", "on_scene"].includes(c.status);
  b.innerHTML = `${canSend ? `<button class="btn primary" data-act="send">Send</button>` : ""}
    ${c.status !== "hold" && c.status !== "on_scene" ? `<button class="btn" data-act="hold">Hold</button>` : ""}
    <button class="btn ghost" data-act="resolve">Resolved</button>
    <button class="link" data-open="${esc(c.incident)}">details</button>`;
}

function onAutocall(ev) {
  const e = ev.event, c = card(ev.call_id);
  if (e.type === "incoming") {
    c.start = Date.now();
    if (W.audio) W.audio.pause();
    W.audio = new Audio(ev.audio);
    W.audio.play().catch(() => {});
    if (!S.muted) chime();
  }
  if (e.type === "partial" || e.type === "final") {
    const last = c.lines[c.lines.length - 1];
    if (last && last.partial && last.speaker === e.speaker) c.lines.pop();
    c.lines.push({ speaker: e.speaker, text: e.text, native: e.native, lang: e.language, partial: e.type === "partial" });
  }
  if (e.type === "report") {
    c.report = e.report; c.incident = e.incident_id; c.zone = e.zone;
    W.byIncident[e.incident_id] = c;
    refreshIncidents();
  }
  if (e.type === "done") {
    c.status = c.plan ? "analysed" : "analysed";
    clearInterval(c.timer);
    c.el.querySelector(".wclock").textContent = fmtClock((Date.now() - c.start) / 1000);
  }
  if (e.type === "error") toast("Call could not be processed: " + e.message, "WARNING");
  if (e.type === "ended") {
    c.status = c.incident ? "analysed" : "closed"; clearInterval(c.timer);
    c.lines.push({ speaker: "MRCC", text: "Call ended by the operator." });
    if (W.audio) W.audio.pause();
  }
  renderCard(c);
}

function onPlan(ev) {
  const c = W.byIncident[ev.incident_id];
  if (!c) return;
  c.plan = ev.plan;
  renderCard(c);
}

function onIncidentStatus(ev) {
  const c = W.byIncident[ev.incident.id];
  if (c && ev.incident.status && c.status !== "incoming") { c.status = ev.incident.status === "open" ? "analysed" : ev.incident.status; renderCard(c); }
  refreshIncidents();
}

/* --- Bayesian search map --- */
function heatGeo() {
  const feats = [];
  Object.values(W.search).forEach((s) => s.cells.forEach(([lat, lon, w]) =>
    feats.push({ type: "Feature", geometry: { type: "Point", coordinates: [lon, lat] }, properties: { w } })));
  return { type: "FeatureCollection", features: feats };
}
function boxGeo() {
  const feats = [];
  Object.values(W.search).forEach((s) => {
    (s.sweeps || []).forEach((sw) => feats.push({ type: "Feature", geometry: { type: "Polygon", coordinates: [sw.polygon] }, properties: { kind: "swept" } }));
    if (s.next) feats.push({ type: "Feature", geometry: { type: "Polygon", coordinates: [s.next.polygon] }, properties: { kind: "next" } });
  });
  return { type: "FeatureCollection", features: feats };
}
function onSearch(ev) {
  W.search[ev.incident_id] = ev.search;
  W.map?.getSource("w-heat")?.setData(heatGeo());
  W.map?.getSource("w-boxes")?.setData(boxGeo());
  const c = W.byIncident[ev.incident_id];
  if (c) { c.search = ev.search; renderCard(c); }
  if (ev.search.found && !W.announced?.[ev.incident_id]) {
    (W.announced = W.announced || {})[ev.incident_id] = true;
    toast(`Casualty located by ${ev.search.found.unit} after ${ev.search.found.after_sweeps} search legs`, "URGENT", 8000);
  }
}
function searchLine(s) {
  if (!s) return "";
  const pos = Math.round(s.pos * 100);
  if (s.found) return `<p class="wsearch found"><span>Search</span>Located by ${esc(s.found.unit)} after ${s.found.after_sweeps} legs · probability of success reached ${pos}%</p>`;
  return `<p class="wsearch"><span>Search</span>${s.n_sweeps} legs flown · probability of success ${pos}%${s.next ? ` · next box gains ${Math.round(s.next.expected_gain * 100)}%` : ""}
    <i class="posbar"><b style="width:${pos}%"></b></i></p>`;
}

/* --- map --- */
function unitGeo() {
  return { type: "FeatureCollection", features: W.dispatches.map((d) => ({ type: "Feature", geometry: { type: "Point", coordinates: [d.lon, d.lat] },
    properties: { kind: d.kind, arrived: d.arrived } })) };
}
async function refreshIncidents() {
  if (!W.ready) return;
  try {
    const inc = await api("/api/incidents");
    W.map.getSource("w-inc").setData({ type: "FeatureCollection", features: inc.filter((i) => i.lat != null).map((i) => ({ type: "Feature",
      geometry: { type: "Point", coordinates: [i.lon, i.lat] }, properties: { id: i.id, color: sevColor(SEV_BY_LEVEL[i.severity] || "UNKNOWN") } })) });
  } catch { /* transient */ }
}
function addWatchLayers() {
  const m = W.map;
  if (m.getSource("w-inc")) return;
  m.addSource("w-zones", { type: "geojson", data: R.zones || "/api/zones" });
  m.addLayer({ id: "w-zones", type: "line", source: "w-zones", filter: ["==", "$type", "Polygon"], paint: { "line-color": "#9aa7b3", "line-width": 0.6, "line-dasharray": [3, 3] } });
  m.addSource("w-inc", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
  m.addLayer({ id: "w-inc-halo", type: "circle", source: "w-inc", paint: { "circle-radius": 16, "circle-color": ["get", "color"], "circle-opacity": 0.18 } });
  m.addLayer({ id: "w-inc", type: "circle", source: "w-inc", paint: { "circle-radius": 7, "circle-color": ["get", "color"], "circle-stroke-color": "#fff", "circle-stroke-width": 2 } });
  m.addSource("w-heat", { type: "geojson", data: heatGeo() });
  m.addLayer({ id: "w-heat", type: "heatmap", source: "w-heat", maxzoom: 13, paint: {
    "heatmap-weight": ["get", "w"], "heatmap-intensity": ["interpolate", ["linear"], ["zoom"], 4, 0.6, 10, 1.4],
    "heatmap-radius": ["interpolate", ["exponential", 2], ["zoom"], 4, 4, 8, 14, 11, 60],
    "heatmap-opacity": 0.75,
    "heatmap-color": ["interpolate", ["linear"], ["heatmap-density"], 0, "rgba(42,163,181,0)", 0.25, "rgba(42,163,181,0.45)",
      0.5, "rgba(43,90,140,0.6)", 0.75, "rgba(232,135,58,0.75)", 1, "rgba(210,70,63,0.9)"] } });
  m.addSource("w-boxes", { type: "geojson", data: boxGeo() });
  m.addLayer({ id: "w-swept", type: "fill", source: "w-boxes", filter: ["==", ["get", "kind"], "swept"],
    paint: { "fill-color": "#2aa3b5", "fill-opacity": 0.08 } });
  m.addLayer({ id: "w-swept-line", type: "line", source: "w-boxes", filter: ["==", ["get", "kind"], "swept"],
    paint: { "line-color": "#2aa3b5", "line-width": 0.8, "line-opacity": 0.6 } });
  m.addLayer({ id: "w-next", type: "line", source: "w-boxes", filter: ["==", ["get", "kind"], "next"],
    paint: { "line-color": "#d2463f", "line-width": 1.6, "line-dasharray": [2, 2] } });
  m.addSource("w-units", { type: "geojson", data: unitGeo() });
  m.addLayer({ id: "w-units", type: "circle", source: "w-units", paint: { "circle-radius": 5.5, "circle-color": cssVar("--accent"),
    "circle-stroke-color": "#fff", "circle-stroke-width": 1.5 } });
  W.ready = true;
  refreshIncidents();
}

async function toggleWatch() {
  try {
    const st = W.running ? await api("/api/autopilot/stop", { method: "POST" }) : await api("/api/autopilot/start", { method: "POST", body: { interval_s: 15 } });
    setWatchStatus(st);
  } catch (x) { toast(x.message, "WARNING"); }
}
function setWatchStatus(st) {
  W.running = st.running;
  $("#watch-toggle").textContent = st.running ? "Pause" : "Start live watch";
  $("#watch-toggle").classList.toggle("primary", !st.running);
  $("#watch-status").textContent = st.running ? (st.current_call ? "Call in progress" : `Waiting for the next call · ${st.queue} queued`) : (st.handled ? `Paused · ${st.handled} calls handled` : "Press start to receive calls");
}

VIEWS.watch = {
  init() {
    W.map = new maplibregl.Map({ container: "watch-map", style: mapStyle(), center: [79.5, 14], zoom: 4.4, attributionControl: false });
    W.map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
    W.map.on("load", addWatchLayers);
    W.map.on("click", "w-inc", (e) => show("incidents", { id: e.features[0].properties.id }));
    $("#watch-toggle").onclick = toggleWatch;
    $("#watch-reset").onclick = async () => {
      if (!confirm("Clear all incidents and alerts for a fresh demo?")) return;
      await api("/api/demo/reset", { method: "POST" });
      Object.values(W.cards).forEach((c) => { clearInterval(c.timer); c.el.remove(); });
      W.cards = {}; W.byIncident = {}; W.dispatches = []; W.search = {}; W.announced = {};
      W.map?.getSource("w-heat")?.setData(heatGeo()); W.map?.getSource("w-boxes")?.setData(boxGeo());
      $("#watch-empty").hidden = false; refreshIncidents(); refreshAlerts();
      setWatchStatus(await api("/api/autopilot"));
    };
    $("#watch-cards").addEventListener("click", async (e) => {
      if (e.target.closest("[data-endcall]")) {
        try { await api("/api/autopilot/end-call", { method: "POST", body: {} }); toast("Call ended"); } catch (x) { toast(x.message, "WARNING"); }
        return;
      }
      const b = e.target.closest("[data-act]");
      if (!b) return;
      const c = Object.values(W.cards).find((x) => x.el.contains(b));
      b.disabled = true;
      try {
        const inc = await api(`/api/incidents/${c.incident}/decision`, { method: "POST", body: { action: b.dataset.act } });
        c.status = inc.status === "open" ? "analysed" : inc.status;
        if (b.dataset.act === "send") toast(`Dispatched: ${c.plan.units.length} units to ${c.report.fields.vessel_name?.value || "the casualty"}`);
        renderCard(c); refreshIncidents(); refreshAlerts();
      } catch (x) { toast(x.message, "WARNING"); b.disabled = false; }
    });
    on("autocall", onAutocall);
    on("plan", onPlan);
    on("search", onSearch);
    on("incident", onIncidentStatus);
    on("autopilot", (ev) => setWatchStatus(ev.status));
    on("reset", () => {
      Object.values(W.cards).forEach((c) => { clearInterval(c.timer); c.el.remove(); });
      W.cards = {}; W.byIncident = {}; W.dispatches = [];
      $("#watch-empty").hidden = false; refreshIncidents();
    });
    on("dispatch", (ev) => {
      W.dispatches = ev.dispatches;
      W.map?.getSource("w-units")?.setData(unitGeo());
      Object.values(W.cards).forEach((c) => c.plan && ["assigned", "on_scene"].includes(c.status) && renderCard(c));
    });
    on("theme", () => { W.ready = false; W.map.setStyle(mapStyle(), { diff: false }); W.map.once("styledata", addWatchLayers); });
    api("/api/autopilot").then(setWatchStatus).catch(() => {});
    restoreCards();
  },
  show() { setTimeout(() => W.map?.resize(), 0); refreshIncidents(); },
};

/* --- full SAR action plan (IAMSAR-style), shared with the incident page --- */
function sarHtml(sar) {
  if (!sar) return "";
  const li = (xs) => xs.map((x) => `<li>${esc(x)}</li>`).join("");
  const d = sar.datum;
  return `<div class="sar">
    <div class="sar-row"><span>Phase</span><b>${esc(sar.phase)}</b></div>
    <div class="sar-row"><span>SMC</span><b>${esc(sar.smc)}</b></div>
    <div class="sar-row"><span>On-scene coord.</span><b>${esc(sar.osc)}</b></div>
    <div class="sar-row"><span>Datum</span><b>${fmtPos(d)} · search radius ${d.search_radius_nm ?? "–"} nm · drift ${d.drift_nm} nm</b></div>
    <h4>Unit tasking</h4>
    <ol class="sar-tasks">${sar.taskings.map((t) => `<li><b>${esc(t.unit)}</b> <small>${esc(t.role)} · ETA ${t.eta_min} min</small><br>${esc(t.task)}</li>`).join("")}</ol>
    <h4>Communications</h4><ul>${li(sar.comms)}</ul>
    <h4>Notify</h4><ul>${li(sar.notify)}</ul>
    ${sar.medical ? `<h4>Medical</h4><p>${esc(sar.medical)}</p>` : ""}
    ${sar.constraints?.length ? `<h4>Constraints</h4><ul>${li(sar.constraints)}</ul>` : ""}
    <h4>Reporting</h4><p>${esc(sar.sitrep)}</p>
    <h4>End of operation</h4><p>${esc(sar.termination)}</p>
  </div>`;
}

/* Rebuild the board after a reload: one card per open incident, newest on top. */
async function restoreCards() {
  try {
    const list = (await api("/api/incidents")).sort((a, b) => a.updated - b.updated);
    for (const i of list) {
      if (W.byIncident[i.id]) continue;
      const d = await api(`/api/incidents/${i.id}`);
      const c = card("inc:" + i.id);
      clearInterval(c.timer);
      c.incident = i.id; c.report = d.report; c.plan = d.plan || null; c.zone = d.zone;
      c.status = d.status === "open" ? "analysed" : d.status;
      c.lines = (d.transcript || "").split(/\r?\n/).filter((l) => /^(CALLER|MRCC):/.test(l)).slice(-2)
        .map((l) => ({ speaker: l.split(":")[0], text: l.slice(l.indexOf(":") + 1).trim() }));
      c.el.querySelector(".wclock").textContent = "";
      W.byIncident[i.id] = c;
      if (d.search) { try { onSearch({ incident_id: i.id, search: await api(`/api/incidents/${i.id}/search`) }); } catch { /* no position */ } }
      renderCard(c);
    }
    const st = await api("/api/autopilot");
    W.dispatches = st.dispatches || [];
    W.map?.getSource("w-units")?.setData(unitGeo());
  } catch { /* offline */ }
}
