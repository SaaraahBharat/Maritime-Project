/* Watch: the one screen a controller needs.
   Chart in the middle (calls, ships, our units, search), the case board on the right
   (Incoming · Needs your decision · Help on the way · On scene), a focus card over the
   chart for the selected call or ship, and a timeline along the bottom.
   The system listens, understands and plans; the controller presses Send, Hold or Resolved. */
"use strict";

const W = { map: null, cards: {}, byIncident: {}, audio: null, running: false, dispatches: [], ready: false, search: {},
  focus: null, autoFocus: true, vessels: [], layers: { calls: true, ships: true, units: true, search: true },
  transfers: [], incRows: {}, events: [], announced: {}, moveOpts: {}, moveSel: {}, moveLoading: {} };
const KIND_LABEL = { helicopter: "Helicopter", boat: "Rescue boat", ship: "Patrol ship", vessel_of_opportunity: "Nearby ship" };
const VERB = { capsizing: "is capsizing", sinking: "is sinking", flooding: "is taking on water", fire: "has a fire on board",
  explosion: "has had an explosion", engine_failure: "has lost its engine", man_overboard: "has a person overboard",
  medical: "has a medical emergency", collision: "has been in a collision", grounding: "has run aground", piracy: "reports an attack",
  abandon_ship: "is abandoning ship", missing: "is overdue", pollution: "reports pollution" };
const COLUMNS = [
  ["incoming", "Incoming", (c) => c.status === "incoming"],
  ["decide", "Needs your decision", (c) => ["analysed", "hold"].includes(c.status)],
  ["way", "Help on the way", (c) => c.status === "assigned"],
  ["scene", "On scene", (c) => c.status === "on_scene"],
];

function mapStyle() {
  const dark = document.documentElement.dataset.theme === "dark";
  return { version: 8, sources: { land: { type: "geojson", data: "/data/land.geojson" } }, layers: [
    { id: "sea", type: "background", paint: { "background-color": dark ? "#0f1720" : "#e6edf1" } },
    { id: "land", type: "fill", source: "land", paint: { "fill-color": dark ? "#1b2733" : "#fbf8f1" } },
    { id: "coast", type: "line", source: "land", paint: { "line-color": dark ? "#2c3c4d" : "#d5ccb8", "line-width": 0.7 } },
  ] };
}

function fmtClock(s) { s = Math.max(0, Math.round(s)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; }
const hhmm = (t) => new Date(t).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
const myRegion = () => S.user?.region;
const FOCUS_PAD = () => (W.map && W.map.getContainer().clientWidth > 700 ? 460 : 0);  // keep the point clear of the focus card

/* --- case model -------------------------------------------------------------------- */
function card(callId) {
  if (W.cards[callId]) return W.cards[callId];
  const c = { callId, start: Date.now(), incident: null, report: null, plan: null, status: "incoming", lines: [] };
  c.timer = setInterval(() => { if (c.status === "incoming") paintClocks(); }, 1000);
  W.cards[callId] = c;
  return c;
}
function facts(c) {
  const f = c.report?.fields || {};
  const vessel = f.vessel_name?.value || "Unknown vessel";
  const types = f.incident_types?.value || [];
  const pob = f.pob?.value;
  return { vessel, types, pob, what: types.map((t) => t.replaceAll("_", " ")).join(", ") || (c.report ? "distress" : "listening…"),
    pos: f.position?.value, sev: c.report?.severity && c.report.severity !== "UNKNOWN" ? c.report.severity : null };
}
function sentence(c) {
  const x = facts(c);
  if (!c.report) return "Incoming call. Listening…";
  const verbs = x.types.map((t) => VERB[t] || `reports ${t.replaceAll("_", " ")}`).slice(0, 2);
  return `${x.vessel} ${verbs.length ? verbs.join(" and ") : "is in distress"}${x.pob ? ` with ${x.pob} ${x.pob === 1 ? "person" : "people"} on board` : ""}.`;
}
function transferFor(iid) { return W.transfers.find((t) => t.incident_id === iid); }
function addEvent(text, c, sev) {
  W.events.push({ t: Date.now(), text, callId: c?.callId, sev });
  if (W.events.length > 60) W.events.shift();
  renderTimeline();
}

/* --- board (right column) ------------------------------------------------------------ */
function tile(c) {
  const x = facts(c);
  const d = W.dispatches.filter((u) => u.incident_id === c.incident && !u.arrived);
  const meta = c.status === "incoming" ? `<span class="tclock mono" data-clock="${esc(c.callId)}">${fmtClock((Date.now() - c.start) / 1000)}</span>`
    : c.status === "assigned" && d.length ? `<span class="mono">${fmtClock(Math.min(...d.map((u) => u.eta_s)) * 60)}</span>`
    : c.status === "hold" ? `<span>on hold</span>` : "";
  const tr = c.incident && transferFor(c.incident) ? `<em class="ttag">handover</em>` : "";
  return `<button class="tile ${c.status} ${W.focus?.callId === c.callId ? "on" : ""}" data-focus="${esc(c.callId)}">
    <i class="sdot" style="background:${sevColor(x.sev || "UNKNOWN")}"></i>
    <span class="tmain"><b>${esc(c.report ? x.vessel : "New call")}</b><small>${esc(x.what)}${x.pob ? ` · ${x.pob} POB` : ""}</small></span>
    <span class="tmeta">${tr}${meta}</span></button>`;
}
function renderBoard() {
  const all = Object.values(W.cards).sort((a, b) => (SEV[facts(b).sev] || 0) - (SEV[facts(a).sev] || 0) || b.start - a.start);
  $("#board-cols").innerHTML = COLUMNS.map(([k, label, pick]) => {
    const cs = all.filter(pick);
    return `<section class="bcol ${k}"><h3>${label}<i>${cs.length || ""}</i></h3>${cs.map(tile).join("") || `<p class="bempty">${k === "incoming" ? (W.running ? "Waiting for the next call" : "Start the watch to receive calls") : "None"}</p>`}</section>`;
  }).join("");
  const closed = all.filter((c) => c.status === "closed").length;
  $("#board-closed").textContent = closed ? `${closed} resolved` : "";
  const incoming = W.transfers.filter((t) => t.to_region === myRegion() || myRegion() === "hq");
  $("#board-transfers").innerHTML = incoming.length ? `<h3>Handovers for you</h3>` + incoming.map((t) => `
    <button class="tile transfer" data-transfer-focus="${esc(t.incident_id)}"><i class="sdot" style="background:${sevColor(SEV_BY_LEVEL[t.severity] || "UNKNOWN")}"></i>
      <span class="tmain"><b>${esc(t.vessel || "Casualty")}</b><small>from ${esc(t.from_name)}</small></span><span class="tmeta"><em class="ttag">review</em></span></button>`).join("") : "";
  renderPills(all);
}
function paintClocks() {
  $$("[data-clock]").forEach((el) => { const c = W.cards[el.dataset.clock]; if (c) el.textContent = fmtClock((Date.now() - c.start) / 1000); });
  const c = W.focus?.callId && W.cards[W.focus.callId];
  if (c && c.status === "incoming") { const el = $("#focus-clock"); if (el) el.textContent = fmtClock((Date.now() - c.start) / 1000); }
}
function renderPills(all) {
  const open = all.filter((c) => c.status !== "closed");
  const crit = open.filter((c) => facts(c).sev === "CRITICAL").length;
  const out = W.dispatches.filter((d) => !d.arrived).length;
  const scene = W.dispatches.filter((d) => d.arrived).length;
  $("#top-pills").innerHTML = `<span class="tpill"><b>${open.length}</b> open</span>
    ${crit ? `<span class="tpill crit"><b>${crit}</b> critical</span>` : ""}
    <span class="tpill"><b>${out}</b> units under way</span><span class="tpill"><b>${scene}</b> on scene</span>
    ${W.transfers.length ? `<span class="tpill warn"><b>${W.transfers.length}</b> region handover${W.transfers.length > 1 ? "s" : ""}</span>` : ""}`;
}

/* --- focus card (over the chart) ------------------------------------------------------ */
function setFocus(f, auto = false) {
  W.focus = f; W.autoFocus = auto || !f;
  if (!f || f.mmsi === undefined) W.map?.getSource("w-track")?.setData({ type: "FeatureCollection", features: [] });
  if (!f) W.map?.easeTo({ padding: { left: 0 }, duration: 300 });
  renderFocus(); renderBoard();
  const c = f?.callId && W.cards[f.callId];
  const p = c && facts(c).pos;
  if (p && !auto) W.map?.easeTo({ center: [p.lon, p.lat], zoom: Math.max(W.map.getZoom(), 6), duration: 600, padding: { left: FOCUS_PAD() } });
}
function renderFocus() {
  const el = $("#watch-focus");
  const f = W.focus;
  if (!f) { el.hidden = true; return; }
  el.hidden = false;
  if (f.ship) { el.innerHTML = f.ship; return; }
  const c = W.cards[f.callId];
  if (!c) { el.hidden = true; return; }
  const sd = el.querySelector(".sar-wrap"), ws = el.querySelector(".fsaid");
  if (sd && el.dataset.call === c.callId) c.sarOpen = sd.open;
  if (ws && el.dataset.call === c.callId) c.saidOpen = ws.open;
  el.dataset.call = c.callId;
  const x = facts(c), p = c.plan;
  const states = { incoming: "Call in progress", analysed: "Plan ready: your decision", assigned: "Help on the way", on_scene: "On scene", hold: "On hold", closed: "Resolved" };
  const owner = c.incident && W.incRows[c.incident]?.region;
  const lines = c.lines.slice(-3).map((l) => l.native
    ? `<p><span>Caller · ${LANG_NAME[l.lang] || l.lang}</span>${esc(l.native)}</p><p class="tr"><span>English</span>${esc(l.text)}</p>`
    : `<p class="${l.partial ? "partial" : ""}"><span>${l.speaker === "CALLER" ? "Caller" : "MRCC"}</span>${esc(l.text)}</p>`).join("");
  let plan = "";
  if (p && (p.kind === "need_position" || p.kind === "cancelled")) plan = `<p class="fsay"><span>Say to the caller</span>${esc(p.advice)}</p>`;
  else if (p) {
    const units = (p.units || []).map((u) => {
      const d = W.dispatches.find((y) => y.asset === u.asset && y.incident_id === c.incident);
      const prog = d ? `<span class="bar"><i style="width:${Math.round(d.progress * 100)}%"></i></span><em>${d.arrived ? "on scene" : fmtClock(d.eta_s * 60) + " left"}</em>` : `<em>${u.eta_min} min away</em>`;
      return `<li><span class="u">${esc(KIND_LABEL[u.kind] || u.kind)}<small>${esc(u.asset.replace(/^ICG \w+ /, "").replace(/[()]/g, ""))}</small></span>${prog}</li>`;
    }).join("");
    const ships = (p.alert_ships || []).length ? `<li class="ships"><span class="u">Alert nearby ships<small>${p.alert_ships.map((s) => esc(s.name)).join(", ")}</small></span><em>${p.alert_ships[0].eta_min} min</em></li>` : "";
    plan = `<h4>What we send</h4><ul class="wunits">${units}${ships}</ul>${searchLine(c.search)}
      <p class="fsay"><span>Say to the caller</span>${esc(p.advice)}</p>
      ${p.sar ? `<details class="sar-wrap"${c.sarOpen ? " open" : ""}><summary>Why this plan · full SAR plan</summary>${p.search ? `<p class="wmeta">Search ${p.search.r90_nm} nm around the drift point · drifted ${p.search.drift_nm} nm in 1 h</p>` : ""}${sarHtml(p.sar)}</details>` : ""}`;
  }
  el.innerHTML = `
    <div class="fhead"><span class="fstate ${c.status}">${states[c.status] || c.status}</span>${x.sev ? `<span class="pill ${x.sev}">${x.sev.toLowerCase()}</span>` : ""}
      ${c.status === "incoming" ? `<span id="focus-clock" class="mono muted">${fmtClock((Date.now() - c.start) / 1000)}</span>` : ""}
      <button class="drawer-x" data-unfocus aria-label="Close">×</button></div>
    <p class="fsentence">${esc(sentence(c))}</p>
    <p class="fsub">${x.pos ? fmtPos(x.pos) : "Position not heard yet"}${c.zone ? ` · ${esc(c.zone)}` : ""}${owner ? ` · ${esc(REGION_NAME[owner]?.split(" · ")[0] || owner)}` : ""}</p>
    ${transferBox(c, owner)}
    ${c.status === "incoming"
      ? `<div class="ftx">${lines}</div>${plan}<div class="fbtns">${buttons(c, p)}</div>`
      : `<div class="fbtns">${buttons(c, p)}</div>${plan}${lines ? `<details class="fsaid"${c.saidOpen ? " open" : ""}><summary>What was said</summary><div class="ftx">${lines}</div></details>` : ""}`}`;
}
function buttons(c, p) {
  if (!canEdit()) return c.incident ? `<button class="link" data-open="${esc(c.incident)}">Full details</button>` : "";
  if (c.status === "incoming") return `<button class="btn danger-ghost" data-endcall>End call</button>`;
  if (!c.incident || c.status === "closed") return c.status === "closed" ? `<span class="muted">Resolved</span>` : "";
  const canSend = p && (p.units || []).length && !["assigned", "on_scene"].includes(c.status);
  return `${canSend ? `<button class="btn primary" data-act="send">Send help</button>` : ""}
    ${c.status !== "hold" && c.status !== "on_scene" ? `<button class="btn" data-act="hold">Hold</button>` : ""}
    <button class="btn ghost" data-act="resolve">Resolved</button>
    <button class="link" data-open="${esc(c.incident)}">Full details</button>`;
}
function transferBox(c, owner) {
  if (!c.incident) return "";
  const t = transferFor(c.incident);
  if (t) {
    const mine = myRegion() === t.to_region || myRegion() === "hq";
    return `<div class="ftransfer"><b>${mine ? `${esc(t.from_name)} asks you to take over this case` : `Handing over to ${esc(t.to_name)}`}</b>
      <p>${esc(t.reason)}</p>
      ${mine && canEdit() ? `<div class="fbtns"><button class="btn primary" data-transfer="${t.id}" data-decision="accept">Take over the case</button><button class="btn ghost" data-transfer="${t.id}" data-decision="decline">Decline</button></div>`
        : `<p class="muted">Waiting for ${esc(t.to_name)} to accept. You stay responsible until they do, and keep seeing the case afterwards.</p>`}</div>`;
  }
  if (!canEdit() || !owner || (owner !== myRegion() && myRegion() !== "hq") || c.status === "closed") return "";
  const opts = W.moveOpts[c.incident];
  if (!opts || Date.now() - opts.t > 60000) loadMoveOptions(c.incident);
  if (!opts) return `<div class="fmove"><h4>Hand this case to another MRCC</h4><p class="muted">Finding the nearest MRCCs…</p></div>`;
  const sel = W.moveSel[c.incident] || opts.list[0]?.region;
  const row = (o) => `<label class="fmove-opt${o.region === sel ? " on" : ""}"><input type="radio" name="move-to" value="${o.region}"${o.region === sel ? " checked" : ""}>
      <span><b>${esc(o.name)}</b>${o.nearby ? ` <em class="near">nearby</em>` : ""}
      <small>${o.distance_nm != null ? (o.distance_nm === 0 ? "casualty is inside " : `${o.distance_nm} nm to `) + esc(o.zone) + ` (${esc(o.centre)})` : "no position yet"}${o.drift_share ? ` · ${Math.round(o.drift_share * 100)}% of the 6 h drift goes there` : ""}</small></span></label>`;
  const near = opts.list.filter((o) => o.nearby), far = opts.list.filter((o) => !o.nearby);
  return `<div class="fmove"><h4>Hand this case to another MRCC</h4>
    ${near.length ? near.map(row).join("") : `<p class="muted">No other MRCC within 150 nm of the casualty.</p>`}
    ${far.length ? `<details class="fmove-far"><summary>Other MRCCs (${far.length})</summary>${far.map(row).join("")}</details>` : ""}
    <div class="fmove-row"><button class="btn sm" data-move>Propose handover</button></div></div>`;
}
async function loadMoveOptions(iid) {
  if (W.moveLoading[iid]) return;
  W.moveLoading[iid] = true;
  try { W.moveOpts[iid] = { t: Date.now(), list: await api(`/api/incidents/${iid}/transfer_options`) }; }
  catch { W.moveOpts[iid] = { t: Date.now(), list: [] }; }
  W.moveLoading[iid] = false;
  if (W.focus?.callId && W.cards[W.focus.callId]?.incident === iid) renderFocus();
}

/* --- timeline (bottom) -------------------------------------------------------------- */
function renderTimeline() {
  const el = $("#watch-timeline");
  el.innerHTML = W.events.length ? W.events.slice(-30).map((e) => `<button class="tev" ${e.callId ? `data-focus="${esc(e.callId)}"` : ""}>
      <i style="background:${e.sev ? sevColor(e.sev) : "var(--accent)"}"></i><small>${hhmm(e.t)}</small>${esc(typeof e.text === "function" ? (W.cards[e.callId] ? e.text(W.cards[e.callId]) : "") : e.text)}</button>`).join("")
    : `<span class="muted">The timeline fills as calls come in.</span>`;
  el.scrollLeft = el.scrollWidth;
}

/* --- events from the autopilot -------------------------------------------------------- */
function redraw(c) { renderBoard(); if (W.focus?.callId === c.callId) renderFocus(); if (c.report) renderTimeline(); }

function onAutocall(ev) {
  const e = ev.event, c = card(ev.call_id);
  if (e.type === "incoming") {
    c.start = Date.now();
    if (W.audio) W.audio.pause();
    W.audio = new Audio(ev.audio);
    W.audio.play().catch(() => {});
    if (!S.muted) chime();
    addEvent("Call received", c);
    if (W.autoFocus || !W.focus) setFocus({ callId: c.callId }, true);
  }
  if (e.type === "partial" || e.type === "final") {
    const last = c.lines[c.lines.length - 1];
    if (last && last.partial && last.speaker === e.speaker) c.lines.pop();
    c.lines.push({ speaker: e.speaker, text: e.text, native: e.native, lang: e.language, partial: e.type === "partial" });
  }
  if (e.type === "report") {
    const first = !c.report;
    c.report = e.report; c.incident = e.incident_id; c.zone = e.zone;
    W.byIncident[e.incident_id] = c;
    if (first) addEvent((k) => `${facts(k).vessel}: ${facts(k).what}`, c, facts(c).sev);  // name settles as the call goes on
    const p = facts(c).pos;
    if (first && p && W.focus?.callId === c.callId) W.map?.easeTo({ center: [p.lon, p.lat], zoom: 6, duration: 900, padding: { left: FOCUS_PAD() } });
    refreshIncidents();
  }
  if (e.type === "done") { c.status = "analysed"; clearInterval(c.timer); }
  if (e.type === "error") toast("Call could not be processed: " + e.message, "WARNING");
  if (e.type === "ended") {
    c.status = c.incident ? "analysed" : "closed"; clearInterval(c.timer);
    c.lines.push({ speaker: "MRCC", text: "Call ended by the operator." });
    if (W.audio) W.audio.pause();
    addEvent("Call ended by the operator", c);
  }
  redraw(c);
}
function onPlan(ev) {
  const c = W.byIncident[ev.incident_id];
  if (!c) return;
  const first = !c.plan;
  c.plan = ev.plan;
  if (first && ev.plan?.units?.length) addEvent((k) => `Plan ready for ${facts(k).vessel}: ${ev.plan.units.length} units`, c, facts(c).sev);
  redraw(c);
}
function onIncidentStatus(ev) {
  const c = W.byIncident[ev.incident.id];
  if (c && ev.incident.status && c.status !== "incoming") { c.status = ev.incident.status === "open" ? "analysed" : ev.incident.status; redraw(c); }
  refreshIncidents();
}
async function onTransfer(ev) {
  await refreshTransfers();
  refreshIncidents();
  const c = W.byIncident[ev.incident_id];
  const name = c ? facts(c).vessel : "A case";
  const to = REGION_NAME[ev.regions?.[1]]?.split(" · ")[0] || "another MRCC";
  if (ev.status === "accepted") { toast(`${name} handed over to ${to}`, "INFO"); addEvent(`${name} handed over to ${to}`, c); }
  else if (ev.status === "declined") { toast(`Handover of ${name} declined`, "WARNING"); addEvent(`Handover of ${name} declined`, c); }
  else { addEvent(`${name}: handover to ${to} proposed`, c, "HIGH"); }
}
async function refreshTransfers() {
  try { W.transfers = await api("/api/transfers"); } catch { W.transfers = []; }
  renderBoard(); renderFocus();
}

/* --- Bayesian search on the chart ----------------------------------------------------- */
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
  if (c) { c.search = ev.search; if (W.focus?.callId === c.callId) renderFocus(); }
  if (ev.search.found && !W.announced[ev.incident_id]) {
    W.announced[ev.incident_id] = true;
    toast(`Casualty located by ${ev.search.found.unit} after ${ev.search.found.after_sweeps} search legs`, "URGENT", 8000);
    addEvent(`Casualty located by ${ev.search.found.unit}`, c, "LOW");
  }
}
function searchLine(s) {
  if (!s) return "";
  const pos = Math.round(s.pos * 100);
  if (s.found) return `<p class="wsearch found"><span>Search</span>Located by ${esc(s.found.unit)} after ${s.found.after_sweeps} legs · probability of success reached ${pos}%</p>`;
  return `<p class="wsearch"><span>Search</span>${s.n_sweeps} legs flown · probability of success ${pos}%${s.next ? ` · next box gains ${Math.round(s.next.expected_gain * 100)}%` : ""}
    <i class="posbar"><b style="width:${pos}%"></b></i></p>`;
}

/* --- chart layers --------------------------------------------------------------------- */
function unitGeo() {
  return { type: "FeatureCollection", features: W.dispatches.map((d) => ({ type: "Feature", geometry: { type: "Point", coordinates: [d.lon, d.lat] },
    properties: { kind: d.kind, arrived: d.arrived } })) };
}
function shipGeo() {
  return { type: "FeatureCollection", features: W.vessels.map((v) => ({ type: "Feature", geometry: { type: "Point", coordinates: [v.lon, v.lat] },
    properties: { mmsi: v.mmsi, cog: v.cog, dark: v.dark, color: VCOLOR[v.type] || VCOLOR.unknown } })) };
}
async function refreshIncidents() {
  if (!W.ready) return;
  try {
    const inc = await api("/api/incidents");
    W.incRows = Object.fromEntries(inc.map((i) => [i.id, i]));
    W.map.getSource("w-inc").setData({ type: "FeatureCollection", features: inc.filter((i) => i.lat != null).map((i) => ({ type: "Feature",
      geometry: { type: "Point", coordinates: [i.lon, i.lat] }, properties: { id: i.id, color: sevColor(SEV_BY_LEVEL[i.severity] || "UNKNOWN") } })) });
    if (W.focus?.callId) renderFocus();
  } catch { /* transient */ }
}
async function refreshShips() {
  if (!W.ready || !W.layers.ships) return;
  try { W.vessels = (await api("/api/vessels")).vessels; W.map.getSource("w-ships").setData(shipGeo()); } catch { /* transient */ }
}
const LAYER_IDS = { calls: ["w-inc-halo", "w-inc"], ships: ["w-ship", "w-ship-dark", "w-track"], units: ["w-units"], search: ["w-heat", "w-swept", "w-swept-line", "w-next"] };
function applyLayers() {
  Object.entries(LAYER_IDS).forEach(([k, ids]) => ids.forEach((id) => W.map.getLayer(id) && W.map.setLayoutProperty(id, "visibility", W.layers[k] ? "visible" : "none")));
  $("#watch-chips").innerHTML = [["calls", "Calls"], ["ships", "Ships"], ["units", "Our units"], ["search", "Search"]]
    .map(([k, l]) => `<button class="chip ${W.layers[k] ? "on" : ""}" data-layer="${k}">${l}</button>`).join("");
}
function addWatchLayers() {
  const m = W.map, dark = document.documentElement.dataset.theme === "dark";
  if (m.getSource("w-inc")) return;
  if (!m.hasImage("ship")) m.addImage("ship", shipIcon(), { sdf: true });
  m.addSource("w-zones", { type: "geojson", data: R.zones || "/api/zones" });
  m.addLayer({ id: "w-zones", type: "line", source: "w-zones", filter: ["==", "$type", "Polygon"], paint: { "line-color": dark ? "#5b6b7d" : "#9aa7b3", "line-width": 0.6, "line-dasharray": [3, 3] } });
  m.addSource("w-heat", { type: "geojson", data: heatGeo() });
  m.addLayer({ id: "w-heat", type: "heatmap", source: "w-heat", maxzoom: 13, paint: {
    "heatmap-weight": ["get", "w"], "heatmap-intensity": ["interpolate", ["linear"], ["zoom"], 4, 0.6, 10, 1.4],
    "heatmap-radius": ["interpolate", ["exponential", 2], ["zoom"], 4, 4, 8, 14, 11, 60], "heatmap-opacity": 0.75,
    "heatmap-color": ["interpolate", ["linear"], ["heatmap-density"], 0, "rgba(42,163,181,0)", 0.25, "rgba(42,163,181,0.45)",
      0.5, "rgba(43,90,140,0.6)", 0.75, "rgba(232,135,58,0.75)", 1, "rgba(210,70,63,0.9)"] } });
  m.addSource("w-boxes", { type: "geojson", data: boxGeo() });
  m.addLayer({ id: "w-swept", type: "fill", source: "w-boxes", filter: ["==", ["get", "kind"], "swept"], paint: { "fill-color": "#2aa3b5", "fill-opacity": 0.08 } });
  m.addLayer({ id: "w-swept-line", type: "line", source: "w-boxes", filter: ["==", ["get", "kind"], "swept"], paint: { "line-color": "#2aa3b5", "line-width": 0.8, "line-opacity": 0.6 } });
  m.addLayer({ id: "w-next", type: "line", source: "w-boxes", filter: ["==", ["get", "kind"], "next"], paint: { "line-color": "#d2463f", "line-width": 1.6, "line-dasharray": [2, 2] } });
  m.addSource("w-track", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
  m.addLayer({ id: "w-track", type: "line", source: "w-track", paint: { "line-color": dark ? "#4cc3d3" : "#2aa3b5", "line-width": 1.6, "line-opacity": 0.7 } });
  m.addSource("w-ships", { type: "geojson", data: shipGeo() });
  m.addLayer({ id: "w-ship-dark", type: "circle", source: "w-ships", filter: ["==", ["get", "dark"], true],
    paint: { "circle-radius": 5, "circle-color": "transparent", "circle-stroke-color": "#8b8f96", "circle-stroke-width": 1.3 } });
  m.addLayer({ id: "w-ship", type: "symbol", source: "w-ships", filter: ["!=", ["get", "dark"], true],
    layout: { "icon-image": "ship", "icon-size": ["interpolate", ["linear"], ["zoom"], 4, 0.36, 9, 0.7], "icon-rotate": ["get", "cog"],
      "icon-rotation-alignment": "map", "icon-allow-overlap": true }, paint: { "icon-color": ["get", "color"], "icon-opacity": 0.75 } });
  m.addSource("w-units", { type: "geojson", data: unitGeo() });
  m.addLayer({ id: "w-units", type: "circle", source: "w-units", paint: { "circle-radius": 5.5, "circle-color": cssVar("--accent"), "circle-stroke-color": "#fff", "circle-stroke-width": 1.5 } });
  m.addSource("w-inc", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
  m.addLayer({ id: "w-inc-halo", type: "circle", source: "w-inc", paint: { "circle-radius": 16, "circle-color": ["get", "color"], "circle-opacity": 0.18 } });
  m.addLayer({ id: "w-inc", type: "circle", source: "w-inc", paint: { "circle-radius": 7, "circle-color": ["get", "color"], "circle-stroke-color": dark ? "#0d1218" : "#fff", "circle-stroke-width": 2 } });
  W.ready = true;
  applyLayers();
  refreshIncidents(); refreshShips();
}

async function openShip(mmsi) {
  const d = await api(`/api/vessels/${mmsi}/card`);
  W.map.getSource("w-track").setData({ type: "Feature", geometry: { type: "LineString", coordinates: d.track.map(([a, b]) => [b, a]) } });
  const dotc = d.dark ? "var(--unknown)" : d.status.startsWith("In distress") ? "var(--critical)" : "var(--low)";
  const n = d.nearest_incident;
  const nc = n && W.byIncident[n.incident_id];
  W.focus = { mmsi, ship: `
    <div class="fhead"><span class="fstate">Ship</span><button class="drawer-x" data-unfocus aria-label="Close">×</button></div>
    <p class="fsentence">${esc(d.name)}</p><p class="fsub">${esc(d.subtitle)}</p>
    <p class="ship-sentence">${esc(d.sentence)}</p>
    <div class="ship-rows">
      <div><span>Status</span><b><i class="status-dot" style="background:${dotc}"></i>${esc(d.status)}</b></div>
      <div><span>Last heard</span><b>${esc(d.last_heard)}</b></div>
      <div><span>Going to</span><b>${esc(d.going_to)}</b></div>
      <div><span>Area</span><b>${esc(d.area)}</b></div>
    </div>
    ${nc ? `<div class="fbtns"><button class="btn primary" data-focus="${esc(nc.callId)}">Go to ${esc(n.vessel)}</button></div>` : ""}
    <p class="ship-source">${esc(d.source)}</p>
    <details class="ship-tech"><summary>Technical details</summary>MMSI ${esc(d.technical.mmsi)} · flag ${esc(d.technical.flag)} · course ${d.technical.course_deg}° · speed ${d.technical.speed_kn} kn${d.technical.length_m ? ` · ${d.technical.length_m} m` : ""} · ${fmtPos(d)}</details>` };
  W.autoFocus = false;
  renderFocus(); renderBoard();
}

/* --- controls ------------------------------------------------------------------------- */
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
  $("#watch-status").textContent = st.running ? (st.current_call ? "Call in progress" : `Listening · ${st.queue} calls queued`) : (st.handled ? `Paused · ${st.handled} calls handled` : "Watch is off");
  renderBoard();
}
function clearBoard() {
  Object.values(W.cards).forEach((c) => clearInterval(c.timer));
  Object.assign(W, { cards: {}, byIncident: {}, dispatches: [], search: {}, announced: {}, transfers: [], events: [], focus: null, autoFocus: true });
  W.map?.getSource("w-heat")?.setData(heatGeo()); W.map?.getSource("w-boxes")?.setData(boxGeo()); W.map?.getSource("w-units")?.setData(unitGeo());
  renderBoard(); renderFocus(); renderTimeline(); refreshIncidents(); checkHandover();
}
async function onClick(e) {
  const t = e.target;
  if (t.closest("[data-unfocus]")) return setFocus(null);
  const fo = t.closest("[data-focus]");
  if (fo) return setFocus({ callId: fo.dataset.focus });
  const mv = t.closest('input[name="move-to"]');
  if (mv) { const c = W.cards[W.focus.callId]; if (c) W.moveSel[c.incident] = mv.value; document.querySelectorAll(".fmove-opt").forEach((l) => l.classList.toggle("on", l.contains(mv))); return; }
  const tf = t.closest("[data-transfer-focus]");
  if (tf) { const c = await ensureCard(tf.dataset.transferFocus); if (c) setFocus({ callId: c.callId }); return; }
  if (t.closest("[data-endcall]")) {
    try { await api("/api/autopilot/end-call", { method: "POST", body: {} }); toast("Call ended"); } catch (x) { toast(x.message, "WARNING"); }
    return;
  }
  const tb = t.closest("[data-transfer]");
  if (tb) {
    tb.disabled = true;
    try { await api(`/api/transfers/${tb.dataset.transfer}/${tb.dataset.decision}`, { method: "POST", body: {} }); await refreshTransfers(); refreshIncidents(); }
    catch (x) { toast(x.message, "WARNING"); tb.disabled = false; }
    return;
  }
  if (t.closest("[data-move]")) {
    const c = W.cards[W.focus.callId];
    const to = document.querySelector('input[name="move-to"]:checked')?.value;
    if (!to) { toast("Pick an MRCC to hand over to", "WARNING"); return; }
    try { await api(`/api/incidents/${c.incident}/transfer`, { method: "POST", body: { to_region: to, reason: `handed over by the watch officer to ${REGION_NAME[to]?.split(" · ")[0] || to}` } }); await refreshTransfers(); renderFocus(); }
    catch (x) { toast(x.message, "WARNING"); }
    return;
  }
  const b = t.closest("[data-act]");
  if (!b) return;
  const c = W.cards[W.focus.callId];
  b.disabled = true;
  try {
    const inc = await api(`/api/incidents/${c.incident}/decision`, { method: "POST", body: { action: b.dataset.act } });
    c.status = inc.status === "open" ? "analysed" : inc.status;
    const name = facts(c).vessel;
    if (b.dataset.act === "send") { toast(`Dispatched: ${c.plan.units.length} units to ${name}`); addEvent(`Help sent to ${name}`, c, facts(c).sev); }
    if (b.dataset.act === "hold") addEvent(`${name} put on hold`, c);
    if (b.dataset.act === "resolve") addEvent(`${name} resolved`, c, "LOW");
    redraw(c); refreshIncidents(); refreshAlerts();
  } catch (x) { toast(x.message, "WARNING"); b.disabled = false; }
}

VIEWS.watch = {
  init() {
    W.map = new maplibregl.Map({ container: "watch-map", style: mapStyle(), center: [79.5, 13.5], zoom: 4.3, attributionControl: false });
    W.map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
    W.map.on("load", addWatchLayers);
    W.map.on("click", "w-inc", (e) => { const c = W.byIncident[e.features[0].properties.id]; if (c) setFocus({ callId: c.callId }); });
    W.map.on("click", "w-ship", (e) => openShip(e.features[0].properties.mmsi));
    W.map.on("click", "w-ship-dark", (e) => openShip(e.features[0].properties.mmsi));
    ["w-inc", "w-ship", "w-ship-dark"].forEach((l) => { W.map.on("mouseenter", l, () => (W.map.getCanvas().style.cursor = "pointer")); W.map.on("mouseleave", l, () => (W.map.getCanvas().style.cursor = "")); });
    $("#watch-toggle").onclick = toggleWatch;
    $("#watch-reset").onclick = async () => {
      if (!confirm("Clear all incidents and alerts for a fresh demo?")) return;
      await api("/api/demo/reset", { method: "POST" });
      clearBoard(); refreshAlerts();
      setWatchStatus(await api("/api/autopilot"));
    };
    $("#watch-chips").addEventListener("click", (e) => { const b = e.target.closest("[data-layer]"); if (!b) return; W.layers[b.dataset.layer] = !W.layers[b.dataset.layer]; applyLayers(); refreshShips(); });
    ["#watch-focus", "#watch-board", "#watch-timeline"].forEach((s) => $(s).addEventListener("click", onClick));
    on("autocall", onAutocall);
    on("plan", onPlan);
    on("search", onSearch);
    on("incident", onIncidentStatus);
    on("transfer", onTransfer);
    on("autopilot", (ev) => setWatchStatus(ev.status));
    on("reset", clearBoard);
    on("dispatch", (ev) => {
      const before = new Set(W.dispatches.filter((d) => d.arrived).map((d) => d.asset + d.incident_id));
      W.dispatches = ev.dispatches;
      W.dispatches.filter((d) => d.arrived && !before.has(d.asset + d.incident_id)).forEach((d) => {
        const c = W.byIncident[d.incident_id];
        addEvent(`${d.asset.replace(/^ICG \w+ /, "").replace(/[()]/g, "")} on scene${c ? ` at ${facts(c).vessel}` : ""}`, c, "LOW");
      });
      W.map?.getSource("w-units")?.setData(unitGeo());
      renderBoard(); if (W.focus?.callId) renderFocus();
    });
    on("theme", () => { W.ready = false; W.map.setStyle(mapStyle(), { diff: false }); W.map.once("styledata", addWatchLayers); });
    api("/api/autopilot").then(setWatchStatus).catch(() => {});
    setInterval(() => { refreshShips(); refreshTransfers(); }, 10000);
    renderTimeline();
    restoreCards().then(refreshTransfers);
  },
  show() { setTimeout(() => W.map?.resize(), 0); refreshIncidents(); refreshTransfers(); },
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

/* One case per open incident, e.g. after a reload or a handover from another MRCC. */
async function ensureCard(iid) {
  if (W.byIncident[iid]) return W.byIncident[iid];
  try {
    const d = await api(`/api/incidents/${iid}`);
    const c = card("inc:" + iid);
    clearInterval(c.timer);
    c.start = (d.created || d.updated || Date.now() / 1000) * 1000;
    c.incident = iid; c.report = d.report; c.plan = d.plan || null; c.zone = d.zone;
    c.status = d.status === "open" ? "analysed" : d.status;
    c.lines = (d.transcript || "").split(/\r?\n/).filter((l) => /^(CALLER|MRCC):/.test(l)).slice(-3)
      .map((l) => ({ speaker: l.split(":")[0], text: l.slice(l.indexOf(":") + 1).trim() }));
    W.byIncident[iid] = c;
    if (d.search) { try { onSearch({ incident_id: iid, search: await api(`/api/incidents/${iid}/search`) }); } catch { /* no position */ } }
    return c;
  } catch { return null; }
}
async function restoreCards() {
  try {
    const list = (await api("/api/incidents")).sort((a, b) => a.updated - b.updated);
    for (const i of list) {
      const c = await ensureCard(i.id);
      if (c && !W.events.some((e) => e.callId === c.callId)) W.events.push({ t: i.updated * 1000, text: (k) => `${facts(k).vessel}: ${facts(k).what}`, callId: c.callId, sev: facts(c).sev });
    }
    W.events.sort((a, b) => a.t - b.t);
    renderTimeline();
    const st = await api("/api/autopilot");
    W.dispatches = st.dispatches || [];
    W.map?.getSource("w-units")?.setData(unitGeo());
    renderBoard();
  } catch { /* offline */ }
}
