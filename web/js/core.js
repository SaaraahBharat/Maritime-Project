/* Tidewatch core: session, API, navigation, live events, alerts, theme. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const SEV = { LOW: 1, MODERATE: 2, HIGH: 3, CRITICAL: 4, UNKNOWN: 0 };
const SEV_BY_LEVEL = { 1: "LOW", 2: "MODERATE", 3: "HIGH", 4: "CRITICAL" };
const cssVar = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const sevColor = (s) => cssVar("--" + String(s || "unknown").toLowerCase());
const REGION_NAME = { west: "MRCC Mumbai · Western region", east: "MRCC Chennai · Eastern region", andaman: "MRCC Port Blair · Andaman & Nicobar", hq: "Coast Guard HQ · all regions" };
const LANG_NAME = { en: "English", hi: "Hindi", gu: "Gujarati", mr: "Marathi", kok: "Konkani", kn: "Kannada",
  ml: "Malayalam", ta: "Tamil", te: "Telugu", or: "Odia", bn: "Bengali" };
const FIELD_LABEL = { vessel_name: "Vessel", position: "Position", pob: "Persons on board", incident_types: "Nature of distress",
  mmsi: "MMSI", vessel_type: "Vessel type", relayed_by: "Relayed by" };

const S = { token: null, user: null, view: "radar", alerts: [], muted: false, ws: null, handlers: {} };

function store(k, v) { try { v === undefined ? localStorage.removeItem(k) : localStorage.setItem(k, v); } catch { /* private mode */ } }
function load(k) { try { return localStorage.getItem(k); } catch { return null; } }

async function api(path, { method = "GET", body, form } = {}) {
  const headers = {};
  if (S.token) headers.Authorization = "Bearer " + S.token;
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const r = await fetch(path, { method, headers, body: form || (body !== undefined ? JSON.stringify(body) : undefined) });
  if (r.status === 401 && S.token) { signOut("Your session ended. Sign in again."); throw new Error("signed out"); }
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch { /* not json */ }
    throw new Error(msg);
  }
  return r.json();
}

function toast(msg, level = "INFO", ms = 4200) {
  const t = document.createElement("div");
  t.className = "toast " + level;
  t.textContent = msg;
  $("#toasts").appendChild(t);
  setTimeout(() => t.remove(), ms);
}

function ago(ts) {
  const s = Math.max(0, Date.now() / 1000 - ts);
  if (s < 60) return Math.round(s) + "s";
  if (s < 3600) return Math.round(s / 60) + "m";
  return Math.round(s / 3600) + "h";
}

function fmtPos(p) {
  if (!p) return "–";
  const dm = (v, pos, neg) => { const a = Math.abs(v), d = Math.floor(a), m = (a - d) * 60; return `${String(d).padStart(2, "0")}°${m.toFixed(1).padStart(4, "0")}′${v >= 0 ? pos : neg}`; };
  return `${dm(p.lat, "N", "S")} ${dm(p.lon, "E", "W")}`;
}

function fmtValue(k, v) {
  if (v === null || v === undefined || v === "") return "–";
  if (k === "position") return fmtPos(v) + (v.uncertainty_nm ? ` ± ${v.uncertainty_nm} nm` : "");
  if (Array.isArray(v)) return v.map((x) => String(x).replaceAll("_", " ")).join(", ") || "–";
  return String(v).replaceAll("_", " ");
}

/* --- session --- */
async function signIn(username, password) {
  const r = await api("/api/auth/login", { method: "POST", body: { username, password } });
  S.token = r.token; S.user = r.user;
  store("tw.token", r.token);
  startApp();
}

function signOut(msg) {
  S.token = null; S.user = null; store("tw.token");
  if (S.ws) { S.ws.onclose = null; S.ws.close(); }
  $("#app").hidden = true; $("#login").hidden = false;
  if (msg) { $("#login-error").textContent = msg; $("#login-error").hidden = false; }
}

async function resume() {
  const t = load("tw.token");
  if (!t) return;
  S.token = t;
  try { S.user = await api("/api/auth/me"); startApp(); } catch { S.token = null; }
}

function startApp() {
  $("#login").hidden = true; $("#app").hidden = false; $("#login-error").hidden = true;
  $("#user-name").textContent = S.user.name || S.user.username;
  $("#user-role").textContent = S.user.role;
  $("#region-badge").textContent = REGION_NAME[S.user.region] || S.user.region;
  $$(".rail-btn[data-view=audit]").forEach((b) => (b.hidden = !S.user.permissions.includes("read_audit") && !S.user.permissions.includes("manage_users")));
  connectEvents();
  refreshAlerts();
  const v = new URLSearchParams(location.hash.slice(1)).get("view");
  show(v || "watch");
}

/* --- navigation --- */
const VIEW_TITLE = { watch: "Live watch", radar: "Radar", incidents: "Incidents", live: "Live call", calls: "Call library", performance: "Model performance", audit: "Audit log" };
const VIEWS = {}; // name -> { init(), show() } registered by the view modules

function show(name, params = {}) {
  if (!VIEW_TITLE[name]) name = "watch";
  S.view = name;
  $$(".view").forEach((v) => (v.hidden = v.id !== "view-" + name));
  $$(".rail-btn[data-view]").forEach((b) => b.classList.toggle("on", b.dataset.view === name));
  $("#view-title").textContent = VIEW_TITLE[name];
  const h = new URLSearchParams({ view: name, ...params }).toString();
  history.replaceState(null, "", "#" + h);
  const m = VIEWS[name];
  if (m) {
    if (!m._init) { m._init = true; m.init?.(); }
    m.show?.(params);
  }
}

/* --- live events (alerts, incidents) --- */
function connectEvents() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/events`);
  S.ws = ws;
  ws.onopen = () => { ws.send(JSON.stringify({ token: S.token })); $("#conn").classList.add("ok"); };
  ws.onclose = () => { $("#conn").classList.remove("ok"); setTimeout(() => S.token && connectEvents(), 3000); };
  ws.onmessage = (m) => {
    const ev = JSON.parse(m.data);
    if (ev.type === "alert") onAlert(ev.alert);
    if (ev.type === "ack" || ev.type === "escalation") refreshAlerts();
    if (ev.type === "escalation") toast(`Alert not acknowledged: escalated to ${ev.to}`, "URGENT");
    (S.handlers[ev.type] || []).forEach((f) => f(ev));
  };
  clearInterval(S.ping);
  S.ping = setInterval(() => ws.readyState === 1 && ws.send("ping"), 25000);
}
function on(type, f) { (S.handlers[type] = S.handlers[type] || []).push(f); }

/* --- alerts --- */
const LEVEL_COLOR = { INFO: "--info", WARNING: "--warning", URGENT: "--urgent", DISTRESS: "--distress" };

function onAlert(a) {
  if (a.level !== "INFO") toast(a.message, a.level, a.level === "DISTRESS" ? 8000 : 4200);
  refreshAlerts();
}

async function refreshAlerts() {
  try {
    const r = await api("/api/alerts");
    S.alerts = r.recent;
    S.openAlerts = r.open;
    S.ackTimeout = r.ack_timeout_s;
    renderAlerts();
  } catch { /* offline */ }
}

function renderAlerts() {
  const open = S.openAlerts || [];
  $("#bell-count").hidden = !open.length;
  $("#bell-count").textContent = open.length;
  const distress = open.filter((a) => a.level === "DISTRESS");
  const banner = $("#distress-banner");
  if (distress.length) {
    const a = distress[0];
    const esc_to = ["watch officer", "supervisor", "regional commander"][a.escalation] || "commander";
    banner.innerHTML = `<b>DISTRESS</b><span>${esc(a.message)}</span><span class="esc" data-created="${a.created}" data-esc="${a.escalation}">now with ${esc_to}</span>
      <button class="btn sm" data-open="${esc(a.incident_id)}">Open</button><button class="btn sm" data-ack="${a.id}">Acknowledge</button>`;
    banner.hidden = false;
    alarm(true);
  } else { banner.hidden = true; alarm(false); }
  $("#alerts-list").innerHTML = (S.alerts || []).map((a) => `
    <div class="alert ${a.acked_by ? "acked" : ""}">
      <span class="bar" style="background:var(${LEVEL_COLOR[a.level]})"></span>
      <span class="lv" style="color:var(${LEVEL_COLOR[a.level]})">${a.level}${a.escalation ? ` · escalated ×${a.escalation}` : ""}</span>
      <p>${esc(a.message)}</p>
      <div class="meta"><span>${ago(a.created)} ago</span><span class="mono">${esc(a.incident_id)}</span>
        ${a.acked_by ? `<span>ack ${esc(a.acked_by)}</span>` : (["URGENT", "DISTRESS"].includes(a.level) ? `<button class="btn sm" data-ack="${a.id}">Acknowledge</button>` : "")}
        <button class="btn sm ghost" data-open="${esc(a.incident_id)}">Open</button></div>
    </div>`).join("") || `<div class="empty" style="height:200px">No alerts</div>`;
}

document.addEventListener("click", async (e) => {
  const ack = e.target.closest("[data-ack]");
  if (ack) { await api(`/api/alerts/${ack.dataset.ack}/ack`, { method: "POST" }).catch((x) => toast(x.message, "WARNING")); refreshAlerts(); }
  const open = e.target.closest("[data-open]");
  if (open) { $("#alerts-panel").hidden = true; show("incidents", { id: open.dataset.open }); }
});

setInterval(() => { // escalation countdown in the banner
  const el = $(".distress .esc");
  if (!el || !S.ackTimeout) return;
  const lvl = +el.dataset.esc, next = S.ackTimeout[lvl];
  if (next === undefined) return;
  const left = Math.max(0, Math.round(next - (Date.now() / 1000 - +el.dataset.created)));
  el.textContent = left > 0 ? `escalates in ${left}s` : "escalating";
  if (left === 0 && !el.dataset.refreshed) { el.dataset.refreshed = 1; setTimeout(refreshAlerts, 6000); }
}, 1000);

/* alarm: two-tone chime every 4 s while a DISTRESS alert is unacknowledged */
let audioCtx = null, alarmTimer = null;
function chime() {
  if (S.muted) return;
  try {
    audioCtx = audioCtx || new AudioContext();
    [880, 660].forEach((f, i) => {
      const o = audioCtx.createOscillator(), g = audioCtx.createGain(), t = audioCtx.currentTime + i * 0.22;
      o.frequency.value = f; o.type = "sine";
      g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(0.18, t + 0.02); g.gain.exponentialRampToValueAtTime(0.0001, t + 0.2);
      o.connect(g).connect(audioCtx.destination); o.start(t); o.stop(t + 0.22);
    });
  } catch { /* audio blocked until user gesture */ }
}
function alarm(onState) {
  if (onState && !alarmTimer) { chime(); alarmTimer = setInterval(chime, 4000); }
  if (!onState && alarmTimer) { clearInterval(alarmTimer); alarmTimer = null; }
}

/* --- theme / clocks / chrome --- */
function setTheme(t) {
  document.documentElement.dataset.theme = t;
  store("tw.theme", t);
  (S.handlers.theme || []).forEach((f) => f(t));
}
function tick() {
  const d = new Date();
  $("#clock-utc").textContent = d.toISOString().slice(11, 16);
  $("#clock-ist").textContent = new Date(d.getTime() + 5.5 * 3600e3).toISOString().slice(11, 16);
}

document.addEventListener("DOMContentLoaded", () => {
  setTheme(load("tw.theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  $("#login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = e.submitter || $("#login-form button"); btn.disabled = true;
    try { await signIn($("#login-user").value.trim(), $("#login-pass").value); $("#login-pass").value = ""; }
    catch (x) { $("#login-error").textContent = x.message; $("#login-error").hidden = false; }
    btn.disabled = false;
  });
  $("#logout-btn").onclick = () => signOut();
  $("#theme-btn").onclick = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  $("#bell-btn").onclick = () => { $("#alerts-panel").hidden = !$("#alerts-panel").hidden; };
  $("#alerts-x").onclick = () => ($("#alerts-panel").hidden = true);
  $("#mute-btn").onclick = () => { S.muted = !S.muted; $("#mute-btn").classList.toggle("muted-on", S.muted); $("#mute-btn").title = S.muted ? "Alarm sound off" : "Alarm sound on"; };
  $$(".rail-btn[data-view]").forEach((b) => (b.onclick = () => show(b.dataset.view)));
  $("#handover-btn").onclick = openHandover;
  $("#more-btn").onclick = () => document.body.classList.toggle("show-more");
  $("#handover-x").onclick = () => ($("#handover-panel").hidden = true);
  $("#handover-print").onclick = () => window.print();
  tick(); setInterval(tick, 10000);
  resume();
});

/* --- watch handover --- */
async function openHandover() {
  const h = await api("/api/handover");
  const c = h.counts, when = new Date(h.generated * 1000).toISOString().slice(0, 16).replace("T", " ");
  $("#handover-body").innerHTML = `
    <p class="muted" style="margin:0 0 14px">${esc(REGION_NAME[h.region] || h.region)} · ${when} UTC · ${esc(S.user.name || h.by)}</p>
    <div class="stat-row" style="margin-bottom:16px">
      <div class="stat"><small>open</small><b>${c.open}</b></div><div class="stat ${c.critical ? "alert" : ""}"><small>critical</small><b>${c.critical}</b></div>
      <div class="stat ${c.awaiting_ack ? "alert" : ""}"><small>awaiting ack</small><b>${c.awaiting_ack}</b></div>
      ${c.cancellation_pending ? `<div class="stat"><small>cancel pending</small><b>${c.cancellation_pending}</b></div>` : ""}</div>
    <div class="rows">${h.incidents.map((i) => {
      const s = SEV_BY_LEVEL[i.severity] || "UNKNOWN";
      return `<div class="row click" data-open="${esc(i.id)}"><span class="pill ${s}">${s.toLowerCase()}</span>
        <span class="grow">${esc(i.vessel || "Unknown vessel")}<br><small>${esc(i.zone || "no position")} · ${esc(i.status.replaceAll("_", " "))} · ${i.age_min} min${i.calls > 1 ? ` · ${i.calls} calls` : ""}${i.missing.length ? ` · missing ${esc(i.missing.join(", ").replaceAll("_", " "))}` : ""}</small></span>
        <small>${i.pob ?? "?"} pob</small></div>`; }).join("") || `<div class="row"><small>No open incidents</small></div>`}</div>
    ${h.open_alerts.length ? `<h3 style="margin:18px 0 8px">Unacknowledged alerts</h3><div class="rows">${h.open_alerts.map((a) => `<div class="row"><span class="grow">${esc(a.message)}</span><small>${ago(a.created)}</small></div>`).join("")}</div>` : ""}`;
  $("#alerts-panel").hidden = true;
  $("#handover-panel").hidden = false;
}
document.addEventListener("click", (e) => { if (e.target.closest("#handover-panel [data-open]")) $("#handover-panel").hidden = true; });
