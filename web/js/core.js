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
  checkHandover();
  document.body.classList.toggle("read-only", !canEdit());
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
    if (ev.type === "handover") { checkHandover(); if (ev.accepted_by) toast(`${ev.accepted_by} has the watch`); else if (ev.from !== S.user.username) toast(`${ev.from} is handing over the watch`, "URGENT"); }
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
  $("#logout-btn").onclick = () => { signOut(); location.reload(); };  // a fresh page: no state from the previous officer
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
const canEdit = () => S.user && S.user.permissions.some((p) => p.startsWith("edit_"));

async function openHandover() {
  const h = await api("/api/handover");
  const p = h.pending;
  const sevDot = (lvl) => `<span class="hdot" style="background:var(--${(SEV_BY_LEVEL[lvl] || "unknown").toLowerCase()})"></span>`;
  const list = (incs) => incs.map((i) => `<li>${sevDot(i.severity)}<b>${esc(i.vessel || "Unknown vessel")}</b> · ${esc((i.status || "").replaceAll("_", " "))}${i.zone ? ` · ${esc(i.zone)}` : ""}</li>`).join("") || "<li>No open incidents</li>";
  if (p) {  // step 2: someone is handing the watch to me
    const ps = p.summary || {};
    $("#handover-body").innerHTML = `
      <p class="hstep incoming">Step 2 · ${esc(p.from_user)} is handing you the watch</p>
      <p>${ps.counts?.open ?? 0} open incidents and ${ps.counts?.awaiting_ack ?? 0} alarms move to you when you accept. Until then ${esc(p.from_user)} stays responsible.</p>
      <ul class="hlist">${list(ps.incidents || [])}</ul>
      ${p.note ? `<div class="hnote"><span>Note from ${esc(p.from_user)}</span>${esc(p.note)}</div>` : ""}
      <label class="hcheck"><input type="checkbox" id="h-read"> I have read the open incidents</label>
      <button class="btn primary wide" id="h-accept" disabled>I have the watch</button>`;
    $("#h-read").onchange = (e) => ($("#h-accept").disabled = !e.target.checked);
    $("#h-accept").onclick = async () => {
      try { await api(`/api/handover/${p.id}/accept`, { method: "POST", body: {} }); toast("You have the watch"); $("#handover-panel").hidden = true; refreshAlerts(); }
      catch (x) { toast(x.message, "WARNING"); }
    };
  } else {  // step 1: I am handing over
    $("#handover-body").innerHTML = `
      <p class="hstep">Step 1 · Hand over your watch</p>
      <p>This summary was written for you. Add a note for anything that is not obvious.</p>
      <ul class="hlist">${list(h.incidents)}</ul>
      ${h.open_alerts.length ? `<p class="muted">${h.open_alerts.length} alarm${h.open_alerts.length > 1 ? "s" : ""} not yet acknowledged</p>` : ""}
      <label class="hlabel">Note for the next officer<textarea id="h-note" rows="3" placeholder="e.g. Matsya Devi asked for a call back at 15:00"></textarea></label>
      ${canEdit() ? `<button class="btn primary wide" id="h-start">Hand over</button>` : `<p class="muted">Your role is read-only.</p>`}
      <p class="muted" style="font-size:12px">The next officer in your region accepts it with "I have the watch". Both steps are in the audit log.</p>`;
    $("#h-start")?.addEventListener("click", async () => {
      try { await api("/api/handover", { method: "POST", body: { note: $("#h-note").value } }); toast("Handover sent: waiting for the next officer to accept"); $("#handover-panel").hidden = true; }
      catch (x) { toast(x.message, "WARNING"); }
    });
  }
  $("#alerts-panel").hidden = true;
  $("#handover-panel").hidden = false;
}
async function checkHandover() {
  try {
    const h = await api("/api/handover");
    $("#handover-btn").textContent = h.pending ? `Accept watch from ${h.pending.from_user}` : "Hand over watch";
    $("#handover-btn").classList.toggle("primary", !!h.pending);
  } catch { /* offline */ }
}
document.addEventListener("click", (e) => { if (e.target.closest("#handover-panel [data-open]")) $("#handover-panel").hidden = true; });
