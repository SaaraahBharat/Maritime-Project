/* Incidents: queue and case file (facts with evidence, safety notes, severity, search area, assets, audit). */
"use strict";

const I = { list: [], current: null, mini: null, hours: 2 };
const KEY_FIELDS = ["vessel_name", "position", "pob", "incident_types", "mmsi", "vessel_type", "relayed_by"];
const STATUS_LABEL = { open: "Open", assigned: "Assigned", on_scene: "On scene", cancellation_requested: "Cancellation requested", closed: "Closed" };

async function loadIncidents() {
  I.list = await api("/api/incidents" + ($("#show-closed").checked ? "?closed=true" : ""));
  $("#incident-list").innerHTML = I.list.map((i) => {
    const s = SEV_BY_LEVEL[i.severity] || "UNKNOWN";
    return `<div class="item ${I.current?.id === i.id ? "on" : ""}" data-id="${esc(i.id)}"><span class="bar" style="background:var(--${s.toLowerCase()})"></span>
      <b>${esc(i.vessel || "Unknown vessel")}</b><time>${ago(i.updated)}</time>
      <small>${s} · ${esc(i.zone || "no position")} · ${esc(STATUS_LABEL[i.status] || i.status)}</small></div>`;
  }).join("") || `<div class="empty" style="height:240px">No open incidents.<br>Start a live call or open one from the call library.</div>`;
}

function highlight(transcript, entities) {
  const ents = [...(entities || [])].sort((a, b) => a.start - b.start);
  let out = "", pos = 0;
  for (const e of ents) {
    if (e.start < pos) continue;
    out += esc(transcript.slice(pos, e.start)) + `<mark class="${e.label}" title="${e.label}">${esc(transcript.slice(e.start, e.end))}</mark>`;
    pos = e.end;
  }
  out += esc(transcript.slice(pos));
  return out.split("\n").map((l) => {
    const m = l.match(/^(CALLER|MRCC):\s?(.*)$/);
    return m ? `<p><span class="spk ${m[1]}">${m[1]}</span>${m[2]}</p>` : `<p>${l}</p>`;
  }).join("");
}

function factsHtml(rep, editable) {
  const f = rep.fields || {};
  const keys = KEY_FIELDS.filter((k) => f[k] || ["vessel_name", "position", "pob", "incident_types"].includes(k));
  return `<div class="facts">${keys.map((k) => {
    const v = f[k], missing = !v;
    const low = !missing && (rep.low_confidence || []).includes(k) && v.state !== "verified";
    return `<div class="fact ${missing ? "missing" : ""} ${low ? "low" : ""}" data-field="${k}">
      <small>${FIELD_LABEL[k] || k}</small>
      <b>${missing ? "not stated: ask caller" : esc(fmtValue(k, v.value))}${v?.state === "verified" ? ` <span class="pill outline" title="edited by ${esc(v.edited_by)}; was ${esc(fmtValue(k, v.original))}">verified</span>` : ""}</b>
      <span>${!missing ? `<span class="conf">${Math.round((v.confidence || 0) * 100)}%</span>` : ""}${editable && k !== "position" ? ` <button class="edit" data-edit="${k}">edit</button>` : ""}</span>
      ${v?.evidence ? `<span class="ev">“${esc(v.evidence)}”</span>` : ""}
    </div>`;
  }).join("")}</div>`;
}

function notesHtml(rep, loc) {
  const n = [];
  (rep.safety_notes || []).forEach((x) => n.push(["", x]));
  (rep.warnings || []).forEach((x) => n.push(["warn", x]));
  (loc?.flags || []).forEach((x) => n.push(["warn", x]));
  (rep.contradictions || []).forEach((x) => n.push(["crit", "Contradiction: " + x]));
  (rep.suggested_questions || []).forEach((x) => n.push(["", "Ask: " + x]));
  return n.length ? `<div class="notes">${n.map(([c, t]) => `<div class="note ${c}">${esc(t)}</div>`).join("")}</div>` : "";
}

function severityHtml(rep) {
  const order = ["LOW", "MODERATE", "HIGH", "CRITICAL"], set = rep.severity_90pct_set || [];
  if (!rep.severity_proba || !Object.keys(rep.severity_proba).length) return `<div class="muted">Withheld: ${esc(rep.call_status === "no_speech" ? "no speech in the call" : "not enough information")}</div>`;
  return `<div class="sevbars">${order.map((s) => {
    const p = rep.severity_proba[s] || 0;
    return `<div class="sevbar"><span class="${set.includes(s) ? "in-set" : ""}">${s}</span><span class="track"><span class="fill" style="width:${(p * 100).toFixed(1)}%;background:var(--${s.toLowerCase()})"></span></span><span class="mono">${(p * 100).toFixed(0)}%</span></div>`;
  }).join("")}</div>
  <div class="set-note">90% conformal set: <b>${set.join(" or ") || "–"}</b>. The true severity lies in this set for at least 90% of calls of each class.</div>`;
}

async function openIncident(id) {
  let d;
  try { d = await api(`/api/incidents/${id}`); } catch (x) {
    $("#incident-detail").innerHTML = `<div class="empty"><div style="text-align:center">${esc(x.message)}<br><br>
      ${x.message.includes("break-glass") ? `<form id="bg-form" class="inline-edit" style="margin-top:14px"><input id="bg-reason" placeholder="Reason (recorded, supervisor notified)" minlength="10" required>
        <button class="btn sm">Open with emergency access</button></form>` : ""}</div></div>`;
    $("#bg-form")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      try { await api(`/api/incidents/${id}/break-glass`, { method: "POST", body: { reason: $("#bg-reason").value } }); openIncident(id); } catch (e) { toast(e.message, "WARNING"); }
    });
    return;
  }
  I.current = d;
  $$("#incident-list .item").forEach((el) => el.classList.toggle("on", el.dataset.id === id));
  history.replaceState(null, "", "#" + new URLSearchParams({ view: "incidents", id }));
  const rep = d.report, sev = rep.severity || "UNKNOWN";
  const editable = S.user.permissions.some((p) => p.startsWith("edit_"));
  const canConfirm = S.user.permissions.includes("confirm_cancellation");
  const actions = [];
  if (editable && d.status === "open") actions.push(`<button class="btn" data-status="assigned">Mark assigned</button>`);
  if (editable && d.status === "assigned") actions.push(`<button class="btn" data-status="on_scene">On scene</button>`);
  if (d.status === "cancellation_requested") actions.push(canConfirm ? `<button class="btn danger" data-status="closed">Confirm cancellation & close</button>` : `<span class="badge">Awaiting supervisor confirmation</span>`);
  else if (editable && d.status !== "closed") actions.push(`<button class="btn ghost" data-status="closed">Close</button>`);
  const parties = rep.parties || [];
  $("#incident-detail").innerHTML = `
    <div class="d-head">
      <div><h2>${esc(d.vessel || "Unknown vessel")}</h2>
        <div class="meta"><span class="mono">${esc(d.id)}</span>${d.calls > 1 ? ` · ${d.calls} calls` : ""} · ${esc(d.zone || "no position")} · ${esc(d.location?.mrcc || "")} · updated ${ago(d.updated)} ago</div>
        <div style="margin-top:8px"><span class="pill ${sev}">${sev}</span> <span class="pill outline">${esc(STATUS_LABEL[d.status] || d.status)}</span>
        ${rep.call_status && rep.call_status !== "active" ? `<span class="pill outline">${esc(rep.call_status.replaceAll("_", " "))}</span>` : ""}</div></div>
      <div class="d-actions">${actions.join("")}</div>
    </div>
    <div class="grid2">
      <div>
        <div class="card"><div class="card-head"><h3>Key facts</h3><span class="muted" style="font-size:12px">evidence quoted from the call</span></div>
          ${factsHtml(rep, editable)}${notesHtml(rep, d.location)}</div>
        ${parties.length > 1 ? `<div class="card"><div class="card-head"><h3>Vessels involved</h3></div><div class="rows">${parties.map((p) =>
          `<div class="row"><span class="grow"><b>${esc(p.name)}</b><br><small>${esc(p.role)}</small></span><small>${p.pob ? p.pob + " persons" : "persons unknown"}</small></div>`).join("")}</div></div>` : ""}
        ${d.native_transcript ? `<details class="card secondary" open><summary>Caller's own words · ${esc(LANG_NAME[d.language] || d.language)}</summary><div class="transcript">${highlight(d.native_transcript, [])}</div></details>` : ""}
        <details class="card secondary" open><summary>${d.native_transcript ? "English (used for extraction)" : "Transcript"}</summary><div class="transcript">${highlight(d.transcript, rep.entities || [])}</div></details>
      </div>
      <div>
${d.plan?.sar ? `<div class="card"><div class="card-head"><h3>SAR action plan</h3><span class="muted" style="font-size:12px">${esc(d.plan.summary || "")}</span></div>${sarHtml(d.plan.sar)}</div>` : ""}
        <div class="card"><div class="card-head"><h3>Severity</h3></div>${severityHtml(rep)}</div>
        ${d.lat != null ? `<div class="card"><div class="card-head"><h3>Search area</h3><span id="drift-meta" class="muted mono" style="font-size:11.5px"></span></div>
          <div class="slider-row">Time since distress <input type="range" id="drift-h" min="1" max="24" value="${I.hours}"><b id="drift-hv" class="mono">${I.hours} h</b></div>
          <div id="mini-map" class="mini-map"></div>
          <div class="btn-row"><select id="sweep-kind"><option value="helicopter">Helicopter</option><option value="boat">Rescue boat</option><option value="ship">Patrol ship</option></select>
            <button class="btn" id="sweep-btn">Search next box</button><span id="search-meta" class="muted" style="font-size:12.5px"></span></div>
          <div id="drift-notes"></div></div>
        <div class="card"><div class="card-head"><h3>Ships of opportunity</h3><span class="muted" style="font-size:12px">AIS, within 30 nm</span></div><div class="rows">${(d.nearby_vessels || []).slice(0, 6).map((v) =>
          `<div class="row click" data-vessel="${v.mmsi}"><span class="grow">${esc(v.name)}<br><small>${esc(v.type)}</small></span><small class="mono">${v.distance_nm} nm · ETA ${v.eta_min} min</small></div>`).join("") || `<div class="row"><small>None reporting nearby</small></div>`}</div></div>
        <details class="card secondary"><summary>Rescue assets</summary><div class="rows" id="asset-rows"><div class="row"><span class="spinner"></span></div></div></details>` : ""}
        <details class="card secondary"><summary>Alert history</summary><div class="rows">${(d.alert_history || []).slice(0, 8).map((a) =>
          `<div class="row"><span class="lv" style="font:600 10px var(--font);letter-spacing:.08em;color:var(${LEVEL_COLOR[a.level]})">${a.level}</span><span class="grow">${esc(a.message)}</span><small>${a.acked_by ? "ack " + esc(a.acked_by) : ago(a.created)}</small></div>`).join("") || `<div class="row"><small>None</small></div>`}</div></details>
      </div>
    </div>`;
  if (d.lat != null) drawSearchArea(d);
}

async function drawSearchArea(d) {
  const uncertainty = d.report.fields.position?.value?.uncertainty_nm || 0.5;
  const r = await api("/api/response", { method: "POST", body: { lat: d.lat, lon: d.lon, uncertainty_nm: uncertainty, hours: I.hours, target: d.report.fields.vessel_type?.value || null } });
  if (I.current?.id !== d.id) return;
  $("#drift-meta").textContent = `drift ${r.drift_nm} nm · r90 ${r.area.r90_nm.toFixed(1)} nm${r.ml_shift_nm ? ` · ML shift ${r.ml_shift_nm} nm` : ""}`;
  const dark = document.documentElement.dataset.theme === "dark";
  if (I.mini) I.mini.remove();
  I.mini = new maplibregl.Map({ container: "mini-map", style: mapStyle(), center: [r.area.lon, r.area.lat], zoom: 7.5, attributionControl: false });
  const circle = (lat, lon, rnm) => ({ type: "Feature", geometry: { type: "Polygon", coordinates: [[...Array(65)].map((_, i) => {
    const a = (i / 64) * 2 * Math.PI; return [lon + (rnm / 60) * Math.sin(a) / Math.cos(lat * Math.PI / 180), lat + (rnm / 60) * Math.cos(a)]; })] } });
  I.mini.on("load", () => {
    I.mini.addSource("p", { type: "geojson", data: { type: "FeatureCollection", features: r.particles.map(([a, b]) => ({ type: "Feature", geometry: { type: "Point", coordinates: [b, a] } })) } });
    I.mini.addLayer({ id: "p", type: "circle", source: "p", paint: { "circle-radius": 1.6, "circle-color": dark ? "#8fb3dc" : "#1f3a5f", "circle-opacity": 0.45 } });
    I.mini.addSource("c", { type: "geojson", data: circle(r.area.lat, r.area.lon, r.area.r90_nm) });
    I.mini.addLayer({ id: "c", type: "line", source: "c", paint: { "line-color": sevColor(d.report.severity), "line-width": 1.6, "line-dasharray": [2, 2] } });
    I.mini.addSource("o", { type: "geojson", data: { type: "Feature", geometry: { type: "Point", coordinates: [d.lon, d.lat] } } });
    I.mini.addLayer({ id: "o", type: "circle", source: "o", paint: { "circle-radius": 5, "circle-color": sevColor(d.report.severity), "circle-stroke-color": "#fff", "circle-stroke-width": 1.5 } });
    drawSearchLayers(d.id);
    I.mini.fitBounds([[r.area.lon - r.area.r90_nm / 45, r.area.lat - r.area.r90_nm / 60], [r.area.lon + r.area.r90_nm / 45, r.area.lat + r.area.r90_nm / 60]], { padding: 20, duration: 0, maxZoom: 10 });
  });
  const c = r.conditions;
  $("#drift-notes").innerHTML = `<div class="notes"><div class="note">Wind ${c.wind_kn?.toFixed?.(0) ?? c.wind_kn} kn from ${Math.round(c.wind_from_deg)}° · current ${c.current_kn?.toFixed?.(1) ?? c.current_kn} kn to ${Math.round(c.current_to_deg || 0)}° · ${esc(c.source || "forecast")}.
    Radius is the larger of Monte Carlo and the conformal radius calibrated on real drifters.</div></div>`;
  $("#asset-rows").innerHTML = r.assets.map((a) => `<div class="row"><span class="grow">${esc(a.asset)}<br><small>${esc(a.kind.replaceAll("_", " "))}</small></span><small class="mono">${a.distance_nm} nm · ${a.eta_h != null ? (a.eta_h * 60).toFixed(0) + " min" : ""}</small></div>`).join("");
}

VIEWS.incidents = {
  init() {
    $("#show-closed").onchange = loadIncidents;
    $("#incident-list").onclick = (e) => { const it = e.target.closest("[data-id]"); if (it) openIncident(it.dataset.id); };
    $("#incident-detail").addEventListener("click", async (e) => {
      const st = e.target.closest("[data-status]");
      if (st) {
        try { await api(`/api/incidents/${I.current.id}/status`, { method: "POST", body: { status: st.dataset.status } }); toast("Status updated"); openIncident(I.current.id); loadIncidents(); }
        catch (x) { toast(x.message, "WARNING"); }
      }
      const ed = e.target.closest("[data-edit]");
      if (ed) {
        const k = ed.dataset.edit, cur = I.current.report.fields[k]?.value, row = ed.closest(".fact");
        const val = Array.isArray(cur) ? cur.map((x) => String(x).replaceAll("_", " ")).join(", ") : cur ?? "";
        row.querySelector("b").innerHTML = `<form class="inline-edit"><input value="${esc(val)}" aria-label="${esc(FIELD_LABEL[k] || k)}">
          <button class="btn sm primary">Save</button><button type="button" class="btn sm ghost" data-cancel>Cancel</button></form>`;
        const form = row.querySelector("form"), input = form.querySelector("input");
        input.focus(); input.select();
        form.querySelector("[data-cancel]").onclick = () => openIncident(I.current.id);
        form.onsubmit = async (ev) => {
          ev.preventDefault();
          let v = input.value.trim();
          if (k === "pob") v = parseInt(v, 10);
          if (k === "incident_types") v = v.split(",").map((x) => x.trim().replaceAll(" ", "_")).filter(Boolean);
          try { await api(`/api/incidents/${I.current.id}/field`, { method: "PATCH", body: { field: k, value: v } }); toast("Saved and marked verified"); openIncident(I.current.id); }
          catch (x) { toast(x.message, "WARNING"); }
        };
      }
    });
    $("#incident-detail").addEventListener("input", (e) => {
      if (e.target.id !== "drift-h") return;
      I.hours = +e.target.value; $("#drift-hv").textContent = I.hours + " h";
      clearTimeout(I.dt); I.dt = setTimeout(() => drawSearchArea(I.current), 350);
    });
    on("incident", (ev) => { if (S.view === "incidents") { loadIncidents(); if (I.current?.id === ev.incident.id) openIncident(ev.incident.id); } });
  },
  async show(p) { await loadIncidents(); const id = p.id || I.current?.id || I.list[0]?.id; if (id) openIncident(id); },
};

/* --- Bayesian search map on the incident page --- */
async function drawSearchLayers(iid, state) {
  if (!I.mini) return;
  try { state = state || await api(`/api/incidents/${iid}/search`); } catch { return; }
  const cells = { type: "FeatureCollection", features: state.cells.map(([lat, lon, w]) => ({ type: "Feature", geometry: { type: "Point", coordinates: [lon, lat] }, properties: { w } })) };
  const boxes = { type: "FeatureCollection", features: [
    ...(state.sweeps || []).map((sw) => ({ type: "Feature", geometry: { type: "Polygon", coordinates: [sw.polygon] }, properties: { kind: "swept" } })),
    ...(state.next ? [{ type: "Feature", geometry: { type: "Polygon", coordinates: [state.next.polygon] }, properties: { kind: "next" } }] : [])] };
  if (I.mini.getSource("s-heat")) { I.mini.getSource("s-heat").setData(cells); I.mini.getSource("s-box").setData(boxes); }
  else {
    I.mini.addSource("s-heat", { type: "geojson", data: cells });
    I.mini.addLayer({ id: "s-heat", type: "heatmap", source: "s-heat", paint: { "heatmap-weight": ["get", "w"], "heatmap-radius": 18, "heatmap-opacity": 0.75,
      "heatmap-color": ["interpolate", ["linear"], ["heatmap-density"], 0, "rgba(42,163,181,0)", 0.3, "rgba(42,163,181,0.45)", 0.6, "rgba(232,135,58,0.7)", 1, "rgba(210,70,63,0.9)"] } }, "p");
    I.mini.addSource("s-box", { type: "geojson", data: boxes });
    I.mini.addLayer({ id: "s-swept", type: "fill", source: "s-box", filter: ["==", ["get", "kind"], "swept"], paint: { "fill-color": "#2aa3b5", "fill-opacity": 0.1 } });
    I.mini.addLayer({ id: "s-next", type: "line", source: "s-box", filter: ["==", ["get", "kind"], "next"], paint: { "line-color": "#d2463f", "line-width": 1.6, "line-dasharray": [2, 2] } });
  }
  const pos = Math.round(state.pos * 100);
  $("#search-meta").textContent = state.found ? `Located by ${state.found.unit} after ${state.found.after_sweeps} legs (POS ${pos}%)`
    : `${state.n_sweeps} legs · probability of success ${pos}%` + (state.next ? ` · next box POD ${Math.round(state.next.pod * 100)}%` : "");
}
document.addEventListener("click", async (e) => {
  if (!e.target.closest("#sweep-btn") || !I.current) return;
  try {
    const st = await api(`/api/incidents/${I.current.id}/search/sweep`, { method: "POST", body: { kind: $("#sweep-kind").value } });
    drawSearchLayers(I.current.id, st);
    if (st.found) toast(`Casualty located by ${st.found.unit}`, "URGENT");
  } catch (x) { toast(x.message, "WARNING"); }
});
