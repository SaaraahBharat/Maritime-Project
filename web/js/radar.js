/* Radar: live traffic picture with zones, incidents, ships of opportunity and AIS-dark contacts. */
"use strict";

const MAP_STYLE = {
  light: "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
  dark: "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
};
const VTYPES = { fishing: "Fishing", cargo: "Cargo", tanker: "Tanker", passenger: "Passenger", tug: "Tug", dhow: "Dhow", pleasure: "Pleasure", unknown: "Unknown" };
const VCOLOR = { fishing: "#2aa3b5", cargo: "#2b5a8c", tanker: "#1d3f66", passenger: "#5b8fc4", tug: "#6fb8c4", dhow: "#3f7fa8", pleasure: "#8cc9d2", unknown: "#a3a8ad" };

const R = { map: null, vessels: [], incidents: [], filter: "all", selected: null, timer: null, pulse: 0 };

function shipIcon(size = 28) {
  // SDF triangle, pointing north; tinted per vessel type with icon-color
  const c = document.createElement("canvas"); c.width = c.height = size;
  const g = c.getContext("2d");
  g.fillStyle = "#000";
  g.beginPath(); g.moveTo(size / 2, 3); g.lineTo(size - 7, size - 4); g.lineTo(size / 2, size - 9); g.lineTo(7, size - 4); g.closePath(); g.fill();
  return { width: size, height: size, data: g.getImageData(0, 0, size, size).data };
}

function vesselGeo() {
  const f = R.filter;
  return {
    type: "FeatureCollection",
    features: R.vessels.filter((v) => f === "all" || (f === "dark" ? v.dark : f === "fishing" ? ["fishing", "dhow"].includes(v.type) : f === "merchant" ? ["cargo", "tanker", "passenger"].includes(v.type) : v.type === f))
      .map((v) => ({ type: "Feature", geometry: { type: "Point", coordinates: [v.lon, v.lat] },
        properties: { mmsi: v.mmsi, name: v.name, type: v.type, cog: v.cog, sog: v.sog, dark: v.dark, distress: v.status === "in_distress",
          color: VCOLOR[v.type] || VCOLOR.unknown } })),
  };
}

function incidentGeo() {
  return {
    type: "FeatureCollection",
    features: R.incidents.filter((i) => i.lat != null).map((i) => ({ type: "Feature", geometry: { type: "Point", coordinates: [i.lon, i.lat] },
      properties: { id: i.id, vessel: i.vessel || "unknown", sev: SEV_BY_LEVEL[i.severity] || "UNKNOWN", color: sevColor(SEV_BY_LEVEL[i.severity]) } })),
  };
}

function addLayers() {
  const m = R.map, dark = document.documentElement.dataset.theme === "dark";
  if (m.getSource("zones")) return;
  if (!m.hasImage("ship")) m.addImage("ship", shipIcon(), { sdf: true });
  m.addSource("zones", { type: "geojson", data: R.zones || { type: "FeatureCollection", features: [] } });
  m.addLayer({ id: "zone-fill", type: "fill", source: "zones", filter: ["==", "$type", "Polygon"],
    paint: { "fill-color": ["match", ["get", "region"], "west", "#2b5a8c", "east", "#2aa3b5", "andaman", "#5b8fc4", "#888"], "fill-opacity": dark ? 0.05 : 0.035 } });
  m.addLayer({ id: "zone-line", type: "line", source: "zones", filter: ["==", "$type", "Polygon"],
    paint: { "line-color": dark ? "#5b6b7d" : "#9aa3ad", "line-width": 0.8, "line-dasharray": [3, 3] } });
  m.addLayer({ id: "imbl", type: "line", source: "zones", filter: ["==", "zone", "IMBL"],
    paint: { "line-color": "#d2463f", "line-width": 1, "line-dasharray": [1, 2] } });
  m.addLayer({ id: "zone-label", type: "symbol", source: "zones", filter: ["==", "$type", "Polygon"], minzoom: 4.5,
    layout: { "text-field": ["get", "zone"], "text-size": 11, "text-font": ["Open Sans Regular"], "text-letter-spacing": 0.08, "text-transform": "uppercase" },
    paint: { "text-color": dark ? "#6f7d8c" : "#8c929a", "text-halo-color": dark ? "#0d1218" : "#f5f2ea", "text-halo-width": 1 } });
  m.addSource("track", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
  m.addLayer({ id: "track", type: "line", source: "track", paint: { "line-color": dark ? "#4cc3d3" : "#2aa3b5", "line-width": 1.6, "line-opacity": 0.7 } });
  m.addSource("vessels", { type: "geojson", data: vesselGeo() });
  m.addLayer({ id: "v-dark", type: "circle", source: "vessels", filter: ["==", ["get", "dark"], true],
    paint: { "circle-radius": 6, "circle-color": "transparent", "circle-stroke-color": "#8b8f96", "circle-stroke-width": 1.5 } });
  m.addLayer({ id: "v-ship", type: "symbol", source: "vessels", filter: ["!=", ["get", "dark"], true],
    layout: { "icon-image": "ship", "icon-size": ["interpolate", ["linear"], ["zoom"], 4, 0.42, 9, 0.75], "icon-rotate": ["get", "cog"],
      "icon-rotation-alignment": "map", "icon-allow-overlap": true },
    paint: { "icon-color": ["get", "color"], "icon-opacity": 0.9 } });
  m.addLayer({ id: "v-label", type: "symbol", source: "vessels", minzoom: 8,
    layout: { "text-field": ["get", "name"], "text-size": 10.5, "text-offset": [0, 1.3], "text-font": ["Open Sans Regular"] },
    paint: { "text-color": dark ? "#c3c6c9" : "#3d4753", "text-halo-color": dark ? "#0d1218" : "#fff", "text-halo-width": 1 } });
  m.addSource("incidents", { type: "geojson", data: incidentGeo() });
  m.addLayer({ id: "inc-pulse", type: "circle", source: "incidents",
    paint: { "circle-radius": 14, "circle-color": ["get", "color"], "circle-opacity": 0.18, "circle-stroke-width": 0 } });
  m.addLayer({ id: "inc", type: "circle", source: "incidents",
    paint: { "circle-radius": 6.5, "circle-color": ["get", "color"], "circle-stroke-color": dark ? "#0d1218" : "#fff", "circle-stroke-width": 2 } });
  m.addLayer({ id: "inc-label", type: "symbol", source: "incidents",
    layout: { "text-field": ["get", "vessel"], "text-size": 11.5, "text-offset": [0, 1.5], "text-font": ["Open Sans Semibold"] },
    paint: { "text-color": ["get", "color"], "text-halo-color": dark ? "#0d1218" : "#fff", "text-halo-width": 1.2 } });
}

function animatePulse() {
  if (R.map?.getLayer("inc-pulse")) {
    R.pulse = (R.pulse + 0.025) % 1;
    R.map.setPaintProperty("inc-pulse", "circle-radius", 8 + R.pulse * 22);
    R.map.setPaintProperty("inc-pulse", "circle-opacity", 0.3 * (1 - R.pulse));
  }
  requestAnimationFrame(animatePulse);
}

async function loadTraffic() {
  try {
    const [v, inc] = await Promise.all([api("/api/vessels"), api("/api/incidents")]);
    R.vessels = v.vessels; R.incidents = inc;
    R.map?.getSource("vessels")?.setData(vesselGeo());
    R.map?.getSource("incidents")?.setData(incidentGeo());
    renderStats();
  } catch { /* transient */ }
}

function renderStats() {
  const counts = {}; R.vessels.forEach((v) => (counts[v.type] = (counts[v.type] || 0) + 1));
  const dark = R.vessels.filter((v) => v.dark).length;
  const merchant = (counts.cargo || 0) + (counts.tanker || 0) + (counts.passenger || 0);
  const chips = [["all", "All", R.vessels.length], ["fishing", "Fishing", (counts.fishing || 0) + (counts.dhow || 0)], ["merchant", "Merchant", merchant], ["dark", "Silent", dark]];
  $("#radar-filters").innerHTML = chips.map(([k, l, n]) => `<button class="chip ${R.filter === k ? "on" : ""}" data-f="${k}">${l}<i>${n}</i></button>`).join("");
  const crit = R.incidents.filter((i) => i.severity === 4).length;
  $("#radar-stats").innerHTML = `
    <div class="stat ${crit ? "alert" : ""}"><small>Open incidents</small><b>${R.incidents.length}</b></div>
    <div class="stat ${dark ? "alert" : ""}"><small>Silent vessels</small><b>${dark}</b></div>`;
}

async function openVessel(mmsi) {
  R.selected = mmsi;
  const d = await api(`/api/vessels/${mmsi}`);
  R.map.getSource("track").setData({ type: "Feature", geometry: { type: "LineString", coordinates: d.track.map(([a, b]) => [b, a]) } });
  const status = d.dark ? `AIS dark · silent ${Math.round(d.age_s / 60)} min` : d.status.replace("_", " ");
  const dotc = d.dark ? "var(--unknown)" : d.status === "in_distress" ? "var(--critical)" : "var(--low)";
  $("#drawer-body").innerHTML = `
    <div class="v-head"><div><small>${esc(VTYPES[d.vtype] || d.vtype)} · ${esc(d.flag)}</small><h2>${esc(d.name)}</h2>
      <small><span class="status-dot" style="background:${dotc}"></span>${esc(status)}</small></div></div>
    <div class="kv">
      <div><small>MMSI</small><b class="mono">${esc(d.mmsi)}</b></div><div><small>Zone</small><b>${esc(d.zone || "–")}</b></div>
      <div><small>Speed</small><b>${d.sog.toFixed(1)} kn</b></div><div><small>Course</small><b>${Math.round(d.cog)}°</b></div>
      <div><small>Position</small><b class="mono" style="font-size:11.5px">${fmtPos(d)}</b></div><div><small>Length</small><b>${d.length_m ? d.length_m + " m" : "–"}</b></div>
      <div><small>Destination</small><b>${esc(d.destination)}</b></div><div><small>Last report</small><b>${ago(d.last_seen)} ago</b></div>
    </div>
    ${d.dark ? `<div class="note crit">Transponder silent for more than 30 minutes at sea. Last track shown; consider a DSC call or aircraft check.</div>` : ""}
    ${d.incident_id ? `<div class="section"><h3>Linked incident</h3><div class="rows"><div class="row click" data-open="${esc(d.incident_id)}"><span class="grow">${esc(d.incident_id)}</span><small>open →</small></div></div></div>` : ""}
    <div class="section"><h3>Track</h3><div class="muted" style="font-size:12.5px">${d.track.length} reports over the last ${Math.round((Date.now() / 1000 - (d.track_start || Date.now() / 1000)) / 3600)} h</div></div>
    ${d.nearby_incidents.length ? `<div class="section"><h3>Incidents within 60 nm</h3><div class="rows">${d.nearby_incidents.map((i) =>
      `<div class="row click" data-open="${esc(i.id)}"><span class="pill ${SEV_BY_LEVEL[i.severity] || "UNKNOWN"}">${SEV_BY_LEVEL[i.severity] || "?"}</span><span class="grow">${esc(i.vessel || i.id)}</span></div>`).join("")}</div></div>` : ""}`;
  $("#drawer").hidden = false;
}

async function openIncidentOnMap(id) {
  const d = await api(`/api/incidents/${id}`);
  const rep = d.report, sev = rep.severity;
  $("#drawer-body").innerHTML = `
    <div class="v-head"><div><small>${esc(d.zone || "")} · ${esc(d.location?.mrcc || "")}</small><h2>${esc(d.vessel || "Unknown vessel")}</h2>
      <span class="pill ${sev}">${sev}</span> <span class="pill outline">${esc(d.status.replace("_", " "))}</span></div></div>
    <div class="kv">
      <div><small>Position</small><b class="mono" style="font-size:11.5px">${fmtPos(d)}</b></div>
      <div><small>Persons</small><b>${esc(rep.fields.pob?.value ?? "–")}</b></div>
      <div style="grid-column:span 2"><small>Nature</small><b>${fmtValue("incident_types", rep.fields.incident_types?.value)}</b></div>
    </div>
    <div class="section"><h3>Ships of opportunity</h3><div class="rows">${(d.nearby_vessels || []).slice(0, 5).map((v) =>
      `<div class="row click" data-vessel="${v.mmsi}"><span class="grow">${esc(v.name)}<br><small>${esc(VTYPES[v.type] || v.type)}</small></span><small class="mono">${v.distance_nm} nm · ${v.eta_min} min</small></div>`).join("") || `<div class="row"><small>No reporting vessels within 30 nm</small></div>`}</div></div>
    <div class="btn-row"><button class="btn primary" data-open="${esc(d.id)}">Open incident</button></div>`;
  $("#drawer").hidden = false;
}

VIEWS.radar = {
  init() {
    R.map = new maplibregl.Map({ container: "map", style: MAP_STYLE[document.documentElement.dataset.theme] || MAP_STYLE.light,
      center: [80.5, 13.5], zoom: 4.3, attributionControl: { compact: true } });
    R.map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
    R.map.addControl(new maplibregl.ScaleControl({ unit: "nautical" }), "bottom-right");
    api("/api/zones").then((z) => { R.zones = z; R.map.getSource("zones")?.setData(z); });
    R.map.on("load", () => { addLayers(); loadTraffic(); animatePulse(); });
    const pointer = (l) => { R.map.on("mouseenter", l, () => (R.map.getCanvas().style.cursor = "pointer")); R.map.on("mouseleave", l, () => (R.map.getCanvas().style.cursor = "")); };
    ["v-ship", "v-dark", "inc"].forEach(pointer);
    R.map.on("click", "v-ship", (e) => openVessel(e.features[0].properties.mmsi));
    R.map.on("click", "v-dark", (e) => openVessel(e.features[0].properties.mmsi));
    R.map.on("click", "inc", (e) => openIncidentOnMap(e.features[0].properties.id));
    $("#drawer-x").onclick = () => { $("#drawer").hidden = true; R.map.getSource("track")?.setData({ type: "FeatureCollection", features: [] }); };
    $("#radar-filters").onclick = (e) => { const b = e.target.closest("[data-f]"); if (!b) return; R.filter = b.dataset.f; R.map.getSource("vessels")?.setData(vesselGeo()); renderStats(); };
    document.addEventListener("click", (e) => { const v = e.target.closest("[data-vessel]"); if (v) { show("radar"); openVessel(v.dataset.vessel); } });
    $("#legend").innerHTML = `<span><i style="background:${VCOLOR.fishing}"></i>Fishing</span><span><i style="background:${VCOLOR.cargo}"></i>Merchant</span>` +
      `<span><i style="border:1.5px solid #a3a8ad"></i>Silent</span><span><i style="background:var(--critical)"></i>Incident</span>`;
    on("theme", (t) => { R.map.setStyle(MAP_STYLE[t], { diff: false }); R.map.once("styledata", () => { addLayers(); }); });
    on("incident", () => loadTraffic());
    R.timer = setInterval(() => S.view === "radar" && loadTraffic(), 10000);
  },
  show(p) { setTimeout(() => R.map?.resize(), 0); if (R.map?.loaded()) loadTraffic(); if (p.mmsi) openVessel(p.mmsi); },
};
