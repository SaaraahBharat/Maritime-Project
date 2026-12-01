/* Call library (recorded calls and uploads), model performance, audit log. */
"use strict";

const C = { current: null, transcript: "", language: "en", report: null, english: null, original: null };
const langName = (c) => { try { return new Intl.DisplayNames(["en"], { type: "language" }).of(c); } catch { return c; } };

async function loadCalls() {
  const lang = $("#lang-filter").value;
  const calls = await api(`/api/calls?limit=120${lang ? "&language=" + lang : ""}`);
  $("#call-list").innerHTML = calls.map((c) => `<div class="item" data-id="${c.id}"><span class="bar" style="background:var(${c.call_type === "MAYDAY" ? "--critical" : "--moderate"})"></span>
    <b>${esc(c.vessel)}</b><time>${c.has_audio ? "audio" : ""}</time><small><span class="lang">${c.language.toUpperCase()}</span>${c.call_type} · ${esc(c.style)}</small></div>`).join("");
}

function callDetail(title, meta, audio) {
  $("#call-detail").innerHTML = `
    <div class="d-head"><div><h2>${esc(title)}</h2><div class="meta">${meta}</div></div></div>
    <div class="grid2"><div>
      <div class="card"><div class="card-head"><h3>Transcript</h3><span id="asr-meta" class="muted mono" style="font-size:11.5px"></span></div>
        ${audio ? `<audio controls src="${audio}"></audio>` : ""}
        <div class="transcript" id="call-transcript"></div>
        <div class="btn-row">
          ${audio && C.current ? `<button class="btn" id="btn-asr">Transcribe audio</button>` : ""}
          <button class="btn ghost" id="btn-tr"${C.language !== "en" ? "" : " hidden"}>Translate to English</button>
          <label class="toggle"><input type="checkbox" id="use-llm"> LLM assist</label>
          <button class="btn primary" id="btn-extract">Analyse call</button>
        </div></div>
    </div><div id="call-report"></div></div>`;
  renderTranscript();
}

function renderTranscript(ents) { $("#call-transcript").innerHTML = highlight(C.transcript, ents); }

async function openCall(id) {
  $$("#call-list .item").forEach((el) => el.classList.toggle("on", el.dataset.id === id));
  const d = await api(`/api/calls/${id}`);
  C.current = id; C.transcript = d.transcript; C.language = d.language;
  callDetail(d.gold.vessel.name, `<span class="mono">${esc(id)}</span> · ${d.language.toUpperCase()} · ${esc(d.style)}${d.snr_db != null ? ` · SNR ${d.snr_db.toFixed(0)} dB` : ""}`, d.audio);
}

async function runAsr() {
  const b = $("#btn-asr"); b.disabled = true; b.innerHTML = `<span class="spinner"></span> Transcribing`;
  try {
    const r = await api(`/api/calls/${C.current}/transcribe`, { method: "POST" });
    C.transcript = r.transcript; renderTranscript();
    $("#asr-meta").textContent = `ASR ${r.seconds}s · confidence ${(r.asr_confidence * 100).toFixed(0)}%${r.indic ? " · Indic Whisper" : ""}`;
  } catch (x) { toast(x.message, "WARNING"); }
  b.disabled = false; b.textContent = "Transcribe audio";
}

async function runTranslate() {
  if (C.english) { // uploads: the English version came with the transcript; toggle between the two
    const showingEn = C.transcript === C.english;
    C.transcript = showingEn ? C.original : C.english; renderTranscript();
    $("#btn-tr").textContent = showingEn ? "Translate to English" : `Show original (${langName(C.language)})`;
    return;
  }
  const b = $("#btn-tr"); b.disabled = true; b.innerHTML = `<span class="spinner"></span> Translating`;
  try { const r = await api("/api/translate", { method: "POST", body: { text: C.transcript, language: C.language } }); C.transcript = r.text; renderTranscript(); }
  catch (x) { toast(x.message, "WARNING"); }
  b.disabled = false; b.textContent = "Translate to English";
}

async function runExtract() {
  const b = $("#btn-extract"); b.disabled = true; b.innerHTML = `<span class="spinner"></span> Analysing`;
  try {
    const rep = await api("/api/extract", { method: "POST", body: { transcript: C.transcript, language: C.language, llm: $("#use-llm").checked } });
    C.report = rep; renderTranscript(rep.entities);
    const editable = S.user.permissions.some((p) => p.startsWith("edit_"));
    $("#call-report").innerHTML = `
      <div class="card"><div class="card-head"><h3>Extraction</h3><span class="pill ${rep.severity}">${rep.severity}</span></div>${factsHtml(rep, false)}${notesHtml(rep, null)}</div>
      <div class="card"><div class="card-head"><h3>Severity</h3><span class="muted mono" style="font-size:11.5px">${rep.seconds}s</span></div>${severityHtml(rep)}</div>
      ${editable ? `<div class="btn-row"><button class="btn primary" id="btn-open-inc">Open as incident</button></div>` : ""}`;
  } catch (x) { toast(x.message, "WARNING"); }
  b.disabled = false; b.textContent = "Analyse call";
}

async function createIncident() {
  try {
    const inc = await api("/api/incidents", { method: "POST", body: { transcript: C.transcript, report: C.report, source: C.current ? "library:" + C.current : "upload" } });
    toast(`Incident ${inc.id} opened in ${inc.zone || "no zone"}`);
    show("incidents", { id: inc.id });
  } catch (x) { toast(x.message, "WARNING"); }
}

async function upload(file) {
  C.current = null; C.language = "en"; C.transcript = ""; C.english = null; C.original = null;
  callDetail(file.name, `uploaded recording · ${(file.size / 1e6).toFixed(1)} MB`, URL.createObjectURL(file));
  $("#call-transcript").innerHTML = `<p class="muted"><span class="spinner"></span> Detecting the language and transcribing…</p>`;
  const form = new FormData(); form.append("file", file); form.append("language", "auto"); form.append("indic", "true");
  try {
    const r = await api("/api/transcribe", { method: "POST", form });
    C.language = r.detected_language; C.original = r.transcript; C.english = r.english;
    C.transcript = r.english || r.transcript; renderTranscript();
    const b = $("#btn-tr");
    if (r.english) { b.hidden = false; b.textContent = `Show original (${langName(r.detected_language)})`; }
    $("#asr-meta").textContent = `ASR ${r.seconds}s · ${langName(r.detected_language)}${r.english ? " · translated to English" : ""} · confidence ${(r.asr_confidence * 100).toFixed(0)}%`;
  } catch (x) { $("#call-transcript").innerHTML = `<p class="error">${esc(x.message)}</p>`; }
}

VIEWS.calls = {
  init() {
    $("#lang-filter").onchange = loadCalls;
    $("#call-list").onclick = (e) => { const it = e.target.closest("[data-id]"); if (it) openCall(it.dataset.id); };
    $("#upload").onchange = (e) => e.target.files[0] && upload(e.target.files[0]);
    $("#call-detail").addEventListener("click", (e) => {
      if (e.target.closest("#btn-asr")) runAsr();
      if (e.target.closest("#btn-tr")) runTranslate();
      if (e.target.closest("#btn-extract")) runExtract();
      if (e.target.closest("#btn-open-inc")) createIncident();
    });
    loadCalls();
  },
};

/* --- small inline SVG line chart (offline, theme-aware) --- */
function lineChart({ series, xlabel = "", ylabel = "", markers = [], height = 220, ymin, ymax }) {
  const W0 = 560, H = height, L = 46, R = 12, T = 12, B = 34;
  const xs = series.flatMap((s) => s.points.map((p) => p[0])), ys = series.flatMap((s) => s.points.flatMap((p) => [p[1], p[2] ?? p[1], p[3] ?? p[1]]));
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const y0 = ymin ?? Math.min(...ys), y1 = ymax ?? Math.max(...ys);
  const sx = (x) => L + ((x - x0) / (x1 - x0 || 1)) * (W0 - L - R), sy = (y) => T + (1 - (y - y0) / (y1 - y0 || 1)) * (H - T - B);
  const ticks = (a, b, n) => [...Array(n + 1)].map((_, i) => a + ((b - a) * i) / n);
  const fmt = (v) => (Math.abs(v) >= 100 ? Math.round(v) : Math.abs(v) >= 10 ? v.toFixed(0) : v.toFixed(2));
  let g = ticks(y0, y1, 4).map((v) => `<line x1="${L}" x2="${W0 - R}" y1="${sy(v)}" y2="${sy(v)}" class="grid"/><text x="${L - 6}" y="${sy(v) + 4}" text-anchor="end">${fmt(v)}</text>`).join("");
  g += ticks(x0, x1, 5).map((v) => `<text x="${sx(v)}" y="${H - B + 16}" text-anchor="middle">${fmt(v)}</text>`).join("");
  const band = series.filter((s) => s.points[0].length > 2).map((s) =>
    `<path d="M${s.points.map((p) => `${sx(p[0])},${sy(p[2])}`).join("L")}L${[...s.points].reverse().map((p) => `${sx(p[0])},${sy(p[3])}`).join("L")}Z" fill="${s.color}" opacity=".15"/>`).join("");
  const lines = series.map((s) => `<path d="M${s.points.map((p) => `${sx(p[0])},${sy(p[1])}`).join("L")}" fill="none" stroke="${s.color}" stroke-width="2"/>`).join("");
  const mk = markers.map((m) => `<line x1="${sx(m.x)}" x2="${sx(m.x)}" y1="${T}" y2="${H - B}" stroke="${m.color}" stroke-dasharray="4 3"/><text x="${sx(m.x) + 4}" y="${T + 12}" fill="${m.color}">${esc(m.label)}</text>`).join("");
  const legend = series.map((s) => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join("");
  return `<div class="chart"><svg viewBox="0 0 ${W0} ${H}" role="img">${g}${band}${lines}${mk}
    <text x="${(L + W0 - R) / 2}" y="${H - 4}" text-anchor="middle" class="axis">${esc(xlabel)}</text>
    <text x="12" y="${(T + H - B) / 2}" text-anchor="middle" class="axis" transform="rotate(-90 12 ${(T + H - B) / 2})">${esc(ylabel)}</text></svg>
    <div class="chart-legend">${legend}</div></div>`;
}

async function experimentsHtml() {
  let html = "";
  try {
    const rep = await api("/api/report/active_learning");
    const pts = (c) => c.labels.map((l, i) => [l, c.mean[i], c.lo[i], c.hi[i]]);
    const block = (a) => {
      const d = a.curves["uncertainty+diversity"], u = a.curves.uncertainty, r = a.curves.random, w = a.curves["warm start"];
      const vs = (k) => { const x = a.final_f1?.[k]; return x == null ? "–" : x.toFixed(3); };
      return `<div class="xp">${lineChart({ series: [
          ...(w ? [{ name: `Random first ${a.warm_start_labels}, then least certain + diverse`, color: cssVar("--accent-2"), points: pts(w) }] : []),
          ...(d ? [{ name: "Least certain, diverse calls", color: cssVar("--accent"), points: pts(d) }] : []),
          { name: "Least certain calls only", color: cssVar("--high"), points: pts(u) },
          { name: "Random calls", color: cssVar("--muted"), points: pts(r) }], xlabel: "operator labels", ylabel: "incident macro-F1" })}
        <div class="xp-text"><p><b>${esc(a.pool_distribution || "")}</b> pool of ${a.pool} calls, scored on ${a.test_n} test calls.</p>
          <p>Final macro-F1 after ${r.labels[r.labels.length - 1]} labels: warm start <b>${vs("warm start")}</b> · diverse uncertainty <b>${vs("uncertainty+diversity")}</b> ·
          uncertainty only <b>${vs("uncertainty")}</b> · random <b>${vs("random")}</b> (full pool ${a.full_pool_macro_f1}).</p>
          ${a.warm_start_gain_over_random_after_switch != null ? `<p>Warm start vs random after the switch: <b>${a.warm_start_gain_over_random_after_switch >= 0 ? "+" : ""}${a.warm_start_gain_over_random_after_switch}</b> F1 on average.</p>` : ""}
        </div></div>`;
    };
    const order = ["skewed", "balanced"].filter((k) => rep[k]);
    const blocks = order.length ? order.map((k) => block(rep[k])).join("") : block(rep);
    html += `<div class="perf-group"><h3>Learning from operator corrections (active learning)</h3>${blocks}
      <p class="muted" style="font-size:12.5px;max-width:900px">Every field an operator corrects is a training label. The question is which calls to ask about.
      Operator corrections are simulated by revealing the gold label of each queried call; 3 seeds, 95% bands.
      Pure uncertainty sampling suffers from sampling bias with a small seed set (it keeps picking odd, garbled calls); clustering the uncertain
      candidates restores diversity, and a warm start of random labels gives the model an uncertainty estimate worth trusting.</p></div>`;
  } catch { /* not generated */ }
  try {
    const m = await api("/api/report/monitoring"), sh = m.setup.shift_at_call;
    const roll = m.stream_mean_conf_rolling20.map((v, i) => [i + 20, v]);
    const cus = m.cusum.path.map((v, i) => [i, v]);
    const mk = [{ x: sh, label: "noisy site starts", color: cssVar("--high") }];
    const mk2 = [...mk, ...(m.cusum.alarm_at_call != null ? [{ x: m.cusum.alarm_at_call, label: "alarm", color: cssVar("--critical") }] : [])];
    html += `<div class="perf-group"><h3>Model monitoring (drift detection)</h3><div class="xp">
      ${lineChart({ series: [{ name: "mean field confidence (rolling 20 calls)", color: cssVar("--accent-2"), points: roll }], markers: mk, xlabel: "call", ylabel: "confidence" })}
      ${lineChart({ series: [{ name: "CUSUM statistic (alarm above 5)", color: cssVar("--critical"), points: cus }], markers: mk2, xlabel: "call", ylabel: "CUSUM", ymin: 0 })}
      </div><table class="xp-table"><thead><tr><th>Signal</th><th>PSI clean</th><th>PSI noisy</th><th>KS p clean</th><th>KS p noisy</th></tr></thead><tbody>
      ${m.drift_table.map((t) => `<tr><td>${esc(t.signal.replaceAll("_", " "))}</td><td>${t.psi_clean}</td><td class="${t.psi_noisy > 0.25 ? "bad" : ""}">${t.psi_noisy}</td><td>${t.ks_p_clean}</td><td class="${t.ks_p_noisy < 0.01 ? "bad" : ""}">${t.ks_p_noisy}</td></tr>`).join("")}
      </tbody></table>
      <p class="muted" style="font-size:12.5px">CUSUM raised the alarm ${m.cusum.delay_calls ?? "–"} calls after the switch${m.cusum.false_alarm ? " (false alarm before it)" : ""}, without any labels.
      Meanwhile severity accuracy fell from ${m.severity_accuracy.clean_window} to ${m.severity_accuracy.noisy_window} (calibration error ${m.calibration_ece.clean_window} → ${m.calibration_ece.noisy_window}):
      the label-free alarm flags the problem before verified labels could measure it.</p>
      <div id="live-monitor"></div></div>`;
  } catch { /* not generated */ }
  html += `<div class="perf-group"><h3>Bayesian search planning</h3><p class="muted" style="font-size:12.5px;max-width:760px">
    Open any rescue incident: the drift cloud becomes a probability map. Each unsuccessful search leg lowers the probability inside the searched box
    by the probability of detection (POD = 1 − e<sup>−W/S</sup>, sweep width over track spacing) and renormalises the rest (Bayes' rule);
    the next box is the one that adds the most probability of success. Units on scene fly these legs automatically on the Watch screen.</p></div>`;
  return html;
}

async function liveMonitor() {
  try {
    const s = await api("/api/monitoring");
    if (!s.available) return;
    $("#live-monitor").innerHTML = `<p style="font-size:12.5px;margin-top:10px"><b>Live:</b> ${s.calls} calls in the store
      (${Object.entries(s.languages).map(([k, v]) => `${esc(LANG_NAME[k] || k)} ${v}`).join(", ") || "none"}).
      ${s.enough_data ? (s.drift ? `<span class="pill CRITICAL">drift detected</span>` : `<span class="pill LOW">no drift</span>`) : `<span class="muted">needs 30+ calls for a reliable test</span>`}</p>`;
  } catch { /* offline */ }
}

/* --- model performance --- */
VIEWS.performance = {
  async init() {
    const cards = await api("/api/metrics");
    const groups = {};
    cards.forEach((c) => (groups[c.group] = groups[c.group] || []).push(c));
    const num = (v, unit) => (typeof v === "number" ? (Math.abs(v) < 1.5 && !Number.isInteger(v) ? v.toFixed(3) : v.toLocaleString()) : esc(v)) + (unit ? `<small style="font-size:13px"> ${esc(unit)}</small>` : "");
    $("#perf").innerHTML = Object.entries(groups).map(([g, cs]) => `<div class="perf-group"><h3>${esc(g)}</h3><div class="perf-cards">${cs.map((c) => {
      let delta = "";
      const lowerBetter = /error|WER|CER|ECE|under-triage|rated LOW|km|nm\b/i.test(c.title + " " + (c.note || ""));
      if (typeof c.value === "number" && typeof c.baseline === "number") {
        const d = c.value - c.baseline, good = lowerBetter ? d <= 0 : d >= 0;
        delta = `vs ${num(c.baseline)} baseline <em class="${good ? "up" : "down"}">${d >= 0 ? "+" : ""}${Math.abs(d) < 1.5 && !Number.isInteger(d) ? d.toFixed(3) : d}</em>`;
      }
      const ci = Array.isArray(c.ci) ? `${(+c.ci[0]).toFixed(3)}–${(+c.ci[1]).toFixed(3)}` : c.ci;
      return `<div class="pcard"><div class="t">${esc(c.title)}</div><div class="v">${num(c.value, c.unit)}</div><div class="b">${delta}${ci ? `${delta ? " · " : ""}95% CI ${esc(ci)}` : ""}</div><div class="n">${esc(c.note || "")}</div></div>`;
    }).join("")}</div></div>`).join("") + await experimentsHtml();
    liveMonitor();
  },
};

/* --- audit --- */
VIEWS.audit = {
  async show() {
    try {
      const r = await api("/api/audit?limit=200");
      $("#audit").innerHTML = `<div class="chain"><span class="pill ${r.verify.ok ? "LOW" : "CRITICAL"}">${r.verify.ok ? "chain intact" : "tampering detected"}</span>
        <span class="muted">${r.verify.entries} entries, each SHA-256 hash covers the previous one${r.verify.ok ? "" : ` · broken at #${r.verify.broken_at}`}</span></div>
        <table><thead><tr><th>#</th><th>Time (UTC)</th><th>User</th><th>Action</th><th>Target</th><th>Details</th></tr></thead><tbody>${r.entries.map((e) =>
          `<tr><td class="mono">${e.id}</td><td class="mono">${new Date(e.ts * 1000).toISOString().slice(5, 19).replace("T", " ")}</td><td>${esc(e.username)}</td><td>${esc(e.action)}</td><td class="mono">${esc(e.target)}</td><td class="p">${esc(e.payload)}</td></tr>`).join("")}</tbody></table>`;
    } catch (x) { $("#audit").innerHTML = `<div class="empty">${esc(x.message)}</div>`; }
  },
};
