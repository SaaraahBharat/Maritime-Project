/* Call library (recorded calls and uploads), model performance, audit log. */
"use strict";

const C = { current: null, transcript: "", language: "en", report: null };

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
          ${audio ? `<button class="btn" id="btn-asr">Transcribe audio</button>` : ""}
          ${C.language !== "en" ? `<button class="btn ghost" id="btn-tr">Translate to English</button>` : ""}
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
  C.current = null; C.language = "en"; C.transcript = "";
  callDetail(file.name, `uploaded recording · ${(file.size / 1e6).toFixed(1)} MB`, URL.createObjectURL(file));
  $("#call-transcript").innerHTML = `<p class="muted"><span class="spinner"></span> Transcribing…</p>`;
  const form = new FormData(); form.append("file", file); form.append("language", "en"); form.append("indic", "true");
  try {
    const r = await api("/api/transcribe", { method: "POST", form });
    C.transcript = r.transcript; renderTranscript();
    $("#asr-meta").textContent = `ASR ${r.seconds}s · ${r.detected_language} · confidence ${(r.asr_confidence * 100).toFixed(0)}%`;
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
    }).join("")}</div></div>`).join("");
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
