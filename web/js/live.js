/* Live call: streaming transcript, fields filling in as they are spoken, latency metrics. */
"use strict";

const L = { ws: null, src: "replay", mode: "audio", t: 0, clock: null, mic: null, lastFields: {} };

function liveFields(rep) {
  const f = rep.fields || {};
  const keys = ["vessel_name", "position", "pob", "incident_types", "mmsi", "relayed_by"].filter((k) => f[k] || ["vessel_name", "position", "pob", "incident_types"].includes(k));
  $("#live-fields").innerHTML = keys.map((k) => {
    const v = f[k], val = v ? fmtValue(k, v.value) : null, fresh = v && L.lastFields[k] !== val;
    L.lastFields[k] = val;
    return `<div class="fact ${v ? "" : "missing"} ${fresh ? "fresh" : ""}"><small>${FIELD_LABEL[k]}</small><b>${v ? esc(val) : "waiting…"}</b>
      <span class="conf">${v ? Math.round(v.confidence * 100) + "%" : ""}</span></div>`;
  }).join("");
  const sev = rep.severity || "UNKNOWN";
  $("#live-sev").innerHTML = `<span class="pill ${sev}">${sev}</span>`;
  $("#live-notes").innerHTML = notesHtml(rep, null);
}

function liveMetrics(m) {
  const fmt = (x) => (x == null ? "–" : x.toFixed(1) + " s");
  $("#live-metrics").innerHTML = `
    <div><small>First words</small><b>${fmt(m.first_text)}</b></div>
    <div><small>Position</small><b>${fmt(m.position)}</b></div>
    <div><small>Alert raised</small><b>${fmt(m.alert)}</b></div>
    <div><small>Field changes</small><b>${m.flips ?? 0}</b></div>`;
}

function appendLine(ev) {
  const box = $("#live-transcript");
  let p = box.querySelector("p.partial");
  if (ev.type === "partial") {
    if (!p) { p = document.createElement("p"); p.className = "partial"; box.appendChild(p); }
    p.innerHTML = `<span class="t">${ev.t.toFixed(1)}</span><span class="spk ${ev.speaker}">${ev.speaker}</span>${esc(ev.text)}`;
  } else {
    if (!p) { p = document.createElement("p"); box.appendChild(p); }
    p.className = "";
    p.innerHTML = `<span class="t">${ev.t.toFixed(1)}</span><span class="spk ${ev.speaker}">${ev.speaker}</span>${esc(ev.text)}`;
  }
  box.scrollTop = box.scrollHeight;
}

function stopLive() {
  if (L.ws) { try { L.ws.send("end"); } catch { /* closed */ } L.ws.close(); L.ws = null; }
  if (L.mic) { L.mic.proc.disconnect(); L.mic.ctx.close(); L.mic.stream.getTracks().forEach((t) => t.stop()); L.mic = null; }
  $("#mic-meter").hidden = true;
  clearInterval(L.clock);
  $("#live-start").disabled = false; $("#live-stop").disabled = true;
}

async function startMic(ws) {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
  const ctx = new AudioContext();
  const srcNode = ctx.createMediaStreamSource(stream);
  const proc = ctx.createScriptProcessor(4096, 1, 1);
  const ratio = ctx.sampleRate / 16000;
  let pending = [];
  proc.onaudioprocess = (e) => {
    const x = e.inputBuffer.getChannelData(0), n = Math.floor(x.length / ratio), y = new Float32Array(n);
    let ss = 0; for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
    const meter = $("#mic-meter i"); if (meter) meter.style.width = Math.min(100, Math.sqrt(ss / x.length) * 800) + "%";
    for (let i = 0; i < n; i++) y[i] = x[Math.floor(i * ratio)];
    pending.push(y);
    const total = pending.reduce((s, a) => s + a.length, 0);
    if (total >= 8000 && ws.readyState === 1) { // 0.5 s frames
      const out = new Float32Array(total); let o = 0;
      pending.forEach((a) => { out.set(a, o); o += a.length; });
      ws.send(out.buffer); pending = [];
    }
  };
  srcNode.connect(proc); proc.connect(ctx.destination);
  L.mic = { stream, ctx, proc };
  $("#mic-meter").hidden = false;
}

async function startLive() {
  stopLive();
  $("#live-transcript").innerHTML = ""; $("#live-fields").innerHTML = ""; $("#live-notes").innerHTML = ""; $("#live-sev").innerHTML = "";
  L.lastFields = {};
  const m = { first_text: null, position: null, alert: null, flips: 0 };
  liveMetrics(m);
  const q = new URLSearchParams({ speed: $("#live-speed").value, loss: $("#f-loss").value, jitter_ms: $("#f-jit").value, delay_ms: $("#f-del").value });
  if (L.src === "mic") { q.set("mode", "mic"); q.set("language", $("#live-lang").value); }
  else { q.set("mode", L.mode); q.set("call_id", $("#live-call").value); }
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/live?${q}`);
  ws.binaryType = "arraybuffer";
  L.ws = ws;
  ws.onopen = () => ws.send(JSON.stringify({ token: S.token }));
  const t0 = performance.now();
  L.clock = setInterval(() => ($("#live-clock").textContent = ((performance.now() - t0) / 1000).toFixed(1) + " s"), 100);
  $("#live-start").disabled = true; $("#live-stop").disabled = false;
  ws.onmessage = async (msg) => {
    const ev = JSON.parse(msg.data);
    if (ev.type === "ready" && ev.mode === "mic") {
      try { await startMic(ws); toast("Microphone live: speak a distress call"); } catch (x) { toast("Microphone unavailable: " + x.message, "WARNING"); stopLive(); }
    }
    if (ev.type === "partial" || ev.type === "final") { if (m.first_text == null) m.first_text = ev.t; appendLine(ev); }
    if (ev.type === "report") {
      if (m.position == null && ev.report.fields.position) m.position = ev.t;
      if (m.alert == null && (ev.alerts || []).some((a) => ["URGENT", "DISTRESS"].includes(a.level))) m.alert = ev.t;
      liveFields(ev.report);
      L.incident = ev.incident_id;
    }
    if (ev.type === "done") {
      m.flips = Object.values(ev.metrics.field_flip_flops || {}).reduce((a, b) => a + b, 0);
      toast(`Call ended · incident ${ev.incident_id || "not created"}`);
      if (ev.incident_id) $("#live-fields").insertAdjacentHTML("afterend", `<div class="btn-row"><button class="btn primary" data-open="${esc(ev.incident_id)}">Open incident ${esc(ev.incident_id)}</button></div>`);
      stopLive();
    }
    if (ev.type === "error") { toast(ev.message, "WARNING"); stopLive(); }
    liveMetrics(m);
  };
  ws.onclose = () => { clearInterval(L.clock); $("#live-start").disabled = false; $("#live-stop").disabled = true; };
}

VIEWS.live = {
  async init() {
    const calls = await api("/api/calls?audio_only=true&limit=80");
    $("#live-call").innerHTML = calls.map((c) => `<option value="${c.id}">${c.language.toUpperCase()} · ${esc(c.vessel)} · ${c.call_type}${c.has_audio ? " · audio" : ""}</option>`).join("");
    const seg = (id, key) => ($(id).onclick = (e) => { const b = e.target.closest("button"); if (!b) return; $$(id + " button").forEach((x) => x.classList.toggle("on", x === b)); L[key] = b.dataset.v;
      const mic = L.src === "mic";
      $("#live-call").hidden = mic; $("#live-lang").hidden = !mic;
      ["#live-mode", "#live-speed"].forEach((s) => ($(s).closest(".seg, label").hidden = mic)); $(".faults").hidden = mic;
      $("#live-hint").textContent = mic
        ? "Microphone: pick the language you will speak, press Start and allow the microphone. Speak a distress call (vessel name, position, what happened, persons on board), then pause for a second: each sentence appears after the pause. Press Stop to end the call."
        : "Recorded call: press Start to play a stored distress call as if it were arriving live on the radio. The system transcribes it and fills the fields while it plays. To speak yourself, choose Microphone."; });
    seg("#live-source", "src"); seg("#live-mode", "mode");
    const bind = (id, out, f) => ($(id).oninput = () => ($(out).textContent = f($(id).value)));
    bind("#f-loss", "#f-loss-v", (v) => Math.round(v * 100) + "%"); bind("#f-jit", "#f-jit-v", (v) => v + " ms"); bind("#f-del", "#f-del-v", (v) => v + " ms");
    $("#live-start").onclick = startLive; $("#live-stop").onclick = stopLive;
    liveMetrics({});
  },
};
