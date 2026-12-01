"""Real-time call processing.

Audio arrives in small frames (a live radio/satellite line, the browser microphone,
or a recorded call replayed at 1x speed). The stream is processed incrementally:

  frames -> energy VAD -> rolling window ASR (partial text) -> end of utterance
         -> final text -> extraction on the transcript so far -> incident + alerts

Every event carries `t` (seconds since the call started), so the client and the
test harness can measure time-to-first-text, time-to-position and time-to-alert.

Modes
* text  : replays a transcript word by word at speaking rate (no ASR; deterministic, fast)
* audio : replays a recorded call's audio through streaming ASR, with optional packet
          loss / jitter / satellite delay to test robustness
* mic   : the client sends 16 kHz float32 PCM frames over the WebSocket
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
from dataclasses import dataclass, field

import numpy as np

SR = 16000
FRAME_S = 0.5
PARTIAL_EVERY_S = 2.0
END_SILENCE_S = 0.8
MAX_UTTERANCE_S = 20.0


@dataclass
class CallMetrics:
    t0: float = field(default_factory=time.perf_counter)
    first_text: float | None = None
    first_position: float | None = None
    first_alert: float | None = None
    first_severity_high: float | None = None
    flip_flops: dict = field(default_factory=dict)
    last_values: dict = field(default_factory=dict)
    asr_seconds: float = 0.0
    audio_seconds: float = 0.0
    frames_dropped: int = 0
    partials_shed: bool = False

    def now(self) -> float:
        return round(time.perf_counter() - self.t0, 2)

    def observe(self, report: dict, alerts: list[dict]) -> None:
        t = self.now()
        f = report.get("fields", {})
        if self.first_position is None and "position" in f:
            self.first_position = t
        if self.first_alert is None and any(a["level"] in ("URGENT", "DISTRESS") for a in alerts):
            self.first_alert = t
        if self.first_severity_high is None and report.get("severity") in ("HIGH", "CRITICAL"):
            self.first_severity_high = t
        for k, v in f.items():
            val = json.dumps(v.get("value"), sort_keys=True)
            if k in self.last_values and self.last_values[k] != val:
                self.flip_flops[k] = self.flip_flops.get(k, 0) + 1
            self.last_values[k] = val

    def summary(self) -> dict:
        return {"time_to_first_text_s": self.first_text, "time_to_position_s": self.first_position,
                "time_to_alert_s": self.first_alert, "time_to_high_severity_s": self.first_severity_high,
                "field_flip_flops": self.flip_flops, "frames_dropped": self.frames_dropped, "partials_shed": self.partials_shed,
                "real_time_factor": round(self.asr_seconds / self.audio_seconds, 3) if self.audio_seconds else None,
                "duration_s": self.now()}


class LiveCall:
    """Holds the growing transcript and turns it into report/incident events."""

    def __init__(self, send, user: dict, language: str = "en", incident_id: str | None = None):
        self.send, self.user, self.language = send, user, language
        self.lines: list[str] = []
        self.native_lines: list[str] = []
        self.metrics = CallMetrics()
        self.incident_id = incident_id
        self._extract_lock = asyncio.Lock()

    @property
    def transcript(self) -> str:
        return "\n".join(self.lines)

    async def partial(self, speaker: str, text: str) -> None:
        if self.metrics.first_text is None and text.strip():
            self.metrics.first_text = self.metrics.now()
        await self.send({"type": "partial", "speaker": speaker, "text": text, "t": self.metrics.now()})

    async def final(self, speaker: str, text: str, extract: bool = True, native: str | None = None,
                    language: str | None = None) -> None:
        """text feeds extraction (English for code-mixed Indian-language calls);
        native is the caller's own words, kept for the record and shown to the operator."""
        if not text.strip():
            return
        if self.metrics.first_text is None:
            self.metrics.first_text = self.metrics.now()
        self.lines.append(f"{speaker}: {text.strip()}")
        self.native_lines.append(f"{speaker}: {(native or text).strip()}")
        await self.send({"type": "final", "speaker": speaker, "text": text.strip(), "native": native,
                         "language": language, "t": self.metrics.now()})
        if extract:  # the MRCC reply can carry the vessel name ("Blue Heron, MRCC Mumbai")
            await self.extract()

    async def extract(self) -> None:
        from mdi.api import pipe
        from mdi.ops import incidents

        async with self._extract_lock:
            transcript = self.transcript
            rep = await asyncio.to_thread(pipe().extract, transcript)
            j = rep.to_json()
            extra = {"language": self.language}
            if any(a != b for a, b in zip(self.native_lines, self.lines)):
                extra["native_transcript"] = "\n".join(self.native_lines)
            inc = await asyncio.to_thread(incidents.upsert, j, transcript, self.user["username"],
                                          self.incident_id, "live", True, extra)
            self.incident_id = inc["id"]
            new_alerts = inc.get("alerts", [])
            self.metrics.observe(j, new_alerts)
            await self.send({"type": "report", "report": j, "incident_id": inc["id"], "zone": inc.get("zone"),
                             "region": inc.get("region"), "alerts": new_alerts, "t": self.metrics.now()})

    async def done(self) -> dict:
        m = self.metrics.summary()
        await self.send({"type": "done", "metrics": m, "incident_id": self.incident_id, "t": self.metrics.now()})
        return m


# --- replay: transcript ------------------------------------------------------------

async def replay_text(call: LiveCall, transcript: str, words_per_s: float = 2.6, speed: float = 1.0) -> dict:
    for line in transcript.splitlines():
        if ":" not in line:
            continue
        speaker, text = line.split(":", 1)
        words, shown = text.split(), []
        for w in words:
            shown.append(w)
            await call.partial(speaker, " ".join(shown))
            await asyncio.sleep(1 / (words_per_s * speed))
        await call.final(speaker, text)
        await asyncio.sleep(0.4 / speed)  # radio turn-around
    return await call.done()


# --- streaming ASR -------------------------------------------------------------------

class StreamingRecognizer:
    """Energy VAD + rolling-window Whisper: partial text while speaking, final at end of utterance."""

    def __init__(self, language: str = "en", size: str = "small", final_size: str = "small", ptt: bool = False):
        """ptt=True: push-to-talk radio, one transmission = one utterance (the end of the
        transmission, not silence, closes it); background noise never fools the cut."""
        self.ptt = ptt
        self.language, self.size, self.final_size = language, size, final_size
        self.buf = np.zeros(0, dtype=np.float32)
        self.silence_s = 0.0
        self.since_partial = 0.0
        self.noise_floor = 1e-3
        self.partials = True  # switched off automatically if partial ASR cannot keep up

    def recognise(self, audio: np.ndarray) -> tuple[str, str | None]:
        """Final text for one utterance: (text for extraction, native-script text or None).

        Code-mixed Indian radio speech ("Sagar Rani படகு, position one three degrees...") breaks
        single-language ASR: an Indic model drops the English numbers, an English model with a
        domain prompt can invent them. Two passes without the prompt: the caller's language for
        the record, and English, which carries the numbers and names and translates the rest.
        """
        if self.language != "en":
            text, native = self._two_pass(audio)
            return _drop_hallucination(text), (native and _drop_hallucination(native)) or native
        return _drop_hallucination(self._asr(audio, self.final_size)), None

    def _two_pass(self, audio: np.ndarray) -> tuple[str, str | None]:
        from mdi.ops.languages import whisper_code
        from mdi.speech import transcribe

        wc = whisper_code(self.language)
        native = transcribe(audio, wc, size=self.final_size, prompt=None, fast=True)["text"] if wc else None
        english = transcribe(audio, "en", size=self.final_size, prompt=None, guard=True)["text"]
        if not _drop_hallucination(english):  # the guard can suppress deliberate repeats ("Affirmative, affirmative")
            english = transcribe(audio, "en", size=self.final_size, prompt=None)["text"]
        return english, native

    def _asr(self, audio: np.ndarray, size: str) -> str:
        from mdi.speech import transcribe

        lang = self.language
        # Indic Whisper is far more accurate but ~3x slower on CPU: opt in for live use (MDI_LIVE_INDIC=1)
        indic = os.environ.get("MDI_LIVE_INDIC") == "1" and lang in ("hi", "ta", "ml") and size == self.final_size
        from mdi.ops.languages import whisper_code

        lang = whisper_code(lang) or "en" if lang != "en" else lang
        return transcribe(audio, lang, size=size, indic=indic)["text"]

    def push(self, frame: np.ndarray) -> list[tuple[str, float]]:
        """Add a frame; returns work to do: ('partial', seconds) or ('final', seconds)."""
        rms = float(np.sqrt(np.mean(frame ** 2)) + 1e-9)
        speech = rms > max(3 * self.noise_floor, 0.004)  # laptop mics after noise suppression are quiet
        if not speech:
            self.noise_floor = 0.95 * self.noise_floor + 0.05 * rms
        dur = len(frame) / SR
        jobs = []
        if speech or len(self.buf):
            self.buf = np.concatenate([self.buf, frame])
            self.since_partial += dur
        self.silence_s = 0.0 if speech else self.silence_s + dur
        buf_s = len(self.buf) / SR
        if not self.ptt and len(self.buf) and (self.silence_s >= END_SILENCE_S or buf_s >= MAX_UTTERANCE_S):
            jobs.append(("final", buf_s))
        elif speech and self.since_partial >= PARTIAL_EVERY_S:
            jobs.append(("partial", buf_s))
            self.since_partial = 0.0
        return jobs

    def take(self) -> np.ndarray:
        audio, self.buf, self.since_partial = self.buf, np.zeros(0, dtype=np.float32), 0.0
        return audio


async def stream_frames(call: LiveCall, frames, speaker: str, rec: StreamingRecognizer) -> None:
    """Consume an async iterator of float32 frames for one speaker."""
    async for frame in frames:
        call.metrics.audio_seconds += len(frame) / SR
        for kind, _ in rec.push(frame):
            t = time.perf_counter()
            if kind == "partial":
                if not rec.partials or rec.language != "en":  # load shedding: partials fell behind real time on this machine
                    continue
                text = await asyncio.to_thread(rec._asr, rec.buf[-8 * SR:].copy(), rec.size)
                await call.partial(speaker, text)
                if time.perf_counter() - t > PARTIAL_EVERY_S * 0.75:
                    rec.partials = False
                    call.metrics.partials_shed = True
            else:
                text, native = await asyncio.to_thread(rec.recognise, rec.take())
                await call.final(speaker, text, native=native, language=rec.language)
            call.metrics.asr_seconds += time.perf_counter() - t
    if len(rec.buf):
        t = time.perf_counter()
        text, native = await asyncio.to_thread(rec.recognise, rec.take())
        call.metrics.asr_seconds += time.perf_counter() - t
        await call.final(speaker, text, native=native, language=rec.language)


async def _file_frames(path: str, call: LiveCall, speed: float, loss: float, jitter_ms: float, delay_ms: float,
                       rng: random.Random):
    """A recorded turn as a live stream: 0.5 s frames at real time, with simulated network faults."""
    from mdi.speech import load_audio

    audio = load_audio(path, SR)
    if delay_ms:
        await asyncio.sleep(delay_ms / 1000 / speed)  # satellite hop: ~250-600 ms one way
    n = int(FRAME_S * SR)
    for i in range(0, len(audio), n):
        frame = audio[i:i + n]
        await asyncio.sleep(max(0.0, FRAME_S + rng.gauss(0, jitter_ms / 1000)) / speed)
        if rng.random() < loss:  # packet lost: the receiver hears silence for that frame
            call.metrics.frames_dropped += 1
            frame = np.zeros_like(frame)
        yield frame


async def replay_audio(call: LiveCall, turns: list[dict], root, speed: float = 1.0, loss: float = 0.0,
                       jitter_ms: float = 0.0, delay_ms: float = 0.0, seed: int = 0,
                       asr_speakers: set[str] | None = None) -> dict:
    """asr_speakers: only these turns go through ASR. The MRCC side is the operator's own
    speech, so in the control-room view it is shown as said (after its real duration)."""
    rng = random.Random(seed)
    for t in turns:
        if asr_speakers is not None and t["speaker"] not in asr_speakers:
            import soundfile as sf

            await asyncio.sleep(sf.info(str(root / t["wav"])).duration / speed)
            await call.final(t["speaker"], t["text"])
            continue
        rec = StreamingRecognizer(t.get("lang", call.language), ptt=True)
        await stream_frames(call, _file_frames(str(root / t["wav"]), call, speed, loss, jitter_ms, delay_ms, rng),
                            t["speaker"], rec)
    return await call.done()


# Whisper's well-known outputs on noise or silence (subtitle artefacts of its training data)
_HALLUCINATIONS = {"thank you", "thank you.", "thanks for watching", "thanks for watching!", "you", "bye", "bye.",
                   "subscribe", "please subscribe", "thank you very much", "okay.", "ok."}


def _drop_hallucination(text: str) -> str:
    t = (text or "").strip()
    return "" if t.lower().strip(" .!") in {h.strip(" .!") for h in _HALLUCINATIONS} else t
