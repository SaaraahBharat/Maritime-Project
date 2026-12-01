"""Build the live-demo call set: scripted distress calls that sound like real radio traffic.

* Voices: Windows OneCore voices (offline), Indian English for fishermen and the MRCC
  officer, other accents for merchant and yacht skippers.
* Delivery: SSML prosody: callers in distress speak faster and higher with short pauses and
  repetitions; the MRCC officer is slower and calm.
* Background: procedural marine noise on the caller side (diesel engine harmonics, wind
  gusts, sea wash), then the VHF channel simulator (band-pass, noise, clipping, fades,
  squelch tail).

The research audio (MMS-TTS) stays the hard benchmark; these calls exist to show the
operator workflow end to end. Gold labels are written next to the audio so the demo can
be scored, not just watched.

    python scripts/make_demo_calls.py            # writes data/audio_demo/
"""

from __future__ import annotations

import json
import sys
import subprocess
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import soundfile as sf
from scipy import signal

from mdi.audio.channel import add_noise, resample, simulate_vhf

OUT = Path("data/audio_demo")
TTS = Path(__file__).with_name("tts_onecore.ps1")
SR = 16000

# speaker style: (OneCore voice, rate, pitch, background)
STYLE = {
    "fisher": ("Ravi", 1.12, "+8%", "engine"),
    "fisher_f": ("Heera", 1.1, "+6%", "engine"),
    "merchant": ("George", 1.05, "+4%", "bridge"),
    "yacht": ("Mark", 1.04, "+6%", "wind"),
    "mrcc": ("Heera", 0.95, "-2%", None),
}

CALLS = [
    {"id": "demo-01", "caller": "fisher", "lang": "ta", "turns": [
        ("CALLER", [("en", "Mayday, mayday, mayday!"), ("ta", "இது"), ("en", "fishing boat Sagar Rani, Sagar Rani."),
                    ("ta", "எங்கள் படகு கவிழ்கிறது, தண்ணீர் வேகமாக உள்ளே வருகிறது!"),
                    ("en", "Position one three degrees one five minutes north, zero eight zero degrees three zero minutes east."),
                    ("ta", "படகில்"), ("en", "twelve"), ("ta", "பேர் இருக்கிறோம். உடனே உதவி அனுப்புங்கள்,"), ("en", "over!")]),
        ("MRCC", "Sagar Rani, this is MRCC Chennai. Received mayday. I read your position one three degrees one five minutes north, "
                 "zero eight zero degrees three zero minutes east, boat capsizing, twelve persons on board. Confirm, over."),
        ("CALLER", [("en", "Affirmative, affirmative!"),
                    ("ta", "சிலருக்கு மட்டும் லைஃப் ஜாக்கெட் இருக்கிறது. படகு கவிழ்கிறது, சீக்கிரம் வாருங்கள்,"), ("en", "over!")]),
    ], "gold": {"vessel": "Sagar Rani", "pob": 12, "incident_types": ["capsizing"], "lat": 13.25, "lon": 80.5, "severity": 4}},
    {"id": "demo-02", "caller": "merchant", "turns": [
        ("CALLER", "Mayday, mayday, mayday. This is motor vessel Ocean Pearl, Ocean Pearl. [p] We have a fire in the engine room. "
                   "[p] Position one eight degrees five four minutes north, zero seven two degrees one two minutes east. "
                   "[p] Twenty two persons on board. Over."),
        ("MRCC", "Ocean Pearl, this is MRCC Mumbai. Received mayday. I read your position one eight degrees five four minutes north, "
                 "zero seven two degrees one two minutes east. Confirm, and is anyone injured? Over."),
        ("CALLER", "Affirmative. [p] Two crew have burns. [p] The fire is spreading to the accommodation. We are preparing the lifeboats. Over."),
    ], "gold": {"vessel": "Ocean Pearl", "pob": 22, "incident_types": ["fire", "medical"], "lat": 18.9, "lon": 72.2, "severity": 4}},
    {"id": "demo-03", "caller": "fisher", "lang": "ml", "turns": [
        ("CALLER", [("en", "Pan pan, pan pan, pan pan."), ("ml", "ഇത്"), ("en", "fishing boat Matsya Devi, Matsya Devi."),
                    ("ml", "ഞങ്ങളുടെ എഞ്ചിൻ കേടായി, ബോട്ട് ഒഴുകി പോകുന്നു."),
                    ("en", "Position zero nine degrees four five minutes north, zero seven five degrees five zero minutes east."),
                    ("ml", "ബോട്ടിൽ"), ("en", "six"), ("ml", "ആളുകൾ ഉണ്ട്, ആർക്കും പരിക്കില്ല."), ("en", "Over.")]),
        ("MRCC", "Matsya Devi, this is MRSC Kochi. Received pan pan. I read your position zero nine degrees four five minutes north, "
                 "zero seven five degrees five zero minutes east, engine failure and drifting, six persons on board. Confirm, over."),
        ("CALLER", [("en", "Correct."), ("ml", "ഇവിടെ ആഴം കൂടുതലാണ്, നങ്കൂരം ഇടാൻ പറ്റില്ല. ഞങ്ങളെ കെട്ടിവലിക്കണം."), ("en", "Over.")]),
    ], "gold": {"vessel": "Matsya Devi", "pob": 6, "incident_types": ["engine_failure"], "lat": 9.75, "lon": 75.8333, "severity": 1}},
    {"id": "demo-04", "caller": "yacht", "turns": [
        ("CALLER", "Mayday, mayday, mayday! This is sailing vessel Blue Heron, Blue Heron. [p] Man overboard, man overboard! "
                   "[p] Position one five degrees two zero minutes north, zero seven three degrees two five minutes east. "
                   "[p] Four persons on board, one in the water. Over!"),
        ("MRCC", "Blue Heron, this is MRCC Mumbai. I read your position one five degrees two zero minutes north, zero seven three "
                 "degrees two five minutes east. Confirm. Keep the person in sight and throw a life ring. Over."),
        ("CALLER", "Affirmative. [p] Life ring is in the water, we can still see him. [p] Please hurry. Over."),
    ], "gold": {"vessel": "Blue Heron", "pob": 4, "incident_types": ["man_overboard"], "lat": 15.3333, "lon": 73.4167, "severity": 3}},
    {"id": "demo-05", "caller": "fisher", "lang": "hi", "turns": [
        ("CALLER", [("en", "Pan pan, pan pan, pan pan."), ("hi", "यह ट्रॉलर"), ("en", "Jal Lakshmi, Jal Lakshmi."),
                    ("hi", "हमारे एक क्रू मेंबर को सीने में तेज़ दर्द है, बहुत पसीना आ रहा है."),
                    ("en", "Position one seven degrees three zero minutes north, zero eight three degrees four five minutes east."),
                    ("hi", "बोट पर"), ("en", "nine"), ("hi", "लोग हैं. मेडिकल इवैक्युएशन चाहिए,"), ("en", "over.")]),
        ("MRCC", "Jal Lakshmi, this is MRSC Visakhapatnam. I read your position one seven degrees three zero minutes north, "
                 "zero eight three degrees four five minutes east, one crew with chest pain, medical evacuation requested, nine persons on board. Confirm. Is the patient conscious? Over."),
        ("CALLER", [("en", "Affirmative, affirmative."), ("hi", "हाँ, वह होश में है, लेकिन दर्द बढ़ रहा है,"), ("en", "over.")]),
    ], "gold": {"vessel": "Jal Lakshmi", "pob": 9, "incident_types": ["medical"], "lat": 17.5, "lon": 83.75, "severity": 2}},
    {"id": "demo-06", "caller": "merchant", "turns": [
        ("CALLER", "Mayday, mayday, mayday. This is cargo ship Coral Star, Coral Star. [p] We have collided with fishing boat "
                   "Annapurna. [p] The fishing boat is sinking. Position one one degrees zero zero minutes north, zero eight zero "
                   "degrees zero five minutes east. [p] We have eighteen persons on board. [p] The fishing boat has seven crew in the water. Over."),
        ("MRCC", "Coral Star, this is MRCC Chennai. I read your position one one degrees zero zero minutes north, zero eight zero "
                 "degrees zero five minutes east. Confirm. Remain on scene and launch your rescue boat. Over."),
        ("CALLER", "Affirmative. [p] Launching rescue boat now. [p] We can see four men in the water. Over."),
    ], "gold": {"vessel": "Coral Star", "pob": 18, "incident_types": ["collision", "capsizing"], "lat": 11.0, "lon": 80.0833, "severity": 4}},
    # off Kanyakumari, just inside Kochi's region: the drift carries it into Tuticorin's (region transfer demo)
    {"id": "demo-07", "caller": "fisher", "turns": [
        ("CALLER", "Pan pan, pan pan, pan pan. This is fishing boat Kanni Amman, Kanni Amman. [p] Our engine has failed and we are drifting. "
                   "[p] Position zero six degrees zero zero minutes north, zero seven seven degrees two seven minutes east. "
                   "[p] Five persons on board, nobody injured. Over."),
        ("MRCC", "Kanni Amman, this is MRSC Kochi. I read your position zero six degrees zero zero minutes north, zero seven seven "
                 "degrees two seven minutes east, engine failure and drifting, five persons on board. Confirm, over."),
        ("CALLER", "Affirmative. [p] The current is pushing us east. [p] We need a tow. Over."),
    ], "gold": {"vessel": "Kanni Amman", "pob": 5, "incident_types": ["engine_failure"], "lat": 6.0, "lon": 77.45, "severity": 1}},
]


# --- voices -------------------------------------------------------------------------

def ssml(text: str, rate: float, pitch: str) -> str:
    parts = [escape(p.strip()) for p in text.split("[p]")]
    body = '<break time="220ms"/>'.join(parts)
    return (f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en-IN">'
            f'<prosody rate="{rate}" pitch="{pitch}">{body}</prosody></speak>')


def speak_mixed(segments: list[tuple[str, str]], style: str) -> np.ndarray:
    """Code-mixed turn: Indian-language segments with MMS-TTS, English radio phrases with the
    Indian-English voice, as bilingual fishermen switch to English for names and numbers."""
    from mdi.schema import Language
    from mdi.speech import synthesize

    parts = []
    for lang, text in segments:
        if lang == "en":
            x = speak(text, style)
        else:
            w, sr = synthesize(text, Language(lang), seed=5, speaking_rate=1.05)
            x = resample(w, sr, SR).astype(np.float32)
            x = 0.9 * x / (np.abs(x).max() + 1e-9)
        parts += [x, np.zeros(int(0.08 * SR), np.float32)]
    return np.concatenate(parts)


def turn_text(text) -> str:
    return " ".join(t for _, t in text) if isinstance(text, list) else text.replace("[p] ", "").replace("[p]", "")


def speak(text: str, style: str) -> np.ndarray:
    voice, rate, pitch, _ = STYLE[style]
    with tempfile.TemporaryDirectory() as td:
        x, w = Path(td) / "t.xml", Path(td) / "t.wav"
        x.write_text(ssml(text, rate, pitch), encoding="utf-8")
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(TTS),
                        "-Ssml", str(x), "-Voice", voice, "-Out", str(w)], check=True)
        y, sr = sf.read(w, dtype="float32")
    y = y.mean(1) if y.ndim > 1 else y
    return resample(y, sr, SR).astype(np.float32)


# --- marine background ---------------------------------------------------------------

def _gusts(n: int, rng, rate_hz: float = 0.4) -> np.ndarray:
    k = max(2, int(n / SR * rate_hz) + 2)
    return np.interp(np.arange(n), np.linspace(0, n, k), rng.uniform(0.3, 1.0, k))


def background(kind: str, n: int, rng) -> np.ndarray:
    t = np.arange(n) / SR
    if kind == "engine":  # small diesel: firing harmonics + mechanical rattle
        f0 = rng.uniform(22, 30)
        y = sum((0.8 / k) * np.sin(2 * np.pi * f0 * k * t * (1 + 0.004 * np.sin(2 * np.pi * 0.3 * t)) + rng.uniform(0, 6))
                for k in range(1, 40))
        rattle = signal.sosfilt(signal.butter(4, [800, 2500], "bandpass", fs=SR, output="sos"), rng.normal(0, 1, n))
        y = y + 0.25 * rattle * (0.6 + 0.4 * np.sin(2 * np.pi * f0 * t) ** 2)
    elif kind == "bridge":  # big ship: low hum and ventilation hiss
        y = sum((0.5 / k) * np.sin(2 * np.pi * 14 * k * t + rng.uniform(0, 6)) for k in range(1, 60))
        y = y + 0.3 * signal.sosfilt(signal.butter(2, [400, 3000], "bandpass", fs=SR, output="sos"), rng.normal(0, 1, n))
    else:  # open deck: wind gusts and waves
        y = signal.sosfilt(signal.butter(2, [200, 2500], "bandpass", fs=SR, output="sos"), rng.normal(0, 1, n)) * _gusts(n, rng)
    wash = signal.sosfilt(signal.butter(2, [150, 1200], "bandpass", fs=SR, output="sos"), rng.normal(0, 1, n))
    y = y + 0.6 * wash * (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.08, 0.15) * t) ** 2)
    return (y / (np.abs(y).max() + 1e-9)).astype(np.float32)


def radio(x: np.ndarray, kind: str | None, rng, snr_db: float, bg_snr_db: float) -> np.ndarray:
    x = np.concatenate([np.zeros(int(0.25 * SR), np.float32), x, np.zeros(int(0.2 * SR), np.float32)])  # key-up / key-down
    if kind:
        x = add_noise(x, background(kind, len(x), rng), bg_snr_db)
    y, _ = simulate_vhf(x, SR, rng, snr_db=snr_db)
    return resample(y, 8000, SR).astype(np.float32)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    manifest, rows = [], []
    for call in CALLS:
        turns, full = [], []
        for i, (spk, text) in enumerate(call["turns"]):
            style = "mrcc" if spk == "MRCC" else call["caller"]
            clean = turn_text(text)
            wav = OUT / f"{call['id']}_t{i:02d}.wav"
            if wav.exists() and "--force" not in sys.argv:  # keep audio already made; only synthesise new calls
                y = sf.read(wav, dtype="float32")[0]
                turns.append({"speaker": spk, "lang": call.get("lang", "en") if spk == "CALLER" else "en", "text": clean, "wav": str(wav)})
                full += [y, np.zeros(int(0.6 * SR), np.float32)]
                continue
            x = speak_mixed(text, style) if isinstance(text, list) else speak(text, style)
            if spk == "MRCC":
                y = radio(x, None, rng, snr_db=26.0, bg_snr_db=0)
            else:
                y = radio(x, STYLE[style][3], rng, snr_db=float(rng.uniform(16, 20)), bg_snr_db=float(rng.uniform(11, 15)))
            wav = OUT / f"{call['id']}_t{i:02d}.wav"
            sf.write(wav, y, SR)
            turns.append({"speaker": spk, "lang": call.get("lang", "en") if spk == "CALLER" else "en", "text": clean, "wav": str(wav)})
            full += [y, np.zeros(int(0.6 * SR), np.float32)]
        wav = OUT / f"{call['id']}.wav"
        sf.write(wav, np.concatenate(full), SR)
        manifest.append({"id": call["id"], "language": call.get("lang", "en"), "style": "demo", "call_snr_db": 18.0, "wav": str(wav), "turns": turns})
        g = call["gold"]
        transcript = "\n".join(t["speaker"] + ": " + t["text"] for t in turns)
        rows.append({"id": call["id"], "language": call.get("lang", "en"), "style": "demo", "transcript": transcript, "incident": {
            "call_type": "MAYDAY" if "mayday" in transcript.lower()[:40] else "PANPAN",
            "vessel": {"name": g["vessel"], "vessel_type": None, "mmsi": None},
            "position": {"lat": g["lat"], "lon": g["lon"]}, "position_format": "ddm",
            "incident_types": g["incident_types"], "pob": g["pob"], "injured": 0, "severity": g["severity"],
            "nearest_landmark": None}})
        print(call["id"], "ok")
    (OUT / "manifest.jsonl").write_text("\n".join(json.dumps(m) for m in manifest) + "\n", encoding="utf-8")
    (OUT / "calls.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
