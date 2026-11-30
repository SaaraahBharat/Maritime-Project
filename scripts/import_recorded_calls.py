"""Replace the synthetic demo voices with real human recordings.

1. `python scripts/import_recorded_calls.py --sheet` writes docs/RECORDING_SCRIPT.md: every
   line of the six demo calls with the file name to save it under.
2. Record each line on a phone (any voice-recorder or WhatsApp voice note works) and copy
   the files into data/recordings/, e.g. data/recordings/demo-01_t00.m4a.
   Callers: speak fast and urgently, outdoors or near a fan or engine if you can.
   MRCC lines: calm, slower, a quiet room.
3. `python scripts/import_recorded_calls.py` adds marine background noise to the caller
   turns, passes every turn through the VHF channel simulator, and rebuilds
   data/audio_demo/ (manifest + gold labels). Turns without a recording keep the
   synthetic voice, so the set can be replaced one line at a time.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from make_demo_calls import CALLS, OUT, SR, STYLE, radio  # noqa: E402

from mdi.speech import load_audio  # noqa: E402

REC = Path("data/recordings")
EXTS = (".wav", ".m4a", ".mp3", ".ogg", ".opus", ".mp4", ".aac", ".flac", ".webm")


def sheet() -> None:
    lines = ["# Recording script for the live demo", "",
             "Record each line as a separate file and save it under the name shown, in `data/recordings/`.",
             "Any format a phone produces works (m4a, mp3, ogg, wav). Then run "
             "`python scripts/import_recorded_calls.py`.", "",
             "- **Caller lines:** urgent, a little out of breath, outdoors or near a fan or engine.",
             "- **MRCC lines:** calm and clear, a quiet room.",
             "- Speak numbers digit by digit, as written (\"one three degrees one five minutes north\").", ""]
    for call in CALLS:
        g = call["gold"]
        lines += [f"## {call['id']}: {g['vessel']} ({', '.join(t.replace('_', ' ') for t in g['incident_types'])})", ""]
        for i, (spk, text) in enumerate(call["turns"]):
            clean = " ".join(t for _, t in text) if isinstance(text, list) else text.replace("[p] ", "").replace("[p]", "")
            who = ("Caller (" + {"hi": "Hindi", "ta": "Tamil", "ml": "Malayalam"}.get(call.get("lang"), "English") + ")"
                   if spk == "CALLER" else "MRCC officer (English)")
            lines.append(f"- `{call['id']}_t{i:02d}` **{who}:** {clean}")
        lines.append("")
    Path("docs/RECORDING_SCRIPT.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote docs/RECORDING_SCRIPT.md")


def find(stem: str) -> Path | None:
    for ext in EXTS:
        p = REC / (stem + ext)
        if p.exists():
            return p
    return None


def trim(x: np.ndarray, thresh: float = 0.02) -> np.ndarray:
    """Cut leading/trailing silence and normalise level (phones record long tails)."""
    idx = np.where(np.abs(x) > thresh * (np.abs(x).max() + 1e-9))[0]
    x = x[max(0, idx[0] - SR // 10): idx[-1] + SR // 5] if len(idx) else x
    return (0.9 * x / (np.abs(x).max() + 1e-9)).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", action="store_true", help="write the recording script and exit")
    args = ap.parse_args()
    if args.sheet:
        return sheet()
    manifest_path = OUT / "manifest.jsonl"
    old = {json.loads(l)["id"]: json.loads(l) for l in open(manifest_path, encoding="utf-8")} if manifest_path.exists() else {}
    rng = np.random.default_rng(23)
    manifest, used, kept = [], 0, 0
    for call in CALLS:
        turns, full = [], []
        for i, (spk, text) in enumerate(call["turns"]):
            stem = f"{call['id']}_t{i:02d}"
            wav = OUT / f"{stem}.wav"
            src = find(stem)
            if src:
                x = trim(load_audio(str(src), SR))
                style = "mrcc" if spk == "MRCC" else call["caller"]
                y = radio(x, None if spk == "MRCC" else STYLE[style][3], rng,
                          snr_db=26.0 if spk == "MRCC" else float(rng.uniform(16, 20)),
                          bg_snr_db=float(rng.uniform(11, 15)))
                sf.write(wav, y, SR)
                used += 1
            elif wav.exists():
                y, _ = sf.read(wav, dtype="float32")
                kept += 1
            else:
                raise SystemExit(f"no recording and no synthetic audio for {stem}: run make_demo_calls.py first")
            clean = " ".join(t for _, t in text) if isinstance(text, list) else text.replace("[p] ", "").replace("[p]", "")
            lang = call.get("lang", "en") if spk == "CALLER" else "en"
            turns.append({"speaker": spk, "lang": lang, "text": clean, "wav": str(wav), "recorded": bool(src)})
            full += [y, np.zeros(int(0.6 * SR), np.float32)]
        sf.write(OUT / f"{call['id']}.wav", np.concatenate(full), SR)
        manifest.append({**old.get(call["id"], {}), "id": call["id"], "language": call.get("lang", "en"), "style": "demo",
                         "call_snr_db": 18.0, "wav": str(OUT / f"{call['id']}.wav"), "turns": turns})
    manifest_path.write_text("\n".join(json.dumps(m) for m in manifest) + "\n", encoding="utf-8")
    print(f"{used} recorded turns imported, {kept} synthetic turns kept -> {OUT}")


if __name__ == "__main__":
    main()
