"""Export simulated marine-VHF audio for the Whisper LoRA fine-tune on Colab.

Builds data/lora_export.zip with 16 kHz mono WAV clips (one per radio turn) and
train.jsonl / val.jsonl / test.jsonl (fields: path, text, language, speaker,
call_id, snr_db). Upload the zip to notebooks/whisper_lora_colab.ipynb.

Where the audio comes from
  * test  : calls from data/synthetic/test.jsonl. The existing benchmark audio in
            data/audio_indic/test (the set behind reports/asr_*_indic_ft.json) is
            reused as-is; extra test calls are synthesised to reach --test-per-language.
  * train : calls from data/synthetic/train.jsonl, synthesised here.
  * val   : calls from data/synthetic/val.jsonl (per-epoch eval during training).

New audio follows scripts/synthesize_audio.py exactly: MMS-TTS (caller in the
call's language, MRCC in English) -> simulate_vhf (mdi/audio/channel.py) with a
fixed seed, optional MUSAN background noise, then 16 kHz.

Leakage control: the split is by CALL. Train, val and test come from different
dialogue files, so no call (and no clip of a call) is in two splits. Background
noise clips are split too: new train audio uses only the first 75% of
data/noise_musan, new val/test audio only the rest. (MMS-TTS has a single voice
per language, so a split by speaker is not possible; this is a stated limitation.)

Synthesised clips are cached in data/lora_audio/<split>/, so a rerun only zips.

Usage:
    .venv/Scripts/python scripts/export_lora_data.py
    .venv/Scripts/python scripts/export_lora_data.py --train-per-language 50 --max-mb 250
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mdi.audio.channel import VHF_SR, resample, simulate_vhf  # noqa: E402
from mdi.schema import Dialogue, Language  # noqa: E402
from scripts.synthesize_audio import OUT_SR, load_noise, tts_ready  # noqa: E402

LANGS = [l.value for l in Language]


def pick_calls(path: Path, per_language: int, seed: int, exclude: set[str] = frozenset()) -> list[Dialogue]:
    """`per_language` calls per language, in a seeded random order (reproducible)."""
    rows = [Dialogue.model_validate_json(l) for l in open(path, encoding="utf-8")]
    order = np.random.default_rng(seed).permutation(len(rows))
    taken: dict[str, list[Dialogue]] = {l: [] for l in LANGS}
    for i in order:
        d = rows[i]
        if d.id not in exclude and len(taken[d.language.value]) < per_language:
            taken[d.language.value].append(d)
    return [d for l in LANGS for d in taken[l]]


def synthesize_call(d: Dialogue, out_dir: Path, rng: np.random.Generator, noise: list[np.ndarray]) -> list[dict]:
    """One call -> per-turn 16 kHz WAVs (same recipe as scripts/synthesize_audio.py)."""
    from mdi.speech import synthesize  # imported lazily: only needed when audio is missing

    call_snr = float(rng.uniform(-5, 20))  # one radio link per call; turns vary around it
    clips = []
    for i, t in enumerate(d.turns):
        lang = t.lang if t.speaker == "CALLER" else Language.EN
        spoken = tts_ready(t.text)
        wav, sr = synthesize(spoken, lang, seed=int(rng.integers(1e6)),
                             speaking_rate=float(rng.uniform(1.0, 1.25) if d.style == "panicked" else 1.0))
        bg = noise[int(rng.integers(len(noise)))] if noise and t.speaker == "CALLER" else None
        snr = call_snr + rng.normal(0, 2) if t.speaker == "CALLER" else 25.0  # shore station is clear
        y, params = simulate_vhf(wav, sr, rng, snr_db=snr, background=bg)
        y = resample(y, VHF_SR, OUT_SR).astype(np.float32)
        path = out_dir / f"{d.id}_t{i:02d}.wav"
        sf.write(path, y, OUT_SR, subtype="PCM_16")
        clips.append({"wav": str(path), "text": spoken, "language": lang.value, "speaker": t.speaker,
                      "call_id": d.id, "snr_db": float(params.snr_db)})
    return clips


def load_cache(out_dir: Path) -> dict[str, list[dict]]:
    man = out_dir / "manifest.jsonl"
    if not man.exists():
        return {}
    rows = [json.loads(l) for l in open(man, encoding="utf-8")]
    return {r["call_id"]: r["clips"] for r in rows if all(Path(c["wav"]).exists() for c in r["clips"])}


def build_split(name: str, calls: list[Dialogue], root: Path, seed: int, noise: list[np.ndarray]) -> list[dict]:
    out_dir = root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = load_cache(out_dir)
    clips = []
    with open(out_dir / "manifest.jsonl", "a", encoding="utf-8") as man:
        for k, d in enumerate(calls):
            if d.id not in cache:
                # per-call generator: a call's audio does not depend on which other calls are exported
                rng = np.random.default_rng([seed, int(d.id.split("-")[-1]), LANGS.index(d.language.value)])
                cache[d.id] = synthesize_call(d, out_dir, rng, noise)
                man.write(json.dumps({"call_id": d.id, "clips": cache[d.id]}, ensure_ascii=False) + "\n")
                man.flush()
                print(f"  [{name} {k + 1}/{len(calls)}] synthesised {d.id} ({d.language.value})", flush=True)
            clips += cache[d.id]
    return clips


def existing_test_clips(audio_dir: Path) -> list[dict]:
    """Benchmark audio already made by scripts/synthesize_audio.py (labels = spoken form)."""
    man = audio_dir / "manifest.jsonl"
    if not man.exists():
        return []
    clips = []
    for line in open(man, encoding="utf-8"):
        m = json.loads(line)
        for t in m["turns"]:
            clips.append({"wav": t["wav"], "text": tts_ready(t["text"]), "language": t["lang"],
                          "speaker": t["speaker"], "call_id": m["id"], "snr_db": float(t["snr_db"])})
    return clips


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--existing-test", type=Path, default=Path("data/audio_indic/test"))
    ap.add_argument("--cache", type=Path, default=Path("data/lora_audio"))
    ap.add_argument("--noise-dir", type=Path, default=Path("data/noise_musan"))
    ap.add_argument("--out", type=Path, default=Path("data/lora_export.zip"))
    ap.add_argument("--train-per-language", type=int, default=70)
    ap.add_argument("--val-per-language", type=int, default=5)
    ap.add_argument("--test-per-language", type=int, default=15)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-mb", type=float, default=300.0, help="drop train calls until the zip fits")
    args = ap.parse_args()

    noise = load_noise(args.noise_dir)
    cut = int(0.75 * len(noise))
    noise_train, noise_eval = noise[:cut], noise[cut:]
    print(f"background noise clips: {len(noise_train)} train / {len(noise_eval)} val+test")

    # test: reuse the benchmark calls, top up with new test calls (call-level, per language)
    test = existing_test_clips(args.existing_test)
    have = Counter()
    for cid, lang in {(c["call_id"], c["language"]) for c in test if c["speaker"] == "CALLER"}:
        have[lang] += 1
    reused = {c["call_id"] for c in test}
    pool = pick_calls(args.data / "test.jsonl", 10**6, args.seed + 3, exclude=reused)
    extra: list[Dialogue] = []
    for lang in LANGS:
        need = max(0, args.test_per_language - have[lang])
        extra += [d for d in pool if d.language.value == lang][:need]
    print(f"test: {len(reused)} existing benchmark calls + {len(extra)} new")
    test += build_split("test", extra, args.cache, args.seed + 3, noise_eval)

    val = build_split("val", pick_calls(args.data / "val.jsonl", args.val_per_language, args.seed + 2),
                      args.cache, args.seed + 2, noise_eval)
    train_calls = pick_calls(args.data / "train.jsonl", args.train_per_language, args.seed + 1)
    train = build_split("train", train_calls, args.cache, args.seed + 1, noise_train)

    # size budget: drop whole train calls (round-robin over languages) until the WAVs fit
    def mb(clips: list[dict]) -> float:
        return sum(Path(c["wav"]).stat().st_size for c in clips) / 2**20

    budget = args.max_mb - mb(test) - mb(val) - 1.0
    while train and mb(train) > budget:
        counts = Counter(c["language"] for c in train)
        lang = counts.most_common(1)[0][0]
        last = next(c["call_id"] for c in reversed(train) if c["language"] == lang)
        train = [c for c in train if c["call_id"] != last]

    # leakage checks (by call id) and a text-overlap diagnostic (templated dialogues repeat phrases)
    ids = {s: {c["call_id"] for c in clips} for s, clips in (("train", train), ("val", val), ("test", test))}
    assert not ids["train"] & ids["test"] and not ids["train"] & ids["val"] and not ids["val"] & ids["test"]
    train_texts = {c["text"] for c in train}
    test_caller = [c for c in test if c["speaker"] == "CALLER"]
    dup = sum(c["text"] in train_texts for c in test_caller)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for split, clips in (("train", train), ("val", val), ("test", test)):
            lines = []
            for c in clips:
                arc = f"audio/{split}/{Path(c['wav']).name}"
                z.write(c["wav"], arc)
                lines.append(json.dumps({**{k: v for k, v in c.items() if k != "wav"}, "path": arc}, ensure_ascii=False))
            z.writestr(f"{split}.jsonl", "\n".join(lines) + "\n")
        z.writestr("README.txt", "Simulated marine-VHF clips (16 kHz mono WAV). Split by call: "
                                 "train/val/test share no call. Labels are the spoken (TTS) text.\n")

    print("\nexported", args.out, f"{args.out.stat().st_size / 2**20:.1f} MB")
    for split, clips in (("train", train), ("val", val), ("test", test)):
        hours = sum(sf.info(c["wav"]).duration for c in clips) / 3600
        by_lang = dict(sorted(Counter(c["language"] for c in clips).items()))
        print(f"  {split:5s}: {len(ids[split]):3d} calls, {len(clips):4d} clips, {hours:.2f} h audio, clips by language {by_lang}")
    print(f"  test CALLER clips whose exact text also occurs in train: {dup}/{len(test_caller)}")


if __name__ == "__main__":
    main()
