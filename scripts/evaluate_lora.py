"""Local WER/CER of Whisper-small + LoRA adapter on the LoRA test split (CPU).

Run after downloading whisper_lora_adapter.zip from the Colab notebook and
unzipping it into models/whisper_lora/. Uses the same test.jsonl and the same
normaliser (mdi.speech_lora.normalise_text) as the notebook, so the numbers
should match the Colab results up to fp16-vs-fp32 decoding noise.

Usage:
    .venv/Scripts/python scripts/evaluate_lora.py
    .venv/Scripts/python scripts/evaluate_lora.py --limit 20 --base   # quick check, also score base Whisper
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mdi.speech_lora import BASE_MODEL, DEFAULT_ADAPTER, normalise_text, transcribe_lora  # noqa: E402


def load_test(zip_path: Path) -> tuple[list[dict], zipfile.ZipFile]:
    z = zipfile.ZipFile(zip_path)
    rows = [json.loads(l) for l in z.read("test.jsonl").decode("utf-8").splitlines() if l.strip()]
    return [r for r in rows if r["speaker"] == "CALLER"], z


def base_transcriber():
    """Plain openai/whisper-small via transformers (same decoding as the LoRA path)."""
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    proc = WhisperProcessor.from_pretrained(BASE_MODEL)
    model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL).eval()

    def run(audio: np.ndarray, language: str) -> str:
        feats = proc.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features
        with torch.no_grad():
            ids = model.generate(input_features=feats, language=language, task="transcribe", max_new_tokens=225)
        return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

    return run


def score(refs: list[str], hyps: list[str]) -> dict:
    return {"wer": jiwer.wer(refs, hyps), "cer": jiwer.cer(refs, hyps), "n": len(refs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, default=Path("data/lora_export.zip"))
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER)
    ap.add_argument("--limit", type=int, help="only the first N test clips (CPU is slow)")
    ap.add_argument("--base", action="store_true", help="also score the base model for comparison")
    ap.add_argument("--out", type=Path, default=Path("reports/asr_lora_local.json"))
    args = ap.parse_args()

    rows, z = load_test(args.zip)
    rows = rows[: args.limit] if args.limit else rows
    use_lora = (Path(args.adapter) / "adapter_config.json").exists()
    if not use_lora and not args.base:
        sys.exit(f"no adapter in {args.adapter}: unzip whisper_lora_adapter.zip there, or pass --base for the base model only")
    if not use_lora:
        print(f"no adapter in {args.adapter}: scoring the base model only")
    base = base_transcriber() if args.base else None
    systems = (["lora"] if use_lora else []) + (["base"] if base else [])
    refs, hyps = [], defaultdict(list)
    by_lang: dict = defaultdict(lambda: ([], defaultdict(list)))
    for k, r in enumerate(rows):
        audio, sr = sf.read(io.BytesIO(z.read(r["path"])), dtype="float32")
        assert sr == 16000
        out = {"lora": transcribe_lora(audio, args.adapter, language=r["language"])["text"]} if use_lora else {}
        if base:
            out["base"] = base(audio, r["language"])
        ref = normalise_text(r["text"])
        refs.append(ref)
        by_lang[r["language"]][0].append(ref)
        for s in systems:
            h = normalise_text(out[s]) or "<empty>"
            hyps[s].append(h)
            by_lang[r["language"]][1][s].append(h)
        print(f"[{k + 1}/{len(rows)}] {r['call_id']} {r['language']}  "
              + "  ".join(f"{s}: {out[s][:70]}" for s in systems), flush=True)

    report = {"adapter": args.adapter if use_lora else None, "n_clips": len(rows), "device": "cpu",
              **{s: score(refs, hyps[s]) for s in systems},
              "by_language": {l: {s: score(rr, hh[s]) for s in systems} for l, (rr, hh) in sorted(by_lang.items())}}
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
