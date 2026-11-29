"""Whisper-small + our own LoRA adapter (trained in notebooks/whisper_lora_colab.ipynb).

The adapter is fine-tuned on the project's simulated marine-VHF audio
(scripts/export_lora_data.py). This module runs it on CPU with transformers + peft,
separately from the faster-whisper path in mdi/speech.py.

    from mdi.speech_lora import transcribe_lora
    transcribe_lora("call.wav", language="ta")   # -> {"text": ..., "language": "ta"}

`normalise_text` is the scoring normaliser shared with the Colab notebook (the
notebook carries an exact copy), so local and Colab WER use the same rules.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np

BASE_MODEL = "openai/whisper-small"
DEFAULT_ADAPTER = "models/whisper_lora"

# --- scoring normaliser (copied verbatim into the notebook) --------------------

_UNITS = {"zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
          "seven": 7, "eight": 8, "nine": 9, "niner": 9, "ten": 10, "eleven": 11, "twelve": 12,
          "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
          "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
         "eighty": 80, "ninety": 90}
_SYMBOLS = {"°": " degrees ", "'": " minutes ", '"': " seconds ", "%": " percent ", "&": " and "}


def _number_runs(tokens: list[str]) -> list[str]:
    """Collapse runs of English number words into digit strings.

    "fifty six" -> "56", "one five" -> "15" (radio digit-by-digit), "one hundred and twenty" -> "120".
    """
    out: list[str] = []
    digits: list[str] = []  # finished digit groups in the current run
    cur: int | None = None  # compound number being built ("fifty" + "six")

    def flush() -> None:
        nonlocal cur
        if cur is not None:
            digits.append(str(cur))
            cur = None
        if digits:
            out.append("".join(digits))
            digits.clear()

    for i, tok in enumerate(tokens):
        if tok in _UNITS:
            v = _UNITS[tok]
            if cur is not None and cur >= 20 and cur % 10 == 0 and v < 10 and cur < 100:
                cur += v  # "fifty" "six"
            elif cur is not None and cur >= 100 and cur % 100 == 0:
                cur += v  # "one hundred" "five"
            else:
                if cur is not None:
                    digits.append(str(cur))
                cur = v
        elif tok in _TENS:
            v = _TENS[tok]
            if cur is not None and cur >= 100 and cur % 100 == 0:
                cur += v
            else:
                if cur is not None:
                    digits.append(str(cur))
                cur = v
        elif tok in ("hundred", "thousand") and cur is not None:
            cur *= 100 if tok == "hundred" else 1000
        elif tok == "and" and cur is not None and cur >= 100 and i + 1 < len(tokens) and (
                tokens[i + 1] in _UNITS or tokens[i + 1] in _TENS):
            continue
        else:
            flush()
            out.append(tok)
    flush()
    return out


def normalise_text(text: str) -> str:
    """Lower-case, drop punctuation (keeping Indic vowel signs), unify numbers.

    Every number ends up as single digits ("56", "fifty six" and "five six" all
    become "5 6"), so digit-by-digit radio speech and Whisper's numerals match.
    """
    text = unicodedata.normalize("NFC", text.lower())
    for sym, word in _SYMBOLS.items():
        text = text.replace(sym, word)
    text = re.sub(r"(\d)\.(\d)", r"\1 decimal \2", text)
    text = re.sub(r"(\d),(\d)", r"\1\2", text)
    kept = []
    for ch in text:
        cat = unicodedata.category(ch)
        if ch.isdigit():
            kept.append(f" {unicodedata.digit(ch, 0)} ")  # Devanagari/Tamil/Malayalam numerals too
        elif cat[0] in "LM" or ch.isspace():
            kept.append(ch)  # letters and combining marks (virama, vowel signs)
        else:
            kept.append(" ")  # punctuation, symbols, hyphens
    compass = {"n": "north", "s": "south", "e": "east", "w": "west"}  # "48.7'N" == "... north"
    tokens = _number_runs([compass.get(t, t) for t in "".join(kept).split()])
    return " ".join(" ".join(t) if t.isdigit() else t for t in tokens)


# --- inference -----------------------------------------------------------------

@lru_cache(maxsize=1)
def _load(adapter_dir: str):
    path = Path(adapter_dir)
    if not (path / "adapter_config.json").exists():
        raise FileNotFoundError(f"no LoRA adapter in {path}; unzip whisper_lora_adapter.zip from Colab there")
    import torch
    from peft import PeftModel  # pip install peft
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(path if (path / "preprocessor_config.json").exists() else BASE_MODEL)
    base = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(base, str(path))
    model = model.merge_and_unload().eval()  # fold LoRA into the weights: plain Whisper speed on CPU
    return processor, model


def transcribe_lora(audio: np.ndarray | str, adapter_dir: str = DEFAULT_ADAPTER,
                    language: str | None = None, max_new_tokens: int = 225) -> dict:
    """Transcribe 16 kHz mono audio (array or file path) with Whisper-small + LoRA on CPU.

    `language` is a Whisper code ("en", "hi", "ta", "ml"); None lets Whisper detect it.
    """
    import torch

    if isinstance(audio, (str, Path)):
        import soundfile as sf

        from mdi.audio.channel import resample

        x, sr = sf.read(str(audio), dtype="float32", always_2d=False)
        x = x.mean(1) if x.ndim > 1 else x
        audio = resample(x, sr, 16000).astype(np.float32)
    processor, model = _load(str(adapter_dir))
    feats = processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features
    kwargs = {"task": "transcribe", "max_new_tokens": max_new_tokens}
    if language:
        kwargs["language"] = language
    with torch.no_grad():
        ids = model.generate(input_features=feats, **kwargs)
    text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
    return {"text": text, "language": language}
