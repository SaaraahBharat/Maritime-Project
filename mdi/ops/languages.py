"""Languages spoken on India's coast, and how the live pipeline handles each.

Every coastal state's main language is covered. For each: the Whisper code used for the
native-script transcript (None where Whisper has no model: Konkani, Odia), the NLLB code
for translation, and the zones where an MRCC should expect it.

Extraction itself runs on the English pass of the two-pass recogniser (see
mdi/ops/live.py), so a language needs no extraction model of its own; the four languages
the CRF was trained on (en, hi, ta, ml) additionally get native-text extraction in the
offline pipeline.
"""

from __future__ import annotations

LANGUAGES = {
    # code: (name, whisper code, NLLB code, states)
    "en": ("English", "en", "eng_Latn", ["all"]),
    "hi": ("Hindi", "hi", "hin_Deva", ["Gujarat", "Maharashtra", "Andaman & Nicobar", "migrant crews"]),
    "gu": ("Gujarati", "gu", "guj_Gujr", ["Gujarat", "Daman & Diu"]),
    "mr": ("Marathi", "mr", "mar_Deva", ["Maharashtra"]),
    "kok": ("Konkani", None, "gom_Deva", ["Goa", "coastal Karnataka"]),
    "kn": ("Kannada", "kn", "kan_Knda", ["Karnataka"]),
    "ml": ("Malayalam", "ml", "mal_Mlym", ["Kerala", "Lakshadweep"]),
    "ta": ("Tamil", "ta", "tam_Taml", ["Tamil Nadu", "Puducherry", "Andaman & Nicobar"]),
    "te": ("Telugu", "te", "tel_Telu", ["Andhra Pradesh"]),
    "or": ("Odia", None, "ory_Orya", ["Odisha"]),
    "bn": ("Bengali", "bn", "ben_Beng", ["West Bengal", "Andaman & Nicobar"]),
}

# zone name (mdi/ops/zones.py) -> languages a caller there most likely speaks, most likely first
ZONE_LANGUAGES = {
    "Gujarat": ["gu", "hi"],
    "Maharashtra": ["mr", "hi"],
    "Goa-Karnataka": ["kok", "kn", "mr"],
    "Kerala-Lakshadweep": ["ml"],
    "Gulf of Mannar": ["ta"],
    "Tamil Nadu North": ["ta", "te"],
    "Andhra": ["te"],
    "Odisha-Bengal": ["or", "bn"],
    "North Andaman": ["hi", "bn", "ta"],
    "South Andaman": ["hi", "bn", "ta"],
    "Nicobar": ["hi", "ta"],
}
INDIC = [c for c in LANGUAGES if c != "en"]


def name(code: str | None) -> str:
    return LANGUAGES.get(code or "", (code or "unknown",))[0]


def whisper_code(code: str) -> str | None:
    return LANGUAGES.get(code, (None, None))[1]


def nllb_code(code: str) -> str | None:
    return LANGUAGES.get(code, (None, None, None))[2]


def expected(zone: str | None) -> list[str]:
    return ZONE_LANGUAGES.get(zone or "", [])


def catalogue() -> list[dict]:
    return [{"code": c, "name": n, "native_asr": w is not None, "translation": bool(t), "states": s}
            for c, (n, w, t, s) in LANGUAGES.items()]
