"""Safety layer around the learned models.

The ML models are tuned for average accuracy; a rescue centre cares most about
the rare call they get wrong. These rules encode radio procedure and fail-safe
behaviour that the models cannot learn from synthetic data:

* negation and resolved hazards ("no fire on board", "fire is out") are removed
  before classification, so they do not raise severity;
* severity only escalates: distress keywords set a floor the model cannot go below;
* an empty or silent call abstains instead of guessing an incident;
* a cancelled MAYDAY is flagged for supervisor confirmation, never closed automatically;
* MAYDAY RELAY separates the vessel in distress from the relaying station;
* a corrected position replaces the first one ("correction, ...");
* positions outside the rescue region or on land are flagged for verification.
"""

from __future__ import annotations

import re

# --- negation -----------------------------------------------------------------

_NEG_EN = re.compile(
    r"\b(?:no|not|without|never|negative)\s+"
    r"(?:(?:sign|signs|risk|danger|of|any|a|the|more|longer|real|immediate|further)\s+)*"
    r"(?:[a-z\-]+ing\s+(?:on\s+)?[a-z]+|[a-z\-]+)(?:\s+(?:on board|onboard|aboard))?",
    re.I,
)
_RESOLVED_EN = re.compile(
    r"\b(?:fire|flames|flooding|leak|water)\s+(?:is |was |has been |now )*(?:out|extinguished|under control|stopped|contained)\b"
    r"|\b(?:put out|extinguished) the (?:fire|flames)\b"
    r"|\bengine (?:is |has been |now )*(?:fixed|repaired|restarted|working)\b",
    re.I,
)
# Hindi / Tamil / Malayalam put the negator after the noun: "आग नहीं", "தீ இல்லை", "തീ ഇല്ല".
_NEG_INDIC = re.compile(r"\S+\s+(?:नहीं|नही|இல்லை|ഇല്ല)")
_NEG_CUE = re.compile(r"\b(?:no|not|without|never|negative)\b[\w\s\-]{0,25}$", re.I)


def strip_negated(text: str) -> str:
    """Remove negated or already-resolved hazard phrases before classification."""
    text = _NEG_EN.sub(" ", text)
    text = _RESOLVED_EN.sub(" ", text)
    return _NEG_INDIC.sub(" ", text)


def is_negated(transcript: str, start: int) -> bool:
    """True if an entity starting at `start` is preceded by a negation cue in the same clause."""
    left = transcript[max(0, start - 30):start]
    left = re.split(r"[.,;\n]", left)[-1]
    return bool(_NEG_CUE.search(left))


# --- call structure --------------------------------------------------------------

_CANCEL = re.compile(
    r"\b(?:cancel|cancell?ing|cancell?ed|disregard|withdraw)\b[^.\n]{0,40}\b(?:mayday|distress|pan[- ]?pan|alert|call)\b"
    r"|\b(?:mayday|distress)\b[^.\n]{0,20}\bcancel",
    re.I,
)
_RELAY = re.compile(r"\bmayday\s+relay\b", re.I)
_CORRECTION = re.compile(r"\bcorrection\b|\bcorrect(?:ed)? position\b|\bi say again\b|\bsorry,? position\b", re.I)
_SELF_ID = re.compile(r"\bthis is\s*$", re.I)


def is_cancellation(text: str) -> bool:
    return bool(_CANCEL.search(text))


def is_relay(text: str) -> bool:
    return bool(_RELAY.search(text))


def is_self_identification(transcript: str, start: int) -> bool:
    """'this is <vessel>': the station that is speaking."""
    return bool(_SELF_ID.search(transcript[max(0, start - 14):start]))


def is_empty_call(caller: str) -> bool:
    return len(re.findall(r"\w{2,}", caller)) < 3


def corrected_position(caller: str):
    """The position after the last 'correction', if the caller corrected themselves."""
    from mdi.nlp.position import parse_position

    parts = _CORRECTION.split(caller)
    if len(parts) < 2:
        return None
    for seg in reversed(parts[1:]):
        p = parse_position(seg)
        if p:
            return p, seg.strip()[:80]
    return None


_NAME = r"([A-Z][a-z]+(?: [A-Z][a-z]+)?)"
_VESSEL_CUES = re.compile(
    r"\b(?:this is|from|with|vessel|boat|ship|trawler|yacht|tug|ferry|tanker|MV|M/V|FV)\s+" + _NAME)
_NOT_NAMES = {"mrcc", "mrsc", "mayday", "relay", "coast", "guard", "position", "over", "fishing", "cargo",
              "received", "we", "the", "all", "persons", "crew", "channel", "india", "indian",
              "trawler", "yacht", "boat", "ship", "vessel", "tug", "ferry", "tanker", "motor", "sailing",
              "life", "your", "this", "our", "station", "troller", "leading"}
# The MRCC addresses the vessel by name at the start of its reply: "Blue Heron, MRCC Mumbai."
_ADDRESSED = re.compile(r"^MRCC: " + _NAME + r",", re.M)


def augment_vessels(transcript: str, ents: list[dict]) -> list[dict]:
    """Rule backoff for vessel names the CRF missed (unseen names in new phrasing).

    Drops CRF VESSEL spans that are common words ("fishing") and adds capitalised
    names after radio cues ("this is X", "fishing boat X"), at low confidence.
    """
    ents = [e for e in ents if not (e["label"] == "VESSEL" and e["text"].lower().split()[0] in _NOT_NAMES)]
    taken = [(e["start"], e["end"]) for e in ents]
    for m in _VESSEL_CUES.finditer(transcript):
        s, e = m.span(1)
        name = m.group(1)
        if name.split()[0].lower() in _NOT_NAMES or any(a < e and s < b for a, b in taken):
            continue
        if not transcript[:s].rsplit("\n", 1)[-1].startswith("CALLER"):
            continue
        ents.append({"label": "VESSEL", "start": s, "end": e, "text": name, "confidence": 0.45})
        taken.append((s, e))
    for m in _ADDRESSED.finditer(transcript):
        s, e = m.span(1)
        if m.group(1).split()[0].lower() in _NOT_NAMES or any(a < e and s < b for a, b in taken):
            continue
        ents.append({"label": "VESSEL", "start": s, "end": e, "text": m.group(1), "confidence": 0.5, "addressed": True})
        taken.append((s, e))
    return sorted(ents, key=lambda x: x["start"])


# --- severity floors ---------------------------------------------------------------

# Floors follow IAMSAR distress phases: loss of the vessel or people in the water is
# CRITICAL; fire, flooding, collision or a person overboard is at least HIGH; a MAYDAY
# is a declared distress (at least HIGH) even if the hazard is unclear. PAN-PAN sets no
# floor: urgency calls range from LOW (engine failure) upward.
CRITICAL_TERMS = re.compile(
    r"\b(?:sinking|we are sinking|sank|capsiz\w*|overturn\w*|abandon(?:ing)? ship|"
    r"(?:persons|people|crew|men|everyone) (?:are )?in (?:the )?water|explosion|exploded)\b"
    r"|डूब|மூழ்க|മുങ്ങ",
    re.I,
)
HIGH_TERMS = re.compile(
    r"\b(?:fire|flames|burning|flooding|flooded|taking (?:on )?water|water ingress|hull breach|"
    r"collision|collided|man overboard|fell overboard|(?:person|man|crew member) in (?:the )?water)\b|आग",
    re.I,
)
HAZARD_GROUPS = {
    "fire": re.compile(r"\b(?:fire|flames|burning)\b|आग", re.I),
    "flooding": re.compile(r"\b(?:flooding|flooded|taking (?:on )?water|water ingress|hull breach)\b", re.I),
    "collision": re.compile(r"\b(?:collision|collided)\b", re.I),
    "person overboard": re.compile(r"\b(?:man overboard|fell overboard|(?:person|man|crew member) in (?:the )?water)\b", re.I),
    "injuries": re.compile(r"\b(?:injured|injuries|bleeding|unconscious|burns|burned|burnt)\b", re.I),
}
SEVERITY_NAMES = {1: "LOW", 2: "MODERATE", 3: "HIGH", 4: "CRITICAL"}


def severity_floor(text: str) -> tuple[int, str | None]:
    """Minimum severity implied by explicit distress language (already negation-stripped)."""
    if m := CRITICAL_TERMS.search(text):
        return 4, f"'{m.group()}' stated"
    hazards = {g for g, rx in HAZARD_GROUPS.items() if rx.search(text)}
    if len(hazards) >= 2:  # compound emergency, e.g. collision and flooding
        return 4, "multiple hazards: " + " and ".join(sorted(hazards))
    if m := HIGH_TERMS.search(text):
        return 3, f"'{m.group()}' stated"
    if re.search(r"\bmayday\b", text, re.I) and not re.search(r"\bmayday relay\b", text, re.I):
        return 3, "MAYDAY declared"
    return 1, None


# --- plausibility -------------------------------------------------------------------

REGION_BOX = {"lat": (-30.0, 30.0), "lon": (40.0, 110.0)}  # Indian SRR plus margin


def position_warnings(lat: float, lon: float) -> list[str]:
    out = []
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return ["position is not a valid coordinate"]
    if not (REGION_BOX["lat"][0] <= lat <= REGION_BOX["lat"][1] and REGION_BOX["lon"][0] <= lon <= REGION_BOX["lon"][1]):
        out.append("position is outside the Indian search and rescue region: verify")
    try:
        from mdi.response import geo

        if geo.gebco_available() and bool(geo.on_land(lat, lon)):
            out.append("position is on land: verify against audio")
    except Exception:
        pass
    return out


# --- read-back confirmation ------------------------------------------------------------
_AFFIRM = re.compile(r"\b(?:affirmative|affirm|correct|that is right|yes|roger)\b|ஆமாம்|சரி|हाँ|हां|सही|അതെ|ശരി", re.I)


_OBJECT = re.compile(r"\b(?:negative|no|not|correction|wrong|incorrect|say again)\b|नहीं|இல்லை|ഇല്ല", re.I)


def _accepted(next_lines: list[str]) -> bool:
    """A read-back stands if the caller affirms it, or answers without objecting (radio practice:
    an uncorrected read-back is accepted). No caller reply yet means not confirmed."""
    reply = next((l for l in next_lines if l.startswith("CALLER:")), None)
    return bool(reply) and (bool(_AFFIRM.search(reply)) or not _OBJECT.search(reply))


def confirmed_readback(transcript: str):
    """Radio procedure: the MRCC reads the position back and the caller confirms.

    The MRCC side is the operator's own words, so a confirmed read-back is more reliable
    than the caller's audio through ASR. Returns (ParsedPosition, evidence) or None.
    """
    from mdi.nlp.position import parse_position

    lines = transcript.splitlines()
    for i, line in enumerate(lines):
        if not line.startswith("MRCC:"):
            continue
        p = parse_position(line[5:])
        if p and _accepted(lines[i + 1:i + 3]):
            return p, line[5:].strip()[:90]
    return None


def confirmed_readback_lines(transcript: str) -> list[str]:
    """MRCC lines that the caller explicitly confirmed on the next turn."""
    lines = transcript.splitlines()
    return [l[5:].strip() for i, l in enumerate(lines) if l.startswith("MRCC:") and _accepted(lines[i + 1:i + 3])]


def confirmed_pob(transcript: str) -> int | None:
    """Persons on board read back by the MRCC ("twelve persons on board. Confirm") and affirmed."""
    from mdi.nlp.position import parse_count

    lines = transcript.splitlines()
    for i, line in enumerate(lines):
        m = re.search(r"([\w\s-]{2,40}?)\s+persons? on board", line, re.I) if line.startswith("MRCC:") else None
        if m and _accepted(lines[i + 1:i + 3]):
            n = parse_count(" ".join(m.group(1).split()[-3:]))
            if n:
                return n
    return None
