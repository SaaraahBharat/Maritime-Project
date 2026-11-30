"""Critical-call regression tests: the cases a rescue centre cannot afford to get wrong."""

from pathlib import Path

import pytest

from mdi.nlp import safety
from mdi.nlp.position import normalise_numbers, parse_position

MODEL = Path("models/pipeline.joblib")


@pytest.fixture(scope="module")
def pipe():
    if not MODEL.exists():
        pytest.skip("trained pipeline not available")
    from mdi.pipeline import Pipeline

    return Pipeline.load(MODEL)


# --- rules (no model needed) ------------------------------------------------------

def test_negation_is_stripped():
    out = safety.strip_negated("no fire on board, engine failure only, we are not taking water")
    assert "fire" not in out and "water" not in out and "engine failure" in out


def test_resolved_hazard_is_stripped():
    assert "fire" not in safety.strip_negated("the fire is out now")
    assert "engine stopped" in safety.strip_negated("engine stopped, drifting")  # still a problem


def test_severity_floors():
    assert safety.severity_floor("mayday mayday we are sinking")[0] == 4
    assert safety.severity_floor("mayday fire in engine room")[0] == 3
    assert safety.severity_floor("fire in engine room")[0] == 3
    assert safety.severity_floor("mayday mayday mayday")[0] == 3
    assert safety.severity_floor("pan pan engine failure")[0] == 1
    assert safety.severity_floor(safety.strip_negated("no fire on board"))[0] == 1


def test_call_structure():
    assert safety.is_cancellation("please cancel my mayday, all safe")
    assert not safety.is_cancellation("mayday mayday fire on board")
    assert safety.is_relay("MAYDAY RELAY MAYDAY RELAY this is Ocean Star")
    assert safety.is_empty_call("") and safety.is_empty_call("uh") and not safety.is_empty_call("mayday we are sinking")


def test_grouped_digit_mmsi():
    assert normalise_numbers("MMSI 419 123 456") == ["mmsi", "419123456"]
    assert normalise_numbers("four one nine 123 456") == ["419123456"]


@pytest.mark.parametrize("text,lat,lon", [
    ("10° S, 75° W", -10.0, -75.0),
    ("ten degrees north, seventy five degrees east", 10.0, 75.0),
    ("09°48.7'S 076°14.5'E", -9.8117, 76.2417),
])
def test_hemispheres_and_degree_only_positions(text, lat, lon):
    p = parse_position(text)
    assert p is not None and abs(p.lat - lat) < 0.01 and abs(p.lon - lon) < 0.01


def test_position_plausibility():
    assert any("outside" in w for w in safety.position_warnings(40.0, 75.0))
    assert safety.position_warnings(10.0, 75.0) == [] or all("land" in w for w in safety.position_warnings(10.0, 75.0))


# --- end-to-end through the trained pipeline -----------------------------------

def test_empty_call_abstains(pipe):
    rep = pipe.extract("CALLER: ")
    assert rep.call_status == "no_speech" and rep.severity is None and "incident_types" not in rep.fields


def test_negated_fire_does_not_drive_severity(pipe):
    rep = pipe.extract("CALLER: pan pan pan pan this is Sea Hawk, engine failure, no fire on board, drifting, five persons on board")
    assert "fire" not in rep.fields["incident_types"].value
    assert rep.severity <= 3


def test_mayday_never_below_high(pipe):
    rep = pipe.extract("CALLER: mayday mayday mayday this is Sea Hawk, we need help")
    assert rep.severity >= 3


def test_sinking_is_critical(pipe):
    rep = pipe.extract("CALLER: mayday this is Lakshmi, we are sinking, six persons on board")
    assert rep.severity == 4 and 4 in rep.severity_set


def test_mayday_relay_names_vessel_in_distress(pipe):
    rep = pipe.extract("CALLER: MAYDAY RELAY MAYDAY RELAY this is Ocean Star, Ocean Star. "
                       "Received MAYDAY from fishing boat Blue Marlin, Blue Marlin, on fire, eight persons on board")
    assert rep.call_status == "relay"
    assert rep.fields["vessel_name"].value.lower() == "blue marlin"
    assert rep.fields["relayed_by"].value.lower() == "ocean star"


def test_cancellation_is_flagged_not_closed(pipe):
    rep = pipe.extract("CALLER: this is Sea Hawk, cancel my mayday, the fire is out, all crew safe")
    assert rep.call_status == "cancellation_requested" and rep.severity == 1
    assert any("supervisor" in n for n in rep.safety_notes)


def test_position_correction_uses_latest(pipe):
    rep = pipe.extract("CALLER: mayday this is Sea Hawk, position ten degrees north seventy five degrees east, "
                       "correction, eleven degrees north seventy five degrees east, taking water")
    assert rep.fields["position"].value["lat"] == 11.0


def test_collision_keeps_both_vessels(pipe):
    rep = pipe.extract("CALLER: mayday mayday this is Sagar, Sagar, we collided with fishing boat Lakshmi, "
                       "Lakshmi is sinking, six crew in the water, we have twenty two on board")
    names = {p["name"].lower() for p in rep.parties}
    assert {"sagar", "lakshmi"} <= names and rep.severity == 4


def test_readback_accepted_unless_caller_objects():
    rb = "MRCC: Sea Hawk, I read your position one three degrees one five minutes north, zero eight zero degrees three zero minutes east, twelve persons on board. Confirm.\n"
    assert safety.confirmed_readback(rb + "CALLER: Affirmative") is not None
    assert safety.confirmed_pob(rb + "CALLER: please hurry") == 12  # answered without objecting
    assert safety.confirmed_readback(rb + "CALLER: Negative, correction") is None
    assert safety.confirmed_readback(rb) is None  # no reply yet
