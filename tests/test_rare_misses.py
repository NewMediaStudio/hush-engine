"""Rare shapes of private values, and plain mistakes that are taken back. All examples are invented."""

from types import SimpleNamespace

import pytest

from hush_engine.detectors.rare_misses import rare
from hush_engine.detectors.tidy_finds import _plain_mistake


@pytest.mark.parametrize("text, value", [
    ("See https://jobs.oakbarn.example/find?place=North Hill&role=Baker for more.", " Hill&role=Baker"),
    ("Call the front desk at 4471.", "4471"),
    ("Contact details: 2210", "2210"),
    ("Write to desk@oakbarn.example or 5550-1234", "5550-1234"),
    ("Pick a PIN. For example, 480213.", "480213"),
    ("Your project code is 7719", "7719"),
    ("The card which ends with 733 was used.", "733"),
    ("| 48213 | Postcode of the shop |", "48213"),
    ("Destination: QLD, Australia", "QLD"),
    ("Lot 7, Block 3, of the Willow Bend Subdivision", "Lot 7, Block 3"),
    ("An employee with ID K-31-V came.", "K-31-V"),
    ("Candido, 44 years old, lives here.", "Candido"),
    ("Shipper: Jonas Fenwick\n", "Jonas Fenwick"),
    ("Ask your supervisor, rholtby.", "rholtby"),
])
def test_found(text, value):
    at = text.index(value)
    hidden = {i for m in rare(text, []) for i in range(m.start, m.end)}
    assert all(i in hidden for i in range(at, at + len(value)) if text[i].isalnum())


@pytest.mark.parametrize("text", [
    "Your travel agent, retail or wholesale, will help.", "The assistant secretary signs.", "Call us at 9 am on 3 May.", "Contact the office on Monday.",
    "The tests and valves are fine.", "Symptoms: fainting and coughing.", "Version 1.2.3 of the code is out.", "Ratio 16:9 in HD",
])
def test_ordinary_text_stays(text):
    assert [text[m.start:m.end] for m in rare(text, [])] == []


def test_the_rest_of_a_code():
    text = "Ref Q31-W7204-Zk is open. Range 1001-2000. Lab ABC-certified 12."
    found = rare(text, [(4, 13, "ID"), (34, 38, "ID")])
    assert [text[m.start:m.end] for m in found if m.kind == "whole_code"] == ["Q31-W7204-Zk"]


def test_an_initial_before_a_surname():
    text = "Signed by O Fenwick. FADE IN INT. HARPER"
    found = rare(text, [(12, 19, "PERSON"), (34, 40, "PERSON")])
    assert [text[m.start:m.end].strip() for m in found if m.kind == "initial_before"] == ["O"]


def _mistake(text, value, kind):
    at = text.index(value)
    return _plain_mistake(SimpleNamespace(entity_type=kind, start=at, end=at + len(value)), text)


@pytest.mark.parametrize("text, value, kind", [
    ("A box of 3m x 1m", "3m", "AGE"), ("For adults aged 20-40", "20", "AGE"), ("Sales in April rose", "April", "MEDICAL"), ("Destination: TBD", "TBD", "LOCATION"),
    ("Ammonia 7664-41-7 in a tank", "7664-41-7", "ID"), ("Week 5-10: build", "5-10", "ID"), ("Lens 26-260mm", "26-260mm", "ID"), ("A wide-screen set", "wide-screen", "USERNAME"),
    ("Dear Helpdesk,", "Helpdesk", "PERSON"),
])
def test_plain_mistakes(text, value, kind):
    assert _mistake(text, value, kind)


@pytest.mark.parametrize("text, value, kind", [
    ("She is 34 years old", "34", "AGE"), ("The baby is 8m old", "8m", "AGE"), ("Must be at least 47 years old", "47", "AGE"), ("Case 7664-41-8", "7664-41-8", "ID"),
    ("Dr. Sun called", "Sun", "PERSON"), ("Ms. Eta Price", "Eta", "PERSON"), ("Username: silver-fox", "silver-fox", "USERNAME"), ("Status: self-employed", "self-employed", "USERNAME"), ("April Fenwick", "April Fenwick", "PERSON"),
])
def test_what_stays(text, value, kind):
    assert not _mistake(text, value, kind)
