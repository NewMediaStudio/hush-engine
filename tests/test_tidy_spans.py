"""Company and place matches are cut to their own words, and no longer swallow a name."""

import pytest

from hush_engine.detectors import PIIDetector
from hush_engine.detectors.names_addresses import tidy_person_spans, tidy_place_or_firm


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def hidden(detector, text, value):
    covered = {i for e in detector.analyze_text(text) for i in range(e.start, e.end)}
    at = text.index(value)
    return all(i in covered for i in range(at, at + len(value)) if text[i].isalnum())


@pytest.mark.parametrize("text, kind, left", [
    ("matter of concern because investments", "COMPANY", None),
    ("Find innovative solutions", "COMPANY", None),
    ("invoice for meridian health group", "COMPANY", "meridian health group"),
    ("Meet us to explain to my group", "COMPANY", None),
    ("station in Peru", "LOCATION", "Peru"),
    ("discharged on March", "LOCATION", None),
    ("invoice for Tremblay Group", "COMPANY", "Tremblay Group"),
    ("First National Bank", "COMPANY", "First National Bank"),
    ("acme trading ltd", "COMPANY", "acme trading ltd"),
    ("12 Main street", "LOCATION", "12 Main street"),
    ("via Roma", "LOCATION", "via Roma"),
])
def test_places_and_firms(text, kind, left):
    span = tidy_place_or_firm(text, 0, len(text), kind)
    assert (text[slice(*span)] if span else None) == left


@pytest.mark.parametrize("text, names", [
    ("Karissa's", ["Karissa"]), ("Wilkie Hardie’s", ["Wilkie Hardie"]), ("Lynsey Deckow\tPorter", ["Lynsey Deckow", "Porter"]), ("O'Brien", ["O'Brien"]),
])
def test_names(text, names):
    assert [text[a:b] for a, b in tidy_person_spans(text, 0, len(text))] == names


@pytest.mark.parametrize("text, name", [
    ("Wilkie Hardie's lease ends in August, and he wants to stay another year.", "Wilkie Hardie"),
    ("After the accident Kelley Wiza drove himself to the hospital.", "Kelley Wiza"),
])
def test_an_unlisted_name_stays_hidden(detector, text, name):
    assert hidden(detector, text, name)
