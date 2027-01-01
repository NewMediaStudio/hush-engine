"""Places and names on the engine's lists, and values that one label gives away. Everything here is invented."""

import pytest

from hush_engine.detectors.known_words import known


def found(text, seen=()):
    return {text[m.start:m.end] for m in known(text, list(seen))}


@pytest.mark.parametrize("text, value", [
    ("Country of Origin: Norway", "Norway"),
    ("a Chile-based supplier", "Chile"),
    ("Territory: French Guiana", "French Guiana"),
    ("The office in Saskatchewan closed.", "Saskatchewan"),
    ("SHIPPED TO PORTUGAL", "PORTUGAL"),
    ("It was tested at Tamblehaven on Monday.", "Tamblehaven"),
    ("Shipper: Ross, Anna", "Ross, Anna"),
    ("The team includes t.vossler, a clerk.", "t.vossler"),
    ("Doors close at 0745 hours.", "0745 hours"),
    ("Signature: 448120", "448120"),
    ("Component QK7RANDOTWLM arrived", "QK7RANDOTWLM"),
    ("signed by Tamble and Sons", "Tamble and Sons"),
])
def test_found(text, value):
    assert value in found(text)


@pytest.mark.parametrize("text", [
    "I was reading on a mobile in a nice bath.", "We report on transport and support.", "The hull and the turkey sandwich.",
    "PROCESSOR12 and COVID19 and WINDOWS2000", "e.g. a clerk, i.e. one person", "Ask Jordan about it.", "Meet at 12:30:15.",
    "see www.france.example/italy and src/peru.py", "Thanks,\nsupport",
])
def test_left_alone(text):
    assert found(text) <= {"www"}


def test_only_what_is_still_readable():
    text = "Origin: Norway"
    assert found(text, [(8, 14, "LOCATION")]) == set()
