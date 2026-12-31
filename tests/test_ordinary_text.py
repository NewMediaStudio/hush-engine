"""Ordinary words stay readable, and no value is uncovered for it."""

import pytest

from hush_engine.detectors import PIIDetector
from hush_engine.detectors.ordinary_text import QuickContextEnhancer, written_with_capitals
from presidio_analyzer.context_aware_enhancers import LemmaContextAwareEnhancer

PROSE = "The members talked about the plan for a while and then they all went home. "


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def covered(detector, text):
    out = list(text)
    for e in detector.analyze_text(text):
        out[e.start:e.end] = "#" * (e.end - e.start)
    return "".join(out)


@pytest.mark.parametrize("text", [
    "We then went to the group and asked about the energy market.",
    "The course covers Analysis & Design and nothing else.",
    "Set upload_limit and window_width in the file.",
    "The mark-up is easy to read.",
    "The desk is open from 9:00 to 17:30 and on some days 10:15 - 12:45.",
])
def test_ordinary_words_stay_readable(detector, text):
    assert "#" not in covered(detector, PROSE + text)


@pytest.mark.parametrize("text, value", [
    ("The invoice came from Bank of America Corp last week.", "Bank of America Corp"),
    ("The invoice came from Halvorsen Logistics last week.", "Halvorsen Logistics"),
    ("The invoice came from Northwind Traders Ltd last week.", "Northwind Traders Ltd"),
    ("Seen on 2024-05-04 from 9:00 to 10:30.", "2024-05-04"),
    ("Born at 14:35", "14:35"),
    ("Comment by qwertzov", "qwertzov"),
    ("They live at 14 Mill Lane, Newcastle upon Tyne.", "Newcastle upon Tyne"),
])
def test_values_stay_covered(detector, text, value):
    out = covered(detector, PROSE + text)
    at = (PROSE + text).index(value)
    assert not any(c.isalnum() for c in out[at:at + len(value)])


@pytest.mark.parametrize("text, readable, value", [
    ("Account number: 4481920375 at the branch", "Account number", "4481920375"),
    ("Phone: 212-555-0147", "Phone", "212-555-0147"),
    ("The patient is a 47-year-old who came in", "year-old", "47"),
])
def test_labels_stay_readable(detector, text, readable, value):
    out = covered(detector, text)
    assert readable in out and value not in out


def test_case_says_nothing_in_lower_case_or_capitals():
    assert written_with_capitals("Dear Anna. " + PROSE)
    assert not written_with_capitals(PROSE.lower() * 3)
    assert not written_with_capitals(PROSE.upper() * 3)


def test_same_token_as_presidio():
    tokens, starts, at = "one two  three, four".replace(",", " ,").split(), [], 0
    for t in tokens:
        starts.append(at)
        at += len(t) + 1
    for start in range(at - 1):
        assert QuickContextEnhancer._find_index_of_match_token("x", start, tokens, starts) == \
            LemmaContextAwareEnhancer._find_index_of_match_token("x", start, tokens, starts)
