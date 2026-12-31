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


@pytest.mark.parametrize("text", [
    '{"user_id": 7, "contact_phone": null, "order_total": 12}',
    "level=info billing_address=none shipping-method=ground",
    "settings:\n  customer_segment: retail\n  retry-count: 4\n",
    '{"unit_price": 4, "cust_ref": "blue"}',
])
def test_field_names_are_not_usernames(detector, text):
    assert [e.text for e in detector.analyze_text(text) if e.entity_type == "USERNAME"] == []


@pytest.mark.parametrize("text, value", [
    ('{"username": "jane_doe", "page_size": 2}', "jane_doe"),
    ("user=sara_lind42 action=open", "sara_lind42"),
    ("username=blue_falcon", "blue_falcon"),
    ("login: mike.ross", "mike.ross"),
    ("handle: @paul_west", "paul_west"),
    ('"assignee": "tom-baker"', "tom-baker"),
    ("jane_doe: see you at noon", "jane_doe"),
    ('{"mary_jones": {"score": 4}}', "mary_jones"),
    ("zxq_77: hello there", "zxq_77"),
])
def test_usernames_beside_a_colon_stay_hidden(detector, text, value):
    assert value in [e.text for e in detector.analyze_text(text) if e.entity_type == "USERNAME"]
