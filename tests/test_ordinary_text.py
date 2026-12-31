"""Ordinary words stay readable, and no value is uncovered for it."""

import pytest

from hush_engine.detectors import PIIDetector
from hush_engine.detectors.ordinary_text import QuickContextEnhancer, without_labels, written_with_capitals
from hush_engine.detectors.pii_detector import PIIEntity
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


@pytest.mark.parametrize("text, value", [
    ("Customer ID: ID-20417", "ID-20417"),
    ("Your account ACCT-204175 is open", "ACCT-204175"),
    ("Account number: ACCT20417538", "ACCT20417538"),
    ("The code ORDER-20417 is on the slip", "ORDER-20417"),
    ("ACCT 20417538", "ACCT 20417538"),
    ("Account number: 4481-920-375", "4481-920-375"),
    ("Acct #20417538", "20417538"),
])
def test_a_prefix_is_part_of_the_value(text, value):
    entity = PIIEntity("NATIONAL_ID", text, 0, len(text), 0.9)
    trimmed, = without_labels([entity], text)
    assert value in trimmed.text


def test_only_the_label_is_cut_off():
    text = "Account number: 4481920375"
    trimmed, = without_labels([PIIEntity("BANK_NUMBER", text, 0, len(text), 0.9)], text)
    assert trimmed.text == "4481920375"


@pytest.mark.parametrize("text, value", [
    ("Customer ID: ACCT#20417", "ACCT#20417"),
    ('{"customer_id": "ID#20417"}', "ID#20417"),
    ("customer_id,plan\nPolicy 881-204-7,gold", "Policy 881-204-7"),
])
def test_a_label_word_inside_a_labelled_value_is_part_of_it(detector, text, value):
    at = text.index(value)
    assert not any(c.isalnum() for c in covered(detector, text)[at:at + len(value)])
