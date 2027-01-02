"""The rule for doubtful labels in test sets. All values are invented."""

import pytest

from evaluation.label_check import count, missed, why_doubtful


def why(label, value, before="The Form says: ", after=" End."):
    return why_doubtful(label, before + value + after, len(before), len(before) + len(value))


@pytest.mark.parametrize("label, value, reason", [
    ("state", "STATE OF", "field"), ("county", "County of ________", "field"), ("name", "____________", "empty"), ("state", "N/A", "empty"),
    ("email", "[Email Address]", "empty"), ("ssn", "XXX-XX-XXXX", "empty"), ("first_name", "[Your Name]", "empty"),
    ("email", "via email", "field"), ("password", "Temporary Password", "field"), ("first_name", "Guest First Name", "field"),
    ("pin", "the same", "impossible"), ("state", "local", "impossible"), ("state", "in", "impossible"), ("http_cookie", "_visits", "impossible"),
])
def test_labels_in_doubt(label, value, reason):
    assert why(label, value) == reason


@pytest.mark.parametrize("label, value", [
    ("last_name", "Street"), ("last_name", "Key"), ("first_name", "Guest"), ("last_name", "Field"), ("state", "Ohio"), ("city", "Reading"),
    ("password", "welcome"), ("password", "password1"), ("pin", "4821"), ("email", "ana.ruiz (at) example.org"), ("email", "ana.example.org"),
    ("http_cookie", "sid=ab"), ("http_cookie", "a81f"), ("user_name", "admin"), ("customer_id", "QWERTZ"), ("license_plate", "MYCAR"),
    ("street_address", "Farm Road"), ("unique_id", "[A-1029]"), ("company_name", "State Street"), ("name", "May Banks"), ("street_address", "State Street"),
    ("county", "Garden County"), ("state", "ID"), ("email", "415-555-0147"), ("ssn", "Inuit"), ("first_name", "[Marisol]"), ("last_name", "Blank"), ("url", "[https://example.org/help]"),
])
def test_labels_that_count(label, value):
    assert why(label, value) is None


def test_a_town_in_small_letters_counts_where_nobody_uses_capitals():
    text = "i moved to reading last year"
    assert why_doubtful("city", text, 11, 18) is None


def test_the_plain_count_is_untouched_and_engines_are_treated_alike():
    docs = [{"text": "STATE OF / Ana Ruiz", "spans": [[0, 8, "state"], [11, 19, "name"]]}]
    nothing, one, both = [[]], [[[11, 19, "PERSON"]]], [[[0, 19, "X"]]]
    assert count(docs, nothing) == {"documents": 1, "showing": 1, "showing_beyond_doubt": 1, "values": 2, "values_beyond_doubt": 1}
    assert count(docs, one) == {"documents": 1, "showing": 1, "showing_beyond_doubt": 0, "values": 1, "values_beyond_doubt": 0}
    assert count(docs, both)["showing"] == 0
    assert missed(docs[0]["text"], docs[0]["spans"], [[11, 14, "PERSON"]])[1][3] is None
