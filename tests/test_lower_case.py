"""Names, addresses, firms and IDs typed without capitals."""

import pytest

from hush_engine.detectors.lower_case import lower_case_names, lower_case_places
from hush_engine.detectors.name_evidence import complete_names
from hush_engine.detectors.names_addresses import find_names_and_addresses
from hush_engine.detectors.structured import Match, find_structured


def found(text):
    return [text[m.start:m.end] for m in [*lower_case_names(text), *lower_case_places(text)]]


@pytest.mark.parametrize("text, private", [
    ("please call linda garcia about the lease", "linda garcia"),
    ("we met wei v. patel at noon", "wei v. patel"),
    ("i confirm that nakamura, siobhan has rented the unit", "nakamura, siobhan"),
    ("the lease goes to hassan al-masri this week", "hassan al-masri"),
    ("omar will send comments", "omar"),
    ("send it to 73 washington drive, denver, co  80271 today", "73 washington drive, denver, co  80271"),
    ("9712 elm road\nmontreal, qc  h3b 1v2", "9712 elm road\nmontreal, qc  h3b 1v2"),
    ("we met baxter & cole llp in denver", "baxter & cole llp"),
])
def test_found(text, private):
    assert private in found(text)


@pytest.mark.parametrize("text", [
    "a long walk in the park may bring joy, and the young will win",
    "in april or june we go to paris, jordan or virginia", "she came from virginia to paris",
    "it is a 15 minute drive, then rest", "it took 3 long way. ok", "there are 2 people in line, or 10000 of them",
    "la casa blanca de maria es muy bonita y grande para todos nosotros cuando vamos con carlos",
])
def test_left_alone(text):
    assert found(text) == []


@pytest.mark.parametrize("value", ["jejpo5482s", "giky460717mjcdpd08"])
def test_ids(value):
    assert [value] == [value[m.start:m.end] for m in find_structured(value) if m.entity_type == "NATIONAL_ID"]


@pytest.mark.parametrize("text, part, whole", [
    ("Contact Peggy Stone DDS today", "Peggy Stone", "Peggy Stone DDS"),
    ("Customer William Day paid", "William", "William Day"),
    ("The Launch of Linda Garcia", "Garcia", "Linda Garcia"),
])
def test_half_a_name_is_completed(text, part, whole):
    at = text.index(part)
    assert [whole] == [text[m.start:m.end] for m in complete_names(text, [Match(at, at + len(part), "PERSON", 0.8, "")])]


def test_name_in_an_email_header():
    text = 'From: Peggy Vaughn <a@b.com>\nTo: "Garcia, Linda" <l@x.org>, Sales Team <s@x.org>'
    assert [text[m.start:m.end] for m in find_names_and_addresses(text)] == ["Peggy Vaughn", "Garcia, Linda"]
