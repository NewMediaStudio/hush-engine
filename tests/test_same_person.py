"""A last name alone, when the full name stands elsewhere in another form. All names are invented."""

import re

import pytest

from hush_engine.detectors.context_evidence import find_by_context, names, places_again, rest_of_addresses
from hush_engine.detectors.addresses import whole_addresses
from hush_engine.detectors.same_person import NamesOfADocument, last_names_alone


def alone(text, full=""):
    at = text.index(full) if full else 0
    return [text[m.start:m.end] for m in last_names_alone(text, [(at, at + len(full), "labelled_name")] if full else [])]


@pytest.mark.parametrize("text,full,name", [
    ("Lunara Vossk signed. INFO actor=Vossk done", "Lunara Vossk", "Vossk"), ("Lunara Vossk signed. See notes_Vossk.txt", "Lunara Vossk", "Vossk"),
    ("Lunara Vossk signed. VOSSK's file", "Lunara Vossk", "VOSSK"), ("Lunara Vossk signed. Assigned: vossk", "Lunara Vossk", "vossk"),
    ("KEOHANE, THOMAS\n\nThen Keohane left", "", "Keohane"), ("Mail lvossk@example.org\nVossk/Venn meeting", "", "Vossk"),
    ("File vossk_peter_2024.pdf. The Vossk account is late", "", "Vossk"), ("/home/lvossk/docs is full, ask Vossk", "", "Vossk"),
    ("Peter Fields signed. Then Fields left.", "Peter Fields", "Fields"), ("Peter Stone signed. Seen by STONE at 9", "Peter Stone", "STONE"),
])
def test_last_name_alone(text, full, name):
    assert text.rindex(name) in [m.start for m in last_names_alone(text, [(text.index(full), text.index(full) + len(full), "labelled_name")] if full else [])]


@pytest.mark.parametrize("text,full", [
    ("Peter Stone signed. The path is of stone. Stone walls are old.", "Peter Stone"), ("Peter Banks signed. The First Banks Group is big, and banks close.", "Peter Banks"),
])
def test_ordinary_words_stay(text, full):
    assert alone(text[len(full):] and text, full) == [full.split()[1]]


@pytest.mark.parametrize("text", ["| Widget A | 2 |\n| Widget B | 3 |", "Handle sulfuric acid. Acid burns.", "Section A. Methods are fine. Methods were tested.", "support@example.org, ask Support"])
def test_no_person_no_match(text):
    assert not alone(text)


@pytest.mark.parametrize("address", [
    "14 Tarvell Loop, Space 22, Yelmar, OH 44210, Czechia", "14 Tarvell Loop (3rd Floor), Yelmar, OH 44210, USA", "14 Tarvell Loop\nApt. No. 7\nYelmar, OH 44210\nThe Netherlands",
    "Hangar 5\n14 Tarvell Loop\nYelmar, OH 44210 Canada", "14 Tarvell Loop - Suite One - Yelmar, OH 44210 - Trinidad and Tobago", "14 Tarvell Loop | Unit B | Yelmar, OH 44210 | Côte d'Ivoire",
    "14 Tarvell Loop, Yelmar, Upper Dorne, Germany",
])
def test_every_part_of_an_address(address):
    text = f"Address: {address}\n\nThank you"
    found = whole_addresses(text) + find_by_context(text, [])
    left = list(text)
    for m in [*found, *rest_of_addresses(text, found)]:
        left[m.start:m.end] = "#" * (m.end - m.start)
    assert not re.search(r"\w", "".join(left)[9:-9])


def test_nothing_after_an_address_is_taken():
    text = "We met at 14 Tarvell Loop. Front doors open late.\nCanada is far."
    assert not list(rest_of_addresses(text, whole_addresses(text)))


def test_a_town_named_again():
    text = "The office is located in Yelmar. We like Yelmar."
    assert [m.start for m in places_again(text, find_by_context(text, []))] == [25, 41]


@pytest.mark.parametrize("text,expected", [
    ("Vossk v. Garcia was heard.", {"Vossk", "Garcia"}), ("State v. Garcia was heard.", set()), ("Home Team v. Away Team", set()),
    ("The patient, Tuomari, is well. Tuomari left.", {"Tuomari"}), ("Orvane's email is old.", {"Orvane"}), ("The customer ID, 44, is old", set()), ("The student handbook, by email", set()),
])
def test_names_in_more_places(text, expected):
    assert {text[m.start:m.end] for m in names(text)} == expected


def test_the_label_filter_leaves_proven_names():
    """Fields is also a word, and the filter for headings and labels drops such words."""
    from hush_engine.detectors.pii_detector import PIIDetector
    text = "Peter Fields signed the form.\n\nThen Fields left the room."
    at = text.rindex("Fields")
    assert any(e.start <= at and at + 6 <= e.end for e in PIIDetector().analyze_text(text))


@pytest.mark.parametrize("code,visible", [
    ("Vossk_1040_2025.pdf", "10402025pdf"), ("scan-vossk-2.png", "scan2png"), ("LunaraVossk7", "7"), ("TaxVossk2024", "Tax2024"), ("2024.05.VOSSK.docx", "202405docx"),
    ("Vosskamp_2024.pdf", "Vosskamp2024pdf"), ("prevossk_1", "prevossk1"),
])
def test_name_as_a_whole_part_of_a_file_name_or_code(code, visible):
    document = NamesOfADocument()
    document.add("Peter Vossk", [(0, 11, "labelled_name")])
    document.add("Name: Lunara Vossk", [(6, 18, "labelled_name")])
    document.first.add("lunara")
    hidden = {i for m in document.matches(code) for i in range(m.start, m.end)}
    assert "".join(c for i, c in enumerate(code) if i not in hidden and c.isalnum()) == visible


def test_a_name_that_is_a_word_keeps_ordinary_codes():
    document = NamesOfADocument()
    document.add("Peter Stone", [(0, 11, "labelled_name")])
    assert [m.start for m in document.matches("Stone_lease.pdf, stone-built, long_stone_wall.txt, Stone walls")] == [0]
