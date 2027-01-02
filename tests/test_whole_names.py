"""The rest of a name, nicknames and later mentions. All names are invented."""

import unicodedata

import pytest

from hush_engine.detectors import PIIDetector


@pytest.fixture(scope="module")
def visible():
    detector = PIIDetector()

    def rest(text):
        hidden = {i for e in detector.analyze_text(text) for i in range(e.start, e.end)}
        return "".join("_" if i in hidden else c for i, c in enumerate(text))
    return rest


@pytest.mark.parametrize("text,names", [
    ("We sent the file to Annegret von der Wieden yesterday.", ["Annegret", "von", "Wieden"]),
    ("We sent the file to Sanne van den Heuvelink/Ann Lee.", ["Sanne", "van", "Heuvelink"]),
    ("The buyer (Noura bint Khalid Al Harthi) agreed.", ["Noura", "bint", "Khalid", "Harthi"]),
    ("Thaís dos Santos Queirós is a nurse.", ["Thaís", "dos", "Santos", "Queirós"]),
    ("Seen by Quang Huy Đặng on Monday.", ["Quang", "Đặng"]),
    ('Maude "Zuzi" Tilling is our guide. Zuzi likes tea.', ["Maude", "Zuzi", "Tilling"]),
    ("Desmond (Zuzi) Achterly is our guide.", ["Desmond", "Zuzi", "Achterly"]),
    ("Maude Tilling goes by Zuzi at work. Zuzi likes tea.", ["Zuzi"]),
    ("My name is Maude Tilling but call me Zuzi. Thanks, Zuzi", ["Zuzi"]),
    ("Dear Ann Lee & Mallory Ibarra-Banks,", ["Mallory", "Ibarra", "Banks"]),
    ("**Principal:** Tilling, Maude\n**Date:** 1 May", ["Tilling", "Maude"]),
    ("Desmond Achterly called.\n\nNOTE: ACHTERLY WANTS A REFUND, told desmond to wait", ["ACHTERLY", "desmond"]),
    ("The policy of Ștefănița Pârvulescu, aged 40, ended.", ["tef", "rvulescu"]), ("Signed by Thùy Dương Trịnh. Note: THUY DUONG TRINH is late.", ["Th", "ng", "nh", "THUY", "DUONG", "TRINH"]),
    ("Dear Ioana-Mădălina Țurcanu,\n\nYour claim", ["Ioana", "lina", "urcanu"]), ("The report by Ħanna Buġeja was late.", ["anna", "eja"]), ("| 1 | Żaneta Brzęczyńska | open |", ["aneta", "ska"]),
    ("We sent it to Søren Bjørnskjold and D’Arcy O’Maonaigh today.", ["ren", "skjold", "Arcy", "Maonaigh"]), ("We gave it to Fiorenza Colantuoni today.", ["Fiorenza", "Colantuoni"]),
    ("The file was managed by Jai.", ["Jai"]), ("It was late, and Ottoline said so.", ["Ottoline"]),
    ("Contact Mx. Maude Tilling, desk 4", ["Mx", "Maude", "Tilling"]),
])
@pytest.mark.parametrize("form", ["NFC", "NFD"])      # ă as one character, or as a and its accent
def test_no_part_of_a_name_stays(visible, text, names, form):
    left = visible(unicodedata.normalize(form, text))
    assert not [n for n in names if unicodedata.normalize(form, n) in left], left


@pytest.mark.parametrize("text", [
    "The museum of old boats opens at nine.", "Call me Monday about the plan (Draft) we made.", "Full Truckload rates are due on receipt.", "The plan goes by the book.",
    "A small café served crème brûlée in the old château.", "The Café Central closed early.", "I've thought about it, and the Consignor signed the Petition.",
])
def test_ordinary_text_stays(visible, text):
    words = [w for w in text.replace("(", "").replace(")", "").split() if w not in ("Monday", "nine.")]
    left = visible(text)
    assert all(w in left.replace("(", "").replace(")", "") for w in words), left


def test_countries_and_continents_are_no_people(visible):
    left = visible("She studied at a Lycée in México, and later she taught 30 students in Africa.")
    assert all(word in left for word in ("Lycée", "México", "Africa"))
