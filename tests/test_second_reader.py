"""The second reading in detectors/second_reader.py. Every value here is invented."""

import numpy as np
import pytest

from hush_engine.detection_config import get_config
from hush_engine.detectors import PIIDetector, page_reader, second_reader
from hush_engine.detectors.word_model import describe

AROUND = ("The boxes had to be carried up the stairs by hand, which took the whole morning. Please close the windows in the meeting room until the paint is dry.\n\n",
          "\n\nThe rest of the plan stays as it was, and the next delivery of paper and ink is due at the end of the week.")


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


@pytest.fixture
def switch(monkeypatch):
    return lambda on: monkeypatch.setitem(get_config().config["enabled_integrations"], "second_reader", on)


def hidden(detector, text, value):
    at, seen = text.index(value), {i for e in detector.analyze_text(text) for i in range(e.start, e.end)}
    return all(i in seen for i in range(at, at + len(value)) if text[i].isalnum())


def reading(text, private):
    """A reading in which only the words of `private` are private, and the rest is ordinary beyond doubt."""
    page, scale = describe(text), second_reader._model().scale
    score = np.zeros((len(page.places), 10), np.int64)
    score[:, 1:] = np.array([(9 if text[a:b] in private else -9) * scale for a, b in page.places])[:, None]
    return page.places, score


def taken_back(text, value, kind, private=()):
    at = text.index(value)
    return second_reader.takes_back(text, [(at, at + len(value), kind)], reading(text, private))[0]


@pytest.mark.parametrize("line,value,kind,gone", [
    ("The Voucher Overview is on page two.", "Voucher Overview", "COMPANY", True),
    ("Ask the Packing Desk about it.", "Packing Desk", "LOCATION", True),
    ("Our Packing Desk is closed.", "Packing Desk", "PERSON", False),              # it may be somebody
    ("Send it with Grace Tilbury.", "Grace Tilbury", "PERSON", False),              # a name we know
    ("Religious belief: Stonekeeper", "Stonekeeper", "PERSON", False),              # about somebody
    ("He left Norway by train.", "Norway", "LOCATION", False),                      # a country
    ("The order is QX-5581.", "QX-5581", "ID", False),
    ("It costs $40 in all.", "$40", "FINANCIAL", False),
    ("We start at 1730 sharp.", "1730", "DATE_TIME", False),
    ("His blood pressure is high.", "blood pressure", "MEDICAL", False),
    ("Login for wrenfold is ready.", "wrenfold", "USERNAME", False),
])
def test_what_it_may_take_back(line, value, kind, gone):
    assert taken_back(line.join(AROUND), value, kind) == gone


def test_one_private_word_keeps_the_find():
    assert not taken_back("The Voucher Overview is on page two.".join(AROUND), "Voucher Overview", "COMPANY", {"Overview"})


def test_it_takes_nothing_back_in_a_short_text():
    assert not taken_back("The Voucher Overview is on page two.", "Voucher Overview", "COMPANY")


@pytest.mark.parametrize("text", ["", "482913", "Oak Desk", "Warehouse B", "Total due"])
def test_it_leaves_cells_alone(text):
    assert second_reader.read_again(text, []) is None


@pytest.mark.parametrize("line,name", [
    ("The photos were taken by Will Black.", "Will Black"), ("Who brings what:\n- Glen: bread\n- nobody yet: plates", "Glen"), ("## Sandy Battle\n\nResponsible for the keys.", "Sandy Battle"),
    ("| First | Last | Seat |\n|---|---|---|\n| Sue | Bond | 4 |", "Bond"), ("The office told us that Chance Wall paid the bill.", "Chance Wall"),
])
def test_people_called_like_a_word_stay_hidden(detector, line, name):
    assert hidden(detector, line.join(AROUND), name)


def test_without_its_files_or_switched_off_the_engine_works_as_before(detector, switch, monkeypatch):
    text = "From: Ines Okafor <ines@example.org>\nTo: Tomas Lindqvist\n\nTomas, order QX-5581-B goes to 9 Harrow Lane, Leeds.".join(AROUND)
    spans = lambda: [(e.start, e.end, e.entity_type) for e in detector.analyze_text(text)]
    switch(False)
    off = spans()
    switch(True)
    monkeypatch.setattr(second_reader, "_page_reader", lambda: None)
    assert spans() == off


def test_a_long_text_in_pieces_reads_as_in_one(monkeypatch):
    net, text = second_reader._page_reader(), "Please send the blue folder to Ines Okafor before noon. ".join(AROUND) * 12
    places = describe(text).places
    page, flags = page_reader.describe_page(text, places), page_reader.hidden_by_rules(places, [])
    assert len(places) > page_reader.SIZE
    pieces = net.scores(page, flags)
    monkeypatch.setattr(page_reader, "SIZE", len(places))
    private = [s[:, 1:].max(1) > s[:, 0] for s in (pieces, net.scores(page, flags))]
    assert private[0].any() and (private[0] == private[1]).mean() > 0.99


@pytest.mark.parametrize("text", [
    "The desk is open from 9:05 to 17:35 and on some days 11:25 - 12:55.", "The shop is open 9:25-16:35 and has been since 2031, every day but Sunday.",
    "She studied law, and later she taught 30 students in Africa and wrote about it.",
])
def test_hours_years_and_continents_stay_readable(detector, text):
    assert not detector.analyze_text(text) and not detector.analyze_text(text.join(AROUND))


def test_what_the_reader_is_sure_of_stays_hidden_although_it_looks_ordinary(detector):
    line = "The primary contact for any urgent matters is Ocean, who can be reached at the email below."
    assert hidden(detector, line.join(AROUND), "Ocean")


@pytest.mark.parametrize("line,words", [
    ("In stock: 40 boxes, Refill Point: 12 boxes, Supplier: none so far", "Refill Point"), ("**Expected delay:** Minimal, estimated at 20 minutes, and nobody has to wait outside.", "Minimal"),
    ("| Spelling Rules | The word must have eight letters, and one of them is a capital |", "Spelling Rules"), ("The tower told both planes to use Runway 27, climb and wait.", "Runway"),
])
def test_in_a_line_ordinary_words_stay_readable(detector, line, words):
    at = line.index(words)
    assert not any(e.start < at + len(words) and at < e.end for e in detector.analyze_text(line)), [(e.text, e.entity_type) for e in detector.analyze_text(line)]


@pytest.mark.parametrize("line,value", [
    ("Order QX-5581 dated 2031-04-02 for the blue tiles, sent to Tilburnshire by road on Monday.", "Tilburnshire"), ("This contract is subject to the laws of Uruguay, and both sides have read it.", "Uruguay"),
    ("| Zubeida Quillfeather | 31 | female | second floor | Open | 2031-04-02 |", "Zubeida Quillfeather"),
])
def test_in_a_line_it_still_finds_people_and_places(detector, line, value):
    assert hidden(detector, line, value)
