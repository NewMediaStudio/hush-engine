"""The second reading in detectors/second_reader.py. Every value here is invented."""

import numpy as np
import pytest

from hush_engine.detection_config import get_config
from hush_engine.detectors import PIIDetector, second_reader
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
    ("The Voucher Overview is on page two.", "Voucher Overview", "PERSON", True),
    ("Ask the Packing Desk about it.", "Packing Desk", "COMPANY", True),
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
    assert not taken_back("The Voucher Overview is on page two.".join(AROUND), "Voucher Overview", "PERSON", {"Overview"})


def test_it_takes_nothing_back_in_a_short_text():
    assert not taken_back("The Voucher Overview is on page two.", "Voucher Overview", "PERSON")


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
    monkeypatch.setattr(second_reader, "_readers", lambda: [])
    assert spans() == off


def test_the_same_word_elsewhere():
    x, group = np.array([[1.0], [5.0], [3.0], [5.0], [2.0]], np.float32), np.array([0, 1, 1, 1, 2])
    assert second_reader._others(x, group, -12)[:, 0].tolist() == [-12, 5, 5, 5, -12]
    x[3] = 4
    assert second_reader._others(x, group, -12)[:, 0].tolist() == [-12, 4, 5, 5, -12]


def test_a_long_text_in_parts_reads_the_same():
    _, net = second_reader._readers()[0]
    x = np.random.default_rng(1).normal(size=(9000, len(net.mean))).astype(np.float32)
    assert np.allclose(net(x), net._some(x), atol=1e-3)


@pytest.mark.parametrize("text", [
    "The desk is open from 9:05 to 17:35 and on some days 11:25 - 12:55.", "The shop is open 9:25-16:35 and has been since 2031, every day but Sunday.",
    "She studied law, and later she taught 30 students in Africa and wrote about it.",
])
def test_hours_years_and_continents_stay_readable(detector, text):
    assert not detector.analyze_text(text) and not detector.analyze_text(text.join(AROUND))


def test_what_the_reader_is_sure_of_stays_hidden_although_it_looks_ordinary(detector):
    line = "The primary contact for any urgent matters is Ocean, who can be reached at the email below."
    assert hidden(detector, line.join(AROUND), "Ocean")
