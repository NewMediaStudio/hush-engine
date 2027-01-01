"""The learned model in detectors/word_model.py. Every value here is invented."""

import random
import sys
from pathlib import Path

import numpy as np
import pytest

from hush_engine.detection_config import get_config
from hush_engine.detectors import PIIDetector, word_model

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import word_model_texts  # noqa: E402


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


@pytest.fixture
def switch(monkeypatch):
    return lambda on: monkeypatch.setitem(get_config().config["enabled_integrations"], "word_model", on)


def visible(detector, text, value):
    hidden = set()
    for e in detector.analyze_text(text):
        hidden.update(range(e.start, e.end))
    at = text.index(value)
    return any(text[i].isalnum() and i not in hidden for i in range(at, at + len(value)))


@pytest.mark.parametrize("text,value", [
    ("Packing list for shipment KTRM-220418 is attached. Please sign on delivery.", "KTRM-220418"),
    ("The technician was sent to 14 Wexcombe hollow, Port Tamsin to look at the boiler.", "14 Wexcombe hollow, Port Tamsin"),
    ("Goods go by truck M482-7719-350-62 and leave at noon.", "M482-7719-350-62"),
    ("The guest list was drawn up by Ngozi Valdrésson Oyelade on Monday.", "Ngozi Valdrésson Oyelade"),
])
def test_it_finds_values_by_what_is_around_them(text, value):
    hidden = {i for m in word_model.find_unseen(text, []) for i in range(m.start, m.end)}
    at = text.index(value)
    assert all(i in hidden for i in range(at, at + len(value)) if text[i].isalnum())


def test_the_engine_uses_it(detector, switch, monkeypatch):
    text = "Zug zug zug 42"
    monkeypatch.setattr("hush_engine.detectors.pii_detector.find_unseen", lambda t, seen: [word_model.Match(0, 3, "USERNAME", 0.85, "word_model")])
    switch(False)
    assert visible(detector, text, "Zug")
    switch(True)
    assert not visible(detector, text, "Zug")


def test_it_only_adds(detector, switch):
    text = "From: Ines Okafor <ines@example.org>\nTo: Tomas Lindqvist\n\nTomas, order QX-5581-B goes to 9 Harrow Lane, Leeds. Call 020 7946 0321."
    switch(False)
    before = {(e.start, e.end, e.entity_type) for e in detector.analyze_text(text)}
    switch(True)
    after = detector.analyze_text(text)
    assert before <= {(e.start, e.end, e.entity_type) for e in after}
    assert before == {(e.start, e.end, e.entity_type) for e in after if e.pattern_name != "word_model"}


@pytest.mark.parametrize("text", [
    "def total(items):\n    count = items.shape[0]\n    assert count == 417\n    return count * 2.5\n",
    "The valve is tested twice. Close it, wait ten minutes and measure the pressure again.",
    "File the 1099-MISC and the 10-K in March. Capacity is 29% and parts follow ISO 9001:2015.",
    "482913", "7,450.00", "Oak Desk", "Quantity", "Warehouse B",
    "GET /assets/app.5c1e77d2.js HTTP/1.1 304 0",
])
def test_it_leaves_ordinary_text_alone(text):
    assert word_model.find_unseen(text, []) == []


def test_a_type_that_is_switched_off_stays_visible(detector, switch, monkeypatch):
    switch(True)
    monkeypatch.setattr(type(get_config()), "is_enabled", lambda self, kind: kind != "ID")
    assert not [e for e in detector.analyze_text("Packing list for shipment KTRM-220418 is attached.") if e.entity_type == "ID"]


def test_without_its_weights_the_engine_still_works(detector, switch, monkeypatch):
    switch(True)
    monkeypatch.setattr(word_model, "_model", lambda: None)
    assert any(e.entity_type == "EMAIL_ADDRESS" for e in detector.analyze_text("Write to ines@example.org today."))


def test_answers_are_whole_numbers():
    model = word_model._model()
    scores = model.scores(word_model.describe("Ask Ines Okafor about order QX-5581-B."))
    assert scores.dtype == np.int64 and scores.shape[1] == len(word_model.KINDS) + 1
    assert model.rows.shape == (1 << word_model.BITS, scores.shape[1] + model.mix.shape[0])
    # Far from the limits of the number types, even if every description had the largest weight
    assert len(word_model.describe("a").rows[0]) * 127 < 2 ** 31


def test_size():
    assert (word_model.FOLDER / "weights.npz").stat().st_size < 15e6


@pytest.mark.parametrize("text", ["", "   ", "\n\n", "x", "::", "\u200b", "a\tb\tc\n", "|||", "=\n=", "\ud800 broken"])
def test_odd_texts(text):
    assert isinstance(word_model.find_unseen(text, []), list)


@pytest.mark.parametrize("before,value,ok", [
    ("password is ", "Kestrel#4471", True), ("pin: ", "48213", True), ("agent=", "Safari", False), ("token = ", "self.reader", False),
    ("sha256 ", "9f2c41d07be8", False), ("key version ", "2.14.0", False), ("the password\n", "Kestrel#4471", False)])
def test_a_password_needs_a_word_for_it(before, value, ok):
    assert word_model._secret(before + value, len(before), len(before + value)) is ok


@pytest.mark.parametrize("value,ok", [("9:00 to 17:30", False), ("20 minutes", False), ("10:15 - 12:45", False), ("4 March 1988", True), ("1988-03-04", True)])
def test_a_time_alone_is_left_to_the_rules(value, ok):
    assert word_model._possible(value, "WHEN") is ok


@pytest.mark.parametrize("value,left", [
    ("SSN 473 081 131", "473 081 131"), ("QX-5581, DOB", "QX-5581"), ("Borrower Ines Okafor", "Ines Okafor"), ("Ines Okafor", "Ines Okafor"), ("ID-5581", "ID-5581")])
def test_labels_stay_readable(value, left):
    a, b = word_model._trimmed(value, 0, len(value))
    assert value[a:b] == left


@pytest.mark.parametrize("part,whole", [("5581", "QX-5581-B"), ("QX", "QX-5581-B")])
def test_a_part_of_a_code_becomes_the_whole_code(part, whole):
    text = 'id="QX-5581-B", next'
    a = text.index(part)
    a, b = word_model._whole(text, a, a + len(part))
    assert text[a:b] == whole


def test_training_texts_mark_their_values():
    r = random.Random(4)
    text, spans = "Dear Ines Okafor, Ines, your number is QX-5581-B.", [[5, 9, "first_name"], [10, 16, "last_name"], [18, 22, "first_name"], [39, 48, "customer_id"]]
    for _ in range(50):
        new, places = word_model_texts.varied(text, spans, r)
        values = [new[a:b] for a, b, _ in places]
        assert values[0] == values[2] and new.startswith("Dear ") and new.endswith(".") and all(values)
        changed, same = word_model_texts.other_case(new, places, r)
        assert len(changed) == len(new) and same == places
        new, places = word_model_texts.people(r)
        assert all(0 <= a < b <= len(new) and new[a:b].strip() for a, b, _ in places)
        assert word_model_texts.clean(r)[1] == []
