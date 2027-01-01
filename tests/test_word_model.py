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
    monkeypatch.setattr("hush_engine.detectors.pii_detector.find_unseen", lambda t, seen, *_, reading=None: [word_model.Match(0, 3, "USERNAME", 0.85, "word_model")])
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
    ("SSN 615 204 387", "615 204 387"), ("QX-5581, DOB", "QX-5581"), ("Borrower Ines Okafor", "Ines Okafor"), ("Ines Okafor", "Ines Okafor"), ("ID-5581", "ID-5581")])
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


# --- Dropping weak guesses -----------------------------------------------------------------

LONG = ("The kitchen was cleaned on both days and the old shelves were taken down before the new ones arrived. Nobody had time to paint the wall, so it will "
        "be done next week, when the weather is dry and the windows can stay open. ")


@pytest.fixture
def cuts(monkeypatch):
    return lambda on: monkeypatch.setitem(get_config().config["enabled_integrations"], "word_model_cuts", on)


def guess(text, value, **about):
    from hush_engine.detectors.pii_detector import PIIEntity
    a = text.index(value)
    return PIIEntity("PERSON", value, a, a + len(value), 0.8, recognition_metadata={"recognizer_name": "PersonRecognizer", "detection_source": "names_db", **about})


def doubted(text, value):
    a = text.index(value)
    return word_model.mere_guesses(text, [(a, a + len(value))], word_model.read(text))[0]


def test_ordinary_words_are_dropped_and_names_are_not():
    assert doubted(LONG + "The shelves are made of oak.", "shelves are made")
    assert not doubted(LONG + "Please ask Ngozi Oyelade about the paint.", "Ngozi Oyelade")
    assert not doubted(LONG + "Please ask Oyelade about the paint.", "Oyelade")


def test_a_word_that_english_does_not_know_is_kept(monkeypatch):
    monkeypatch.setattr(word_model, "CERTAIN", -1000.0)         # as if the model were certain of everything
    assert doubted(LONG + "The shelves are made of oak.", "shelves")
    assert doubted(LONG + "**Cargo Description:** ten crates", "Cargo")        # in the list of work words
    assert not doubted(LONG + "Annaharper will be there to help.", "Annaharper")


@pytest.mark.parametrize("name", ["Price", "Faith", "Miles", "Bill Price", "Art", "Grace Long"])
def test_names_that_are_words_are_kept(monkeypatch, name):
    monkeypatch.setattr(word_model, "CERTAIN", -1000.0)
    assert not doubted(LONG + f"{name} signed the form yesterday.", name)


def test_short_texts_are_left_alone():
    assert not doubted("The shelves are made of oak.", "shelves")


@pytest.mark.parametrize("text", [
    "Die Küche wurde an beiden Tagen geputzt, und die alten Regale wurden abgebaut, bevor die neuen kamen. Niemand hatte Zeit, die Wand zu streichen. ",
    "La cuisine a été nettoyée les deux jours et les vieilles étagères ont été démontées avant que les nouvelles arrivent. Personne n'a eu le temps de peindre. ",
    "La cocina se limpió los dos días y los estantes viejos se quitaron antes de que llegaran los nuevos. Nadie tuvo tiempo de pintar la pared del fondo. ",
    "De keuken werd op beide dagen schoongemaakt en de oude planken werden weggehaald voordat de nieuwe kwamen. Niemand had tijd om de muur te verven. ",
    "A cozinha foi limpa nos dois dias e as prateleiras velhas foram retiradas antes de chegarem as novas. Ninguém teve tempo para pintar a parede. ",
    "Kuchnia była sprzątana przez dwa dni, a stare półki zostały zdjęte przed przyjazdem nowych. Nikt nie miał czasu pomalować ściany w pokoju. ",
    "La cucina è stata pulita in entrambi i giorni e i vecchi scaffali sono stati tolti prima che arrivassero i nuovi. Nessuno ha avuto tempo di dipingere. ",
])
def test_other_languages_are_left_alone(text):
    text += text
    reading = word_model.read(text)
    assert not any(word_model.mere_guesses(text, reading[0], reading))
    # also as a paragraph of an English text
    text = LONG + LONG + "\n\n" + text
    reading = word_model.read(text)
    inside = [p for p in reading[0] if p[0] > 2 * len(LONG) + 120]
    assert not any(word_model.mere_guesses(text, inside, reading))


@pytest.mark.parametrize("value", ["王伟", "Иванов", "Müllerova"])
def test_other_letters_are_left_alone(value):
    assert not doubted(LONG + f"It was {value} who did it.", value)


def test_only_guesses_by_one_source_are_doubted(detector):
    detector.analyze_text("warm up")
    text = LONG + "Shelves"
    weak = guess(text, "Shelves")
    assert detector._only_a_guess(weak, [])
    from dataclasses import replace
    label = replace(weak, pattern_name="labelled_name", recognition_metadata={"recognizer_name": "StructuredDetector"})
    assert not detector._only_a_guess(label, [])
    assert not detector._only_a_guess(weak, [label])                                        # a label speaks for it
    assert not detector._only_a_guess(weak, [replace(label, start=0, end=7)])               # so does the same name, proven elsewhere
    assert not detector._only_a_guess(guess(text, "Shelves", detection_source="names_db+privacy_filter"), [])
    for kind in ("ID", "USERNAME", "CREDENTIAL", "DATE_TIME", "FINANCIAL", "MEDICAL"):
        assert not detector._only_a_guess(replace(weak, entity_type=kind), [])
    for kind in ("COMPANY", "LOCATION"):        # a recognizer that a user added
        assert not detector._only_a_guess(replace(weak, entity_type=kind, recognition_metadata={"recognizer_name": "PatternRecognizer", "recognizer_identifier": "x"}), [])


def test_what_a_user_adds_is_never_dropped(cuts, monkeypatch):
    monkeypatch.setattr("hush_engine.detectors.pii_detector.mere_guesses", lambda t, spans, reading: [True] * len(spans))
    from presidio_analyzer import Pattern, PatternRecognizer
    for warm in (False, True):
        mine = PIIDetector()
        if warm:
            mine.analyze_text("warm up")
        mine.analyzer.registry.add_recognizer(PatternRecognizer(supported_entity="LOCATION", patterns=[Pattern("mine", r"\bKitchen Shelves\b", 0.9)]))
        text = LONG + "The Kitchen Shelves are made of oak."
        cuts(True)
        assert any(e.start <= text.index("Kitchen Shelves") < e.end for e in mine.analyze_text(text))


def test_the_switch_gives_back_every_guess(detector, switch, cuts, monkeypatch):
    text = LONG + "Ask Ines Okafor for the key, or write to ines@example.org."
    switch(True)
    cuts(False)
    full = {(e.start, e.end, e.entity_type) for e in detector.analyze_text(text)}
    monkeypatch.setattr("hush_engine.detectors.pii_detector.mere_guesses", lambda t, spans, reading: pytest.fail("asked while switched off"))
    assert {(e.start, e.end, e.entity_type) for e in detector.analyze_text(text)} == full
    monkeypatch.setattr("hush_engine.detectors.pii_detector.mere_guesses", lambda t, spans, reading: [True] * len(spans))
    cuts(True)
    assert {(e.start, e.end, e.entity_type) for e in detector.analyze_text(text)} <= full


def test_other_writing_systems_are_left_to_the_rules():
    for text in ("주문이 완료되었습니다. 감사합니다.", "กรุณาชำระเงินภายในสามวัน", "Инструкция находится на второй странице.", "Product name: 高级绿茶"):
        assert not word_model.find_unseen(text, [])
