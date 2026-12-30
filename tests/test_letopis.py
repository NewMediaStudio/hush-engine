"""Letopis is optional: off by default, and harmless when it is not there."""

import pytest

from hush_engine.detection_config import DEFAULT_INTEGRATIONS, get_config
from hush_engine.detectors import PIIDetector, letopis
from hush_engine.detectors.names_addresses import tidy_person_spans
from hush_engine.detectors.structured import Match

# Not in the list of names, so the engine alone misses it
TEXT = "hi im zorblat quimbly, the meeting is at noon"


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


@pytest.fixture
def switch(monkeypatch):
    def turn(on):
        monkeypatch.setitem(get_config().config["enabled_integrations"], "letopis", on)
    return turn


def names(detector):
    return {e.text for e in detector.analyze_text(TEXT) if e.entity_type == "PERSON"}


def test_off_by_default():
    assert DEFAULT_INTEGRATIONS["letopis"] is False


def test_used_only_when_switched_on(detector, switch, monkeypatch):
    calls = []
    monkeypatch.setattr(letopis, "find_with_letopis", lambda t: calls.append(t) or [Match(6, 21, "PERSON", 0.85, "letopis")])
    switch(False)
    assert "zorblat quimbly" not in names(detector) and not calls
    switch(True)
    assert "zorblat quimbly" in names(detector) and calls


def test_missing_model_is_reported_and_detection_goes_on(detector, switch, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(letopis, "_model", None)
    monkeypatch.setattr(letopis, "_failed", False)
    monkeypatch.setenv("HUSH_LETOPIS_MODEL", str(tmp_path))
    switch(True)
    found = {e.text for e in detector.analyze_text("Write to linda@example.com")}
    assert "linda@example.com" in found
    assert "Switched on, but not used" in capsys.readouterr().err
    assert not letopis.available()


def test_real_model(detector, switch):
    if not letopis.available():
        pytest.skip("the model is not on this computer")
    switch(True)
    assert "zorblat quimbly" in names(detector)
    long = "the weather was fine. " * 200 + "ask linda garcia. " + "it rained later. " * 200
    spans = letopis.find_with_letopis(long)     # longer than the model reads at once
    assert len(spans) == 1 and "linda garcia" in long[spans[0].start:spans[0].end]


@pytest.mark.parametrize("text, expected", [
    ("Jennifer Hodges\nPhone: 271", ["Jennifer Hodges"]),
    ("Jennifer Hodges\nMaria: hello", ["Jennifer Hodges", "Maria"]),
])
def test_label_on_the_next_line_is_not_a_name(text, expected):
    end = text.index(":")
    assert [text[a:b] for a, b in tidy_person_spans(text, 0, end)] == expected
