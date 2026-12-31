"""Letopis is optional: off by default, and harmless when it is not there."""

import json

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


# Token places as tokenizers 0.22.2 gave them with the model's own tokenizer
PLACES = [
    ("hi linda", ["▁hi", "▁linda"], [(0, 2), (2, 8)]),
    ("  hi", ["▁", "▁hi"], [(0, 1), (1, 4)]),
    ("\n hi\n\n\nyo", ["\n", "▁hi", "\n\n\n", "▁yo"], [(0, 1), (1, 4), (4, 7), (7, 9)]),
    ("a\tb\r\nc", ["▁a", "\t", "b", "\r", "\n", "▁c"], [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]),
    ("▁hi ▁ yo", ["▁hi", "▁", "▁", "▁yo"], [(0, 3), (3, 4), (4, 5), (5, 8)]),
    ("é e\u0301 😀🏽", ["▁é", "▁e", "\u0301", "▁😀", "🏽"], [(0, 1), (1, 3), (3, 4), (4, 6), (6, 7)]),
    ("🏽", ["▁", "🏽"], [(0, 1), (0, 1)]),
    ("<0x41>\0z", ["▁<", "0", "x", "4", "1", ">", "<0x00>", "z"],
     [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8)]),
    ("a \U0010ffffb", ["▁a", "▁", "<0xF4>", "<0x8F>", "<0xBF>", "<0xBF>", "b"],
     [(0, 1), (1, 2), (2, 3), (2, 3), (2, 3), (2, 3), (3, 4)]),
    ("a  <mask>b", ["▁a", "<mask>", "▁b"], [(0, 1), (1, 9), (9, 10)]),
]


@pytest.mark.parametrize("text, tokens, places", PLACES)
def test_places_of_tokens(text, tokens, places):
    assert letopis._places(text, tokens) == places


@pytest.mark.parametrize("tokens", [["▁hi"], ["▁hi", "▁lynda"], ["▁hi", "▁linda", "s"], ["▁hi", "<0xE2>"]])
def test_tokens_that_do_not_fit_are_an_error(tokens):
    with pytest.raises(RuntimeError) as failure:
        letopis._places("hi linda", tokens)
    assert "linda" not in str(failure.value)        # it is logged


def test_the_installed_tokenizers_version():
    """A tiny tokenizer built like the model's: it cuts at 3 tokens and pads to 9 unless told not to."""
    tokenizers = pytest.importorskip("tokenizers")
    pieces = ["<pad>", "<unk>", "▁", "h", "i", "é", "▁h", "▁hi", "\n"] + [f"<0x{b:02X}>" for b in range(256)]
    tokenizer = tokenizers.Tokenizer.from_str(json.dumps({
        "version": "1.0",
        "truncation": {"direction": "Right", "max_length": 3, "strategy": "LongestFirst", "stride": 0},
        "padding": {"strategy": {"Fixed": 9}, "direction": "Right", "pad_to_multiple_of": None, "pad_id": 0,
                    "pad_type_id": 0, "pad_token": "<pad>"},
        "added_tokens": [{"id": 8, "content": "\n", "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": False}],
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": True},
        "post_processor": None, "decoder": None,
        "model": {"type": "BPE", "dropout": None, "unk_token": "<unk>", "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": True, "byte_fallback": True, "ignore_merges": False,
                  "vocab": {p: i for i, p in enumerate(pieces)}, "merges": [["▁", "h"], ["▁h", "i"]]}}))
    ids, places = letopis._splitter(tokenizer)("hi hi\n😀é")
    assert [pieces[i] for i in ids] == ["▁hi", "▁hi", "\n", "▁", "<0xF0>", "<0x9F>", "<0x98>", "<0x80>", "é"]
    assert places == [(0, 2), (2, 5), (5, 6), (6, 7), (6, 7), (6, 7), (6, 7), (6, 7), (7, 8)]


@pytest.mark.parametrize("text, expected", [
    ("Jennifer Hodges\nPhone: 271", ["Jennifer Hodges"]),
    ("Jennifer Hodges\nMaria: hello", ["Jennifer Hodges", "Maria"]),
])
def test_label_on_the_next_line_is_not_a_name(text, expected):
    end = text.index(":")
    assert [text[a:b] for a, b in tidy_person_spans(text, 0, end)] == expected
