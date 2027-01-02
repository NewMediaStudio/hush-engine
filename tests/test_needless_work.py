"""Work that can find nothing is not done, and what it might have found is still found. Invented values."""

import sys

import pytest

from hush_engine.detectors import PIIDetector, word_model

RECOGNIZER = "DateparserRecognizer"


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


@pytest.fixture
def asked(detector, monkeypatch):
    """Every text that is given to dateparser."""
    import dateparser
    parse, seen = dateparser.parse, []
    monkeypatch.setattr(dateparser, "parse", lambda text, **rest: seen.append(text) or parse(text, **rest))
    return seen


def dates(detector, text):
    recognizer = next(r for r in detector.analyzer.registry.recognizers if r.name == RECOGNIZER)
    return [text[r.start:r.end] for r in recognizer.analyze(text, ["DATE_TIME"])]


@pytest.mark.parametrize("text", ["Doors open at 14:30", "Call before 9:05 PM", "at 11:20 a.m. sharp", "Report of October 2024", "since Mar. 1998"])
def test_what_is_no_whole_date_is_not_looked_up(detector, asked, text):
    assert dates(detector, text) == [] and asked == []


@pytest.mark.parametrize("text,date", [("born July 13, 2009", "July 13, 2009"), ("on 13th July 2009", "13th July 2009"), ("May 4 1987", "May 4 1987")])
def test_whole_dates_are(detector, asked, text, date):
    assert date in dates(detector, text) and date in asked


def test_phone_numbers_are_looked_up_once(detector):
    found = [r for r in detector.analyzer.registry.recognizers if r.name == "PhoneRecognizer"]
    assert len(found) == 1 and {"US", "GB", "DE", "FR", "IL", "IN", "CA", "BR"} <= set(found[0].supported_regions)
    text = "Ring 020 7946 0321 or (212) 555-0147"
    assert sum(e.entity_type == "PHONE_NUMBER" for e in detector.analyze_text(text)) == 2


def test_a_text_is_described_once(monkeypatch):
    seen, word = [], word_model._labels
    monkeypatch.setattr(sys.modules[word_model.__name__], "_labels", lambda *a: seen.append(1) or word(*a))
    first = word_model.describe("Ms Oduya waits at gate 7")
    assert word_model.describe("Ms Oduya waits at gate 7") is first and len(seen) == 1
