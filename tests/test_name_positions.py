"""The whole name is covered: before 's, and after a word split over two lines."""

import pytest

from hush_engine.detectors import PIIDetector


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def visible(detector, text, name):
    """The letters of `name` that no detection covers."""
    found, at = detector.analyze_text(text), text.index(name)
    return "".join(text[i] for i in range(at, at + len(name))
                   if not text[i].isspace() and not any(e.start <= i < e.end for e in found))


@pytest.mark.parametrize("mark", ["'", "\u2019"], ids=["straight", "curly"])
@pytest.mark.parametrize("sentence", [
    "{}{}s email is on file.", "Please update {}{}s address today.", "The report covers {}{}s visit."])
@pytest.mark.parametrize("name", ["Maria Garcia", "Robert Smith", "Wei Zhang", "Hassan Ali", "John"])
def test_name_followed_by_s(detector, mark, sentence, name):
    assert visible(detector, sentence.format(name, mark), name) == ""


def test_ordinary_words_followed_by_s(detector):
    text = "Today's plan is simple. The team's goal and the company's budget are set. Let's start; it's late."
    assert [e.text for e in detector.analyze_text(text) if e.entity_type == "PERSON"] == []


SPLIT = "The depart-\nment met on the infor-\nmation plan and the trans-\n  fer. "


@pytest.mark.parametrize("rest, name", [
    ("Thanks to Mr. Quillfeather for it.", "Quillfeather"),
    ("Thanks to MARIA GARCIA for it.", "MARIA GARCIA"),
    ("Please call Maria Garcia about it.", "Maria Garcia"),
])
def test_name_after_words_split_over_two_lines(detector, rest, name):
    assert visible(detector, SPLIT + rest, name) == ""


def test_positions_point_into_the_original_text(detector):
    recognizer = next(r for r in detector.analyzer.registry.recognizers if hasattr(r, "_preprocess_text"))
    text = SPLIT + "DEAR MOHAM-\nMED, hello"
    processed, positions = recognizer._preprocess_text(text)
    assert "Mohammed, hello" in processed and len(positions) == len(processed)
    assert all(text[p].lower() == c.lower() for p, c in zip(positions, processed))
    assert recognizer._preprocess_text("Nothing is split here") == ("Nothing is split here", None)
