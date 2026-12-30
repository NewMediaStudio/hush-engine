"""Names and usernames: found wherever they stand, and not invented."""

import pytest

from hush_engine.detectors import PIIDetector


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def hidden(detector, text, value, nth=0):
    at = -1
    for _ in range(nth + 1):
        at = text.index(value, at + 1)
    covered = {i for e in detector.analyze_text(text) for i in range(e.start, e.end)}
    return set(range(at, at + len(value))) <= covered


@pytest.mark.parametrize("text, value", [
    ("Final reflection\n\nVincenzo Mondal\n\nThe challenge was hard.", "Vincenzo Mondal"),
    ("Virtual Trial Room\n\nDenis Johnson, Katia Johnson, Nadine Born", "Katia Johnson"),
    ("Submitted\u00a0by:\u00a0Nadine Born\u00a0 Course:\u00a0 Design", "Nadine Born"),
    ("Two months back, 10 year old Vincenzo Mondal was only worried about it.", "Vincenzo Mondal"),
    ("The director, Schmidt, Martina, was absent.", "Schmidt, Martina"),
    ("Lisa Lee\n\n723847538279\n\nStory telling", "723847538279"),
    ("Interviewer Pin No.: 210701234567      Date", "210701234567"),
    ("NAME: Lisa Lee  ROLL AB:2107Y1A0512", "AB:2107Y1A0512"),
    ("STORYTELLER – Lisa Lee – 210701234567 – CS2", "210701234567"),
    ("Our identity (2019, Milan - 612 Smith Bypass Apt. 304\nJoshuamouth, RI 02915) was", "612 Smith Bypass Apt. 304\nJoshuamouth, RI 02915"),
    ("Comment by adampierce: Please contact us", "adampierce"),
    ("Assigned to zwarren (closed) on Monday", "zwarren"),
    ("User pwarren logged in from home", "pwarren"),
])
def test_found(detector, text, value):
    assert hidden(detector, text, value)


def test_every_mention_of_a_name_is_hidden(detector):
    text = ("A sales executive (Cristiane) had come to work early. Cristiane could not understand why. "
            "They were rebelling due to Cristiane’s behavior.")
    assert all(hidden(detector, text, "Cristiane", n) for n in range(3))


@pytest.mark.parametrize("text", [
    "The start-up used mind-mapping, e.g. for a post-it wall in the 21st week.",
    "After the launch we launched again. Launch dates vary. Hence the mapping. Mapping helps.",
    "Your account were reset and your profile with settings was saved.",
])
def test_not_invented(detector, text):
    assert [e for e in detector.analyze_text(text) if e.entity_type in ("PERSON", "USERNAME")] == []


def test_ordinary_words_are_not_names():
    from hush_engine.detectors.name_evidence import implausible
    from hush_engine.detectors.pii_detector import PIIEntity

    def dropped(text, value):
        at = text.index(value)
        return implausible(PIIEntity("PERSON", value, at, at + len(value), 0.8), text, set())
    assert dropped("We used Design Thinking here.", "Design Thinking")
    assert dropped("He moved to India.", "India")
    assert not dropped("Ask Mr. Story about it.", "Story")
    assert not dropped("Ask Grace Mapping about it.", "Grace Mapping")
    assert not dropped("Ask Xqzwv about it.", "Xqzwv")
