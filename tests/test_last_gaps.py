"""What is found last, where the other rules left something readable. All examples are invented."""

import pytest

from hush_engine.detectors.last_gaps import gaps


@pytest.mark.parametrize("text, value", [
    ("Files are at ftp://files.oakbarn.example/a/b.pdf.", "ftp://files.oakbarn.example/a/b.pdf"),
    ("The gauge stands at 51.50722 -0.12761 by the river.", "51.50722 -0.12761"),
    ("You can reach her at (41) 99123-7741 or later.", "(41) 99123-7741"),
    ("This opinion is prepared by rholt, a lawyer. Write to rita.holt@oak.example.", "rholt"),
    ("Each member, including b.mccall, is responsible.", "b.mccall"),
    ("Responsible Party**: l.haddow\nDue: soon", "l.haddow"),
    ("The lease is governed by the laws of Karnataka.", "Karnataka"),
    ("By order of the State of Oregon.", "Oregon"),
    ("Phase 1: 01/2031 to spring", "01/2031"),
    ("Open from 9:17 AM on weekdays.", "9:17 AM"),
    ("Session 10:05 - 11:35 in room two", "11:35"),
    ("The swift bic, QWERTUS34BLA, was used.", "QWERTUS34BLA"),
    ("Paid with the card ending in 4410.", "4410"),
    ("My password is horsebattery", "horsebattery"),
    ("Everybody knows him as Duke.", "Duke"),
    ("Blocked: 185.10.0.0/16 and others", "185.10.0.0/16"),
])
def test_found(text, value):
    at = text.index(value)
    hidden = {i for m in gaps(text, []) for i in range(m.start, m.end)}
    assert all(i in hidden for i in range(at, at + len(value)) if text[i].isalnum())


@pytest.mark.parametrize("text", [
    "The password policy is strict. A password manager helps.", "Your password is required. The password is expired.", "Prepared by the finance department for everyone.",
    "It grows in the northern region and under the laws of nature.", "The decoders, including encoders, are written by hand.", "Call 3 people and order 200 chairs.",
    "See chapter 10.4 and version 1.12.3.", "Users, including members, should contact support.", "He is just Right.\nRatio 16:9 in HD",
])
def test_ordinary_text_stays(text):
    assert [text[m.start:m.end] for m in gaps(text, [])] == []


def test_only_what_is_still_readable():
    text = "Files are at ftp://files.oakbarn.example/a."
    assert gaps(text, [(13, len(text), "URL")]) == []
    found = gaps("Number 4532 0154 7822 0987 3465 1234.", [(7, 26, "CREDIT_CARD")])
    assert [(m.start, m.end) for m in found] == [(26, 36)]
