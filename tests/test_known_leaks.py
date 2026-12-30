"""Every leak ever found stays fixed. Add each new one to known_leaks.json."""

import json
from pathlib import Path

import pytest

from hush_engine.detectors import PIIDetector

LEAKS = json.loads(Path(__file__).with_name("known_leaks.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


@pytest.mark.parametrize("leak", LEAKS, ids=[x["was"] for x in LEAKS])
def test_stays_hidden(detector, leak):
    text, found = leak["text"], detector.analyze_text(leak["text"])
    for value in leak["private"]:
        at = text.index(value)
        while at >= 0:
            seen = "".join(text[i] for i in range(at, at + len(value))
                           if text[i].isalnum() and not any(e.start <= i < e.end for e in found))
            assert seen == "", f"{seen!r} of {value!r} is visible"
            at = text.find(value, at + 1)
