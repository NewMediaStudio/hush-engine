"""The optional Privacy Filter splits values into tokens. The whole value must be hidden."""

import pytest

from hush_engine.detectors import privacy_filter_recognizer as pf


def tokens(*pieces):
    """What the model's pipeline returns, from (index, tag, start, end)."""
    return [{"index": i, "entity": tag, "start": a, "end": b, "score": 0.9} for i, tag, a, b in pieces]


CASES = [
    # The two pieces of "maria gonzalez", as the real model returned them
    ("please call maria gonzalez about it", tokens((3, "B-private_person", 11, 17), (4, "I-private_person", 17, 22), (5, "E-private_person", 22, 26)),
     ["maria gonzalez"]),
    ("account 4452 8891 0023 is", tokens((2, "B-account_number", 7, 12), (3, "I-account_number", 12, 21), (4, "E-account_number", 21, 22)),
     ["4452 8891 0023"]),
    # Two people side by side stay two
    ("john smith wei zhang", tokens((0, "B-private_person", 0, 4), (1, "E-private_person", 4, 10), (2, "B-private_person", 10, 14), (3, "E-private_person", 14, 20)),
     ["john smith", "wei zhang"]),
    # Only the end of a word was tagged
    ("siobhan called", tokens((1, "S-private_person", 4, 7)), ["siobhan"]),
    # Tokens with a gap between them do not belong together
    ("anna met otto", tokens((0, "B-private_person", 0, 4), (2, "E-private_person", 8, 13)), ["anna", "otto"]),
    # A model of one's own, with labels that have no B- or E-
    ("call maria gonzalez", tokens((1, "private_person", 4, 10), (2, "private_person", 10, 15), (3, "private_person", 15, 19)), ["maria gonzalez"]),
    ("nothing here", [], []),
]


@pytest.mark.parametrize("text, found, expected", CASES)
def test_whole_values(monkeypatch, text, found, expected):
    monkeypatch.setattr(pf, "_load_privacy_filter", lambda: None)
    monkeypatch.setattr(pf, "PRIVACY_FILTER_AVAILABLE", True)
    monkeypatch.setattr(pf, "_privacy_filter_pipeline", lambda t: found)
    hits = pf.detect_with_privacy_filter(text)
    assert [h[0] for h in hits] == expected
    assert all(h[4] in ("private_person", "account_number") for h in hits)
    assert all(text[a:b] == word for word, a, b, _, _ in hits)
