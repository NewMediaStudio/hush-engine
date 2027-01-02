"""Reads a text a second time, when the rules and the word model have read all of it once.

The word model judges each word by the words next to it. The net in `page_reader` sees up to 512 words together and what the
rules hid among them. Here its scores become finds: `still_readable` adds what nothing hides yet, and `takes_back`
names the finds that are ordinary text after all.
"""

import functools
import re
import sys
from typing import List, Sequence, Tuple

import numpy as np

from hush_engine.data.countries_database import get_countries_database

from .page_reader import PageReader, describe_page, hidden_by_rules
from .structured import Match
from .word_model import A_LINE, ENOUGH, FOLDER, WORD, _model, describe, find_unseen

_LOWEST = -12.0


def _log_odds(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(1, keepdims=True)
    return np.maximum(z - np.log(np.exp(z).sum(1, keepdims=True)), _LOWEST)


@functools.lru_cache(maxsize=1)
def _page_reader():
    """The net that sees the whole page, or None."""
    try:
        return PageReader(FOLDER / "page.npz")
    except (OSError, ValueError, KeyError) as e:
        sys.stderr.write(f"[PageReader] Not used: {e}\n")
        return None


# How much better a kind has to score than "nothing" before a word is hidden that nothing else found. No dates and times:
# those it added were opening hours and years
SURE = {"PERSON": -0.5, "STREET": -1.5, "PLACE": -1.5, "NUMBER": -1.5, "USERNAME": -2.0, "SECRET": -0.5}
# The same for the words of it that are not hidden yet: in "Timestamp 2031-04-02" the date says nothing about "Timestamp"
SURE_OF_THE_REST = -2.0
SURE_IN_SHORT = 0.0     # in a text of fewer than 30 words, where there is less to go by
# The net learned from whole pages. In a line or two it takes "Runway 31" for a place, so there the word model may object to names and places,
# if "nothing" wins by this much in one of the words. Countries stay: the word model takes them for ordinary
OBJECTS = 4.5
# How much better "nothing" has to score, in every word of a find, before the find is taken back: without a digit in it, and with one.
# Only firms and places. Not people: the net took 135 of 1,600 invented people called Glen, Price or Long for words, and no limit told
# them from real mistakes. Codes and user names stay: in documents of a kind it had not learned from it took too many of
# those back. So do money, dates, ages, health, contact details and cards
BACK = {"COMPANY": (3.0, None), "LOCATION": (5.0, 3.0)}
CERTAIN_KIND = "second_reader_certain"
CERTAIN = 1.0           # so sure of a name or a user name that the checks for ordinary words no longer count
A_SENTENCE = 12         # words. A cell or a line from a picture gives too little to go by
_CONTINENT = re.compile(r"(?:North |South |Latin )?America|Africa|Asia|Europe|Oceania|Antarctica")
# What somebody believes, speaks or is by birth is often found as a name, and stays hidden
_ABOUT_SOMEBODY = re.compile(r"relig|belie[fv]|faith|worship|ethnic|\brac(?:e|ial)\b|politic|\bvot(?:e|ing)|ideolog|national|citizen|descent|heritage|origin|language|speak|fluent|gender|sexual|orientation|identif(?:y|ies)", re.IGNORECASE)


def _objects(text: str, words: Sequence[int], m: Match) -> bool:
    if m.entity_type not in ("PERSON", "LOCATION"):
        return False
    page = describe(text)
    places, score = page.places, _model().scores(page)[words]
    against = (score[:, 0] - score[:, 1:].max(1)) / _model().scale
    return any(x > OBJECTS and not get_countries_database().is_country(text[slice(*places[k])]) for k, x in zip(words, against))


def still_readable(text: str, covered: Sequence[Tuple], reading) -> List[Match]:
    """What the second reading finds and nothing hides yet."""
    places, score = reading
    starts, ends = np.array(places).T
    private = (score[:, 1:].max(1) - score[:, 0]) / _model().scale
    hidden, out = np.zeros(len(text) + 1, bool), []
    for a, b, *_ in covered:
        hidden[a:b] = True
    for m in find_unseen(text, covered, SURE, reading):
        words = [k for k in range(np.searchsorted(ends, m.start, "right"), np.searchsorted(starts, m.end, "left")) if text[starts[k]].isalnum() and not hidden[starts[k]:ends[k]].all()]
        if words and not _CONTINENT.fullmatch(text, m.start, m.end) and (sure := private[words].mean()) >= (SURE_IN_SHORT if len(places) < A_LINE else SURE_OF_THE_REST):
            if len(places) < A_LINE and _objects(text, words, m):
                continue
            certain = sure >= CERTAIN and len(places) >= A_LINE and m.entity_type in ("PERSON", "USERNAME")
            out.append(m._replace(kind=CERTAIN_KIND) if certain else m)
    return out


def _may_go(text: str, a: int, b: int, kind: str) -> bool:
    """Not a country, and nothing about belief or origin."""
    value = text[a:b]
    if kind == "LOCATION" and get_countries_database().is_country(value.strip()):
        return False
    return not _ABOUT_SOMEBODY.search(text[max(0, a - 60):a].rpartition("\n")[2] + value + text[b:b + 30].partition("\n")[0])


def limit(text: str, a: int, b: int, kind: str):
    """By how much "nothing" has to win before this find is taken back. None: never."""
    limits = BACK.get(kind)
    return limits and _may_go(text, a, b, kind) and limits[bool(re.search(r"\d", text[a:b]))] or None


def takes_back(text: str, finds: Sequence[Tuple[int, int, str]], reading) -> List[bool]:
    """For each (start, end, type): is every word of it ordinary text?"""
    places, score = reading
    if len(places) < ENOUGH:
        return [False] * len(finds)
    starts, ends = np.array(places).T
    private = (score[:, 1:].max(1) - score[:, 0]) / _model().scale
    out = []
    for a, b, kind in finds:
        words = [k for k in range(np.searchsorted(ends, a, "right"), np.searchsorted(starts, b, "left")) if text[places[k][0]].isalnum()]
        least = limit(text, a, b, kind) if words else None
        out.append(bool(least and max(private[k] for k in words) < -least))
    return out


def read_again(text: str, found: Sequence[Tuple[int, int, str, bool]]):
    """(places, scores) of every word as `word_model.read` gives them, or None for a short text or without the file. `found` as in `hidden_by_rules`."""
    places = [m.span() for m in WORD.finditer(text)]
    if len(places) < A_SENTENCE or not (whole := _page_reader()):
        return None
    odds = _log_odds(whole.scores(describe_page(text, places), hidden_by_rules(places, found)))
    return places, (odds * _model().scale).astype(np.int64)
