"""Reads a text a second time, when the rules and the word model have read all of it once.

The word model judges each word by the words next to it. This one sees, for each word, what the
word model thought of it and its neighbours, what the rules hid around it, whether the same word
was found elsewhere in the text or is part of a name or a mail address that was, and what kind of
document this is. From that it gives a new score for every kind of value, and `word_model` then
finds values by those scores instead of its own.

Trained by tools/train_second_reader.py on documents that its word models had not seen.
"""

import functools
import re
import sys
from typing import List, NamedTuple, Sequence, Tuple

import numpy as np

from hush_engine.data.countries_database import get_countries_database
from hush_engine.data.names_database import get_names_database

from .structured import Match
from .word_model import A_LINE, ENOUGH, FOLDER, WordModel, _model, _word, describe, find_unseen

_GROUP = {"PERSON": 0, "LOCATION": 1, "ADDRESS": 1, "COORDINATES": 1, "USERNAME": 2, "CREDENTIAL": 3, "DATE_TIME": 4, "AGE": 4, "COMPANY": 5,
          "EMAIL_ADDRESS": 6, "PHONE_NUMBER": 6, "URL": 6, "IP_ADDRESS": 6}
_REST, _WEAK, _FLAGS = 7, 8, 9
_LOWEST = -12.0


def _log_odds(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(1, keepdims=True)
    return np.maximum(z - np.log(np.exp(z).sum(1, keepdims=True)), _LOWEST)


def _around(x: np.ndarray, reach: int, empty: float = 0.0) -> np.ndarray:
    n, k = x.shape
    padded = np.full((n + 2 * reach, k), empty, np.float32)
    padded[reach:n + reach] = x
    return np.hstack([padded[d:d + n] for d in range(2 * reach + 1)])


class Facts(NamedTuple):
    """What does not depend on a word model."""
    flags: np.ndarray       # [word, group]: hidden by the rules, and whether only a weak guess hid it
    table: np.ndarray       # [word, fact]
    same: np.ndarray        # [word]: number of the word, equal for equal words
    line: np.ndarray        # [word]: number of its line


def facts(text: str, places: Sequence[Tuple[int, int]], found: Sequence[Tuple[int, int, str, bool]]) -> Facts:
    """`found`: (start, end, type, only a weak guess) of everything the rules hide."""
    n = len(places)
    starts, ends = np.array(places).T
    flags = np.zeros((n, _FLAGS), np.float32)
    parts, mail = set(), set()
    for a, b, kind, weak in found:
        i, j = np.searchsorted(ends, a, "right"), np.searchsorted(starts, b, "left")
        group = _GROUP.get(kind, _REST)
        if weak:
            flags[i:j, _WEAK] = 1
        flags[i:j, group] = 1
        if group in (0, 2, 6):
            value = text[a:b].split("@")[0] if kind == "EMAIL_ADDRESS" else text[a:b]
            (parts if group == 0 else mail).update(w for w in re.findall(r"[^\W\d_]{4,}", value.lower()))
    if n:
        solid = flags[:, :_WEAK].sum(1) > 0
        flags[~solid, _WEAK] = 0
    words = [text[a:b] for a, b in places]
    low = [w.lower() for w in words]
    numbers: dict = {}
    same = np.array([numbers.setdefault(w, len(numbers)) for w in low])
    row = []
    for w, x in zip(words, low):
        m = _word(w)[10]
        row.append((m & 1, m >> 1 & 1, m >> 2 & 1, m >> 3 & 1, w[0].isupper(), w.isupper() and len(w) > 1, w[0].isdigit(), not w[0].isalnum(), min(len(w), 16) / 8))
    lexical = np.array(row, np.float32).reshape(n, 9)
    inside = np.zeros((n, 4), np.float32)
    if parts or mail:
        for i, x in enumerate(low):
            if len(x) > 3 and x.isalnum():
                inside[i] = (x in parts, x in mail, any(p in x for p in parts if p != x), any(x in p or p in x for p in mail if p != x))
    line = np.cumsum([0] + ["\n" in text[places[i - 1][1]:places[i][0]] for i in range(1, n)]) if n else np.zeros(0, np.int64)
    gap = np.array([[i == 0 or "\n" in text[places[i - 1][1]:places[i][0]], i > 0 and places[i][0] > places[i - 1][1]] for i in range(n)], np.float32).reshape(n, 2)
    return Facts(flags, np.hstack([_around(lexical, 2), _around(gap, 2), inside]), same, line)


def _others(x: np.ndarray, group: np.ndarray, empty: float) -> np.ndarray:
    """For each row the highest value of the other rows of its group."""
    count = np.bincount(group)
    out = np.full(x.shape, empty, np.float32)
    rows = np.flatnonzero(count[group] > 1)
    if len(rows):
        order = rows[np.argsort(group[rows], kind="stable")]
        g = group[order]
        first = np.flatnonzero(np.diff(g, prepend=-1))
        number = np.cumsum(np.diff(g, prepend=-1) != 0) - 1
        v = x[order]
        top = np.maximum.reduceat(v, first)[number]
        highest = v == top
        ties = np.add.reduceat(highest.astype(np.int32), first)[number]
        second = np.maximum.reduceat(np.where(highest, empty, v), first)[number]
        out[order] = np.where(highest & (ties == 1), second, top)
    return out


def features(seen: Facts, logits: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """One row per word. `logits` [word, kind] and `hidden` [word, mixture] come from a word model, in natural logarithms."""
    n = len(logits)
    odds = _log_odds(logits)
    chance = np.exp(odds)
    flags = seen.flags
    ruled = np.maximum(flags[:, :_WEAK].max(1, keepdims=True), 0)
    about = np.concatenate([chance.mean(0), np.sort(chance, 0)[-3:].mean(0), flags.mean(0), [np.log(n) / 4]]).astype(np.float32)
    count = np.bincount(seen.same)[seen.same]
    return np.hstack([
        _around(odds / 4, 4), _around(hidden / 4, 1), _around(flags, 3),
        _others(odds, seen.same, _LOWEST) / 4, _others(flags, seen.same, 0), np.log(count)[:, None].astype(np.float32),
        _others(odds, seen.line, _LOWEST) / 4, _others(ruled, seen.line, 0),
        seen.table, np.tile(about, (n, 1)),
    ]).astype(np.float32)


def opinion(model: WordModel, page) -> Tuple[np.ndarray, np.ndarray]:
    """What a word model says of each word and how its mixtures answer, in natural logarithms."""
    scores, mixed = model.parts(page)
    return (scores / model.scale).astype(np.float32), (mixed * model.times / model.scale).astype(np.float32)


class Net:
    """One layer of mixtures on the features, and a straight way past it."""

    PARTS = ("mean", "spread", "into", "start", "out", "past", "base")

    def __init__(self, parts):
        self.mean, self.spread, self.into, self.start, self.out, self.past, self.base = (parts[k].astype(np.float32) for k in self.PARTS)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.concatenate([self._some(x[i:i + 8192]) for i in range(0, len(x), 8192)])     # a long text takes less memory in parts

    def _some(self, x: np.ndarray) -> np.ndarray:
        x = np.clip((x - self.mean) / self.spread, -6, 6)
        return np.maximum(x @ self.into + self.start, 0) @ self.out + x @ self.past + self.base


@functools.lru_cache(maxsize=1)
def _readers():
    """Pairs of a word model and the net that learned from it."""
    try:
        with np.load(FOLDER / "second.npz") as f:
            return [(WordModel(FOLDER / f"half{h}.npz"), Net({k: f[f"{k}{h}"] for k in Net.PARTS})) for h in (0, 1)]
    except (OSError, ValueError, KeyError) as e:
        sys.stderr.write(f"[SecondReader] Not used: {e}\n")
        return []


@functools.lru_cache(maxsize=1)
def _page_reader():
    """The net that sees the whole page, or None."""
    from .page_reader import PageReader
    try:
        return PageReader(FOLDER / "page.npz")
    except (OSError, ValueError, KeyError) as e:
        sys.stderr.write(f"[PageReader] Not used: {e}\n")
        return None


PAGE = 0.5      # how much the page reader's word counts, beside the two nets that see single words

# How much better a kind has to score than "nothing" before a word is hidden that nothing else found. No dates and times:
# those it added were opening hours and years
SURE = {"PERSON": -0.5, "STREET": -1.5, "PLACE": -1.5, "NUMBER": -1.5, "USERNAME": -2.0, "SECRET": -0.5}
# The same for the words of it that are not hidden yet: in "Timestamp 2031-04-02" the date says nothing about "Timestamp"
SURE_OF_THE_REST = -2.0
SURE_IN_SHORT = 0.0     # in a text of fewer than 30 words, where there is less to go by
# How much better "nothing" has to score, in every word of a find, before the find is taken back: without a digit in it, and with one.
# Only names, firms and places. Codes and user names stay: in documents of a kind it had not learned from it took too many of
# those back. So do money, dates, ages, health, contact details and cards
BACK = {"PERSON": (5.0, None), "COMPANY": (3.0, None), "LOCATION": (5.0, 3.0)}
CERTAIN_KIND = "second_reader_certain"
CERTAIN = 1.0           # so sure of a name or a user name that the checks for ordinary words no longer count
A_SENTENCE = 12         # words. A cell or a line from a picture gives too little to go by
_CONTINENT = re.compile(r"(?:North |South |Latin )?America|Africa|Asia|Europe|Oceania|Antarctica")
# What somebody believes, speaks or is by birth is often found as a name, and stays hidden
_ABOUT_SOMEBODY = re.compile(r"relig|belie[fv]|faith|worship|ethnic|\brac(?:e|ial)\b|politic|\bvot(?:e|ing)|ideolog|national|citizen|descent|heritage|origin|language|speak|fluent|gender|sexual|orientation|identif(?:y|ies)", re.IGNORECASE)


def still_readable(text: str, covered: Sequence[Tuple], reading) -> List[Match]:
    """What the second reading finds and nothing hides yet."""
    places, score, _ = reading
    starts, ends = np.array(places).T
    private = (score[:, 1:].max(1) - score[:, 0]) / _model().scale
    hidden, out = np.zeros(len(text) + 1, bool), []
    for a, b, *_ in covered:
        hidden[a:b] = True
    for m in find_unseen(text, covered, SURE, reading[:2]):
        words = [k for k in range(np.searchsorted(ends, m.start, "right"), np.searchsorted(starts, m.end, "left")) if text[starts[k]].isalnum() and not hidden[starts[k]:ends[k]].all()]
        if words and not _CONTINENT.fullmatch(text, m.start, m.end) and (sure := private[words].mean()) >= (SURE_IN_SHORT if len(places) < A_LINE else SURE_OF_THE_REST):
            certain = sure >= CERTAIN and len(places) >= A_LINE and m.entity_type in ("PERSON", "USERNAME")
            out.append(m._replace(kind=CERTAIN_KIND) if certain else m)
    return out


def _may_go(text: str, a: int, b: int, kind: str) -> bool:
    """Not a country, no word that is somebody's name as well ("Price", "Grace"), and nothing about belief or origin."""
    value, names = text[a:b], get_names_database()
    if kind == "PERSON" and any(names.is_name(w.capitalize()) for w in re.findall(r"[^\W\d_]{2,}", value)) or kind == "LOCATION" and get_countries_database().is_country(value.strip()):
        return False
    return not _ABOUT_SOMEBODY.search(text[max(0, a - 60):a].rpartition("\n")[2] + value + text[b:b + 30].partition("\n")[0])


def limit(text: str, a: int, b: int, kind: str):
    """By how much "nothing" has to win before this find is taken back. None: never."""
    limits = BACK.get(kind)
    return limits and _may_go(text, a, b, kind) and limits[bool(re.search(r"\d", text[a:b]))] or None


def takes_back(text: str, finds: Sequence[Tuple[int, int, str]], reading) -> List[bool]:
    """For each (start, end, type): is every word of it ordinary text?"""
    places, score, before = reading if len(reading) == 3 else (*reading, reading[1])
    if len(places) < ENOUGH:
        return [False] * len(finds)
    starts, ends = np.array(places).T
    private, earlier = ((s[:, 1:].max(1) - s[:, 0]) / _model().scale for s in (score, before))
    out = []
    for a, b, kind in finds:
        words = [k for k in range(np.searchsorted(ends, a, "right"), np.searchsorted(starts, b, "left")) if text[places[k][0]].isalnum()]
        least = limit(text, a, b, kind) if words else None
        # A name that is also a word (Glen, Price) goes only if the nets that see single words agree
        sure = np.maximum(private, earlier) if kind == "PERSON" else private
        out.append(bool(least and max(sure[k] for k in words) < -least))
    return out


def read_again(text: str, found: Sequence[Tuple[int, int, str, bool]]):
    """(places, scores, scores without the page reader) of every word as `word_model.read` gives them, or None for a short text or without the files. `found` as in `facts`."""
    page = describe(text)
    if len(page.places) < A_SENTENCE or not _readers():
        return None
    seen = facts(text, page.places, found)
    odds = sum(_log_odds(net(features(seen, *opinion(model, page)))) for model, net in _readers()) / len(_readers())
    before = (odds * _model().scale).astype(np.int64)
    # It learned from whole pages: in a line or two it takes "Runway 31" for a place
    whole = _page_reader() if len(page.places) >= A_LINE else None
    if whole:
        from .page_reader import describe_page
        odds = (1 - PAGE) * odds + PAGE * _log_odds(whole.scores(describe_page(text, page.places), seen.flags))
    return page.places, (odds * _model().scale).astype(np.int64), before
