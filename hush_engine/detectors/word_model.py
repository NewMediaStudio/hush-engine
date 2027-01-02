"""A small learned model that reads a text word by word and finds what the rules miss.

Each word is described by its letters, its shape, the words around it and the label before
it, and not by what the rules found: a model told that leans on them, and adds less. Every description points to a row of whole-number
weights, one per kind of value, and the rows are added up. Whole numbers give the same
answer on every computer. `find_unseen` adds to what the rules find. `mere_guesses` names weak
guesses of the rules that are ordinary English words: the engine drops those, and nothing else.

Trained by tools/train_word_model.py on Nemotron-PII (NVIDIA, CC BY 4.0), which is made-up
text, and on no other model's answers. The weights are in models/words/.
"""

import functools
import re
import sys
from bisect import bisect_left, bisect_right
from pathlib import Path
from typing import List, NamedTuple, Sequence, Tuple
from zlib import crc32

import numpy as np

from .packed_table import read_table
from .structured import Match

KINDS = ["PERSON", "STREET", "PLACE", "NUMBER", "USERNAME", "SECRET", "FIRM", "WHEN", "CONTACT"]
WORD = re.compile(r"[^\W_]+|[^\s]")
BITS = 18
_LABEL = re.compile(r"([^\W\d_][^\n:=|<>\"]{0,40}?)[\"'*`]*\s*(?::|=|\bis\b|#)[\s\"'*`#\[({]*$")


def _hash(s: str) -> int:
    return crc32(s.encode("utf-8", "surrogatepass"))


@functools.lru_cache(maxsize=1)
def _lists():
    from hush_engine.data.cities_database import get_cities_db
    from hush_engine.data.names_database import get_names_database

    from .name_evidence import _ordinary_words
    names = get_names_database()
    return names.first_names, names.last_names, _ordinary_words(), get_cities_db()


@functools.lru_cache(maxsize=50000)
def _word(w: str) -> Tuple[int, ...]:
    """What a word is in itself: word, shape, short shape, starts, ends, length, lists."""
    first, last, ordinary, cities = _lists()
    low = w.lower()
    shape = re.sub(r"\d", "9", re.sub(r"[^\W\d_]", lambda m: "A" if m[0].isupper() else "a", w))
    short = re.sub(r"(.)\1+", r"\1", shape)
    plain = re.sub(r"\d", "0", low)
    member = (low in first) + 2 * (low in last) + 4 * (low in ordinary) + 8 * bool(len(low) > 2 and cities.is_city(low))
    return (_hash("w" + plain), _hash("s" + shape[:12]), _hash("t" + short[:8]), _hash("a" + plain[:2]), _hash("b" + plain[:3]),
            _hash("c" + plain[-2:]), _hash("d" + plain[-3:]), _hash("e" + plain[-4:]), _hash(f"l{min(len(w), 20)}"),
            _hash(f"m{member}{short[:2]}"), member)


W, SHAPE, SHORT, P2, P3, S2, S3, S4, LENGTH, LIST = range(10)
# Which descriptions to use: (what, distance) pairs, joined into one
TEMPLATES = (
    [((W, d),) for d in range(-4, 5)] + [((SHAPE, d),) for d in (-2, -1, 0, 1, 2)] + [((SHORT, d),) for d in (-3, 3)]
    + [((k, 0),) for k in (P2, P3, S2, S3, S4, LENGTH)] + [((LIST, d),) for d in (-2, -1, 0, 1, 2)]
    + [((W, -1), (W, 0)), ((W, 0), (W, 1)), ((W, -2), (W, -1)), ((W, 1), (W, 2)), ((W, -1), (SHAPE, 0)), ((SHAPE, 0), (W, 1)),
       ((W, -2), (W, -1), (SHAPE, 0)), ((W, -3), (W, -2), (W, -1)),
       ((SHAPE, -1), (SHAPE, 0)), ((SHAPE, 0), (SHAPE, 1)), ((SHORT, -1), (SHORT, 0), (SHORT, 1)), ((SHORT, -2), (SHORT, -1), (SHORT, 0), (SHORT, 1), (SHORT, 2)),
       ((LIST, -1), (LIST, 0)), ((LIST, 0), (LIST, 1)), ((LIST, -1), (LIST, 0), (LIST, 1)), ((SHAPE, 0), (LENGTH, 0)),
       ((SHAPE, -2), (SHAPE, -1), (SHAPE, 0)), ((SHAPE, 0), (SHAPE, 1), (SHAPE, 2)), ((SHORT, 0), (SHORT, 1), (SHORT, 2), (SHORT, 3), (SHORT, 4))]
)


class Page(NamedTuple):
    places: List[Tuple[int, int]]
    rows: np.ndarray        # [word, description] -> row of the weights


def _labels(text: str, places) -> List[Tuple[int, int, int, int]]:
    """For each word: the label before it on the line, the head of its column, the chunk it is in, its place in the line."""
    out, at = [], 0
    for line in re.finditer(r"[^\n]*(?:\n|$)", text):
        s = line[0]
        n = at
        while n < len(places) and places[n][0] < line.end():
            n += 1
        if n == at:
            if line.end() >= len(text):
                break
            continue
        # Cells of a table, or parts of a list, are described by how many came before them
        mark = next((c for c in "|\t," if s.count(c) >= 2), None)
        label = _hash("no label")
        start, kind, cell = line.start(), 0, 0
        for i in range(at, n):
            a, b = places[i]
            if text[a:b] in ":=#" or text[a:b] == "is":
                m = _LABEL.search(text, max(line.start(), a - 42), b)
                if m:
                    words = re.findall(r"[^\W\d_]+", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", m[1]).lower())[-2:]
                    label, kind, start = _hash("L" + " ".join(words)), _hash("K" + (words[-1] if words else "")), b
            elif mark and text[a] == mark:
                cell += 1
            out.append((label, kind, _hash(f"i{min((a - start) // 4, 12)}"), _hash(f"c{mark}{min(cell, 15)}")))
        at = n
    return out


def describe(text: str) -> Page:
    places = [m.span() for m in WORD.finditer(text)]
    n = len(places)
    if not n:
        return Page([], np.zeros((0, 0), np.int64))
    atoms = np.zeros((n + 10, 10), np.uint64)                 # five empty words at each end
    atoms[5:n + 5] = [_word(text[a:b])[:10] for a, b in places]
    gaps = np.zeros(n + 10, np.uint64)                       # is there a space or a new line before the word
    gaps[5] = 2
    for i in range(1, n):
        between = text[places[i - 1][1]:places[i][0]]
        gaps[i + 5] = 0 if not between else 2 if "\n" in between else 1
    extra = np.array(_labels(text, places), np.uint64)
    at = np.arange(5, n + 5)
    rows = []

    def add(number, *parts):
        h = np.full(n, 1469598103934665603 + number * 7919, np.uint64)
        for p in parts:
            h = (h ^ p) * np.uint64(1099511628211)
            h ^= h >> np.uint64(29)
        rows.append((h * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(64 - BITS))

    with np.errstate(over="ignore"):
        for t, template in enumerate(TEMPLATES):
            add(t, *(atoms[at + d, k] for k, d in template))
        near = gaps[at] * np.uint64(3) + gaps[at + 1]
        shape, short, listed = atoms[at, SHAPE], atoms[at, SHORT], atoms[at, LIST]
        label, last, inside, cell = extra.T
        add(100, near, short), add(101, near, atoms[at - 1, SHORT], short, atoms[at + 1, SHORT])
        add(108, label), add(109, label, short), add(110, last, short), add(111, last, listed), add(112, label, inside), add(113, last)
        add(114, cell, short), add(115, cell)
        add(116, near, atoms[at - 1, W], shape), add(117, near, atoms[at + 1, W], listed)
        # the code the word is part of, up to the next space: its shape and where the word stands in it
        group = np.cumsum(gaps[at] > 0) - 1
        whole = [""] * (int(group[-1]) + 1)
        parts = [re.sub(r"(.)\1+", r"\1", re.sub(r"\d", "9", re.sub(r"[^\W\d_]", lambda m: "A" if m[0].isupper() else "a", text[a:b]))) for a, b in places]
        firsts = np.flatnonzero(np.diff(group, prepend=-1))
        for g, p in zip(group, parts):
            if len(whole[g]) < 24:
                whole[g] += p
        whole = np.array([_hash(x[:24]) for x in whole], np.uint64)[group]
        order = np.minimum(np.arange(n) - firsts[group], 12).astype(np.uint64)
        add(118, whole), add(119, whole, order), add(120, whole, last), add(121, whole, atoms[at - 1, W]), add(122, order, short)
    return Page(places, np.stack(rows, 1).astype(np.int64))


FOLDER = Path(__file__).resolve().parent.parent / "models" / "words"
TYPES = {"PERSON": "PERSON", "STREET": "LOCATION", "PLACE": "LOCATION", "NUMBER": "ID", "USERNAME": "USERNAME", "SECRET": "CREDENTIAL", "WHEN": "DATE_TIME"}
# How much better a kind has to score than "nothing", on average over the words, in natural logarithms
SCORE = 0.85
# Below zero: a word goes with a kind also when "nothing" is a little likelier. To leave a name readable costs more than to
# cover an ordinary word. Chosen on 6,500 practice documents (evaluation/STATUS.md)
SURE = dict.fromkeys(("PERSON", "STREET", "PLACE", "NUMBER", "USERNAME", "SECRET", "WHEN"), -2.0)
# The rest of a name that is hidden in part, and a value that is sure elsewhere in the text, need less
LEAN = 2.5
# In a cell, a line from a picture or a note there is too little to go by, so it has to be surer
SURE_IN_SHORT, LEAN_IN_SHORT = {"PERSON": 1.0, "STREET": 1.0, "PLACE": 3.0, "NUMBER": 2.0, "USERNAME": 2.0, "SECRET": 2.0, "WHEN": 3.0}, 1.5


class WordModel:
    """Two parts, added up: what each description says on its own, and what 32 mixtures of them say together."""

    def __init__(self, path):
        with np.load(path) as f:
            p = {k: f[k] for k in f.files}
        self.rows, self.mix, self.start = read_table(p, "rows"), p["mix"].astype(np.int64), p["start"].astype(np.int64)
        self.times, self.scale = int(p["times"]), float(p["scale"])
        # Mixtures that never answer are left out of a packed table: which ones are in it
        self.live = p["live"].astype(np.int64) if "live" in p else np.arange(len(self.start))

    def scores(self, page: Page) -> np.ndarray:
        """[word, kind]: whole numbers, the first column is "nothing"."""
        return self.parts(page)[0]

    def parts(self, page: Page) -> Tuple[np.ndarray, np.ndarray]:
        """The scores, and how strongly each mixture answers to each word."""
        total = np.zeros((len(page.places), self.rows.shape[1]), np.int32)
        for column in page.rows.T:
            total += self.rows[column]
        total, kinds = total.astype(np.int64), len(KINDS) + 1
        mixed = np.zeros((len(total), len(self.start)), np.int64)
        mixed[:, self.live] = np.maximum(total[:, kinds:] + self.start[self.live], 0)
        return total[:, :kinds] * self.times + mixed @ self.mix, mixed

    def find(self, text: str, sure=SURE, lean=LEAN, reading=None) -> List[Tuple[int, int, str, float]]:
        """(start, end, kind, how sure) of every run of words of one kind."""
        places, score = reading or ((page := describe(text)).places, self.scores(page))
        if not places:
            return []
        score = score.copy()
        nothing = score[:, 0].copy()
        score[:, 0] -= int(lean * self.scale)
        best, spans = score.argmax(1), []
        margin = (score.max(1) - nothing) / self.scale
        i, n = 0, len(best)
        while i < n:
            k = best[i]
            if not k or KINDS[k - 1] not in sure:
                i += 1
                continue
            j = last = i
            while j + 1 < n and j - last < 2 and places[j + 1][0] - places[j][1] <= 2:
                j += 1
                if best[j] == k:
                    last = j
                elif text[places[j][0]:places[j][1]].isalnum() and places[j][0] > places[j - 1][1]:
                    break
            kind = KINDS[k - 1]
            s = float(margin[i:last + 1].mean())
            if s >= sure[kind]:
                spans.append((places[i][0], places[last][1], kind, s))
            i = last + 1
        return spans


@functools.lru_cache(maxsize=1)
def _model():
    try:
        return WordModel(FOLDER / "weights.npz")
    except (OSError, ValueError, KeyError) as e:
        sys.stderr.write(f"[WordModel] Not used: {e}\n")
        return None


_EDGE = "\"'`<>=:|,;"


def _whole(text: str, a: int, b: int) -> Tuple[int, int]:
    """A code the model saw a part of, up to the next space, quote, bracket or equals sign."""
    while a > 0 and not text[a - 1].isspace() and text[a - 1] not in _EDGE + "([{":
        a -= 1
    while b < len(text) and not text[b].isspace() and text[b] not in _EDGE + ")]}":
        b += 1
    while b > a and text[b - 1] in ".!?*":
        b -= 1
    return a, b


_SECRET_WORD = re.compile(r"(?:\b|_)(?:pass(?:word|wd|code|phrase|key)?|pwd|pw|pin|secret|token|key|credentials?|login|cookie|session|cvv2?|cvc)s?(?:\b|_)", re.IGNORECASE)


def _secret(text: str, a: int, b: int) -> bool:
    """A password needs a word for it shortly before, and letters that are not just a word, a name in code or a version."""
    value = text[a:b]
    if not _SECRET_WORD.search(text, max(0, a - 40, text.rfind("\n", 0, a) + 1), a) or re.fullmatch(r"[\w.]*[a-z_]+\.[a-z_]+[\w.]*|v?\d+(?:\.\d+)+", value):
        return False
    kinds = [any(f(c) for c in value) for f in (str.isdigit, str.isupper, str.islower, lambda c: not c.isalnum())]
    return 4 <= len(value) and (value.isdigit() or sum(kinds) > 1 + value.istitle())


_HOUR = r"\d{1,2}(?:[:.]\d\d){0,2}\s*(?:[ap]\.?m\.?)?"
# "SSN 615 ...", "K2094417, DOB": a label that the run of words took along
_LABELS = r"(?:SSN|DOB|ID|ADDRESS|NAME|PHONE|TEL|EMAIL|PASSPORT|MRN|Address|Name|Phone|Tel|Email|Passport|Reviewer|Borrower|Debtor|Customer|Patient|Employee|Date)"
_LABEL_FIRST = re.compile(rf"{_LABELS}(?:\s*[:#]\s*|\s+)(?=\w)")
_LABEL_LAST = re.compile(rf"[\s,;.]+{_LABELS}[\s:#]*$")


def _trimmed(text: str, a: int, b: int) -> Tuple[int, int]:
    if m := _LABEL_FIRST.match(text, a, b):
        a = m.end()
    if m := _LABEL_LAST.search(text[a:b]):
        b = a + m.start()
    return a, b


_CLOCK = re.compile(rf"{_HOUR}(?:\s*(?:to|until|and|[-–—])\s*{_HOUR})?|[\d.]+\s*(?:hours?|hrs?|minutes?|mins?|seconds?|days?|weeks?|months?|years?)", re.IGNORECASE)


_DAY = re.compile(r"\b(?:jan|feb|mar(?:ch)?\b|apr|may\b|june?\b|july?\b|aug|sep|oct|nov|dec|mon(?:day)?\b|tues?|wed|thurs?|fri(?:day)?\b|sat(?:urday)?\b|sun(?:day)?\b)", re.IGNORECASE)
_OTHER_LETTERS = re.compile(r"[\u0370-\u1DFF\u1F00-\u1FFF\u2C00-\uA71F\uA800-\uFAFF\uFB1D-\uFEFC\U00020000-\U0003FFFF]")


def _possible(value: str, kind: str) -> bool:
    if _OTHER_LETTERS.search(value):        # the model has read Latin letters only. Other writing systems are left to the rules
        return False
    digits = sum(c.isdigit() for c in value)
    if kind == "NUMBER":            # "29%", "10-K"
        return digits > (3 if value.strip().isdigit() else 2) and not value.endswith("%")
    if kind in ("STREET", "PLACE"):     # "2014"
        return digits > 4 or any(c.isalpha() for c in value)
    if kind == "WHEN":              # opening hours and "20 minutes" are for the rules to judge
        return not _CLOCK.fullmatch(value) and (digits > 0 or bool(_DAY.search(value)))
    return kind != "PERSON" or sum(c.isalpha() for c in value) > 1


def read(text: str):
    """(places, scores) of every word, for `find_unseen` and `mere_guesses`, or None without the model."""
    model = _model()
    if model is None or not any(c.isalpha() for c in text):
        return None
    page = describe(text)
    return page.places, model.scores(page)


CERTAIN = 8.0       # so much has "nothing" to win by, in every word of a guess
A_LINE = 30
ENOUGH = 40         # words. A cell, a line from a picture or a note gives too little to go by
_ENGLISH = frozenset("the a an and or of to in on for with by from at is are was be this that as it we you your our please not all any will has have".split())


def _in_english(text: str, places, known, strict=True) -> bool:
    """Is this English, as far as the words around tell? The model knows no other language.

    A table of labels has no "the" or "of", so near a guess (`strict` off) known words are enough.
    """
    words = [w for w in (text[a:b].lower() for a, b in places) if w.isalpha() and len(w) > 2]
    return bool(words) and sum(w in known for w in words) >= 0.5 * len(words) and (not strict or any(w in _ENGLISH for w in words))


def mere_guesses(text: str, guesses: Sequence[Tuple[int, int]], reading) -> List[bool]:
    """For each (start, end): is the model certain that every word of it is ordinary text?

    Only for guesses that nothing else speaks for. Always False for short texts, for letters
    beyond the English alphabet, and where the words around are in another language.
    """
    if reading is None or not guesses or len(reading[0]) < ENOUGH:
        return [False] * len(guesses)
    from .name_evidence import _ordinary_words, get_names_database, work_words
    names, ordinary = get_names_database(), _ordinary_words() | work_words()
    places, score = reading
    if not _in_english(text, places, ordinary):
        return [False] * len(guesses)
    limit, starts, out = CERTAIN * _model().scale, [a for a, _ in places], []
    for a, b in guesses:
        i = max(0, bisect_right(starts, a) - 1)
        i += places[i][1] <= a
        j = bisect_left(starts, b)
        around = places[max(0, i - 40):j + 40]
        line = text[text.rfind("\n", 0, a) + 1:b + 60]
        # A word that English does not know may be a name run together ("Annaharper"). And a word that is
        # a name as well ("Price", "Faith", "Miles") is for the rules to judge, however certain the model is
        known = all(not names.is_name(w.capitalize()) and (len(w) < 3 or w in ordinary) for w in re.findall(r"[^\W\d_]+", text[a:b].lower()))
        out.append(known and text[a:b].isascii() and not any(c.isalpha() and ord(c) > 0x24F for c in line) and _in_english(text, around, ordinary, strict=False)
                   and j > i and all(score[k, 0] - score[k, 1:].max() > limit for k in range(i, j) if text[places[k][0]].isalnum()))
    return out


def find_unseen(text: str, covered: Sequence[Tuple], sure=None, reading=None) -> List[Match]:
    """What the model finds that `covered`, the (start, end, type) of everything found so far, leaves readable."""
    model = _model()
    # A number in a cell of its own could be anything
    if model is None or not any(c.isalpha() for c in text):
        return []
    reading = reading or read(text)
    short = len(reading[0]) < A_LINE
    lean = LEAN_IN_SHORT if short else LEAN
    sure = sure or (SURE_IN_SHORT if short else SURE)
    hidden, out = bytearray(len(text)), []
    names = [(a, b) for a, b, kind in covered if kind == "PERSON"]
    for a, b, _ in covered:
        hidden[a:b] = b"\1" * (b - a)
    guesses = []
    for a, b, kind, score in model.find(text, dict.fromkeys(sure, -lean), lean, reading):
        if kind in ("NUMBER", "USERNAME", "SECRET"):
            a, b = _whole(text, a, b)
        if kind not in ("USERNAME", "SECRET"):
            a, b = _trimmed(text, a, b)
        if _possible(text[a:b], kind) and (kind != "SECRET" or _secret(text, a, b)):
            guesses.append((a, b, kind, score))
    certain = {(kind, text[a:b].lower()) for a, b, kind, score in guesses if score >= sure[kind]}
    for a, b, kind, score in guesses:
        if score < sure[kind] and (kind, text[a:b].lower()) not in certain and not (kind == "PERSON" and _beside(text, a, b, names)):
            continue
        if any(c.isalnum() and not hidden[i] for i, c in enumerate(text[a:b], a)):
            out.append(Match(a, b, TYPES[kind], SCORE, "word_model"))
    return out


def _beside(text: str, a: int, b: int, names) -> bool:
    return any(x < b and a < y or text[y:a] in (" ", "-", ". ") or text[b:x] in (" ", "-", ". ") for x, y in names)
