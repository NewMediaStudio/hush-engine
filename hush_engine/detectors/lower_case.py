"""Names typed without capitals: "call linda garcia", "hi priya,".

The other detectors go by the capital letter. Here a word has to be a known
name that people do not also use as an ordinary word, and a second sign has to
agree: another name next to it, a greeting or label before it, or a line or
table cell of its own. A first name of four letters or more needs no second sign.
"""

import re
from typing import Iterator

from hush_engine.data.names_database import get_names_database

from .name_evidence import _AMBIGUOUS, _MORE_OFTEN_A_THING, _NEVER, _is_country, _name_words, _ordinary_words
from .names_addresses import _REGION, _SUFFIX, _UNIT, unwrapped
from .structured import Match

_W = r"[^\W\d_A-ZÀ-ÖØ-Þ]+(?:['’\-][^\W\d_A-ZÀ-ÖØ-Þ]+)*"
_WORDS = re.compile(rf"(?<![\w@./\-'’#]){_W}(?![\w@]|[-./]\w)")
_BETWEEN = re.compile(r"[ \u00a0](?:[a-z]\.?[ \u00a0]|(?:(?:de|da|van|von|der|den|del|la|bin|al)[ \u00a0]){1,2})?")
_BEFORE = re.compile(
    r"(?:\b(?:hi|hello|hey|dear|thanks|thank you|regards|sincerely|cheers|mr|mrs|ms|miss|dr|prof|attn|attention|"
    r"(?:my|his|her|their) (?:wife|husband|son|daughter|brother|sister|mother|father|friend|boss|manager|doctor|partner)|"
    r"(?:name|named|patient|client|customer|contact|employee|tenant|spouse|signed|from|to|by|cc)[ \t]*:?)[.,]?\s+)$")
_LAST_FIRST = re.compile(rf"(?<![\w@./\-'’#])(?=\w\w)({_W}), (?=\w\w)({_W})(?![\w@]|[-./]\w)")
_THE = re.compile(r"\b(?:the|a|an|this|our|my|your|his|her|their|in|at|of|and|or) $")
_DIRECTION = re.compile(r"\b(?:from|to|by) $")      # "from virginia"
_ALONE_BEFORE, _ALONE_AFTER = re.compile(r"(?:^|[\n\t|,;])[ ]*$"), re.compile(r"[ ]*(?:$|[\n\t|,;])")
_VERY_COMMON = 300
_COMMON = 100


def _english(words) -> bool:
    """The lists above know English only. "la casa blanca" is no evidence of a person."""
    others = [w for w in words if not get_names_database().is_name(w)]
    known = sum(w in _ordinary_words() or w in _NEVER or len(w) < 3 for w in others)
    return len(others) < 8 or known >= 0.5 * len(others)


_STREET = r"\d{1,6}[a-z]?(?: [nsew]{1,2}\.?)?(?: (?:\d{1,3}(?:st|nd|rd|th)|[^\W\d_][\w'’\-]*)){1,3} " + _SUFFIX + r"\b\.?(?:,?[ ]+" + _UNIT + ")?"
_CITY = r"[^\W\d_][\w'’.\-]*(?: [^\W\d_][\w'’.\-]*){0,2},[ ]*(?i:" + _REGION + r"),?[ ]+(?:\d{5}(?:-\d{4})?|[a-z]\d[a-z][ -]?\d[a-z]\d)(?!\w)"
_FULL = re.compile(rf"(?<![\w$#.]){_STREET}(?:[ ]*,[ ]*|[ ]*\n[ ]*){_CITY}")
_CITY_ONLY = re.compile(rf"(?<![\w$#.\-]){_CITY}")
_STREET_ONLY = re.compile(rf"(?<![\w$#.\-]){_STREET}(?=[ ]*(?:[,;.\n]|$))")
_REGION_OR_WORD = re.compile(r", ?(?:in|or|me|hi|ok|oh|on|as|de|la|id),? +\d{5}")
_STREET_OR_WORD = re.compile(r"(?:way|drive|court|place|row|close|square|circle|loop|trail)\.?$")
_FIRM = re.compile(r"(?<!\w)[a-z][\w'’\-]*(?:(?:,? &| and)? [a-z][\w'’\-]*){0,2},? (?:llp|llc|pllc|gmbh|pty ltd)(?!\w)")


def lower_case_places(text: str) -> Iterator[Match]:
    """"73 washington drive, denver, co 80271" and "baxter & cole llp"."""
    for pattern in (_FULL, _CITY_ONLY, _STREET_ONLY):
        for m in pattern.finditer(text):
            value = m.group()
            if value != value.lower():
                continue
            if pattern is _CITY_ONLY and _REGION_OR_WORD.search(value):      # "people in line, or 10000 of them"
                continue
            if pattern is _STREET_ONLY and _STREET_OR_WORD.search(value):    # "a 15 minute drive"
                number, *words = value.split()
                if len(number) < 3 and all(w in _ordinary_words() or w in _name_words() or len(w) < 3 for w in words[:-1]):
                    continue
            yield Match(m.start(), m.end(), "LOCATION", 0.85, "lower_case_address")
    for m in _FIRM.finditer(text):
        # From the suffix back to the first ordinary word that no "&" ties to the name
        words = list(re.finditer(r"[^\s,]+", m.group()))[:-2 if m.group().endswith("ltd") else -1]
        first = len(words) - 1
        while first > 0 and (words[first - 1].group() in ("&", "and") or words[first].group() in ("&", "and")
                             or words[first - 1].group() not in _ordinary_words() | _NEVER):
            first -= 1
        yield Match(m.start() + words[first].start(), m.end(), "COMPANY", 0.85, "lower_case_company")


def lower_case_names(text: str) -> Iterator[Match]:
    names, also_words = get_names_database(), _name_words()
    line = unwrapped(text)
    found = [m for m in _WORDS.finditer(line) if len(m.group()) > 1]
    if not found or not _english([m.group() for m in found]):
        return

    def strong(word):
        return len(word) > 2 and word not in also_words and word not in _NEVER and names.is_name(word) and not _is_country(word)

    def sure(word):
        # "smith-jones", "al-masri"
        return strong(word) or ("-" in word and any(strong(p) for p in word.split("-"))) or (
            word.startswith(("al-", "el-")) and len(word) > 5 and word[3:] not in _ordinary_words())

    def known(word):
        return names.is_name(word) or sure(word)

    people, i = set(), 0
    while i < len(found) - 1:
        a, b = found[i], None
        for j in range(i + 1, min(i + 4, len(found))):
            if _BETWEEN.fullmatch(line, a.end(), found[j].start()):
                b = found[j]
                break
        i += 1
        if b is None:
            continue
        first, last = a.group(), re.sub(r"['’]s$", "", b.group())
        if (names.is_first_name(first) and known(last) and (sure(first) or sure(last))
                and also_words.get(first, 0) < _COMMON and also_words.get(last, 0) < _VERY_COMMON):
            yield Match(a.start(), b.start() + len(last), "PERSON", 0.8, "lower_case_name")
            people |= {w for w in (first, last) if sure(w)}
            i = j + 1

    for m in _LAST_FIRST.finditer(line):
        last, first = m.groups()
        if (names.is_first_name(first) and sure(first) and known(last) and also_words.get(last, 0) < _COMMON
                and not {first, last} & (_AMBIGUOUS | _MORE_OFTEN_A_THING)):
            if last in also_words and _THE.search(line[max(0, m.start() - 8):m.start()]):       # "in the park, maria said"
                continue
            yield Match(m.start(1), m.end(2), "PERSON", 0.8, "lower_case_name")
            people |= {w for w in (first, last) if sure(w)}

    for m in found:
        word = re.sub(r"['’]s$", "", m.group())
        if not sure(word) or word in _MORE_OFTEN_A_THING and word not in people:
            continue
        if word in _AMBIGUOUS and word not in people and _DIRECTION.search(line, max(0, m.start() - 8), m.start()):
            continue
        alone = _ALONE_BEFORE.search(line, max(0, m.start() - 20), m.start()) and _ALONE_AFTER.match(line, m.end())
        if word in people or (names.is_first_name(word) and (alone or (
                len(word) > 3 and word not in _AMBIGUOUS) or _BEFORE.search(line[max(0, m.start() - 40):m.start()].lower()))):
            yield Match(m.start(), m.start() + len(word), "PERSON", 0.8, "lower_case_name")
