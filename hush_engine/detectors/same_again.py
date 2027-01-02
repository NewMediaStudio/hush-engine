"""A value that is hidden once and stands somewhere else in the text in the same or nearly the same form.

"Employee ID: 20417" has a label, "We told 20417 to come back" has none. Only whole words, and only values that
cannot be an ordinary word or a small number: a user name English does not know, a code or a number of five digits or more,
the last name of a full name in lower case.
"""

import re
from functools import lru_cache
from typing import FrozenSet, List, Sequence, Tuple

from hush_engine.data.names_database import get_names_database

from .name_evidence import _name_words, _ordinary_words, work_words
from .structured import Match

_LEAST_DIGITS = 5
_NUMBERS = frozenset(("ID", "NATIONAL_ID", "PASSPORT", "DRIVERS_LICENSE", "BANK_NUMBER", "CREDIT_CARD", "MEDICAL_RECORD"))
_ROUND = re.compile(r"\d{1,3}0{3,}|(?:19|20)\d\d(?:0[1-9]|1[0-2])(?:[0-2]\d|3[01])")          # 100000, 20310412
_AMOUNT_BEFORE = re.compile(r"[$€£¥₹#] ?$|[\d.,]$")
_AMOUNT_AFTER = re.compile(r"[.,]\d|%| ?(?:units?|pcs|pieces|USD|EUR|GBP|dollars|euros|miles|km|people|records|rows|bytes)\b")


# Last names that are everyday words, and that the lists of ordinary words leave out because they are names
_ALSO_WORDS = frozenset("""woods wood hill hills banks bank brooks brook rivers river waters water fields field stone stones wren wolf fox bird birds fish swan crane drake hawk nightingale partridge bush rose flowers flower berry cherry
moss reed reeds heath marsh moor moore forest lake pond pool poole well wells spring springs summers winters winter summer snow frost rain day days weeks may march noon sharp short long little small large strong young old white
black brown green gray grey silver gold golden steel iron cook cooks baker butler carter carver cooper farmer fisher gardener hunter mason miller painter parker porter potter sawyer shepherd singer skinner smith tailor taylor
turner walker weaver king kings queen prince duke knight pope bishop abbot church chapel temple house houses hall halls barn barnes mill mills bridge bridges street streets lane way gate gates park parks castle tower towers
ford port love joy hope grace best good goodman power powers price prices rich money cash penny major sergeant case cases cross bell bells ball book books page pages paper pen penn read reader story sweet sugar salt pepper rice
bean beans corn lamb bacon ham beer wine drinkwater head hand hands foot legg bone bones blood heart face hair beard shaw shields shield sword spear arrow bow archer battle war peace noble savage wild wise swift quick rush
speed race chase chance luck fortune bright light lamb moon sun starr star stars north south east west english french german welsh irish scott holland ireland england""".split())


@lru_cache(maxsize=1)
def _words() -> FrozenSet[str]:
    return _ordinary_words() | work_words() | frozenset(_name_words()) | _ALSO_WORDS


def _worth(value: str, kind: str) -> bool:
    if kind == "USERNAME":
        return bool(re.fullmatch(r"@?[\w.\-]{5,40}", value)) and not value.lstrip("@").isdigit() and value.lstrip("@").lower() not in _words() and not re.fullmatch(r"[a-z]+(?:[\-_][a-z]+)+|[A-Z][a-z]+|[A-Z]{1,5}-?\d{1,4}", value)
    return (kind in _NUMBERS and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9\-/]{4,30}", value) is not None
            and sum(c.isdigit() for c in value) >= _LEAST_DIGITS and not _ROUND.fullmatch(value))


def again(text: str, seen: Sequence[Tuple[int, int, str]]) -> List[Match]:
    """Matches for letters that no find in `seen` (start, end, type) covers."""
    hidden, kinds = bytearray(len(text)), {}
    for a, b, kind in seen:
        hidden[a:b] = b"\1" * (b - a)
        value = text[a:b].strip(" \t\n\"'*`.,:;()")
        if _worth(value, kind):
            kinds.setdefault(value.lstrip("@").lower(), kind)
        elif kind == "PERSON" and re.fullmatch(r"[A-Z][\w'’\-]+(?: \S+){0,2} [A-Z][\w'’\-]{3,}", value):
            last = value.split()[-1].lower()
            if last not in _words() and any(get_names_database().is_name(w) for w in (value.split()[0], last.capitalize())):
                kinds.setdefault(last, kind)
    out = []
    if not kinds:
        return out
    low = text.lower()
    if len(low) != len(text):       # "İ" becomes two letters
        return out
    for value, kind in kinds.items():
        at = low.find(value)
        while at >= 0:
            end = at + len(value)
            if (not (low[at - 1:at].isalnum() or low[end:end + 1].isalnum() or low[at - 1:at] in ("-", "_", "/") or low[end:end + 1] in ("-", "_", "/"))
                    and any(not hidden[i] for i in range(at, end) if text[i].isalnum())
                    and not (kind == "PERSON" and not text[at:end].islower() and not text[at:end].isupper())        # "Whispering Woods": other rules look for names
                    and not (value.isdigit() and (_AMOUNT_BEFORE.search(text[max(0, at - 2):at]) or _AMOUNT_AFTER.match(text, end)))):
                out.append(Match(at, end, kind, 0.8, "same_again"))
            at = low.find(value, end)
    return out
