"""The rest of a name that was found in part, its nickname, and every later mention of it.

"Thaís dos ____", "____ van den Heuvelink", 'Maude "Zuzi" Tilling', "goes by Zuzi",
"Pemberwick, ____". One readable part is enough to recognise a person.
"""

import re
import unicodedata
from typing import Iterable, Iterator, List, Set, Tuple

from hush_engine.data.names_database import get_names_database

from .addresses import _UP, _everyday
from .name_evidence import (
    _AMBIGUOUS,
    _MORE_OFTEN_A_THING,
    _NEVER,
    _is_country,
    _name_words,
    _unusual,
    _words_in_lower_case,
)
from .names_addresses import _MONTH, _NOT_NAMES, _ROLES
from .structured import Match

_WORD = rf"[{_UP}][^\W\d_]*(?:['’\-][^\W\d_]+)*"
# Always part of a name in front of a capital, and words that other languages also use in ordinary sentences
_SURE = r"(?:van de[nrs]?|van ['’]t|von (?:der|dem|den)|von|van|vom|dos|das|bint|bin|ibn|ter|ten|zur|degli|della|dello)"
_MAYBE = r"(?:de la|de las|de los|de|del|da|do|di|du|des|la|le|el|al|ben|abu|zu|af|av|[Dd]e[nr]|y|e)"
_CAPITAL = r"(?:Al|El|Ben|Abu|Bin|Ibn|Di|De|Del|Della|De La|Da|Dos|Du|La|Le|Van|Van De[nr]?|Von|Von Der|Ní|Ni|Nic|Mac|Ó|O|St\.?|VAN|VAN DE[NR]?|VON|VON DER|DE|DE LA|DEL|DOS|DI|DA|AL|EL)"
_PARTICLES = rf"(?:{_SURE}|{_MAYBE}|{_CAPITAL})"
_AFTER = re.compile(rf"[ \u00a0]\n?(?P<particle>{_PARTICLES}[ ])?(?P<word>{_WORD})(?![\w@]|[-.]\w)")
_BEFORE = re.compile(rf"(?<![\w@./\-])(?P<word>{_WORD})(?P<between>[ \u00a0](?:{_PARTICLES}[ ])?)$")
_LEFT_OVER = re.compile(rf"(?<![\w@./\-])(?P<particle>{_SURE}|{_MAYBE}|{_CAPITAL})[ ]$")
_TITLED = re.compile(r"\b(?i:mr|mrs|ms|miss|mx|dr|prof|herr|frau|señora?|mme|sig)\b\.?[ ]$")
# "Thaís dos Santos": between two capitals these words leave only a person
_WITH_PARTICLE = re.compile(rf"(?<![\w@./\-])(?P<first>{_WORD})[ ](?P<particle>{_SURE})[ ](?P<last>{_WORD}(?:[ ]{_WORD})?)(?![\w@]|[-.]\w)")
_LAST_BEFORE = re.compile(rf"(?:^|(?<=[\n\t|;\"]))[ ]*(?P<last>(?:{_PARTICLES}[ ])?{_WORD}(?:[ ]{_WORD})?), ?$")
_ENDS = re.compile(r"(?:[ ][A-Z]\.?)?[ ]*(?:$|[\n\t|;\"<(])")

# "Rosalind Ibarra-Cole": a listed first name, and a last name of which one half is listed
_DOUBLE = re.compile(rf"(?<![\w@./\-])(?P<first>{_WORD})(?:[ ](?:{_WORD}|[A-Z]\.))?[ ](?P<one>[{_UP}][^\W\d_]+)-(?P<two>[{_UP}][^\W\d_]+)(?![\w@]|[-.]\w)")
# "Principal: Tilling, Maude" in a field of its own
_TURNED = re.compile(rf"(?:^|[:|;\t]\**)[ \t]*(?P<name>(?P<last>(?:{_PARTICLES}[ ])?{_WORD}(?:[ ]{_WORD})?),[ ](?P<first>{_WORD})(?:[ ](?:{_WORD}|[A-Z]\.?))?)[ \t*]*(?=$|[\n|;\t])", re.MULTILINE)
# {"displayName": "Rosalind Fay Pemberwick"}, not {"fileName": ...}
_NAME_FIELD = re.compile(rf"(?i:display|full|legal|customer|client|patient|contact|person|owner|holder|employee|member|guest|tenant|author|recipient|sender|applicant|student)[ _\-]?(?i:name)[\"']?[ ]?[:=>][ ]?[\"']?"
                         rf"(?P<name>{_WORD}(?:[ ](?:{_PARTICLES}[ ])?(?:{_WORD}|[A-Z]\.)){{1,4}})(?=[ ]*(?:$|[\"'\n<|;,]))")
# "hi its maude tilling here": one listed first name, and a word nobody uses otherwise
_SMALL_LETTERS = re.compile(r"\b(?i:it['’]?s|i['’]?m|i am|this is|name['’]?s|name is|regards,?|thanks,?|cheers,?)\s+(?P<name>(?P<first>[^\W\d_]{3,})[ ](?P<last>[^\W\d_]{4,}))(?![\w@])")
# "Dear Ann Lee & Mallory Ibarra-Banks"
_SECOND = re.compile(rf"[ ](?:&|and)[ ](?P<name>{_WORD}(?:[ ](?:{_PARTICLES}[ ])?{_WORD}){{1,3}})(?![\w@])")
_TITLE_BEFORE = re.compile(r"(?<!\w)(?:Mx|Mr|Mrs|Ms|Miss|Dr|Prof)\.?[ ]$")

_IN_QUOTES = re.compile(rf"(?<![\w@./\-])(?P<first>{_WORD})[ ](?:\"|“|‘|'|\()(?P<nick>{_WORD})(?:\"|”|’|'|\))(?P<last>[ ](?:{_PARTICLES}[ ])?{_WORD})?(?![\w@])")
_CALLED = re.compile(rf"\b(?i:goes by(?: the name)?|(?:just |please )?call me|(?:calls?|called) (?:him|her|them|me)|nicknamed|nickname(?: is|:)?|preferred name(?: is|:)?|prefers(?: to be called| to go by)?|"
                     rf"a\.?k\.?a\.?|also known as|better known as|known to (?:friends|family|everyone) as|for short[,:]?)[ ]+[\"“'‘]?(?P<nick>{_WORD})(?![\w@]|[-.]\w)")
_TWO_FIELDS = re.compile(rf"\b(?i:surname|last name|family name|forename|first name|given names?)[ ]?:?[ ]+(?P<name>{_WORD})(?=[ ]+(?i:surname|last name|family name|forename|first name|given names?|dob|date of birth|d\.o\.b|sex|gender|title|initials?)\b)")


def _fold(word: str) -> str:
    """Names are listed with or without accents: "Siobhán" as "Siobhan"."""
    return "".join(c for c in unicodedata.normalize("NFKD", word) if not unicodedata.combining(c)).replace("ı", "i").replace("Đ", "D").replace("đ", "d").replace("ł", "l").replace("Ł", "L")


def _plain(word: str) -> str:
    return word.title() if word.isupper() and len(word) > 1 else word


def _first(word: str) -> bool:
    names, word = get_names_database(), _plain(word)
    return (names.is_first_name(word) or names.is_first_name(_fold(word))) and word.lower() not in _AMBIGUOUS | _MORE_OFTEN_A_THING


def _last(word: str) -> bool:
    names, word = get_names_database(), _plain(word)
    return names.is_last_name(word) or names.is_last_name(_fold(word))


def _a_word(word: str) -> bool:
    low = word.lower()
    return _everyday(word) or low in _name_words() or low in _NEVER or low in _ROLES or bool(_MONTH.match(low) or _NOT_NAMES.fullmatch(low)) or _is_country(word)


def _whole(text: str, a: int, b: int, lower: Set[str]) -> Tuple[int, int]:
    """Read on to the right and to the left for as long as it can only be the same name."""
    if "@" in text[a:b] or re.search(r"\d", text[a:b]):
        return a, b
    if owner := re.search(r"['’][sS]$", text[a:b]):
        b -= len(owner.group())
    words = re.findall(_WORD, text[a:b])
    if not words or len(words) > 5:
        return a, b
    person = _first(words[0]) or len(words) > 1 and (any(_last(w) for w in words[1:]) or all(_unusual(w, lower) for w in words))
    if half := re.compile(rf"(?:-[{_UP}][^\W\d_]+){{1,2}}(?![\w@])").match(text, b):       # "Ibarra" of "Ibarra-Banks"
        if len(words) > 1 or _last(words[0]):
            b = half.end()
    for _ in range(3):
        if re.match(r"['’][sS]\b", text[b:b + 2]) or not (m := _AFTER.match(text, b)):
            break
        word, particle, end = m["word"], m["particle"], m.end()
        if owner := re.search(r"['’][sS]$", word):
            word, end = word[:-2], end - 2
        if word.isupper() and len(word) > 1 and not text[a:b].isupper() and not particle and len(word) < 4:       # "Maude Tilling PDF"
            break
        fits = not _a_word(word) and word.lower() not in lower if particle else _unusual(word, lower) or _last(word) and not _a_word(word) and word.lower() not in lower
        if not fits or not person and not (particle and re.match(_SURE, particle)):
            break
        b = end
    for _ in range(3):
        m = _BEFORE.search(text, max(0, a - 50), a)
        if not m or _a_word(m["word"]) or m["word"].lower() in lower:
            break
        joined = bool(m["between"].strip())
        if not (_first(m["word"]) or joined and _unusual(m["word"], lower) and re.search(_SURE, m["between"])):
            break
        a = m.start()
    if m := _LEFT_OVER.search(text, max(0, a - 12), a):
        if re.fullmatch(_SURE, m["particle"]) or _TITLED.search(text, max(0, m.start() - 10), m.start()):
            a = m.start()
    if (m := _LAST_BEFORE.search(text, max(0, a - 60), a)) and _ENDS.match(text, b) and _first(words[0]):
        parts = [w for w in re.findall(_WORD, m["last"]) if not re.fullmatch(_CAPITAL, w)]
        if parts and all(_unusual(w, lower) or _last(w) and not _a_word(w) for w in parts):
            a = m.start("last")
    if title := _TITLE_BEFORE.search(text, max(0, a - 6), a):
        a = title.start()
    return a, b


def _nicknames(text: str, people: List[Tuple[int, int]], lower: Set[str]) -> Iterator[Tuple[int, int, str]]:
    def near(a, b):
        return any(x < b and a < y for x, y in people)

    def nick(word):
        return not _a_word(word) and not (word.isupper() and len(word) < 6) and word.lower() not in lower

    for m in _IN_QUOTES.finditer(text):
        if not m["last"] and "(" in m.group() or not (_first(m["first"]) or near(*m.span("first")) or m["last"] and near(*m.span("last"))):
            continue
        if nick(m["nick"]) or m["last"] and "(" not in m.group():       # Peter "Stone" Vossk: between the names any word is one
            end = m.end() if m["last"] and not _a_word(m["last"].split()[-1]) else m.end("nick")
            yield m.start(), end, m["nick"]
    for m in _CALLED.finditer(text):
        word = re.sub(r"['’][sS]$", "", m["nick"])
        if nick(word):
            yield m.start("nick"), m.start("nick") + len(word), word
    for m in _TWO_FIELDS.finditer(text):
        if nick(m["name"]):
            yield *m.span("name"), m["name"]


def whole_names(text: str, people: Iterable[Tuple[int, int]]) -> Iterator[Match]:
    """`people` are the names found so far, as start and end."""
    lower, spans, again = _words_in_lower_case(text), sorted(set(people)), set()
    found = set()
    for m in _WITH_PARTICLE.finditer(text):
        words = re.findall(_WORD, m["last"])
        if (_first(m["first"]) or _unusual(m["first"], lower) and _unusual(words[0], lower)) and not _a_word(words[0]) and not _a_word(m["first"]):
            found.add(_whole(text, m.start(), m.start("last") + len(words[0]), lower))
    for m in _NAME_FIELD.finditer(text):
        if not any(_everyday(w) or _NOT_NAMES.fullmatch(w.lower()) for w in re.findall(_WORD, m["name"])):
            found.add(m.span("name"))
    for m in _SMALL_LETTERS.finditer(text):
        last = m["last"]
        if m["name"].islower() and _first(m["first"].title()) and not _a_word(m["first"]) and not _a_word(last) and _unusual(last.title(), set()) and not re.search(r"(?:ing|ed|ly)$", last[-3:]) or (
                m["name"].islower() and _first(m["first"].title()) and not _a_word(m["first"]) and _last(last.title()) and not _a_word(last)):
            found.add(m.span("name"))
    for m in _DOUBLE.finditer(text):
        if _first(m["first"]) and (_last(m["one"]) or _last(m["two"])):
            found.add(m.span())
    for m in _TURNED.finditer(text):
        words = re.findall(_WORD, m["last"])
        if _first(m["first"]) and all((_last(w) or _unusual(w, lower)) and not _a_word(w) for w in words if not re.fullmatch(_CAPITAL, w)):
            found.add(m.span("name"))
    for a, b, word in _nicknames(text, spans, lower):
        found.add((a, b))
        again.add(word)
    for a, b in spans:
        if " " in text[a:b] and (m := _SECOND.match(text, b)):
            words = re.findall(_WORD, re.sub(r"['’][sS]$", "", m["name"]))
            if all(_unusual(w, lower) or (_first(w) or _last(w)) and not _a_word(w) for w in words if not re.fullmatch(_CAPITAL, w)):
                found.add((m.start("name"), m.end("name")))
        whole = _whole(text, a, b, lower)
        if whole[0] < a or whole[1] > b:
            found.add(whole)
    for a, b in found:
        yield Match(a, b, "PERSON", 0.8, "whole_name")
    # Every other mention of a part: "told maricarmen to wait", "ARIZMENDI WANTS A REFUND"
    for a, b in {*spans, *found}:
        words = re.findall(_WORD, re.sub(r"['’][sS]$", "", text[a:b]))
        if 1 < len(words) < 7 and "@" not in text[a:b] and (_first(words[0]) or _last(words[-1])):
            again.update(words)
    parts = {_fold(w).lower() for w in again if len(w) > 3 and not _a_word(w) and w.lower() not in lower - {x.lower() for x in again if _first(x)}}
    if parts:
        for m in re.finditer(r"(?<![\w@./\-])[^\W\d_]{4,}(?![\w@]|[-.]\w)", text):
            if _fold(m.group()).lower() in parts:
                yield Match(m.start(), m.end(), "PERSON", 0.8, "whole_name")
