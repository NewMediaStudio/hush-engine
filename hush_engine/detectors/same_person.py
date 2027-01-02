"""A last name that stands alone, when the full name is elsewhere in the document in any form.

The full name can be "Lunara Vossk", "VOSSK, LUNARA", "L. Vossk", an email
address or login, a file name, or two fields of a form. The name alone is then
hidden in logs, records and chats too: "actor=Vossk", "notes_Vossk.txt",
"VOSSK's". Last names that are also words, such as "Stone", need a full name
with a known first and last name, and a place in the text that fits a name.
"""

import re
import unicodedata
from typing import Dict, Iterable, Iterator, Set, Tuple

from hush_engine.data.companies_database import get_companies_db
from hush_engine.data.names_database import get_names_database
from hush_engine.data.negative_gazetteer import is_negative_match

from .addresses import _UP, _everyday
from .name_evidence import _AMBIGUOUS, _MORE_OFTEN_A_THING, _name_words, _unusual
from .names_addresses import _MONTH, _NOT_NAMES, _ROLES, _TEAM
from .structured import Match

_PART = rf"[{_UP}][^\W\d_]*(?:['’\-][^\W\d_]+){{0,3}}"
_PREFIX = r"(?:(?:[Vv]an|[Vv]on|[Dd]e|[Dd]el|[Dd]ella|[Dd]i|[Dd]a|[Dd]os|[Ll]a|[Ee]l|[Aa]l|[Bb]in|[Dd]e la|[Vv]an de[nr]?)[ ])?"
_COMMA = re.compile(rf"(?<![\w@./\-])(?P<last>{_PREFIX}{_PART}),[ ]?(?P<first>{_PART})(?:[ ][{_UP}]\.?)?(?=[ \t]*(?:$|[\n|;)\t.]))")
_INITIAL_FIRST = re.compile(rf"(?<![\w@./\-])[{_UP}]\.[ ]?(?:[{_UP}]\.[ ]?)?(?P<last>{_PREFIX}{_PART})(?![\w@])")
_INITIAL_LAST = re.compile(rf"(?:^|(?<=[|;\t:]))[ \t]*(?P<last>{_PREFIX}{_PART}),?[ ][{_UP}]\.?(?=[ \t]*(?:$|[\n|;\t]))", re.MULTILINE)
_FIELDS = re.compile(rf"(?i:first|given)(?i:[ _\-]?name)?[\"']?[ ]?[:=>|,][ ]*[\"']?(?P<first>{_PART})[\"']?.{{1,40}}?(?i:last|family|sur)(?i:[ _\-]?name)?[\"']?[ ]?[:=>|][ ]*[\"']?(?P<last>{_PREFIX}{_PART})")
_PLUS = re.compile(rf"(?<=[=/])(?P<first>{_PART})(?:\+|%20)(?P<last>{_PART})(?=$|[&\s\"'#])")
_FILE = re.compile(r"(?<![\w.])[\w\-]{5,80}(?=\.(?:pdf|docx?|xlsx?|csv|txt|jpe?g|png|zip|odt|rtf|eml|msg)\b)")
_HANDLE = re.compile(r"(?<![\w.+\-])(?P<a>[A-Za-z][\w.\-]{2,40})(?=@[A-Za-z0-9])|(?<![\w.@])@(?P<b>[A-Za-z][\w.]{3,40})|(?:/home/|/Users/|\\Users\\)(?P<c>[A-Za-z][\w.\-]{2,40})|"
                     r"\b(?i:user(?:name|_?id)?|login|logname|account|acct|actor|handle)[\"']?[ ]?[=: ][ ]?[\"']?(?P<d>[a-z][a-z0-9._\-]{3,40})(?![\w@])")
_ANY = re.compile(r"(?<![^\W_])[^\W\d_]+(?:['’\-][^\W\d_]+)*(?![^\W_])")
_OWNED_BY = re.compile(r"(?i:\b(?:assigned(?: to)?|by|owner|assignee|actor|user|login|agent|reviewer|requester|author|caller|patient|client|contact)[\"']?[ ]?[:= ][ ]?[\"']?)$")
_STARTS_SENTENCE = re.compile(r"(?:^|[.!?][\"')]?[ ]+|\n[ \t]*(?:[-*•#\d.]+[ ]+)?)$")


def _bare(word: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", word.lower()) if c.isascii() and c.isalpha())


def _title(word: str) -> str:
    return re.sub(r"[^\W\d_]+", lambda m: m.group().capitalize(), word.lower()) if word.isupper() and len(word) > 1 else word


def _usable(word: str) -> bool:
    return len(_bare(word)) > 1 and word.lower() not in _ROLES and not _NOT_NAMES.search(word) and not _TEAM.search(word) and not _MONTH.match(word)


_TRUSTED = {"labelled_name", "name_of_email", "name_in_context", "name_before_email", "party_to_a_case", "done_by", "titled", "speaker", "name_by_position", "field_person", "last_name_first"}


# Seldom a last name, often the end of a heading: "Iris Scan Data"
_THINGS = {"data", "system", "systems", "goods", "attorney", "project", "report", "team", "group", "plan", "list", "form", "table", "test", "score", "model", "method", "methods", "program", "process", "analysis",
           "act", "code", "design", "review", "study", "results", "scan", "test", "tool", "version", "center", "school", "award", "prize", "effect", "theory", "period", "account", "service", "services", "members", "member",
           "staff", "people", "students", "days", "day", "work", "no", "yes"}


def _small_words(text: str) -> Set[str]:
    """Words written small in running text, not in a login or file name."""
    return set(re.findall(r"(?:(?<=[ (\"\n])|^)(?<![:=] )(?<! by )[a-zà-ÿ]{3,}(?=[ ,.;:?!)\"\n]|$)", text))


def _last_names(text: str, people: Iterable[Tuple[int, int, str]]) -> Dict[str, bool]:
    """Each last name in its plain form, and whether a known first and last name vouch for it."""
    names, found, small = get_names_database(), {}, _small_words(text)

    def add(first: str, last: str):
        first, last = _title(first), _title(last)
        core = last.split()[-1]
        if not _usable(core) or (first and not _usable(first) and len(first) > 1):
            return
        # "Peter Fields": the list of last names leaves out many that are also words, so a plain first name is enough
        vague = first and _everyday(core) and not names.is_last_name(core) and (is_negative_match(core, "PERSON") or core.lower() in _THINGS)
        sure = bool(first) and not vague and names.is_first_name(first) and (names.is_last_name(core) or not _everyday(first) and first.lower() not in _AMBIGUOUS | _MORE_OFTEN_A_THING and len(first) > 2)
        if core.lower() in _THINGS and not names.is_last_name(core):
            return
        # Two everyday words are no name: "Critical Thinking"
        if _everyday(core) and not sure or first and _everyday(first) and not sure:
            return
        if not sure and not names.is_last_name(core) and not _unusual(core, small):
            return
        found[_bare(core)] = found.get(_bare(core), False) or sure

    for a, b, kind in people:
        words = re.findall(rf"{_PART}|[{_UP}]\.", re.sub(r"['’][sS]$", "", text[a:b]))
        if 1 < len(words) < 5 and (len(words) == 2 or not _everyday(words[-1]) or names.is_last_name(_title(words[-1]))) and "\n" not in text[a:b] and "," not in text[a:b]:
            first, core = _title(words[0].rstrip(".")), _title(words[-1])
            # Detectors also take "Sulfuric Acid" for a person: a list or the spot must say it is one
            if names.is_first_name(first) and core.lower() not in small or names.is_first_name(first) and names.is_last_name(core) or kind in _TRUSTED:
                add(first, core)
    for m in _COMMA.finditer(text):
        if names.is_first_name(_title(m["first"])):
            add(m["first"], m["last"])
    for pattern in (_FIELDS, _PLUS):
        for m in pattern.finditer(text):
            add(m["first"], m["last"])
    for pattern in (_INITIAL_FIRST, _INITIAL_LAST):
        for m in pattern.finditer(text):
            core = _title(m["last"].split()[-1])
            if _usable(core) and names.is_last_name(core) and not get_companies_db().is_company(m["last"]) and (not _everyday(core) or pattern is _INITIAL_FIRST):
                found[_bare(core)] = True
            elif (pattern is _INITIAL_FIRST or "," in m.group()) and _unusual(core, small):       # not "Widget A"
                add("", core)
    for m in _FILE.finditer(text):
        parts = [p for p in re.split(r"[_\-\d.]+", m.group()) if len(p) > 1]
        for one, two in zip(parts, parts[1:]):
            for first, last in ((one, two), (two, one)):
                if names.is_first_name(first.capitalize()) and names.is_last_name(last.capitalize()):
                    add(first.capitalize(), last.capitalize())
                elif names.is_first_name(first.capitalize()) and not _everyday(first) and not _everyday(last) and len(last) > 3:
                    add(first.capitalize(), last.capitalize())
    return found


def _handles(text: str) -> Dict[str, Tuple[str, ...]]:
    handles = {}
    for m in _HANDLE.finditer(text):
        user = (m["a"] or m["b"] or m["c"] or m["d"]).lower()
        if not _TEAM.search(re.sub(r"[._\-]", " ", user)):
            handles["".join(c for c in user if c.isalpha())] = tuple(p for p in re.split(r"[^a-z]+", user) if p)
    return handles


def _in_handle(word: str, handles: Dict[str, Tuple[str, ...]]) -> int:
    """"stone" in gstone@: 1. In grace.stone@ and gracestone@, with a known first name: 2."""
    names = get_names_database()
    best = 0
    for glued, parts in handles.items():
        if len(parts) > 1 and word == parts[-1]:
            best = max(best, 2 if names.is_first_name(parts[0].capitalize()) else 1 if len(parts[0]) == 1 or not _everyday(parts[0]) else 0)
        elif glued.endswith(word) and glued != word:
            ahead = glued[:-len(word)]
            best = max(best, 2 if len(ahead) > 2 and names.is_first_name(ahead.capitalize()) else 1 if len(ahead) == 1 and len(word) > 3 else 0)
        elif len(glued) == len(word) + 1 and glued.startswith(word) and len(word) > 3:
            best = max(best, 1)
    return best


_PARTICLES = re.compile(r"(?<![^\W_])(?:(?i:van|von|de|del|della|di|da|dos|la|el|al|bin|der|den)[ ]){1,2}$")


def last_names_alone(text: str, people: Iterable[Tuple[int, int, str]]) -> Iterator[Match]:
    people = list(people)
    document = NamesOfADocument()
    document.add(text, people)
    yield from document.in_codes(text)
    names, known, handles = get_names_database(), document.last, _handles(text)
    if not known and not handles:
        return
    small = _small_words(text)
    asked: Dict[str, bool] = {}
    for m in _ANY.finditer(text):
        a, b = m.span()
        if owner := re.search(r"['’][sS]$", m.group()):
            b -= len(owner.group())
        word, bare = text[a:b], _bare(text[a:b])
        if len(bare) < 2:
            continue
        capital, common = word[0].isupper(), _everyday(word)
        if bare not in known:
            # Seen only in a login: then it must be a name nobody uses as a word, or a listed last name
            if bare not in asked:
                particles = _bare(p.group()) if (p := _PARTICLES.search(text[max(0, a - 12):a])) else ""
                proof = max(_in_handle(bare, handles), particles and _in_handle(particles + bare, handles) or 0) if len(bare) > 2 and _usable(word) else 0
                asked[bare] = proof == 2 or proof == 1 and (names.is_last_name(bare.capitalize()) or not common)
            if not asked[bare]:
                continue
        before = text[max(0, a - 24):a]
        if not capital:
            # "actor=vossk", "notes_vossk.txt", "held by vossk"; not a word in a sentence
            joined = before[-1:] in ("_", ".", "/", "-", "@", "=") or text[b:b + 1] in ("_", "@")
            if not _OWNED_BY.search(before) and (_also_a_word(word) or len(bare) < 4 or not joined):
                continue
        elif common and len(bare) < 4:
            continue
        elif common:
            starts = bool(_STARTS_SENTENCE.search(before))
            # "Stone walls", "Banks are closed" when the text also says "banks"
            if starts and word.lower() in small and not owner and not re.match(r"[ ]?[:>]", text[b:b + 2]):
                continue
            # "First Banks Group", "Price List": part of a longer title, not a person
            if re.match(rf"[ ][{_UP}]", text[b:b + 2]) and not re.search(r"[=:>|,/(\-][ ]?$", before):
                continue
        if capital and (particles := _PARTICLES.search(text[max(0, a - 12):a])):
            a -= len(particles.group())
        yield Match(a, b, "PERSON", 0.8, "last_name_alone")


# --- One document in several pieces: blocks of a picture, pages, cells -----------------------

_CODE = re.compile(r"(?<![\w.\-])(?=[\w.\-]*[_.\-\d]|[\w.\-]*[^\W\d_][A-ZÀ-ÖØ-Þ])[\w.\-]{4,}")
_PIECE = re.compile(rf"[{_UP}]?[a-zß-öø-ÿ]+|[{_UP}]+(?![a-zß-öø-ÿ])")


def _also_a_word(word: str) -> bool:
    return _everyday(word) or word.lower() in _name_words() or word.lower() in _THINGS


class NamesOfADocument:
    """First and last names found anywhere in a document, to look for in all of it.

    `add` takes each piece of text with what was found there, `matches` gives the places where
    one of those names stands alone or is a whole part of a file name, login or code:
    "Vossk_1040.pdf", "scan-vossk-2.png", "LunaraVossk7".
    """

    def __init__(self):
        self.last: Dict[str, bool] = {}
        self.first: Set[str] = set()
        self.in_files: Set[str] = set()      # last words of anything taken for a name: enough inside a file name or code

    def add(self, text: str, people: Iterable[Tuple[int, int, str]]) -> None:
        people = list(people)
        names, small = get_names_database(), _small_words(text)
        for name, sure in _last_names(text, people).items():
            self.last[name] = self.last.get(name, False) or sure
        for a, b, _ in people:
            words = re.findall(_PART, text[a:b])
            first = _title(words[0]) if words else ""
            last = _bare(words[-1]) if 1 < len(words) < 5 else ""
            if len(last) > 3 and _usable(words[-1]) and not _also_a_word(words[-1]) and words[-1].lower() not in small:
                self.in_files.add(last)
            if len(words) > 1 and len(first) > 2 and names.is_first_name(first) and not _also_a_word(first) and first.lower() not in _AMBIGUOUS | _MORE_OFTEN_A_THING:
                self.first.add(_bare(first))

    def add_last(self, name: str) -> None:
        """A last name by itself, from a column that holds nothing else."""
        if _usable(name) and len(_bare(name)) > 2:
            self.last[_bare(name)] = True

    def matches(self, text: str) -> Iterator[Match]:
        if not self.last and not self.first and not self.in_files:
            return
        yield from self.in_codes(text)
        for m in _ANY.finditer(text):
            word = re.sub(r"['’][sS]$", "", m.group())
            bare = _bare(word)
            if word[0].isupper() and len(bare) > 2 and not _also_a_word(word) and (bare in self.last or bare in self.first):
                yield Match(m.start(), m.start() + len(word), "PERSON", 0.8, "last_name_alone")

    def in_codes(self, text: str) -> Iterator[Match]:
        for m in _CODE.finditer(text):
            code = m.group()
            strong = bool(re.search(r"[_\d]|\.[a-z]{2,4}$", code))
            for piece in _PIECE.finditer(code):
                word, bare = piece.group(), _bare(piece.group())
                if len(bare) < 2 or not (bare in self.last or bare in self.first or bare in self.in_files):
                    continue
                # "stone-built", "long_term": a name that is also a word needs its capital and a file name or code around it
                if (_also_a_word(word) or len(bare) < 4) and not (word[0].isupper() and strong and self.last.get(bare)):
                    continue
                yield Match(m.start() + piece.start(), m.start() + piece.end(), "PERSON", 0.8, "last_name_alone")
