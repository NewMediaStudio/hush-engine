"""Use a list of names, and the rest of the document, to judge names and usernames.

`known_names` adds what the statistical detectors miss: a first and last name
together, a name alone on its line, and every other mention of a name already
found. `implausible` drops what they invent: "Launch" as a person when the
document also says "launch", "start-up" as a username.
"""

import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, Iterator, List, Set

import hush_engine.data
from hush_engine.data.cities_database import get_cities_db
from hush_engine.data.companies_database import get_companies_db
from hush_engine.data.countries_database import get_countries_database
from hush_engine.data.names_database import get_names_database
from hush_engine.data.negative_gazetteer import is_negative_match

from .names_addresses import _MONTH, _NOT_NAMES, _ROLES, _everyday_words, unwrapped
from .structured import Match

_WORD = r"[A-ZÀ-ÖØ-Þ][^\W\d_]*(?:['’\-][^\W\d_]+)*"
_PAIR = re.compile(rf"(?<![\w@./\-])({_WORD})((?:[ \u00a0](?:[A-Z]\.|{_WORD}|de|da|van|von|der|den|del|la|bin|al)){{1,3}})(?![\w@]|[-./]\w)")
_ONE = re.compile(rf"(?<![\w@./\-]){_WORD}(?![\w@]|[-./]\w)")
_FIELD = re.compile(r"[^\n\t|,;:()–—\u00a0]+")
_OWN_LINE_NUMBER = re.compile(r"^[ \t]*(\d{8,14})[ \t]*$", re.MULTILINE)
# "Interviewer Pin No.: 210701234567", "ROLL AB:2107Y1A0512". A PIN of 3 to 8 digits is a card code, see structured.py
_STUDENT_NUMBER = re.compile(
    r"\b(?:roll|pin|enrol?lment|matric(?:ulation)?|reg(?:istration|d)?\.?|hall ?ticket)\s*(?:number|num|no)?\.?\s*[:#\-]?\s*"
    r"(?P<value>(?:[A-Z][A-Za-z]\.?:)?(?=[A-Z0-9]*\d{4})[A-Z0-9]{9,14})(?!\w)", re.IGNORECASE)
_LONG_NUMBER = re.compile(r"(?<![\w.,/#=\-+$€£])\d{12}(?![\w/=\-]|[.,]\d)")
_LABELLED_USER = re.compile(
    r"\b(?:user(?:name)?|login|handle|account|assigned to|assignee|comment(?:ed)? by|created by|updated by|reported by|"
    r"reporter|closed by|reviewed by|member|profile|logged in as|signed in as)\s*[:=]?\s+@?(?P<value>[a-z][a-z0-9._\-]{3,29})"
    r"(?=\s*(?:[(,;|:\n]|\.\s|$|logged|signed|has\b|was\b|changed|updated|commented|on\s+\d))", re.IGNORECASE)

# First names that are more often something else
_AMBIGUOUS = {
    "art", "grace", "mark", "may", "young", "virginia", "jordan", "georgia", "florence", "sydney", "charlotte", "chelsea",
    "austin", "dallas", "houston", "lincoln", "washington", "israel", "india", "china", "chad", "kenya", "asia", "carolina",
    "victoria", "savannah", "madison", "phoenix", "diamond", "crystal", "faith", "joy", "rose", "lily", "summer", "autumn",
    "dawn", "christian", "major", "king", "prince", "baby", "angel", "dean", "rich", "frank", "bill", "sue", "pat", "drew",
    "guy", "miles", "page", "ray", "rob", "van", "will", "june", "august", "april", "mary", "sunny", "royal", "precious", "london",
}
# Not people, most of the time
_MORE_OFTEN_A_THING = {"asia", "paris", "milan", "mars", "genesis", "mercedes", "hunter", "rica", "busi", "rehab", "vita", "philippine",
                       "santiago", "salvador", "orlando", "cairo", "lima", "sofia", "siena", "verona", "valencia", "adelaide", "java", "ruby",
                       "alexa", "siri", "cortana", "trinity", "carmen", "monica", "santa", "saint"}
_NEVER = {
    "after", "although", "another", "because", "before", "being", "besides", "both", "despite", "during", "each", "finally",
    "first", "firstly", "given", "having", "hence", "here", "however", "instead", "later", "many", "most", "moreover", "often",
    "once", "other", "our", "overall", "second", "secondly", "several", "since", "some", "such", "their", "then", "there",
    "therefore", "these", "this", "those", "though", "through", "thus", "today", "unlike", "until", "using", "what", "when",
    "where", "which", "while", "with", "within", "without", "working", "yes", "your", "here’s", "here's", "it’s", "it's",
}


# "Mr. Story": whatever the word, a title makes it a name
_TITLE = re.compile(r"\b(?:mr|mrs|ms|miss|mx|dr|prof|professor|rev|sir|judge|justice)\b\.?\s*$", re.IGNORECASE)
_LAST_FIRST = re.compile(rf"(?<![\w@./\-])({_WORD}), ({_WORD})(?![\w@]|[-./]\w)")
# These say plainly that a user name follows
_CERTAIN_USER = re.compile(
    r"\b(?:Assigned to|Comment by|Created by|Updated by|Closed by) (?P<a>[a-z][a-z]{5,24})(?=:| \()|\bUser (?P<b>[a-z]{5,24})(?= (?:logged|signed) )")


@lru_cache(maxsize=1)
def _ordinary_words() -> FrozenSet[str]:
    """Ordinary English words, counted in student essays. No known names among them."""
    path = Path(hush_engine.data.__file__).with_name("common_words.txt")
    return frozenset(path.read_text(encoding="utf-8").split())


@lru_cache(maxsize=1)
def work_words() -> FrozenSet[str]:
    """Words of forms, contracts, tables and manuals. See tools/work_words.py. Hardly ever a name."""
    path = Path(hush_engine.data.__file__).with_name("work_words.txt")
    return frozenset(path.read_text(encoding="utf-8").split())


@lru_cache(maxsize=1)
def _name_words() -> Dict[str, int]:
    """Names that are also words, and how many of 5,807 student essays use them so."""
    path = Path(hush_engine.data.__file__).with_name("name_words.txt")
    return {word: int(n) for word, n in (line.split() for line in path.read_text(encoding="utf-8").splitlines())}


def _is_country(word: str) -> bool:
    return word.lower() not in {"jordan", "chad", "georgia", "israel"} and get_countries_database().is_country(word)


_OWNER = re.compile(r"['’][sS]$")


def _plain(word: str) -> str:
    return word.title() if word.isupper() else word


def _common(word: str, lower_words: Set[str]) -> bool:
    return word.lower() in lower_words or word.lower() in _NEVER


def _words_in_lower_case(text: str) -> Set[str]:
    return set(re.findall(r"(?<![\w@./\-])[a-zà-ÿ]{3,}(?![\w@])", text))


def known_names(text: str, found: Iterable) -> Iterator[Match]:
    """`found` are the names detected so far, as spans with start and end."""
    names, lower = get_names_database(), _words_in_lower_case(text)

    def name_like(word):
        # "Al-Masri" need not be listed
        arabic = re.fullmatch(r"(?:Al|El|AL|EL)-(\w{3,})", word)
        return (names.is_name(_plain(word)) or bool(arabic and arabic[1].lower() not in _ordinary_words())) and not _common(word, lower)

    seen: List[str] = [text[f.start:f.end] for f in found]
    line, at = unwrapped(text), 0
    while m := _PAIR.search(line, at):
        words = re.findall(_WORD, m.group())
        # "DEAR MARIA LOPEZ": try again from the next word
        at = m.start(2)
        if len(words) < 2 or not names.is_first_name(_plain(words[0])) or _common(words[0], lower):
            continue
        end = m.start(2)
        for w in re.finditer(rf"[ \u00a0](?:[A-Z]\.|{_WORD}|\w+)", m[2]):
            owner = _OWNER.search(w.group())        # "Maria Garcia's email"
            word = _OWNER.sub("", w.group()[1:])
            if re.fullmatch(_WORD, word) and len(word) > 1 and not name_like(word):
                break
            if re.fullmatch(r"[ \u00a0][A-Z]", w.group()):      # "So I", not an initial
                break
            end = m.start(2) + (owner.start() + w.start() if owner else w.end())
            if owner:
                break
        if end > m.start(2):
            yield Match(m.start(), end, "PERSON", 0.85, "known_name")
            seen.append(line[m.start():end])
            at = end

    for m in _LAST_FIRST.finditer(text):
        if ((names.is_last_name(_plain(m[1])) or name_like(m[1])) and names.is_first_name(_plain(m[2])) and m[2].lower() not in _AMBIGUOUS
                and not _common(m[1], lower) and not _common(m[2], lower)):
            yield Match(m.start(), m.end(), "PERSON", 0.85, "last_name_first")
            seen.append(m[2] + " " + m[1])

    for field in _FIELD.finditer(text):
        # A field of its own: one known first name is enough
        value = field.group().strip(" .-*_•")
        words = value.split()
        if (2 <= len(words) <= 4 and all(re.fullmatch(_WORD, w) for w in words) and names.is_first_name(_plain(words[0]))
                and words[0].lower() not in _AMBIGUOUS and not any(_common(w, lower) for w in words)):
            start = field.start() + field.group().index(value)
            yield Match(start, start + len(value), "PERSON", 0.8, "name_alone")
            seen.append(value)

    parts = {w for name in seen if len(name.split()) > 1 for w in re.findall(_WORD, name)
             if len(w) > 2 and name_like(w)}
    singles = [m for m in _ONE.finditer(text)]
    for m in singles:
        word = re.sub(r"['’]s$", "", m.group())
        inside = m.start() > 0 and text[max(0, m.start() - 2):m.start()].strip(" \u00a0(\"“") not in (".", "!", "?", "")
        # At the start of a sentence any word has a capital, so there the name must not be a word as well
        if word in parts or (names.is_first_name(word) and word.lower() not in _AMBIGUOUS and len(word) > 3
                             and (inside or word.lower() not in _name_words() and word.lower() not in _MORE_OFTEN_A_THING) and not _common(word, lower) and not _is_country(word)):
            parts.add(word)
    for m in singles:
        word = re.sub(r"['’]s$", "", m.group())
        if word in parts:
            yield Match(m.start(), m.start() + len(word), "PERSON", 0.8, "repeated_name")


_SUFFIX_AFTER = re.compile(r",?[ \u00a0](?:Jr|Sr|II|III|IV|M\.?D|D\.?D\.?S|D\.?M\.?D|D\.?V\.?M|Ph\.?D|D\.?O|R\.?N|Esq|C\.?P\.?A|LL\.?[BM]|J\.?D)\b\.?")
_NEXT = re.compile(rf"[ \u00a0](?:[A-Z]\.[ \u00a0])?({_WORD})(?![\w@]|[-./]\w)")
_PREVIOUS = re.compile(rf"(?<![\w@./\-])({_WORD})[ \u00a0](?:[A-Z]\.[ \u00a0])?$")


def complete_names(text: str, found: Iterable) -> Iterator[Match]:
    """The rest of a name found in part: "Lance ____", "Diamond ____", "____ Mills, DDS"."""
    names, lower = get_names_database(), _words_in_lower_case(text)

    def first_name(word):
        return names.is_first_name(_plain(word)) and word.lower() not in lower and not _is_country(word)

    for f in list(found):
        start, end = f.start, f.end
        words = re.findall(_WORD, text[start:end])
        if len(words) == 1 and words[0] == text[start:end]:
            after = _NEXT.match(text, end)
            before = _PREVIOUS.search(text, max(0, start - 30), start)
            if before and before[1].lower() not in _NEVER and (first_name(before[1]) or _unusual(before[1], lower) and _unusual(words[0], lower)):
                start = before.start(1)
            elif (after and first_name(words[0]) and (words[0].lower() not in _AMBIGUOUS or names.is_last_name(_plain(after[1]))) and after[1].lower() not in _NEVER
                  and after[1].lower() not in _ROLES and not _NOT_NAMES.fullmatch(after[1])
                  # "Mark Mills paid", unlike the heading "Mark Mills Success"
                  and (names.is_name(_plain(after[1])) or after[1].lower() not in _ordinary_words()
                       or not re.match(r"[ \u00a0][A-Z]", text[after.end(1):]))):
                end = after.end(1)
            elif after and _unusual(words[0], lower) and _unusual(after[1], lower) and after[1].lower() not in _ROLES:
                end = after.end(1)
        if " " in text[start:end].strip():
            while suffix := _SUFFIX_AFTER.match(text, end):
                end = suffix.end()
        if (start, end) != (f.start, f.end):
            yield Match(start, end, "PERSON", 0.8, "completed_name")


def _unusual(word: str, lower: Set[str]) -> bool:
    """Not a word, place or firm that the engine knows, so in the right spot it can be a name."""
    plain = _plain(re.sub(r"['’]s$", "", word))
    low = plain.lower()
    return (len(low) > 2 and not (word.isupper() and len(word) < 5) and low not in lower and low not in _everyday_words() and low not in _NEVER
            and low not in _ROLES and low not in _MORE_OFTEN_A_THING and not _NOT_NAMES.fullmatch(low) and not _MONTH.match(low) and not _is_country(low)
            and not get_cities_db().is_city(plain) and not get_companies_db().is_company(plain) and not is_negative_match(plain, "PERSON"))


# Spots where a capitalised word is a person, whatever the word is
_PERSON_SPOTS = [re.compile(p) for p in (
    rf"\b(?i:ask|tell|remind|thank|thanks to|hi|hello|dear|cousin|brother|sister|son|daughter|wife|husband|friend|colleague|neighbou?r|boss|uncle|aunt|nephew|niece|"
    rf"nurse|coach|roommate|mr\.?|mrs\.?|ms\.?|miss|dr\.?|signed|regards,|best,|sincerely,|truly,|cheers,)[ \n]+(?P<name>{_WORD}(?:[ ]{_WORD})?)(?![\w@]|[-./]\w)",
    rf"\b[Tt]he[ ](?P<name>{_WORD})[ ](?:family|household|children|twins|brothers|sisters|siblings|kids)\b",
    rf"(?<![\w@./\-])(?P<name>{_WORD}(?:[ ]{_WORD})?)['’]s[ ](?:mother|father|mom|mum|dad|parents?|wife|husband|widow|son|daughter|sister|brother|children|kids|teacher|doctor|lawyer|"
    rf"boss|lease|birthday|funeral|passport|diagnosis|illness|condolences|apartment|flat|bedroom)\b",
    rf"(?<![\w@./\-])(?P<name>{_WORD}(?:[ ]{_WORD})?)(?=,? (?:when|if|until|because|and|but|after|before|while|as|who said)?,? ?(?:he|she)\b)",
    rf"(?<![\w@./\-])(?P<name>{_WORD}(?:[ ]{_WORD})?) (?:is allergic|was born|passed away|is pregnant|got married|was diagnosed|has trouble|was hospitali[sz]ed|is sick|was fired|was hired|resigned|"
    rf"called in|sprained|retired|married|gave birth|complained|apologi[sz]ed)\b",
)]
_LISTED = re.compile(rf"^[ \t]*(?P<name>{_WORD}(?:-{_WORD})?, {_WORD}(?: [A-Z]\.?)?)[ \t]*$", re.MULTILINE)
_LINE_OF_TWO = re.compile(rf"^[ \t]*(?P<name>{_WORD}(?: [A-Z]\.)? {_WORD})[ \t]*$", re.MULTILINE)


def names_by_position(text: str) -> Iterator[Match]:
    """Names no list knows, where the words around them allow nothing but a person."""
    lower = _words_in_lower_case(text)

    def words_of(name):
        return [w for w in re.findall(_WORD, name) if len(w) > 1]

    for pattern in _PERSON_SPOTS:
        for m in pattern.finditer(text):
            words = words_of(m["name"])
            # "Ask Dorla. Then": the second word may start something else
            if len(words) == 2 and _unusual(words[0], lower) and not _unusual(words[1], lower):
                yield Match(m.start("name"), m.start("name") + len(words[0]), "PERSON", 0.75, "name_by_position")
            elif words and all(_unusual(w, lower) for w in words):
                yield Match(m.start("name"), m.end("name"), "PERSON", 0.75, "name_by_position")
    listed = [m for m in _LISTED.finditer(text) if any(_unusual(w, lower) for w in words_of(m["name"])) and not any(
        w.lower() in _everyday_words() for w in words_of(m["name"]))]
    if len(listed) > 1:
        for m in listed:
            yield Match(m.start("name"), m.end("name"), "PERSON", 0.75, "name_in_a_list")
    for m in _LINE_OF_TWO.finditer(text):
        if all(_unusual(w, lower) for w in words_of(m["name"])):
            yield Match(m.start("name"), m.end("name"), "PERSON", 0.75, "name_alone")


def numbers_and_usernames(text: str) -> Iterator[Match]:
    for m in _OWN_LINE_NUMBER.finditer(text):
        yield Match(m.start(1), m.end(1), "ID", 0.85, "number_alone")
    for m in _STUDENT_NUMBER.finditer(text):
        yield Match(m.start("value"), m.end("value"), "ID", 0.9, "student_number")
    for m in _LONG_NUMBER.finditer(text):
        yield Match(m.start(), m.end(), "ID", 0.8, "long_number")
    names = get_names_database()
    for m in _CERTAIN_USER.finditer(text):
        group = "a" if m["a"] else "b"
        value = m[group]
        if any(names.is_name(value[i:]) or names.is_name(value[:-i]) for i in range(1, len(value) - 3)):
            yield Match(m.start(group), m.end(group), "USERNAME", 0.9, "labelled_username")
    for m in _LABELLED_USER.finditer(text):
        value = m["value"].rstrip(".")
        # "user interface", "account number": a plain word is a username only if a name is in it
        if value != value.lower() or not (re.search(r"[\d._]", value) or _contains_name(value, names)):
            continue
        yield Match(m.start("value"), m.start("value") + len(value), "USERNAME", 0.9, "labelled_username")


def _contains_name(value: str, names) -> bool:
    """jsmith, smithj, maryjones: made of names, give or take an initial."""
    if value in _ORDINARY:
        return False
    for i in range(1, len(value)):
        a, b = value[:i], value[i:]
        if (len(a) == 1 and len(b) >= 4 and names.is_last_name(b)) or (len(b) == 1 and len(a) >= 4 and names.is_last_name(a)):
            return True
        if len(a) >= 3 and len(b) >= 3 and names.is_name(a) and names.is_name(b):
            return True
    return False


_ORDINARY = {"interface", "account", "details", "manager", "settings", "profile", "number", "information", "experience",
             "support", "service", "services", "password", "guide", "manual", "journey", "stories", "research", "testing"}


def implausible(entity, text: str, lower: Set[str]) -> bool:
    """True for a guess that the document itself speaks against."""
    if (entity.recognition_metadata or {}).get("recognizer_name") in ("StructuredDetector", "LabeledPIIDetector"):
        return False
    value, names = entity.text.strip(), get_names_database()
    if entity.entity_type == "PERSON":
        words = value.split()
        if words and all(_common(w, lower) and not names.is_name(w) for w in words):
            return True
        if _is_country(value):
            return True
        # "Design Thinking", "Launch": ordinary words, none of them a known name
        parts = re.findall(r"[^\W\d_]+", re.sub(r"['’]s?\b", "", value))
        if not parts or _TITLE.search(text[max(0, entity.start - 12):entity.start]) or _TITLE.match(value.split()[0]):
            return False
        return all(len(w) < 3 or w.lower() in _ordinary_words() for w in parts) and not any(
            names.is_name(_plain(w)) for w in parts)
    if entity.entity_type == "USERNAME":
        if re.fullmatch(r"\d+(?:st|nd|rd|th|s|am|pm|km|kg|mg|ml|cm|mm|gb|mb|px)", value, re.IGNORECASE):
            return True
        # "account were", "profile with": a word after a label but without a colon
        if (value.isalpha() and value.islower() and re.search(r"\w $", text[max(0, entity.start - 2):entity.start])
                and not _contains_name(value, names)):
            return True
        if re.fullmatch(r"[^\W\d_]+(?:[.\-][^\W\d_]+)+", value):        # words joined by a dot or a hyphen
            before = text[max(0, entity.start - 25):entity.start].lower()
            if re.search(r"user|login|handle|account|profile|@|assign|\bby[: ]", before) or text[entity.end:entity.end + 1] == "@":
                return False
            if "-" in value and any(len(p) < 3 for p in value.split("-")):        # "post-it"
                return True
            return not any(len(p) > 2 and names.is_name(p.capitalize()) for p in re.split(r"[.\-]", value))
    if entity.entity_type == "MEDICAL":
        return len(value) <= 3 and value.islower()
    return False


def looks_like_full_name(value: str) -> bool:
    """"Linda Garcia", unlike "Account Manager" or "Grace Period"."""
    words, names = value.split(), get_names_database()
    return (2 <= len(words) <= 4 and all(re.fullmatch(rf"{_WORD}|[A-Z]\.?", w) for w in words)
            and any(names.is_name(_plain(w)) for w in words) and not any(w.lower() in _ordinary_words() for w in words))


def lower_case_words(text: str) -> Set[str]:
    return _words_in_lower_case(text)
