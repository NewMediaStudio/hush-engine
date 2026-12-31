"""Places, names and times that the words or the layout around them give away.

A place: "located in X", "the city of X", "X, Region, Country, 40210", or a
line of its own in an address block. A name: the document has the matching
email address, or says "my last name is X". A date or time found in part: the
weekday before it, and the seconds and time zone after it.
"""

import re
import unicodedata
from typing import Iterable, Iterator, List, Tuple

from hush_engine.data.companies_database import get_companies_db
from hush_engine.data.countries_database import get_countries_database
from hush_engine.data.names_database import get_names_database

from .addresses import _REGION, _UP, _everyday
from .names_addresses import _MONTH, _NOT_NAMES, _ROLES, _TEAM
from .structured import Match

_NAME = rf"[{_UP}][^\W\d_]*(?:['’\-][^\W\d_]+){{0,3}}"
_FULL = rf"{_NAME}(?:[ ](?:(?:de|da|van|von|der|den|del|la|bin|al|el|{_NAME})[ ])?{_NAME})?"

# Never past a full stop: "in South Korea. Offices are"
_WORD = rf"(?:(?:St|Ste|Ft|Mt)\.[ ])?[{_UP}][^\W\d_]*(?:['’\-][^\W\d_]+){{0,3}}"
_PLACE = rf"{_WORD}(?:[ ](?:(?:of|on|upon|de|del|della|la|le|les|los|las|el|al|am|an|der|den|en|do|da|and)[ ]){{0,2}}{_WORD}){{0,4}}"

# --- Places ----------------------------------------------------------------------------

_SPOT = re.compile(rf"\b(?i:located|situated|headquartered|resident|facility|premises|warehouse|branch|main office|head office|propert(?:y|ies)|picked up|delivered|shipped|originating|route)[ ]"
                   rf"(?i:in|at|from|to)[ ](?:(?i:downtown|central|the (?:city|town|state|province|region) of)[ ])?(?P<value>{_PLACE})")
_OF = re.compile(rf"\b(?i:city|town|village|municipality|state|province|region|county)[ ](?i:of)[ ](?P<value>{_PLACE})")
_NO_PLACE = re.compile(r"(?i:the|a|an|this|that|our|your|their|his|her|my|its|union|emergency|affairs|origin|mind|matter|play|art|being|residence|birth|issue|health|war|nature|"
                       r"each|all|any|section|annex|appendix|figure|table|step|phase|building|room|floor|suite|unit|zone|aisle|dock|google|microsoft|github|aws)\b")
_CHAIN = re.compile(rf"(?<![\w@./\-])(?P<parts>{_PLACE}(?:,[ ]{_PLACE}){{0,3}})(?:,?[ ](?P<before>\d{{4,6}}))?,[ ](?P<country>{_PLACE}|U\.S\.A?\.)(?:,?[ ](?P<after>\d{{4,6}}(?:-\d{{4}})?))?(?![\w\-/]|[.,]\d)")
# "Calton, Iowa", "Calton, TX". MD and PA are also what a doctor puts after the name
_STATE = re.compile(rf"(?<![\w@./\-])(?P<town>{_PLACE}),[ ](?P<state>(?!(?:MD|PA|DC)\b){_REGION})(?=[ ]*(?:[,.;:|)\n]|$)|[ ][a-z])")
_TOWN_CODE = re.compile(rf"(?<![\w@./\-])(?P<town>{_PLACE}),[ ](?P<code>\d{{5,6}})(?=[ ]*(?:[,;)|\n]|\.(?:[ \n]|$)|$))")
# "Lipova 12", "1000 Kranjek", "Slovenia", each on a line of its own
_ABROAD = re.compile(rf"^(?P<street>[ \t]*{_PLACE}[ ]\d{{1,4}}[a-zA-Z]?[ \t]*\n)?[ \t]*(?P<line>\d{{4,6}}[ ]{_PLACE}|{_PLACE}[ ,]{{1,2}}\d{{4,6}}),?[ \t]*\n[ \t]*(?P<country>{_PLACE})[ \t]*$", re.MULTILINE)
_CODE_SAID = re.compile(r"\b(?i:post ?codes?|postal codes?|zip ?codes?|zip)\b[^\n.:;|\d]{0,60}?(?:[ ](?i:is|was|of|as)|[:(])[ ]?[\"'(]{0,2}(?P<value>\d{4,7}(?:-\d{4})?|[A-Z]{1,2}\d[A-Z\d]?[ ]?\d[A-Z]{2}|[A-Z]\d[A-Z][ ]?\d[A-Z]\d)(?![\w\-/]|[.,]\d)")
# "Calton", "North Region", "40210", each on a line of its own
_BLOCK = re.compile(rf"^[ \t]*(?P<town>{_PLACE}),?[ \t]*\n(?:[ \t]*(?P<region>{_PLACE}),?[ \t]*\n)?[ \t]*(?P<code>\d{{4,6}}(?:-\d{{4}})?)[ \t]*$", re.MULTILINE)


def _is_country(value: str) -> bool:
    return value.strip(" .") in ("USA", "U.S.A", "U.S", "UK") or get_countries_database().is_country(value.strip(" ."))


def _is_place(value: str) -> bool:
    return not (_NO_PLACE.match(value) or _MONTH.match(value.split()[0]) or _is_country(value) or all(_everyday(w) for w in re.findall(r"[^\W\d_]+", value))
                or get_companies_db().is_company(value))


def places(text: str) -> Iterator[Match]:
    for pattern in (_SPOT, _OF):
        for m in pattern.finditer(text):
            a, b = m.span("value")
            if _is_place(text[a:b]):
                yield Match(a, b, "LOCATION", 0.85, "place_in_context")
    for m in _CHAIN.finditer(text):
        if not _is_country(m["country"]):
            continue
        parts, at = [], m.start("parts")
        for part in m["parts"].split(", "):
            parts.append((at, at + len(part)))
            at += len(part) + 2
        if not m["before"] and not m["after"] and len(parts) < 2 and m["country"].strip(".") not in ("USA", "U.S.A"):
            continue
        # A list of countries is no address: "France, Spain, Italy"
        if any(_is_country(text[a:b]) for a, b in parts[-2:]) and not m["before"] and not m["after"]:
            continue
        for a, b in parts[-2:]:
            if re.fullmatch(_REGION, text[a:b]) or _is_place(text[a:b]):
                yield Match(a, b, "LOCATION", 0.85, "place_before_country")
        for group in ("before", "after"):
            if m[group] and not re.fullmatch(r"(?:19|20)\d\d", m[group]):
                yield Match(*m.span(group), "LOCATION", 0.9, "address_code")
    for m in _STATE.finditer(text):
        if _is_place(m["town"]) and (len(m["state"]) > 2 or m["state"].isupper()):
            yield Match(*m.span("town"), "LOCATION", 0.85, "place_before_state")
            yield Match(*m.span("state"), "LOCATION", 0.85, "place_before_state")
    for m in _TOWN_CODE.finditer(text):
        if re.fullmatch(_REGION, m["town"]) or _is_place(m["town"]):
            yield Match(m.start(), m.end(), "LOCATION", 0.85, "place_and_code")
    for m in _ABROAD.finditer(text):
        if _is_country(m["country"]):
            yield Match(*m.span("line"), "LOCATION", 0.9, "address_block")
            if m["street"]:
                yield Match(m.start("street"), m.end("street") - 1, "LOCATION", 0.9, "address_block")
    for m in _CODE_SAID.finditer(text):
        yield Match(*m.span("value"), "LOCATION", 0.9, "address_code")
    for m in _BLOCK.finditer(text):
        if re.fullmatch(r"(?:19|20)\d\d", m["code"]) or not _is_place(m["town"]):
            continue
        yield Match(*m.span("town"), "LOCATION", 0.85, "address_block")
        yield Match(*m.span("code"), "LOCATION", 0.9, "address_code")
        if m["region"] and _is_place(m["region"]):
            yield Match(*m.span("region"), "LOCATION", 0.85, "address_block")


# --- Names ------------------------------------------------------------------------------

_EMAIL = re.compile(r"(?<![\w.+\-])(?P<user>[A-Za-z][\w.+\-]{1,40})@[A-Za-z0-9][\w\-]*(?:\.[\w\-]+)+")
_CAPITAL = re.compile(rf"(?<![\w@./\-]){_NAME}(?![\w@]|[-./]\w)")
_SAID = re.compile(rf"\b(?i:first|last|given|family|middle|maiden|full)[ ](?i:name)[ ]?(?:(?i:is|was|as|to|of)[ ]|,[ ]|\()[\"'“]?(?P<value>{_FULL})(?![\w])")
_MY_NAME = re.compile(rf"\b(?i:my name is|name['’]?s? name is|patient['’]s name is|client['’]s name is|whose name is|i am called)[ ](?P<value>{_FULL})(?![\w])")
_I_AM = re.compile(rf"\bI,[ ](?P<value>{_FULL}),(?=[ ](?:born|hereby|residing|resident|the|with|am|certify|agree|confirm|acknowledge|declare|authori[sz]e|swear|being|whose|of|being|a|an|have|having)\b)")
_BORN = re.compile(rf"(?<![\w@./\-])(?P<value>{_NAME}[ ]{_FULL}),?[ ](?=(?:was |is |who was )?born (?:on|in)\b|resides (?:at|in)\b|(?:can|may) be (?:reached|contacted)\b|whose (?:email|phone|medical|account|date|user|employee|national)\b)")
_GREETING = re.compile(rf"^[ \t]*(?i:hi|hello|dear|hey|good morning|good afternoon)[ ](?P<value>{_FULL})(?=[ ]?[,!:]?[ \t]*$)", re.MULTILINE)
_SIGNED = re.compile(rf"^[ \t]*(?i:(?:yours )?(?:sincerely|truly|faithfully)|(?:best|kind|warm|with|many)?[ ]?regards|best(?: wishes)?|respectfully|cheers|thank you|thanks|many thanks|signature|sincerely yours)[ ]?[,:][ \t]*"
                     rf"\n(?:[ \t_*]*\n){{0,2}}[ \t*]*(?P<value>{_FULL}(?:[ ][{_UP}]\.)?)[ \t*]*$", re.MULTILINE)
_PRESENTS = re.compile(rf"^[ \t\-*•|]*(?i:presenter|host|speaker|moderator|instructor|trainer|author|complainant|plaintiff|defendant|respondent|witness|inspector(?:['’]s name)?|interviewer|interviewee|attendee|"
                       rf"organi[sz]er|physician|doctor|nurse|recipient|sender|consignee|lessee|lessor|notary|affiant|policyholder)[ ]?\*{{0,2}}[:|]\*{{0,2}}[ \t]*(?P<value>{_FULL})[ \t*|]*$", re.MULTILINE)


def _bare(word: str) -> str:
    """"Núñez-O’Dea" as an address would have it: "nunezodea"."""
    return "".join(c for c in unicodedata.normalize("NFKD", word.lower()) if c.isascii() and c.isalpha())


def _not_a_person(value: str) -> bool:
    words = re.findall(r"[^\W\d_]{2,}", value)
    return (not words or bool(_NOT_NAMES.search(value) or _TEAM.search(value)) or any(w.lower() in _ROLES for w in words) or bool(_MONTH.match(words[0]))
            or all(_everyday(w) and not get_names_database().is_name(w) for w in words))


def from_emails(text: str) -> Iterator[Match]:
    """"Lunara Vossk" is a name if the document also has lunara.vossk@, lvossk@ or lunarav@."""
    users = set()
    for m in _EMAIL.finditer(text):
        user = m["user"].lower()
        if not _TEAM.search(user.replace(".", " ").replace("_", " ")):
            users.add((tuple(p for p in re.split(r"[\W\d_]+", user) if p), "".join(c for c in user if c.isalpha())))
    if not users:
        return
    names, spots = get_names_database(), [m for m in _CAPITAL.finditer(text)]
    known = set()
    for one, two in zip(spots, spots[1:]):
        if text[one.end():two.start()] not in (" ", "\u00a0"):
            continue
        a, b = _bare(one.group()), _bare(two.group())
        if len(a) < 2 or len(b) < 2:
            continue
        if any(glued in (a + b, b + a) or len(b) > 3 and glued == a[0] + b or len(a) > 3 and glued == a + b[0] for _, glued in users):
            yield Match(one.start(), two.end(), "PERSON", 0.9, "name_of_email")
            known.update(w for w in (one.group(), two.group()) if len(w) > 2 and not _everyday(w))
    for m in spots:
        word = _bare(m.group())
        alone = len(word) > 3 and any(word == glued or (len(parts) > 1 and word in parts) for parts, glued in users)
        if m.group() in known or (alone and (names.is_name(m.group()) or not _everyday(m.group()))):
            yield Match(*m.span(), "PERSON", 0.85, "name_of_email")


def names(text: str) -> Iterator[Match]:
    yield from from_emails(text)
    for pattern in (_SAID, _MY_NAME, _I_AM, _BORN, _GREETING, _SIGNED, _PRESENTS):
        for m in pattern.finditer(text):
            if not _not_a_person(m["value"]) and not get_companies_db().is_company(m["value"]):
                yield Match(*m.span("value"), "PERSON", 0.85, "name_in_context")


# --- Dates and times ---------------------------------------------------------------------

_WEEKDAY = re.compile(r"\b(?:Mon|Tue|Tues|Wed|Thu|Thur|Thurs|Fri|Sat|Sun|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\.?,?[ ]$", re.IGNORECASE)
_DAY_OF = re.compile(r"\b\d{1,2}(?:st|nd|rd|th)?[ ]day[ ]of[ ]$", re.IGNORECASE)
_CLOCK = re.compile(r"\d{1,2}:\d\d(?::\d\d)?(?:[ ]?[AaPp]\.?[Mm]\b\.?)?$")
_REST_OF_CLOCK = re.compile(r"(?::\d\d)?(?:[.,]\d{1,6})?(?:[ ]?(?:[AaPp]\.?[Mm]\b\.?|Z\b))?(?:[ ]?(?:UTC|GMT|[ECMP][SD]?T|CES?T|BST|IST|JST|A[EWC][SD]T)\b|[ ]?[+\-]\d\d:?\d\d\b)?(?:[ ]?[+\-]\d{1,2}(?::\d\d)?\b)?")
_COMPACT = re.compile(r"(?:\b(?i:on|dated?|until|by|from|since|of|as of|due|for|before|after)\b[^\w\n]{1,6}|[|][ ]*)(?P<value>(?:19|20)\d\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01]))(?![\w\-/]|[.,]\d)")
_DATE_FIELD = re.compile(r"\b(?i:date|day|birth|dob|service|deadline|expiry)[ *]*[:=|]+[ *\"']*(?P<value>(?:19|20)\d\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01]))(?![\w\-/]|[.,]\d)")


def whole_times(text: str, found: Iterable[Tuple[int, int]]) -> Iterator[Match]:
    """The rest of a date or time found in part."""
    for start, end in found:
        a, b = start, end
        before = text[max(0, start - 16):start]
        if day := (_WEEKDAY.search(before) or _DAY_OF.search(before)):
            a = start - (len(before) - day.start())
        if _CLOCK.search(text[start:end]):
            b = _REST_OF_CLOCK.match(text, end).end()
        if (a, b) != (start, end):
            yield Match(a, b, "DATE_TIME", 0.85, "whole_time")
    for pattern in (_COMPACT, _DATE_FIELD):
        for m in pattern.finditer(text):
            yield Match(*m.span("value"), "DATE_TIME", 0.85, "compact_date")


def find_by_context(text: str, dates: Iterable[Tuple[int, int]]) -> List[Match]:
    return [*places(text), *names(text), *whole_times(text, dates)]
