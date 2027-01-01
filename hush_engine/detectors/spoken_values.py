"""Birth dates, staff numbers, network addresses and passwords as people write them in a sentence.

Each rule needs the words that say what the value is ("born", "badge", "password") close by.
The value itself may then have a rare shape: "the fourth of March 1982", "4-III-1982",
"[2a02:4d60::9]:8443", "84.12.9[.]10", "correct horse battery".
"""

import re
from typing import Iterator, List

from .free_codes import _BYTE
from .labelled_ids import _PROSE, _RULE_WORDS, _ordinary
from .structured import Match

# --- Birth dates ------------------------------------------------------------------------------

_MONTHS = (r"(?:jan(?:uary|uar|vier|eiro|uari)?|feb(?:ruary|ruar|braio|rero|ruari)?|f[ée]vrier|fevereiro|mar(?:ch|s|zo|[çc]o)?|m[äa]rz|maart|apr(?:il|ile)?|avril|abril|may|mai|maggio|mayo|maio|mei|"
           r"june?|juni|juin|giugno|junio|junho|july?|juli|juillet|luglio|julio|julho|aug(?:ust|ustus)?|ao[ûu]t|agosto|sept?(?:ember|embre|iembre)?|settembre|setembro|"
           r"o[ck]t(?:ober|obre|ubre)?|ottobre|outubro|nov(?:ember|embre|iembre|embro)?|de[cz](?:ember|embre|embro)?|d[ée]cembre|dicembre|diciembre)\b\.?")
_ORDINAL = (r"(?:(?:twenty|thirty)[ \-])?(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|"
            r"nineteenth|twentieth|thirtieth)")
_DAY = rf"(?:(?:3[01]|[12]\d|0?[1-9])(?:st|nd|rd|th|er|[.ºo°])?(?!\d)|{_ORDINAL})"
_UNITS = r"(?:one|two|three|four|five|six|seven|eight|nine)"
_SPELLED_YEAR = (rf"(?:(?:nineteen|twenty)[ \-](?:hundred(?: and)?[ \-])?(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[ \-]{_UNITS})?|oh[ \-]{_UNITS}|ten|eleven|twelve|thirteen|fourteen|"
                 rf"fifteen|sixteen|seventeen|eighteen|nineteen)|two thousand(?:(?: and)? {_UNITS}|(?: and)? (?:ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen))?)")
_FULL_YEAR = rf"(?:(?:18|19|20)\d\d(?!\d)|{_SPELLED_YEAR})"
_YEAR = rf"(?:{_FULL_YEAR}|['’]?\d\d(?![\d:]))"
_OF = r"(?:[ ]?[,\-./][ ]?|[ ](?:of|de|del|di|in)[ ]|[ ])"
_ROMAN = r"(?:XII|XI|IX|IV|VI{0,3}|I{1,3}|X)"
_RARE_DATE = (rf"(?:(?:the[ ])?{_DAY}(?:[ ]day)?{_OF}{_MONTHS}(?:{_OF}{_YEAR})?|{_MONTHS}[ ](?:the[ ])?{_DAY}(?:(?:,[ ]?|[ ]){_YEAR})?|{_YEAR},?[ \-](?:{_MONTHS}[ \-]{_DAY}|{_DAY}[ \-]{_MONTHS})|"
              rf"\d{{1,2}}[ ]?[\-./ ][ ]?(?-i:{_ROMAN})[ ]?[\-./ ][ ]?(?:\d{{4}}|\d\d)(?!\d)|(?:0?[1-9]|[12]\d|3[01])[ ](?:0?[1-9]|[12]\d|3[01])[ ](?:19|20)\d\d(?!\d)|(?:19|20)\d\d[ ][01]?\d[ ][0-3]?\d(?!\d)|"
              rf"\d{{1,2}}(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)(?:\d{{4}}|\d\d)(?!\d)|{_MONTHS}[ ,]{{1,2}}{_FULL_YEAR}|{_SPELLED_YEAR})(?!\w)")
_BIRTH_WORD = r"(?:born|birth(?:day|date)?s?|d\.?o\.?b\.?|geboren|geb\.|geburtsdatum|n[ée]e?|naissance|nacid[oa]|nacimiento|nat[oa]|nascita|nascid[oa]|nascimento|b\.|came into the world)"
_BORN_ON = re.compile(rf"(?<!\w){_BIRTH_WORD}(?!\w)[\"']?(?:[ ]?[:=|(,\-–][ ]?|[ ](?:is|was|on|in|am|le|el|il|em|a|date|falls on|to be)(?!\w)|[ ]{{1,2}}|[\"'*]){{0,5}}(?P<value>{_RARE_DATE})", re.IGNORECASE)


def _birth_dates(text: str) -> Iterator[Match]:
    for m in _BORN_ON.finditer(text):
        yield Match(m.start("value"), m.end("value"), "DATE_TIME", 0.9, "birth_date")


# --- Staff numbers ----------------------------------------------------------------------------

_STAFF_CODE = r"(?=[A-Z0-9./_\- ]*\d)(?:[A-Z]{1,4}[ ]?[\-./_]?\d{3,8}(?:-?[A-Z0-9]{1,3})?|\d{4,8}(?:-?[A-Z]{1,2})?|[A-Z]{2}\d{2}[A-Z]\d{2}|\d{1,3}[\-. ]\d{3,4}|[A-Z]\d{2}-\d{3})"
_STAFF = re.compile(
    rf"\b(?i:badges?|employees?|staff(?: member)?|operator|payroll|personnel|worker|crew(?: member)?|clock(?: card)?|access card|key ?card|officer|guard|shift (?:lead|leader|manager|supervisor)|technician|driver)"
    rf"(?:[ ](?i:id|no|nr|num|number|code|card))?\.?(?:[ ](?i:is|was|reads|read|shows|showed|says))?(?:[ ]?[:#=(][ ]?|[ ])#?(?P<value>{_STAFF_CODE})(?![\w%]|[\-/.,:]\w|[ ](?i:hours|days|weeks|people|staff|employees|euros?|dollars|shares|minutes|km|miles))")
_YEAR_ONLY = re.compile(r"(?:19|20)\d\d")


def _staff(text: str) -> Iterator[Match]:
    for m in _STAFF.finditer(text):
        if not _YEAR_ONLY.fullmatch(m["value"]):
            yield Match(m.start("value"), m.end("value"), "EMPLOYEE_ID", 0.85, "staff_number")


# --- Network addresses ------------------------------------------------------------------------

_V6 = r"(?:(?:[0-9a-fA-F]{1,4}:){2,7}(?::?[0-9a-fA-F]{1,4}){1,6}|(?:[0-9a-fA-F]{1,4}:){1,7}:|::(?:ffff:)?[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4}){0,6})"
_NETWORK = re.compile(
    rf"(?<![\w.:\-])(?:\[{_V6}(?:%\w{{1,15}})?\](?::\d{{2,5}}(?!\d))?|{_V6}(?:%[a-zA-Z]\w{{1,14}}|/\d{{1,3}}(?!\d))|::ffff:{_BYTE}(?:\.{_BYTE}){{3}}(?!\d)|"
    rf"(?P<plain>{_BYTE}\.{_BYTE}\.{_BYTE}\.{_BYTE})(?:%[a-zA-Z]\w{{1,14}}|[ ]port[ ]\d{{2,5}}(?!\d)|(?:/|[ ])255\.(?:255|0)\.\d{{1,3}}\.\d{{1,3}}(?![\d.])|(?:[ ]?,[ ]?{_BYTE}){{1,4}}(?![\w.]))|"
    rf"{_BYTE}(?=[\d.\[\]()]*[\[(])(?:(?:\[\.\]|\(\.\)|\.){_BYTE}){{3}}(?!\d))")


def _networks(text: str) -> Iterator[Match]:
    for m in _NETWORK.finditer(text):
        if ":" in m.group() and "::" not in m.group() and m.group().count(":") < 7 and not m["plain"] and not re.search(r"[a-fA-F]", m.group()):
            continue  # "[14:22:10]"
        if re.match(r"(?:127|0)\.|\[?::1?\]?(?:[:/%]|$)", m.group()) or re.search(r"\b(?i:v|ver|version|release)\.?[ ]?$", text[max(0, m.start() - 12):m.start()]):
            continue
        yield Match(m.start(), m.end(), "IP_ADDRESS", 0.95, "network_address")


# --- Passwords --------------------------------------------------------------------------------

_SECRET = r"(?:pass ?word|passwd|pass ?phrase|pass ?code|pwd)"
_SAID = rf"\b{_SECRET}(?:['’]s|[ ](?:for|to|of|on)(?:[ ][\w'’]+){{1,4}}?)?[ ]?(?:is|was|used to be|were|are both|to|now|=|:|,)(?:[ ](?:now|still|currently|simply|just|set to))?[ ]{{0,2}}[\"'“]?"
# Three to six plain words that end with the sentence, "for now" or a quote mark
_PHRASE = re.compile(rf"{_SAID}(?P<value>[a-z]{{3,12}}(?:[ ][a-z]{{3,12}}){{2,5}}?)(?=[\"'”.,;!)|]|[ ]?\n|$|[ ](?:for now|for the time|btw|by the way|until)\b)", re.IGNORECASE)
_CAPITALS = re.compile(rf"{_SAID}(?P<value>(?-i:[A-Z]{{6,20}}))(?![\w\-])", re.IGNORECASE)
_AS_PASSWORD = re.compile(rf"(?<!\S)[\"'“(]?(?P<value>[^\s\"'“”]{{5,40}})[\"'”)]?[ ]as[ ](?:the|a|my|his|her|their|our|your|its)?[ ]?(?:new |old |default |temporary )?{_SECRET}\b", re.IGNORECASE)
_SIGN_IN = re.compile(r"\b(?:use|enter|type|typed|try|with)[ ][\"'“]?(?P<value>[^\s\"'“”]{6,40})[\"'”]?[ ](?:to|when you)[ ](?:sign|log)[ ]?(?:in|on)\b", re.IGNORECASE)
_TEMPORARY = re.compile(rf"\b{_SECRET},[ ](?P<value>[^\s,\"']{{6,40}}),", re.IGNORECASE)
_NO_PHRASE = re.compile(r"(?:\w+(?:ed|ing|ly|ble|ive)|sent|too|very|now|been|known|kept|lost|wrong|old|new|same|different|safe|secure|short|long|weak|strong|hidden|written|only|open|what|where|who|how|why|which|"
                        r"because|reset|change|set|stored|under|before|after|between|inside|there|here|every|each|some|any|and|the|for|with|not|you|your|his|her|our|their|from|that|this|has|have|had|was|are|were|one)")


def _looks_secret(value: str) -> bool:
    inner = value[1:]
    return bool(re.search(r"\d", value) or re.search(r"[^\w\s.,;:'\-@/]", value) or re.search(r"[a-z][A-Z]", inner)) or (value.isalpha() and len(value) >= 8 and value.lower() not in _ordinary())


def _passwords(text: str) -> Iterator[Match]:
    for m in _PHRASE.finditer(text):
        words = m["value"].lower().split()
        if not any(_NO_PHRASE.fullmatch(w) or w in _PROSE or w in _RULE_WORDS for w in words):
            yield Match(m.start("value"), m.end("value"), "CREDENTIAL", 0.85, "pass_phrase")
    for m in _CAPITALS.finditer(text):
        if m["value"].lower() not in _ordinary():
            yield Match(m.start("value"), m.end("value"), "CREDENTIAL", 0.85, "password_in_capitals")
    for pattern in (_AS_PASSWORD, _SIGN_IN, _TEMPORARY):
        for m in pattern.finditer(text):
            value = m["value"].rstrip(".,;:")
            if _looks_secret(value) and "://" not in value and not re.fullmatch(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+", value):
                yield Match(m.start("value"), m.start("value") + len(value), "CREDENTIAL", 0.85, "password_in_sentence")


_QUOTED_EMAIL = re.compile(r"(?<![\w\"])\"[^\"\s@]{2,64}\"@(?:[\w\-]{1,63}\.){1,4}[A-Za-z]{2,12}(?!\w)")


# Addresses with a mistake or a disguise: "a..b@host.org", "a.b@host,org", "a.b[at]host(dot)org", "a.b arroba host punto org"
_HOST = r"[A-Za-zÀ-ž][\w\-]{1,62}"
_ODD_EMAILS = [
    re.compile(rf"(?<![\w@/:.%+\-])(?=[^\s@%]{{0,60}}[A-Za-z])[\w.+\-/]{{2,64}}(?:@{{1,2}}|%40){_HOST}(?:\.{{1,2}}{_HOST}){{0,4}}(?:,(?:com|org|net|de|nl|fr|es|it|pt|br|ca|uk|eu))?(?![\w@/])", re.ASCII),
    re.compile(rf"(?<![\w@/])[\w.+\-]{{2,64}}[ ]?[\[({{][ ]?(?i:at|arroba|ät|apenstaartje|chiocciola|arobase)[ ]?[\])}}][ ]?{_HOST}(?:[ ]?(?:\.|[\[({{][ ]?(?i:dot|punto|ponto|punt|point|punkt)[ ]?[\])}}])[ ]?{_HOST}){{1,3}}"),
    re.compile(rf"(?<![\w@/])[\w.+\-]{{2,64}}[ ](?i:arroba|apenstaartje|chiocciola|arobase|klammeraffe)[ ]{_HOST}(?:(?:\.|[ ](?i:dot|punto|ponto|punt|point|punkt)[ ]){_HOST}){{1,3}}"),
]


def _odd_emails(text: str) -> Iterator[Match]:
    for m in _ODD_EMAILS[0].finditer(text) if "@" in text or "%40" in text else ():
        name, host = re.split("@+|%40", m.group(), maxsplit=1)
        # "react@latest" and "root@server" are no addresses, "j.bakker@zorgplein" is
        if "." in host or "," in host or (re.search(r"[a-z]\.[a-z]", name) and "/" not in name):
            yield Match(m.start(), m.end(), "EMAIL_ADDRESS", 0.9, "odd_email")
    for pattern in _ODD_EMAILS[1:]:
        for m in pattern.finditer(text):
            yield Match(m.start(), m.end(), "EMAIL_ADDRESS", 0.9, "odd_email")


def _quoted_emails(text: str) -> Iterator[Match]:
    for m in _QUOTED_EMAIL.finditer(text):
        yield Match(m.start(), m.end(), "EMAIL_ADDRESS", 0.95, "quoted_email")


_QUICK = {_birth_dates: re.compile(_BIRTH_WORD, re.IGNORECASE), _passwords: re.compile(r"pass|pwd|(?:sign|log)[ ]?(?:in|on)\b", re.IGNORECASE)}


def find_spoken_values(text: str) -> List[Match]:
    return [m for finder in (_birth_dates, _staff, _networks, _passwords, _quoted_emails, _odd_emails) if finder not in _QUICK or _QUICK[finder].search(text) for m in finder(text)]
