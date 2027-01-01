"""What the other rules and the word model leave readable, found last and only where nothing is hidden yet.

Three kinds:
- a find that stops short: "ftp" before a web address, the second half of a coordinate, "(51)" before a phone number;
- an exact shape that no rule knew: a folder on a server, a month and year, a password with a mark in the middle;
- a word that only its place in the sentence gives away: "prepared by rpop", "under the laws of Karnataka".
"""

import re
from typing import FrozenSet, Iterator, List, Tuple

from .structured import Match

_I = re.IGNORECASE
_MARK = r"[\"'*`_ \t]{0,20}"

_STATES = ("Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|"
           "Mississippi|Missouri|Montana|Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode Island|South Carolina|South Dakota|"
           "Tennessee|Texas|Utah|Vermont|Virginia|Washington|West Virginia|Wisconsin|Wyoming")
_COUNTRIES = ("USA|U\\.S\\.A\\.|United States|United Kingdom|UK|Canada|Mexico|Brazil|Argentina|Chile|Colombia|Peru|Ecuador|Panama|Germany|France|Spain|Portugal|Italy|Austria|Switzerland|Belgium|Netherlands|Luxembourg|"
              "Denmark|Norway|Sweden|Finland|Iceland|Ireland|Poland|Czech Republic|Slovakia|Hungary|Romania|Bulgaria|Greece|Turkey|Ukraine|Russia|Serbia|Croatia|Slovenia|Albania|Georgia|Armenia|Azerbaijan|Kazakhstan|"
              "Uzbekistan|Mongolia|China|Japan|South Korea|Taiwan|Vietnam|Thailand|Cambodia|Laos|Malaysia|Singapore|Indonesia|Philippines|India|Pakistan|Bangladesh|Nepal|Sri Lanka|Afghanistan|Iran|Iraq|Syria|"
              "Lebanon|Israel|Jordan|Saudi Arabia|Yemen|Oman|Qatar|Kuwait|Bahrain|Egypt|Libya|Tunisia|Algeria|Morocco|Sudan|Ethiopia|Kenya|Uganda|Tanzania|Nigeria|Ghana|Senegal|Cameroon|Angola|Zambia|Zimbabwe|"
              "South Africa|Australia|New Zealand")
_PROPER = r"[A-ZÀ-Þ][a-zà-ÿ'’\-]{2,25}(?: [A-ZÀ-Þ][a-zà-ÿ'’\-]{2,25}){0,2}"

# --- exact shapes: (pattern, type, name). The value is the group "v" or the whole match ---------------------------------------
_SHAPES: List[Tuple[re.Pattern, str, str]] = [(re.compile(p, f), t, n) for p, f, t, n in (
    (r"\b(?:s?ftps?|ssh|smb|mailto|ldaps?|wss?|jdbc:[a-z]+|mongodb(?:\+srv)?|postgres(?:ql)?|mysql|redis):(?://)?[^\s<>\"'|)\]]{0,400}[^\s<>\"'|)\].,;:*]", _I, "URL", "other_scheme"),
    (r"(?<![\w.+\-])[\w.+\-]{1,64}@[\w\-]{1,64}(?:\.[\w\-]{1,64}){0,6}\.[A-Za-z]{2,20}", 0, "EMAIL_ADDRESS", "whole_email"),
    (r"(?<![\d.])-?(?:[0-8]?\d|90)\.\d{3,}[ \t]+-?(?:1[0-7]\d|180|\d?\d)\.\d{3,}(?![\d.])", 0, "COORDINATES", "two_numbers"),
    (r"(?<![\w:])(?:[0-9a-z]{1,4}:){5,9}[0-9a-z]{1,4}(?![\w:])", 0, "IP_ADDRESS", "long_address"),
    (r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?:/\d{1,2}|:\d{2,5})(?![\d.]*\d)", 0, "IP_ADDRESS", "mask_or_port"),
    # A mark in the middle of a word that has nothing to do with the web
    (r"(?<![\w#@$/.&;])(?=\S{0,40}[a-z])(?=\S{0,40}[A-Z])(?=\S{0,40}\d)[A-Za-z0-9]{1,40}[#$!%^*@][A-Za-z0-9#$!%^*@]{3,60}(?![\w./])", 0, "CREDENTIAL", "mark_in_the_middle"),
    (r"(?<![\w#@$/.&;])[A-Z][a-z]{2,20}(?:[A-Z][a-z]{1,20}){0,3}#(?:[A-Z][a-z]{1,20}){1,3}(?![\w./])", 0, "CREDENTIAL", "two_words_and_a_mark"),
    (r"(?<![\w.\-])\w{0,30}(?:session|token|csrf|xsrf|guard|auth|sid)\w{0,30}=[\w.%+/\-]{6,2000}", _I, "CREDENTIAL", "key_and_value"),
    (r"\bcvv\w*[\"']?\s*[:=>]\s*[\"']?(?P<v>\d{3,4})\b", _I, "CREDIT_CARD", "cvv"),
    (r"\bcard (?:number )?ending (?:in|with)[ :]*[*x]*(?P<v>\d{3,4})\b", _I, "CREDIT_CARD", "end_of_card"),
    (r"(?<!\w)p\.i\.n\.?" + _MARK + r"[:=]?" + _MARK + r"(?P<v>\d{4,8})\b", _I, "CREDENTIAL", "pin"),
    (r"\bswift(?:[ /\-]*bic)?(?: code)?\b[^\n.]{0,60}?\b(?P<v>(?=[A-Z]*\d)(?-i:[A-Z]{6}[A-Z0-9]{2,6}))\b(?![a-z])", _I, "BANK_NUMBER", "swift"),
    (r"\bpass(?:word|phrase)\b(?: (?:is|was|set to)|,)?" + _MARK + r"[:,]?" + _MARK + r"(?P<v>(?=\S{0,60}[\d#$!%^&@])[A-Za-z0-9][\w#$!%^&*@\-+()]{5,60}[\w#$!%^&*@)])", _I, "CREDENTIAL", "password_beside"),
    (r"\bpass(?:word|phrase)\b(?: for [\w ]{3,40}| to [\w ]{3,40})?(?: is| was|,|:)?" + _MARK + r"(?<![a-zA-Z])(?P<v>(?-i:[a-z]{6,20}))(?=[\s.,;*\"')]|$)", _I, "CREDENTIAL", "password_word"),
    # Phone numbers in groups nobody expects, after words that lead to a number
    (r"(?:\b(?:reach(?:ed)?|contact(?:ed)?|call(?:ed|ing)?|phone[ds]?|telephone|tel|mobile|cell|fax|dial|ring|text)\b\.?:?(?: (?!\d)[\w&.'’\-]{1,25}){0,5}? ?)(?P<v>(?:\+ ?|\()?\d[\d()]{0,5}(?:[ .\-/)(]{1,2}\d{2,6}){1,5})(?![\w\-])", _I,
     "PHONE_NUMBER", "number_to_call"),
    (r"(?<!\d)(?:0?[1-9]|1[0-2])/(?:19|20)\d\d(?![\d/])", 0, "DATE_TIME", "month_and_year"),
    (r"(?<![\d:])(?:0?\d|1[0-2])(?::[0-5]\d| ?(?=[ap]\.?m))(?:[0-5]\d)? ?[ap]\.?m\b\.?", _I, "DATE_TIME", "time_of_day"),
    (r"(?<![\d:])\d\d?:[0-5]\d(?= ?[\-–] ?\d\d?:[0-5]\d(?![\d:]))|(?<=\d [\-–] )\d\d?:[0-5]\d(?![\d:])", 0, "DATE_TIME", "from_to"),
    (r"\b(?:Spring|Summer|Fall|Autumn|Winter) (?:19|20)\d\d\b", 0, "DATE_TIME", "season_and_year"),
    (r"\b(?:zip(?: ?code)?|post(?:al )?code)s?\b" + _MARK + r"(?:is|of|,|:)?" + _MARK + r"(?P<v>\d{4,7})\b", _I, "LOCATION", "postcode"),
    (r"(?<![\w$€£.,\-])(?P<v>\d{5})(?:\*\*)? (?:is the )?(?:zip|post(?:al )?code)", _I, "LOCATION", "postcode"),
    (rf"(?:, [A-Z]{{2}}, USA? *\|) *(?P<v>\d{{5}}) *\|", 0, "LOCATION", "postcode"),
    # --- places, by the words before or after them
    (rf"\b(?i:laws?|state|government|province|territory|commonwealth|republic|people|superior court|supreme court) of (?:the (?:state|province|republic|commonwealth) of )?(?P<v>(?:{_STATES}|{_COUNTRIES}))\b", 0, "LOCATION", "law_of"),
    (rf"\b(?:under|by|with|in) the laws? of (?:the )?(?:(?:[Ss]tate|[Pp]rovince|[Rr]egion) of )?(?P<v>{_PROPER})", 0, "LOCATION", "law_of"),
    (rf"\bthe (?P<v>{_PROPER}) (?:region|province|district|oblast|prefecture|state)\b", 0, "LOCATION", "region"),
    (rf"(?<![\w,] )(?<!\w)(?P<v>{_PROPER})(?:\*\*)?, (?:{_COUNTRIES})\b", 0, "LOCATION", "town_and_country"),
    (rf"\b(?:located|based|situated|lives?|living|resid(?:es|ing)|grew up|born|facility|offices?|branch|stationed) (?:in|near) (?P<v>{_PROPER})(?! (?:and|or) [a-z])", 0, "LOCATION", "located_in"),
    (r"\b(?:first|given) name(?: on [\w ]{3,20})? is (?P<v>[A-Z][a-z]+)\b", 0, "PERSON", "name_is"),
    (r"\b(?:last|family|sur) ?name(?: on [\w ]{3,20})? is (?P<v>[A-Z][a-z]+)\b", 0, "PERSON", "name_is"),
    (rf"\b(?:TikTok|Instagram|Twitter|Telegram|Snapchat|Discord|Facebook|Twitch|Reddit|YouTube|Threads|WhatsApp|Skype)(?: (?:handle|user(?:name)?|account|name|profile|id))(?: is|:)? (?P<v>[a-z][\w.\-]{{4,}})", 0, "USERNAME", "social_name"),
    (r"\b(?:(?:knows?|known) (?:him|her|them|me)? ?(?:better )?as|answer(?:s|ing) to (?:the name (?:of )?)?|(?:he|she|I|they)(?: is|'s|'m| am| are) just) [\"“']?(?P<v>[A-Z][a-z]{2,})(?=[\"”'.,;!?])", 0, "PERSON", "goes_by"),
    (r"\b[Pp]assport\b[^\n]{0,30}?(?<![\w\-])(?P<v>(?:P<[A-Z]{3}[A-Z0-9<]{6,}|\d{2,3} \d{3,4} \d{2,4}))(?!\w)", 0, "PASSPORT", "passport"),
    (r"\b(?:pass|secret |code ?)word\b(?: for [\w ]{3,40}| to [\w ]{3,40})?(?: is| was|:) ?[\"“']?(?P<v>[a-z]{6,20}|[A-Z][a-z]{3,20})(?=[\"”'.,;]|\s*$|\n)", 0, "CREDENTIAL", "password_word"),
    (r"\b(?:user(?:name)?|log ?in) (?:is )?\S{3,30} and (?:the )?password (?P<v>[A-Za-z]{4,20})\b", _I, "CREDENTIAL", "password_word"),
    (r"\bgoes by (?:the (?:name|nickname) )?(?:of )?[\"“']?(?P<v>[A-Z][a-z]+)\b", 0, "PERSON", "goes_by"),
)]

# --- a user name without a label ---------------------------------------------------------------------------------------------
# "prepared by rpop", "Hi a.melikyan", "including b.mccall", "Director: jbroomall"
_PERSON_SLOT = re.compile(
    r"(?:\b(?:by|contact|including|between|and|with|from|user|users?,? (?:such as|like)|I am|I'm|[Hh]i|[Hh]ello|[Dd]ear|[Tt]hanks|[Ww]elcome|[Ff]ollow|[Ii]nvestigator|[Dd]irector|[Aa]uditor|[Ii]nspector(?: Name)?|[Pp]arty|[Aa]uthor|[Aa]ssigned to|"
    r"[Cc]reated by|[Oo]wner|[Nn]ame|[Nn]ame associated with the attempt (?:was|is)|[Rr]eviewer|[Pp]repared [Bb]y|to us at)[*\"]{0,2}[,:]?[* \"]{1,4}|(?:^|\n)[*]{0,2})(?P<v>[a-z]{1,30}(?:[._][a-z]{2,30}){0,3}\d{0,4})(?=[\s,.:;*\"')]|$)")
_TWO_NAMES = re.compile(r"(?<![\w@./#\-])(?P<a>[A-Z][a-z]{2,20})(?P<b>[A-Z][a-z]{2,20})(?:_[A-Za-z]{1,20})?(?![\w@/]|\.\w)")
_ABOUT_PEOPLE = re.compile(r"(?:\b(?:by|contact|including|employees?|users?|to|on|Involved|Name|Setting|setting|Description|characters?):?[* ]{1,4}|\d, |\. |(?:^|\n)[* ]*)$")
_CALLED_USER = re.compile(r"\b(?:the |including |by |for |Hi |Hello |Dear )(?:user(?: ?name)?|member|admin|account)?[ ,:]{0,2}(?P<v>[a-z]{5,}\d{0,4})(?=[\s,.:;*)]|$)")
_LABELLED = re.compile(r"(?:\b(?:user(?: ?name)?|login(?: name)?|user id|student id|director|investigator|auditor|inspector name|reviewer|prepared (?:by|for)|responsible party|author)[*\"]{0,2} *[:|][*|\" \n]{1,24}|\buser ?name )"
                       r"(?P<v>(?-i:[a-z]{4,}(?:\.[a-z]{2,})?\d{0,4}|[A-Z][a-z]{5,}(?=\n)))(?=[\s,.:;*|)]|$)", _I)
_ENDING = re.compile(r"(?:ed|ing|s|ly|al|ion|ment|ity|or|er)$")
_EMAIL_NAME = re.compile(r"(?<![\w.\-])([\w.\-]{1,64})@")


def _user_names(text: str) -> Iterator[Match]:
    from .name_evidence import _ordinary_words, get_names_database, work_words
    names, found = get_names_database(), set()
    known: FrozenSet[str] = _ordinary_words() | work_words()
    mail = {w.lower() for m in _EMAIL_NAME.finditer(text) for w in re.split(r"[._\-]", m[1])}
    people = {w.lower() for w in re.findall(r"\b[A-Z][a-z]{2,}\b", text)} | mail
    for m in _PERSON_SLOT.finditer(text):
        value = re.sub(r"\d+$", "", m["v"])
        parts = re.split(r"[._]", value)
        if len(value) < 4 or any(p in known for p in parts if len(p) > 2):
            continue
        # A name of this document is in it ("rpop" beside "Roxana Pop"), or "b.mccall"
        if any(len(p) > 2 and p not in known and (p in mail or names.is_name(p.capitalize())) and (value.endswith(p) or value.startswith(p)) for p in people if p != value) or any(p not in known and len(p) > 3 and p in (value[1:], value[2:], value[:-1]) for p in people) or len(parts) > 1 and (len(parts[0]) < 3 or names.is_name(parts[-1].capitalize())):
            found.add(m["v"])
    for m in _LABELLED.finditer(text):
        if re.sub(r"[\d.]", "", m["v"]).lower() not in known and not _ENDING.search(m["v"]) and (m["v"][0].islower() or "ser" in m.group()[:5]):
            found.add(m["v"])
    for m in _CALLED_USER.finditer(text):
        if re.search(r"(?:user(?: ?name)?|member|admin|account|Hi|Hello|Dear)[ ,:]{0,2}$", text[m.start():m.start("v")]) and re.sub(r"\d", "", m["v"]) not in known and not _ENDING.search(m["v"]):
            found.add(m["v"])
    for m in _TWO_NAMES.finditer(text):
        a, b = m["a"].lower(), m["b"].lower()
        if a not in known and b not in known and len(a) > 3 and len(b) > 3 and _ABOUT_PEOPLE.search(text[max(0, m.start() - 25):m.start()]):
            found.add(m.group())
        elif a not in known and b not in known and (names.is_first_name(m["a"]) and names.is_name(m["b"]) or a in people or b in people):
            found.add(m.group())
    for value in found:
        for m in re.finditer(rf"(?<![\w@]){re.escape(value)}(?!\w|@|\.\w)", text):
            yield Match(m.start(), m.end(), "USERNAME", 0.8, "name_as_user")


# --- finds that stop short ---------------------------------------------------------------------------------------------------
_LONGER = (
    ({"PHONE_NUMBER"}, re.compile(r"(?<![\w(])(?:\+ ?)?\(?\d{1,4}\)?(?:[ .\-]\d{1,4}){0,2}[ .\-]?$"), re.compile(r"^[ .\-]\d{3,4}(?![\w\-])")),
    ({"CREDIT_CARD"}, None, re.compile(r"^(?:[ \-]\d{4}){1,5}(?!\w)")),
    ({"ADDRESS", "LOCATION"}, None, re.compile(r"^(?: (?:#|Apt\.? |Unit )?\d{1,5}[A-Z]?| [A-Z]\d{1,4})(?=[,.;\n|]|$)")),
)


def _rest(text: str, seen) -> Iterator[Match]:
    for start, end, kind in seen:
        for kinds, before, after in _LONGER:
            if kind not in kinds:
                continue
            if before and (m := before.search(text[max(0, start - 14):start])) and sum(c.isdigit() for c in text[start:end]) < 11:
                yield Match(start - len(m.group()), start, kind, 0.8, "rest_of_number")
            if after and (m := after.match(text[end:end + 30])) and text[start:end].strip() and not (kind == "PHONE_NUMBER" and sum(c.isdigit() for c in text[start:end]) > 9):
                yield Match(end, end + len(m.group()), kind, 0.8, "rest_of_number")
        if kind == "CREDENTIAL" and end - start > 5:       # "V(b*M4a": the find began after the first mark
            a, b = start, end
            while a and re.match(r"[\w#$%^&*@()+!\-]", text[a - 1]) and start - a < 12:
                a -= 1
            while b < len(text) and re.match(r"[\w#$%^&*@()+!\-]", text[b]) and b - end < 12:
                b += 1
            if (a, b) != (start, end) and re.search(r"\d", text[a:b]) and re.search(r"[#$%^&@+!(]", text[a:b]) and start - a < 12 and b - end < 12:
                yield Match(a, b, kind, 0.8, "whole_secret")


_NO_PLACE = re.compile(r"(?i)^(?:commonwealth|republic|(?:north|south|latin|central) america|asia|africa|europe|(?:middle|north|south|far)[ \-]?(?:east|west)?(?:ern)?|eastern|western|the|this|our|your|each|any|force|company|department|section|article|contract|nature|god|supply|land|parties)\b")


def gaps(text: str, seen: List[Tuple[int, int, str]]) -> List[Match]:
    """Matches for letters that no find in `seen` (start, end, type) covers."""
    hidden = bytearray(len(text))
    for a, b, _ in seen:
        hidden[a:b] = b"\1" * (b - a)
    out = []
    found = [Match(*(m.span("v") if "v" in p.groupindex else m.span()), t, 0.8, n) for p, t, n in _SHAPES for m in p.finditer(text)]
    for m in [*found, *_user_names(text), *_rest(text, seen)]:
        value = text[m.start:m.end]
        if all(hidden[i] for i in range(m.start, m.end) if text[i].isalnum()) or not value.strip():
            continue
        if m.kind in ("law_of", "region", "located_in", "town_and_country"):
            from .tidy_finds import _all_known
            if _NO_PLACE.match(value) or not re.fullmatch(_STATES + "|" + _COUNTRIES, value) and _all_known(value):
                continue
        if m.kind == "password_word":
            from .name_evidence import _ordinary_words, work_words
            if value.lower() in _ordinary_words() or value.lower() in work_words() or _ENDING.search(value):
                continue
        if m.kind == "number_to_call" and not 7 <= sum(c.isdigit() for c in value) <= 15:
            continue
        if m.kind == "long_address" and (sum(c.isdigit() for c in value) < 4 or re.fullmatch(r"(?:\d\d?:)+\d\d?", value)):
            continue
        out.append(m)
    return out
