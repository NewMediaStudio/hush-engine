"""Parts of an address or a name that stand alone: a street, town, region, postcode, first or last name.

In data and forms the parts of an address are split over fields. "44210" alone
says nothing, but under "zip", in a JSON key, an XML tag, a form line, a table
column or an SQL statement it is private. The label says what the value is, and
the value must have a fitting shape, so "state": "active" is left alone. The
same holds for a last name under "surname", in an "assigned to" line or in a
column. In running text a town is found after words such as "born in" and "lives in".
"""

import re
from typing import Dict, Iterator, List, Optional, Tuple

from hush_engine.data.companies_database import get_companies_db
from hush_engine.data.names_database import get_names_database

from .addresses import _CODE, _COUNTRY, _PLACE, _REGION, _UP, _everyday, _with_capitals
from .labelled_ids import _INSERT, _ROW, _cells
from .names_addresses import _MONTH
from .structured import Match

_LABELS = {
    "city": ("city|town|locality|suburb|municipality|village|township|borough|hometown|birthplace|cityname|townname|post town|city name|town name|city or town|town or city|"
             "city town|town city|suburb or town|city suburb|town suburb|city village|twn nm|place of birth|birth place|city of birth|town of birth|city of residence|ville|ciudad|localidad|"
             "stadt|ort|wohnort|plaats|woonplaats|comune|citt[àa]|cidade|miasto|miejscowo[śs][ćc]|stad|by"),
    "code": ("zip|zipcode|zip code|postcode|post code|postalcode|postal code|postal|zip postal code|zip postal|zip or postal code|postal zip code|postcode zip|zip postcode|pst cd|eircode|pincode|plz|postleitzahl|"
             "code postal|c[óo]digo postal|cep|postnummer|postnr|kod pocztowy|zip plus4"),
    "region": "state|province|county|state province|state or province|province state|state code|province code|state region|address region|region|ctry sub dvsn|bundesland|provincia|departamento",
    "street": ("street|street address|street name|street line|streetaddress|streetname|address|addr|address line|address street|addressline|line|strt nm|adr line|house and street|street and number|street number and name|"
               "residence|road|strasse|straße|adresse|calle|domicilio|direcci[óo]n|indirizzo|endere[çc]o|adres|ulica|anschrift|rue|first line of address|first line of the address"),
    "person": ("last name|lastname|surname|family name|familyname|first name|firstname|given name|given names|givenname|forename|forenames|middle name|maiden name|full name|fullname|patient name|"
               "customer name|client name|employee name|contact name|cardholder name|account holder|nachname|vorname|apellidos?|cognome|achternaam|efternamn|nazwisko|nom de famille|pr[ée]nom"),
    "who": ("owner|assignee|assigned to|reviewer|approver|approved by|requested by|requester|requestor|reviewed by|created by|updated by|changed by|modified by|signed by|signed|prepared by|checked by|"
            "submitted by|reported by|entered by|handled by|issued by|received by|caller|patient|tenant|applicant|claimant|cardholder|supervisor"),
}
_KINDS = {kind: re.compile(rf"(?:.* )?(?:{words})", re.IGNORECASE) for kind, words in _LABELS.items()}
_VOCABULARY = "|".join(sorted((w.replace(" ", r"[ _/\-]+") for words in _LABELS.values() for w in words.split("|") if w not in ("line", "by", "ort", "rue", "road", "stad", "region")), key=len, reverse=True))
_OTHER_ADDRESS = re.compile(r"\b(?:ip|i p|ipv\d|email|e mail|mail|mac|web|memory|wallet|url|eth|btc|bitcoin|bus|base|start|end|return value|network|server|host|hardware|register|source|destination|"
                            r"remote|local|bind|listen|contract|command|time|in|on|off|under|per|solid|steady|current|order|payment|account|application|machine|job|task|sync|session)$", re.IGNORECASE)
_NO_VALUE = re.compile(r"(?i:(?:n/?a|none|null|nil|undefined|unknown|required|optional|string|str|text|varchar|char|int|integer|number|bool\w*|true|false|yes|no|other|any|all|select|enter|choose|please|"
                       r"your|same|see|not|the|this|that|name|type|value|example|invalid|missing|pending|active|inactive|open|closed|new(?!\ )|self|empty|default|tbd|redacted|is|and|or|field|city|state|"
                       r"street|zip|postcode|address|country)\b(?!['’]|(?-i:[ ][A-Z])))|[$%{<\[(*#=]|0x|https?:|www\.")
_NOT_A_TOWN = re.compile(r"(?i:(?:the|a|an|my|his|her|their|our|your|this|that|these|it|god|heaven|hell|spring|summer|autumn|winter|fear|peace|"
                         r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b)")
_CODE_VALUE = re.compile(rf"(?:{_CODE}|\d{{4,6}})", re.IGNORECASE)
_REGION_VALUE = re.compile(rf"(?:{_REGION}|[A-Z]{{2,3}}-[A-Z]{{2}})", re.IGNORECASE)
_TOWN = r"(?:[^\W\d_]|['’])[^\d\n\"<>|{}=;:_@]{1,48}"


_NAME_VALUE = re.compile(r"[^\W\d_][^\W\d_'’.\-]*(?:[ '’\-.]{1,2}[^\W\d_][^\W\d_'’\-]*){0,4}\.?")


def _is_person(words: List[str]) -> bool:
    """"Berg" and "Keohane", but not "Billing" or "Support Team"."""
    names = get_names_database()
    return not any(_everyday(w) for w in words) or (len(words) == 1 and _everyday(words[0]) and names.is_last_name(words[0]) and not _OFFICE.fullmatch(words[0]))


_OFFICE = re.compile(r"(?i:billing|support|sales|legal|finance|marketing|admin|system|service|office|team|bank|board|yes|no|open|closed|late|early|day|night|hall|field|page|price|page|low|high|green|"
                     r"english|french|german|west|east|north|south|major|minor|may|june|summer|winter|union|power|post|link|case|best|good|bill|check|key)")


def kind_of(key: str) -> Optional[str]:
    """What a field called `key` holds: "homeCity", "billing.zip", "Zip/Postal Code", "ADDRESS_LINE_1"."""
    key = re.sub(r"\([^)]*\)", " ", key.strip())
    words = re.findall(r"[^\W\d_]?[^\W\d_A-Z]+|[A-Z]+(?![a-z])", key)
    if not words or len(words) > 7:
        return None
    joined = " ".join(words).lower()
    for kind, pattern in _KINDS.items():
        if pattern.fullmatch(joined):
            if kind == "street":
                label = re.search(rf"(?:^| )(?:{_LABELS['street']})$", joined)
                ahead = joined[:label.start()] if label else ""
                if joined == "line":
                    return "street" if re.search(r"line_?\d$", key, re.IGNORECASE) else None
                if _OTHER_ADDRESS.search(ahead) or joined == "road" or (joined.endswith("line") and "address" not in joined and "street" not in joined and "addr" not in joined):
                    return None
            elif kind == "region" and _OTHER_ADDRESS.search(joined.rpartition(" ")[0]):
                return None
            return kind
    glued = re.fullmatch(r"(?:address|home|work|shipping|ship|billing|bill|mailing|mail|customer|delivery)(\w{3,})", joined)
    return kind_of(glued[1]) if glued else None       # "HOMECITY", "addresslocality"


def _fits(kind: str, value: str, beside: bool) -> bool:
    """`beside`: other fields of an address stand near this one."""
    if not 2 <= len(value) <= 110 or _NO_VALUE.match(value) or (kind in ("person", "who") and kind_of(value)):
        return False
    if kind in ("person", "who"):
        words = re.findall(r"[^\W\d_]{2,}", value)
        if not words or not _NAME_VALUE.fullmatch(value) or not (value[0].isupper() or (kind == "person" and beside)):
            return False
        return kind == "person" or (all(w[0].isupper() for w in words if len(w) > 3) and _is_person(words))
    if kind == "code":
        return bool(_CODE_VALUE.fullmatch(value)) and (any(c.isalpha() for c in value) or len(value) > 4 or beside)
    if kind == "region":
        if _REGION_VALUE.fullmatch(value) and (len(value) > 2 or value.isupper() and value not in ("OK", "IN", "ON", "OR")):
            return True         # "State: Iowa", unlike "state: active"
        if value.istitle() and re.fullmatch(_TOWN, value) and len(value) > 3 and len(value.split()) <= 3 and not re.search("(?:ed|ing|able|ive)$", value) and not any(_everyday(w) for w in re.findall(r"[^\W\d_]+", value)):
            return True         # "State: Upper Dornia"
        return beside and bool(_REGION_VALUE.fullmatch(value) or (value.istitle() and re.fullmatch(_TOWN, value) and len(value.split()) <= 3 and len(value) > 3))
    if kind == "city":
        capital = value[0].isupper() or value[0] in "'’"
        return bool(re.fullmatch(_TOWN, value)) and len(value.split()) <= 6 and (capital or beside) and not re.search(r"(?<!\b[SsFfMm]t)[.!?,] [a-z]|\.$|\w\(", value)
    digit, words = any(c.isdigit() for c in value), re.findall(r"[^\W\d_]{2,}", value)
    if not words or re.search(r"[@{}\\]|://|\d{1,3}\.\d{1,3}\.\d", value):
        return False
    if digit:
        return bool(re.search(r"(?:^|[ ,#])\d", value) or re.search(r"\d$", value)) and (beside or value[0].isdigit() or value[0].isupper()) and len(words) <= 14
    return beside and value[0].isupper() and len(words) >= 2 and sum(w[0].isupper() for w in words) * 2 > len(words)


# --- Label beside value ------------------------------------------------------------------------

_KEY = r"[^\W\d_][\w.\-/]{0,40}"
_QUOTED = re.compile(rf"([\"'])(?P<key>{_KEY}(?: [\w/]+){{0,4}})\1[ \t]*(?::|=>?)[ \t]*(?:(?P<q>[\"'])(?P<value>(?:(?!(?P=q))[^\n\\]|\\.){{1,120}})(?P=q)|(?P<bare>\d{{4,6}}(?:[ ][A-Z]{{2}})?)(?![\w.]))")
_TAG = re.compile(r"<(?P<key>[A-Za-z][\w:.\-]{1,40})(?:[ ][^<>\n]{0,200})?>[ \t]*(?P<value>[^<>\n]{2,120}?)[ \t]*</(?P=key)>")
_MARKED = re.compile(r"<\w+[^<>\n]*?\b(?:class|itemprop|property|id|name|data-\w+)=([\"'])(?P<key>[A-Za-z][\w:\- ]{1,40})\1[^<>\n]*>[ \t]*(?P<value>[^<>\n]{2,120}?)[ \t]*</")
_LINE = re.compile(rf"^[ \t\-*•>\"'|]*(?P<key>{_KEY}(?:[ ][\w/()\-]+){{0,6}})[ \t]*\*{{0,2}}(?::|=)\*{{0,2}}[ \t]*(?P<q>[\"']?)(?P<value>[^\n]{{2,120}}?)(?P=q)[ \t]*[,;]?[ \t]*$", re.MULTILINE)
_INLINE = re.compile(rf"(?<![\w@])(?P<key>(?:[A-Za-z]+[ _\-.]){{0,2}}(?i:{_VOCABULARY}))[ ]?[:=][ ]?[\"']?(?P<value>[^\n\"'|;:=]{{2,90}}?)[\"']?(?=[ ]{{2,}}|[|;\n&\"']|,[ ]+(?:[A-Za-z]+[ _\-]?){{1,3}}[:=]|[ ]+[\w.\-]+=|[ ]+(?i:{_VOCABULARY}|country|phone|name|e-?mail)[ ]?:|[,.]?[ ]*$|\.[ ])", re.MULTILINE)
_QUERY = re.compile(r"[?&](?P<key>[A-Za-z][\w.\-]{1,30})=(?P<value>[^&\s\"'<>#]{2,90})")
_WIDE = re.compile(rf"^[ ]*(?P<key>{_KEY}(?:[ ][\w/()\-]+){{0,6}}?)[ ]?(?:\t+[ ]*|[ ]{{2,}})(?P<value>[^\t\n]{{2,120}}?)[ \t]*$", re.MULTILINE)
# A table of two columns, label and value: "| **Destination City** | Calton |"
_TWO_CELLS = re.compile(rf"^[ \t]*\|[ \t*]*(?P<key>{_KEY}(?:[ ][\w/()\-]+){{0,6}}?)[ \t]*:?\*{{0,2}}:?[ \t]*\|[ \t]*(?P<value>[^|\n]{{2,120}}?)[ \t]*\|?[ \t]*$", re.MULTILINE)
_ABOVE = re.compile(rf"^[ \t*#]*(?P<key>{_KEY}(?:[ ][\w/()\-]+){{0,6}})[ ]?[:*]{{0,3}}[ \t]*\n[ \t]*(?P<value>[^\n]{{2,120}}?)[ \t]*$", re.MULTILINE)
_ANSWERED = re.compile(rf"(?<!\w)(?P<key>(?i:{_VOCABULARY}))\b[^\n?.]{{0,30}}[?.][ \t]*\n(?:[ \t]*\[?[\w .:\-]{{0,30}}?(?:[:>\]][ ]*))?(?:(?i:it['’]?s|it is|that['’]?s|yes|sure|ok|the|my \w+ is|is|,)[ ,]+){{0,3}}(?P<value>[^\n]{{2,90}}?)[.!]?[ \t]*$", re.MULTILINE)
_SPOKEN = re.compile(rf"\b(?i:zip(?:[ -]?code)?|post(?:al)?[ -]?code)[ ]?(?:(?i:is|was|of|for \w+ is|now)[ ]|[:#][ ]?)?[ ]?(?P<value>{_CODE})")
_QUICK = re.compile("(?i)" + "|".join("city town local suburb munic villag borough birth zip post pst eirc pinc plz code county state provin region street addr name owner assign review approv request ed.by signed caller patient tenant applic claimant holder supervis apellid cognome strt residen stra adres calle domic direc indir endere ulica anschr rue ville ciudad ort plaats comune citt cidade miast line cep wohn".split()))

_Field = Tuple[int, int, str]


# "12 Fox Lane, and the bell is broken", "12 Fox Lane (rear entrance)": the note is not part of the value
_NOTE = re.compile(r"[\"\t]|[ ]+\(|[,.;]?[ ]+(?i:and|since|but|with|which|where|until|please|because|next to|opposite|behind|phone|tel|fax|mobile|cell|e-?mail|attn)\b")
_SENTENCE = re.compile(r"[,.;]?[ ]+[a-z]{3,}[ ][a-z]{2,}\b")


def _trimmed(text: str, start: int, end: int) -> int:
    cuts = [m.start() for p in (_NOTE, _SENTENCE) if (p is _NOTE or not text[start:end].islower()) and (m := p.search(text, start + 2, end))]
    return min([end, *cuts])


def _fields(text: str) -> Iterator[_Field]:
    for pattern in (_QUOTED, _TAG, _MARKED, _LINE, _INLINE, _QUERY, _TWO_CELLS, _ABOVE, _ANSWERED):
        for m in pattern.finditer(text):
            kind = kind_of(m["key"].rpartition(":")[2] if pattern is _TAG else m["key"])
            if not kind:
                continue
            start, end = m.span("bare" if pattern is _QUOTED and m["bare"] else "value")
            yield start, _trimmed(text, start, end), kind


def _kept(text: str, fields: List[_Field]) -> Iterator[Match]:
    """An address is spread over neighbouring fields: each kind of part supports the others."""
    places = sorted(set(fields))
    good = {f: _fits(f[2], _plain(text[f[0]:f[1]]), False) for f in places}
    for i, f in enumerate(places):
        near = places[max(0, i - 6):i + 7]
        beside = any(g[2] != f[2] and abs(g[0] - f[0]) < 400 and (good[g] or _fits(g[2], _plain(text[g[0]:g[1]]), True)) for g in near)
        if good[f] or (beside and _fits(f[2], _plain(text[f[0]:f[1]]), True)):
            yield Match(f[0], f[1], "PERSON" if f[2] in ("person", "who") else "LOCATION", 0.9, f"field_{f[2]}")


def _plain(value: str) -> str:
    return value.replace("+", " ").replace("%20", " ") if " " not in value else value


# --- Towns in running text -----------------------------------------------------------------------

_HOME = re.compile(r"\b(?i:born(?: and raised)?|raised|grew up|grow up|brought up|liv(?:e|es|ed|ing)(?: alone| together)?|resid(?:e|es|ed|ing)|residents?|based|settled|hometown|native|relocat(?:e|ed|ing)|mov(?:e|ed|ing)(?: back)?|"
                   r"apartment|flat|house|home|customers?|clients?|office|warehouse|factory|on (?:its|their|his|her|the) way|flights?|flying|flew|trip|travel(?:l?ing|l?ed|s)?)[ ](?i:in|from|to|of|near|outside)[ ](?:(?i:downtown|central|north|south|east|west|nearby)[ ])?(?P<value>" + _PLACE + ")")
_WITH_REGION = re.compile(rf"\b(?:in|from|to|near|at|of|outside|for|around|via)[ ](?P<value>{_PLACE},[ ](?:{_REGION}|{_COUNTRY}))(?![\w])")


def _towns(text: str) -> Iterator[Match]:
    letters = [c for c in text if c.isalpha()]
    small = sum(c.islower() for c in letters)
    if len(letters) > 20 and not 0.2 * len(letters) < small < len(letters):
        # All capitals or none: give them back to the words that no dictionary knows
        text = _with_capitals("".join(c.lower() if len(c.lower()) == 1 else c for c in text))
    for pattern in (_HOME, _WITH_REGION):
        for m in pattern.finditer(text):
            value = m["value"]
            if _NOT_A_TOWN.match(value) or _MONTH.match(value) or _NO_VALUE.match(value) and not re.match("New ", value):
                continue
            yield Match(*m.span("value"), "LOCATION", 0.85, "town")


# --- People in chats, records and logs --------------------------------------------------------------

_ONE = rf"[{_UP}][^\W\d_]*(?:['’\-][^\W\d_]+){{0,3}}"
_SURNAME = rf"(?:(?:[Vv]an(?: de[nr]?)?|[Vv]on|[Dd][ei]|[Dd]el|[Dd]ella|[Ll]a|[Ee]l|[Aa]l|[Bb]in|[Dd]os)[ ])?{_ONE}"
_ROLE = r"(?:agent|customer|support|bot|user|system|operator|caller|client|advisor|assistant|rep|representative|admin|host|visitor|member|dispatcher|nurse|doctor)"
_CLOCK = r"\[?\d{1,2}[:.]\d\d(?:[:.]\d\d)?(?:[ ]?[AaPp][Mm])?\]?"
_CHAT = re.compile(rf"^[ \t]*(?:{_CLOCK}|(?i:{_ROLE})[ ]?\d?[ ]?[:>])", re.MULTILINE)
_SPEAKER = re.compile(rf"^[ \t]*(?P<clock>{_CLOCK}[ \t\-]*)?<?(?P<value>{_SURNAME}(?:[ ]{_ONE})?)[ ]?[:>][ ]", re.MULTILINE)
_DONE_BY = re.compile(rf"\b(?i:approved|reviewed|signed|changed|checked|updated|requested|entered|prepared|submitted|reported|edited|modified|handled|verified|authori[sz]ed|assigned|logged|cancell?ed|"
                      rf"confirmed|closed|opened|moved|completed|recorded|noted|witnessed)(?:[ ][\w\-]+){{0,3}}?[ ](?i:by)[ ](?P<value>{_SURNAME}(?:[ ]{_ONE})?)(?![\w])(?![ ][{_UP}&])")
_TITLED_CAPITALS = re.compile(rf"(?:(?<!\w)(?P<sure>MR|MRS|MS|MISS|DR(?= (?:VAN|DE|DI|VON) ))|(?<!\w)(?:DR|PROF|CAPTAIN|JUDGE|OFFICER|DETECTIVE))\.?[ ](?P<value>(?:(?:VAN|DE|DI|VON|DEN|DER)[ ])*[{_UP}]{{2,}}(?:['’\-][{_UP}]+)*)(?!\w)")
_LOGIN = re.compile(r"(?:\b(?i:user(?:_?name|_?id)?|login|logname|uid|username)[\"']?[ ]?[=:][ ]?[\"']?|\b(?i:session (?:opened|closed|started|ended|expired) for(?: user)?|logged in as|log-?in (?:for|by|from user)|"
                    r"(?:password|publickey|auth\w*) (?:accepted )?for(?: user)?|failed for(?: user)?)[ ])(?P<value>[a-z]{4,24})(?![\w.@/\-(])")
_NO_LOGIN = re.compile(r"(?:root|admin\w*|system\w*|guest|nobody|daemon|service|support|backup|test\w*|default|anonymous|postgres|mysql|nginx|apache|redis|jenkins|docker|git|ubuntu|"
                       r"none|null|true|false|unknown|public|user\w*|login|string|name|email|password|varchar|text)$")


def _people(text: str) -> Iterator[Match]:
    chat = len(_CHAT.findall(text))
    if chat:
        for m in _SPEAKER.finditer(text):
            words = re.findall(r"[^\W\d_]{2,}", m["value"])
            if (m["clock"] or chat) and words and not re.fullmatch(_ROLE, m["value"], re.IGNORECASE) and _is_person(words) and not _NO_VALUE.match(m["value"]):
                yield Match(*m.span("value"), "PERSON", 0.85, "speaker")
    for m in _DONE_BY.finditer(text):
        words = re.findall(r"[^\W\d_]{2,}", m["value"])
        # "signed by Congress in May": a name no list knows must end the phrase
        known = any(get_names_database().is_name(w) for w in words) or re.match(r"[ \t]*(?:[,.;)\n]|$)", text[m.end():])
        if known and _is_person(words) and not _MONTH.match(m["value"]) and not get_companies_db().is_company(m["value"]):
            yield Match(*m.span("value"), "PERSON", 0.85, "done_by")
    for m in _TITLED_CAPITALS.finditer(text):
        if m["sure"] or not _everyday(m["value"]) or get_names_database().is_last_name(m["value"].capitalize()):
            yield Match(*m.span("value"), "PERSON", 0.85, "titled")
    for m in _LOGIN.finditer(text):
        if not _NO_LOGIN.match(m["value"]) and not _everyday(m["value"]):
            yield Match(*m.span("value"), "USERNAME", 0.9, "login")


def find_place_parts(text: str) -> List[Match]:
    found = [*_towns(text), *_people(text)]
    if _QUICK.search(text):
        found += _kept(text, list(_fields(text)))
        found += [Match(*m.span("value"), "LOCATION", 0.9, "address_code") for m in _SPOKEN.finditer(text) if not re.fullmatch(r"(?:19|20)\d\d|0+|\d{1,3}", m["value"])]
        found += _sql(text)
    return found


# --- Tables and SQL ----------------------------------------------------------------------------------

def _row(text: str, heading: Dict[int, str], cells: List[Tuple[int, int]]) -> Iterator[Match]:
    yield from _kept(text, [(*cells[i], kind) for i, kind in heading.items() if i < len(cells) and cells[i][1] > cells[i][0]])


def _sql(text: str) -> Iterator[Match]:
    for insert in _INSERT.finditer(text):
        kinds = {i: k for i, n in enumerate(insert["names"].split(",")) if (k := kind_of(n.strip(" `\"[]\n\t")))}
        at = insert.end()
        while kinds and (row := _ROW.match(text, at)):
            base, cells = row.start("row"), []
            for cell in re.finditer(r"(?:^|,)\s*(?:'(?P<q>(?:[^']|'')*)'|(?P<v>[^,']*))", row["row"]):
                a, b = cell.span("q" if cell["q"] is not None else "v")
                cells.append((base + a, base + b))
            yield from _row(text, kinds, cells)
            at = row.end()


# What the left column of a form says: "Date of Birth", "Prescribed Medications", "Signature:"
_FORM_WORD = re.compile(r"(?i:date|time|birth|e-?mail|phone|number|no|id|identifier|address|status|signatures?|diagnosis|information|details|type|title|department|position|age|gender|sex|notes?|"
                        r"nationality|occupation|contact|password|username|city|state|country|code|reason|description|amount|total|price|quantity|name|relationship|method|dates?)")


def _of_labels(values: List[str]) -> bool:
    """Is this a column of labels? Then the row above is a row like the others, and no heading: "| First Name | Ines |"."""
    filled = [v.strip(" *_\t\"") for v in values if re.search(r"[^\W\d_]", v)]
    labels = sum(v.endswith(":") or bool(kind_of(v)) or any(_FORM_WORD.fullmatch(w) for w in (v.split()[0], v.split()[-1])) for v in filled)
    return labels > 0 and labels * 4 >= len(filled)


def find_place_columns(text: str) -> List[Match]:
    """Address columns of a table. Needs the text with its tabs and rows of spaces."""
    if not _QUICK.search(text):
        return []
    found, heading, delimiter, width, at = [], {}, "", 0, 0
    lines = text.split("\n")
    for number, line in enumerate(lines):
        if heading and width == len(_cells(line, delimiter)):
            cells = [(at + a, at + b) for a, b in _cells(line, delimiter)]
            found += _row(text, heading, cells)
        elif not (heading and re.fullmatch(r"[\s|:\-+=]+", line)):
            heading = {}
            for d in ("|", "\t", ";", ",", "  "):
                if d in line.strip() and len(line) < 2000:
                    cells = _cells(line, d)
                    kinds = {i: k for i, (a, b) in enumerate(cells) if 2 < b - a <= 40 and (k := kind_of(line[a:b]))}
                    if kinds and sum(b > a for a, b in cells) > 1 and not any(re.search(r"\d\d", line[a:b]) for a, b in cells):
                        heading, delimiter, width = kinds, d, len(cells)
                        first = next(i for i, (a, b) in enumerate(cells) if b > a)
                        if first in kinds:
                            below = []
                            for other in lines[number + 1:number + 30]:
                                if len(c := _cells(other, d)) != width:
                                    break
                                below.append(other[slice(*c[first])])
                            if _of_labels(below):
                                heading = {}
                    break
        at += len(line) + 1
    found += _kept(text, [(*m.span("value"), k) for m in _WIDE.finditer(text) if (k := kind_of(m["key"]))])
    return found
