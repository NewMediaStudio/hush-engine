"""Parts of an address that stand alone: a street, town, region or postcode.

In data and forms the parts of an address are split over fields. "44210" alone
says nothing, but under "zip", in a JSON key, an XML tag, a form line, a table
column or an SQL statement it is private. The label says what the value is, and
the value must have a fitting shape, so "state": "active" is left alone. In
running text a town is found after words such as "born in" and "lives in".
"""

import re
from typing import Dict, Iterator, List, Optional, Tuple

from .addresses import _CODE, _COUNTRY, _PLACE, _REGION, _with_capitals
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
    if not 2 <= len(value) <= 110 or _NO_VALUE.match(value):
        return False
    if kind == "code":
        return bool(_CODE_VALUE.fullmatch(value)) and (any(c.isalpha() for c in value) or len(value) > 4 or beside)
    if kind == "region":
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
_ABOVE = re.compile(rf"^[ \t]*(?P<key>{_KEY}(?:[ ][\w/()\-]+){{0,6}})[ ]?[:*]?[ \t]*\n[ \t]*(?P<value>[^\n]{{2,120}}?)[ \t]*$", re.MULTILINE)
_ANSWERED = re.compile(rf"(?<!\w)(?P<key>(?i:{_VOCABULARY}))\b[^\n?.]{{0,30}}[?.][ \t]*\n(?:[ \t]*\[?[\w .:\-]{{0,30}}?(?:[:>\]][ ]*))?(?:(?i:it['’]?s|it is|that['’]?s|yes|sure|ok|the|my \w+ is|is|,)[ ,]+){{0,3}}(?P<value>[^\n]{{2,90}}?)[.!]?[ \t]*$", re.MULTILINE)
_SPOKEN = re.compile(rf"\b(?i:zip(?:[ -]?code)?|post(?:al)?[ -]?code)[ ]?(?:(?i:is|was|of|for \w+ is|now)[ ]|[:#][ ]?)?[ ]?(?P<value>{_CODE})")
_QUICK = re.compile("(?i)" + "|".join("city town local suburb munic villag borough birth zip post pst eirc pinc plz code county state provin region street addr strt residen stra adres calle domic direc indir endere ulica anschr rue ville ciudad ort plaats comune citt cidade miast line cep wohn".split()))

_Field = Tuple[int, int, str]


# "12 Fox Lane, and the bell is broken", "12 Fox Lane (rear entrance)": the note is not part of the value
_NOTE = re.compile(r"[\"\t]|[ ]+\(|[,.;]?[ ]+(?i:and|since|but|with|which|where|until|please|because|next to|opposite|behind|phone|tel|fax|mobile|cell|e-?mail|attn)\b")
_SENTENCE = re.compile(r"[,.;]?[ ]+[a-z]{3,}[ ][a-z]{2,}\b")


def _trimmed(text: str, start: int, end: int) -> int:
    cuts = [m.start() for p in (_NOTE, _SENTENCE) if (p is _NOTE or not text[start:end].islower()) and (m := p.search(text, start + 2, end))]
    return min([end, *cuts])


def _fields(text: str) -> Iterator[_Field]:
    for pattern in (_QUOTED, _TAG, _MARKED, _LINE, _INLINE, _QUERY, _ABOVE, _ANSWERED):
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
            yield Match(f[0], f[1], "LOCATION", 0.9, f"address_{f[2]}")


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


def find_place_parts(text: str) -> List[Match]:
    found = list(_towns(text))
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


def find_place_columns(text: str) -> List[Match]:
    """Address columns of a table. Needs the text with its tabs and rows of spaces."""
    if not _QUICK.search(text):
        return []
    found, heading, delimiter, width, at = [], {}, "", 0, 0
    for line in text.split("\n"):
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
                    break
        at += len(line) + 1
    found += _kept(text, [(*m.span("value"), k) for m in _WIDE.finditer(text) if (k := kind_of(m["key"]))])
    return found
