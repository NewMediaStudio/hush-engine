"""Numbers, codes and secrets that are private because of the label beside them.

"Customer ID", "customer_id=", "customerId": the label is found in any spelling, then the
value next to it is taken as a whole, so that no segment stays readable. Labels and values
can stand in a sentence, a form, JSON, a log, code, SQL or the columns of a table.
"""

import ipaddress
import re
from typing import Iterator, List, NamedTuple, Optional, Tuple

from .structured import Match

# --- Labels ---------------------------------------------------------------------------
# One space stands for a space, a hyphen, an underscore or nothing: "customer id", customer_id, customerId

_NOUN = r"(?:(?:ref(?:erence)? )?(?:id|identifier|number|num|nbr|no\.?|nr\.?|#|code)|ref(?:erence)?)"
_LICENCE = r"licen[cs]e"
_LABELS = [
    # kind, entity type, label, whether the value needs a clear code shape
    ("secret", "CREDENTIAL",
     r"(?:(?:api|access|secret|auth|authentication|authorization|bearer|refresh|client|webhook|signing|private|encryption|shared|app|"
     r"login|temporary|temp|admin|root|user|account|db|database|wi ?fi|security|service|personal access|session|new|old|current|default) ){1,3}"
     r"(?:key|token|secret|password|passwd|pwd|passphrase|passcode)|password|passwd|pwd|passphrase|passcode|token|secret|bearer", False),
    ("national", "NATIONAL_ID",
     rf"ssn(?: ?/? ?i?tin)?(?: {_NOUN})?|social security(?: {_NOUN})?|(?:national insurance|ni) {_NOUN}|nino|"
     rf"(?:national|personal|citizen|tax)(?: identity| identification| id)?(?: card)? {_NOUN}|identity card(?: {_NOUN})?|identity {_NOUN}|"
     r"cpf|dni|nie|bsn|personnummer|codice fiscale", False),
    ("plate", "VEHICLE",
     rf"(?:{_LICENCE}|number|registration|vehicle|car) plate(?: {_NOUN})?|plate(?: {_NOUN})?|tag {_NOUN}|"
     rf"(?:vehicle|car) (?:registration|reg|tag)(?: {_NOUN})?|vrm", True),
    ("device", "ID",
     rf"(?:(?:device|implant|product|hardware|equipment|unit) )?serial(?: {_NOUN})?|s/n|"
     rf"(?:device|hardware|handset|equipment|implant|sim|advertising|cookie|android|vendor|machine|terminal|sensor|pacemaker|installation) {_NOUN}|"
     rf"(?:imei|imsi|iccid|meid|udid|idfa|gaid|uuid|guid|mac address|vin)(?: {_NOUN})?", False),
    ("licence", "ID",
     rf"(?:certificate|cert|certification|(?:(?:driver'?s?|driving|medical|professional|nursing|pilot|state|business) )?{_LICENCE}|permit|credential|"
     rf"accreditation|registration|enrol?lment|bar|npi|dea) {_NOUN}", False),
    ("licence", "ID", rf"(?:(?:driver'?s?|driving|medical|professional|nursing|pilot|state|business) )?{_LICENCE}|certificate|permit", True),
    ("person", "ID",
     r"(?:customer|cust\.?|client|shopper|buyer|patron|purchaser|subscriber|member|membership|employee|emp\.?|staff|personnel|worker|payroll|badge|contractor|"
     r"(?:account|policy|card) ?holder|account|acct\.?|(?:(?:health|insurance|medical|dental) )?(?:policy|plan|insurance|group|coverage|scheme)(?: (?:policy|plan|member|beneficiary|group|card))?|"
     r"health card|insured|beneficiary|medicare|medicaid|patient|student|pupil|applicant|candidate|participant|subject|user|profile|person|"
     rf"resident|tenant|guest|visitor|passenger|travell?er|donor|voter|loyalty|rewards|frequent flyer|contact) {_NOUN}", False),
    ("card", "CREDIT_CARD",
     rf"(?:(?:credit|debit|payment|bank|prepaid|corporate) )?card(?: {_NOUN})?|visa(?: card)?|master ?card|amex|american express|cc(?: {_NOUN})?", True),
    ("unique", "ID",
     r"(?:unique|record|reference|ref|tracking|confirmation|booking|reservation|transaction|session|case|claim|file|application|"
     rf"ticket|dossier|matter|payment|receipt) {_NOUN}|unique (?:record )?(?:id|identifier)|reference|ref\.?|identifier|id", True),
]


def _any_spelling(label: str) -> str:
    return re.sub(r" \??", lambda m: r"[ \u00a0_\-]*" if m.group() == " ?" else r"[ \u00a0_\-]?", label)


_GROUPS = [(kind, entity_type, strict) for kind, entity_type, _, strict in _LABELS]
_LABEL = re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(f"(?P<g{i}>{_any_spelling(label)})" for i, (_, _, label, _) in enumerate(_LABELS))
                    + r")(?:(?<=#)|(?![A-Za-z0-9]))", re.IGNORECASE)
# "product ID", "part reference": things, not people
_THING_BEFORE = re.compile(
    r"\b(?:product|part|item|model|order|invoice|build|commit|app|process|thread|template|project|lot|batch|sku|image|layer|page|post|article|"
    r"event|trace|span|request|resource|object|node|cluster|class|element|section|chapter|figure|table|room|flight|route|store|warehouse|asset|"
    r"bug|issue|catalog(?:ue)?|drawing|schema|branch|version|job|task|run|test|key|column|row|field|type)[ _\-]?$", re.IGNORECASE)

# --- From the label to the value --------------------------------------------------------

_QUOTE = "\"'`“”‘’"
_VERB = r"(?:is|was|as|are|reads?|reading|shows?|equals|being)"
_STRAIGHT = re.compile(
    rf"\.?[{_QUOTE}\])*>]{{0,4}}[ \t\u00a0]*(?:\([^()\n]{{1,25}}\))?[ \t\u00a0]*"
    rf"(?P<sign>(?:(?:=>|:=|==?|[:|#–—\-]|\b{_VERB}\b(?:[ ]*:)?)[ \t\u00a0]*){{0,3}})(?P<line>\r?\n[ \t]*)?(?P<open>[{_QUOTE}(\[*<]{{0,3}})", re.IGNORECASE)
# "on file is", ", which is", "you have for me is"
_WORDS = re.compile(rf",?(?:[ ]+[a-z][a-z'’]*){{0,6}}?[ ]+{_VERB}[ ]*:?[ ]+(?P<open>[{_QUOTE}(]{{0,2}})", re.IGNORECASE)
# "... your member ID?" and the answer on the next line, after the speaker's name
_ANSWER = re.compile(rf"[^\n?]{{0,40}}\?[^\n]{{0,20}}\n+(?:[^\n:]{{0,30}}:[ \t]*)?(?:[A-Za-z][a-z'’]*[,.]?[ ]+){{0,6}}?(?P<open>[{_QUOTE}]?)(?=[^\s]*\d)")
_BEFORE = re.compile(r"(?:[ ]+(?:is|was|as)[ ]+(?:the|my|your|his|her|their|our|a|an)[ ]+(?:\w+[ ]+)?|[ ]+\((?:the |my |your |his |her |their )?)$")

# --- Values -------------------------------------------------------------------------------

_TOKEN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9]|[-./_#:+*&~]{1,2}(?=[A-Za-z0-9]))*")
_MORE = re.compile(r"[ \u00a0]([A-Z0-9](?:[A-Z0-9]|[-./](?=[A-Z0-9]))*)(?![\w@%])")
_LEAD = re.compile(r"[A-Z]{1,5}(?=[ \u00a0](?=[A-Z]{0,3}\d)[A-Z0-9])")
_NOT_LEAD = {"NO", "ID", "IS", "THE", "AND", "OR", "FOR", "TO", "IN", "ON", "OF", "AT", "BY", "DOB", "SSN", "SIN", "MRN", "TEL", "FAX", "IP", "EXP", "CVV",
             "PIN", "USA", "UK", "US", "AM", "PM", "DATE", "NAME", "PHONE", "CELL", "EMAIL", "TYPE", "WAS", "HAS", "NOT", "FROM", "WITH", "ZIP", "AGE", "SEX",
             "DOS", "DOD", "TIN", "EIN", "NPI", "DEA", "ALL", "NEW", "USD", "CAD", "EUR", "GBP", "PAGE", "ROOM", "UNIT", "IBAN", "VISA", "CARD", "REF"}
_UNIT_AFTER = re.compile(r"\s?(?:%|(?:percent|days?|weeks?|months?|years?|hours?|minutes?|seconds?|times|units?|items|pages|people|seats|ms|kb|mb|gb|cm|mm|kg|points?|"
                         r"characters?|digits?|copies|cases|participants|members|customers|employees|users)\b)", re.IGNORECASE)
# Years, dates, times, amounts, versions, "3rd", "12-month", "covid-19", int32
_NOT_A_CODE = re.compile(
    r"(?:19|20)\d\d(?:[-/](?:19|20)?\d\d)?|\d{1,2}[-/.]\d{1,2}[-/.](?:19|20)\d\d|(?:19|20)\d\d[-/.]\d{1,2}[-/.]\d{1,2}(?:T[\d:.]+Z?)?|"
    r"\d{1,2}[-/]\d{1,2}[-/]\d\d|\d{1,2}:\d\d(?::\d\d)?(?:am|pm)?|\d{1,6}\.\d{1,2}|(?-i:\d+(?:st|nd|rd|th|x|k|m|s|ms|px|am|pm|d|h|gb|mb|kb))|"
    r"v\d{1,3}(?:\.\d+)*|\d{1,3}(?:\.\d{1,3}){2}|u?int\d+|float\d+|varchar\d*|utf-?\d+|base\d\d|sha-?\d+|md5|oauth2?|"
    r"(?-i:[a-z]+-\d{1,2}|\d+-[a-z]+(?:-[a-z]+)*)|x+", re.IGNORECASE)


def _groups(text: str, start: int, at: int) -> int:
    """The end of a value written in groups: "482 113 992", "AB 1234 CD"."""
    if sum(c.isalnum() for c in text[start:at]) > 7:
        return at
    for _ in range(6):
        m = _MORE.match(text, at)
        if not m or sum(c.isalnum() for c in m[1]) > 7 or _UNIT_AFTER.match(text, m.end()) or (_NOT_A_CODE.fullmatch(m[1]) and not m[1].isdigit()):
            break
        if m[1].isalpha() and (len(m[1]) > 3 or m[1] in _NOT_LEAD or re.match(r"[ \t]*[:=#]|[ ][A-Z]{2}|[ ][a-z]+[ ]?[:=]", text[m.end():m.end() + 14])):
            break
        at = m.end()
    return at


def code_at(text: str, at: int, strict: bool = False) -> Optional[Tuple[int, int]]:
    """The whole number or code that starts here, or None if it does not look like one."""
    first = at
    if text[at:at + 1] == "#":
        at += 1
    lead = _LEAD.match(text, at)
    if lead and lead.group() not in _NOT_LEAD:
        end = _groups(text, at, lead.end())
        return (first, end) if sum(c.isdigit() for c in text[at:end]) >= 2 else None
    m = _TOKEN.match(text, at)
    if not m or (at and text[at - 1] in "$€£@") or text[m.end():m.end() + 1] in ("@", "(", "%"):
        return None
    value = m.group()
    letters, digits = sum(c.isalpha() for c in value), sum(c.isdigit() for c in value)
    end = _groups(text, at, m.end()) if value == value.upper() else m.end()
    if _NOT_A_CODE.fullmatch(value) and end == m.end():
        return None
    size = sum(c.isalnum() for c in text[at:end])
    if not digits or size < (5 if strict else 3) or (letters and value == value.lower() and (size < 5 or digits < 2)):
        return None
    if (digits <= 3 and re.match(r",\d{3}(?!\d)", text[m.end():m.end() + 5])) or (value.isdigit() and end == m.end() and _UNIT_AFTER.match(text, end)):
        return None
    return first, end


_CARD_VALUE = re.compile(r"\d(?:[ \u00a0\-]?\d){11,18}(?![\w\-])")


def _plate_at(text: str, at: int) -> Optional[Tuple[int, int]]:
    found = code_at(text, at)
    if found:
        value = re.sub(r"[^A-Za-z0-9]", "", text[slice(*found)])
        if 4 <= len(value) <= 9 and (any(c.isalpha() for c in value) or len(value) >= 5):
            return found
    return None


# --- Secrets ----------------------------------------------------------------------------------

_PLACEHOLDER = re.compile(
    r"[$%]?\{|\$\(|\$[A-Z_]+$|<|%\(|\[|(?:os|process|self|this|config|settings|env|environ|args|options|request|req|user|data|params|secrets)[.\[]|"
    r"(?:await|new|get|return|function|lambda|none|null|nil|undefined|true|false|str|string|text|varchar.*|bytes|char|number|optional|required|"
    r"missing|invalid|incorrect|expired|wrong|reset|changed|hidden|redacted|n/a|yes|no|empty|unset|unknown|protected|encrypted|hashed|here|below|above|attached|"
    r"set|not|must|should|will|has|and|or|to|for|in|field|input|type|auth|authentication|management|manager|policy|based|expires?|valid)$|"
    r"[*•.xX_\-]+$|[A-Za-z_][\w.]*\(|your\b|example\b", re.IGNORECASE)


def _secret_at(text: str, at: int, opened: str, sign: str) -> Optional[Tuple[int, int]]:
    quote = opened[-1:] if opened and opened[-1] in _QUOTE else ""
    if quote:
        closing = {"“": "”", "‘": "’"}.get(quote, quote)
        end = text.find(closing, at, at + 400)
        if end <= at or "\n" in text[at:end]:
            return None
    else:
        at -= len(opened) - len(opened.rstrip("([*<"))  # part of the password after all
        m = re.compile(r"\S{4,400}").match(text, at)
        if not m:
            return None
        end = m.end()
        cut = re.search(r"</|&\w+=|[,;](?=[\"'])|\\n", m.group())
        if cut:
            end = at + cut.start()
        while end > at and text[end - 1] in ".,;:\"'>`" + ("" if "(" in text[at:end] else ")") + ("" if "[" in text[at:end] else "]"):
            end -= 1
    value = text[at:end]
    if len(value) < 4 or _PLACEHOLDER.match(value):
        return None
    digit, letter = any(c.isdigit() for c in value), any(c.isalpha() for c in value)
    inner = value.strip("!?.,()[]*")
    mark = bool(re.search(r"[^\w\s.,'’()\-/]", value[:-1]) or re.search(r"[a-z][A-Z]", value))
    assigned = bool(re.search(r"[:=]", sign))
    if quote and assigned:
        return (at, end) if " " not in value or digit or mark or len(value.split()) >= 4 else None
    if " " in value:
        return None
    if digit and (letter or mark or len(value) >= 6) and not _NOT_A_CODE.fullmatch(inner):
        return at, end
    if not assigned:
        return (at, end) if sign.strip() and mark and len(value) >= 6 else None
    # A plain word is a password only as all that is assigned
    alone = not text[end:end + 60].split("\n")[0].strip(" \t\r\"'.,;")
    return (at, end) if mark or (alone and len(value) >= 6 and inner.isalpha()) else None


# --- Putting label and value together -------------------------------------------------------------

def _value_at(kind: str, strict: bool, text: str, at: int, opened: str, sign: str) -> Optional[Tuple[int, int]]:
    if kind == "secret":
        return _secret_at(text, at, opened, sign)
    if kind == "card":
        m = _CARD_VALUE.match(text, at)
        return m.span() if m else None
    if kind == "plate":
        return _plate_at(text, at)
    return code_at(text, at, strict)


class _Label(NamedTuple):
    start: int
    end: int
    kind: str
    entity_type: str
    strict: bool


def _labels(text: str) -> Iterator[_Label]:
    for m in _LABEL.finditer(text):
        kind, entity_type, strict = _GROUPS[int(m.lastgroup[1:])]
        if kind in ("unique", "licence") and _THING_BEFORE.search(text[max(0, m.start() - 16):m.start()]):
            continue
        yield _Label(m.start(), m.end(), kind, entity_type, strict)


def _beside_labels(text: str) -> Iterator[Match]:
    for label in _labels(text):
        found = None
        m = _STRAIGHT.match(text, label.end)
        if m:
            found = _value_at(label.kind, label.strict, text, m.end(), m["open"], m["sign"])
        for link in (_WORDS, _ANSWER):
            if not found and (m := link.match(text, label.end)):
                found = _value_at(label.kind, label.strict, text, m.end(), m["open"], "is")
        if found:
            yield Match(*found, label.entity_type, 0.98, f"labelled_{label.kind}")
        # "48213-AB is my customer number", "48213-AB (customer number)"
        before_at = max(0, label.start - 40)
        b = _BEFORE.search(text[before_at:label.start])
        if b:
            value_end = before_at + b.start()
            start = max(text.rfind("\n", 0, value_end) + 1, value_end - 60)
            for p in list(re.finditer(r"[^\s\"'“”`(),;]+", text[start:value_end]))[-6:]:
                got = _value_at(label.kind, label.strict, text, start + p.start(), "", "is")
                if got and got[1] <= value_end and not text[got[1]:value_end].strip("\"'”`.)!?"):
                    yield Match(*got, label.entity_type, 0.95, f"labelled_{label.kind}")
                    break


# --- Tables and SQL: the label heads a column --------------------------------------------------------

_CELL = {d: re.compile(rf'[ ]*"(?:[^"\n]|"")*"[ ]*(?={re.escape(d)}|$)|[^{re.escape(d)}]*') for d in ",;\t|"}


def _cells(line: str, delimiter: str) -> List[Tuple[int, int]]:
    out, at = [], 0
    while True:
        end = _CELL[delimiter].match(line, at).end()
        a, b = at, end
        while a < b and line[a] in " \"'`*":
            a += 1
        while b > a and line[b - 1] in " \"'`*\r":
            b -= 1
        out.append((a, b))
        if end >= len(line):
            return out
        at = end + 1


def _whole_label(cell: str) -> Optional[_Label]:
    cell = cell.strip(" :")
    # The last words count: "primary customer id"
    m = next((x for x in _LABEL.finditer(cell) if x.end() == len(cell)), None)
    if not m or len(cell) > 40 or _THING_BEFORE.search(cell[:m.start()]):
        return None
    kind, entity_type, strict = _GROUPS[int(m.lastgroup[1:])]
    return _Label(0, 0, kind, entity_type, strict)


def _cell_value(label: _Label, cell: str) -> bool:
    if label.kind == "secret":
        return len(cell) >= 4 and not _PLACEHOLDER.match(cell)
    if label.kind == "card":
        return bool(_CARD_VALUE.fullmatch(cell))
    return (3 <= len(cell) <= 45 and len(cell.split()) <= 7 and sum(c.isdigit() for c in cell) >= 2
            and not _NOT_A_CODE.fullmatch(cell) and not re.search(r"[a-z]{3,} [a-z]{2,}|[$€£%]", cell))


def _columns(text: str) -> Iterator[Match]:
    heading, delimiter, width, at = [], "", 0, 0
    for line in text.split("\n"):
        if heading:
            cells = _cells(line, delimiter)
            if len(cells) == width:
                for column, label in heading:
                    a, b = cells[column]
                    if _cell_value(label, line[a:b]):
                        yield Match(at + a, at + b, label.entity_type, 0.97, f"column_{label.kind}")
                at += len(line) + 1
                continue
            heading = []
        for d in "|\t;,":
            if d in line and len(line) < 2000:
                cells = _cells(line, d)
                found = [(i, lab) for i, (a, b) in enumerate(cells) if 1 < b - a <= 40 and (lab := _whole_label(line[a:b]))]
                if found:
                    heading, delimiter, width = found, d, len(cells)
                break
        at += len(line) + 1


_INSERT = re.compile(r"\binsert\s+into\s+[\w.`\"\[\]]+\s*\((?P<names>[^()]{1,1000})\)\s*values\s*", re.IGNORECASE)
_ROW = re.compile(r"\s*,?\s*\((?P<row>(?:'(?:[^']|'')*'|[^()'])*)\)")


def _sql(text: str) -> Iterator[Match]:
    for insert in _INSERT.finditer(text):
        names = [_whole_label(n.strip(" `\"[]\n\t")) for n in insert["names"].split(",")]
        at = insert.end()
        while any(names) and (row := _ROW.match(text, at)):
            cells = list(re.finditer(r"(?:^|,)\s*(?:'(?P<q>(?:[^']|'')*)'|(?P<v>[^,']*))", row["row"]))
            for label, cell in zip(names, cells):
                group = "q" if cell["q"] is not None else "v"
                if label and _cell_value(label, cell[group]):
                    yield Match(row.start("row") + cell.start(group), row.start("row") + cell.end(group), label.entity_type, 0.97, f"column_{label.kind}")
            at = row.end()


# --- Shapes that need no label -------------------------------------------------------------------------

_UUID = re.compile(r"(?<![\w\-])[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}(?![\w\-])", re.IGNORECASE)
_NOT_PRIVATE_UUID = re.compile(r"\b(?:build|commit|version|schema|namespace|package|class|interface|template|image|component)\W{0,3}(?:id)?\W{0,4}$", re.IGNORECASE)
_MAC = re.compile(r"(?<![\w:\-])[0-9A-F]{2}([:\-])(?:[0-9A-F]{2}\1){4}[0-9A-F]{2}(?![\w:\-])", re.IGNORECASE)
_CARD_GROUPS = re.compile(r"(?<![\w\-.])(?:[2-6]\d{3}([ \-])\d{4}\1\d{4}\1\d{4}|3[47]\d{2}([ \-])\d{6}\2\d{5})(?![\w\-]|\.\d)")
_UK_TEMPORARY = re.compile(r"(?<![\w\-])TN[ ]?(?:0[1-9]|[12]\d|3[01])[ ]?(?:0[1-9]|1[0-2])[ ]?\d{2}[ ]?[MF](?!\w)")
_IPV4 = re.compile(r"(?<![\w.\-])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?!\w|\.\d|-\d)")
_NOT_AN_IP = re.compile(r"\b(?:v|ver|version|release|upgrade(?:d)?(?: from| to)?|section|build|firmware|clause|driver)\W{0,3}$", re.IGNORECASE)
_IPV6 = re.compile(r"(?<![\w:.])(?=[0-9a-f:]*\d)(?:[0-9a-f]{1,4}:){1,7}(?::?[0-9a-f]{1,4}(?::[0-9a-f]{1,4}){0,6}|:)(?![\w:])", re.IGNORECASE)


def _shapes(text: str) -> Iterator[Match]:
    for m in _UUID.finditer(text):
        if not _NOT_PRIVATE_UUID.search(text[max(0, m.start() - 24):m.start()]):
            yield Match(m.start(), m.end(), "ID", 0.9, "uuid")
    for pattern, entity_type, kind in [(_MAC, "ID", "mac_address"), (_CARD_GROUPS, "CREDIT_CARD", "card_groups"), (_UK_TEMPORARY, "NATIONAL_ID", "uk_temporary_number")]:
        for m in pattern.finditer(text):
            yield Match(m.start(), m.end(), entity_type, 0.95, kind)
    for m in _IPV4.finditer(text):
        parts = [int(p) for p in m.group().split(".")]
        if parts[0] and sum(p > 9 for p in parts) >= 2 and not _NOT_AN_IP.search(text[max(0, m.start() - 20):m.start()]):
            yield Match(m.start(), m.end(), "IP_ADDRESS", 0.9, "ipv4")
    for m in _IPV6.finditer(text):
        if m.group().count(":") >= 3 or ("::" in m.group() and len(m.group()) >= 6):
            try:
                ipaddress.IPv6Address(m.group())
            except ValueError:
                continue
            yield Match(m.start(), m.end(), "IP_ADDRESS", 0.95, "ipv6")


def find_labelled_ids(text: str) -> List[Match]:
    return [m for finder in (_beside_labels, _columns, _sql, _shapes) for m in finder(text) if m.end > m.start]


# --- No segment left behind ------------------------------------------------------------------------------

_WHOLE = {"ID", "NATIONAL_ID", "BANK_NUMBER", "CREDENTIAL", "PASSPORT", "DRIVERS_LICENSE", "VEHICLE", "VEHICLE_ID", "DEVICE_ID", "CREDIT_CARD", "FINANCIAL"}
_LEFT = re.compile(r"(?:[A-Za-z0-9]+[-_]?|[A-Z0-9]+[./](?<!//))+$")
_RIGHT = re.compile(r"(?:[-_]?[A-Za-z0-9]+|[./][A-Z0-9]+(?![a-z]))+")


def whole_code(text: str, start: int, end: int, entity_type: str) -> Tuple[int, int]:
    """Widen a match that covers only part of a hyphenated code to all of it."""
    if entity_type not in _WHOLE or end - start > 60 or not any(c.isdigit() for c in text[start:end]):
        return start, end
    left = _LEFT.search(text[max(0, start - 30):start])
    right = _RIGHT.match(text[end:end + 30])
    return start - (len(left.group()) if left else 0), end + (right.end() if right else 0)
