"""Labels checked and texts made harder, for tools/prepare_page_reader.py.

`says_nothing` finds labels on values without content ("[Email Address]", "STATE OF ____", "the county"). `harder` gives the same
text as it may arrive: in one case, without its line breaks, with letters misread, without labels, or a part of it.
"""

import bisect
import random
import re
from functools import lru_cache
from pathlib import Path

NAMES = {"first_name", "last_name", "name"}
REGIONS = {"city", "state", "county", "postcode", "country", "street_address", "address"}
KNOWN = NAMES | REGIONS | {"email", "url", "phone_number", "http_cookie", "password", "pin", "api_key", "user_name", "company_name", "date", "date_time", "customer_id",
                           "employee_id", "license_plate", "vehicle_identifier", "certificate_license_number", "account_number", "ssn", "national_id", "tax_id", "unique_id"}
# Words of forms: a value of nothing but these says nothing about anybody
OF_FORMS = frozenset("""a an the your our my their his her its this each any all via by of in at on from and or for with to where is are was not where
state county city country province region district territory commonwealth republic town village area zone local national federal regional provincial state's county's
email e mail mails emails address addresses name names first last middle full given family maiden guest customer client patient employee user username
id ids identifier identification number numbers no code codes postcode postal zip zipcode password passwords passcode pin pins new old current temporary default confirm
cookie cookies http https session sso api key keys token tokens ssn cvv phone telephone fax contact information info insert enter field text blank
na none nil tbd unknown confidential redacted forgotten secure date birth service services support company organization organisation street origin destination
location located emergency provider insured buyer seller account license licence plate vehicle card routing bank social security tax
residence issue issued birthplace signature title here""".split())


@lru_cache(maxsize=1)
def _common():
    from hush_engine.detectors import word_model
    return frozenset((Path(word_model.__file__).parent.parent / "data" / "common_words.txt").read_text(encoding="utf-8").split())


def says_nothing(value, label, text=""):
    """Is this the name of a field, an empty field or an ordinary word, and no value?"""
    if label not in KNOWN or any(c.isdigit() for c in value):
        return False
    words = re.findall(r"[^\W\d_]+", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", value))
    low = [w.lower() for w in words]
    if not words:
        return label not in ("password", "pin", "user_name")
    if label in ("email", "url"):
        return "@" not in value and "." not in value.strip(".") and " at " not in value.lower() and all(w in _common() or w in OF_FORMS for w in low)
    if label == "http_cookie":
        return "=" not in value and "_" not in value and all(w in _common() or w in OF_FORMS for w in low)
    if label == "state" and len(words) == 1 and len(value) <= 3:        # "IN" and "OR" are states, "in" and "or" are not
        return value.islower() and not text.islower() or value.upper() in ("NA", "N/A", "TBD")
    if label in ("user_name", "password", "company_name") and len(words) < 2:
        return low[0] in ("username", "password") or value[0] == "["
    if all(w in OF_FORMS for w in low):
        return label not in NAMES or len(words) > 1 or value[0] == "[" or low[0] in ("name", "user", "customer", "client", "patient", "employee", "guest")
    if value[0] == "[" and value[-1] == "]":
        return sum(w in OF_FORMS for w in low) * 2 >= len(low)
    return label in REGIONS and value.islower() and any(c.isupper() for c in text) and all(w in _common() or w in OF_FORMS for w in low)


def edited(text, spans, edits):
    """`edits`: (start, end, new) in order, none over another. The spans move along."""
    out, moves, at, shift = [], [], 0, 0
    for a, b, new in edits:
        if a < at:
            continue
        out += [text[at:a], new]
        moves.append((a, b, shift, len(new)))
        shift += len(new) - (b - a)
        at = b
    out.append(text[at:])
    starts, total = [m[0] for m in moves], shift

    def to(i, end):
        k = bisect.bisect_right(starts, i if not end else i - 1) - 1
        if k < 0:
            return i
        a, b, before, size = moves[k]
        if i < b:
            return a + before + (size if end else 0)
        return i + (moves[k + 1][2] if k + 1 < len(moves) else total)
    moved = [[to(a, False), to(b, True), label] for a, b, label in spans]
    return "".join(out), [s for s in moved if s[1] > s[0]]


MISREAD = {"o": "0", "O": "0", "0": "O", "l": "1", "1": "l", "I": "l", "5": "S", "S": "5", "8": "B", "B": "8", "m": "rn", "e": "c", "c": "e", "i": "l", "g": "q", "u": "v", "n": "r", "h": "b", "a": "o", "t": "f", "z": "2", "2": "Z", "6": "b", "9": "g"}


def _one_case(text, spans, r):
    change = r.choice((str.lower, str.lower, str.upper))
    return "".join(change(c) if len(change(c)) == 1 else c for c in text), spans


def _one_line(text, spans, r):
    join = r.choice((" ", " ", "  ", ", "))
    return edited(text, spans, [(*m.span(), join) for m in re.finditer(r"\s*\n\s*", text)])


def _narrow(text, spans, r):
    width, edits, at = r.randint(28, 90), [], 0
    for m in re.finditer(r"[ \n]", text):
        if m[0] == "\n":
            at = m.end()
        elif m.start() - at >= width:
            edits.append((*m.span(), "\n"))
            at = m.end()
    return edited(text, spans, edits)


def _misread(text, spans, r):
    often, edits = r.choice((0.01, 0.02, 0.04)), []
    for i, c in enumerate(text):
        if r.random() < often:
            how = r.random()
            if c in MISREAD and how < 0.6:
                edits.append((i, i + 1, MISREAD[c]))
            elif c in " ,.:-" and how < 0.5:
                edits.append((i, i + 1, ""))
            elif c.isalnum() and how < 0.75:
                edits.append((i, i, r.choice((" ", ".", "'"))))
    return edited(text, spans, edits)


_LABEL = re.compile(r"^([ \t>*#|\-•]*)((?:\*\*)?[A-Za-z][\w /'()-]{1,32}:(?:\*\*)?[ \t]*)(?=\S)", re.MULTILINE)


def _no_labels(text, spans, r):
    return edited(text, spans, [(*m.span(2), "") for m in _LABEL.finditer(text) if r.random() < 0.7 and not any(a < m.end(2) and m.start(2) < b for a, b, _ in spans)])


def _no_marks(text, spans, r):
    return edited(text, spans, [(*m.span(), "") for m in re.finditer(r"\*\*|^#+ *|^[-*•] +|\|[-: |]+\|\n|^\| *| *\|$|`+|__+", text, re.MULTILINE)])


def _a_part(text, spans, r):
    """A few lines, or a few words of a line."""
    lines = [m.span() for m in re.finditer(r"[^\n]+", text)]
    if not lines:
        return text, spans
    i = r.randrange(len(lines)) if not spans or r.random() < 0.3 else next((k for k, (a, b) in enumerate(lines) if b > r.choice(spans)[0]), 0)
    i = max(0, i - r.choice((0, 0, 1, 2)))
    a, b = lines[i][0], lines[min(len(lines) - 1, i + r.choice((0, 0, 1, 2, 4, 8)))][1]
    inside = [[x - a, y - a, label] for x, y, label in spans if a <= x and y <= b]
    return text[a:b], inside


WAYS = ((_a_part, 5), (_one_case, 4), (_misread, 4), (_one_line, 3), (_no_labels, 3), (_no_marks, 2), (_narrow, 2))


def harder(text, spans, r: random.Random):
    """One of the ways, now and then two."""
    for way in r.choices([w for w, _ in WAYS], [n for _, n in WAYS], k=2 if r.random() < 0.25 else 1):
        text, spans = way(text, sorted(spans), r)
    return text, spans
