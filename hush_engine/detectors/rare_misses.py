"""Shapes and places of private values that only few texts have, looked for last and where nothing is hidden yet.

Each rule was written after seeing several documents of the training texts (Nemotron-PII, CC BY 4.0) and of the practice
documents that still showed a value of its kind: a web address with a space in it, coordinates without a comma, a short
number to call, a name that stands only once beside an age, a user name after a role ("your supervisor, rholt").
"""

import re
from typing import Iterator, List, Sequence, Tuple

from hush_engine.data.names_database import get_names_database

from .last_gaps import _COUNTRIES
from .name_evidence import _ordinary_words, work_words
from .structured import Match

_I = re.IGNORECASE
# (pattern, type, name). The value is the group "v" or the whole match
_SHAPES: List[Tuple[re.Pattern, str, str]] = [(re.compile(p, f), t, n) for p, f, t, n in (
    (r"https?://[^\s<>\"'|)\]]{4,300}[?&][\w\-]{1,40}=[^\s<>\"'|)\]&]{1,60}(?P<v>(?: [A-Za-z][\w\-]{0,30}){1,4}(?:&[\w\-]{1,40}=[^\s<>\"'|)\]]{1,80}(?: [A-Z][\w\-]{0,30}(?=[ &]|\n|$)){0,3}){1,6})", 0, "URL", "url_space"),
    (r"\b(?:contact|call|reach|phone|dial|text)\b[^\n.|]{2,70}? (?:at|on)[:*]{0,3} [*]{0,2}(?P<v>\d{4,7})(?=[*]{0,2}(?:[\s,;)]|\.(?!\d)|$))(?! (?:hours|am|pm|[A-Z]))", _I, "PHONE_NUMBER", "call_short"),
    (r"\bcontact (?:information|details?|number|no\.?)[*]{0,2}:[* ]{1,4}(?P<v>\d{4,7})(?![\w\-/.])", _I, "PHONE_NUMBER", "contact_short"),
    (r"[\w.]@[\w.\-]+\.[a-z]{2,}(?:,| or| and| /| \|) *(?P<v>\d{3,4}[ \-]\d{4})(?![\w\-])", 0, "PHONE_NUMBER", "beside_mail"),
    (r"\bfor (?:example|instance),? (?:(?:you|one) (?:could|can|might|may) (?:use|enter|choose|pick|try|set) )?[*\"']{0,3}(?P<v>\d{4,8})(?=[*\"']{0,3}[.,])", _I, "CREDENTIAL", "example_pin"),
    (r"\bsecurity (?:answer|code)[*]{0,2}:[* ]{1,4}(?P<v>\d{3,8})(?!\w)", _I, "CREDENTIAL", "security_answer"),
    (r"\b(?:authorization|promo(?:tional)?|project|discount|coupon|verification|access|entry|gate|door|security|confirmation) code(?: for [\w ]{3,30})?(?: is|:)?[* ]{1,4}(?P<v>\d{3,8})(?![\w\-])", _I, "ID", "code_number"),
    (r"\bcard\b[^\n.]{0,30}? (?:which )?ends? (?:in|with)[ :]*[*x]*(?P<v>\d{3,4})\b", _I, "CREDIT_CARD", "end_of_card"),
    (r"\b(?:credit|debit|card)\b[^\n.|]{0,80}?(?<![\d\-])(?P<v>\d{4}[ \-]\d{4,6}[ \-]\d{4,5})(?![\d\-])", _I, "CREDIT_CARD", "card_groups"),
    (r"\bswift(?:[ /\-]*bic)?(?: code)?[*]{0,2}(?: is)?[: ]{1,3}[* ]{0,4}(?P<v>(?-i:[A-Z0-9]{6,11}))(?!\w)", _I, "BANK_NUMBER", "swift"),
    (r"(?<![\w/+=\-.])(?=[A-Za-z]{0,30}\d)(?=(?:[A-Z\d]*[a-z]){3})(?=(?:[a-z\d]*[A-Z]){3})(?=(?:[A-Za-z]*\d){2})[A-Za-z0-9]{16,64}(?![\w/+=\-])", 0, "CREDENTIAL", "random_token"),
    (r"\b(?:such as|like|using|example)[: ]+[*\"'`]{0,3}(?P<v>(?=\S{0,30}[A-Za-z])\S{0,20}[A-Za-z0-9][#$!%^&@]\w\S{0,20}|[A-Z]\w{3,20}[#$!%^@])(?=[*\"'`.,]{0,3}(?:\s|$))", 0, "CREDENTIAL", "like_password"),
    (r"(?<![\w$€£.,\-])(?P<v>\d{5,6}),? (?:USA|U\.S\.A\.|United +States)\b", 0, "LOCATION", "postcode"),
    (r"\baddress\b[^\n.|]{0,60}? is[* ]{1,4}(?P<v>\d{5,6})(?=[.\s,*]|$)", _I, "LOCATION", "postcode"),
    (r"\|[* ]*(?P<v>\d{5,6})[* ]*\|[* ]*(?:zip|post(?:al )?code)", _I, "LOCATION", "postcode"),
    (r"\b(?P<v>NSW|QLD|TAS|VIC|ACT|NT|WA|SA)(?=,? (?:Australia\b|\d{4}\b))", 0, "LOCATION", "state_code"),
    (rf"\b(?:{_COUNTRIES}) *\| *(?P<v>[A-Z]{{2}}) *\|", 0, "LOCATION", "state_code"),
    (r"\bLot \d+,? (?:Block|Section) \d+,?(?: of)?(?: the)? [A-Z][\w']+(?: [A-Z][\w']+){0,4}", 0, "ADDRESS", "lot"),
    (r"(?<![\w:])(?:[0-9a-f]{1,4}:){2,9}:?(?:[0-9a-f]{1,4}:){1,7}[0-9a-f]{1,4}(?![\w:])", 0, "IP_ADDRESS", "long_address"),
    (r"\b(?:employee|customer|patient|student|member|user|client|staff|passenger|guest|account)s?(?: \w+)? with (?:the )?(?:\w+ )?(?:ID|id|number)[: ]{1,2}[*]{0,2}(?P<v>(?=\S*\d)[A-Z0-9][A-Z0-9\-]{3,20})(?!\w)", 0, "ID", "with_id"),
    (r"(?m)^[* \-]{0,6}(?P<v>[A-Z][a-zà-ÿ]{2,20}),? (?:an? )?\d{1,3}[ \-]years?[ \-]old", 0, "PERSON", "name_age"),
    (r"\b(?:I am|I'm|[Mm]eet|name is|named) (?P<v>[A-Z][a-zà-ÿ]{2,20}), (?:an? )?\d{1,3}[ \-]years?[ \-]old", 0, "PERSON", "name_age"),
    (r"(?P<v>(?<![\w.])[A-Z][a-zà-ÿ]{1,20}), an? (?:\d{1,3}[ \-]year[ \-]old|employee (?:with|at|of))", 0, "PERSON", "name_age"),
    (r"\b(?:shipper|consignee|consignor|sender|recipient|notify party)[*]{0,2}:[* ]{1,4}(?P<v>(?-i:[A-Z][a-z]{2,20} [A-Z][a-zA-Z'’\-]{2,20}))(?=[*]{0,2}\s*(?:\n|$|\|))", _I, "PERSON", "shipper"),
    (r"\b(?:nick ?name|preferred (?:first )?name|known as|goes by|go by|aka|a\.k\.a\.)[*\"']{0,3}(?: is| -|:| \|)?[ *\"'“]{1,4}(?P<v>(?-i:[A-Z][A-Za-zà-ÿ]{1,20}))(?![\w])", _I, "PERSON", "nickname"),
    (r"\bsigns? [\w' ]{2,40}? as [*\"'“]{1,3}(?P<v>[A-Z][A-Za-zà-ÿ]{1,20})(?=[*\"'”])", 0, "PERSON", "nickname"),
    (r"(?:^|[,.\n] ?)(?:hi|hey|hello)?[\w ]{0,15},? ?(?:it's|its|it is|this is) (?P<v>(?-i:[A-Z][a-zà-ÿ]{1,20}))(?= from\b)", _I, "PERSON", "nickname"),
    (r"\b(?:ask for|speak (?:to|with)|talk to) (?P<v>[A-Z][A-Z])(?= (?:at|in|from|on)\b)", 0, "PERSON", "nickname"),
    (r"\b(?:spoke|talked|met|chatted) (?:w/|with|to) (?P<v>[a-z]{3,15} [a-z]{3,20})(?= (?:re|about|on|regarding|at|today|yesterday)\b)", 0, "PERSON", "lower_name"),
    (r"\b(?:LAST NAME|LN|SURNAME|FAMILY NAME)[: ]{1,3}(?P<v>[A-Z][A-Z'\-]{1,24})(?= +(?:FIRST NAME|FN|GIVEN NAME)\b)", 0, "PERSON", "last_then_first"),
    (r"\b(?:ext|extension|internal line|desk line)(?:\.|:)?(?: is)?[ :]{1,2}(?P<v>x?\d{3,6})(?![\w\-/%]|[.,]\d)", _I, "PHONE_NUMBER", "extension"),
    (r"(?<![\w.\-@/])(?P<v>[A-Z][a-z]{2,20}\.[A-Z][a-z]{3,20})(?![\w@/]|\.\w)", 0, "USERNAME", "dotted"),
)]

# A code of which only some pieces are hidden. Not "1001-2000", nor "ABC-certified"
_CODE = re.compile(r"(?<![\w\-])(?=\S*\d)(?=\S*[A-Z])[A-Z0-9][A-Za-z0-9]{0,40}(?:-[A-Za-z0-9]{1,40}){1,6}(?![\w\-])")
_WORD_IN_CODE = re.compile(r"-(?:[a-z]{2,}|[A-Z][a-z]{2,})")
# The "O" of "O Henderson"
_INITIAL = re.compile(r"[a-z,:|*] [*]{0,2}(?P<v>[B-HJ-Z]\.?) $")

_LOWER = re.compile(r"(?<![\w.@/#\-\\=:'’<&])(?P<v>[a-z]{6,24}(?:-[a-z]{3,12})?)(?![\w@/=(:<]|\.\w|-\w)")
_SLOT = re.compile(r"(?:\b(?:by|user|supervisor,|clerk,|manager,|that|enter|contact|from|and|with)|=|:)[ *\"'`]{1,5}$", _I)
_ROLE = re.compile(r"(?:supervisor|manager|clerk|director|assistant|officer|administrator|coordinator|colleague|analyst|engineer|representative|agent|specialist|technician|accountant|user|"
                   r"pushed by|approved by|created by|submitted by|username)[,:]?[ *\"'`]{1,4}$", _I)
_A_WORD = re.compile(r"(?:ed|ing|ly|ian|ity|ism|izes?|ists?|ment|tions?|ers|ness|able|ves|ins|ary|ology)$")


def _user_names(text: str, hidden: bytearray) -> Iterator[Match]:
    """"wfarley", "andrewmcintosh": words that English does not know, where a person is named or in the shape of a name."""
    names, known = get_names_database(), _ordinary_words() | work_words()

    def first(w):
        return w not in known and names.is_first_name(w.capitalize())

    def last(w):
        return w not in known and names.is_last_name(w.capitalize())
    for m in _LOWER.finditer(text):
        v = m["v"]
        if v in known or hidden[m.start()] or _A_WORD.search(v):
            continue
        before, one = text[max(0, m.start() - 40):m.start()], v.replace("-", "")
        if (any(first(one[:i]) and last(one[i:]) for i in range(4, len(one) - 3))
                or _SLOT.search(before) and any(first(v[:i]) and v[i:] not in known for i in range(5, len(v) - 3))
                or _ROLE.search(before)
                or _SLOT.search(before) and last(v[1:]) and not v.endswith("s")):
            yield Match(m.start(), m.end(), "USERNAME", 0.8, "name_as_user")


def rare(text: str, seen: Sequence[Tuple[int, int, str]]) -> List[Match]:
    """Matches for letters that no find in `seen` (start, end, type) covers."""
    hidden = bytearray(len(text))
    for a, b, _ in seen:
        hidden[a:b] = b"\1" * (b - a)
    names, known, out = get_names_database(), _ordinary_words() | work_words(), []
    for pattern, kind, name in _SHAPES:
        for m in pattern.finditer(text):
            a, b = m.span("v") if "v" in pattern.groupindex else m.span()
            value = text[a:b]
            words = re.split(r"[. ]", value)
            if (name == "lower_name" and not all(names.is_name(w.capitalize()) or w not in known for w in words)
                    or name == "nickname" and words[0].lower() in known and not names.is_first_name(words[0].capitalize())
                    or name in ("name_age", "shipper") and words[0].lower() in known and not names.is_first_name(words[0])
                    or name == "dotted" and not all(names.is_name(w) or w.lower() not in known for w in words)
                    or name == "long_address" and (value.count(":") < 5 or sum(c.isdigit() for c in value) < 4)):
                continue
            out.append(Match(a, b, kind, 0.8, name))
    for m in _CODE.finditer(text):
        part = [hidden[i] for i in range(*m.span()) if text[i].isalnum()]
        if 3 <= sum(part) < len(part) and any(hidden[i] for i in range(*m.span()) if text[i].isdigit()) and not _WORD_IN_CODE.search(m.group()):
            out.append(Match(*m.span(), "ID", 0.8, "whole_code"))
    for a, _, kind in seen:
        if kind == "PERSON" and text[a:a + 1].isupper() and (m := _INITIAL.search(text[max(0, a - 7):a])):
            at = max(0, a - 7) + m.start("v")
            out.append(Match(at, a, "PERSON", 0.8, "initial_before"))
    out += _user_names(text, hidden)
    return [m for m in out if any(not hidden[i] for i in range(m.start, m.end) if text[i].isalnum())]
