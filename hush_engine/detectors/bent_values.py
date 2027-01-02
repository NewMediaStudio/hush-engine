"""Exact values that somebody wrote loosely, a scan bent, or another rule covered only in part.

"joss at fernmail dot example", an e-mail address that lost its @, "https://old mill.example", "10.8.0.6 / 10.8.0.7",
"0 4 1 2 5 5 5 0 1 8", "staff no 30418 swapped with 30577", "451/4 Gorse Pocket" where only the street was hidden.
A loose shape needs a word beside it that says what it is, or a find of the same kind right next to it.
"""

import re
from typing import Iterator, List, Sequence, Tuple

from .structured import Match

_I = re.IGNORECASE
_BYTE = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_QUAD = rf"{_BYTE}(?:\.{_BYTE}){{3}}"
_TLD = r"(?:(?:co|com|org|net|ac|gov|gob|gouv)\.[a-z]{2}|com|org|net|edu|gov|io|co|info|biz|me|us|uk|ca|au|nz|ie|in|za|de|fr|es|it|nl|example|test)"
_CALL = r"(?:mob(?:ile)?|cell|tel(?:ephone)?|te1|ph(?:one|0ne|one no)?|fax|whatsapp|landline|number(?! of)|ring|call(?:ing)?|text|txt)"
_DIGIT = r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|double|triple)"
_ID_WORD = r"(?:badge|shield|warrant card|staff|employee|emp|payroll|personnel|passport|pp|ppt|customer|cust|client|account|acct|member(?:ship)?|subscriber|reference|ref|policy|licen[cs]e|permit)"

# (pattern, type, name). The value is the group "v" or the whole match
_SHAPES: List[Tuple[re.Pattern, str, str]] = [(re.compile(p, f), t, n) for p, f, t, n in (
    # "joss.ardley at fernmail dot example": "at" alone is not enough, the "dot" has to be a word too
    (rf"(?<![\w@])[\w.+\-]{{2,40}}(?: dot [\w\-]{{2,20}}){{0,2}} (?:at|@) [\w\-]{{2,40}}(?: dot [\w\-]{{2,20}}){{0,3}} dot {_TLD}(?!\w)", _I, "EMAIL_ADDRESS", "email_in_words"),
    (r"(?<![\w@])[\w.+\-]{2,40} ?[(\[] ?at ?[)\]] ?[\w\-]{2,40}(?: ?(?:\.|[(\[] ?dot ?[)\]]) ?[\w\-]{2,20})+(?!\w)", _I, "EMAIL_ADDRESS", "email_in_words"),
    (rf"(?<![\w@])(?=[\w.+\-]*[._\d])[\w.+\-]{{3,40}}(?: @ ?|@ )[\w\-]{{2,40}}(?:\.[\w\-]{{2,20}})*\.{_TLD}(?!\w)", _I, "EMAIL_ADDRESS", "email_with_space"),
    (rf"(?<![\w@])[\w.+\-]{{2,40}}@[\w\-]{{2,40}}(?:\.[\w\-]{{2,20}})*[ ]?\n[ ]?\.{_TLD}(?!\w)", _I, "EMAIL_ADDRESS", "email_over_lines"),
    # The @ is lost: "contact us at helpdeskoldmill.co.uk"
    (rf"\b(?:e-?mail(?:ed|s)?|mailed|mail|contact (?:us|me|him|her|them)|write to|reach (?:us|me|him|her|them))(?: address| id)?(?: is| at| via| to| me| him| her| us| them)*[: ]{{1,3}}(?P<v>(?!www\.)[a-z][\w\-]{{2,40}}(?:\.[\w\-]{{2,40}}){{0,2}}\.{_TLD})(?![\w/@]|\.\w)", _I, "EMAIL_ADDRESS", "lost_at"),
    # A space that does not belong in a web address
    (r"https?://[\w.\-]{3,60}/ (?=[\w\-]*[\-/_])[\w\-]{2,60}(?:[/.][\w\-]{1,60}){0,6}", _I, "URL", "url_with_space"),
    (rf"https?://[a-z\d\-]{{2,30}}(?: [a-z\d\-]{{2,30}}){{1,2}}\.{_TLD}(?:/[\w./\-]*)?(?!\w)", _I, "URL", "url_with_space"),
    # Network addresses
    (rf"\b(?:ip|host|address|gateway|server|from|ping)\b[^\n\d]{{0,20}}(?P<v>{_BYTE}(?: ?[.,] ?{_BYTE}){{3}})(?![\d.,]*\d)", _I, "IP_ADDRESS", "loose_ip"),
    # Phone numbers
    (rf"\b{_CALL}\b[^\w\n+]{{0,4}}(?:no|number|is|me|him|her|us|on|at|back)?[^\w\n+]{{0,3}}(?P<v>\+?(?:\d ){{6,14}}\d)(?![\d.,]*\d)", _I, "PHONE_NUMBER", "digit_by_digit"),
    (rf"\b{_CALL}\b[^\n\d]{{0,40}}?(?P<v>\+?\(?\d{{2,4}}\)? ?[\-–.] ?\d{{2,4}}(?: ?[\-–. ] ?\d{{2,4}}){{1,3}})(?![\w%]|[.,]\d)", _I, "PHONE_NUMBER", "loose_phone"),
    (rf"\b{_CALL}\b[.: ]{{1,4}}(?P<v>(?=[\d ()\-]*[OIl])(?=(?:[^\d\n]*\d){{4}})[\dOIl()+][\dOIl ()\-]{{5,18}}[\dOIl])(?!\w)", _I, "PHONE_NUMBER", "scanned_phone"),
    (rf"(?<![\w\-]){_DIGIT}(?:[ ,\-]{{1,2}}{_DIGIT}){{6,14}}(?![\w\-])", _I, "PHONE_NUMBER", "spoken_number"),
    (r"(?<![\w.])(?P<v>x\d{3,5})(?=[\s,.;)]|$)", 0, "PHONE_NUMBER", "extension"),
    (r"\bwork order (?:number|no\.?|#)[ *:|#]{1,40}(?P<v>\d{6,12})(?![\w\-])", _I, "ID", "work_order"),
    # Tokens and cookies whose first half looks like something else
    (r"(?<![\w.])eyJ[\w\-]{8,2000}(?:\.[\w\-]{4,4000}){1,2}", 0, "CREDENTIAL", "signed_token"),
    (r"(?<![\w.])\w{0,24}=(?:GA|GX|GS)\d\.\d\.[\w.\-]{6,80}\w", 0, "CREDENTIAL", "visitor_cookie"),
    # Names of firms and countries that are made of several names
    (r"(?<![\w.])[A-Z][a-z]{2,20}(?:, [A-Z][a-z]{2,20}){1,3},? (?:and|&) [A-Z][a-z]{2,20}(?=,? (?:Co\b|Ltd|LLC|LLP|Inc\b|PLC|Group|Holdings|Partners|Associates))", 0, "COMPANY", "firm_of_names"),
    (r"\b(?:S[aã]o Tom[eé] and Pr[ií]ncipe|Trinidad and Tobago|Antigua and Barbuda|Bosnia and Herzegovina|(?:St\.?|Saint) Kitts and Nevis|(?:St\.?|Saint) Vincent and the Grenadines)\b", 0, "LOCATION", "country_of_two"),
    # Identifiers after their word: "shield #20917", "pp no. 533 902 118", "warrant card PC 4418"
    (rf"\b{_ID_WORD}(?: (?:no|num|number|id|nr))?\.?[ :]{{1,3}}(?P<v>#?(?-i:[A-Z]{{1,3}})? ?\d{{3}}(?: \d{{3}}){{1,3}}|#\d{{3,8}}|(?-i:[A-Z]{{1,3}}) \d{{3,6}})(?![\w%]|[.,\-/]\d)", _I, "ID", "after_its_word"),
)]
_COUNTING = re.compile(r"(?:one|two)[ ,\-]+(?:two|three)[ ,\-]+(?:three|four)[ ,\-]+(?:four|five)", _I)

# The rest of a find: what may stand directly before or after it
_BEFORE = (
    ({"ADDRESS", "LOCATION"}, re.compile(r"(?<![\w$€£.,/\-])(?:\d{1,5}(?:/\d{1,4}|[ ]?[½¼¾]|[ ]\d/\d|[A-Za-z])?|\d{1,4}-\d{1,4}),?[ ]$"), "house_number"),
    ({"PHONE_NUMBER", "ID"}, re.compile(r"\b(?:at|on|is|call(?:ing)?|number|phone|dial(?:l?ing)?|ring|tel|text|fax)[ :]{1,2}(?P<v>(?:\+?\d{1,4}[ .\-]){1,4})$"), "start_of_number"),
    ({"ID", "EMPLOYEE_ID", "MEDICAL_RECORD"}, re.compile(r"(?<![\w\-])[A-Z]{2,5}-$"), "start_of_code"),
)
_SIBLING = re.compile(r"^(?:[ ]?[,/&+][ ]?| (?:and|or|with|to|not|then|via|swapped with|replaced by|instead of) )(?P<v>#?[A-Za-z\d][\w./\-]{2,30}\w)(?![\w@])")
_SHAPED = frozenset(("ID", "EMPLOYEE_ID", "NATIONAL_ID", "PASSPORT", "DRIVERS_LICENSE", "MEDICAL_RECORD", "PHONE_NUMBER", "IP_ADDRESS"))


def _shape(value: str) -> str:
    return re.sub(r"[a-z]", "a", re.sub(r"[A-Z]", "A", re.sub(r"\d", "9", value.lstrip("#"))))


def _rest(text: str, seen: Sequence[Tuple[int, int, str]]) -> Iterator[Match]:
    for a, b, kind in seen:
        for kinds, pattern, name in _BEFORE:
            if kind not in kinds or not (m := pattern.search(text[max(0, a - 24):a])):
                continue
            if name == "house_number" and (not re.match(r"[A-Z][a-z]|[A-Z]\.? [A-Z][a-z]", text[a:a + 5]) or re.fullmatch(r"(?:19|20)\d\d,? |24/7 |\d\d?/\d\d?/?\d* ", m.group())):
                continue
            yield Match(max(0, a - 24) + m.start("v" if "v" in pattern.groupindex else 0), a, kind, 0.8, name)
        # "staff no 30418 swapped with 30577", "10.8.0.6 / 10.8.0.7": the next one in the same form
        if kind in _SHAPED and (m := _SIBLING.match(text[b:b + 60])):
            value, one = m["v"], text[a:b].strip()
            same = _shape(value) == _shape(one) and sum(c.isdigit() for c in value) > 3
            if same and (kind != "IP_ADDRESS" or re.fullmatch(_QUAD, value)) or kind == "IP_ADDRESS" and re.fullmatch(_QUAD, value):
                yield Match(b + m.start("v"), b + m.end("v"), kind, 0.8, "same_shape")
        if kind == "PERSON" and (m := re.match(r"^(?:,|:| -|\)|)[ ](?P<v>\(?\d{3}\)?[ \-]\d{4}|\d{3}-\d{3}-\d{4})(?![\w\-/]|[.,]\d)", text[b:b + 24])):
            yield Match(b + m.start("v"), b + m.end("v"), "PHONE_NUMBER", 0.8, "number_of_a_person")


def bent(text: str, seen: Sequence[Tuple[int, int, str]]) -> List[Match]:
    """Matches for letters that no find in `seen` (start, end, type) covers."""
    hidden, out = bytearray(len(text)), []
    for a, b, _ in seen:
        hidden[a:b] = b"\1" * (b - a)
    for pattern, kind, name in _SHAPES:
        for m in pattern.finditer(text):
            a, b = m.span("v") if "v" in pattern.groupindex else m.span()
            value, digits = text[a:b], sum(c.isdigit() for c in text[a:b])
            if (name == "loose_phone" and not (7 <= digits <= 15 and not re.fullmatch(r"(?:(?:19|20)\d\d\W*)+|(?:19|20)\d\d ?[\-–.] ?\d\d ?[\-–.] ?\d\d|\d\d?[.\-]\d\d?[.\-](?:19|20)?\d\d", value))
                    or name == "scanned_phone" and not re.search(r"[OIl]", value)
                    or name == "spoken_number" and _COUNTING.search(value)
                    or name == "loose_ip" and (value.count(",") not in (0, 3) or ", " in value or re.match(r"(?:127|0)\.|255", value)
                                              or re.search(r"(?i)\b(?:version|update[ds]?|upgrade[ds]?|release[ds]?|v\d[\d.]*|build)\b[^\n]{0,30}$", text[max(0, a - 45):a]))
                    or name == "extension" and re.match(r" (?:zoom|magnif|times|faster|optical|speed)", text[b:b + 10])
                    or name == "extension" and not re.search(r"(?i)(?:\b(?:desk|ext|extension|phone|call|ring|office|on call)\b[^\n]{0,20}|[,:)] ?)$", text[max(0, a - 30):a]) and not any(k == "PERSON" and 0 <= a - e <= 2 for _, e, k in seen)):
                continue
            out.append(Match(a, b, kind, 0.8, name))
    todo = list(seen)
    for _ in range(3):      # the sibling of a sibling
        new = [*_rest(text, todo)]
        out += new
        todo = [(m.start, m.end, m.entity_type) for m in new if m.kind == "same_shape"]
        if not todo:
            break
    return [m for m in out if any(not hidden[i] for i in range(m.start, m.end) if text[i].isalnum())]
