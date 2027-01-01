"""Addresses in any country's order, where the words in front say that an address follows.

"resides at 5 Harrow viaduct, Lambley", "Address: 41/118, Tamba Chowk, Kalipur, Kerala",
"delivered to Ottoline heights, Port Harlow". After such words neither a known street word nor
a postcode is needed. Without them the number, the name and a street word have to agree.
"""

import re
from typing import Iterator

from hush_engine.data.companies_database import get_companies_db

from .addresses import _CAP, _CODE, _COUNTRY, _MONTH, _NO_PLACE, _RARE, _REGION, _UNIT, _USUAL, _everyday, _read_on
from .structured import Match

# A field that holds an address, or a plain "at": then the parts must include a street and a name
_FIELD = re.compile(r"(?:[:|]\**[ \t]*\n?[ \t]*[\"']?|\b(?:at|visit|from|to|address|for [^\n,:;.]{5,40},)[ ])(?=[A-Z0-9])")
# "6 Gorse shore", "2 Tamsin village": written small, as in much of Britain and Australia. Words such as "keys" or "views" only after a cue
_SMALL = _RARE.replace("Marg|", "").lower()
_INDIAN = r"(?:Marg|Nagar|Salai|Chowk|Ganj|Zila|Vihar|Puram|Bagh|Gali|Layout|Enclave|Colony|Circle|Chauk|Street|Road|Path|Lane|Cross|Main|Phase|Society|Apartments)"
_CUE = re.compile(
    r"(?:\b(?i:resid(?:es?|ed|ing)|liv(?:es?|ed|ing)|located|situated|domiciled|headquartered|manufactured|staying|stays|dispatched|office|offices|premises|property|visit|arrived|warehouse|branch|home|house|shop|store|"
    r"residence|apartment|facility|site visit|address|service|records?|observed|payments?|team|contact us|us)\b[^.\n]{0,24}?[ ](?i:at|to)[ ](?:(?i:the )?(?i:address)[ ])?|"
    r"\b(?i:visit|(?:deliver(?:ed|y)?|ship(?:ped)?|sent|mail(?:ed)?|dispatched|return(?:ed)?)[ ]to|on its way to|covering the property at|to lease|property at|now live at|moved to)[ ]|"
    r"\b(?i:address(?:es)?(?: field| for service| of \w+| line(?: \d)?)?|location|residence|premises|shipper|consignee|ship to|bill to|deliver to|pick-?up(?: location| address)?|drop-?off(?: location| address)?)\b[\"']?\**[ ]?(?:[:|=]|\bis\b)\**[ \t]*\[?[\"']?(?:\n[ \t]*-?[ ]?)?)")
_NUMBER = r"(?:(?i:H|D|F|Plot|Door|House|Shop)\.?[ ]?(?i:No\.?)[ ]?)?\d{1,5}[A-Za-z]?(?:[/\-]\d{0,5}[A-Za-z]?)?"
_NAMED = rf"(?:(?:St|Mt|Ft)\.[ ])?{_CAP}(?:[ ](?:{_CAP}|St\.|of|upon|on|de|la|del|the|{_USUAL.lower()}|{_SMALL})(?!\w)){{0,4}}"
_PIECE = re.compile(rf"(?:(?P<sure>{_UNIT}|{_CODE}|{_REGION}[ ]{_CODE})|(?P<country>{_COUNTRY})|(?P<number>{_NUMBER})(?:[ ](?P<street>{_NAMED}))?|(?P<name>{_NAMED}))(?![\w@]|[:=]\w)")
_BETWEEN = re.compile(r"[ ]?,[ ]*\n?[ ]*|[ ](?=\d)|(?<=\d)[ ](?=[A-Z])")
_HAS_STREET = re.compile(rf"[ ](?:(?i:{_USUAL})|{_RARE}|{_SMALL}|{_INDIAN})(?:$|,|[ ])")
_STREET_LAST = re.compile(rf"[ ](?:(?i:{_USUAL})|{_RARE}|{_SMALL}|{_INDIAN})$")
_USUAL_LAST = re.compile(rf"[ ](?:{_USUAL}|{_INDIAN})$")
_ENDS = re.compile(r"[ ]*(?:$|[.,;:)\"'|\]\n*<&]|(?:and|for|in|is|with|on|since|from|to|or|as|by|has|was|until|under|agrees|dated)\b)")

_SMALL_STREET = re.compile(rf"(?<![\w$€£#.,/\-:+])\d{{1,5}}[A-Za-z]?[ ](?P<name>{_CAP}(?:[ ]{_CAP})?)[ ](?:{_SMALL})(?=[ ]*(?:$|[,.;)\n|\"'\]]))")
# "31/7, Tamba Circle, Kalipur": the number stands apart
_NUMBER_APART = re.compile(rf"(?<![\w$€£#.,/\-:+])(?:(?i:H|D|F)\.?[ ]?(?i:No)\.?[ ]?)?\d{{1,4}}[A-Z]?(?:/\d{{1,4}}[A-Z]?)?,?[ ](?P<name>{_CAP}(?:[ ]{_CAP}){{0,2}})[ ]{_INDIAN}(?!\w)")
_SLASH_CHAIN = re.compile(rf"(?<![\w$€£#.,/\-:+])\d{{1,4}}/\d{{1,4}},[ ]{_CAP}(?:[ ]{_CAP}){{0,2}},[ ]{_CAP}(?:[ ]{_CAP}){{0,2}}(?:,[ ]{_CAP}(?:[ ]{_CAP}){{0,2}})?(?![\w])")
_HOUSE_NO = re.compile(rf"(?<!\w)(?:H|D)\.?[ ]?No\.?[ ]?\d{{1,5}}[A-Z]?(?:/\d{{1,4}})?(?:,?[ ]{_CAP}(?:[ ]{_CAP}){{0,3}})?")
_TOWN = re.compile(rf"(?:^|[\n|;,])[ \t\-*•]*\**(?i:(?:city|town)(?: of \w+)?|location|place of \w+)\**[ ]?[:|]\**[ \t]*(?P<town>{_CAP}(?:[ ]{_CAP})?)(?=[ ]*(?:$|[\n|;,.]))")
_POSTCODE = re.compile(rf"\b(?i:post ?code|postal code|zip(?: ?code)?)\b[\"']?\**[ ]?[:|=]\**[ \t]*[\"']?\n?[ \t]*(?P<code>{_CODE})")
_CODE_ALONE = re.compile(rf"\b(?i:resid(?:es?|ing)|lives|living) (?i:at|in) (?P<code>{_CODE})(?=[ ]*(?:$|[.,;\n]))")


def _plain_words(value: str) -> bool:
    words = re.findall(r"[^\W\d_]{2,}", value)
    return not words or all(_everyday(w) for w in words)


def _chain(text: str, at: int, told: bool = True):
    """The parts of an address from here on: its end, or None."""
    end, pieces, number, sure, street, names, bare = at, 0, False, False, False, 0, False
    while pieces < 7:
        gap = _BETWEEN.match(text, end) if pieces else None
        m = _PIECE.match(text, gap.end() if gap else end) if gap or not pieces else None
        if not m:
            break
        value = m["street"] or m["name"] or ""
        if value and (_MONTH.match(value) or _NO_PLACE.match(value) or get_companies_db().is_company(value)):
            break
        if pieces and m["name"] and _plain_words(value) and not _HAS_STREET.search(value) and not re.fullmatch(_REGION, value):
            break
        # "residing at Lambley, 42 years old"
        if pieces and m["number"] and not m["street"] and re.match(r"[ ][a-z]", text[m.end():m.end() + 2]):
            break
        number, sure, street = number or bool(m["number"]), sure or bool(m["sure"] or m["country"]), street or bool((_HAS_STREET if told else _STREET_LAST if m["street"] or not number else _USUAL_LAST).search(value))
        names += bool(value) and not _plain_words(value)
        end, pieces, bare = m.end(), pieces + 1, bool(m["number"] and not m["street"])
        if m["country"]:
            break
    if not pieces or not _ENDS.match(text, end) or bare and pieces > 1 and not sure and not street:       # "at IP 151"
        return None
    if not told and not (names and street and pieces > 1 and (number or sure or text[at - 2:at] not in ("t ", "m ", "o "))):
        return None
    if names and (number and (pieces > 1 or street) or street and pieces > 1 or sure and pieces > 1) or number and sure and pieces > 1:
        return end
    return None


def told_addresses(text: str) -> Iterator[Match]:
    for m in _CUE.finditer(text):
        if end := _chain(text, m.end()):
            yield Match(m.end(), end, "LOCATION", 0.85, "whole_address")
    for m in _FIELD.finditer(text):
        if end := _chain(text, m.end(), told=False):
            yield Match(m.end(), end, "LOCATION", 0.85, "whole_address")
    for pattern in (_SMALL_STREET, _NUMBER_APART):
        for m in pattern.finditer(text):
            if not _plain_words(m["name"]) and not _MONTH.match(m["name"]) and not get_companies_db().is_company(m["name"]):
                yield Match(m.start(), max(m.end(), _read_on(text, m.end())[0]), "LOCATION", 0.85, "whole_address")
    for m in _SLASH_CHAIN.finditer(text):
        if not _plain_words(m.group()):
            yield Match(m.start(), max(m.end(), _read_on(text, m.end())[0]), "LOCATION", 0.85, "whole_address")
    for m in _HOUSE_NO.finditer(text):
        yield Match(m.start(), max(m.end(), _read_on(text, m.end())[0]), "LOCATION", 0.85, "whole_address")
    for m in _TOWN.finditer(text):
        if not any(_everyday(w) for w in m["town"].split()) and not get_companies_db().is_company(m["town"]):
            yield Match(*m.span("town"), "LOCATION", 0.8, "place_by_label")
    for pattern in (_POSTCODE, _CODE_ALONE):
        for m in pattern.finditer(text):
            yield Match(*m.span("code"), "LOCATION", 0.85, "place_by_label")
