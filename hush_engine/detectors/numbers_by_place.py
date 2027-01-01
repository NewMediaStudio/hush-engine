"""Numbers and codes that name a case, a customer or a member of staff, in documents that are not in English.

Nobody can list all the ways to say "order number". So this works the other way round: a code is hidden for
its shape and its place, unless the words next to it say that it counts or names something ordinary: a page, a
standard, a version, an article for sale, pieces, people or kilometres. Short numbers need a word for a number,
an account, an order or a person before them. The words are in data/number_context.json.
"""

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator, List, NamedTuple, Optional, Pattern

from .free_codes import _PUBLIC_PREFIX
from .structured import Match

_BEFORE, _AFTER = 42, 24
_PART = r"[A-Za-zА-ЯЁа-яё0-9]"
_CODE = re.compile(
    r"(?<![A-Za-zА-Яа-яЁё0-9_@+=&%€$£¥\\~])(?<![0-9A-Za-z][.,:/\-])"
    r"(?:\d{2,8}(?:[ ](?:№[ ]?|[Nn][.º°o]{1,2}[ ]?)?\d{2,8}){1,5}|[A-Z]{2,6}[/\-][A-Z]{2}[ ](?:n[.º°o]{0,2}[ ]?)?\d{1,3}(?:\.?\d{3}){1,2}(?:-[\dA-Z])?|[A-ZА-ЯЁ]{2,4}[ ]\d{3,8}(?:-\d{1,2})?|(?=[A-ZА-ЯЁa-z./\-]{0,12}\d)" + _PART + r"{1,24}(?:[.\-–/_]{1,2}" + _PART + r"{1,24}){0,8})"
    r"(?![A-Za-zА-Яа-яЁё0-9_@=%€$£¥\\]|[.,:/\-][A-Za-zА-Яа-я0-9]|[ ]?[%€$£¥₽₹])")
_A_DATE = re.compile(r"\d{1,4}([./\-–])\d{1,2}\1\d{1,4}|\d{1,2}[.\-/ ][A-Za-zА-Яа-яё]{3,9}[.\-/ ]\d{2,4}|(?:19|20)\d\d(?:[/\-–](?:19|20)?\d\d)?|(?:19|20)\d\d[\-/](?:0\d|1[0-2])|\d{4}-\d\d-\d\dT\w+|(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])")
_THOUSANDS = re.compile(r"\d{1,3}(?:[. ]\d{3})+")
_RANGE = re.compile(r"(\d{1,5})[\-–/](\d{1,5})")
_VERSION = re.compile(r"[vV]?\d{1,2}(?:\.\d{1,6}){1,4}(?:[\-][a-z]+\d*)?")
_WEB = re.compile(r"(?:https?:|www\.|//)\S*$|\S*@\S*$", re.IGNORECASE)
_SCRIPTS = (("ru", "[\u0400-\u04ff]"), ("ar", "[\u0600-\u06ff]"), ("hi", "[\u0900-\u097f]"), ("ko", "[\uac00-\ud7af]"), ("ja", "[\u3040-\u30ff]"), ("zh", "[\u4e00-\u9fff]"))
# "- Crachá: 61382", "<code>61382</code>", "Badge | 61382": one value after a short label
_FIELD = re.compile(r"(?:^|[|{,;>])[\-–•*\"' ]{0,4}(?:[^\W\d_][^\n:|=<>.!?。！？]{1,38}?[\"'* ]{0,3}(?:[:：|=>]|[ ][\-–—][ ])|<[^<>]{2,30}>)[\"'*“„ ]{0,4}$")
# "subtotal": 52496, "duration_seconds": 3241, postcodes (a part of the address, or nobody's)
_COUNTED = re.compile(r"(?i:total\w*|\w*price|\w*amount\w*|\w*seconds|\w*count|\w*limit\w*|\w*size|\w*score|\w*version|\w*port|\w*post(?:al|leit)?[ _-]?(?:code|zahl)|zip\w*|cep|c\.?p\.?|(?:c[óo]digo|code|codice)[ _]postale?|почтовый индекс|индекс|[^\W_]*[ _]?البريدي|पिन(?: ?कोड)?|邮编|邮政编码|郵遞區號|郵便番号|〒|우편번호|score|puntuaci[óo]n|punteggio|pontua[çc][ãa]o)[\"'*]{0,3}[ ]?[:：=|]?[ ]?[\"'*]{0,3}$")
_DECIMAL = re.compile(r"\d+\.\d\d|(?:\d{1,3}\.){3}\d{1,3}")
_ACT = re.compile(r"\d{1,3}/(?:19|20)\d\d|(?:19|20)\d\d/\d{1,4}")  # "Ley 3/2015", "(UE) 2016/679"
_ALONE = r"[\"'”»)*\]|]*[ ]?(?:$|[\n.;,!?。，；！？、|<)\"”»،؛।])"  # Nothing follows that it could count


class _Words(NamedTuple):
    named: Pattern  # A word for a number or for what has one, a few words before
    next_to: Pattern  # The same, with nothing but signs and a small word between
    readable: Pattern
    unit: Pattern
    user: Pattern
    for_sale: Pattern


@lru_cache(maxsize=1)
def _context():
    with open(Path(__file__).parent.parent / "data" / "number_context.json", encoding="utf-8") as f:
        data = json.load(f)
    out = {}
    for code, d in data.items():
        glued = code in ("zh", "ja", "ko")
        start, end = ("", "") if glued else (r"(?<![^\W_])", r"(?![^\W\d_])")
        signs = r"[\"'”»)*\]|:：=#№ \-–>(\[「『【]{0,6}"
        small = r"" if glued else r"(?:[^\W\d_]{1,3}\.?[ ]){0,2}"
        is_ = r"(?:是|为|為|は|が|の|은|는|이|가|을|를)?" if glued else ""
        words = f"{start}(?:{d['number_words']}){end}"
        out[code] = _Words(
            re.compile(words, re.IGNORECASE), re.compile(rf"{words}{signs}{is_}{signs}{small}[#№(\"'“]?$", re.IGNORECASE),
            re.compile(rf"{start}(?:{d['readable']}|{d['amounts']}|n\.?[ºo°] de s[ée]rie|ISO(?:/IEC)?|IEC|EN|DIN|ГОСТ|ABNT|ANSI|IEEE|RFC){end}[\"'*]{{0,2}}[ ]?(?:[^\W\d_]{{1,3}}\.?[ ]|n\.?[ºo°][ ]?|№[ ]?|رقم[ ])?[:#(]?[ ]?$", re.IGNORECASE),
            re.compile(rf"[ ]?(?:{d['units']})", re.IGNORECASE),
            re.compile(rf"{start}(?:{d['user_words']})(?![a-z]){signs}{is_}{signs}{small}[\"'“„]?$", re.IGNORECASE),
            re.compile(rf"{start}(?:{d['for_sale']}){end}{signs}$", re.IGNORECASE))
    return out


@lru_cache(maxsize=8)
def document_language(text: str) -> Optional[str]:
    """The language whose words to use, None for English."""
    from .own_words import language_of
    if not text.isascii():
        latin = len(re.findall("[A-Za-zÀ-ɏ]", text))
        counts = {code: len(re.findall(script, text)) for code, script in _SCRIPTS}
        if counts["ja"] * 8 > counts["zh"]:
            counts["ja"] += counts.pop("zh")
        code = max(counts, key=counts.get)
        if counts[code] * (3 if code in ("zh", "ja", "ko") else 1) * 3 > latin:
            return code
    found = language_of(text)
    return found.code if found else None


def ordinary_code_here(entity, text: str) -> bool:
    """"Het model XR-4821", "型号XR-4821": a code with the shape of a case number names a thing for sale."""
    if entity.entity_type != "ID" or (entity.pattern_name or "") not in ("", "code_shape", "mentioned", "same_again", "labelled_number", "rest_of_code", "labelled_unique"):
        return False
    words = _context().get(document_language(text) or "")
    return bool(words and words.for_sale.search(re.sub(r"[A-Za-z0-9]{1,8}[\-./]$", "", text[max(0, entity.start - _BEFORE):entity.start])))


def numbers_by_place(text: str, found: Iterable = ()) -> List[Match]:
    """"found" are the detections so far: of a code that is covered in part, the rest is hidden too."""
    code = document_language(text)
    words = _context().get(code) if code else None
    covered = bytearray(len(text) + 1)
    for x in found if words else ():
        if x.entity_type in _NUMBERS:
            covered[x.start:x.end] = b"\1" * (x.end - x.start)
    return [*_find(text, words, code, covered), *_user_names(text, words, code)] if words else []


_HANDLE = re.compile(r"(?<![A-Za-z0-9А-Яа-я@./\-:_$%&=])@?[a-z]{2,20}(?:[._][a-z]{1,20}){0,2}[._]?\d{0,6}(?![A-Za-z0-9_@(=]|[.\-/:][A-Za-z0-9]|[\"'][ ]?:)")


def _user_names(text: str, words: _Words, code: str) -> Iterator[Match]:
    """"вошёл как rkolv61", "她的账号叫rkolv_61": a name in small letters after a word for an account."""
    from .name_evidence import _ordinary_words, get_names_database
    from .own_words import _languages
    names, english, own = get_names_database(), _ordinary_words(), _languages().get(code)
    for m in _HANDLE.finditer(text):
        value = m.group()
        parts = [p for p in re.findall("[a-z]+", value) if len(p) > 1]
        marked = bool(re.search(r"[\d_.]", value.strip(".")))
        if not marked and len(value) < 5 or all(p in english or own and (p in own.ordinary or p in own.small) for p in parts):
            continue
        line = text.rfind("\n", max(0, m.start() - _BEFORE), m.start()) + 1
        before = text[max(line, m.start() - _BEFORE):m.start()]
        if words.user.search(before) and (marked or not own or before[-1:] in ":=\"'") or marked and any(len(p) > 3 and p not in english and names.is_name(p.capitalize()) for p in parts):
            yield Match(m.start(), m.start() + len(value.rstrip("._")), "USERNAME", 0.9, "user_name_by_place")


def _small_word(text: str, code: str) -> bool:
    from .own_words import _languages
    language, word = _languages().get(code), re.match(r"[ ]([^\W\d_]+)", text)
    return bool(word and language and word.group(1) in language.small)


_NUMBERS = {"ID", "NATIONAL_ID", "SSN", "CREDENTIAL", "PASSPORT", "BANK_NUMBER", "CREDIT_CARD", "VEHICLE", "MEDICAL", "DRIVERS_LICENSE", "DEVICE_ID", "PHONE_NUMBER"}


def _find(text: str, words: _Words, code: str, covered: bytearray) -> Iterator[Match]:
    for m in _CODE.finditer(text):
        value = m.group()
        digits = sum(c.isdigit() for c in value)
        letters = len(re.findall("[A-ZА-ЯЁ]", value))
        if digits < (3 if letters > 1 else 4) or len(value) > 48 or _A_DATE.fullmatch(value) or _DECIMAL.fullmatch(value) or _PUBLIC_PREFIX.match(value):
            continue
        line = text.rfind("\n", max(0, m.start() - _BEFORE), m.start()) + 1
        before = text[max(line, m.start() - _BEFORE):m.start()]
        after = text[m.end():m.end() + _AFTER]
        if words.readable.search(before) or _COUNTED.search(before) or _WEB.search(before):
            continue
        if (head := re.match(r"[A-ZА-ЯЁ]{2,4}[ ]", value)) and words.readable.search(before + head.group()):
            continue
        alone = bool(re.match(_ALONE, after))
        field = alone and bool(_FIELD.search(before))
        if 0 < sum(covered[m.start():m.end()]) < len(value):
            yield Match(m.start(), m.end(), "ID", 0.9, "rest_of_number")
            continue
        beside = bool(words.next_to.search(before))
        plain = value.isdigit()
        unit = words.unit.match(after)
        if digits < 4 and not ((beside or field) and re.fullmatch(r"[A-Z\d\- ]{5,9}", value)):
            continue
        if _THOUSANDS.fullmatch(value) or _VERSION.fullmatch(value):
            good = beside and not unit
        elif " " in value and value[0].isdigit():
            good = (digits >= 8 or beside or field) and not unit
        elif " " in value:
            good = (beside or field or digits >= (4 if re.match("[A-Z]+[/\\-]", value) else 6)) and not unit  # "OAB/CE 61.382"
        elif plain:
            round_number = value.endswith("000")
            if unit and not (beside and digits >= 6):
                good = False
            elif digits >= 7:
                good = beside or not round_number
            elif beside:
                # "Сотрудников: 1250": a count of them, unless a sign or a word for a number comes first
                counted = digits < 6 and value.endswith("0") and not re.search(("" if digits < 5 else "[:：=|]|") + r"[#№º°]|[Nn]r?\.[ ]?$|номер|رقم|नंबर|संख्या|号|號", before[-8:])
                good = not counted and (not round_number or digits > 5)
            else:
                named = bool(words.named.search(before))
                good = not round_number and (digits == 6 or field or digits == 5 and named and (alone or _small_word(after, code)))
        elif value.upper() != value and not re.search("[A-ZА-ЯЁ]", value):
            good = beside and digits >= 5  # "4821kg", "anna4821"
        elif _ACT.fullmatch(value):
            good = beside
        elif (r := _RANGE.fullmatch(value)):
            good = beside or max(map(len, r.groups())) >= 4 and len(r[1]) != len(r[2]) and not unit
        else:
            good = digits >= (4 if len(re.findall(r"[\-/_.]", value)) > 1 else 6) or beside or field or bool(words.named.search(before))
        if good:
            yield Match(m.start(), m.end(), "ID", 0.9, "number_by_place")
