"""National numbers of many countries, by their exact shape or by a label in the country's language.

A word boundary does not help next to Chinese or Japanese letters, which count as letters
themselves, so these patterns look only at Latin letters and digits around the number.
"""

import re
from typing import Iterator, List

from .structured import Match

_L, _R = r"(?<![A-Za-z0-9])", r"(?![A-Za-z0-9]|[.\-/]\d)"
_YMD = r"\d\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])"
_SHAPES = [(kind, re.compile(_L + pattern + _R)) for kind, pattern in [
    ("china", rf"[1-8]\d{{5}}(?:19|20){_YMD}\d{{3}}[\dXx]"),
    ("korea", rf"{_YMD}-[1-8]\d{{6}}"),
    ("mexico_person", rf"[A-Z]{{4}}{_YMD}[HMX][A-Z]{{5}}[A-Z0-9]\d"),
    ("mexico_tax", rf"[A-ZÑ&]{{3,4}}{_YMD}(?=[A-Z0-9]*[A-Z])[A-Z0-9]{{3}}"),
    ("italy", r"[A-Z]{6}\d\d[A-EHLMPRST]\d\d[A-Z]\d{3}[A-Z]"),
    ("portugal", r"\d{8}[ ]?\d[ ]?[A-Z]{2}\d"),
    ("brazil_firm", r"\d{2}\.\d{3}\.\d{3}/\d{4}-\d\d"),
    ("brazil_card", r"\d{1,2}\.\d{3}\.\d{3}-[\dXx]"),
    ("india_tax", r"[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z]"),
    ("russia_pension", r"\d{3}-\d{3}-\d{3}[ \-]\d\d"),
    ("france", r"[12][ ]\d\d[ ](?:0[1-9]|1[0-2])[ ](?:\d\d|2[AB])[ ]\d{3}[ ]\d{3}(?:[ ]\d\d)?"),
]]
_SPAIN = re.compile(_L + r"(?P<number>[XYZ]?[\- ]?\d{1,2}\.?\d{3}\.?\d{3})[\- ]?(?P<letter>[A-Z])" + _R)
_TAIWAN = re.compile(_L + r"[A-Z][1289]\d{8}" + _R)
_LETTER = {c: 10 + i for i, c in enumerate("ABCDEFGHJKLMNPQRSTUVXYWZIO")}

# A label in another script, at most a few signs, and the number
_SEP = r"[^\w\n]{0,8}(?:(?:是|为|為|:|：|رقم|номер|№|नंबर|संख्या|は|가|는|은|如|DL)[^\w\n]{0,6})?"
_LABELLED = [(kind, re.compile(label + _SEP + f"(?P<value>{value})" + _R, re.IGNORECASE)) for kind, label, value in [
    ("NATIONAL_ID", r"(?:身份证|身份證|身分證|证件|證件|統一編號|居留证|居留證|社保|健保卡?|护照|護照|通行证|通行證)(?:字號|号码|號碼|号|號|編號|编号)?", r"[A-Z]{0,2}[\- ]?\d{6,18}[\dX]?"),
    ("NATIONAL_ID", r"(?:マイナンバー|個人番号|基礎年金番号|在留カード(?:番号)?|保険証(?:番号)?|旅券(?:番号)?|パスポート(?:番号)?|免許証?(?:番号)?)", r"[A-Z]{0,2}\d{4}[\- ]?\d{3,4}(?:[\- ]?\d{1,6}){0,2}[A-Z]{0,2}"),
    ("NATIONAL_ID", r"(?:주민등록번호|외국인등록번호|납세자번호|세금 등록번호|가입자번호|건강보험번호|보험증번호|여권(?:번호)?|운전면허(?:번호|증번호)?|면허번호)", r"[A-Z]{0,2}\d{2,10}(?:[\- ]\d{2,10}){0,3}[A-Z]?\d{0,4}"),
    ("NATIONAL_ID", r"(?:паспорт[а-я]{0,3}(?: рф| гражданина рф)?|загранпаспорт[а-я]{0,3}|серия(?: и номер)?)", r"(?:серия[ ])?\d\d[ ]?\d\d(?:,?[ ]?(?:№|номер)?[ ]?)\d{6}|\d\d[ ]?№?[ ]?\d{7}"),
    ("NATIONAL_ID", r"(?:инн|снилс|огрнип|огрн|полис(?: омс)?|водительское удостоверение|в/у)", r"\d{2,4}[ \-]?\d{2,4}[ \-]?\d{2,8}(?:[ \-]\d{2,4})?"),
    ("NATIONAL_ID", r"(?:هوي[ةه](?:[ _](?:الوطني[ةه]|وطني[ةه]))?|هويت[هيكا]{1,2}(?:[ _]الوطني[ةه])?|الإقام[ةه]|إقام[ةه]|السجل المدني|الرقم القومي|الرقم الوطني|جواز(?:[ _]السفر|[ _]سفر)?|رخص[ةه] القياد[ةه])", r"[A-Z]{0,2}\d{3,4}(?:[ \-]?\d{2,7}){1,3}"),
    ("NATIONAL_ID", r"(?:आधार(?: कार्ड)?(?: नंबर| संख्या)?|aadhaar(?: number| no\.?)?|पैन(?: कार्ड)?(?: नंबर| संख्या)?|पासपोर्ट(?: नंबर| संख्या)?|मतदाता पहचान पत्र(?: संख्या)?|वोटर आईडी|ड्राइविंग लाइसेंस(?: नंबर| संख्या)?)", r"[A-Z]{0,5}\d{2,4}(?:[ \-]?\d{2,7}){1,3}[A-Z]?"),
]]
_CHINESE_PASSPORT = re.compile(_L + r"(?:[EGDSP]\d{8}|E[A-HJ-NP-Z]\d{7})" + _R)
_LICENCE_PREFIX = re.compile(r"(?<![A-Za-z0-9])DL[ ]?#[ ]?[A-Z]?\d{6,12}(?![A-Za-z0-9])")


def _taiwan(value: str) -> bool:
    n = _LETTER[value[0]]
    return (n // 10 + n % 10 * 9 + sum(int(d) * w for d, w in zip(value[1:], (8, 7, 6, 5, 4, 3, 2, 1, 1)))) % 10 == 0


def find_national_numbers(text: str) -> List[Match]:
    return list(_find(text))


def _find(text: str) -> Iterator[Match]:
    for kind, pattern in _SHAPES:
        for m in pattern.finditer(text):
            yield Match(m.start(), m.end(), "NATIONAL_ID", 0.95, "national_" + kind)
    for m in _SPAIN.finditer(text):
        digits = re.sub(r"\D", "", m["number"])
        digits = {"X": "0", "Y": "1", "Z": "2"}.get(m["number"][0], "") + digits
        if len(digits) in (7, 8) and "TRWAGMYFPDXBNJZSQVHLCKE"[int(digits) % 23] == m["letter"]:
            yield Match(m.start(), m.end(), "NATIONAL_ID", 0.95, "national_spain")
    for m in _TAIWAN.finditer(text):
        if _taiwan(m.group()):
            yield Match(m.start(), m.end(), "NATIONAL_ID", 0.9, "national_taiwan")
    if text.isascii():
        return
    for kind, pattern in _LABELLED:
        for m in pattern.finditer(text):
            yield Match(m.start("value"), m.end("value"), kind, 0.9, "labelled_national")
    if re.search("护照|護照", text):
        for m in _CHINESE_PASSPORT.finditer(text):
            yield Match(m.start(), m.end(), "PASSPORT", 0.9, "passport_shape")
    for m in _LICENCE_PREFIX.finditer(text):
        yield Match(m.start(), m.end(), "DRIVERS_LICENSE", 0.9, "licence_with_prefix")
