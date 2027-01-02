"""National numbers of many countries, by their exact shape or by a label in the country's language.

A word boundary does not help next to Chinese or Japanese letters, which count as letters
themselves, so these patterns look only at Latin letters and digits around the number.
"""

import json
import re
from functools import lru_cache
from pathlib import Path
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

# A label in another script, at most a few signs and a word for "number", and the number. The labels are in data/number_labels.json
_FILLER = r"[^\w\n]{0,8}"
_IS = r"(?:是|为|為|如|は|が|을|를|이|가|는|은|का|है|هو|هي|DL|-)?"
_VALUES = {
    "national": r"[A-Z]{0,5}[\- ]?\d[\d\- ]{4,22}\d[\dA-Z]{0,2}|\d\d[ ]?\d\d,?[ ]?(?:№|No|номер)?[ ]?\d{6,7}",
    "case": r"[A-ZА-Я]{2,4}[ ](?:No[ ]?)?\d{6,12}|[(\[（〔]?\w[\w./\-()\[\]〔〕（）]{2,40}",
    "staff": r"(?:EID|ID|CN)[ ]\d{4,8}(?:[–\-]\d{4,8})?|(?:[0-9A-Fa-f]{2}:){3,7}[0-9A-Fa-f]{2}|\w[\w./\-]{1,40}",
    "password": r"[!-~]{6,40}", "user": r"[A-Za-z][\w.\-]{2,30}", "phone": r"(?:\+|00)?[ ]?\(?\d[\d ()\-]{5,18}\d", "account": r"[A-Z]{0,2}\d[\dA-Z\- ]{6,36}\d"}
_KINDS = {"national": ("NATIONAL_ID", "labelled_national"), "case": ("ID", "labelled_number"), "staff": ("ID", "labelled_staff"), "password": ("PASSWORD", "labelled_password"),
          "user": ("USERNAME", "labelled_username"), "phone": ("PHONE_NUMBER", "phone_after_word"), "account": ("BANK_NUMBER", "labelled_account")}
_UNIT = re.compile(r"[ ]?(?:[%€$₽¥￥₩₹元円원万萬億亿千人件个個名位份条條次张張台美岁歲年月日号건명개장회번시]|руб|тыс|млн|чел|шт|долл|евро|лет|дн|кг|км|ريال|درهم|دينار|جنيه|دولار|ألف|مليون|شخص|يوم|سنة|रुपये|रुपए|लाख|हज़ार|हजार|लोग|दिन)", re.IGNORECASE)
_A_DATE = re.compile(r"\d{1,4}([./\-])\d{1,2}\1\d{1,4}|(?:19|20)\d\d")
_SPACED = re.compile("[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


@lru_cache(maxsize=1)
def _labelled():
    with open(Path(__file__).parent.parent / "data" / "number_labels.json", encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for words in data.values():
        glued = bool(_SPACED.search(words["case"]))  # No spaces between words, or endings on them
        number = words["number"]
        counted = re.compile(f"(?:{number})", re.IGNORECASE)
        start = "" if glued else r"(?<![^\W_])(?:ال|بال|لل)?"
        for kind, value in _VALUES.items():
            # Around the label: "رقم القضية: 12", "القضية رقم 12", "案件编号：12", "дело № 12"
            pattern = rf"{start}(?P<before>(?:{number})[ _]?)?(?:{words[kind]})(?:[ _\"']{{0,2}}(?P<number>{number}))?{_FILLER}{_IS}{_FILLER}(?P<after>(?:{number}){_FILLER})?(?P<value>{value})"
            out.append((kind, glued, re.compile(pattern, 0 if glued else re.IGNORECASE), counted))
        out.append(("extension", glued, re.compile(rf"(?<=[\d)])[ ,(]{{0,3}}(?:{words['extension']})[ :]{{0,2}}\d{{2,6}}\)?(?!\w)", re.IGNORECASE), counted))
    return out


def _with_labels(text: str) -> Iterator[Match]:
    for kind, glued, pattern, number in _labelled():
        for m in pattern.finditer(text):
            if kind == "extension":
                yield Match(m.start(), m.end(), "PHONE_NUMBER", 0.9, "phone_extension")
                continue
            start, value = m.start("value"), m["value"]
            if glued and kind != "case":  # "E90234입니다", "0892号"
                value = re.match(r"[ -~]*", value).group()
            elif glued:
                value = re.match(r"[ -~]*(?:[가-힣]{1,3}\d+)?", value).group()
            value = value.rstrip(" .-/_([（〔")
            digits = sum(c.isdigit() for c in value)
            between = text[m.start():start]
            marked = bool(m["before"] or m["number"] or m["after"] or re.search(r"[:：№#=]", between) or number.search(between))
            if kind == "user":
                good = marked or bool(re.search(r"[_.\d]", value))
            elif kind == "password":
                good = (marked or digits > 1) and digits > 0 and bool(re.search(r"[A-Za-z!-/]", value)) or (marked and len(value) > 7)
            elif kind == "phone":
                good = 7 <= digits <= 15
            elif kind in ("national", "account"):
                good = digits >= 6
            else:
                good = digits >= (4 if kind == "staff" and value.isdigit() else 3) and not _A_DATE.fullmatch(value) and (marked or bool(re.search(r"\d[^\W\d]|[^\W\d]\W?\d|\d[/\-]\d", value)) and not re.search(r"\d[^\W\d]{2,}$", value))
            # "заказ 482913 отправлен", "工单482913已关闭": so many digits are no amount, if no unit follows
            if kind in ("case", "staff") and not good and digits >= (5 if kind == "staff" else 6) and not _A_DATE.fullmatch(value) and re.fullmatch(r"[\d./\-]+", value):
                good = not _UNIT.match(text, start + len(value))
            if good and value:
                yield Match(start, start + len(value), _KINDS[kind][0], 0.9, _KINDS[kind][1])


_OTHER_SHAPES = [("ID", "court_file", re.compile(pattern)) for pattern in (
    r"[(（\[〔]?(?:19|20)\d\d[)）\]〕]?[\-年]?[\u4e00-\u9fff]{1,6}\d{0,5}[\u4e00-\u9fff]{0,4}(?:民|刑|行|执|執|仲|訴|诉|破|赔|调)[\u4e00-\u9fff]{0,4}第?[ ]?\d{1,7}[号號](?:之\d)?",
    r"[\u4e00-\u9fff]{1,6}字[(（\[〔](?:19|20)\d\d[)）\]〕]第?\d{1,7}[号號]",
    r"(?<!\d)\d{2,3}年度?[\u4e00-\u9fff]{1,8}字第[ ]?\d{1,7}[号號]",
    r"(?:令和|平成|昭和)\d{1,2}年?[(（][ァ-ヶ\u4e00-\u9fff]{1,3}[)）]第?\d{1,7}号",
    r"(?<!\d)(?:19|20)\d\d(?:가합|가단|가소|고합|고단|고정|나|다|도|노|구합|구단|누|두|드합|드단|르|므|카합|카단|타경|헌마|헌가|머|차|초기|형제)\d{1,7}(?!\d)")] + [
    ("PERSON", "titled", re.compile(r"(?<!\w)(?:[Гг]-н[аую]?|[Гг]-ж[аеуи]|[Гг]осподин[а-я]?|[Гг]оспож[аеуи])[ ](?:[А-ЯЁ]\.[ ]?){0,2}[А-ЯЁ][а-яё\-]+(?:[ ][А-ЯЁ][а-яё\-]+){0,2}")),
    ("LOCATION", "address_shape", re.compile(
        r"(?<!\w)(?:(?:\d{6},[ ]?)?(?:г|с|п|ст|д|к|х|клх|пос|дер|пгт|город|село|посёлок|деревня)\.?[ ][А-ЯЁ][а-яё\-]+(?:[ \-][А-ЯЁа-яё][а-яё\-]+){0,2}(?:[ ]\([^()\n]{2,20}\))?,[ ]?)?"
        r"(?:ул|улица|пр|просп|проспект|пер|переулок|ш|шоссе|наб|набережная|бул|б-р|бульвар|алл|аллея|пл|площадь|проезд|тупик)\.?[ ][А-ЯЁ0-9][\w.\- ]{1,40},[ ]?(?:д|дом)\.?[ ]?\d{1,4}[а-яА-Я]?"
        r"(?:[/\-]\d{1,3})?(?:,?[ ](?:к|корп|корпус|стр|строение|кв|квартира|оф|офис|эт|этаж|подъезд|под)\.?[ ]?\d{1,4}(?:/\d{1,3})?){0,4}(?:,[ ]?\d{6})?(?!\d)")),
    ("LOCATION", "address_shape", re.compile(
        r"(?:北京|天津|上海|重庆|河北|山西|辽宁|吉林|黑龙江|江苏|浙江|安徽|福建|江西|山东|河南|湖北|湖南|广东|海南|四川|贵州|云南|陕西|甘肃|青海|台湾|臺灣|内蒙古|广西|西藏|宁夏|新疆|香港|澳门|臺北|台北|新北|桃園|臺中|台中|臺南|台南|高雄|新竹)"
        r"[\u4e00-\u9fff]{1,24}?(?:路|街|道|巷|胡同|弄|村|镇|鎮)[\u4e00-\u9fff]{0,6}?(?:[A-Za-z0-9\-]{1,6}[ ]?(?:号楼|號樓|号|號|座|室|楼|樓|栋|棟|单元|單元|层|層|幢|弄|巷|段|[Ff]))+(?:之\d{1,3})?(?:[ ]?\d{6}(?!\d))?")),
    ("DATE_TIME", "birth_date", re.compile(r"(?<!\d)(?:19|20)\d\d[./\-年][ ]?\d{1,2}[./\-月][ ]?\d{1,2}[日]?(?!\d)(?=出生|生于|生於|生まれ|생)")),
    ("PERSON", "titled", re.compile(r"(?<!\w)(?:السيد[ةه]?|الآنس[ةه]|الأستاذ[ةه]?|الدكتور[ةه]?|المهندس[ةه]?|الشيخ[ةه]?|الحاج[ةه]?|المحامي[ةه]?)[ ][ء-ي]{2,}(?:[ ](?:بن|بنت|أبو|ابو|آل|عبد|بنو)[ ][ء-ي]{2,}|[ ]ال[ء-ي]{3,}(?=[\s،.,:؛]|$)){0,2}(?!\w)")),
    ("PERSON", "field_person", re.compile(r"(?:(?<=التحية،)|(?<=التحية,)|(?<=شكرا،)|(?<=شكراً،)|(?<=تحياتي،))[ ]?\n?[ ]?(?P<value>[ء-ي]{2,}(?:[ ][ء-ي]{2,}){1,4})(?=[ ]*(?:\n|$))")),
    ("PERSON", "field_person", re.compile(r"(?<!\w)(?:الاسم(?: الكامل| الرباعي)?|اسم (?:المريض[ةه]?|العميل[ةه]?|الموظف[ةه]?|المستفيد[ةه]?|الطالب[ةه]?|المستلم|الأم|الأب))[\"'*]{0,3}[ ]?[:|][\"'* ]{0,4}(?P<value>[ء-ي]{2,}(?:[ ][ء-ي]{2,}){1,4})(?=[ ]*[\"'\n,،|<]|[ ]*$)")),
    ("PHONE_NUMBER", "phone_extension", re.compile(r"(?<![A-Za-z])[Ee]xt\.?[ ]?\d{2,6}(?!\w)")),
    ("ID", "spoken_digits", re.compile(r"(?<![가-힣])[일이삼사오육칠팔구공영](?:[\- ][일이삼사오육칠팔구공영]){4,15}")),
    ("USERNAME", "username_with_san", re.compile(r"(?<![\w.@])[a-z][a-z0-9]{1,20}[_.][a-z0-9_.]{1,20}(?=さん|님|君|さま|様)")),
]
_OTHER_SCRIPT = re.compile("[\u0400-\u04ff\u0600-\u06ff\u0900-\u097f\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]{2}")
_CHINESE_PASSPORT = re.compile(_L + r"(?:[EGDSP]\d{8}|E[A-HJ-NP-Z]\d{7})" + _R)
_LICENCE_PREFIX = re.compile(r"(?<![A-Za-z0-9])DL[ ]?#[ ]?[A-Z]?\d{6,12}(?![A-Za-z0-9])")


# "HID iCLASS: FC 212 — Card 61382; Wiegand: 0213861382"
_KEY = r"(?:HID|iCLASS|Seos|MIFARE|DESFire|Prox(?:Card)?|Wiegand|RFID|NFC|CSN|Facility Code|(?:Apple|Google|Samsung) (?:Wallet|Pay)|Mobile Access)"
_ACCESS = re.compile(rf"(?<![\w])(?:{_KEY}|FC(?=[ ]?\d{{2,4}}\W{{1,5}}(?:Card|CN)))(?![a-z])")
_ACCESS_PART = re.compile(rf"[ #:—–;,/()\-.]{{0,4}}(?:(?:{_KEY}|Card|Badge|UID|ID|FC|CN|No|credencial|tarjeta|cartão|carte|Karte|pas)(?![a-z])|배지|카드|徽章|卡|карта|пропуск|بطاقة|[A-Z]{{0,4}}-?\d[\dA-Fa-f:\-]{{1,30}}(?!\w))")


def access_cards(text: str) -> Iterator[Match]:
    """Cards of a building, with the words of their maker. Only for documents in other languages."""
    done = 0
    for m in _ACCESS.finditer(text):
        if m.start() < done:
            continue
        end = at = m.end()
        for _ in range(10):
            part = _ACCESS_PART.match(text, at)
            if not part:
                break
            at = part.end()
            if text[at - 1].isdigit() or sum(c.isdigit() for c in part.group()) > 2:
                end = at
        done = at
        if sum(c.isdigit() for c in text[m.end():end]) >= 4:
            yield Match(m.start(), end, "ID", 0.9, "access_card")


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
    if not _OTHER_SCRIPT.search(text):
        return
    yield from _with_labels(text)
    yield from access_cards(text)
    for entity, kind, pattern in _OTHER_SHAPES:
        for m in pattern.finditer(text):
            a, b = m.span("value") if "value" in pattern.groupindex else m.span()
            yield Match(a, b, entity, 0.9, kind)
    if re.search("护照|護照", text):
        for m in _CHINESE_PASSPORT.finditer(text):
            yield Match(m.start(), m.end(), "PASSPORT", 0.9, "passport_shape")
    for m in _LICENCE_PREFIX.finditer(text):
        yield Match(m.start(), m.end(), "DRIVERS_LICENSE", 0.9, "licence_with_prefix")
