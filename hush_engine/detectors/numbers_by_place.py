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
# "ع-61382", "2031/ق/6138": letters of the script inside the code
_ARABIC_CODE = re.compile(r"(?<![\u0621-\u064aA-Za-z0-9_])(?<![0-9][.,:/\-])(?:(?:[\u0621-\u064a]{1,5}[.\-–/]{1,2}){1,3}(?=[0-9])|(?=[0-9]{1,10}[.\-–/]{1,2}[\u0621-\u064a0-9])|[\u0621-\u064a]{2,20}(?=[0-9]{4}))"
                          r"[0-9]{1,12}(?:[.\-–/]{1,2}(?:[0-9]{1,12}|[\u0621-\u064a]{1,5}(?![\u0621-\u064a]))){0,5}(?:[\u0621-\u064a]{2,20}(?<=[0-9][\u0621-\u064a]{2})[\u0621-\u064a]{0,18})?(?![A-Za-z0-9\u0621-\u064a_]|[.,:/\-][A-Za-z0-9])")
_ARABIC_DATE = re.compile(r"[0-9]{1,2}[.\-–/][\u0621-\u064a]{3,5}[.\-–/][0-9]{2,4}|[\u0621-\u064a]{2,20}(?:1[34]|19|20)[0-9]{2}|(?:[0-9]{1,2}[.\-–/]){0,2}[0-9]{4}(?:هـ?|م)")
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
_DECIMAL = re.compile(r"\d{1,3}\.\d{1,2}[\-–]\d{1,3}\.\d{1,2}|(?:19|20)\d\d-\d|\d+\.\d\d|(?:\d{1,3}\.){3}\d{1,3}")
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
    return [*_find(text, words, code, covered), *(_arabic_codes(text, words) if code == "ar" else ()), *_user_names(text, words, code)] if words else []


def _arabic_codes(text: str, words: _Words) -> Iterator[Match]:
    for m in _ARABIC_CODE.finditer(text):
        value = m.group()
        if sum(c.isdigit() for c in value) < 4 or not re.search("[\u0621-\u064a]", value) or _ARABIC_DATE.fullmatch(value):
            continue
        if not words.readable.search(text[max(0, m.start() - _BEFORE):m.start()]):
            yield Match(m.start(), m.end(), "ID", 0.9, "number_by_place")


_HANDLE = re.compile(r"(?<![A-Za-z0-9А-Яа-я@./\\\-:_$%&=#])@?[A-Za-z][a-z]{1,20}(?:[A-Z][a-z]{1,20})?(?:[._\-][A-Za-z]?[a-z]{0,20}){0,2}[._]?\d{0,6}(?![A-Za-z0-9_@(=]|[.\-/:][A-Za-z0-9]|[\"'][ ]?:)")
# Programs, platforms and file words in Latin letters, in a text in another script
_TECHNICAL = frozenset("nginx mysql redis docker kubectl kubernetes github gitlab wechat weixin alipay zhifubao taobao tmall douyin weibo bilibili zhihu baidu tencent huawei xiaomi alibaba aliyun android iphone ipad webhook localhost "
                       "async await json yaml html xml csv npm wifi postgres postgresql mongodb kafka linux ubuntu debian centos macos windows python javascript typescript golang numpy pandas pytorch tensorflow spark hadoop jenkins ansible "
                       "terraform grafana prometheus elasticsearch kibana excel powerpoint youtube facebook instagram whatsapp telegram tiktok linkedin twitter zoom slack notion jira confluence dingtalk feishu lark naver kakao kakaotalk "
                       "yandex vkontakte samsung chatgpt openai claude gemini deepseek qwen doubao gmail outlook hotmail admin root config readme changelog middleware frontend backend timestamp datetime username userid hostname".split())
_SYLLABLE = (r"(?:[zcs]h?(?:uang|uai|uan|ang|eng|ong|ai|an|ao|ei|en|ou|ua|ui|un|uo|a|e|i|u)|[bpmf](?:iao|ian|ing|ang|eng|ai|an|ao|ei|en|ie|in|ou|a|i|o|u)|[dtnl](?:iang|iao|ian|ing|uan|ang|eng|ong|ai|an|ao|ei|en|ia|ie|in|iu|ou|ui|un|uo|ue|a|e|i|u)|"
             r"[gkh](?:uang|uai|uan|ang|eng|ong|ai|an|ao|ei|en|ou|ua|ui|un|uo|a|e|u)|[jqx](?:iang|iong|iao|ian|ing|uan|ia|ie|in|iu|ue|un|i|u)|r(?:uan|ang|eng|ong|an|ao|en|ou|ui|un|uo|e|i|u)|y(?:ang|ing|ong|uan|an|ao|in|ou|ue|un|a|e|i|u)|w(?:ang|eng|ai|an|ei|en|a|o|u)|an|en|ao|ai|e)")
_PINYIN = re.compile(r"(?:zhang|wang|li|liu|chen|yang|huang|zhao|zhou|wu|xu|sun|ma|zhu|hu|guo|he|lin|gao|luo|zheng|liang|xie|song|tang|deng|han|feng|cao|peng|zeng|xiao|tian|dong|pan|yuan|cai|jiang|yu|du|ye|cheng|wei|su|lu|ding|ren|lv|yao|shen|zhong|tan|fan|shi|"
                     r"liao|jia|xia|fu|fang|zou|xiong|bai|meng|qin|qiu|hou|yin|xue|yan|lei|duan|long|tao|hao|kong|mao|shao|wan|qian|gu|lai|gong|ruan|ou|mo)(?=.{3})" + _SYLLABLE + r"{1,2}")
_NAMES_ACCOUNT_AFTER = {
    "zh": "登录|登入|登陸|注册|註冊|发布|發布|发帖|评论|評論|回复|回覆|点赞|关注|的(?:主页|账号|帳號|微博|微信|朋友圈|帖子|头像|个人)", "ja": "さん|様|氏|でログイン|が投稿|のアカウント|のプロフィール|をフォロー", "ko": "님|으로 로그인|로 로그인|의 계정|의 프로필|이 작성|가 작성|을 팔로우|를 팔로우",
    "ru": " (?:написал|опубликовал|вошёл|вошел|ответил|оставил)", "ar": " (?:نشر|كتب|علق|سجل الدخول)", "hi": " (?:ने|के प्रोफ़ाइल|की प्रोफ़ाइल|से लॉगिन)"}


def _user_names(text: str, words: _Words, code: str) -> Iterator[Match]:
    """"вошёл как rkolv61", "她的账号叫rkolv_61": a name in small letters after a word for an account."""
    from .free_codes import _glued
    from .name_evidence import _ordinary_words, get_names_database
    from .own_words import _languages
    names, english, own = get_names_database(), _ordinary_words(), _languages().get(code)
    follows = re.compile(_NAMES_ACCOUNT_AFTER[code]) if code in _NAMES_ACCOUNT_AFTER else None
    for m in _HANDLE.finditer(text):
        value = m.group().rstrip("._-")
        parts = [p for p in re.findall("[a-z]+", re.sub("(?<=[a-z])(?=[A-Z])", " ", value).lower()) if len(p) > 1]
        marked = bool(re.search(r"[\d_.@]", value))
        small = value == value.lower()
        if not parts or not marked and len(value) < 5 or all(p in english or p in _TECHNICAL or own and (p in own.ordinary or p in own.small) for p in parts):
            continue
        line = text.rfind("\n", max(0, m.start() - _BEFORE), m.start()) + 1
        before = text[max(line, m.start() - _BEFORE):m.start()]
        if words.user.search(before) and (marked or small and not own or small and before[-1:] in ":=\"'"):
            good = True
        elif marked and small and any(len(p) > 3 and p not in english and names.is_name(p.capitalize()) for p in parts):
            good = True
        elif own or any(p in _TECHNICAL for p in parts):
            good = False
        elif follows and follows.match(text, m.start() + len(value)):
            good = marked or len(value) > 5 and (small or len(parts) > 1)
        else:
            longest = max(parts, key=len)
            by_name = longest not in english and not _a_city(longest) and bool(_PINYIN.fullmatch(longest) or len(longest) > 7 and _glued(longest) == "full")
            # "rkolvani61" in a Chinese text: no word of any language, with digits behind it
            good = by_name and (small or marked) or small and len(longest) > 4 and longest not in english and bool(re.search(r"[a-z]\d{2,6}$|[a-z]_[a-z]*\d{2,6}$", value))
        if good:
            yield Match(m.start(), m.start() + len(value), "USERNAME", 0.9, "user_name_by_place")


@lru_cache(maxsize=4096)
def _a_city(word: str) -> bool:
    from hush_engine.data.cities_database import get_cities_db
    return get_cities_db().is_city(word.capitalize())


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
            a_range = len(r[1]) == len(r[2]) and int(r[1]) < int(r[2])
            good = beside or not a_range and (field and digits > 4 or max(map(len, r.groups())) >= 4 and not unit)
        else:
            good = digits >= (4 if len(re.findall(r"[\-/_.]", value)) > 1 else 6) or beside or field or bool(words.named.search(before))
        if good:
            yield Match(m.start(), m.end(), "ID", 0.9, "number_by_place")
