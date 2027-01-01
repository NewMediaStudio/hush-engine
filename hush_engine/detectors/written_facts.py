"""Dates, times and amounts as people write them in twelve languages besides English.

English hides "5 March 2031", "March 2031", "5 March", "10:30" and "$4,250.00", and the same facts are
hidden in Spanish, Portuguese, French, Italian, German, Dutch, Russian, Arabic, Hindi, Chinese, Japanese
and Korean. What English leaves readable stays readable here too: a year, a month or a weekday alone,
how long something took, and opening hours such as 10:30-18:00.
"""
import re
from typing import Iterator, List, Tuple

from .structured import Match

Span = Tuple[int, int]

_HAN, _HANGUL = "\u3400-\u9fff々", "\uac00-\ud7a3"
_OTHER = f"\u0400-\u052f\u0620-\u06ff\u0900-\u0963\u0970-\u097f\u3041-\u30ff{_HAN}{_HANGUL}"

_LATIN = {
    "es": "enero febrero marzo abril mayo junio julio agosto septiembre setiembre octubre noviembre diciembre",
    "pt": "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro",
    "fr": "janvier février fevrier mars avril mai juin juillet août aout septembre octobre novembre décembre decembre",
    "it": "gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre",
    "de": "Januar Jänner Februar Feber März Maerz April Mai Juni Juli August September Oktober November Dezember",
    "nl": "januari februari maart april mei juni juli augustus september oktober november december",
}
_SLAVIC = (r"(?:[Яя]нвар[ьяеё]|[Фф]еврал[ьяе]|[Мм]арт[ае]?|[Аа]прел[ьяе]|[Мм]а[йяе]|[Ии]юн[ьяе]|[Ии]юл[ьяе]|[Аа]вгуст[ае]?|[Сс]ентябр[ьяе]|[Оо]ктябр[ьяе]|[Нн]оябр[ьяе]|[Дд]екабр[ьяе]|"
           r"січ(?:ень|ня|ні)|лют(?:ий|ого|ому)|берез(?:ень|ня|ні)|квіт(?:ень|ня|ні)|трав(?:ень|ня|ні)|черв(?:ень|ня|ні)|лип(?:ень|ня|ні)|серп(?:ень|ня|ні)|верес(?:ень|ня|ні)|жовт(?:ень|ня|ні)|листопад[аі]?|груд(?:ень|ня|ні))")
_ARABIC = (r"(?:يناير|فبراير|مارس|أبريل|ابريل|إبريل|مايو|يونيو|يونيه|يوليو|يوليه|أغسطس|اغسطس|سبتمبر|أكتوبر|اكتوبر|نوفمبر|ديسمبر|كانون الثاني|كانون الأول|شباط|آذار|نيسان|أيار|حزيران|تموز|آب|أيلول|تشرين الأول|تشرين الثاني|"
           r"جانفي|فيفري|أفريل|ماي|جوان|جويلية|أوت|محرم|صفر|ربيع الأول|ربيع الثاني|ربيع الآخر|جمادى الأولى|جمادى الآخرة|جمادى الثانية|رجب|شعبان|رمضان|شوال|ذو القعدة|ذي القعدة|ذو الحجة|ذي الحجة)")
_HINDI = r"(?:जनवरी|फ़रवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|सितम्बर|अक्टूबर|अक्तूबर|नवंबर|नवम्बर|दिसंबर|दिसम्बर)"

_WORDS = sorted({w for words in _LATIN.values() for w in words.split()}, key=len, reverse=True)
_MONTH = "(?:" + "|".join(w if w[0].isupper() else f"{w}|{w.capitalize()}|{w.upper()}" for w in _WORDS) + ")"
# "Mars 2031" is also a planet's year in an English text, so this one needs the small letter or a day
_MONTH_OF_YEAR = "(?:" + "|".join("mars" if w == "mars" else w if w[0].isupper() else f"{w}|{w.capitalize()}" for w in _WORDS) + ")"
_DAY = r"(?<![\w.,/:\-])(?:0?[1-9]|[12]\d|3[01])"
_YEAR = r"(?:1[5-9]|2[01])\d{2}(?!\d)"
_ERA = r"(?:民國|民国|明治|大正|昭和|平成|令和)"
_HD = r"[〇零一二三四五六七八九十百元]"

_DATES = [re.compile(p) for p in (
    rf"{_DAY}(?:\.|º|°|ª|er|ère|\.º)?[ ](?:de[ ]|di[ ])?{_MONTH}(?!\w)(?:,?[ ](?:de[ ]|del[ ]|do[ ])?{_YEAR})?",
    rf"(?<!\w){_MONTH_OF_YEAR}[ ](?:de[ ]|del[ ]|do[ ])?{_YEAR}",
    rf"{_DAY}(?:-?(?:го|е|ого))?[ ]{_SLAVIC}(?!\w)(?:[ ]\d{{4}}(?!\d)(?:[ ]?(?:года|году|год|року|г\.|р\.|г)(?!\w))?)?",
    rf"(?<!\w){_SLAVIC}[ ]{_YEAR}(?:[ ]?(?:года|году|год|року|г\.|р\.|г)(?!\w))?",
    rf"(?<!\d)(?:0?[1-9]|[12]\d|3[01])[ ](?:من )?{_ARABIC}(?!\w)(?:[،,]?[ ](?:سنة |عام |من عام )?\d{{4}}(?!\d)(?:[ ]?(?:هـ|م)(?!\w))?)?",
    rf"(?<!\w){_ARABIC}[ ](?:سنة |عام )?\d{{4}}(?!\d)(?:[ ]?(?:هـ|م)(?!\w))?",
    rf"(?<!\d)(?:0?[1-9]|[12]\d|3[01])[ ]{_HINDI}(?![\u0900-\u097f])(?:,?[ ](?:सन )?\d{{4}}(?!\d))?",
    rf"(?<![\u0900-\u097f]){_HINDI},?[ ]\d{{4}}(?!\d)",
    rf"(?:{_ERA}[ ]?)?(?<!\d)\d{{1,4}}[ ]?年[ ]?\d{{1,2}}[ ]?月(?:[ ]?\d{{1,2}}[ ]?[日號号])?(?!間|间)",
    rf"(?:{_ERA}[ ]?)?{_HD}{{1,6}}年{_HD}{{1,3}}月(?:{_HD}{{1,3}}[日號号])?",
    r"(?<!\d)\d{1,2}[ ]?月[ ]?\d{1,2}[ ]?[日號号]",
    r"(?<!\d)\d{2,4}[ ]?년[ ]?\d{1,2}[ ]?월(?:[ ]?\d{1,2}[ ]?일)?(?!간)",
    r"(?<!\d)\d{1,2}[ ]?월[ ]?\d{1,2}[ ]?일(?!간)")]

# Numbers that touch a Chinese or Korean word have no word edge, so the general rules miss them
_CLOCK = r"(?<![\d:.,/])(?:[01]?\d|2[0-4]):[0-5]\d(?::[0-5]\d(?:[.,]\d{1,6})?)?(?![\d:%])"
_ZONE = r"(?:[ ]?[AaPp]\.?[ ]?[Mm]\b\.?)?(?:Z|[ ]?(?:UTC|GMT|[A-Z]{2,3}T|МСК)(?![A-Za-z])(?:[+\-]\d{1,2}(?::?\d{2})?)?|[ ]?[+\-]\d{2}:?\d{2}(?!\d))?"
_NUMERIC = re.compile(rf"(?<![\d./\-])(?:(?:1[5-9]|2[01]|1[34])\d{{2}}([/.\-])(?:0?[1-9]|1[0-2])\1(?:0?[1-9]|[12]\d|3[01])|(?:0?[1-9]|[12]\d|3[01])([/.\-])(?:0?[1-9]|[12]\d|3[01])\2\d{{4}})(?!\d|[/.\-]\d)(?:[T ]{_CLOCK}{_ZONE})?")
_PART = r"(?:上午|下午|早上|清晨|晚上|中午|凌晨|傍晚|午前|午後|深夜|夜|오전|오후|새벽|저녁|아침|밤|सुबह|शाम|दोपहर|रात)"
_AFTER = r"(?:[ ](?:Uhr|утра|дня|вечера|ночи|صباحا|صباحاً|مساء|مساءً|ظهرا|ظهراً|ص|م|बजे|a\. ?m\.|p\. ?m\.)(?!\w))"
_TIMES = [re.compile(p) for p in (
    rf"(?:{_PART}[ ]?(?:के )?)?{_CLOCK}{_ZONE}{_AFTER}?",
    rf"(?:{_PART}[ ]?)(?:\d{{1,2}}|{_HD}{{1,3}})[ ]?[点點時时시](?:[ ]?(?:(?:\d{{1,2}}|{_HD}{{1,3}})[ ]?[分분]|半|반))?(?!間|间|간)",
    r"(?<!\d)\d{1,2}[ ]?[点點時时시][ ]?(?:\d{1,2}[ ]?[分분]|半(?!天|年)|반)(?!間|间|간)",
    r"(?<![\d.])(?:[01]?\d|2[0-3])時(?!間|点|給|代|期)",
    r"(?:الساعة )(?:[01]?\d|2[0-3])(?![\d.:])(?: (?:صباحا|صباحاً|مساء|مساءً|ظهرا|ظهراً)(?!\w))?",
    r"(?:(?:सुबह|शाम|दोपहर|रात) (?:के )?)?(?<!\d)\d{1,2} बजे",
    r"(?<!\d)\d{1,2}(?: часов| часа| час)? (?:утра|вечера|ночи)(?!\w)", r"(?<!\d)\d{1,2} часа? дня(?!\w)",
    r"(?<![\w:.,])(?:[01]?\d|2[0-3])(?:[:.][0-5]\d)? (?:Uhr|uur)(?!\w)(?: [0-5]\d(?!\d))?",
    r"(?<![\w:.,])(?:[01]?\d|2[0-3])[ ]?h[ ]?[0-5]\d(?!\w)",
    r"(?<![\w:.,])(?:1[0-2]|0?[1-9])(?::[0-5]\d)? [ap]\. ?m\.")]
_OPENING = re.compile(rf"{_CLOCK}[ ]?(?:-|–|—|~|〜|～|至|到|から|부터|до|إلى|حتى|से|a|à|bis|tot|alle|às)[ ]?(?:の)?{_CLOCK}(?![ ]?[AaPp]\.?[Mm])")

_NUMBER = r"(?:\d{1,3}(?:[.,'’ \u00a0\u202f]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)(?!\d)"
_LARGE = r"(?:[ ]?(?:[百千]?[万萬億亿兆]|[백천]?[만억조]|тыс\.|млн\.?|млрд\.?|लाख|करोड़|हज़ार|हजार|ألف|مليون))*"
_AMOUNTS = [re.compile(p) for p in (
    rf"(?<![A-Za-z0-9$])(?:(?:NT|HK|US|CA|AU|MX|CO|AR|A|C|S|R)?\$|[€£¥₩₽₹₺₫]|RMB|CNY|JPY|KRW|Rs\.?|रु\.?)[ ]?{_NUMBER}{_LARGE}",
    r"(?<![\w.,$€£¥₩₽₹])\d{1,3}(?:[.,'’ \u00a0\u202f]\d{3})*(?:[.,]\d{1,2})?[ ]?[€£₽₹₩](?!\w)", r"(?<![\w.,$€£¥₩₽₹])\d{4,}(?:[.,]\d{1,2})?[ ]?[€£₽₹₩](?!\w)",
    rf"(?<![\d.,]){_NUMBER}{_LARGE}[ ]?(?:美元|歐元|欧元|港幣|港币|人民币|日元|元|圓|圆|塊錢|块钱|円)(?![旦宵素気高安])", rf"(?<![\d.,]){_NUMBER}{_LARGE}[ ]?원(?=[^{_HANGUL}]|$|은|는|이|을|를|의|에|정|입|으|만|과|씩)",
    rf"(?<![\d.,]){_NUMBER}{_LARGE}[ ]?(?:руб(?:\.|л(?:ей|я|ь|ях|ями|ям))?|р\.|грн\.?|гривен|гривн[іяы])(?!\w)",
    rf"(?<![\d.,]){_NUMBER}{_LARGE}[ ]?(?:ريالا?ً?|درهما?ً?|دينارا?ً?|جنيها?ً?|ر\.س\.?|د\.إ\.?|ج\.م\.?|دولارا?ً?|يورو)(?![\u0620-\u06ff])", rf"(?<![\d.,]){_NUMBER}{_LARGE}[ ]?(?:रुपये|रुपए|रुपया|रूपये|रु\.?)(?![\u0900-\u097f])")]


def _mostly_other(text: str) -> bool:
    return 3 * len(re.findall(f"[{_OTHER}]", text)) >= sum(c.isalpha() for c in text) > 0


def written_facts(text: str) -> List[Match]:
    """Dates, times and amounts. Bare numbers in a text in Latin letters are left to the general rules."""
    if not re.search(rf"\d|{_HD}月", text):
        return []
    other = _mostly_other(text)
    found: List[Match] = []

    def take(pattern: "re.Pattern", entity: str, score: float, kind: str, anywhere: bool) -> Iterator[Match]:
        for m in pattern.finditer(text):
            beside = re.search(f"[{_OTHER}]", text[max(0, m.start() - 1):m.end() + 1])
            if anywhere or other or beside:
                yield Match(m.start(), m.end(), entity, score, kind)

    for pattern in _DATES:
        found += take(pattern, "DATE_TIME", 0.9, "written_date", True)
    found += take(_NUMERIC, "DATE_TIME", 0.9, "written_date", False)
    hours = [m.span() for m in _OPENING.finditer(text)]
    for i, pattern in enumerate(_TIMES):
        found += [m for m in take(pattern, "DATE_TIME", 0.9, "written_time", i > 7) if not any(a <= m.start and m.end <= b for a, b in hours)]
    for i, pattern in enumerate(_AMOUNTS):
        found += take(pattern, "FINANCIAL", 0.97, "written_amount", i in (1, 2))
    if not other:
        # "€ 4.250,00" and "R$ 4.250,00", with the comma where English has a point
        found += [Match(*m.span(), "FINANCIAL", 0.97, "written_amount") for m in _AMOUNTS[0].finditer(text) if re.search(r",\d{2}$|[.'’ \u00a0\u202f]\d{3}$", m.group())]
    return found
