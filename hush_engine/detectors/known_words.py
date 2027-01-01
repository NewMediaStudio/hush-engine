"""Places and names that the engine has on a list, wherever they stand, and values told by a single label.

Runs last, and only on what nothing else found. A country, a state or a city says where somebody lives
or what a record is about, also without a street beside it: "Country of Origin: Norway", "residents of Chile".
"""

import re
from functools import lru_cache
from typing import Iterator, List, Tuple

from .structured import Match

_REGIONS = (
    "Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|"
    "Missouri|Montana|Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode Island|South Carolina|South Dakota|Tennessee|Texas|Utah|"
    "Vermont|Virginia|West Virginia|Wisconsin|Wyoming|Washington|Georgia|"
    "Ontario|Quebec|Québec|British Columbia|Alberta|Manitoba|Saskatchewan|Nova Scotia|New Brunswick|Newfoundland and Labrador|Newfoundland|Labrador|Prince Edward Island|Yukon|Nunavut|Northwest Territories|"
    "Queensland|New South Wales|Tasmania|South Australia|Western Australia|Northern Territory|Australian Capital Territory|"
    "Punjab|Maharashtra|Karnataka|Kerala|Tamil Nadu|Gujarat|Rajasthan|Uttar Pradesh|Madhya Pradesh|Andhra Pradesh|Telangana|West Bengal|Bihar|Odisha|Haryana|Assam|Jharkhand|Chhattisgarh|Uttarakhand|Himachal Pradesh|Goa|"
    "Bavaria|Saxony|Lower Saxony|Hesse|Thuringia|Brandenburg|Baden-Württemberg|North Rhine-Westphalia|Rhineland-Palatinate|Schleswig-Holstein|Saarland|"
    "Andalusia|Catalonia|Galicia|Aragon|Murcia|Extremadura|Asturias|Cantabria|Navarre|Tuscany|Lombardy|Sicily|Sardinia|Piedmont|Veneto|Liguria|Umbria|Calabria|Campania|Apulia|Abruzzo|"
    "Brittany|Normandy|Provence|Burgundy|Alsace|Lorraine|Occitanie|Île-de-France|Wallonia|Flanders|Tyrol|Styria|Carinthia|"
    "Cornwall|Devon|Dorset|Somerset|Essex|Kent|Surrey|Sussex|East Sussex|West Sussex|Norfolk|Suffolk|Cambridgeshire|Oxfordshire|Hampshire|Hertfordshire|Bedfordshire|Berkshire|Buckinghamshire|Derbyshire|"
    "Gloucestershire|Lancashire|Leicestershire|Lincolnshire|Northamptonshire|Nottinghamshire|Shropshire|Staffordshire|Warwickshire|Wiltshire|Worcestershire|Yorkshire|Cheshire|Cumbria|Northumberland|"
    "Jalisco|Chihuahua|Oaxaca|Chiapas|Veracruz|Sonora|Sinaloa|Yucatán|Yucatan|Nuevo León|Quintana Roo|Bahia|Paraná|Minas Gerais|Santa Catarina|Pernambuco|Ceará|Gauteng|KwaZulu-Natal|Limpopo|Mpumalanga|"
    "Hokkaido|Okinawa|Guangdong|Sichuan|Zhejiang|Jiangsu|Fujian|Hunan|Hubei|Henan|Shandong|Yunnan|Guangxi|Sindh|Balochistan|Khyber Pakhtunkhwa")
_ALSO = ("French Guiana|French Polynesia|French Southern Territories|South Georgia and the South Sandwich Islands|People's Republic of China|Republic of Korea|British Virgin Islands|United States Virgin Islands|"
         "US Virgin Islands|Cayman Islands|Faroe Islands|Falkland Islands|Cook Islands|Northern Mariana Islands|New Caledonia|American Samoa|Guam|Réunion|Mayotte|Martinique|Guadeloupe|Aruba|Curaçao|Curacao|Anguilla|"
         "Montserrat|Western Sahara|Svalbard|Holy See|Turks and Caicos Islands|Norfolk Island|Christmas Island|Pitcairn Islands|Saint Helena|Saint Barthelemy|Saint Martin|Wallis and Futuna")
# Countries whose name is more often something else, or a person
_NOT_COUNTRIES = {"jordan", "chad", "guinea", "us"}


@lru_cache(maxsize=2)
def _places(cities: bool = True) -> "re.Pattern":
    from hush_engine.data.cities_database import ALL_CITIES
    from hush_engine.data.countries_database import COUNTRIES

    from .context_evidence import _MORE_COUNTRIES
    from .name_evidence import _ordinary_words, work_words
    ordinary = _ordinary_words() | work_words() | {"hull"}

    def titled(name):
        return re.sub(r"(?<!^)\b(And|Of|The|De|Del|La|Du)\b", lambda m: m[0].lower(), re.sub(r"(?<![^\W\d_])(?<!['’])[^\W\d_]", lambda m: m[0].upper(), name))
    names = {titled(c) for c in {*COUNTRIES, *_MORE_COUNTRIES} if len(c) > 3 and c not in _NOT_COUNTRIES and "." not in c} | set(_REGIONS.split("|")) | {"USA", "UAE"} | set(_ALSO.split("|"))
    # "Reading", "Mobile", "Nice"
    if cities:
        names |= {titled(c) for c in ALL_CITIES if len(c) > 3 and not all(w in ordinary for w in c.lower().split())}
    names |= {n.upper() for n in names}
    return re.compile(r"(?<![\w@.\-/#=&])(?:" + "|".join(sorted(map(re.escape, names), key=len, reverse=True)) + r")(?![\w@=]|[./]\w|-(?!based\b)\w)")


_JOINED = re.compile(r"(?<![\w@./\\\-#=?&%:])[a-z]{8,24}(?![\w@/\\=]|[.\-]\w)")
_INITIAL = re.compile(r"(?:\b(?i:contact|supervisor|manager|user|users|author|team includes|including|by|from|hello|hi|dear|i['’]m|signed|regards|thanks),?[ \n*]{1,4}|^[*\[<]{1,3})(?P<v>[a-z][a-z]{4,20})(?=[*\]>]{0,3}[:,.\s]|$)", re.MULTILINE)


_DOTTED = re.compile(r"(?<![\w@./\\\-#=?&%:])(?P<a>[A-Z]?[a-z]{2,14})\.(?P<b>[A-Z]?[a-z]{4,20})(?![\w@/\\=(]|[.\-]\w)")
# What follows the full stop in a file name, a web address or a line of code
_ENDINGS = set("json html jpeg docx xlsx pptx conf config yaml toml local tiff heic text info name online store tech site club academy design cloud agency email software value length split join append format "
               "index items keys values print write read open close update delete create service".split())
_WHO = re.compile(r"\b(?i:such as|including|clerk|manager|agent|author|user|username|login|account|contact|between|and|by|to|for|from),? [*\"'`]{0,3}(?P<v>[a-z]{9,22}(?:-[a-z]{3,10})?)(?=[*\"'`]{0,3}[,.;:\n)]| and\b)")


# "contact Petraal.Quillfeather", "- **petraal.quillfeather**", "| petraal.quillfeather"
_LEADS_TO_USER = re.compile(r"(?:\b(?i:contact|clerk|manager|agent|author|user|username|login|account|supervisor|colleague|from|and|by|to|with|signed),?:? [*\"']{0,3}|[-•*] \*\*|\| )$")
_WORDLIKE = re.compile(r"(?:ity|time|tide|tion|sion|ment|ness|ship|able|ible|ally|ing|ism|ist|ists|ville|land|burg|town|wise|like|less|ful|ware|works?|base|book|down|ical|ous|ed|ly)$")


def _splits(word: str, names, ordinary) -> bool:
    """"annaharper": a first and a last name run together, and no word with an ending."""
    if word in ordinary or any(word.endswith(e) and word[:-len(e)] in ordinary for e in ("s", "ed", "er", "ing", "ly", "ness", "al", "able", "ment", "ship", "less")):
        return False
    for i in range(3, len(word) - 2):
        a, b = word[:i], word[i:]
        if (a in names.first_names and b in names.last_names or a in names.last_names and b in names.first_names) and a not in ordinary and b not in ordinary:
            return True
    return False


def _users(text: str) -> Iterator[Match]:
    from hush_engine.data.names_database import get_names_database

    from .name_evidence import _ordinary_words, work_words
    names, ordinary = get_names_database(), _ordinary_words() | work_words()
    for m in _JOINED.finditer(text):
        if _splits(m.group(), names, ordinary):
            yield Match(*m.span(), "USERNAME", 0.8, "two_names_joined")
    for m in _DOTTED.finditer(text):        # "petra.quillfeather", "petraal-quill"
        a, b = m["a"].lower(), m["b"].lower()
        if a not in ordinary and b not in ordinary and b not in _ENDINGS and (a in names.first_names or _LEADS_TO_USER.search(text, max(0, m.start() - 24), m.start())):
            yield Match(*m.span(), "USERNAME", 0.8, "first_dot_last_name")
    for m in _WHO.finditer(text):           # "contact our clerk, petraquill,"
        word = m["v"]
        if word not in ordinary and word not in names.first_names and word not in names.last_names and not _WORDLIKE.search(word) and any(word[:i] in names.first_names and word[:i] not in ordinary and word[i:] not in ordinary for i in range(4, len(word) - 3)):
            yield Match(*m.span("v"), "USERNAME", 0.8, "first_name_and_more")
    for m in _INITIAL.finditer(text):       # "tvossler"
        word = m["v"]
        if word not in ordinary and word[1:] in names.last_names and word[1:] not in ordinary and word not in names.last_names and word not in names.first_names and len(word) > 5:
            yield Match(*m.span("v"), "USERNAME", 0.8, "initial_and_last_name")


_UP = r"A-ZÀ-ÖØ-Þ"
_NAME = rf"[{_UP}][^\W\d_]+(?:['’\-][^\W\d_]+)?"
_PAIR = re.compile(rf"(?<![\w@./\-])(?P<a>{_NAME}) (?:[{_UP}]\. )?(?P<b>{_NAME})(?![\w@]|[-./]\w)")
_PARTY = re.compile(rf"(?i:\b(?:principal|shipper|consignor|consignee|supervisor|grantor|grantee|owner|driver|agent|beneficiary|tenant|landlord|borrower|contact|inspector|operator|signatory))[ ]?\*{{0,2}}[:|]\*{{0,2}}[ \t]*"
                    rf"(?P<v>{_NAME}(?:,? {_NAME}){{1,2}})(?=[ \t]*(?:[,;(|*\n]|$))")


def _people(text: str) -> Iterator[Match]:
    from hush_engine.data.companies_database import get_companies_db
    from hush_engine.data.names_database import get_names_database

    from .name_evidence import _ordinary_words, work_words
    names, ordinary = get_names_database(), _ordinary_words() | work_words()
    at = 0
    while m := _PAIR.search(text, at):
        at = m.start("b")
        a, b = m["a"].lower(), m["b"].lower()
        if a in names.first_names and b in names.last_names and a not in ordinary and b not in ordinary and not get_companies_db().is_company(m.group()):
            yield Match(*m.span(), "PERSON", 0.8, "first_and_last_name")
    for m in _PARTY.finditer(text):
        words = re.findall(r"[^\W\d_]+", m["v"])
        if any(names.is_name(w) for w in words) and not any(w.lower() in ordinary and not names.is_name(w) for w in words) and not get_companies_db().is_company(m["v"]):
            yield Match(*m.span("v"), "PERSON", 0.8, "party")


_B = r"[\"'*`_ \t|]{0,24}"
_VALUES = [(re.compile(p, f), t, n) for p, f, t, n in (
    (r"(?<![\d:])(?:[01]\d|2[0-3])[0-5]\d (?:hours|hrs)\b", re.I, "DATE_TIME", "hours"),
    (r"\b(?:digital )?(?:signature|seal(?: number)?|security code|access code|passcode|verification code|authori[sz]ation code)\b(?: for [\w ]{3,30})?" + _B + r"(?:is|:|=|#)?" + _B + r"(?P<v>\d{4,8})(?![\w\-/]|[.,:]\d)", re.I, "CREDENTIAL", "code"),
    (r"\b(?:address|destination|located at|resid(?:es|ing|ents) (?:in|of)|valid for residents of|area of|via|in the)\b:?" + _B + r"\n?[ \t]*(?:the )?(?P<v>\d{4,7})(?=(?: post(?:al )?code| zip| area|,? city of)|\.|[ \t]*(?:\n|$))", re.I, "LOCATION", "postcode"),
    (r"\b(?:store|shop|office|clinic|warehouse)\b[^\n.]{0,20} (?:at|in|near) (?P<v>(?-i:[A-Z]\d[A-Z] ?\d[A-Z]\d))\b", re.I, "LOCATION", "postcode"),
    # A number that a narrow column cuts short: "(212) 555-01..."
    (r"(?<![\w(])\(?\d{3}\)?[ .\-]?\d{3}-\d{1,3}(?=\.{2,3}|…)", 0, "PHONE_NUMBER", "cut_short"),
    (r"\bPIN\b(?:[ \t]+[\w']+){1,9}[ \t]+(?:is|was|to):?[ \t]+" + _B + r"(?P<v>\d{4,8})(?![\w\-/%]|[.,:]\d)", 0, "CREDENTIAL", "pin"),
    (r"\b(?:CVV2?|CVC2?|CID|card security code)\b(?: (?:code|number))?" + _B + r"(?:is|of|was|:|=)?" + _B + r"(?P<v>\d{3,4})(?![\w\-/%]|[.,:]\d)", 0, "CREDENTIAL", "card_code"),
    # "visitor_id=k3j9x2m8qa": a cookie or a tracking code, not "width=1200px"
    (r"(?<![\w&?/])_?[a-zA-Z][\w\-]{2,30}=(?=[\w\-]*[a-zA-Z])(?=[\w\-]*\d[\w\-]*\d)[\w\-]{8,200}(?![\w=(])", 0, "CREDENTIAL", "name_and_code"),
    (r"(?<![\w\-])(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{32,128}(?![\w\-])", 0, "ID", "long_hash"),
    (r"\b(?:[Oo]rder|[Ii]nvoice|[Cc]laim|[Tt]icket|[Cc]ase) (?:number|no\.|ID) ?[:#]?" + _B + r"(?:is )?(?P<v>\d{4,12})(?![\w\-/%]|[.,:]\d)", 0, "ID", "order_number"),
    (r"\b(?:(?:COMMONWEALTH|STATE|Commonwealth|State) OF |(?:COMMONWEALTH|STATE|Commonwealth|State) of |(?:your |home )?[Ss]tate:[*_ \t]{0,4}\n{0,2}[ \t]*)(?P<v>A[KLRZ]|C[AOT]|D[CE]|FL|GA|HI|I[ADLN]|K[SY]|LA|M[ADEINOST]|N[CDEHJMVY]|O[HKR]|PA|RI|S[CD]|T[NX]|UT|V[AT]|W[AIVY])(?!\w)", 0, "LOCATION", "state_code"),
    (r"\$2[abxy]?\$\d\d\$[^\s\"'<>,]{6,80}", 0, "CREDENTIAL", "hash"),
    (r"\b(?:password|passwd|pwd|pass|secret)?_?hash\b[\"']?\s*[:=]\s*[\"'](?P<v>(?=[^\"'\n]*\d)[^\"'\s]{8,200})[\"']", re.I, "CREDENTIAL", "hash"),
    # "New Quillport", "Tamblehaven": only after a word that leads to a place
    (r"\b(?:in|at|from|to|near|and|city of|town of|between|via) (?P<v>(?:(?:New|North|South|East|West|Lake|Port|Fort|Mount|Saint|St\.) )?[A-ZÀ-Þ][a-zà-ÿ]{3,16}(?:ville|haven|burgh|borough|bury|shire|mouth|stad|furt|port|nagar|abad|pur|grad))(?![\w\-])", 0, "LOCATION", "place_ending"),
    (r"(?:\b(?:on|along|at|near|off|down) )(?P<v>(?:[A-ZÀ-Þ][a-zà-ÿ]{2,15} ){1,2}(?:Street|Avenue|Road|Drive|Boulevard|Lane))(?![\w\-])", 0, "LOCATION", "street_alone"),
    (r"(?<![\w@./\-])[a-z]\.[a-z]{4,20}(?![\w@/(]|[.\-]\w)", 0, "USERNAME", "initial_dot_name"),
    (r"(?:^|\n)(?:thanks|thank you|regards|best|cheers|sincerely)[,!.]?[ \t]*\n{1,2}(?P<v>(?-i:[a-z][a-z0-9_]{5,24}))[ \t]*(?=\n|$)", re.I, "USERNAME", "signed_with"),
    (r"(?<![\w:])(?:[0-9a-z]{1,4}:{1,2}){4,8}[0-9a-z]{0,4}(?![\w:])", 0, "IP_ADDRESS", "long_address"),
    (r"(?<![\w&])(?:[A-ZÀ-Þ][a-zà-ÿ'’]{2,15}, )?[A-ZÀ-Þ][a-zà-ÿ'’]{2,15} and (?:Sons|Partners|Associates|Daughters|Brothers)\b", 0, "COMPANY", "firm"),
    (r"(?<![\w&])[A-ZÀ-Þ][a-zà-ÿ'’]{2,15}(?:-[A-ZÀ-Þ][a-zà-ÿ'’]{2,15})? (?:Ltd|Inc|LLC|PLC|GmbH)\b\.?", 0, "COMPANY", "firm"),
    # A code of letters and digits that no word or version looks like: "QK7RANDOTWLM"
    (r"(?<![\w\-./#=&?%])(?=[A-Z0-9]*\d)(?=[A-Z0-9]*\d[A-Z0-9]*[A-Z]{2})[A-Z0-9]{11,20}(?![\w\-/=])", 0, "ID", "long_code"),
)]


def known(text: str, seen: List[Tuple[int, int, str]], english: bool = True) -> List[Match]:
    """Matches for letters that no find in `seen` (start, end, type) covers. "Plano" is a town in English and a plan in Portuguese."""
    hidden = bytearray(len(text))
    for a, b, _ in seen:
        hidden[a:b] = b"\1" * (b - a)
    found = [Match(*m.span(), "LOCATION", 0.8, "known_place") for m in _places(english).finditer(text)]
    from .name_evidence import _ordinary_words, work_words
    ordinary = _ordinary_words() | work_words() | {"passport"}
    found += [Match(*(m.span("v") if "v" in p.groupindex else m.span()), t, 0.8, n) for p, t, n in _VALUES for m in p.finditer(text)
              if n not in ("place_ending", "signed_with") or m["v"].lower() not in ordinary]
    found = [m for m in found if m.kind != "long_address" or sum(c.isdigit() for c in text[m.start:m.end]) > 5 and re.search("[a-z]", text[m.start:m.end])]
    return [m for m in (*found, *_users(text), *_people(text)) if any(c.isalnum() and not hidden[i] for i, c in enumerate(text[m.start:m.end], m.start))]
