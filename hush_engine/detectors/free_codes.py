"""Numbers, codes and handles that stand in a sentence without a label beside them.

Three kinds of evidence: the shape of the code, a value the document names elsewhere
(also shortened or written with other spaces), and the words around a handle.
Each search passes over the text once and looks only a fixed distance around a match.
"""

import re
from functools import lru_cache
from typing import Iterable, Iterator, List, Optional

from .labelled_ids import _ordinary, _user_at
from .structured import _PROSE, Match

# --- Codes by their shape -----------------------------------------------------------------

_TOKEN = re.compile(r"(?<![\w\-./+=%&$€£\\])[A-Z0-9][A-Za-z0-9]*(?:-[A-Za-z0-9]+){0,6}(?![\w\-+=%]|[./:,]\d|://|\()")
# What the number counts or names is a thing for sale, a standard or a file
_A_THING = re.compile(
    r"\b(?:sku|model|part|parts|product|item|version|release|build|firmware|chip|standards?|type|size|series|isbn|issn|doi|cas|upc|ean|patent|"
    r"commit|rfc|cve|figure|fig|table|chapter|section|page|room|gate|flight|route|highway|section|clause|article|grade|class|level|"
    r"chapter|formula|gene|strain|protocol|driver|engine)s?(?: (?:number|no|num|code|id|name))?\.?[\"'*]{0,3}[ ]?[:#=]?[ *\"'(]{0,4}$", re.IGNORECASE)
_PUBLIC_PREFIX = re.compile(
    r"(?:ISO|IEC|EN|DIN|BS|ASTM|ANSI|IEEE|NIST|RFC|CVE|CWE|GHSA|ISBN|ISSN|UL|FIPS|SKU|PN|KB|MS|NDC|CAS|UTF|SHA|AES|RSA|MD|HTTP|USB|PCI|DDR|GPT|HMAC|BASE|NCT|COVID|SARS|FORM|PMC|PMID|GH|BPO|PR|PEP|"
    r"US|EP|WO|GB|DO|MIL|SAE|NFPA|OSHA|CFR|USC|HS|FY|Q[1-4](?!\d)|H[12](?!\d)|CY)(?=[\d\-])")
_A_DATE = re.compile(r"(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}-\d{1,2}-(?:\d{4}|\d\d)|\d{1,2}-[A-Z][a-z]{2,8}-\d{2,4}|\d{8}T\d{4,6}Z?|\d{4}-\d{2}-\d{2}T\w*|\d{4}-W\d\d(?:-\d)?|\d{4}-\d{3})$")
_SHAPES = re.compile(
    r"(?:[A-Z]{1,4}-\d{5,9}-[A-Z]{1,3}|"  # Q-48213-X
    r"(?:ID|UID|CID)-(?=[A-Z\d-]*\d)[A-Z\d]{1,14}(?:-[A-Z\d]{1,12}){0,4}|(?:CUST|REF|USR|ACC|ACCT|CLNT|PID|MID|UUID|GUID|TXN|TRN|BKG|RES|CASE|TKT|TICKET|ORD|ORDER|INV|CLM|CLAIM|POL|CERT|MRN|EMP|MEM|SUB|LIC|APP|SR|RMA|INC)-?(?=[A-Z\d-]*\d{2})[A-Z\d]{1,14}(?:-[A-Z\d]{1,12}){0,4}|"
    r"[A-Z]{2,5}-\d{6,12}|"  # SHOP-482193
    r"[A-Z]{1,2}\d{1,4}(?:-[A-Z]?\d{2,7}){1,4}(?:-[A-Za-z]{1,3})?|"  # K48-2193-551-20, R48-R2193-Mb
    r"\d{2,4}(?:-\d{2,7}){2,4}(?:-[A-Z]{1,3})?|"  # 48-219355-71
    r"[A-Z]{1,2}\d{7,10}|[A-Z]\d{3,5}[A-Z]\d{2,4}|[A-Z]\d[A-Z]\d[A-Z]\d{4}|[A-Z]\d{2}[A-Z]\d{2}[A-Z]\d{2})$")


def _mixed(value: str) -> bool:
    """Letters and digits that keep changing places: 4KW8N1T7Q2."""
    bare = value.replace("-", "")
    groups = re.findall(r"\d+", bare)
    letters = len(re.findall(r"[A-Z]+", bare))
    return (10 <= len(bare) <= 24 and bare == bare.upper() and sum(map(len, groups)) >= 4 and len(groups) >= 2 and letters >= 2 and len(groups) + letters >= 4
            and not re.fullmatch(r"[0-9A-F]{16,}", bare))


def _letters_only(value: str) -> bool:
    """QXKWRT-BNAZLP: no words, and not to be spoken."""
    parts = value.split("-")
    return (len(parts) == 2 and all(5 <= len(p) <= 8 and p.isalpha() and p == p.upper() and p.lower() not in _ordinary() for p in parts)
            and bool(re.search(r"[B-DF-HJ-NP-TV-Z]{4}", parts[0]) or re.search(r"[B-DF-HJ-NP-TV-Z]{4}", parts[1])))


def _codes(text: str) -> Iterator[Match]:
    for m in _TOKEN.finditer(text):
        value = m.group()
        digits = sum(c.isdigit() for c in value)
        if not 5 <= len(value) <= 34 or (not digits and "-" not in value):
            continue
        if not (_letters_only(value) if not digits else _SHAPES.match(value) or _mixed(value)):
            continue
        if _A_DATE.match(value) or _PUBLIC_PREFIX.match(value) or re.match(r"97[89]-", value) or (0 < digits < 5 and not re.match(r"[UC]?ID-", value) and not _mixed(value)):
            continue
        # Four groups are too many for an article number
        if value.count("-") < 3 and _A_THING.search(text[max(0, m.start() - 30):m.start()]):
            continue
        yield Match(m.start(), m.end(), "ID", 0.9, "code_shape")


# --- Mentioned in passing: "your order 48213-7", "ticket #48213 repeats #48102", "I called about 482137" --------

_AFFAIR = (r"(?:order|ticket|case|claim|booking|reservation|refund|return|shipment|parcel|delivery|tracking|confirmation|request|enquiry|inquiry|complaint|contract|policy|account|"
           r"customer|client|account holder|member|subscriber|patient|reference|ref|docket|application|dossier|matter|quote|loan|card|badge|passenger|guest|"
           r"employee|staff member|worker|colleague|technician|inspector|operator|agent|officer|driver|nurse|engineer|clerk|user|person)")
_CODE = r"(?=[A-Za-z]{0,6}[\-/. ]?\d|[A-Z]{2})[A-Z]{0,5}\d*(?:[\-/.]?[A-Z0-9]+){0,7}"
_MENTION = re.compile(
    rf"\b(?P<label>{_AFFAIR}s?(?P<number>[ ](?:no|number|num|nr|id|code|ref|reference)s?\b\.?)?(?:[ ](?:is|was))?)[ ]?(?P<sign>[:#=])?[ ]{{0,2}}[\"'“(*]{{0,2}}(?P<hash>#?)"
    rf"(?P<value>(?-i:{_CODE}))(?![\w%]|[\-/][\w]|[.,]\d)", re.IGNORECASE)
_MY_NUMBER = re.compile(r"\b(?:my|your|her|his|their|our|the|other)(?: [a-z]+)? (?:number|one|code|id|ref(?:erence)?)(?: is| was|:)? (?P<value>[A-Z]{0,4}[ \-]?\d{2,8}(?:[ .\-/]\d{1,6}){0,5})(?![\w%]|[\-/.,]\d|[ ](?:of|percent|people|years|euros?|dollars|times|hours|minutes|days|items))", re.IGNORECASE)
_ABOUT = re.compile(r"\b(?:about|regarding|re|under|quot(?:e|ing)|mention(?:ing)?|concerning|cancel(?:led|ling)?|closed?|reopen(?:ed)?)[ :]{1,2}#?(?P<value>[A-Z]{0,4}-?\d{6,10})(?=[.,;)?!](?!\d)|[ ]?\n|$|[ ](?:and|but|again|twice|yesterday|today|last|from|please|is|was|has)\b)", re.IGNORECASE)
# "approved by E-4821", "assigned to KH/4821"
_BY = re.compile(r"\b(?:by|assigned to|reported to|handed to|sent to|signed|inspector|attn)[: ]{1,2}(?P<value>[A-Z]{1,4}[\-/.]?\d{4,8}(?:[\-/][A-Z0-9]{1,4})?)(?![\w%]|[\-/]\w|[.,]\d)")
_HASH = re.compile(r"(?<![\w#&/])#(?P<value>[A-Z]{0,4}-?\d{5,12}(?:-\d{1,6})?)(?![\w\-])")


def _mentions(text: str) -> Iterator[Match]:
    hashes = 0
    for m in _MENTION.finditer(text):
        value = m["value"]
        digits = sum(c.isdigit() for c in value)
        pointed = bool(m["number"] or m["sign"] or m["hash"])
        if digits < (4 if pointed or re.search("[A-Z]", value) else 5) or _A_DATE.match(value) or _PUBLIC_PREFIX.match(value) or re.fullmatch(r"(?:19|20)\d\d(?:[\-/](?:19|20)?\d\d)?|\d{1,3}(?:\.\d{3})+|\d+\.\d\d?|\d\d?[./]\d\d?[./]\d{2,4}", value):
            continue
        # A short order number alone says little about anyone: "your order #48217"
        if value.isdigit() and digits < 6 and re.match("order", m["label"], re.IGNORECASE):
            continue
        # "orders 48213 parts", "the account 20000 euros short"
        if not pointed and value.isdigit() and re.match(r"[ ][a-z]{3,}s\b|[ ](?:euros?|dollars)", text[m.end("value"):m.end("value") + 16]) and value.isdigit() and not re.match(r"[ ](?:has|was|is)\b", text[m.end("value"):m.end("value") + 5]):
            continue
        hashes += bool(m["hash"] or m["sign"] == "#")
        yield Match(m.start("value"), m.end("value"), "ID", 0.9, "mentioned")
    for pattern in (_MY_NUMBER, _ABOUT):
        for m in pattern.finditer(text):
            if sum(c.isdigit() for c in m["value"]) >= 5 and not _A_DATE.match(m["value"]) and not re.fullmatch(r"(?:19|20)\d\d", m["value"]):
                yield Match(m.start("value"), m.end("value"), "ID", 0.9, "mentioned")
    for m in _BY.finditer(text):
        if not _PUBLIC_PREFIX.match(m["value"]):
            yield Match(m.start("value"), m.end("value"), "ID", 0.9, "mentioned")
    if hashes:  # "ticket #48213 is the same as #48102"
        for m in _HASH.finditer(text):
            yield Match(m.start("value"), m.end("value"), "ID", 0.9, "mentioned")


# A device number (IMEI) or a card with a digit missing, alone among other text
_FIFTEEN = re.compile(r"(?<![\w.,\-+$€£])\d{15}(?![\w\-]|[.,]\d)")
_SHORT_CARD = re.compile(r"(?<![\w\-.])[2-6]\d{3}([ \-])\d{4}\1\d{4}\1\d{1,3}(?![\w\-]|\.\d)")
# The prefix ZZ is never given out, so it is used for people without a number yet
_UK_SHAPE = re.compile(r"(?<![\w\-])(?!OF|TO|IN|ON|NO)[A-Z]{2}[ ]?\d\d[ ]?\d\d[ ]?\d\d[ ]?[A-DFMPT](?![\w\-])")
_ONE_TIME = re.compile(
    r"\b(?:(?:two|2|multi)-?[ ]?(?:factor|step) (?:authentication |verification )?|authentication |verification |confirmation |one-?[ ]?time |single-use |security |access |login |log-in |sign-in |2FA |MFA |OTP )"
    r"(?:pass)?code\b(?:[ ]+for[ ]+[^\n:]{1,40})?[ ]*(?::|is|=|->)?[ ]*[\"'*]{0,3}(?<![\d\-])(?P<value>\d{4,8}|\d{3}[ -]\d{3})(?![\w\-]|[.,]\d)|\bOTP[ :=]{1,3}(?:is )?(?P<otp>\d{4,8})(?!\w)|"
    r"(?<![\w.,\-])(?P<first>\d{4,8}|\d{3}[ -]\d{3}) is your (?:[\w\-]+ ){0,3}(?:code|OTP|passcode)\b", re.IGNORECASE)


_PHONES = re.compile(r"(?<![\w.,\-+/$€£)])(?:\(0\d{1,4}\)[ ]?\d{3,4}[ ]?\d{3,4}|0\d(?P<s>[ .\-])\d{4}(?P=s)\d{4}|0\d{2,4}(?P<t>[ .\-])\d{3}(?P=t)\d{3,4}|0[1-9](?P<u>[ .])\d\d(?:(?P=u)\d\d){3}|1[38]00[ \-]\d{3}[ \-]\d{3}|0(?!123456789)[1-9]\d{8,9}|[2-9]\d\d[ ]\d{3}[ ]\d{4})(?![\w\-]|[.,]\d|[ ]\d)")
# "mail us or ring 4821 7730": eight digits are a number to call after such words
_REACH = re.compile(r"\b(?i:call|contact|reach|phone|ring|dial|text|whatsapp|hotline|helpline|support)\b[^\n]{0,80}?\b(?:at|or|on|to|call|ring|dial)[ ](?P<value>[2-9]\d{3}[ ]?\d{4})(?![\w\-%]|[ ]?\d|[.,]\d)")


def _numbers(text: str) -> Iterator[Match]:
    for pattern, entity_type, kind in [(_FIFTEEN, "ID", "device_number"), (_SHORT_CARD, "CREDIT_CARD", "card_groups"), (_UK_SHAPE, "NATIONAL_ID", "uk_shape"), (_PHONES, "PHONE_NUMBER", "phone_shape")]:
        for m in pattern.finditer(text):
            if kind != "uk_shape" or re.search(r"[ ]\d\d[ ]\d\d|^ZZ|\d{6}", m.group()):
                yield Match(m.start(), m.end(), entity_type, 0.9, kind)
    for m in _REACH.finditer(text):
        yield Match(*m.span("value"), "PHONE_NUMBER", 0.9, "phone_to_reach")
    for m in _ONE_TIME.finditer(text):
        yield Match(*m.span(m.lastgroup), "CREDENTIAL", 0.95, "one_time_code")


# --- Passports ------------------------------------------------------------------------------

_TRAVEL = re.compile(r"passport|passeport|reisepass|pasaporte|passaporto|travel document|\bvisa (?:application|number|holder|stamp|interview)|immigration|border (?:control|guard|officer|police)|boarding pass|"
                     r"residence permit|consulate|embassy|customs (?:officer|declaration)", re.IGNORECASE)
# Weaker signs: only for numbers with letters, and only near them
_NEAR_TRAVEL = re.compile(r"travel(?:l?er|l?ers)?\b|\bborder\b|\bvisas?\b|nationality|citizenship|customs|identity (?:document|check|papers)|\bID check|check-in|entry stamp|\bembass|\bconsul", re.IGNORECASE)
_PASSPORT_LETTERS = re.compile(r"(?<![\w\-./+#$€£])(?:[A-Z]{1,2}\d{6,8}[A-Z]?|[A-Z]\d{2}[A-Z]\d{2}[A-Z]\d{2}|\d{2}[A-Z]{2}\d{5}|[A-Z]{2}[ ]\d{6,7})(?![\w\-]|[.,]\d)")
_PASSPORT = re.compile(r"(?<![\w\-./+#$€£])(?:[A-Z]{1,2}\d{6,8}|\d{2}[A-Z]{2}\d{5}|[CFGHJKLMNPRTVWXYZ](?=[A-Z]*\d)[CFGHJKLMNPRTVWXYZ0-9]{8}|[1-9]\d{8}|[A-Z]{1,2}[ ]\d{3}[ ]?\d{3,4}|\d{3}[ ]\d{3}[ ]\d{3})(?![\w\-]|[.,]\d|[ ](?:people|visitors|passengers|euros?|dollars))")


_MACHINE_LINE = re.compile(r"(?<![\w<])P[A-Z<][A-Z]{3}[A-Z]{2,30}<<?[A-Z]{2,30}[A-Z<]{1,39}(?![\w<])")


def _passports(text: str) -> Iterator[Match]:
    """In a document about travel papers, a number with the shape of a passport number is one."""
    for m in _MACHINE_LINE.finditer(text):
        yield Match(m.start(), m.end(), "PASSPORT", 0.95, "machine_readable_line")
    for m in _PASSPORT_LETTERS.finditer(text):
        if _NEAR_TRAVEL.search(text, max(0, m.start() - 150), m.end() + 100) or _TRAVEL.search(text, max(0, m.start() - 300), m.end() + 300):
            yield Match(m.start(), m.end(), "PASSPORT", 0.85, "passport_shape")
    about = [m.start() for m in _TRAVEL.finditer(text)][:200]
    if not about:
        return
    at = 0
    for m in _PASSPORT.finditer(text):
        while at + 1 < len(about) and about[at + 1] <= m.start():
            at += 1
        if min(abs(m.start() - about[k]) for k in (at, min(at + 1, len(about) - 1))) <= 600:
            yield Match(m.start(), m.end(), "PASSPORT", 0.9, "passport_shape")


# --- Internet addresses with ports, ranges and masks ------------------------------------------

_BYTE = r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"
_RANGE = re.compile(
    rf"(?<![\w.\-])(?P<first>{_BYTE}\.{_BYTE}\.{_BYTE}\.(?:{_BYTE}|\*|[xX]{{1,3}}))(?:/(?:3[0-2]|[12]?\d)(?!\d)|[ ]?[-–][ ]?(?:{_BYTE}\.{_BYTE}\.{_BYTE}\.{_BYTE}|{_BYTE})(?![\w.]?\d)|:\d{{2,5}}(?!\d)|(?<=[*xX]))")


def _ranges(text: str) -> Iterator[Match]:
    for m in _RANGE.finditer(text):
        a, b = (int(p) for p in m["first"].split(".")[:2])
        # 10.0.0.0/8 and 192.168.1.0/24 are the same in every building
        whole_network = re.search(r"\.0/|/0$|\*$|[xX]$", m.group())
        if a == 0 or a > 223 or a == 127 or (whole_network and (a == 10 or (a, b) == (192, 168) or (a == 172 and 16 <= b < 32))):
            continue
        if re.search(r"\b(?:v|ver|version|release|section|clause)\.?[ ]?$", text[max(0, m.start() - 12):m.start()], re.IGNORECASE):
            continue
        yield Match(m.start(), m.end(), "IP_ADDRESS", 0.95, "ip_range")


# --- Handles ----------------------------------------------------------------------------------

_SITE = (r"(?:instagram|insta|ig|twitter|tiktok|tik tok|snapchat|snap|facebook|fb|linkedin|telegram|discord|reddit|twitch|youtube|threads|mastodon|bluesky|whatsapp|wechat|skype|"
         r"pinterest|tumblr|github|gitlab|steam|xbox(?: live)?|psn|playstation|venmo|cash ?app|paypal|onlyfans|strava|soundcloud|spotify|kik|vk|weibo|ebay|etsy)")
_HANDLE_BODY = r"[A-Za-z0-9_](?:[\w\-]|\.(?=\w)){2,29}"
_HANDLES = [
    # "my insta is quietfox", "Instagram: quiet.fox", "on TikTok as quietfox"
    (re.compile(rf"\b{_SITE}(?: (?:handle|account|profile|name|user ?name|user|page|id|tag))?(?:[ ]?[:=][ ]?|[ ](?:is|as|under|by the name|is called)[ ])[\"'(]?@?(?P<value>{_HANDLE_BODY})", re.IGNORECASE), True),
    # "I am quietfox on TikTok", "follow quietfox on X"
    (re.compile(rf"\b(?:i am|i'm|i’m|im|as|follow|add|dm|message|user|find|tag|called|by|named|from|name is|handle is|contact|against|account|profile|@)[ ]?[\"']?(?P<value>{_HANDLE_BODY})[\"']?[ ](?:on|over on|via|from)[ ](?:my |his |her |their )?(?:{_SITE}|X)\b", re.IGNORECASE), True),
    (re.compile(rf"\b(?:social(?: media)?|gamer|gamer ?tag|screen|profile|display|channel|streamer|player)[ ](?:handle|tag|name|account)s?(?:[ ]?[:=]|[ ]is)[ ]*[\"']?@?(?P<value>{_HANDLE_BODY})", re.IGNORECASE), True),
    (re.compile(r"(?<![\w#/.])(?P<value>[A-Za-z_][\w.]{1,31}#\d{4})(?!\w)"), False),
    (re.compile(r"(?<![\w/])/?u/(?P<value>[A-Za-z0-9_\-]{3,20})(?![\w/])"), False),
]
_AT = re.compile(r"(?<![\w/.@+\-=:])@(?P<value>[A-Za-z_][\w]{2,29}(?:\.\w{2,20}){0,2})(?![\w/@(\[{]|\.\w)")
# After these words a name in one piece is a login: "released by gholtby", "user 'annamarsh'"
_LOGIN_BEFORE = re.compile(r"(?:\b(?:by|users?|username|login|account|member|sender|receiver|recipient|sent to|sent from|message to|message from|reply to|assigned to|contact|participants?|author|owner|admin|host|client|player|handle|identifier|from|and|with|to)"
                           r"|_by|By|(?:\"|')[ ]?[:=]|(?<=\w),|\[)[ ]?[\"'`(@]{0,2}$", re.IGNORECASE)
_ONE_WORD = re.compile(r"(?<![\w@./\\\-])[a-z]{6,24}(?![\w@/\\(=]|[.\-]\w)")


@lru_cache(maxsize=1)
def _names():
    from ..data.names_database import get_names_database
    names = get_names_database()
    return frozenset(n.lower() for n in names.first_names), frozenset(n.lower() for n in names.last_names)


_ENGLISH_END = re.compile(r"(?:(?:[^k]|nk)ing|ies|ed|tion|sion|able|ible|ate|ism|ist|ity|ment|ness|ous|ive|ian|ical|ology|ally|ence|ance|ure)s?$")


@lru_cache(maxsize=4096)
def _glued(word: str) -> Optional[str]:
    """"annamarsh" is a first and a last name in one piece, "gholtby" a letter and a last name."""
    first, last = _names()
    if word in _ordinary() or word in last or word in first or _ENGLISH_END.search(word):
        return None
    for i in range(4, len(word) - 3):
        if word[:i] in first and (word[i:] in last or (len(word) >= 10 and word[i:] in first)):
            return "full" if len(word) >= 9 else "short"
    if len(word) >= 7 and not re.search(r"(?:ing|ies|ers?|ors?|ly)$", word) and word[1:] not in _ordinary() and (word[1:] in last or re.match(r"[a-z]mc[a-z]{4}", word)):
        return "initial"
    # "marthaquill": a first name and something that is no word
    if any(word[:i] in first and word[i:] not in _ordinary() for i in range(5, len(word) - 4)):
        return "initial"
    return None


def _handles(text: str) -> Iterator[Match]:
    for pattern, careful in _HANDLES:
        for m in pattern.finditer(text):
            value = m["value"].rstrip(".-")
            # "Instagram is popular", but "my Instagram is quietfox"
            if careful and value.isalpha() and re.search(r"[ ]is[ ]", m.group()) and not re.search(
                    r"\b(?:my|his|her|their|our|whose|handle|name|account|tag|called)\b", text[max(0, m.start() - 12):m.start("value")], re.IGNORECASE):
                continue
            if careful and (not _user_at(text, m.start("value")) or value.lower() in _ordinary() or value.lower() in _PROSE
                            or (value.isalpha() and (len(value) < 6 or value.istitle())) or value.isdigit()):
                continue
            yield Match(m.start("value"), m.start("value") + len(value), "USERNAME", 0.95, "social_handle")
    for m in _AT.finditer(text):
        value = m["value"]
        line = text[max(0, m.start() - 200):m.start()].rpartition("\n")[2]
        # @property and @Override open a line of code
        opens_line = not line.strip(" \t>*-•|") and not re.match(r"[ ]?[,:]|[ ][a-z]", text[m.end():m.end() + 2])
        if opens_line or value.lower() in _ordinary() or value.lower() in _CODE_WORDS or len(value) < 4:
            continue
        yield Match(m.start("value"), m.end(), "USERNAME", 0.9, "at_handle")
    for m in _ONE_WORD.finditer(text):
        kind = _glued(m.group())
        if kind == "full" or (kind and _LOGIN_BEFORE.search(text[max(0, m.start() - 24):m.start()])):
            yield Match(m.start(), m.end(), "USERNAME", 0.9, "name_in_one_piece")


_CODE_WORDS = {"param", "params", "returns", "return", "throws", "deprecated", "override", "author", "since", "see", "todo", "media", "import", "charset", "keyframes", "font", "supports", "layer",
               "property", "staticmethod", "classmethod", "dataclass", "pytest", "component", "injectable", "autowired", "everyone", "here", "channel", "latest", "types", "babel", "angular", "nestjs", "context",
               "type", "vocab", "language", "graph", "base", "container", "remove", "xmlattr", "noreply", "gmail", "yahoo", "hotmail", "outlook"}

# --- The same value again ------------------------------------------------------------------------

_KNOWN_TYPES = {"ID", "NATIONAL_ID", "SSN", "CREDENTIAL", "PASSPORT", "BANK_NUMBER", "CREDIT_CARD", "FINANCIAL", "VEHICLE", "MEDICAL", "DRIVERS_LICENSE", "DEVICE_ID"}
_ENDING = re.compile(r"\b(?:ending|ends|finishing|last (?:three|four|five|3|4|5)(?: digits)?|final (?:three|four|3|4) digits)(?: (?:in|with|on|are|is|of))?[ :]{1,2}[*x•.…\-]{0,6}[ ]?(?P<value>\d{3,6})(?!\w|[.,]\d)", re.IGNORECASE)


def same_again(text: str, found: Iterable) -> List[Match]:
    """A value that was found once, written again: with other spaces or hyphens, without its prefix, or as its last digits.

    The text is compared without its marks, so one search per value is enough.
    """
    known = {}
    for m in found:
        value = re.sub(r"[^A-Za-z0-9]", "", text[m.start:m.end]).upper()
        digits = sum(c.isdigit() for c in value)
        if re.fullmatch(r"(?:19|20)\d{2}-\d{2}-\d{2}", text[m.start:m.end]):
            continue  # a date; it is hidden as one
        letters_only = not digits and m.entity_type == "ID" and re.fullmatch("[A-Z]+", text[m.start:m.end]) and value.lower() not in _ordinary()
        if m.entity_type in _KNOWN_TYPES and 6 <= len(value) <= 34 and (digits >= 4 or letters_only) and len(known) < 200:
            known.setdefault(value, m.entity_type)
    if not known:
        return []
    places = [i for i, c in enumerate(text) if c.isascii() and c.isalnum()]
    bare = "".join(text[i] for i in places).upper()
    out = []

    def look(value: str, entity_type: str, spread: int) -> None:
        at, count = bare.find(value), 0
        while at >= 0 and count < 200:
            a, b = places[at], places[at + len(value) - 1] + 1
            count += 1
            piece = text[a:b]
            if (len(piece) <= len(value) + spread and re.fullmatch(r"[A-Za-z0-9]+(?:[ \-./_–][A-Za-z0-9]+)*", piece)
                    and not re.search(r"[A-Za-z0-9]$", text[max(0, a - 1):a]) and not (value.isalpha() and text[max(0, a - 1):a] == "_") and not re.match(r"[A-Za-z0-9%]|[.,]\d", text[b:b + 2])
                    and not re.search(r"[$€£]$|\d[.,]$", text[max(0, a - 2):a])):
                out.append(Match(a, b, entity_type, 0.9, "same_again"))
            at = bare.find(value, at + 1)

    for value, entity_type in known.items():
        look(value, entity_type, max(3, len(value) // 2))
        # "CUST-48213-AB" is "48213" further on
        core = max(re.findall(r"\d+", value) or [""], key=len)
        if 5 <= len(core) < len(value) and not re.match(r"(?:19|20)\d{4}$|(?:19|20)\d{6}$", core):
            look(core, entity_type, 0)
    for m in _ENDING.finditer(text):
        if any(value.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ").endswith(m["value"]) for value in known):
            out.append(Match(m.start("value"), m.end("value"), "ID", 0.9, "last_digits"))
    return out


_FULL_TOKEN = re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+")


def rest_of_codes(text: str, found: Iterable) -> List[Match]:
    """All of a code whose first or last part alone was taken for a postcode, a flight or a place."""
    marked = sorted({(m.start, m.end) for m in found if 2 <= m.end - m.start <= 20})
    out, i = [], 0
    for t in _FULL_TOKEN.finditer(text):
        while i < len(marked) and marked[i][0] < t.start():
            i += 1
        value = t.group()
        if len(value) > 34 or sum(c.isdigit() for c in value) < 5 or _A_DATE.match(value) or _PUBLIC_PREFIX.match(value) or (value.count("-") < 2 and value.replace("-", "").isdigit()):
            continue
        if value.count("-") < 3 and _A_THING.search(text[max(0, t.start() - 30):t.start()]):
            continue
        k = i
        while k < len(marked) and marked[k][0] < t.end():
            a, b = marked[k]
            if b <= t.end() and (a, b) != t.span() and any(c.isdigit() for c in text[a:b]):
                out.append(Match(t.start(), t.end(), "ID", 0.9, "rest_of_code"))
                break
            k += 1
    return out


def find_free_codes(text: str) -> List[Match]:
    return [m for finder in (_codes, _mentions, _numbers, _passports, _ranges, _handles) for m in finder(text)]
