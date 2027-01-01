"""Numbers, codes and secrets that are private because of the label beside them.

"Customer ID", "customer_id=", "customerId": the label is found in any spelling, then the
value next to it is taken as a whole, so that no segment stays readable. Labels and values
can stand in a sentence, a form, JSON, a log, code, SQL or the columns of a table.
"""

import ipaddress
import re
from functools import lru_cache
from pathlib import Path
from typing import FrozenSet, Iterator, List, NamedTuple, Optional, Tuple

import hush_engine.data

from .structured import _MONTH, _PROSE, Match

# --- Labels ---------------------------------------------------------------------------
# One space stands for a space, a hyphen, an underscore or nothing: "customer id", customer_id, customerId

_NOUN = r"(?:(?:ref(?:erence)? |account |identification )?(?:uu?id|id|identifier|number|num|nbr|no\.?|nr\.?|#|code)|ref(?:erence)?|identification)"
_LICENCE = r"licen[cs]e"
# "numéro de", "nº de", "código de", "codice", "n° d'"
_NUMBER_OF = r"(?:num[ée]ro|n[úu]mero|n[°ºo]\.?|nr\.?|c[óo]digo|codice|code|identifiant)\s?(?:d[eiu]l? (?:la )?|d['’]|do )?"
_LABELS = [
    # kind, entity type, label, whether the value needs a clear code shape
    ("birth", "DATE_TIME", r"date of birth|d\.?o\.?b\.?|birth ?date|birthday|born(?: on)?|geburtsdatum|geburtstag|geboren(?: am)?|date de naissance|n[ée]e? le|"
     r"fecha de nacimiento|nacid[oa](?: el)?|data di nascita|nat[oa] il|data de nascimento|geboortedatum|data urodzenia", False),
    ("phone", "PHONE_NUMBER", rf"(?:(?:home|work|office|daytime|evening|contact|direct|emergency) )?(?:(?:tele)?phone|mobile|cell(?: ?phone)?|tel\.?|fax|landline|whatsapp)(?: {_NOUN})?|"
     r"(?:contact|callback|call ?back) (?:number|no\.?)|(?:handy|telefon|mobil|fax|rufnummer|telefoon)(?:nummer|nr\.?)?|t[ée]l[ée]phone|t[ée]l\.|portable|tel[ée]fono|m[óo]vil|celular|cellulare|telefone", False),
    ("username", "USERNAME", r"user ?name|user (?:named|called)|(?:log ?in|screen|account|display|nick) ?name|log ?in(?: id)?|handle|nickname|user id|user(?= ?[(\[])|benutzer(?:name|kennung)|anmeldename|"
     r"nom d['’]utilisateur|identifiant|(?:nombre de )?usuario|nome utente|gebruikersnaam|nome de usu[áa]rio", False),
    ("pin", "CREDENTIAL", r"(?:(?:card )?(?:cvv|cvc|csc|cav|cid)2?(?: (?:code|number|value))?|cvn|card (?:verification|security) (?:code|value|number)|security code|(?:(?:new|old|current|confirm|temporary|card|access|door|gate|sim|unlock|atm) )?pins?(?: ?code| number)?)", False),
    ("bank", "BANK_NUMBER", rf"(?:(?:bank|aba|wire) )?(?:routing|transit|sort)(?: ?{_NOUN}| ?code)|aba(?: {_NOUN})?|iban(?: {_NOUN})?|bankleitzahl|blz", False),
    ("bic", "FINANCIAL", r"(?:swift|bic)(?: ?/? ?(?:bic|swift))?(?: (?:code|number|address|id))?", False),
    ("cookie", "CREDENTIAL", r"(?:(?:http|session|web|browser|auth|login|set|tracking) ?)?cookies?(?: (?:information|value|data|header|string|id))?", False),
    ("secret", "CREDENTIAL",
     r"(?:(?:api|access|secret|auth|authentication|authorization|bearer|refresh|client|webhook|signing|private|encryption|shared|app|"
     r"login|temporary|temp|admin|root|user|account|db|database|wi ?fi|security|service|personal access|session|new|old|current|default) ){1,3}"
     r"(?:key|token|secret|password|passwd|pwd|pass|pass ?phrase|passcode)(?: hash)?|password|passwd|pwd|pass ?phrase|passcode|token|secret|bearer|"
     # Short and foreign words for it. "Pass" is also a verb and a ticket, so it must be followed by a sign or "is"
     r"(?:access|secret|entry|unlock|door|alarm) code|clave|mdp|parola d['’]ordine|"
     r"pw|pass(?=[\"']?\s*(?:[:=,;|<>]|is\b|$))|passwort|kennwort|mot de passe|contrase[ñn]a|senha|wachtwoord|has[łl]o|l[öo]senord", False),
    ("national", "NATIONAL_ID",
     rf"ssn(?: ?/? ?i?tin)?(?: {_NOUN})?|social security(?: {_NOUN})?|(?:national insurance|ni) {_NOUN}|nino|"
     rf"(?:national|personal|citizen|tax)(?: identity| identification| id)?(?: card)? {_NOUN}|identity card(?: {_NOUN})?|identity {_NOUN}|"
     r"cpf|dni|nie|bsn|nif|personnummer|codice fiscale|steuer ?-?id|sozialversicherungsnummer|burgerservicenummer|social insurance(?: {_NOUN})?|sin (?:number|no\.?)|sin(?=\s*[:=#]| \d)|"
     r"(?:num[ée]ro|n[úu]mero|n[°ºo]\.?) (?:de )?(?:s[ée]curit[ée] sociale|fiscal|seguridad social|identidad)", False),
    ("plate", "VEHICLE",
     rf"(?:{_LICENCE}|number|registration|vehicle|car) (?:plate|tag)(?: {_NOUN})?|plate(?: {_NOUN})?|tag {_NOUN}|"
     rf"(?:vehicle|car) (?:registration|reg)(?: {_NOUN})?|reg\.? {_NOUN}|reg|registration(?=\s*[:=])|registered as|vrm", True),
    ("device", "ID",
     rf"(?:(?:device|implant|product|hardware|equipment|unit) )?serial(?: {_NOUN})?|s/n|"
     rf"(?:device|hardware|handset|equipment|implant|sim|advertising|cookie|android|vendor|machine|terminal|sensor|pacemaker|installation|biometric|fingerprint|vehicle(?: identification)?) {_NOUN}|asset tag|"
     rf"(?:imei|imsi|iccid|meid|udid|idfa|gaid|uuid|guid|mac address|vin)(?: {_NOUN})?|(?:serien|ger[äa]te)nummer|serienummer|{_NUMBER_OF}s[ée]rie|{_NUMBER_OF}ser[ií]e", False),
    ("person", "ID", rf"(?:personal|mitarbeiter|versicherungs|patienten|mitglieds)(?: ?nummer| ?nr\.?)|personeelsnummer|matricule|matr[ií]cula|matricola|legajo|"
     rf"{_NUMBER_OF}(?:employ[ée]e?|empleado|dipendente|salari[ée]|patient|paciente|adh[ée]rent|socio|membre)", False),
    ("licence", "ID",
     rf"(?:certificate|cert|certification|(?:(?:driver'?s?|driving|medical|professional|nursing|pilot|state|business) )?{_LICENCE}|permit|credential|"
     rf"accreditation|registration|enrol?lment|bar|npi|dea) {_NOUN}|npi", False),
    ("licence", "ID", rf"(?:(?:driver'?s?|driving|medical|professional|nursing|pilot|state|business) )?{_LICENCE}|certificate|permit", True),
    ("person", "ID",
     r"(?:customer|cust\.?|client|shopper|buyer|patron|purchaser|subscriber|member|membership|employee|emp\.?|staff(?: member)?|personnel|worker|payroll|badge|contractor|operator|officer|agent|crew|clock|provider|physician|"
     r"(?:account|policy|card) ?holder|account|acct\.?|(?:(?:health|insurance|medical|dental) )?(?:policy|plan|insurance|group|coverage|scheme)(?: (?:policy|plan|member|beneficiary|group|card))?|"
     r"health card|insured|beneficiary|medicare|medicaid|patient|student|pupil|applicant|candidate|participant|subject|user|profile|person|"
     rf"resident|tenant|guest|visitor|passenger|travell?er|donor|voter|loyalty|rewards|frequent flyer|contact) {_NOUN}|hicn|"
     r"kunden(?: ?nummer| ?nr\.?| id)|kundennr\.?|(?:num[ée]ro|n[°ºo]\.?|code|identifiant) (?:de )?client|(?:n[úu]mero|c[óo]digo|n[°ºo]\.?|id) (?:de |do )?cliente|"
     r"klant(?:en)? ?nummer|codice cliente|numer klienta|kund ?nummer|crm {_NOUN}".replace("{_NOUN}", _NOUN), False),
    ("card", "CREDIT_CARD",
     rf"(?:(?:credit|debit|payment|bank|prepaid|corporate) )?card(?: {_NOUN})?|visa(?: card)?(?: {_NOUN})?|master ?card|amex|american express|cc(?: {_NOUN})?", True),
    ("site", "URL", r"(?:personal |company |web )?(?:website|web ?site|homepage|home page|web ?page|web address|site)|(?:personal|facebook|linkedin|profile) (?:page|link|url)|"
     r"profile|blog|portfolio|linkedin|facebook|instagram|twitter|github", True),
    ("unique", "ID",
     r"(?:unique|record|reference|ref|tracking|confirmation|booking|reservation|transaction|session|case|claim|file|application|"
     rf"ticket|dossier|matter|payment|receipt) {_NOUN}|unique (?:record )?(?:id|identifier)|reference|ref\.?|identifier(?: {_NOUN})?|uu?id|id|(?:akten|vorgangs|dossier|sendungs|buchungs|referenz)(?:zeichen|nummer|nr\.?)|"
     rf"{_NUMBER_OF}(?:dossier|r[ée]f[ée]rence|expediente|referencia|pratica|riferimento|suivi|commande)", True),
    # Without "ID" or "number", only a clear code right beside it counts: "employee E10442"
    ("bare", "ID", r"customer|cust\.?|client|member|subscriber|employee|staff member|worker|colleague|patient|badge|policy|account|case|claim|file|device|handset|vehicle|student|applicant|claimant|passenger|policy ?holder", False),
]


def _any_spelling(label: str) -> str:
    label = re.sub(r"\b(customer|client|employee|member|patient)\b", r"\1(?:['’]s)?", label)
    return re.sub(r" \??", lambda m: r"[ \u00a0_\-]*" if m.group() == " ?" else r"[ \u00a0_\-]?", label)


_GROUPS = [(kind, entity_type, strict) for kind, entity_type, _, strict in _LABELS]
_LABEL = re.compile(r"(?<![^\W_])(?:" + "|".join(f"(?P<g{i}>{_any_spelling(label)})" for i, (_, _, label, _) in enumerate(_LABELS))
                    + r")(?:(?<=#)|s?(?![^\W_]))", re.IGNORECASE)
# "product ID", "part reference": things, not people
_THING_BEFORE = re.compile(
    r"\b(?:product|part|item|model|order|invoice|build|commit|app|process|thread|template|project|lot|batch|sku|image|layer|page|post|article|"
    r"event|trace|span|request|resource|object|node|cluster|class|element|section|chapter|figure|table|room|flight|route|store|warehouse|asset|"
    r"bug|issue|catalog(?:ue)?|drawing|schema|branch|version|job|task|run|test|key|column|row|field|type)[ _\-]?$", re.IGNORECASE)

# --- From the label to the value --------------------------------------------------------

_QUOTE = "\"'`“”‘’"
_VERB = r"(?:is|was|as|are|reads?|reading|shows?|equals|being|be|been|says?|contains?)"
_MARKS = rf"(?:[{_QUOTE}\])*>]|</?\w{{1,10}}>){{0,4}}"
_STRAIGHT = re.compile(
    rf"\.?{_MARKS}[ \t\u00a0]*(?:\([^()\d\n]{{1,25}}\))?[ \t\u00a0]*"
    rf"(?P<sign>(?:(?:=>|:=|==?|->|→|\.{{2,20}}|[:|#–—\-/_^]|,(?=[ \"'])|\b{_VERB}\b(?:[ ]*:)?){_MARKS}[ \t\u00a0]*){{0,3}})(?P<line>\r?\n[ \t]*(?:\n[ \t]*)?(?:(?:[-*•]|\d{{1,2}}[.)])[ \t]+)?)?"
    rf"(?P<open>[{_QUOTE}(\[*<]{{0,3}})", re.IGNORECASE)
# "on file is", ", which is", "you have for me is"
_WORDS = re.compile(rf"\)?,?(?:[ ]+[a-z][a-z'’]*){{0,6}}?(?:[ ]+{_VERB}(?:[ ]*:?[ ]+|:[ ]*\n+[ \t]*)|[ ]*:[*_]{{0,2}}[ ]*(?:\n{{0,2}}[ \t]*(?:[-*•]|\d{{1,2}}[.)])[ \t]+)?)(?P<open>[{_QUOTE}(]{{0,2}})", re.IGNORECASE)
# "set the password to", "passcode, type", "has been changed to"
_SET_TO = re.compile(rf",?(?:[ ]+[a-z]+){{0,5}}?[ ]+(?:to|type|enter|use|try)[ ]*:?[ ]+(?P<open>[{_QUOTE}(]{{0,2}})", re.IGNORECASE)
# "... your member ID?" and the answer on the next line, after the speaker's name
_ANSWER = re.compile(rf"[^\n?]{{0,40}}\?[^\n]{{0,20}}\n+(?:[^\n:]{{0,30}}:[ \t]*)?(?:[A-Za-z][a-z'’]*[,.]?[ ]+){{0,6}}?(?P<open>[{_QUOTE}]?)(?=\S*\d|[A-Z]{{1,5}} \S*\d|\S+[ ]*(?:\n|$))")
_BEFORE = re.compile(r"(?:[ ]+(?:is|was|as)(?:[ ]+[a-z]+){0,6}?[ ]+(?:the|my|your|his|her|their|our|a|an)[ ]+(?:\w+[ ]+)?|[ ]+as[ ]+|[ ]*\n[ \t]*[\^(*\-]{1,3}[ ]?|"
                     r"[ ]+[(\[](?:the |my |your |his |her |their )?)$")
# {"type": "customer id", "value": "4821"}, <field name="login"><value>
_NESTED = re.compile(r"[\"'][^\n\w]{1,8}(?:value|val|text|content|data|answer)[\"']?[ ]*[:=>][ ]*(?P<open>[\"']?)", re.IGNORECASE)

# --- Values -------------------------------------------------------------------------------

_TOKEN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9]|[-./_#:+*&~]{1,2}(?=[A-Za-z0-9]))*")
_MORE = re.compile(r"[ \u00a0]([A-Z0-9](?:[A-Z0-9]|[-./](?=[A-Z0-9]))*)(?![\w@%])")
_LEAD = re.compile(r"[A-Z]{1,5}(?=[ \u00a0](?=[A-Z]{0,3}\d)[A-Z0-9])")
_NOT_LEAD = {"NO", "ID", "IS", "THE", "AND", "OR", "FOR", "TO", "IN", "ON", "OF", "AT", "BY", "DOB", "SSN", "SIN", "MRN", "TEL", "FAX", "IP", "EXP", "CVV",
             "PIN", "USA", "UK", "US", "AM", "PM", "DATE", "NAME", "PHONE", "CELL", "EMAIL", "TYPE", "WAS", "HAS", "NOT", "FROM", "WITH", "ZIP", "AGE", "SEX",
             "DOS", "DOD", "TIN", "EIN", "NPI", "DEA", "ALL", "NEW", "USD", "CAD", "EUR", "GBP", "PAGE", "ROOM", "UNIT", "IBAN", "VISA", "CARD", "REF"}
_UNIT_AFTER = re.compile(r"\s?(?:%|(?:percent|days?|weeks?|months?|years?|hours?|minutes?|seconds?|times|units?|items|pages|people|seats|ms|kb|mb|gb|cm|mm|kg|points?|"
                         r"characters?|digits?|copies|cases|participants|members|customers|employees|users)\b)", re.IGNORECASE)
# Standards, laws and software licences: "RFC 2822", "ISO-9001", "AGPL-3.0", CVE-2024-1234. Numbers in code: 0x1f
_PUBLIC = re.compile(r"(?:RFC|ISO|IEC|IEEE|ANSI|DIN|PEP|CVE|CWE|USC|CFR|ICD|CPT|[AL]?GPL|MPL|EPL|BSD|CC|Apache|HTTPS?|USB|UTF|SHA|AES|RSA|TLS|SSL|X509|COVID)"
                     r"(?![A-Z])[ \-/]?(?:[A-Z]{2}(?:-[A-Z]{2})?-)?v?\d{0,5}(?:[\-.:/]\d{1,5}){0,2}(?:_\w+)?|0[xob][0-9a-f_]{1,17}", re.IGNORECASE)
# Years, dates, times, amounts, versions, "3rd", "12-month", "covid-19", int32
_NOT_A_CODE = re.compile(
    r"(?:19|20)\d\d(?:[-/](?:19|20)?\d\d)?|\d{1,2}[-/.]\d{1,2}[-/.](?:19|20)\d\d|(?:19|20)\d\d[-/.]\d{1,2}[-/.]\d{1,2}(?:T[\d:.]+Z?)?|"
    r"\d{1,2}[-/]\d{1,2}[-/]\d\d|\d{1,2}:\d\d(?::\d\d)?(?:am|pm)?|\d{1,6}\.\d{1,2}|(?-i:\d+(?:st|nd|rd|th|x|k|m|s|ms|px|am|pm|d|h|gb|mb|kb))|"
    r"v\d{1,3}(?:\.\d+)*|(?!\d{3}\.\d{3}\.\d\d)\d{1,3}(?:\.\d{1,3}){2}|u?int\d+|float\d+|varchar\d*|utf-?\d+|base\d\d|sha-?\d+|md5|oauth2?|"
    r"(?-i:[a-z]+-\d{1,2}|\d+-[a-z]+(?:-[a-z]+)*)|x{3,}", re.IGNORECASE)


def _groups(text: str, start: int, at: int) -> int:
    """The end of a value written in groups: "482 113 992", "AB 1234 CD"."""
    if sum(c.isalnum() for c in text[start:at]) > 7:
        return at
    for _ in range(6):
        m = _MORE.match(text, at)
        if not m or sum(c.isalnum() for c in m[1]) > 7 or _UNIT_AFTER.match(text, m.end()) or (_NOT_A_CODE.fullmatch(m[1]) and not m[1].isdigit()):
            break
        if m[1].isalpha() and (len(m[1]) > 3 or m[1] in _NOT_LEAD or re.match(r"[ \t]*[:=#]|[ ][A-Z]{2}", text[m.end():m.end() + 14])):
            break
        at = m.end()
    return at


def code_at(text: str, at: int, strict: bool = False) -> Optional[Tuple[int, int]]:
    """The whole number or code that starts here, or None if it does not look like one."""
    first = at
    if text[at:at + 1] == "#":
        at += 1
    lead = _LEAD.match(text, at)
    if lead and lead.group() not in _NOT_LEAD:
        end = _groups(text, at, lead.end())
        return (first, end) if sum(c.isdigit() for c in text[at:end]) >= 2 and not _PUBLIC.fullmatch(text, at, end) else None
    m = _TOKEN.match(text, at)
    if not m or (at and text[at - 1] in "$€£@") or text[m.end():m.end() + 1] in ("@", "(", "%"):
        return None
    value = re.sub(r"(?:[/_.][a-z]{3,}\d?)+$", "", m.group())  # 4821/details, 4821_scan.pdf
    letters, digits = sum(c.isalpha() for c in value), sum(c.isdigit() for c in value)
    stop = at + len(value)
    end = _groups(text, at, stop) if value == value.upper() else stop
    if _NOT_A_CODE.fullmatch(value) and end == stop:
        return None
    if _PUBLIC.fullmatch(text, at, end) or re.fullmatch(r"\d{1,2}\.\d{1,2} [A-Z]{1,2}", text[at:end]):  # 3.3 V
        return None
    size = sum(c.isalnum() for c in text[at:end])
    if not digits or size < (5 if strict else 3) or (letters and value == value.lower() and (size < 5 or digits < 2)):
        return None
    if (digits <= 3 and re.match(r",\d{3}(?!\d)", text[m.end():m.end() + 5])) or (value.isdigit() and end == stop and _UNIT_AFTER.match(text, end)):
        return None
    return first, end


@lru_cache(maxsize=1)
def _ordinary() -> FrozenSet[str]:
    return frozenset(Path(hush_engine.data.__file__).with_name("common_words.txt").read_text(encoding="utf-8").split())


_CAPITALS = re.compile(r"[A-Z]{5,14}(?![A-Za-z0-9@/]|-\w|[ ][A-Z]{2,})")


def _letters_at(text: str, at: int) -> Optional[Tuple[int, int]]:
    """A code without digits: "QXKRTL". Not a word, and not part of a line in capitals."""
    m = _CAPITALS.match(text, at)
    if not m or m.group().lower() in _ordinary() or m.group().rstrip("S").lower() in _ordinary() or re.search(r"[A-Z]{2}[ ]$", text[max(0, at - 3):at]):
        return None
    return m.span()


# Three digits on the back of a card, or the code that goes with it
_PIN_VALUE = re.compile(r"\d{3,8}(?![\w%°]|[.,:/\-]\d|[ ](?:digits?|characters?|times|people|users|cards?)\b)")
_BIC_VALUE = re.compile(r"(?=[A-Z0-9]*[A-Z]{4})[A-Z]{4}[A-Z0-9]{4,7}(?![\w\-])")
# "sid=8f2c; Path=/; Secure": a cookie and what the browser may do with it
_ATTRIBUTE = r"(?:Path|Domain|Expires|Max-Age|HttpOnly|Secure|SameSite|Priority|Partitioned)"
_COOKIE_VALUE = re.compile(rf"[A-Za-z_][\w.\-]{{1,40}}=(?![=\s])[^\s;,\"'<>`()\[\]{{}}|]{{2,600}}"
                           rf"(?:;[ ]?(?:{_ATTRIBUTE}(?:=(?:[A-Z][a-z]{{2}}, [^;\n\"'<>|)]{{8,24}}(?:GMT|UTC)|[^\s;\"'<>`|)\]]{{0,80}}))?|[A-Za-z_][\w.\-]{{1,40}}=[^\s;,\"'<>`()|]{{1,300}})){{0,12}}")
_SHORT_SHAPES = {"pin": _PIN_VALUE, "bic": _BIC_VALUE, "cookie": _COOKIE_VALUE}


def _short_at(kind: str, text: str, at: int) -> Optional[Tuple[int, int]]:
    m = _SHORT_SHAPES[kind].match(text, at)
    if not m or (kind == "bic" and m.group().lower() in _ordinary()):
        return None
    return m.start(), m.start() + len(m.group().rstrip(".,"))


_USER_VALUE = re.compile(r"@?(?=[\w.\-]{3})[A-Za-z][\w\-]{0,29}(?:\.[A-Za-z0-9][\w\-]{0,29}){0,3}(?![\w@(=]|://)")
_PHONE_VALUE = re.compile(r"(?:\+|\()?\d(?:[ ().\-/\u00a0]{0,2}\d){5,14}(?![\w]|[.,]\d)")
_DAY = r"(?:0?[1-9]|[12]\d|3[01])"
_DATE_VALUE = re.compile(
    rf"\d{{4}}[-/.]\d{{1,2}}[-/.]\d{{1,2}}(?!\d)|\d{{1,2}}(?P<dash>[-/.])[ ]?\d{{1,2}}(?P=dash)[ ]?(?:\d{{4}}|\d\d)(?!\d)|(?:19|20)\d{{6}}(?!\d)|\d{{4}}(?:19|20)\d\d(?!\d)|"
    rf"(?:the )?{_DAY}(?:st|nd|rd|th)?(?:[ ]|-)(?:of )?{_MONTH}(?:(?:,? |-)(?:\d{{4}}|\d\d)(?!\d))?(?![a-z])|{_MONTH} {_DAY}(?:st|nd|rd|th)?(?:,? \d{{4}})?(?!\w)", re.IGNORECASE)


def _user_at(text: str, at: int) -> Optional[Tuple[int, int]]:
    m = _USER_VALUE.match(text, at)
    if not m:
        return None
    value = m.group().lstrip("@")
    if "_" in value and value == value.upper():  # A constant
        return None
    if value.lower() in _ordinary() or value.lower() in _PROSE | _RULE_WORDS or (value.isalpha() and len(value) < 5) or _PLACEHOLDER.match(value) or _NOT_A_CODE.fullmatch(value) or re.fullmatch(r"(?i:[a-z_]+\.(?:py|js|txt|html?|pdf|com|org|net|exe|sh|json|ya?ml))", value):
        return None
    # Two everyday words with a hyphen can be a word too: "read-only"
    if "-" in value and any(len(w) < 4 for w in value.split("-")) and not re.search(r"\d", value):
        return None
    if value.isalpha() and value == value.capitalize() and (len(value) < 6 or value[:3] not in ("The", "Mr", "Its")):
        return None
    return m.end() - len(value), m.end()


_CARD_VALUE = re.compile(r"\d(?:[ \u00a0\-]?\d){11,18}(?![\w\-])")


def _plate_at(text: str, at: int) -> Optional[Tuple[int, int]]:
    found = code_at(text, at)
    if found:
        value = re.sub(r"[^A-Za-z0-9]", "", text[slice(*found)])
        if 4 <= len(value) <= 11 and (any(c.isalpha() for c in value) or len(value) >= 5):
            return found
    return None


_ADDRESS = re.compile(r"(?:https?://|www\.)[^\s\"'<>|,;)\]]+[^\s\"'<>|,;)\].?!:]", re.IGNORECASE)
# A page right under the site's name. Company pages, groups, posts and repositories have a longer path. An
# organisation on GitHub or Facebook has the same kind of address as a person, and is hidden with them.
_PROFILE = re.compile(r"(?<![\w.\-/@])(?:https?://)?(?:www\.|[a-z]{2}\.)?(?:linkedin\.com/in|facebook\.com|instagram\.com|twitter\.com|x\.com|github\.com|t\.me|tiktok\.com|"
                      r"medium\.com|youtube\.com|venmo\.com|threads\.net)/@?[\w.\-]{3,40}(?=$|[^\w/.\-]|/?(?:\s|$)|\.(?:\s|$))", re.IGNORECASE)
_NOT_A_PROFILE = re.compile(r"/(?:watch|about|login|signup|help|terms|privacy|policies|settings|explore|features|pricing|search|home|jobs|company|groups?|events?|share|intent|hashtag|"
                            r"marketplace|trending|topics|sponsors|collections|orgs|enterprise|security|apps|codespaces|new|notifications|messages|"
                            r"compose|i|reels?|stories|shorts|feed|results|playlist|channel|gaming|tag|topic|pages|business|legal|contact|support|blog)$", re.IGNORECASE)


# A plate in running text: "a grey van, KL 07 AB 1234, left". The sentence is about a vehicle, and the shape fits
_VEHICLE = re.compile(
    r"\b(?:cars?|vehicles?|trucks?|vans?|suv|sedan|motor(?:cycle|bike)|scooter|lorr(?:y|ies)|pick-?up|minivan|coupe|hatchback|trailer|taxi|cab|parked|parking|towed|"
    r"toll|plates?|number ?plate|registered|toyota|honda|ford|chevrolet|chevy|nissan|hyundai|kia|mazda|subaru|volkswagen|vw|bmw|audi|mercedes|tesla|jeep|dodge|"
    r"renault|peugeot|fiat|opel|vauxhall|volvo|skoda|seat|citro[eë]n|lexus|porsche|suzuki|mitsubishi)\b", re.IGNORECASE)
_PLATE_SHAPE = re.compile(r"(?<![\w\-./$€£#])(?=[A-Z0-9 \-]*\d)(?=[A-Z0-9 \-]*[A-Z])[A-Z0-9]{1,10}(?:[ \-][A-Z0-9]{1,5}){0,3}(?![\w%°]|-\w|[./]\w|,\d)")
_NOT_ON_A_PLATE = {
    "RAM", "GMC", "BMW", "VW", "KIA", "GT", "GTI", "GTS", "AMG", "TDI", "SUV", "MPG", "HP", "KM", "KG", "MPH", "KPH", "NM", "PSI", "RPM", "CC", "ABS", "AWD", "FWD", "RWD",
    "EV", "GLC", "GLE", "GLS", "CLS", "CLA", "SLK", "CBR", "YZF", "GSX", "AM", "PM", "EUR", "USD", "CAD", "GBP", "INR", "AUD", "MIN", "MAX", "EURO", "USA", "VIN", "LOT", "BAY",
    "HWY", "RTE", "EXIT", "FIG", "ISO", "DIN", "RFC", "LBS", "LB", "KW", "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC", "ID", "NO", "SAE",
    "UTC", "GMT", "EST", "PST", "CET", "ST", "ND", "RD", "TH", "AND", "THE", "OR", "MB", "GB", "KB", "MM", "CM", "FT", "PO", "BOX", "APT", "STE", "UNIT", "ROOM", "PAGE"}
_ELSEWHERE = re.compile(r"\b(?:flight|exit|highway|route|road|bay|space|level|class|category|type|engine|trim|tyres?|tires?|oil|code|standard|gate|train|bus|platform|"
                        r"apt|suite|unit|permit|ticket|invoice|claim|policy|badge)[ #:.]{1,3}$", re.IGNORECASE)


def _plates_in_prose(text: str) -> Iterator[Match]:
    for line in re.finditer(r"[^\n]+", text):
        words = [m.start() for m in _VEHICLE.finditer(line.group())]
        if not words:
            continue
        for m in _PLATE_SHAPE.finditer(text, line.start(), line.end()):
            start, end = m.span()
            if not any(-110 < start - line.start() - w < 110 for w in words) or _THING_BEFORE.search(text[max(0, start - 16):start]) \
                    or _ELSEWHERE.search(text[max(0, start - 16):start]):
                continue
            while end > start:  # The longest run of groups that makes a plate
                value = text[start:end]
                pieces = re.findall(r"[A-Z]+|\d+", value)
                size, letters = sum(map(len, pieces)), sum(len(p) for p in pieces if p.isalpha())
                if 5 <= size <= 10 and size - letters >= 2 and 1 <= letters <= 6 and (letters >= 2 or size >= 6) and 2 <= len(pieces) <= 5 \
                        and not any((p in _NOT_ON_A_PLATE and not re.match(r"[A-Z]{2}[ \-]?\d\d?[ \-]?[A-Z]{1,3}[ \-]?\d{4}$", value)) or len(p) > 4 for p in pieces if p.isalpha()) \
                        and not re.match(r"(?:19|20)\d\d[ \-]", value) and not _UNIT_AFTER.match(text, end):
                    yield Match(start, end, "VEHICLE", 0.9, "plate_in_prose")
                    break
                cut = max(value.rfind(" "), value.rfind("-"))
                end = start + cut if cut > 0 else start


# --- Secrets ----------------------------------------------------------------------------------

_PLACEHOLDER = re.compile(
    r"\$\{|\{\{|\{\w*\}|\$\(|\$[A-Z_]+$|<|%\(|\[?@|[A-Za-z_]\w*=(?!=)[A-Za-z_]|[\w.(]*\[[\w:. \-]*\]|\(?(?:os|process|self|this|config|settings|env|environ|args|options|request|req|user|data|params|secrets)[.\[]|"
    r"(?:await|new|get|return|function|lambda|none|null|nil|undefined|true|false|str|string|text|varchar.*|bytes|char|number|optional|required|"
    r"missing|invalid|incorrect|expired|wrong|reset|changed|hidden|redacted|n/a|yes|no|empty|unset|unknown|protected|encrypted|hashed|here|below|above|attached|"
    r"set|not|must|should|will|has|and|or|to|for|in|field|input|type|auth|authentication|management|manager|policy|based|expires?|valid)$|"
    r"[*•.xX_\-]+$|[A-Za-z_.]+\(|your\b|example\b", re.IGNORECASE)


def _shape(value: str) -> str:
    return "".join("9" if c.isdigit() else "A" if c.isupper() else "a" if c.islower() else c for c in value)


_RULE_WORDS = {"must", "will", "should", "when", "least", "case", "sensitive", "field", "required", "password", "characters", "enter", "use", "same", "can", "may", "never", "see"}


def _secret_at(text: str, at: int, opened: str, sign: str) -> Optional[Tuple[int, int]]:
    quote = opened[-1:] if opened and opened[-1] in _QUOTE else ""
    if quote:
        closing = {"“": "”", "‘": "’"}.get(quote, quote)
        end = text.find(closing, at, at + 400)
        if end <= at or "\n" in text[at:end]:
            return None
    else:
        at -= len(opened) - len(opened.rstrip("([*<"))  # part of the password after all
        m = re.compile(r"\S{4,400}").match(text, at)
        if not m:
            return None
        end = m.end()
        cut = re.search(r"</|&\w+=|[,;](?=[\"'])|\\n", m.group())
        if cut:
            end = at + cut.start()
        while end > at and text[end - 1] in ".,;:\"'>`" + ("" if "(" in text[at:end] else ")") + ("" if "[" in text[at:end] else "]"):
            end -= 1
    value = text[at:end]
    if len(value) < 4 or _PLACEHOLDER.match(value):
        return None
    if "\n" in sign and " " in value:  # the text under a function called get_token
        return None
    digit, letter = any(c.isdigit() for c in value), any(c.isalpha() for c in value)
    inner = value.strip("!?.,()[]*")
    mark = bool(re.search(r"[^\w\s.,'’()\-/]", value[:-1]) or re.search(r"[a-z][A-Z]", value))
    assigned = bool(re.search(r"[:=]", sign))
    if "," in sign and not (digit and "=" not in value):
        return None
    words = value.split()
    phrase = len(words) >= 3 and not (_PROSE | _RULE_WORDS) & {w.lower() for w in words}
    if quote and (assigned or (sign.strip() and phrase)):
        return (at, end) if len(words) == 1 or digit or mark or phrase else None
    if " " in value:
        return None
    if re.fullmatch(r"[A-Za-z]{3,}(?:[-_.][A-Za-z]{3,}){2,}", value) and (sign.strip() or value != value.lower()):
        return at, end  # coffee-orange-silver
    if not quote and mark and digit and len(value) <= 12:  # "V9#d C5#f"
        shape = _shape(value)
        for _ in range(4):
            m = re.match(r"[ ](\S{3,12})", text[end:end + 14])
            if not m or _shape(m[1].rstrip(".,;")) != shape:
                break
            end += 1 + len(m[1].rstrip(".,;"))
    if digit and (letter or mark or len(value) >= 6 or (sign.strip() and len(value) >= 4)) and not _NOT_A_CODE.fullmatch(inner):
        return at, end
    if not assigned:
        # "the password is Windowsilver"
        named = value[0].isupper() and len(value) >= 6 and value.isalpha() and value != value.upper() and text[at - 1:at] in " \"'"
        return (at, end) if sign.strip() and (mark or named) and len(value) >= 6 else None
    if not quote and (m := re.match(r"[a-z]{3,}(?: [a-z]{3,}){3,7}(?=[ \t]*(?:[\n.;,)|/]|$))", text[at:at + 120])) and not (_PROSE | _RULE_WORDS) & set(m.group().split()):
        return at, at + m.end()  # correct horse battery staple
    # A plain word is a password only as all that is assigned
    alone = not text[end:end + 60].split("\n")[0].strip(" \t\r\"'.,;")
    return (at, end) if mark or (alone and len(value) >= 6 and inner.isalpha() and " = " not in sign) else None


# --- Putting label and value together -------------------------------------------------------------

_STATUS = re.compile(r"(?i:(?:in)?active|failed|passed|enabled|disabled|expired|revoked|(?:in)?valid|pending|success(?:ful)?|required|ipv[46]|(?:aes|sha|rsa)-?\d{3,4})")


def _value_at(kind: str, strict: bool, text: str, at: int, opened: str, sign: str) -> Optional[Tuple[int, int]]:
    if kind == "secret":
        found = _secret_at(text, at, opened, sign)
        value = text[slice(*found)] if found else ""
        # Markdown: "**Rotation", "Policy:**", "|-----"
        bare = value.strip("*_:|#")
        return None if not any(c.isalnum() for c in bare) or _STATUS.fullmatch(bare) or (bare != value and (bare.isalpha() or value.startswith("**"))) else found
    if kind == "card":
        m = _CARD_VALUE.match(text, at)
        return m.span() if m else None
    if kind == "plate":
        return _plate_at(text, at)
    if kind in _SHORT_SHAPES:
        return _short_at(kind, text, at)
    if kind == "username":
        return _user_at(text, at)
    if kind in ("phone", "birth"):
        m = (_PHONE_VALUE if kind == "phone" else _DATE_VALUE).match(text, at)
        return m.span() if m else None
    if kind == "site":
        m = _ADDRESS.match(text, at)
        return m.span() if m else None
    return code_at(text, at, strict) or (_letters_at(text, at) if kind in _LETTERS else None)


_LETTERS = {"person", "unique", "device", "bare"}


class _Label(NamedTuple):
    start: int
    end: int
    kind: str
    entity_type: str
    strict: bool


def _labels(text: str) -> Iterator[_Label]:
    for m in _LABEL.finditer(text):
        kind, entity_type, strict = _GROUPS[int(m.lastgroup[1:])]
        if kind in ("unique", "licence") and _THING_BEFORE.search(text[max(0, m.start() - 16):m.start()]):
            continue
        yield _Label(m.start(), m.end(), kind, entity_type, strict)


# "4821-A, 4822-B and 4823-C", "from 4821-A to 4822-B", "not 4821", a list with bullets or numbers
_NEXT = re.compile(rf"[{_QUOTE}]?(?:[ ]*[,;][ ]*(?:and[ ]+|or[ ]+|not[ ]+|but[ ]+(?:[a-z]+[ ]+){{1,4}})?|[ ]+(?:and|or|nor|to|not|&|/|->|→|but[ ]+(?:[a-z]+[ ]+){{1,4}})[ ]+|"
                   rf"[ ]*\r?\n[ \t]*(?:[-*•]|\d{{1,2}}[.)])[ \t]+)(?P<open>[{_QUOTE}(]?)")
_FAR = {"secret", "national", "plate", "device", "licence", "person", "unique", "card", "phone", "birth", "username", "pin", "bic", "cookie", "bank"}
_LINKED = re.compile(rf"(?:\b(?:is|was|be|been|says?|said|reads?|have|has|got|yes|down|contains?|entered|typed|of|named|as|like|it['’]s)[:,]?|[:>{_QUOTE}])[ ]*[{_QUOTE}(]?$|[.!?][ ]+$", re.IGNORECASE)


def _clear(kind: str, text: str, found: Optional[Tuple[int, int]]) -> bool:
    """A code that could not be a quantity, a product or a word, also at some distance from its label."""
    if not found or kind in ("card", "phone", "birth", "username", "bic", "cookie"):
        return bool(found)
    value = text[slice(*found)]
    digits, letters = sum(c.isdigit() for c in value), sum(c.isalpha() for c in value)
    if _THING_BEFORE.search(text[max(0, found[0] - 16):found[0]]) or re.match(r"[^\W\d_]+ [a-z]", value):
        return False
    if kind == "pin":  # Too short to be sure of: it needs "is" or a colon
        return False
    if kind == "secret":
        return len(value) >= 7 and (digits >= 1 or bool(re.search(r"[!?#$%&*+=]", value[1:-1])))
    return digits >= 2 and (letters > 0 or (kind != "plate" and digits >= 6))


def _further(label: _Label, text: str, at: int) -> Iterator[Tuple[int, int]]:
    for _ in range(50):
        m = _NEXT.match(text, at)
        found = m and _value_at(label.kind, True, text, m.end(), m["open"], "is")
        if m and not found and label.kind in _LETTERS:
            found = code_at(text, m.end())
        if found and re.match(r"[A-Za-z_]\w*=", text[found[0]:found[1]]):
            return
        # "whose username is gholt and lives there", "- Minimum length"
        many = label.kind == "username" and text[label.end - 1] in "sS"  # "Logins: gholt, rmarsh"
        if found and label.kind in ("username", "secret") and not many and text[slice(*found)].strip("*_:.").isalpha():
            return
        # A list names its label once, so its later items may be plainer
        if not found or sum(c.isalnum() for c in text[slice(*found)]) < 4 or _THING_BEFORE.search(text[max(0, found[0] - 16):found[0]]):
            return
        yield found
        at = found[1]


_RANGE = re.compile(r"\d{1,3}(?:\.\d+)?(?:-\d{1,3}(?:\.\d+)?)?")  # "Reference range: 150-450"
# "R001", "NFR02": the rows of a list, not somebody's number
_ROW_NAME = re.compile(r"[A-Z]{1,5}-?0\d{1,2}")


_SAYS = {"secret": r"\b(?:is|was|of|says?|said|reads?|yes|typed|entered)[,]?[ ]+$",
         "username": rf"\b(?:is|was|named|of|as|out to be|should be|says?|said|reads?|yes|typed|entered|contains?)[:,]?[ ]+[{_QUOTE}]?$|[:{_QUOTE}][ ]*$"}


def _alone(text: str, found: Tuple[int, int], link: str) -> bool:
    """After "it is" anything goes. At the start of a sentence the value must be all of it."""
    return link[:1] not in ".!?" or bool(re.match(r"[.!?\n]|$", text[found[1]:found[1] + 1]))


def _far(label: _Label, text: str, since: int, until: int) -> Optional[Tuple[int, int]]:
    """The first clear code after a label in the same paragraph, or else the last one before it."""
    after = text[label.end:min(until, label.end + 150)]
    blank = re.search(r"(?<!:)\n[ \t]*\n", after)
    for m in re.finditer(rf"(?<![^\s(\[{_QUOTE}])[^\s(\[{_QUOTE}]", after[:blank.start()] if blank else after):
        at = label.end + m.start()
        linked = _LINKED.search(text[max(label.end, at - 16):at])
        found = _value_at(label.kind, not linked, text, at, "", "is")
        if not found or (label.kind == "username" and not linked):
            continue
        # 'reset it with "Forgot"', "the rules are: Minimum"
        if label.kind in ("secret", "username") and text[slice(*found)].isalpha() and not re.search(_SAYS[label.kind], linked.group() if linked else ""):
            continue
        if label.strict and _RANGE.fullmatch(text[slice(*found)]):
            continue
        if _clear(label.kind, text, found) or (linked and sum(c.isalnum() for c in text[slice(*found)]) >= (3 if label.kind == "pin" else 4) and _alone(text, found, linked.group())):
            return found
    start = max(since, label.start - 70)
    start = max(start, text.rfind("\n", start, label.start) + 1)
    if label.kind == "secret":  # Not from the sentence or cell before
        start = max([start] + [start + m.end() for m in re.finditer(r"[.!?|][ ]+", text[start:label.start])])
    last = None
    for m in re.finditer(rf"(?<![^\s(\[{_QUOTE}])[^\s(\[{_QUOTE}]", text[start:label.start]):
        found = _value_at(label.kind, True, text, start + m.start(), "", "is")
        if label.kind != "username" and _clear(label.kind, text, found) and found[1] <= label.start:
            last = found
    return last


def _beside_labels(text: str) -> Iterator[Match]:
    labels = list(_labels(text))
    for i, label in enumerate(labels):
        found = None
        m = _STRAIGHT.match(text, label.end)
        inside = re.compile(r"[ ][(\[](?=([^()\[\]\n]{4,40})[)\]])").match(text, label.end)
        if inside and label.kind in ("bare", "username"):  # "The customer (QXKRTL) agreed"
            got = _value_at(label.kind, False, text, inside.end(), "", "is")
            if got and got[1] == inside.end(1):
                yield Match(*got, label.entity_type, 0.95, f"labelled_{label.kind}")
                continue
        # customer_id_4821_scan.pdf and /customer_id/4821 are file names and paths, but file_encoding and handle/close are code
        if m and re.match(r"[_/]", m["sign"]) and (label.kind in ("bare", "username", "secret") or not re.match(r"[A-Z0-9]*\d|[A-Z]{5}", text[m.end():m.end() + 12])):
            m = None if label.kind != "secret" and label.kind != "username" or text[label.end:label.end + 1] in ("_", "/") else m
        if m:
            found = _value_at(label.kind, label.strict or "," in m["sign"], text, m.end(), m["open"], m["sign"] + (m["line"] or ""))
            if label.kind == "secret" and text[label.end:label.end + 1] == ".":
                found = None
            # "It handles preprocessing": a plain word is a user name only after a sign or a clear label
            if found and label.kind == "username" and not m["sign"].strip() and not m["open"] and text[slice(*found)].isalpha() \
                    and re.match(r"handle|log ?ins", text[label.start:label.end], re.IGNORECASE):
                found = None
            # "Staff number: 2007", "access code 4366"
            if not found and ((label.kind == "person" and ":" in m["sign"]) or (label.kind == "secret" and text[label.end - 4:label.end].lower() == "code")):
                year = re.compile(r"\d{4,8}(?![\w%]|[.,/\-]\d)").match(text, m.end())
                found = year and year.span()
        if label.kind == "bare":
            if not m:
                continue
            sure = found and (re.search("[:#=]", m["sign"]) or re.fullmatch(r"\d{4,}", text[slice(*found)]))
            if _clear(label.kind, text, found) or sure:
                yield Match(*found, label.entity_type, 0.95, "labelled_bare")
                for more in _further(label, text, found[1]):
                    yield Match(*more, label.entity_type, 0.95, "labelled_bare")
                continue
        for link in (_NESTED, _WORDS, _SET_TO, _ANSWER):
            if label.kind == "bare" or (link is _SET_TO and label.kind not in ("secret", "pin")):
                continue
            if not found and (m := link.match(text, label.end)):
                found = _value_at(label.kind, label.strict, text, m.end(), m["open"], "is")
                between = text[label.end:m.end()]
                if found and label.kind == "secret" and text[slice(*found)].istitle() and text[slice(*found)].lower() in _ordinary():
                    found = None  # "... to this address. The Client"
                if found and link is _WORDS and ":" in between and not re.search(_VERB, between):
                    value = text[slice(*found)].strip("*_")
                    # "Reference range: 150-450"
                    if (label.strict and _RANGE.fullmatch(value)) or (label.kind in ("secret", "username") and value.isalpha()):
                        found = None
        # "48213-AB is my customer number", "48213-AB (customer number)"
        before_at = max(0, label.start - 40)
        b = _BEFORE.search(text[before_at:label.start])
        if b and (label.kind != "bare" or "(" in b.group()):
            value_end = before_at + b.start()
            start = max(0, value_end - 60)
            start = max(start, text.rfind("\n", start, value_end) + 1)
            for p in list(re.finditer(r"[^\s\"'“”`(),;]+", text[start:value_end]))[-6:]:
                got = _value_at(label.kind, label.strict, text, start + p.start(), "", "is")
                if got and label.kind == "secret" and text[slice(*got)].lower() in _ordinary():
                    continue  # "The Client is responsible for keeping the password safe"
                if got and got[1] <= value_end and not text[got[1]:value_end].strip("\"'”`’.)!?"):
                    yield Match(*got, label.entity_type, 0.95, f"labelled_{label.kind}")
                    found = found or got
                    break
        if not found and label.kind in _FAR:
            found = _far(label, text, labels[i - 1].end if i else 0, labels[i + 1].start if i + 1 < len(labels) else len(text))
        if found:
            yield Match(*found, label.entity_type, 0.98, f"labelled_{label.kind}")
            for more in _further(label, text, found[1]):
                yield Match(*more, label.entity_type, 0.95, f"labelled_{label.kind}")


# --- Tables and SQL: the label heads a column --------------------------------------------------------

_CELL = {d: re.compile(rf'[ ]*"(?:[^"\n]|"")*"[ ]*(?={re.escape(d)}|$)|[^{re.escape(d)}]*') for d in ",;\t|"}


def _cells(line: str, delimiter: str) -> List[Tuple[int, int]]:
    if delimiter == "  ":
        return [m.span() for m in re.finditer(r"\S+(?: \S+)*", line)]
    out, at = [], 0
    while True:
        end = _CELL[delimiter].match(line, at).end()
        a, b = at, end
        while a < b and line[a] in " \"'`*":
            a += 1
        while b > a and line[b - 1] in " \"'`*\r":
            b -= 1
        out.append((a, b))
        if end >= len(line):
            return out
        at = end + 1


# Under these headings one small word is a user name: "gholt"
_WHO = re.compile(r"(?:user|author|assignee|assigned to|owner|reporter|reviewer|committer|approver|account|(?:created|updated|modified|changed|performed|submitted|approved|accessed) by)s?", re.IGNORECASE)


def _whole_label(cell: str) -> Optional[_Label]:
    cell = cell.strip(" :")
    if _WHO.fullmatch(cell):
        return _Label(0, 0, "username", "USERNAME", True)
    # The last words count: "primary customer id"
    end = len(re.sub(r"[ ]*\([^()]{1,20}\)$|[ ](?:on file|on record|used|given|now|here|today)$", "", cell))
    m = next((x for x in _LABEL.finditer(cell) if x.end() == end), None)
    if not m or len(cell) > 40 or _THING_BEFORE.search(cell[:m.start()]):
        return None
    kind, entity_type, strict = _GROUPS[int(m.lastgroup[1:])]
    return _Label(0, 0, kind, entity_type, strict)


_CELL_SHAPES = {**_SHORT_SHAPES, "card": _CARD_VALUE, "site": _ADDRESS, "phone": _PHONE_VALUE, "birth": _DATE_VALUE}


def _cell_value(label: _Label, cell: str) -> bool:
    if label.kind == "secret":
        return (len(cell) >= 4 and not _PLACEHOLDER.match(cell) and not re.search(r", .*, ", cell)
                and (" " not in cell or any(c.isdigit() for c in cell)) and (len(cell) >= 6 or not cell.isalpha()) and cell.lower() not in _ordinary())
    if label.kind in _CELL_SHAPES:
        return bool(_CELL_SHAPES[label.kind].fullmatch(cell))
    if label.kind == "username":
        return _user_at(cell, 0) in ((0, len(cell)), (1, len(cell))) and (not label.strict or (cell == cell.lower() and len(cell) >= 5))
    if label.kind == "unique" and _ROW_NAME.fullmatch(cell):
        return False
    if label.kind in _LETTERS and _letters_at(cell, 0) == (0, len(cell)):
        return True
    return (3 <= len(cell) <= 45 and len(cell.split()) <= 7 and sum(c.isdigit() for c in cell) >= 2
            and not _NOT_A_CODE.fullmatch(cell) and not re.search(r"[a-z]{3,} [a-z]{2,}|[$€£%]", cell))


def find_columns(text: str) -> List[Match]:
    """Values in a table column with a private heading. Needs the text with its tabs and rows of spaces."""
    return list(_columns(text))


def _columns(text: str) -> Iterator[Match]:
    heading, delimiter, width, at = [], "", 0, 0
    for line in text.split("\n"):
        if heading:
            cells = _cells(line, delimiter)
            if len(cells) == width:
                for column, label in heading:
                    a, b = cells[column]
                    if _cell_value(label, line[a:b]):
                        yield Match(at + a, at + b, label.entity_type, 0.97, f"column_{label.kind}")
                at += len(line) + 1
                continue
            heading = []
        for d in ("|", "\t", ";", ",", "  "):
            if d in line.strip() and len(line) < 2000:
                cells = _cells(line, d)
                found = [(i, lab) for i, (a, b) in enumerate(cells) if 1 < b - a <= 40 and (lab := _whole_label(line[a:b]))]
                # A row with numbers of its own is not a heading
                if found and sum(b > a for a, b in cells) > 1 and not any(re.search(r"\d\d", line[a:b]) for a, b in cells):
                    heading, delimiter, width = found, d, len(cells)
                break
        at += len(line) + 1


_INSERT = re.compile(r"\binsert\s+into\s+[\w.`\"\[\]]+\s*\((?P<names>[^()]{1,1000})\)\s*values\s*", re.IGNORECASE)
_ROW = re.compile(r"\s*,?\s*\((?P<row>(?:'(?:[^']|'')*'|[^()'])*)\)")


def _sql(text: str) -> Iterator[Match]:
    for insert in _INSERT.finditer(text):
        names = [_whole_label(n.strip(" `\"[]\n\t")) for n in insert["names"].split(",")]
        at = insert.end()
        while any(names) and (row := _ROW.match(text, at)):
            cells = list(re.finditer(r"(?:^|,)\s*(?:'(?P<q>(?:[^']|'')*)'|(?P<v>[^,']*))", row["row"]))
            for label, cell in zip(names, cells):
                group = "q" if cell["q"] is not None else "v"
                if label and _cell_value(label, cell[group]):
                    yield Match(row.start("row") + cell.start(group), row.start("row") + cell.end(group), label.entity_type, 0.97, f"column_{label.kind}")
            at = row.end()


# --- Shapes that need no label -------------------------------------------------------------------------

_UUID = re.compile(r"(?<![\w\-])[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}(?![\w\-])", re.IGNORECASE)
_NOT_PRIVATE_UUID = re.compile(r"\b(?:build|commit|version|schema|namespace|package|class|interface|template|image|component)\W{0,3}(?:id)?\W{0,4}$", re.IGNORECASE)
_MAC = re.compile(r"(?<![\w:\-])[0-9A-F]{2}([:\-])(?:[0-9A-F]{2}\1){4}[0-9A-F]{2}(?![\w:\-])", re.IGNORECASE)
_CARD_GROUPS = re.compile(r"(?<![\w\-.])(?:[2-6]\d{3}([ \-])\d{4}\1\d{4}\1\d{4}|3[47]\d{2}([ \-])\d{6}\2\d{5})(?![\w\-]|\.\d)")
# "CUST-48213", "EMP_10442": the prefix is the label
_PREFIXED = re.compile(r"(?<![\w\-])(?:CUST|CUS|CLIENT|CLNT|CLT|CID|EMP|EMPL|MBR|MEMB|PAT|ACCT|ACC|USR|SUBS)[\-_#]?\d{3,}(?:[\-_][A-Z0-9]+)*(?![\w])")
_UK_TEMPORARY = re.compile(r"(?<![\w\-])TN[ ]?(?:0[1-9]|[12]\d|3[01])[ ]?(?:0[1-9]|1[0-2])[ ]?\d{2}[ ]?[MF](?!\w)")
_IPV4 = re.compile(r"(?<![\w.\-])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?!\w|\.\d|-\d)")
_NOT_AN_IP = re.compile(r"\b(?:v|ver|version|release|upgrade(?:d)?(?: from| to)?|section|build|firmware|clause|driver)\W{0,3}$", re.IGNORECASE)
_IPV6 = re.compile(r"(?<![\w:.])(?=[0-9a-f:]*\d)(?:[0-9a-f]{1,4}:){1,7}(?::?[0-9a-f]{1,4}(?::[0-9a-f]{1,4}){0,6}|:)(?![\w:])", re.IGNORECASE)


# Four groups, the last of two digits: 3-3-3-2 numbers in Brazil and Russia
_FOUR_GROUPS = re.compile(r"(?<![\w.\-])(?:\d{3}-\d{3}-\d{3}[ \-]\d\d|\d{3}\.\d{3}\.\d{3}-\d\d)(?![\w\-]|\.\d)")
_PLACE = re.compile(r"(?<![\w.])(?:-?\d{1,2}\.\d{3,10}[ ]?°?[ ]?[NS][ ,;/]{1,3}-?\d{1,3}\.\d{3,10}[ ]?°?[ ]?[EW]\b|"
                    r"(?:(?<=[Cc]oordinate )|(?<=[Cc]oordinates )|(?<=[Cc]oordinates: )|(?<=[Cc]oordinates:\*\* )|(?<=[Cc]oordinate:\*\* )|(?<=[|] ))"
                    r"-?\d{1,2}\.\d{4,10}[ ]-?\d{1,3}\.\d{4,10}(?!\w|\.\d))")
# "read_dev_7Kq...": the words say what the key is for, the rest is the key
_KEY = re.compile(r"(?<![\w\-/=+])(?:(?:[a-z]{2,10}[_\-]){1,3}(?=[A-Za-z]*\d)(?=[a-z0-9]*[A-Z])(?=[A-Z0-9]*[a-z])[A-Za-z0-9]{16,80}|(?=[A-Za-z]*\d)[A-Za-z0-9]{28,80})(?![\w\-/=+])")
_CHANGES = re.compile(r"[a-z][A-Z0-9]|[A-Z][0-9]|[0-9][A-Za-z]|[A-Z](?=[A-Z][a-z])")
_HEX_GROUPS = re.compile(r"(?<![\w:])[0-9a-f]{4}(?:::?[0-9a-f]{3,4}){5,9}(?![\w:])", re.IGNORECASE)
_CALL = re.compile(r"\b(?i:call|phone|ring|text|dial|reach (?:us|me|him|her|them|out)|contact|team|available|or)[^\n.\d]{0,40}?[ ](?i:at|on)?[ ]?(?P<value>0\d{1,3}[ \-]\d{3,4}[ \-]\d{3,4})(?![\w\-]|[.,]\d)")
_SET_COOKIE = re.compile(rf"(?<![\w.\-])(?=[\w.\-]{{2,40}}=[^\s;]{{2,600}};[ ]?{_ATTRIBUTE}\b)")


# Capitals, small letters, digits and marks in one word: a strong password, if the document speaks of passwords
_ABOUT_PASSWORDS = re.compile(r"pass ?word|passwd|\bpwd\b|passphrase|credential|log ?in\b|sign ?in\b|kennwort|passwort|mot de passe|contrase", re.IGNORECASE)
_STRONG = re.compile(rf"(?<![^\s:|,;>/({_QUOTE}])(?=[^\s!@#$%^&*]{{0,40}}[!@#$%^&*])[A-Za-z0-9!@#$%^&*?+~_\-]{{8,40}}(?=[.,;:]?(?:[\s|<){_QUOTE}]|$))")


def _strong_passwords(text: str) -> Iterator[Match]:
    if not _ABOUT_PASSWORDS.search(text):
        return
    for m in _STRONG.finditer(text):
        value = m.group()
        if (re.search("[a-z]", value) and re.search("[A-Z]", value) and re.search(r"\d", value) and re.search(r"[!@#$%^&*][A-Za-z0-9]|\d[!@#$%^&*]+$|[A-Za-z][!@#$%^&*]+$", value)
                and len(set(value)) >= 7 and re.search("[!@#$%^*]", value) and not re.match(r"[@#$%&*-]", value)):
            yield Match(m.start(), m.end(), "CREDENTIAL", 0.9, "strong_password")


def _shapes(text: str) -> Iterator[Match]:
    for m in _KEY.finditer(text):
        value = re.split("[_\\-]", m.group())[-1]
        # Letters and digits change places all the time in a random key, seldom in a name
        if value.lower() != value != value.upper() and len(_CHANGES.findall(value)) * 3 >= len(value) and sum(c.isdigit() for c in value) >= 3:
            yield Match(m.start(), m.end(), "CREDENTIAL", 0.9, "random_key")
    for m in _HEX_GROUPS.finditer(text):
        if re.search(r"\d", m.group()) and re.search(r"[a-fA-F]", m.group()):
            yield Match(m.start(), m.end(), "IP_ADDRESS", 0.9, "ipv6")
    for m in _CALL.finditer(text):
        yield Match(m.start("value"), m.end("value"), "PHONE_NUMBER", 0.9, "call")
    for m in _SET_COOKIE.finditer(text):
        found = _short_at("cookie", text, m.start())
        if found and not re.match(_ATTRIBUTE, text[found[0]:found[1]]):
            yield Match(*found, "CREDENTIAL", 0.95, "cookie")
    for m in _UUID.finditer(text):
        if not _NOT_PRIVATE_UUID.search(text[max(0, m.start() - 24):m.start()]):
            yield Match(m.start(), m.end(), "ID", 0.9, "uuid")
    for pattern, entity_type, kind in [(_MAC, "ID", "mac_address"), (_CARD_GROUPS, "CREDIT_CARD", "card_groups"), (_UK_TEMPORARY, "NATIONAL_ID", "uk_temporary_number"),
                                       (_FOUR_GROUPS, "NATIONAL_ID", "four_groups"), (_PLACE, "COORDINATES", "place"),
                                       (_PREFIXED, "ID", "prefixed_id")]:
        for m in pattern.finditer(text):
            yield Match(m.start(), m.end(), entity_type, 0.95, kind)
    for m in _PROFILE.finditer(text):
        if not _NOT_A_PROFILE.search(m.group()):
            yield Match(m.start(), m.end(), "URL", 0.9, "profile_page")
    for m in _IPV4.finditer(text):
        parts = [int(p) for p in m.group().split(".")]
        network = not parts[3] and text[m.end():m.end() + 1] == "/"
        if parts[0] and not network and sum(p > 9 for p in parts) >= 2 and not _NOT_AN_IP.search(text[max(0, m.start() - 20):m.start()]):
            yield Match(m.start(), m.end(), "IP_ADDRESS", 0.9, "ipv4")
    for m in _IPV6.finditer(text):
        if m.group().endswith("::") and text[m.end():m.end() + 1] == "/":
            continue  # a network, not a computer
        if m.group().count(":") >= 3 or ("::" in m.group() and len(m.group()) >= 6):
            try:
                ipaddress.IPv6Address(m.group())
            except ValueError:
                continue
            yield Match(m.start(), m.end(), "IP_ADDRESS", 0.95, "ipv6")


# Logins on a command line and in short notes: curl -u guest:x7Kq, sshpass -p 'x7Kq', "credentials: guest / x7Kq"
_LOGIN_PAIR = re.compile(
    r"\b(?:curl|http|wget|smbclient|rclone|ldapsearch)\b[^\n]{0,120}?[ ](?:-u|--user|-a|-U)[ =]?[\"']?[\w.@\-]+[:%](?P<a>[^\s\"']{4,60})|"
    r"\bsshpass[ ]+-p[ ]?[\"']?(?P<b>[^\s\"']{4,60})|"
    r"\b(?i:credentials?|log-?in(?: details| data)?|access|account|user)[ ]?(?::|=|are|is)[ ]*[\w.@\-]{2,40}[ ]*/[ ]*(?P<c>[^\s\"',;]{4,60})")
_ACCOUNT_PATH = re.compile(r"/(?:customers?|clients?|accounts?|users?|members?|patients?|subscribers?|employees?)/(?P<value>[A-Za-z0-9][\w.\-]{3,50})(?=[/?#\s\"']|$)", re.IGNORECASE)


def _logins_and_paths(text: str) -> Iterator[Match]:
    for m in _LOGIN_PAIR.finditer(text):
        group = m.lastgroup
        found = _secret_at(text, m.start(group), "", ":")
        value = text[slice(*found)] if found else ""
        if any(not c.isalpha() for c in value) or len(value) >= 12:
            yield Match(*found, "CREDENTIAL", 0.95, "labelled_secret")
    for m in _ACCOUNT_PATH.finditer(text):
        value = m["value"].rstrip(".")
        if sum(c.isdigit() for c in value) >= 3 and not _NOT_A_CODE.fullmatch(value):
            yield Match(m.start("value"), m.start("value") + len(value), "ID", 0.95, "labelled_path")


_REPEATED = {"ID", "NATIONAL_ID", "CREDENTIAL", "USERNAME", "PHONE_NUMBER", "BANK_NUMBER", "CREDIT_CARD", "FINANCIAL", "VEHICLE"}


def _again(text: str, found: List[Match]) -> Iterator[Match]:
    """A private value that has a label once is private everywhere in the document."""
    known = {}
    for m in found:
        value = text[m.start:m.end]
        if m.entity_type not in _REPEATED or not 4 <= len(value) <= 80 or value.lower() in _ordinary():
            continue
        # "2024" and "4821" can be a year or a sum too, so only a PIN is that short
        if any(c.isdigit() for c in value) and (len(value) >= 6 or (m.kind == "labelled_pin" and not re.match(r"(?:19|20)\d\d$", value))) or \
                (m.entity_type in ("USERNAME", "CREDENTIAL") and len(value) >= 6 and not value.istitle()):
            known.setdefault(value, m)
    if not known:
        return
    values = sorted(known, key=len, reverse=True)[:300]
    taken = {(m.start, m.end) for m in found}
    for m in re.finditer(r"(?<![\w\-])(?<!\d[.,])(?:" + "|".join(map(re.escape, values)) + r")(?![\w\-]|[.,]\d)", text):
        if m.span() not in taken:
            first = known[m.group()]
            yield Match(m.start(), m.end(), first.entity_type, 0.95, first.kind)


def find_labelled_ids(text: str) -> List[Match]:
    found = [m for finder in (_beside_labels, _sql, _shapes, _strong_passwords, _plates_in_prose, _logins_and_paths) for m in finder(text) if m.end > m.start]
    return found + list(_again(text, found))


# --- No segment left behind ------------------------------------------------------------------------------

_WHOLE = {"ID", "NATIONAL_ID", "BANK_NUMBER", "CREDENTIAL", "PASSPORT", "DRIVERS_LICENSE", "VEHICLE", "VEHICLE_ID", "DEVICE_ID", "CREDIT_CARD", "FINANCIAL"}
# Character by character: a repeat inside a repeat takes seconds on a run of 30 letters
_LEFT = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9]|(?<=[A-Za-z0-9])[-_]|(?<=[A-Z0-9])[./])*$")
_RIGHT = re.compile(r"(?:[-_]?[A-Za-z0-9]+|[./][A-Z0-9]+(?![a-z]))+")


def whole_code(text: str, start: int, end: int, entity_type: str) -> Tuple[int, int]:
    """Widen a match that covers only part of a hyphenated code to all of it."""
    if entity_type not in _WHOLE or end - start > 60 or not any(c.isdigit() for c in text[start:end]):
        return start, end
    left = _LEFT.search(text[max(0, start - 30):start])
    right = _RIGHT.match(text[end:end + 30])
    return start - (len(left.group()) if left else 0), end + (right.end() if right else 0)
