"""Private values with a shape or label that leaves little doubt.

These are found by exact format, check digit or label, so they skip the
heuristic false-alarm filters that the statistical detections need.
"""

import re
from typing import Iterator, List, NamedTuple

from .id_checks import japan_my_number, singapore_nric, stdnum_check, uk_nino


class Match(NamedTuple):
    start: int
    end: int
    entity_type: str
    score: float
    kind: str


# --- Developer and AI keys: the whole key, not only its prefix ----------------

_KEYS = [
    ("openai_or_similar_key", r"sk-(?:proj-|svcacct-|admin-|ant-[a-z0-9]+-|or-v\d-)?[A-Za-z0-9_\-]{20,}"),
    ("stripe_key", r"(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}|whsec_[A-Za-z0-9+/=]{20,}"),
    ("github_token", r"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}"),
    ("gitlab_token", r"gl(?:pat|ptt|rt|dt|cbt|soat|agent)-[A-Za-z0-9_\-.]{20,}"),
    ("slack_token", r"xox[abeoprs]-[A-Za-z0-9\-]{20,}|xapp-\d-[A-Za-z0-9\-]{20,}"),
    ("slack_webhook", r"https://hooks\.slack\.com/services/[A-Za-z0-9/]{20,}"),
    ("sendgrid_key", r"SG\.[A-Za-z0-9_\-]{16,}\.[A-Za-z0-9_\-]{30,}"),
    ("hugging_face_token", r"hf_[A-Za-z0-9]{30,}"),
    ("aws_key_id", r"(?:AKIA|ASIA|ABIA|ACCA)[A-Z0-9]{16}"),
    ("google_key", r"AIza[A-Za-z0-9_\-]{35}|ya29\.[A-Za-z0-9_\-]{30,}|GOCSPX-[A-Za-z0-9_\-]{20,}"),
    ("package_token", r"npm_[A-Za-z0-9]{36}|pypi-[A-Za-z0-9_\-]{50,}|dckr_pat_[A-Za-z0-9_\-]{20,}"),
    ("ai_service_key", r"(?:gsk|xai|r8|pplx|nvapi|tgp_v1|AQ\.|fw|csk)[_\-][A-Za-z0-9_\-]{30,}"),
    ("other_service_key", r"(?:dop_v1|shpat|shpss|shpca|shppa|lin_api|ntn|secret|figd|phc|phx|sntrys|dapi|rnd|key|sbp|EAAC)[_\-][A-Za-z0-9_\-]{30,}"),
    ("json_web_token", r"eyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"),
    ("private_key", r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----[\s\S]+?(?:-----END [A-Z ]*PRIVATE KEY(?: BLOCK)?-----|\Z)"),
]
_KEY_RE = re.compile("|".join(f"(?P<{name}>(?<![A-Za-z0-9])(?:{p}))" for name, p in _KEYS))
_URL_PASSWORD = re.compile(r"\b[a-z][a-z0-9+.\-]{2,20}://([^\s:/@]*:[^\s/@]{3,})@[\w.\-]+")


def _keys(text: str) -> Iterator[Match]:
    for m in _KEY_RE.finditer(text):
        # A hyphenated phrase such as "sk-learn-..." has no digits
        if m.lastgroup == "private_key" or any(c.isdigit() for c in m.group()) or len(set(m.group())) > 20:
            yield Match(m.start(), m.end(), "CREDENTIAL", 0.99, m.lastgroup)
    for m in _URL_PASSWORD.finditer(text):
        yield Match(m.start(1), m.end(1), "CREDENTIAL", 0.99, "password_in_address")


# --- Crypto wallets ------------------------------------------------------------

_ETHEREUM = re.compile(r"\b0x[0-9a-fA-F]{40}\b")
_PHRASE_LABEL = re.compile(
    r"\b(?:(?:secret|wallet|backup)\s+)?(?:recovery|seed|mnemonic|backup|secret\s+recovery)\s*(?:phrase|words?|seed)?"
    r"\s*(?:\((?:\d+\s+words?)\))?\s*[:=\-]\s*", re.IGNORECASE)
_PHRASE = re.compile(r"(?:\d{1,2}[.)]?\s*)?[a-z]{3,8}(?:[\s,]+(?:\d{1,2}[.)]?\s*)?[a-z]{3,8}){11,23}(?![a-z])")
_PROSE = {"the", "and", "for", "are", "was", "were", "with", "that", "this", "you", "your", "from", "have", "has",
          "not", "but", "our", "they", "them", "his", "her", "she", "who", "been", "did", "had", "its", "their"}


def _wallets(text: str) -> Iterator[Match]:
    for m in _ETHEREUM.finditer(text):
        yield Match(m.start(), m.end(), "CRYPTO", 0.99, "ethereum_wallet")
    for label in _PHRASE_LABEL.finditer(text):
        m = _PHRASE.match(text, label.end())
        if m:
            yield Match(m.start(), m.end(), "CREDENTIAL", 0.99, "wallet_recovery_phrase")
    # Without a label: a line that is nothing but 12 or 24 short words, none of them everyday glue
    for m in re.finditer(r"^[ \t]*([a-z]{3,8}(?: [a-z]{3,8}){11}(?:(?: [a-z]{3,8}){12})?)[ \t]*$", text, re.MULTILINE):
        if not _PROSE & set(m[1].split()):
            yield Match(m.start(1), m.end(1), "CREDENTIAL", 0.9, "wallet_recovery_phrase")


# --- Government IDs --------------------------------------------------------------

_OHIP = re.compile(r"(?<![\w-])(\d{4}[ -]?\d{3}[ -]?\d{3})(?:[ -]?([A-Z]{2}|[a-z]{2}(?=\W|$)))?(?![\w-])")
_OHIP_LABEL = re.compile(r"health\s*(?:card|insurance|number|no\b|#)|\bOHIP\b|\bHCN\b", re.IGNORECASE)
_RAMQ = re.compile(r"(?<!\w)(?:[A-Z]{4}|[a-z]{4})[ -]?(\d\d)(\d\d)[ -]?(\d\d)\d\d(?!\w)")
_A_NUMBER = re.compile(r"(?<![\w-])[Aa](?:[ -]?\d{3}[ -]?\d{3}[ -]?\d{3}|[ -]?\d{8,9})(?![\w-])")
_A_LABEL = re.compile(r"alien|uscis|a[- ]?(?:number|no\.?|#)|registration", re.IGNORECASE)
_PAN = re.compile(r"(?<!\w)(?:[A-Z]{3}[ABCFGHJLPT][A-Z]\d{4}[A-Z]|[a-z]{3}[abcfghjlpt][a-z]\d{4}[a-z])(?!\w)")
_CURP = re.compile(r"(?<!\w)[A-Z][AEIOUX][A-Z]{2}\d{6}[HMX][A-Z]{2}[B-DF-HJ-NP-TV-Z]{3}[A-Z0-9]\d(?!\w)", re.IGNORECASE)
_MRZ_LINE = re.compile(r"^[ \t]*([A-Z0-9<«‹]{28,46}|[a-z0-9<«‹]{28,46})[ \t]*$", re.MULTILINE)

_NINO = re.compile(r"(?<![\w-])[A-Z]{2}(?P<gap>[ -]?)\d{2}[ -]?\d{2}[ -]?\d{2}[ -]?[A-D](?![\w-])", re.IGNORECASE)
_NINO_LABEL = re.compile(r"national\s+insurance|\bN\.?I\.?(?:NO)?\b", re.IGNORECASE)
_NRIC = re.compile(r"(?<![\w-])[STFGM]\d{7}[A-Z](?![\w-])")
_NRIC_LABEL = re.compile(r"\b(?:NRIC|FIN)\b")
# IDs of digits only need their label as well as the check digit
_LABELLED_DIGITS = [(re.compile(label, re.IGNORECASE), re.compile(rf"(?<![\w-]){shape}(?![\w-])"), check, kind)
                    for label, shape, check, kind in [
    (r"\bPESEL\b", r"\d{11}", stdnum_check("pl.pesel"), "poland_pesel"),
    (r"my\s?number|individual number|マイナンバー|個人番号", r"\d{4}[ -]?\d{4}[ -]?\d{4}", japan_my_number, "japan_my_number"),
    (r"aadhaa?r|\bUIDAI\b", r"\d{4}[ -]?\d{4}[ -]?\d{4}", stdnum_check("in_.aadhaar"), "india_aadhaar"),
] if check]


def _luhn(digits: str) -> bool:
    total = 0
    for i, c in enumerate(reversed(digits)):
        n = int(c) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def _near(label: "re.Pattern", text: str, start: int, reach: int = 40) -> bool:
    return bool(label.search(text, max(0, start - reach), start))


def _ids(text: str) -> Iterator[Match]:
    for m in _OHIP.finditer(text):
        labelled = _near(_OHIP_LABEL, text, m.start())
        # OCR can misread a digit, so a label is enough without the check digit
        if labelled or (m[2] and _luhn(re.sub(r"\D", "", m[1]))):
            yield Match(m.start(), m.end(), "NATIONAL_ID", 0.95, "ontario_health_card")
    for m in _RAMQ.finditer(text):
        month, day = int(m[2]), int(m[3])
        if month % 50 in range(1, 13) and month < 63 and 1 <= day <= 31 or _near(re.compile("RAMQ|assurance maladie", re.I), text, m.start()):
            yield Match(m.start(), m.end(), "NATIONAL_ID", 0.95, "quebec_health_card")
    for m in _A_NUMBER.finditer(text):
        if (m.group()[0] == "A" and len(re.sub(r"\D", "", m.group())) == 9) or _near(_A_LABEL, text, m.start()):
            yield Match(m.start(), m.end(), "NATIONAL_ID", 0.9, "us_alien_number")
    for m in _PAN.finditer(text):
        yield Match(m.start(), m.end(), "NATIONAL_ID", 0.9, "india_pan")
    for m in _CURP.finditer(text):
        yield Match(m.start(), m.end(), "NATIONAL_ID", 0.95, "mexico_curp")
    for m in _NINO.finditer(text):
        labelled = _near(_NINO_LABEL, text, m.start(), 60)
        if uk_nino(m.group()) and (labelled or (m["gap"] and m.group().isupper())):
            yield Match(m.start(), m.end(), "NATIONAL_ID", 0.95 if labelled else 0.85, "uk_national_insurance")
    for m in _NRIC.finditer(text):
        if singapore_nric(m.group()) or _near(_NRIC_LABEL, text, m.start()):
            yield Match(m.start(), m.end(), "NATIONAL_ID", 0.95, "singapore_nric")
    for label, shape, check, kind in _LABELLED_DIGITS:
        for m in shape.finditer(text):
            if check(re.sub(r"\D", "", m.group())) and _near(label, text, m.start(), 60):
                yield Match(m.start(), m.end(), "NATIONAL_ID", 0.95, kind)

    # Passport and ID card machine-readable lines
    lines = list(_MRZ_LINE.finditer(text))
    marked = [i for i, m in enumerate(lines) if re.search(r"[<«‹]{2}", m[1])]
    for i, m in enumerate(lines):
        # A full second line can have no "<<", so take a line next to a marked one as well
        close = any(j != i and abs(j - i) == 1 and "\n" not in text[min(m.end(), lines[j].end()):max(m.start(), lines[j].start())].strip("\n")
                    for j in marked)
        if i in marked or (close and any(c.isdigit() for c in m[1])):
            yield Match(m.start(1), m.end(1), "PASSPORT", 0.98, "machine_readable_line")


# --- Formats that leave no doubt ------------------------------------------------------
# The statistical filters drop a number when a nearby word suggests another type.
# Side by side, "Phone (415) 555-0147, SSN 482-91-4821", each label cancelled the
# other number and both stayed visible. These formats do not depend on context.

_PLAIN = [
    ("PHONE_NUMBER", "us_phone", re.compile(
        r"(?<![\w.+-])(?:\+?1[ .-]?)?(?:\([2-9]\d{2}\) ?|[2-9]\d{2}(?P<gap>[-.]))[2-9]\d{2}(?(gap)(?P=gap)|[ .-])\d{4}(?![\w-]|\.\d)")),
    ("PHONE_NUMBER", "international_phone", re.compile(
        r"(?<![\w+])\+[1-9]\d{0,2}(?:[ .-]?\(\d{1,4}\))?(?:[ .-]?\d{2,5}){2,5}(?![\w-]|\.\d)")),
    ("NATIONAL_ID", "us_ssn", re.compile(r"(?<![\w.-])(?!000|666)\d{3}(?P<gap>[- ])(?!00)\d{2}(?P=gap)(?!0000)\d{4}(?![\w-]|\.\d)")),
]
_SIN = re.compile(r"(?<![\w-])\d{3}([ -]?)\d{3}\1\d{3}(?![\w-])")
_SIN_LABEL = re.compile(r"\bSIN\b|social insurance|assurance sociale|\bNAS\b", re.IGNORECASE)
_IP = re.compile(r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\w]|\.\d)")
_IP_LABEL = re.compile(r"\bIP(?:v4)?(?:\s+addr(?:ess)?)?\s*[:=#]?\s*$", re.IGNORECASE)


def _plain_formats(text: str) -> Iterator[Match]:
    for entity_type, kind, pattern in _PLAIN:
        for m in pattern.finditer(text):
            digits = re.sub(r"\D", "", m.group())
            if kind != "international_phone" or 8 <= len(digits) <= 15:
                yield Match(m.start(), m.end(), entity_type, 0.9, kind)
    for m in _SIN.finditer(text):
        if _near(_SIN_LABEL, text, m.start(), 30):
            yield Match(m.start(), m.end(), "NATIONAL_ID", 0.95, "canada_sin")
    for m in _IP.finditer(text):
        if _near(_IP_LABEL, text, m.start(), 20):
            yield Match(m.start(), m.end(), "IP_ADDRESS", 0.95, "labelled_ip")


# --- Numbers named by their label -----------------------------------------------------

_LINK = r"(?:\s*(?:number|numbers|no\.?|num\.?|nr\.?|#|id|code)){0,2}\s*(?:\([^)\n]{1,20}\))?\s*(?:[:=#]|\bis\b|\bending(?: in)?\b)?\s*"
_VALUE = r"(?P<value>(?=[A-Z0-9\-./]*\d)[A-Z0-9][A-Z0-9\-./]{1,40}[A-Z0-9](?:[ ]\d{2,6}(?!\w)){0,4})(?![\w])"
_LABELLED_NUMBERS = [(entity_type, kind, re.compile(rf"(?<![\w])(?:{label}){_LINK}{_VALUE}", re.IGNORECASE)) for entity_type, kind, label in [
    ("ID", "medical_record_number", r"MRN|med(?:ical|\.)? rec(?:ord|\.)?s?|(?:health |hospital |patient )?record (?=(?:number|no\b|#))|prescription(?= ?(?:number|no\b|#))|Rx (?=(?:number|no\b|#))|patient id|patient (?=(?:number|no\b|#))|chart (?=(?:number|no\b|#))|encounter(?= (?:number|no\b|#|id))"),
    ("ID", "health_plan_number", r"(?:health plan |plan )?(?:beneficiary|member|subscriber|policy ?holder)(?= ?(?:number|no\b|#|id|:))|medicare|medicaid|"
                                 r"PHN|personal health|health (?:card|insurance)|group (?=(?:number|no\b|#))|policy (?=(?:number|no\b|#))"),
    ("ID", "certificate_or_licence", r"certificate|(?:medical |professional |nursing |state )?licen[cs]e(?! plate)|DEA|NPI|registration (?=(?:number|no\b|#))"),
    ("ID", "device", r"serial|device (?=(?:id|identifier|number|serial))|implant|IMEI|cookie id|advertising id"),
    ("ID", "personal_number", r"(?:study|student|customer|client|employee|subject|participant|case|claim)(?= ?(?:number|no\b|#|id\b))|badge (?=(?:number|no\b|#))"),
    ("NATIONAL_ID", "taxpayer_number", r"EIN|TIN|ITIN|tax(?:payer)?(?: identification| id)?|employer identification"),
    ("BANK_NUMBER", "account_number", r"(?:checking |savings |bank |brokerage |loan )?(?:account|acct\.?)|routing|sort code"),
]]
_CARD_CODE = re.compile(
    r"\b(?:CVV2?|CVC2?|CSC|CAV2|security code|card (?:verification|security) (?:code|value|number)|card code|PIN(?: (?:code|number))?|passcode)"
    r"\s*(?:\([^)\n]{1,20}\))?\s*(?:[:=#]|\bis\b)?\s*(?P<value>\d{3,8})(?!\d|[-/]\d)", re.IGNORECASE)
_CARD_ID = re.compile(r"\bCID\s*[:=#]\s*(?P<value>\d{3,4})(?![\d\-/])")
_SPOKEN_PASSWORD = re.compile(
    r"\b(?:password|passwd|pwd|passphrase)[ \t]+(?:is[ \t]+)?(?P<value>(?=\S*\d)(?=\S*[A-Za-z])(?=\S*[A-Z!@#$%^&*])[^\s,;]{6,40})", re.IGNORECASE)
_EVENT_DATE = re.compile(
    r"\b(?:surgery|operation|admitted|admission|discharged?|seen|visit(?:ed)?|appointment|follow[- ]?up|exam|died|deceased|born|DOB|hired|started)"
    r"(?: (?:on|date))?\s*:?\s*(?P<value>(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01]))(?![\d/])", re.IGNORECASE)
_UNION = re.compile(r"\bmember of (?:the )?(?P<value>(?:[A-Z][\w&'’\-]*[ ]){1,5}(?:trade |labou?r )?union)\b")
_CARD_CODE_AFTER = re.compile(r"(?<![\d-])(?P<value>\d{3,4})(?=\s*(?:is|=|\()\s*(?:the |my |your )?(?:CVV2?|CVC2?|CSC|security code|PIN)\b)", re.IGNORECASE)
_TRACK = re.compile(r";\d{12,19}=\d{4,}\??|%B\d{12,19}\^[^\^\n]{2,40}\^\d{4,}[^\n?]{0,60}\??")
_ZIP = re.compile(r"\b(?:zip|postal)(?: ?code)?\s*[:=#]?\s*(?P<value>\d{5}(?:-\d{4})?|[A-Z]\d[A-Z] ?\d[A-Z]\d)(?!\w)", re.IGNORECASE)
_MONTH = (r"(?:Jan(?:uary|\.)?|Feb(?:ruary|\.)?|Mar(?:ch|\.)|Apr(?:il|\.)?|May|June?|July?|Aug(?:ust|\.)?|Sep(?:t(?:ember|\.)?|\.)?|"
          r"Oct(?:ober|\.)?|Nov(?:ember|\.)?|Dec(?:ember|\.)?)")
_MONTH_DATE = re.compile(rf"(?<!\w)(?:{_MONTH} \d{{1,2}}(?:st|nd|rd|th)?(?:,? (?:19|20)\d\d)?|\d{{1,2}}(?:st|nd|rd|th)?(?: of)? {_MONTH}(?:,? (?:19|20)\d\d)?|"
                         rf"{_MONTH},? (?:19|20)\d\d)(?![\w%]|[.,:]\d)")
_OLD_AGE = re.compile(r"\b(?:ninety|(?:one|a) hundred)(?:[- ](?:and[- ])?\w+)?[- ]years?[- ]old\b", re.IGNORECASE)
_COUNTY = re.compile(r"\b(?:[A-Z][a-z]+ ){1,2}(?:County|Parish)\b")
_COMPANY = re.compile(r"(?<!\w)[A-Z][\w'’\-]*(?:(?:,? &|,| and)? [A-Z][\w'’\-]*){0,4},? (?:LLP|LLC|L\.L\.[CP]\.|PLLC|GmbH|Pty Ltd)(?!\w)")
_VARIANT = re.compile(r"(?<!\w)(?:(?:BRCA[12]|[A-Z][A-Z0-9]{2,6}) )?(?:c\.[\d_+\-*]+(?:[ACGT]+>[ACGT]+|del\w*|dup\w*|ins\w*)|p\.\(?[A-Z][a-z]{2}\d+\w*\)?|rs\d{4,10})"
                      r"(?: (?:variant|mutation))?(?!\w)")


def _labelled_numbers(text: str) -> Iterator[Match]:
    for entity_type, kind, pattern in _LABELLED_NUMBERS:
        for m in pattern.finditer(text):
            # Upper case or digits only: "certificate in 2019" and "license v2" are not numbers of a person
            if m["value"] == m["value"].upper() and not re.fullmatch(r"(?:19|20)\d\d|\d{1,2}", m["value"]):
                yield Match(m.start("value"), m.end("value"), entity_type, 0.9, kind)
    for pattern, entity_type, kind in [
        (_CARD_CODE, "CREDENTIAL", "security_code"), (_CARD_CODE_AFTER, "CREDENTIAL", "security_code"), (_ZIP, "LOCATION", "zip_code"),
        (_CARD_ID, "CREDENTIAL", "security_code"), (_SPOKEN_PASSWORD, "CREDENTIAL", "password"),
        (_EVENT_DATE, "DATE_TIME", "month_and_day"), (_UNION, "SENSITIVE", "union")]:
        for m in pattern.finditer(text):
            yield Match(m.start("value"), m.end("value"), entity_type, 0.95, kind)
    for pattern, entity_type, kind in [
        (_TRACK, "CREDENTIAL", "magnetic_stripe"), (_MONTH_DATE, "DATE_TIME", "month_and_day"), (_OLD_AGE, "AGE", "age_in_words"),
        (_COUNTY, "LOCATION", "county"), (_COMPANY, "COMPANY", "company_with_suffix"), (_VARIANT, "SENSITIVE", "genetic_variant")]:
        for m in pattern.finditer(text):
            yield Match(m.start(), m.end(), entity_type, 0.9, kind)


# --- Sensitive details about a person ----------------------------------------------

_SENSITIVE_LABELS = {
    "religion": r"relig(?:ion|ious (?:affiliation|belief|preference)s?)|faith|denomination",
    "ethnicity": r"ethnic(?:ity| (?:origin|background|group))|race(?:\s*(?:/|and|&)\s*ethnicity)?|racial (?:origin|background)|tribal affiliation|indigenous (?:status|identity)|caste",
    "immigration": r"(?:immigration|citizenship|residency|visa|refugee|asylum)(?: status| category| type| class)?|nationality|country of citizenship",
    "sexuality": r"sexual (?:orientation|preference|history)|gender identity|transgender status",
    "politics": r"political (?:affiliation|party|opinions?|beliefs?|views?)|party (?:affiliation|registration)",
    "union": r"(?:trade |labou?r )?union(?: (?:membership|member|affiliation|local|status))?",
    "health": r"pregnan(?:cy|t)(?: status)?|disabilit(?:y|ies)(?: status)?|diagnos[ie]s|medical (?:conditions?|history)|mental health(?: (?:history|status))?|HIV(?: status)?|allergies|substance (?:use|abuse)(?: history)?",
    "criminal": r"criminal (?:record|history|convictions?)|(?:prior )?(?:convictions?|arrests?|offen[cs]es?)(?: history)?|charges|parole status|probation status",
    "genetic": r"genetic (?:test(?:s|ing)?|markers?|data|condition)(?: results?)?|genotype|carrier status|DNA (?:profile|results?)",
}
_SENSITIVE = re.compile(
    r"(?:^|[|;•\t]|[ ]{2,20}|(?<=[.!?]) )[ \t]{0,20}(?:" + "|".join(f"(?P<{k}>{v})" for k, v in _SENSITIVE_LABELS.items())
    + r")\s?(?:\([^)\n]{1,30}\))?[ \t]*(?:[:=\t|]|[ ]{2,}|–|—)[ \t]*(?P<value>[^\n\t|;]{2,90}?)(?=\s*$|[\t|;]|[ ]{3,}|\.\s)",
    re.IGNORECASE | re.MULTILINE)
_EMPTY = re.compile(r"^(?:n/?a|none|nil|unknown|not (?:applicable|stated|provided|recorded|specified|disclosed)|prefer not to (?:say|answer)|"
                    r"on file|see (?:below|attached|above).*|[\W_]+|yes ?/ ?no.*|select.*|please .*)$", re.IGNORECASE)

_GROUPS = (r"(?:roman catholic|catholic|protestant|christian|muslim|jewish|hindu|sikh|buddhist|atheist|jehovah'?s witness|mormon|"
           r"gay|lesbian|bisexual|pansexual|asexual|queer|transgender|trans(?: man| woman)?|non-?binary|"
           r"(?:an? )?(?:undocumented|illegal) immigrant|undocumented|(?:an? )?(?:asylum seeker|refugee)|"
           r"(?:\w+ (?:weeks|months) )?pregnant|HIV[- ]positive)")
_ABOUT_SOMEONE = re.compile(
    r"\b(?:I am|I'm|he is|he's|she is|she's|they are|identif(?:y|ies) as|came out as|is an?|patient is|client is|applicant is|employee is)\s+"
    r"(?P<value>(?:an? |\d{1,2} weeks |currently |openly )*" + _GROUPS + r")\b", re.IGNORECASE)
_CONVICTED = re.compile(r"\b(?P<value>(?:convicted of|pleaded guilty to|pled guilty to|charged with|arrested for)\s+[a-z][a-z \-]{3,50}?)(?= in\b| on\b| and\b|[.,;\n]|$)", re.IGNORECASE)


def _sensitive(text: str) -> Iterator[Match]:
    for m in _SENSITIVE.finditer(text):
        if not _EMPTY.match(m["value"].strip()):
            yield Match(m.start("value"), m.end("value"), "SENSITIVE", 0.9, next(k for k in _SENSITIVE_LABELS if m[k]))
    for m in _ABOUT_SOMEONE.finditer(text):
        yield Match(m.start("value"), m.end("value"), "SENSITIVE", 0.8, "about_a_person")
    for m in _CONVICTED.finditer(text):
        yield Match(m.start("value"), m.end("value"), "SENSITIVE", 0.8, "criminal")


def find_structured(text: str) -> List[Match]:
    return [m for finder in (_keys, _wallets, _ids, _plain_formats, _labelled_numbers, _sensitive) for m in finder(text) if m.end > m.start]
