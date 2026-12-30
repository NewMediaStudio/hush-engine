"""Tidies name detections, and finds names and addresses by their layout."""

import re
from typing import Iterator, List, Tuple

from hush_engine.data.names_database import get_names_database

from .structured import Match

_ROLES = {
    "patient", "client", "customer", "employee", "applicant", "claimant", "tenant", "landlord", "witness", "student",
    "teacher", "plaintiff", "defendant", "petitioner", "respondent", "appellant", "appellee", "traveller", "traveler",
    "passenger", "guest", "member", "user", "agent", "buyer", "seller", "borrower", "lender", "donor", "beneficiary",
    "manager", "supervisor", "contact", "attn", "attention", "dear", "hi", "hello", "hey", "from", "to", "by", "cc",
    "contractor", "director", "owner", "signed", "sincerely", "regards", "thanks", "see", "compare", "name", "the",
    "assigned", "referred", "resident", "insured", "policyholder", "deceased", "guardian", "parent", "i", "we",
    "re", "subject", "sender", "recipient", "author", "prepared", "approved", "reviewed", "holder", "date", "dob",
}
_WORD = re.compile(r"[^\W\d_][\w'’.\-]*")


def tidy_person_spans(text: str, start: int, end: int) -> List[Tuple[int, int]]:
    """Cut a name detection down to the name.

    Models often return "Patient James Bradley," or "last name: Stefan Gagnon"
    plus the next line. Later filters reject such spans whole, name included.
    """
    spans = []
    at = start
    for line in text[start:end].split("\n"):
        line_start, line_end = at, at + len(line)
        at = line_end + 1
        colon = line.rfind(":")
        if 0 <= colon < len(line) - 1:
            line_start += colon + 1
        words = [(m.start(), m.end()) for m in _WORD.finditer(text, line_start, line_end)]
        while words and text[slice(*words[0])].lower().strip(".") in _ROLES:
            words.pop(0)
        while words and text[slice(*words[-1])].lower().strip(".") in _ROLES:
            words.pop()
        if not words:
            continue
        a, b = words[0][0], words[-1][1]
        # "Jennifer Hodges\nPhone: ...": the next line's label is not part of the name
        if spans and text[b:b + 1] == ":" and not any(
                get_names_database().is_name(text[x:y]) for x, y in words):
            continue
        # A final full stop belongs to an initial or a suffix, not to a sentence
        if text[b - 1] == "." and not re.search(r"(?:\b[A-Za-z]|\b[JS]r|\bM\.?D|\bPh\.?D|\bEsq)\.$", text[a:b]):
            b -= 1
        spans.append((a, b))
    return spans or [(start, end)]


# --- Names next to a label, or in a court heading --------------------------------

_CAP = r"(?:[A-ZÀ-ÖØ-Þ][\w'’\-]*\.?|(?:de|da|di|del|della|van|von|der|den|la|le|bin|ibn|al|el|dos|du|ter)\b)"
_NAME = _CAP + r"(?:[ ]" + _CAP + r"){0,4}"
_LABELLED = re.compile(
    r"(?<![\w])(?:(?:first|last|full|legal|given|family|middle|maiden|birth|preferred|patient|client|customer|employee|"
    r"applicant|spouse|mother|father|parent|guardian|beneficiary|contact|account|card|policy|tenant|student|print(?:ed)?|"
    r"insured|borrower|driver|passenger|emergency contact|and|&|/)['’]?s?\s*)*"
    r"(?:name|surname|forename|account holder|card ?holder|policy ?holder|beneficiary|next of kin|spouse|applicant|patient|"
    r"tenant|landlord|insured|claimant|employee|traveller|traveler|passenger|attn|attention|bill to|ship to|sold to|"
    r"nom(?: et pr[ée]nom)?|pr[ée]nom|nombre(?: completo)?|apellidos?|nachname|vorname|cognome|nome)"
    r"(?:\s*\([^)\n]{1,30}\))?[ ]*(?:[:\t|]|[ ]{3,})[ \t]*(?P<value>" + _NAME + r"(?:,[ ]" + _NAME + r")?)", re.IGNORECASE)
# "Name Maria Lopez" without a colon, where a field can start
_BARE_LABEL = re.compile(
    r"(?:^|[,.;|\t]\s*)(?:(?:First|Last|Full|Legal|Patient|Client|Customer|Employee|Student|Contact)\s+)?[Nn]ame[ ]"
    r"(?P<value>[A-ZÀ-ÖØ-Þ][\w'’\-]+(?:[ ]" + _CAP + r"){1,3})(?=\s*(?:$|[,.;|\n]))", re.MULTILINE)
_OTHER_SCRIPT = re.compile(r"(?:姓名|氏名|名前|이름|성명|الاسم|الإسم|Имя|ФИО|Фамилия|नाम|שם|Όνομα)\s*[:：]\s*(?P<value>[^\n:：,;|]{2,40})")
_COURT = re.compile(
    r"(?P<value>" + _NAME + r")(?=,?\s+(?:et al\.?,?\s+)?(?:Plaintiff|Defendant|Petitioner|Respondent|Appellant|Appellee|Applicant|Claimant)s?\b)")
# "From: Linda Garcia <linda@example.com>"
_BEFORE_EMAIL = re.compile(r"(?:^|[:,;>][ \t]*)[\"']?(?P<value>" + _NAME + r"(?:,[ ]" + _NAME + r")?)[\"']?[ ]*<[\w.+\-]+@[\w.\-]+>", re.MULTILINE)
_TEAM = re.compile(r"\b(?:team|support|sales|info|office|service|services|billing|news|newsletter|admin|desk|help|store|shop|group|staff|alerts?|"
                   r"notifications?|orders?|careers|jobs|hr|marketing|noreply|accounts?)\b", re.IGNORECASE)
_NOT_NAMES = re.compile(
    r"\b(?:the|and|of|for|inc|llc|ltd|corp|company|bank|university|hospital|department|date|number|address|phone|email|"
    r"street|avenue|road|n/a|none|unknown|court|county|state|title|type|file|code|ssn|dob|required|please|print)\b", re.IGNORECASE)


def _names(text: str) -> Iterator[Match]:
    for m in _LABELLED.finditer(text):
        a, b = m.span("value")
        # The label is matched in any case, the name is not
        proper = re.match(_NAME + r"(?:,[ ]" + _NAME + r")?", text[a:b])
        if proper and not _NOT_NAMES.search(proper.group()):
            yield Match(a, a + proper.end(), "PERSON", 0.9, "labelled_name")
    for m in _BARE_LABEL.finditer(text):
        if not _NOT_NAMES.search(m["value"]):
            yield Match(*m.span("value"), "PERSON", 0.85, "labelled_name")
    for m in _BEFORE_EMAIL.finditer(text):
        if not _NOT_NAMES.search(m["value"]) and not _TEAM.search(m["value"]):
            yield Match(*m.span("value"), "PERSON", 0.9, "name_before_email")
    for m in _OTHER_SCRIPT.finditer(text):
        yield Match(m.start("value"), m.end("value"), "PERSON", 0.9, "labelled_name")
    for m in _COURT.finditer(text):
        a, b = tidy_person_spans(text, *m.span("value"))[0]
        if not _NOT_NAMES.search(text[a:b]):
            yield Match(a, b, "PERSON", 0.9, "party_to_a_case")


# --- Whole addresses ------------------------------------------------------------------

_REGIONS = ("AL AK AS AZ AR CA CO CT DE DC FL GA GU HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND MP "
            "OH OK OR PA PR RI SC SD TN TX UT VT VA VI WA WV WI WY AA AE AP FM MH PW "
            "AB BC MB NB NL NS NT NU ON PE QC SK YT NSW VIC QLD TAS ACT")
_STATE_NAMES = ("Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Hawaii|Idaho|Illinois|"
                "Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|"
                "Montana|Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|"
                "Oregon|Pennsylvania|Rhode Island|South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|"
                "West Virginia|Wisconsin|Wyoming|Alberta|British Columbia|Manitoba|New Brunswick|Newfoundland and Labrador|"
                "Nova Scotia|Ontario|Prince Edward Island|Quebec|Québec|Saskatchewan")
_POSTAL = r"(?:\d{5}(?:-\d{4})?|[A-Za-z]\d[A-Za-z][ -]?\d[A-Za-z]\d|\d{4}(?!\d))"
_UK_POSTAL = r"(?:[A-Z]{1,2}\d[A-Z\d]?[ ]?\d[A-Z]{2})"
_UNIT = r"(?:(?i:Apt|Apartment|Suite|Ste|Unit|Floor|Fl|Room|Rm|Bldg|Building|PO Box|P\.O\. Box|#)\.?[ ]?#?[ ]?[A-Z0-9][A-Z0-9\-]{0,6})"
_PLACE = r"[A-ZÀ-Þ][\w'’.\-]*(?:[ ](?:[A-ZÀ-Þ][\w'’.\-]*|of|on|upon|de|la|sur|the)){0,4}"
_REGION = r"(?:(?:" + "|".join(_REGIONS.split()) + r")\b|(?i:" + _STATE_NAMES + r"))"
_SEP = r"(?:[ ]*,[ ]*\n?[ ]*|[ ]*\n[ \t]*|[ ]{2,})"
# City, region and postcode; the postcode anchors the match
_CITY_LINE = _PLACE + r"[ ]*,?[ ]+\(?" + _REGION + r"\)?\.?,?[ ]+" + _POSTAL
_STREET = (r"(?:(?:" + _UNIT + r")[, ]+)?\d{1,6}[A-Za-z]?(?:[-/]\d{1,5})?(?:[ ](?:[NSEW]{1,2}\.?|½))?"
           r"(?:[ ](?:\d{1,3}(?:st|nd|rd|th)|[A-ZÀ-Þ][\w'’.\-]*|de|la|des|du|of|the)){1,6}")
_ADDRESS = re.compile(
    r"(?<![\w$#.])(?:" + _STREET + r"(?:[, ]+" + _UNIT + r")?" + _SEP + r"(?:" + _UNIT + _SEP + r")?)?"
    + r"(?:" + _CITY_LINE + r"(?:" + _SEP + r"(?:USA|U\.S\.A\.|United States|Canada|Australia))?)\b")
_ADDRESS_UK = re.compile(
    r"(?<![\w$#.])" + _STREET + r"(?:[, ]+" + _UNIT + r")?(?:" + _SEP + _PLACE + r"){1,3}(?:" + _SEP + r"|[ ]+)" + _UK_POSTAL + r"\b")
_SUFFIX = (r"(?i:Street|St|Avenue|Ave|Av|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Court|Ct|Crescent|Cres|Circle|Cir|Place|Pl|"
           r"Terrace|Ter|Way|Parkway|Pkwy|Highway|Hwy|Square|Sq|Trail|Trl|Close|Grove|Gardens|Mews|Row|Quay|Loop|Alley)")
_STREET_ONLY = re.compile(
    r"(?<![\w$#.])\d{1,6}[A-Za-z]?(?:[-/]\d{1,5})?(?:[ ](?:[NSEW]{1,2}\.?))?(?:[ ](?:\d{1,3}(?:st|nd|rd|th)|[A-ZÀ-Þ][\w'’\-]*)){1,4}[ ]"
    + _SUFFIX + r"\b\.?(?:[ ](?:[NSEW]{1,2}|North|South|East|West)\b)?(?:,?[ ]+" + _UNIT + r")?")
_PO_BOX = re.compile(r"\bP\.?\s?O\.?\s+Box\s+\d{1,7}\b", re.IGNORECASE)


def unwrapped(text: str) -> str:
    """The text without the line breaks a full line was wrapped at. Same length."""
    return re.sub(r"(?<=[^\n]{40})\n(?=[^\s\-*•])", " ", text)


def _addresses(text: str) -> Iterator[Match]:
    for pattern, kind in ((_ADDRESS, "full_address"), (_ADDRESS_UK, "full_address"),
                          (_STREET_ONLY, "street_address"), (_PO_BOX, "po_box")):
        for version in {text, unwrapped(text)}:
            for m in pattern.finditer(version):
                yield Match(m.start(), m.end(), "LOCATION", 0.9, kind)


def find_names_and_addresses(text: str) -> List[Match]:
    return [*_names(text), *_addresses(text)]
