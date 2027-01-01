"""Leave ordinary words readable.

`respect_capitals` undoes a side effect of Presidio, which matches every
pattern without regard to case: "went to the group" fits a company pattern that
asks for capitals. `without_labels` gives back "Account number:" in front of a
number and "-year-old" after an age. Neither removes any part of a value.
"""

import copy
import re
from bisect import bisect_right
from dataclasses import replace
from functools import lru_cache
from typing import Iterator, List

from presidio_analyzer.context_aware_enhancers import LemmaContextAwareEnhancer

from .structured import Match

_FLAGS = re.DOTALL | re.MULTILINE
_CAPITALISED = re.compile(r"\b[A-Z][a-z]{2,}")
_LOWER = re.compile(r"\b[a-z]{3,}")
# "Bank of America Corp": the pattern alone would find only "America Corp"
_LEADING = re.compile(r"(?:\b[A-Z][\w&'.\-]*,?\s+(?:(?:of|and|the|for|de|du|la|&)\s+){1,2})+$")
_IN_A_PLACE = re.compile(r"([^\W\d_]+)(\s+(?:under|upon|on|in|by|le|la|de|en|cum|next|super)\s+(?:the\s+)?)(?=[^\W\d_])", re.IGNORECASE)


# "NT hash: 31d6cf...", "password hash = $2b$12$...". The checksum of a file or a commit has another label
_PASSWORD_HASH = re.compile(
    r"\b(?:nt|lm|ntlm(?:v2)?|net-?ntlm|password|passwd|pwd|user|credential|cached|domain|kerberos|cracked)[ _\-]*hash(?:es|ed)?(?: value)?\b"
    r"[*\"'`]*[ \t]*(?:[:=|]|[-=]>|is|are)?[\s*\"'`|]{0,8}"
    r"(?P<value>[0-9a-f]{32,128}(?::[0-9a-f]{32})?|\$[0-9a-z]{1,8}\$[\w./$+=,\-]{16,180})(?![0-9a-z])", re.IGNORECASE)


def password_hashes(text: str) -> Iterator[Match]:
    for m in _PASSWORD_HASH.finditer(text):
        yield Match(m.start("value"), m.end("value"), "CREDENTIAL", 0.95, "password_hash")


def written_with_capitals(text: str) -> bool:
    """False for text all in lower case or all in capitals, where case says nothing."""
    lower = len(_LOWER.findall(text))
    return lower >= 5 and len(_CAPITALISED.findall(text)) * 25 >= lower


@lru_cache(maxsize=256)
def _exact(regex: str):
    return re.compile(regex, _FLAGS)


def respect_capitals(results: List, text: str) -> List:
    """Hold company and place patterns to the capitals they ask for."""
    if not written_with_capitals(text):
        return results
    from .name_evidence import _ordinary_words
    kept = []
    for r in results:
        explained = getattr(r, "analysis_explanation", None)
        name, regex = getattr(explained, "pattern_name", None), getattr(explained, "pattern", None)
        value = text[r.start:r.end]
        if not name or not regex or value.isupper():
            kept.append(r)
        elif name == "uk_compound_spaced":
            # "moved to Leeds", "Meeting in Leeds": only the place is a place
            m = _IN_A_PLACE.match(value)
            if m and (not m[1][0].isupper() or m[1].lower() in _ordinary_words()):
                if all(w in _ordinary_words() for w in re.findall(r"[^\W\d_]+", value[m.end():].lower())):
                    continue
                # "Comment by jdoe": a username, which on its own would not pass as a place
                if value[m.end()].isupper() or m[2].split()[0].lower() != "by":
                    r = copy.copy(r)
                    r.start += m.end()
            kept.append(r)
        elif name == "labeled_address_caps" and not re.search(r"\d", value) and all(
                len(w) < 4 or w in _ordinary_words() for w in re.findall(r"[^\W\d_]+", value.lower())):
            continue        # "Shipping Details", "Address Management"
        elif r.entity_type == "COMPANY":
            for m in _exact(regex).finditer(text, r.start, r.end):
                before = _LEADING.search(text[r.start:m.start()])
                found = copy.copy(r)
                found.start, found.end = r.start + before.start() if before else m.start(), m.end()
                kept.append(found)
        else:
            kept.append(r)
    return kept


_LABELLED = {"BANK_NUMBER", "NATIONAL_ID", "PHONE_NUMBER", "SSN", "AGE", "FINANCIAL", "ID", "CREDIT_CARD", "PASSPORT",
             "DRIVERS_LICENSE", "DATE_TIME", "MEDICAL_RECORD", "IP_ADDRESS", "EMAIL_ADDRESS", "MEDICAL", "CREDENTIAL", "LOCATION"}
_LABEL_WORDS = (r"account|acct|a/c|bank|routing|transit|sort|code|checking|savings|deposit|number|num|no|nbr|phone|telephone|tel|"
                r"mobile|cell|fax|call|home|work|office|daytime|evening|contact|ssn|social|security|aged?|date|dob|birth|born|of|"
                r"card|credit|debit|passport|driver'?s?|licen[cs]e|patient|member|policy|invoice|order|customer|"
                r"balance|amount|total|salary|password|passcode|pin|zip|postal|postcode|blood|type|swift|bic|expiry|expiration|expires|email|e-mail|mail|ip|address|id|is|the|my|your|at|on|and")
# A label ends in a space or a colon. "ID-20417" and "ACCT20417" are one value, so nothing is cut off there
_BEFORE = re.compile(rf"(?:(?:{_LABEL_WORDS})(?:\s*[:#=][\s:#=*]*|\.?\s+(?:[-–—]\s+)?))+(?=[\w(+$€£*])", re.IGNORECASE)
_AFTER_AGE = re.compile(r"[\s\-]*(?:years?|yrs?)?[\s\-]*(?:of\s+age|old)?\.?$", re.IGNORECASE)


_LEGAL_FORM = re.compile(r"\b(?:Ltd|Limited|Inc|Incorporated|Corp|Corporation|LLC|LLP|GmbH|S\.?A|PLC|AG|N\.?V|B\.?V|KGaA)\b\.?", re.IGNORECASE)
_HOUR = r"(?:[01]?\d|2[0-3])[:.][0-5]\d(?:\s*[ap]\.?m\b\.?)?"
_HOURS = re.compile(rf"(?<![\d:.\-/]){_HOUR}\s*(?:to|until|till|and|[-–—])\s*{_HOUR}(?![\d:])", re.IGNORECASE)
_DATE_ON_LINE = re.compile(r"\d[/.\-]\d{1,2}[/.\-]\d|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d|\d (?:jan|feb|mar|apr|"
                           r"may|jun|jul|aug|sep|oct|nov|dec)|\b(?:born|birth)\b", re.IGNORECASE)
_NEXT_SENTENCE = re.compile(r"[^\W\d_]+\.\s+[A-Z][a-z]+")
_ACCOUNT_LABEL = re.compile(r"user|login|handle|account|profile|@|assign|\bby[: ]|\bid\b", re.IGNORECASE)


# First names that are ordinary words as well
_NAME_AND_WORD = frozenset("""
    april art august autumn bill buck chance chase chip clay cliff crystal dale dawn dean drew earnest faith frank gene glen grace
    grant guy harmony hazel hope hunter iris ivy jack jade jasmine jean joy june lance lane long mark mason max may melody merit miles
    misty noble norm olive page pat patience pearl penny pierce price ray reed rich rob robin rose ruby rusty sandy skip sky sterling
    stone storm summer sunny trace tray victor wade ward web will win worth
""".split())
# Family names that stand as labels in tables, forms and price lists
_SURNAME_AND_WORD = frozenset("""
    banks bond book brand card case cash church cook cost cross day dose field foster green gross guard hall hazard key law link lock
    long major notice parks part parts pay plan pool post power price rate rush sales score sharp shift short site small speed staff
    steel street tax terms tool towers unit wage wages water weeks white wood work yard
""".split())
_FIRST_IN_COMPOUNDS = frozenset("anti auto bio co cross de eco full geo half high inter intra long low macro micro mid mini multi non off on over part post pre pro re self semi short sub "
                                "super trans ultra under up well".split())
_LABEL_BEFORE = re.compile(r"(?:^|[|\n#*\[(•\-]|\d\.)[ \t]*\*{0,2}$")
_LABEL_AFTER = re.compile(r"\*{0,2}[ \t]*(?:[|:\n*\])]|$)")
_NAME_FIELD = re.compile(r"(?:(?:first|last|given|family|full|middle|maiden)[ _]?names?|surname|dear|mr|mrs|ms|dr|prof|"
                         r"(?:holder|patient|client|customer|employee|student|applicant|guest|member|tenant|spouse|parent)(?:'s)?[ _]names?|"
                         r"(?:^|\n)\W*name)\W{0,8}$", re.IGNORECASE)
_BLANK = re.compile(r"(?:not|to be|none|n/a|same|see|please|insert|your|enter)\b", re.IGNORECASE)
_SECRET = (r"(?:pass(?:word|wd|code|phrase|key)?|pwd|pin|secret|token|hash(?: value)?|credentials?|bearer|md5|sha-?\d+|ntlm|salt|digest|"
           r"(?:api|access|secret|private|wi-?fi|session|encryption|kerberos) ?key|(?:backup|recovery|access) code)s?")
_SECRET_BEFORE = re.compile(rf"(?:\b|_){_SECRET}\b[*\"'`]*\s*(?:[:=|]|[-=]>|\bis\b|\bto\b|(?=[\"'`])|[\t\n ]$)[\s*\"'`>|]*$", re.IGNORECASE)
_SECRET_ON_LINE = re.compile(rf"(?:\b|_)(?:{_SECRET}|login)\b[^\n]*$", re.IGNORECASE)
_SECRET_LABEL = re.compile(rf"(?:[a-z\-]+ )?{_SECRET}(?: hash)?\s*[:=][\s*]*(?=\S)", re.IGNORECASE)
_ASSIGNED = re.compile(r"[\"']?\s*[:=](?![:/])")
_LABEL_RIGHT_BEFORE = re.compile(r"(?:user|login|handle|account|profile|author|assign|owner|nick|alias)\w*[\"']?\s*[:=]\s*[\"']?@?$|@$", re.IGNORECASE)


def _is_field_name(entity, text: str) -> bool:
    """"contact_phone=", "\"order_total\":": the name of a field, not of a person.

    A name in it leaves the question open ("mary_jones: hello"), and so does a
    chat handle without any ordinary word in it ("zxq_77: hello").
    """
    from .name_evidence import _ordinary_words, get_names_database
    # The detection may hold only a part of the key
    start, end = entity.start, entity.end
    while start and re.match(r"[\w.\-]", text[start - 1]):
        start -= 1
    while end < len(text) and re.match(r"[\w.\-]", text[end]):
        end += 1
    value, after = text[start:end], _ASSIGNED.match(text, end)
    # "root:blue_lamp:0" is a record, not a field
    if not after or text[start - 1:start] == ":" or not re.fullmatch(r"\w+(?:[_.\-]\w+)+", value) or _LABEL_RIGHT_BEFORE.search(text[max(0, start - 30):start]):
        return False
    parts = [w.lower() for w in re.findall(r"[^\W\d_]+", value)]
    names, ordinary = get_names_database(), _ordinary_words()
    known = any(len(w) > 2 and w in ordinary for w in parts)
    quoted = text[start - 1:start] in ('"', "'") and text[end:end + 1] == text[start - 1:start]
    # Beside an ordinary word only a first name counts, and not one that is a word itself: "unit_price", "grant_type"
    is_name = names.is_first_name if known else names.is_name
    if any(len(w) > 2 and w not in ordinary and is_name(w.capitalize()) and not (known and w in _NAME_AND_WORD) for w in parts):
        return False
    return quoted or "=" in after.group() or known


# The document itself says these are people, also when the name is a word: "Fields" after "Peter Fields"
_PROVEN = {"other_script", "own_titled_name", "own_whole_name", "own_nickname", "own_last_first", "own_glued_name", "own_name_after_role", "field_person", "last_name_alone", "name_of_email", "name_in_context", "party_to_a_case", "speaker", "done_by", "titled", "whole_name", "word_name", "name_abroad"}


# The next label of a form, taken for the value of the one before it: "| Last name | |\n| Date of birth |"
_FORM_LABEL = re.compile(
    r"(?:(?:current|home|work|mailing|e-?mail|phone|mobile|contact|emergency|full|first|last|middle|approval|employment|marital|blood|job|user|customer|employee|"
    r"patient|member|account|national|tax|passport|medical|health|social|security|driver'?s?|license|licence|insurance|policy|plan|beneficiary|record|expiration|expiry|"
    r"issue|start|end|hire|birth|biometric|government-issued|relationship|racial|ethnic|and|of|to|the|place|device|vehicle|certificate)[ _/\-]+)*"
    r"(?:date|birth|email|phone|telephone|number|no|id|identifier|address|status|signature|diagnosis|information|details|type|name|title|department|position|age|gender|sex|"
    r"nationality|occupation|background|employee|patient|contact|password|username|pin|city|state|country|code)\W*", re.IGNORECASE)


# "Product Name: ...", "| Chemical name | ...": the label says that no person follows
_NAME_OF_A_THING = re.compile(r"\b(?:product|chemical|drug|brand|equipment|protocol|cookie|hazard|medication|substance|vaccine|material)[ _]?names?\b[^\w\n]*(?:\w+ ){0,2}$", re.IGNORECASE)
# "Customer Name:\n[[First]] Name: Ines", "[[Inspector]] Email: ...": the next label
_REST_OF_LABEL = re.compile(r"(?:['’]s)?(?:[ ][A-Za-z]+){0,2}[ ](?:name|id|identifier|e-?mail|phone|address|number|date|of birth|signature|inspection|details|information|value|type)\b[^\w\n]{0,3}[:|]", re.IGNORECASE)
_IN_HEADING = re.compile(r"[^\n]*\|[ \t]*\n[ \t]*\|?[ \t]*:?-{2,}[\s|:\-]*(?:\n|$)")
_AFTER_LABEL = {"labelled_name", "labeled_text_name", "completed_name"}
_GREETED = re.compile(r"(?i:(?:valued|prospective|esteemed|future|new|fellow) ?\w*|(?:guest|customer|client|supplier|policy ?holder|share ?holder|stake ?holder|supporter|donor|subscriber|member|partner|"
                      r"parent|student|employee|colleague|resident|tenant|applicant|candidate|reader|user|investor|vendor|patient|participant|passenger|traveler|traveller|volunteer|neighbou?r)s?)")


# "- Make: Nissan", "Price per unit", "Total Price: 40", "Sales Tax:", "Parts Used:"
_MAKE = re.compile(r"(?:^|[\n|,])[^\w\n]*(?:make|make/model|model|manufacturer|vehicle(?: make)?|trim)[^\w\n]*[:|][^\w\n]*$", re.IGNORECASE)
_PRICE = re.compile(r"(?:(?:total|unit|list|net|gross|sale|purchase|retail|share|market|base|final) price|price per \w+|price)(?=\W{0,3}(?:per\b|:\W*(?:\d|$|\n)))|sales (?:tax|invoice|order|report|price|volumes?)|(?:spare |auto )?parts (?:used|replaced|needed|list)"
                    r"|parts(?= (?:used|replaced|needed|list)\b)|sales(?= (?:tax|invoice|order|report)\b)|price(?= per\b)", re.IGNORECASE)


def _with_work_words(entity, text: str, known):
    """The words to go by. One word alone ("Cargo") may be a last name, unless it is part of a heading: "Cargo Description", "Cargo:"."""
    from .name_evidence import work_words
    if len(re.findall(r"[^\W\d_]{3,}", entity.text)) > 1 or re.match(r"[*\"']{0,3}:", text[entity.end:entity.end + 4]):
        return known
    before, after = text[max(0, entity.start - 20):entity.start], text[entity.end:entity.end + 20]
    if re.search(r"\bthe $", before) or re.search(r"(?:^|\n)[*# ]*$", before) and re.match(r"[* ]+(?:for|of)\b", after):       # "by the Borrower", "Waybill for"
        return known
    beside = re.search(r"([A-Z][a-z]+) $", before), re.match(r" ([A-Z][a-z]+)\b", after)
    return known if any(m and m[1].lower() in known for m in beside) else known - work_words()


# "author": "Gene Race"
_WHO = re.compile(r"(?:name|author|owner|contact|manager|driver|patient|tenant|customer|client|employee|member|assigned to|signed|by|from|to|dear|attn|who)[\"'*]*\s*[:|=]\W*$", re.IGNORECASE)


def _label_for_a_name(entity, text: str) -> bool:
    """A label was the only reason to take this for a person, and it was none."""
    value = entity.text.strip()
    if value == "N" and text[entity.end:entity.end + 2].upper() == "/A":
        return True
    if (entity.recognition_metadata or {}).get("recognizer_name") == "PersonRecognizer":
        at = entity.start + len(entity.text) - len(entity.text.lstrip())
        if (m := _PRICE.match(text, at)) and m.end() >= entity.start + len(entity.text.rstrip()):
            return True
        if _MAKE.search(text[max(0, entity.start - 30):entity.start]):
            return not re.search(r"[A-Z][a-z]+ [A-Z][a-z]+", value)
    if entity.pattern_name == "labeled_greeting":
        return bool(_GREETED.fullmatch(value))
    # "Hydroxide" follows from "Sodium Hydroxide"
    if entity.pattern_name and entity.pattern_name not in _AFTER_LABEL | {"last_name_alone"}:
        return False
    from .name_evidence import _ordinary_words, get_names_database, work_words
    words = [w.lower() for w in re.findall(r"[^\W\d_]{3,}", value)]
    if _NAME_OF_A_THING.search(text[max(0, entity.start - 40):entity.start]):
        return not any(get_names_database().is_first_name(w.capitalize()) for w in words)
    if not words or entity.pattern_name == "last_name_alone" or any(get_names_database().is_name(w.capitalize()) or w not in _ordinary_words() and w not in work_words() for w in words):
        return False
    # "Author: Gene Race" is a name, the heading "| Name | Biometric Identifier |" is none
    return len(words) > 1 and bool(_IN_HEADING.match(text, entity.end)) or bool(_REST_OF_LABEL.match(text, entity.end))


def not_a_name(entity, text: str) -> bool:
    """Headings and table labels taken for people: "**Balance Sheet**", "Name | Relationship"."""
    if entity.entity_type == "PERSON" and entity.pattern_name == "field_person" and _FORM_LABEL.fullmatch(entity.text.strip()):
        return True
    if entity.entity_type == "PERSON" and entity.pattern_name != "name_abroad" and _label_for_a_name(entity, text):
        return True
    if entity.entity_type != "PERSON" or entity.pattern_name in _PROVEN:
        return False
    # "Password: Green Table" is worth hiding, whatever it was taken for
    if _SECRET_BEFORE.search(text[max(0, entity.start - 40):entity.start]) and not _BLANK.match(entity.text.strip()):
        return False
    from .name_evidence import _ordinary_words, get_names_database, work_words
    from .word_names import plainly_a_word
    if plainly_a_word(text, entity.start, entity.end):
        # "Name: Bill Payment" is a person, whatever the two words mean elsewhere
        return not (" " in entity.text and re.search(r"(?i:\bname)[\"'*]*\s*[:=]\W*$", text[max(0, entity.start - 30):entity.start]))
    names, ordinary = get_names_database(), _ordinary_words()
    if (entity.recognition_metadata or {}).get("recognizer_name") == "PersonRecognizer" and not _WHO.search(text[max(0, entity.start - 30):entity.start]):
        ordinary = _with_work_words(entity, text, ordinary | work_words())
    value = entity.text.strip()
    # A detection may run into the next table cell. The first one decides
    parts = [w for w in re.findall(r"[^\W\d_]+", re.split(r"[\t|\n]", value)[0]) if len(w) > 2]
    if not parts:
        return False
    before = text[max(0, entity.start - 30):entity.start]
    named = [names.is_name(w.capitalize()) for w in parts]
    known = [w.lower() in ordinary for w in parts]
    # "Zaria Wall": an unknown first word may be a rare name
    if known[0] and not any(named):
        if _BLANK.match(value):
            return True
        # "First name: Precious". In a table "| Last name | Relationship |" are both labels
        if _NAME_FIELD.search(before) and (not all(known) or "|" not in before and len(parts) == 1):
            return False
        # In the middle of a sentence it may be a firm: "published by Harbor Entertainment"
        return len(parts) == 1 or not (re.search(r"[a-z,]\*{0,2} \*{0,2}$", before)
                                       or re.match(r"\*{0,2} (?:is|was|has|will|offers|provides|shall|and its)\b", text[entity.end:entity.end + 14]))
    if entity.pattern_name == "labeled_bold_name" and not names.is_first_name(parts[0].capitalize()):
        # Bold text is a heading more often than a person. "**Grant Research**", "**Price**:"
        return any(known) or len(parts) == 1 or bool(re.match(r"\s*\*\*\s*:|:", text[entity.end:entity.end + 5]))
    source = str((entity.recognition_metadata or {}).get("detection_source", ""))
    if (len(parts) == 1 and source in ("lgbm", "names_db", "nltagger") and not _NAME_FIELD.search(before)
            and not names.is_first_name(parts[0].capitalize()) and (not named[0] or parts[0].lower() in _SURNAME_AND_WORD)):
        # One detector's guess at a word that stands alone as a label: "| Price |", "**Repairs**"
        after = _LABEL_AFTER.match(text, entity.end)
        # Alone on its line it may be a signature
        return bool(after) and bool(_LABEL_BEFORE.search(before) or parts[0].lower() in _SURNAME_AND_WORD) and bool(
            re.search(r"[^\s]", after.group()) or re.search(r"[|#*\[(•\-.][ \t]*$", before))
    if entity.pattern_name == "repeated_name" and value.isupper() and len(value) <= 4:
        # "SEO": an acronym in ordinary text, unless its neighbours are in capitals too
        around = re.findall(r"[^\W\d_]{2,}", before)[-1:] + re.findall(r"[^\W\d_]{2,}", text[entity.end:entity.end + 20])[:1]
        return not any(w.isupper() for w in around)
    return False


def only_ordinary_words(entity, text: str) -> bool:
    """"Analysis & Design" is no company, "timeout_seconds" no username, "9:00 to 17:30" no date."""
    if entity.entity_type == "DATE_TIME" and re.fullmatch(_HOUR, entity.text.strip(), re.IGNORECASE):
        start = text.rfind("\n", 0, entity.start) + 1
        line = text[start:(text.find("\n", entity.end) + 1 or len(text) + 1) - 1]
        return not _DATE_ON_LINE.search(line) and any(
            m.start() <= entity.start - start < m.end() for m in _HOURS.finditer(line))
    if (entity.recognition_metadata or {}).get("recognizer_name") in ("StructuredDetector", "LabeledPIIDetector"):
        return False
    before = text[max(0, entity.start - 60):entity.start]
    if _SECRET_BEFORE.search(before):
        return False
    if entity.entity_type == "USERNAME" and _is_field_name(entity, text):
        return True
    if entity.entity_type == "USERNAME" and _SECRET_ON_LINE.search(before):
        return False
    from .name_evidence import _ordinary_words, get_names_database
    value = entity.text.strip()
    parts = [w.lower() for w in re.findall(r"[^\W\d_]+", value) if len(w) > 2]
    if not parts or re.search(r"\d", value):
        return False
    if entity.entity_type == "URL" and _NEXT_SENTENCE.fullmatch(value):        # "on the shelf. To see"
        return True
    known = [w in _ordinary_words() for w in parts]
    if entity.entity_type == "COMPANY" and re.fullmatch(r"[^\W\d_]+-[^\W\d_]+", value):        # "Post-Production"
        return any(known) and not any(get_names_database().is_name(w.capitalize()) for w in parts)
    if entity.entity_type == "COMPANY":
        # "published by Silver Screen Entertainment" is a firm, "Analysis & Design" is not
        return all(known) and not _LEGAL_FORM.search(value) and ("&" in value or not re.search(
            r"\b(?:by|from|at|with|between|for|to)(?: the)? \*{0,2}$", text[max(0, entity.start - 25):entity.start]))
    if entity.entity_type == "USERNAME" and re.search(r"\w[_\-]\w", value):
        # One ordinary word is enough, unless a name stands beside it: "mary_design"
        names = get_names_database()
        before = text[max(0, entity.start - 25):entity.start]
        # "state-of-the-art", "37-year-old": in the middle of a compound, or without a label right before it
        if "-" in value and value.islower() and any(known) and (re.search(r"[\w]-$", before) or (
                all(known) and not re.search(r"(?:[:=]|\bby|\bto|@)\W*$|\b(?:user(?:name)?|login|handle)\W+$", before, re.IGNORECASE))):
            return True
        # "Post-Production", "eco-friendly": a compound in a heading or a table
        if re.fullmatch(r"[^\W\d_]+(?:-[^\W\d_]+)+", value) and (all(known) or parts[0] in _FIRST_IN_COMPOUNDS and any(known)) and not re.search(
                r"(?:[:=@]|\bby)\W*$|\b(?:user(?:[ _]?name)?|login|handle|account)\W+$", before, re.IGNORECASE):
            return True
        # "long-standing", "Cross-Functional": a compound in a sentence. Usernames have a first name in them, or a label
        if (re.fullmatch(r"[^\W\d_]+(?:-[^\W\d_]+)+", value) and re.search(r"[a-z,] $", before) and not _ACCOUNT_LABEL.search(before)
                and not any(names.is_first_name(w.capitalize()) and w not in _NAME_AND_WORD for w in parts)):
            return True
        return (any(known) and (all(known) or not any(names.is_name(w.capitalize()) for w in parts))
                and not _ACCOUNT_LABEL.search(before))
    if entity.entity_type == "USERNAME" and value.isalpha() and value.istitle():        # "Account Setup"
        return all(known) and not re.search(r"[:=@]\W*$", text[max(0, entity.start - 6):entity.start])
    return False


class QuickContextEnhancer(LemmaContextAwareEnhancer):
    """Presidio walks through every token of the text for every match, which on
    long pages takes most of the time. The tokens are in order, so search."""

    @staticmethod
    def _find_index_of_match_token(word, start, tokens, tokens_indices):
        # The first token that starts at `start` or ends after it
        at = bisect_right(tokens_indices, start) - 1
        if at >= 0 and (tokens_indices[at] == start or start < tokens_indices[at] + len(tokens[at])):
            while at and tokens_indices[at - 1] == start:
                at -= 1
            return at
        if at + 1 < len(tokens):
            return at + 1
        raise ValueError("The match lies behind the last token")


def without_labels(entities: List, text: str) -> List:
    """Move the ends of a detection in, off the words that only say what it is."""
    out = []
    for e in entities:
        # A value read from beside its label, or from a table, has its true ends: "customer ID: ACCT#20417"
        if e.entity_type in _LABELLED and not (e.pattern_name or "").startswith(("encoded_", "labelled_", "column_", "whole_address", "address_")):
            start, end = e.start, e.end
            # A passphrase may begin with any word, so only its own label is cut off
            m = (_SECRET_LABEL if e.entity_type == "CREDENTIAL" else _BEFORE).match(text, start, end)
            # Something with a digit or an @ must be left, or the words were the value
            colon = m and re.search(r"[:=][\s*]*$", m.group())
            if m and (colon and end - m.end() > 1 or re.search(r"[\d@]", text[m.end():end])) and not (
                    # "ACCT 20417" may be a code as it stands
                    m.group().isupper() and not re.search(r"[:#=]", m.group())):
                start = m.end()
            if e.entity_type == "BANK_NUMBER":        # "account number 4481920375 with us"
                m = re.search(r"(?<=\d)(?:\s+[a-z]+)+$", text[start:end])
                end = start + m.start() if m else end
            if e.entity_type == "AGE":
                m = _AFTER_AGE.search(text, start, end)
                if m and re.search(r"\d", text[start:m.start()]):
                    end = m.start()
            if (start, end) != (e.start, e.end):
                e = replace(e, start=start, end=end, text=text[start:end])
        out.append(e)
    return out
