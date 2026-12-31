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
from typing import List

from presidio_analyzer.context_aware_enhancers import LemmaContextAwareEnhancer

_FLAGS = re.DOTALL | re.MULTILINE
_CAPITALISED = re.compile(r"\b[A-Z][a-z]{2,}")
_LOWER = re.compile(r"\b[a-z]{3,}")
# "Bank of America Corp": the pattern alone would find only "America Corp"
_LEADING = re.compile(r"(?:\b[A-Z][\w&'.\-]*,?\s+(?:(?:of|and|the|for|de|du|la|&)\s+){1,2})+$")
_IN_A_PLACE = re.compile(r"([^\W\d_]+)(\s+(?:under|upon|on|in|by|le|la|de|en|cum|next|super)\s+(?:the\s+)?)(?=[^\W\d_])", re.IGNORECASE)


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
                if value[m.end():].lower() in _ordinary_words():
                    continue
                # "Comment by jdoe": a username, which on its own would not pass as a place
                if value[m.end()].isupper() or m[2].split()[0].lower() != "by":
                    r = copy.copy(r)
                    r.start += m.end()
            kept.append(r)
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
             "DRIVERS_LICENSE", "DATE_TIME", "MEDICAL_RECORD", "IP_ADDRESS", "EMAIL_ADDRESS"}
_LABEL_WORDS = (r"account|acct|a/c|bank|routing|transit|sort|code|checking|savings|deposit|number|num|no|nbr|phone|telephone|tel|"
                r"mobile|cell|fax|call|home|work|office|daytime|evening|contact|ssn|social|security|aged?|date|dob|birth|born|of|"
                r"card|credit|debit|passport|driver'?s?|licen[cs]e|patient|member|policy|invoice|order|customer|"
                r"balance|amount|total|salary|email|e-mail|mail|ip|address|id|is|the|my|your|at|on|and")
# A label ends in a space or a colon. "ID-20417" and "ACCT20417" are one value, so nothing is cut off there
_BEFORE = re.compile(rf"(?:(?:{_LABEL_WORDS})(?:\s*[:#=][\s:#=]*|\.?\s+(?:[-–—]\s+)?))+(?=[\w(+$€£*])", re.IGNORECASE)
_AFTER_AGE = re.compile(r"[\s\-]*(?:years?|yrs?)?[\s\-]*(?:of\s+age|old)?\.?$", re.IGNORECASE)


_LEGAL_FORM = re.compile(r"\b(?:Ltd|Limited|Inc|Incorporated|Corp|Corporation|LLC|LLP|GmbH|S\.?A|PLC|AG|N\.?V|B\.?V|KGaA)\b\.?", re.IGNORECASE)
_HOUR = r"(?:[01]?\d|2[0-3])[:.][0-5]\d(?:\s*[ap]\.?m\b\.?)?"
_HOURS = re.compile(rf"(?<![\d:.\-/]){_HOUR}\s*(?:to|until|till|and|[-–—])\s*{_HOUR}(?![\d:])", re.IGNORECASE)
_DATE_ON_LINE = re.compile(r"\d[/.\-]\d{1,2}[/.\-]\d|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d|\d (?:jan|feb|mar|apr|"
                           r"may|jun|jul|aug|sep|oct|nov|dec)|\b(?:born|birth)\b", re.IGNORECASE)
_NEXT_SENTENCE = re.compile(r"[^\W\d_]+\.\s+[A-Z][a-z]+")
_ACCOUNT_LABEL = re.compile(r"user|login|handle|account|profile|@|assign|\bby[: ]|\bid\b", re.IGNORECASE)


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
    if not after or not re.fullmatch(r"\w+(?:[_.\-]\w+)+", value) or _LABEL_RIGHT_BEFORE.search(text[max(0, start - 30):start]):
        return False
    parts = [w.lower() for w in re.findall(r"[^\W\d_]+", value)]
    names, ordinary = get_names_database(), _ordinary_words()
    known = any(len(w) > 2 and w in ordinary for w in parts)
    # Price, Max and Grant are names too. Beside an ordinary word only a first name counts: "unit_price"
    is_name = names.is_first_name if known else names.is_name
    if any(len(w) > 2 and w not in ordinary and is_name(w.capitalize()) for w in parts):
        return False
    quoted = text[start - 1:start] in ('"', "'") and text[end:end + 1] == text[start - 1:start]
    return quoted or "=" in after.group() or known


def only_ordinary_words(entity, text: str) -> bool:
    """"Analysis & Design" is no company, "timeout_seconds" no username, "9:00 to 17:30" no date."""
    if entity.entity_type == "DATE_TIME" and re.fullmatch(_HOUR, entity.text.strip(), re.IGNORECASE):
        start = text.rfind("\n", 0, entity.start) + 1
        line = text[start:(text.find("\n", entity.end) + 1 or len(text) + 1) - 1]
        return not _DATE_ON_LINE.search(line) and any(
            m.start() <= entity.start - start < m.end() for m in _HOURS.finditer(line))
    if (entity.recognition_metadata or {}).get("recognizer_name") in ("StructuredDetector", "LabeledPIIDetector"):
        return False
    if entity.entity_type == "USERNAME" and _is_field_name(entity, text):
        return True
    from .name_evidence import _ordinary_words, get_names_database
    value = entity.text.strip()
    parts = [w.lower() for w in re.findall(r"[^\W\d_]+", value) if len(w) > 2]
    if not parts or re.search(r"\d", value):
        return False
    if entity.entity_type == "URL" and _NEXT_SENTENCE.fullmatch(value):        # "on the shelf. To see"
        return True
    known = [w in _ordinary_words() for w in parts]
    if entity.entity_type == "COMPANY":
        return all(known) and not _LEGAL_FORM.search(value)
    if entity.entity_type == "USERNAME" and re.search(r"\w[_\-]\w", value):
        # One ordinary word is enough, unless a name stands beside it: "mary_design"
        names = get_names_database()
        return (any(known) and (all(known) or not any(names.is_name(w.capitalize()) for w in parts))
                and not _ACCOUNT_LABEL.search(text[max(0, entity.start - 25):entity.start]))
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
        if e.entity_type in _LABELLED and not (e.pattern_name or "").startswith(("encoded_", "labelled_", "column_")):
            start, end = e.start, e.end
            m = _BEFORE.match(text, start, end)
            # Something with a digit or an @ must be left, or the words were the value
            if m and re.search(r"[\d@]", text[m.end():end]) and not (
                    # "ACCT 20417" may be a code as it stands
                    m.group().isupper() and not re.search(r"[:#=]", m.group())):
                start = m.end()
            if e.entity_type == "AGE":
                m = _AFTER_AGE.search(text, start, end)
                if m and re.search(r"\d", text[start:m.start()]):
                    end = m.start()
            if (start, end) != (e.start, e.end):
                e = replace(e, start=start, end=end, text=text[start:end])
        out.append(e)
    return out
