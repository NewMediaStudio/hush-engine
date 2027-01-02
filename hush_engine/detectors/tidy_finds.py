"""Cuts a find back to the value in it, and drops finds that are only a label or a product code.

"[[4 Oak Road. The]] lease", "[[submitted by Ines Okafor]]" and "State: [[NC, Postcode: 27599]]" cover
words that protect nobody. Only words of the sentence or the form are cut, never a digit, and never
anything from dates, times or amounts of money.
"""

import re
from dataclasses import replace
from functools import lru_cache
from typing import FrozenSet, List

from hush_engine.data.cities_database import get_cities_db

# Words that start the next sentence, or go on with this one
_AFTER = re.compile(r"(?:[\s,;:/(]+(?:and|or|via|to|at|for|will|between|by|from|is|was|are|were|has|on|with|place|and (?:I|can|my|the|his|her|we|is|was))(?= |$)"
                    r"|[.!?]['\")]?\s+(?:The|This|That|These|Those|My|Our|Your|His|Her|Their|Its?|I|We|You|He|She|They|For|Please|If|In|On|At|To|As|No|All|Any|Born(?: on)?|Contact|Once|When|After|Before)"
                    r"|[,;/]\s*(?:City|State|Phone(?: Number)?|Medical(?: Record)?|Member ID|Account|Data Controller|Date(?: of Birth)?|DOB|SSN|Email|ZIP(?: Code)?|Postcode|Country|County|Credit Card(?: Number)?|Permit Number|Social Security(?: Number)?|Notably|Grantee|Grantor)"
                    r"|\.\s+(?:Permit|Credit Card|Account|Policy|Phone|Social Security) Number"
                    r"|[.!?]\s+(?:His|Her|My|The|Their) (?:Social Security|phone|email|date of birth|credit card)(?: number)?"
                    r"|(?<=[a-z]) (?:Newsletter|(?:Marketing )?Strategy Document|(?:Legal )?Agreement|Report|Policy|Certification|Unveils|Announces|Annual)"
                    r")$")
_JOINING = re.compile(r"[a-z]{2,5}")
_OWNER = re.compile(r"(?<=[^\W\d_]{2})['’]s$")
_BEFORE = re.compile(r"(?:(?:(?i:(?:submitted|signed|issued|written|prepared|reported|approved|requested|owned|managed|manufactured) (?:by|to)|consigned to|harvested on|born on|as of|cvv of|like|being|identifiers?|for|of|at|"
                     r"from|notify|pin|staff|(?:\*\*)?(?:street |home |mailing )?address(?: as|:)(?:\*\*)?|(?:report|overview|information|notice|letter|summary|review|profile|notes?|batch [^ ]{3,20} (?:is|was) produced|dear|ssn|company:) ?(?:for |of |from |to |by )?(?:the )?|(?:blood )?type:?|state:|city:)|[\-*•]|\d\.)\s+(?=\S)|[A-Z][a-z]+ ID (?=[A-Z]*-?\d))")
_NEXT_FIELD = re.compile(r"\s*[,;/\n|.]\s*(?:Social Security(?: Number)?|SSN|(?:Credit Card|Permit|Phone|Account|Policy) Number|Postcode|Postal Code|ZIP(?: Code)?|State|City|County|Country)\s*:\s*|,\s*postcode\s+", re.IGNORECASE)
# "username=olabrandt", "<firstName>Ola": the key goes, the value stays
_KEY = re.compile(r"<?(?:user_?name|first_?name|last_?name)[=>](?=\S{3})", re.IGNORECASE)
_TRIMMED = {"CREDENTIAL", "PERSON", "LOCATION", "COMPANY", "NATIONAL_ID", "BANK_NUMBER", "VEHICLE_ID", "MEDICAL"}
_BEFORE_FOR = {
    "LOCATION": re.compile(r"[\-*•\d]|of |at |for |from |like |Dear |(?i:(?:\*\*)?(?:street |home |mailing )?address)"),
    "PERSON": re.compile(r"(?i:\w+ (?:by|to)|from|notify)\s"), "COMPANY": re.compile(r"[A-Z][a-z]+ ID |(?i:at|from|notify|by|ssn|company:|(?:report|overview|information|notice|letter|summary|review|profile|notes?) (?:for|of|from|to|by)|batch \S+ (?:is|was) produced by)\s"), "MEDICAL": re.compile(r"(?i:blood|type)"),
}

_STREET_WORD = re.compile(r"st|street|ave|avenue|rd|road|ln|lane|dr|drive|blvd|boulevard|court|ct|plaza|square|park|parkway|way|highway|hwy|circle|terrace|row|hill|hills|bridge|city|county|town|village|"
                          r"island|lake|river|bay|beach|mount|mountain|valley|port|harbor|harbour|church|hospital|school|university|college|haven|garden|gardens|heights|hotel|airport|station|tower|house|hall",
                          re.IGNORECASE)
_BUSY = re.compile(r"\b(?:by|from|at|with|between|for|to|of)(?: the)? [*\"]{0,2}$")
_LEGAL = re.compile(r"\b(?:inc|incorporated|limited|ltd|llc|llp|corp|corporation|gmbh|ag|plc|co|company|s\.?a|b\.?v|pty|group|holdings|bank)\b\.?", re.IGNORECASE)
_FIRM_END = re.compile(r"\b(?:inc|incorporated|limited|ltd|llc|llp|corp|corporation|gmbh|plc|group|holdings|bank)\b\.?$", re.IGNORECASE)
_UNIT = re.compile(r"\d+(?:[kM]?VA|[kMG]?Hz|ms|k?W|V|A|[GMKT]B|hrs?|min|mg|ml|kg|cm|mm|px|GHz)", re.IGNORECASE)
_MACHINE = re.compile(r"(?:win|x|amd|arm|base|utf|sha|aes|rsa|http|ipv|i)-?\d{1,4}", re.IGNORECASE)
_ACCOUNT = re.compile(r"(?:user ?(?:name|id)?|login|handle|account|profile|nick(?:name)?|alias|member|author|by|screen ?name|@|id)[\"'*`]*\s*(?:[:=|>]|is|was)?\s*[\"'*`|>(]*$", re.IGNORECASE)
_PRODUCT = re.compile(r"(?:\b(?:sku|part(?: number| no\.?)?|item(?: code| number)?|product(?: code| id)?|model|models|offer code|promo code|coupon|series|course|flight|route|altitude|grade|standard|astm|iso)\b[\"'*]*\s*[:#=|]?\s*[\"'*|]*)$",
                      re.IGNORECASE)


@lru_cache(maxsize=1)
def _known() -> FrozenSet[str]:
    from .name_evidence import _ordinary_words, work_words
    return _ordinary_words() | work_words()


def _words(value: str) -> List[str]:
    return [w.lower() for w in re.findall(r"[^\W\d_]+", value) if len(w) > 2]


def _all_known(value: str) -> bool:
    words = _words(value)
    return bool(words) and all(w in _known() for w in words)


def _a_label(e, text: str) -> bool:
    """"Building Permit", "Shipping Method:", "My street": words of a form that were taken for a place or a firm."""
    value, after, before = e.text.strip(), text[e.end:e.end + 12], text[max(0, e.start - 30):e.start]
    if re.search(r"\d", value) or not _all_known(value):
        return False
    if e.entity_type == "LOCATION":
        if re.fullmatch(r"(?:my|your|her|his|their|our|the) street", value, re.IGNORECASE):
            return after.startswith(" address")
        # "[[South]] Harrowby": the first half of a town that is no word
        if value[:1].isupper() and (re.match(r" [A-Z][a-z]", after) or re.search(r"(?:[A-Z]\w+|&|Co\.) $", before)) and (e.recognition_metadata or {}).get("recognizer_name") == "WordModel" or re.search(r"(?:&|Co\.) $", before):
            return False
        return not _STREET_WORD.fullmatch(value.split()[-1].strip(".,")) and not get_cities_db().is_city(value)
    if re.match(r"(?: Names?)?[*\"']{0,3}\s*[:|]", text[e.end:e.end + 12]) and re.search(r"(?:^|[\n|*\-])[ \t*]*$", before):       # "| Consignee Company | ..."
        return not _FIRM_END.search(value)
    return not _LEGAL.search(value) and not _BUSY.search(before)


_SECRET = re.compile(r"\b(?:pass\w*|key|token|secret|pin|code|credentials?)\b[^\n]{0,8}$", re.IGNORECASE)


def _plain_words(value: str) -> bool:
    return bool(re.fullmatch(r"[^\W\d_]+(?:[\-_][^\W\d_]+)*", value)) and _all_known(value)


def _a_code(e, text: str) -> bool:
    """"SKU: ABC123", "Win64", "50Hz", "third-party": nobody's user name."""
    value, before = e.text.strip(), text[max(0, e.start - 30):e.start]
    if re.search(r"\d", value) and (re.search(r"[\w\-]$", before) or re.match(r"-?\w", text[e.end:e.end + 2])):       # a part of a longer code
        return False
    if _UNIT.fullmatch(value) or _MACHINE.fullmatch(value):
        return True
    if _SECRET.search(before):
        return False
    account = _ACCOUNT.search(before)
    # "placed by third-party networks", "Login Time", "Member shall": without a mark in between, words are words
    if account and not (_plain_words(value) and re.fullmatch(r"[\w ]+ ", account.group()) and not re.search(r" (?:is|was) $", account.group())):
        return False
    if _PRODUCT.search(before) and sum(c.isdigit() for c in value) < 6:
        return True
    if re.fullmatch(r"[A-Z]{1,5}-?\d{1,4}", value):          # "ITM003", "P001": in a table or a list, where nothing says who
        return bool(re.search(r"[|:\-][ \t*]*$", before)) and bool(re.match(r"[ \t*]*(?:[|:\n]|$)", text[e.end:e.end + 20]))
    if re.fullmatch(r"[A-Z]\d{2,3}", value):                # "a Galaxy S24"
        return bool(re.search(r"[a-z] $", before))
    return _plain_words(value) and not re.search(r"[:=]\W*$", before)


_MAKES = re.compile(r"\b(?:Toyota|Honda|Ford|Nissan|Mazda|Subaru|Hyundai|Kia|Volkswagen|VW|BMW|Audi|Chevrolet|Chevy|Dodge|Jeep|Chrysler|Lexus|Acura|Infiniti|Volvo|Renault|Peugeot|Citro[eë]n|Fiat|Skoda|Seat|Opel|"
                    r"Suzuki|Mitsubishi|Tesla|Porsche|Jaguar|Land Rover|Buick|Cadillac|GMC|Lincoln|Samsung|Canon|Nikon|Sony) $")
_WHO = re.compile(r"(?:name|author|owner|contact|manager|driver|patient|tenant|customer|client|employee|member|assigned to|signed|by|from|to|dear|attn|who|mrs?|ms|dr)[\"'*.]*\s*[:|=]?\W*$", re.IGNORECASE)


# Names that are words, in phrases where they are words: "Bill of Lading", "Grant Agreement", "County of ...", "Allen wrench"
_PHRASE = re.compile(r"Bills?(?= (?:of (?:Lading|Materials|Sale|Rights|Exchange)|Summary|Statement|Payment|Amount|Number|Date)\b)|Bill (?:Summary|Statement|Payment)|(?:Utility|Phone|Electric(?:ity)?|Freight|Hospital|Water|Gas|Unique) Bills?|"
                     r"Green Cards?|County(?= of\b)|Grant(?= (?:of|Agreement|Application|Duration|Amount|Number|Proposal|Research|Program)\b)|Grant (?:Agreement|Application|Amount|Proposal|Research)|"
                     r"(?:Summer|Winter|Autumn|Spring)(?= (?:Campaign|Collection|Sale|Season|Semester|Term)\b)|(?:Summer|Winter) (?:Campaign|Collection|Sale|Season)|Allen(?= (?:wrench|key|bolt|screw))|Title [IVX]+|"
                     r"(?:(?:Green|ATM|Credit|Debit) )Card|Green(?= Cards?\b)|Sales(?= [A-Z][a-z]|(?: data| figures| team))|Young(?= (?:adults?|people|professionals|children|readers|women|men)\b)|Red Cross|"
                     r"Born(?= on\b)|(?:WHEREOF|Whereof)|Case Law|(?:Hard |Soft )?Art(?= (?:Gallery|Director|Supplies)\b)")


# "- Foster a good spirit", "- Mark the boxes", "Contact: Rinse with water": an order, at the start of a line or a sentence
_START = re.compile(r"(?:^|\n|[.:!?] |[\-*•] |\d\. )[*\"]{0,2}$")
_ORDER = re.compile(r" (?:a|an|the|your|our|any|all|these|those|strong|new|each|every)\b")
_GOES_ON = re.compile(r" (?:with|of|from|immediately|thoroughly|slightly|carefully|regularly|between|through)\b|,? this is\b")


def _no_person(e, text: str) -> bool:
    """"Monthly Sales Figures", "Machined Parts", "The Shopify Team", "Toyota Camry". Nothing that holds a first name."""
    from .name_evidence import _name_words, get_names_database
    names, value, before = get_names_database(), e.text.strip(), text[max(0, e.start - 30):e.start]
    at = e.start + len(e.text) - len(e.text.lstrip())
    if (m := _PHRASE.match(text, at)) and m.end() == at + len(value) and not _WHO.search(before):
        return True
    if value[:1].islower() and before[-1:].isalpha() and e.pattern_name == "party_to_a_case":       # "to provi[[de]] Plaintiff"
        return True
    words, after = _words(value), text[e.end:e.end + 20]
    if len(words) == 1 and value.isalpha() and _START.search(before) and (words[0] in _name_words() and _ORDER.match(after)
                                                                          or words[0] in _known() and (_ORDER.match(after) or _GOES_ON.match(after))):
        return True
    if not words or any(names.is_first_name(w.capitalize()) for w in words):
        return False
    if re.search(r" (?:Team|Department|Helpdesk|Rewards)$", value) or _MAKES.search(before):
        return True
    if value == "IDs" or e.pattern_name == "labeled_text_name" and len(words) == 1 and words[0] in _known() and text[e.end:e.end + 1] == ":":
        return True
    # A person's last word is the last name. "Sales Figures" ends in a word that is none
    return len(words) > 1 and _all_known(value) and not re.search(r"[a-z][A-Z]", value) and not names.is_name(words[-1].capitalize()) and not _WHO.search(before)


# Names of fields and roles, when they are the whole find: "Subscriber", "CAS Number", "Zip Code"
_FIELDS = frozenset("""price|cas number|subscriber|plaintiff|defendant|policyholder|parts|pickup|waybill|debtor|creditor|lessee|pass|departure|departing|intern|count|panel|lessor|bride|groom|borrower|lender|identifier|cookie|cookies|honorable|cheque|vessel|bulletin|sales|omitted|redeem|read|
farmer|officer|foi officer|citizenship|credits|swot analysis|gantt|iris scan|cross-section|cross-certificate|machined parts|bill to|ship to|sold to|bill summary|dob|ssn|ssns|ip|ipv4|ipv6|zip|zip code|postal code|code|date|street|street address|city|state|
county|country|root|no.|number|unit|unit price|data|port|superior court|supreme court|capital city|border crossing|instructions|hazard|goggles|payload|flagged|nominees|add|radius|firstname|lastname|first name|last name|username|user name|full name|
my current street|the county|the city|the state|held in contempt of court""".replace("\n", "").split("|"))
_NO_USER = re.compile(r"(?:\d+(?:ft|fps|mp|mm|cm|km|kg|lb|lbs|nd|rd|th|st|k|p)|(?:IC|LD|LC|EC)\d{2}|[HP]\d{3}|[PBCU]0\d{3}|\d{1,3}MP|SKU-?\d{2,8}|(?i:up-to|lithium-ion|iris_scan)|[A-Z]{2}256|(?i:e\.g|i\.e)|(?i:\w+\.(?:pdf|docx?|xlsx?|csv|json|xml|html?|png|jpe?g|txt|zip|py|js))|(?:self|requests|response|request|json|math|window|document|console)\.\w+)")
_SNAKE = re.compile(r"[a-z]+(?:_[a-z]+){1,4}|[a-z]+(?:[A-Z][a-z]+){1,3}|(?:[A-Z][a-z]+){2,4}|[A-Z]?[a-z]+(?:-[a-z]+){1,3}")
# "500.00", "92/100": a sum or a score. "3000", "1001-2000", "1st of each month": no date
_AMOUNT = re.compile(r"\d{1,7}\.\d{1,2}|\d{1,3}/(?:\d0{1,2}|\d{1,2})|\d{1,3}(?:,\d{3})+(?:\.\d\d)?")
_NO_DATE = re.compile(r"(?!(?:19|20)\d\d\b)\d{1,7}(?:[\-–](?!(?:19|20)\d\d\b)\d{1,7})?|(?:19|20)\d\d[\-–](?!(?:19|20)\d\d\b)\d{4}|(?!(?:19|20)\d\d\b)\d{4}[\-–](?:19|20)\d\d|\d{1,2}(?:st|nd|rd|th)(?: day)? of (?:each|every|the) month")
_HELD_BY = re.compile(r"(?:user ?(?:name|id)?|login|handle|alias|nick(?:name)?|screen ?name)\W{0,6}(?:is|was)?\W{0,4}$", re.IGNORECASE)


# "3-5 business days": how long, not when
_HOW_LONG = re.compile(r"\d{1,3}(?: ?(?:-|–|to) ?\d{1,3})? (?:business |working |calendar )?(?:days?|hours?|weeks?|minutes?)(?: from [a-z ]{3,30})?", re.IGNORECASE)
_BORN = re.compile(r"\b(?:born|birth|dob|time)\b|\b(?:at|by|around|until|till|since|from) $", re.IGNORECASE)        # "at 1930" is a time
# "Annual Report 2034", "fiscal year 2034", "| 2034 | $1,000": nobody's year. A year without such a word may be a year of birth
_A_REPORT = re.compile(r"\b(?:reports?|fiscal|annual|budget|tax|quarter|Q[1-4]|semester|trends|profits?|revenue|sales|forecast|target year|edition|conference|season|campaign|references)\b|\bet al\b|\(\d{4}\)\.|\d{4} *\| *[$€£]?\d[\d,.]*", re.IGNORECASE)
_A_STANDARD = re.compile(r"\b(?:NIST SP|SP|FIPS|ISO|IEC|IEEE|RFC|FY|ASTM|EN|DIN|ANSI|ports?|port_range)[\"' :]{1,5}$")
# A sentence, not a place: "ECG showed ST", "submitted by Dr"
_IN_A_PLACE = frozenset("of the and on upon in at near by de la le les du des del der den van von y e el al da do dos das am an im st".split())


def clear_mistake(kind: str, value: str, text: str, start: int, source: str = "") -> bool:
    """A form's own word, a unit, a file name or a name in code. It says nothing about anybody."""
    value = value.strip(" \t\n*\"':,|[]")
    if kind == "DATE_TIME" and (_HOW_LONG.fullmatch(value) or source == "word_model" and re.fullmatch(r"(?:19|20)\d\d(?:[\-–](?:19|20)\d\d)?", value) and _A_REPORT.search(text[max(0, start - 30):start + len(value) + 25]) and not _BORN.search(text[max(0, start - 30):start])):
        return True
    if kind == "ID" and source == "word_model" and _A_STANDARD.search(text[max(0, start - 20):start]):
        return True
    if kind in ("PERSON", "LOCATION", "COMPANY", "USERNAME", "MEDICAL", "ID") and value.lower() in _FIELDS:
        if kind != "PERSON":
            return True
        # "Ms. Price", "Price, Ola", "Jonas Farmer", "Price said": a label stands before a colon, or alone in a cell or on a line
        from .name_evidence import get_names_database
        at = text.find(value, start)
        before, after = text[max(0, at - 20):at], text[at + len(value):at + len(value) + 20]
        if re.search(r"(?:\b(?:Mrs?|Ms|Dr|Prof|Sir|Dear|Judge)\.? |[A-Z][a-z]+ |[A-Z]\. )$", before) or re.match(r", [A-Z]", after):
            return False
        return not get_names_database().is_name(value.capitalize()) or bool(re.match(r"[*\"' \t]*(?:[:|(\n]|$)", after))
    if kind == "ID" and (_AMOUNT.fullmatch(value) or source in ("column_unique", "column_device") and re.fullmatch(r"\d{1,3}", value)):
        return True
    if kind == "IP_ADDRESS" and re.fullmatch(r"255\.255\.\d{1,3}\.\d{1,3}|0\.0\.0\.0|127\.0\.0\.1", value):      # a mask, or "this computer"
        return True
    if kind == "DATE_TIME" and source == "word_model" and _NO_DATE.fullmatch(value) and not re.fullmatch(r"(?:[01]\d|2[0-3])[0-5]\d", value):       # "1730" is a time
        return True
    if kind == "CREDENTIAL" and re.fullmatch(r"[A-Z]?[a-z]{2,}(?:[\-/][A-Z]?[a-z]{2,})+|[a-z]+(?:_[a-z]+)+", value):
        # "password: click-through" may be one
        return _all_known(value) and not re.search(r"[:=][\s\"'*`]*$|\b(?:is|was) [\"'*`]*$", text[max(0, start - 12):start])
    if kind == "USERNAME" and not _HELD_BY.search(text[max(0, start - 30):start]):
        if _NO_USER.fullmatch(value):
            return True
        if _SNAKE.fullmatch(value) and value.lower() not in ("self-employed", "born-again") and not re.search(r":[\s*\"']{1,4}$", text[max(0, start - 6):start]):
            words = [w.lower() for w in re.findall(r"[A-Z]?[a-z]+", value)]
            from .name_evidence import get_names_database
            return all(w in _known() or w in ("id", "ip", "mac", "jwt", "vlan", "uuid", "api", "url", "eco", "pre", "post", "anti", "non", "ttl", "csrf") for w in words) and not any(get_names_database().is_first_name(w.capitalize()) for w in words)
    return False


_MONTH = re.compile(r"January|February|March|April|May|June|July|August|September|October|November|December", re.IGNORECASE)
_SHORT_FORMS = frozenset("TBD TBA TBC USD EUR GBP CAD AUD JPY CHF INR N/A NA CTA CTAS KPI KPIS FAQ FAQS SKU SKUS API APIS HR PPE SDS MSDS ETA ETD ASAP PDF CSV ROI SLA SLAS HVAC LED LCD GPS EPA FDA OSHA HIPAA GDPR EMS HCP EIA DMP CI CIS NDA RFP".split())
_NO_NAME = re.compile(r"Help ?[Dd]esk|Mon|Tue|Wed|Thu|Fri|Sat|Podcast|Waybill|Mileage|Tardy|Blu-ray")
_METRES_BEFORE = re.compile(r"(?:\d\.| [x×] ?|[x×] \d\.)$|(?:dimension|height|length|width|depth|distance|radius|diameter)\w*\W{0,20}$", re.IGNORECASE)
_METRES_AFTER = re.compile(r" ?(?:(?:x|by|wide|long|high|tall|deep|thick|above|below|from|radius|height|length)\b|[x×])")
_COUNTED = re.compile(r"\b(?:weeks?|days?|months?|chapters?|pages?|pp\.?|steps?|questions?|sections?|items?|grades?|ages?|lines?|slides?|minutes|hours)[* ]{1,3}$", re.IGNORECASE)
_WITH_UNIT = re.compile(r"\d+(?:\.\d+)?-\d+(?:\.\d+)? ?(?:mm|cm|kg|km|mg|ml|gb|tb|mb|kw|hz|ghz|mhz|nm|psi|rpm|v|w|%)", re.IGNORECASE)


def _substance(value: str) -> bool:
    """A CAS number, such as 7664-41-7: the last digit is a checksum."""
    digits = value.replace("-", "")
    return bool(re.fullmatch(r"\d{2,7}-\d\d-\d", value)) and sum(int(c) * (i + 1) for i, c in enumerate(reversed(digits[:-1]))) % 10 == int(digits[-1])


def _plain_mistake(e, text: str) -> bool:
    """Metres taken for months of age, a month for a medicine, "TBD" for a place."""
    value, before, after = text[e.start:e.end], text[max(0, e.start - 40):e.start], text[e.end:e.end + 30]
    if e.entity_type == "AGE":
        metres = re.fullmatch(r"\d{1,3} ?m", value) and (_METRES_AFTER.match(after) or _METRES_BEFORE.search(before))
        return bool(metres or value == "18" and re.search(r"\b(?:at least|over|under|minimum age(?: of)?|older than|younger than|above|below) $", before, re.IGNORECASE) or re.match(r" ?(?:-|–|to) ?\d{1,3}\b(?!-\d)", after) or re.search(r"(?<![\d\-/])\d{1,3} ?(?:-|–|to) ?$", before))
    if e.entity_type == "MEDICAL":
        return _MONTH.fullmatch(value) is not None
    if e.entity_type == "USERNAME":     # "Low-angle"
        from .name_evidence import get_names_database
        words = value.split("-")
        return (len(words) > 1 and all(w.isalpha() for w in words) and not _ACCOUNT.search(before) and value.lower() != "self-employed" and any(w.lower() in _known() or len(w) < 4 for w in words)
                and not any(get_names_database().is_name(w.capitalize()) for w in words))
    if e.entity_type == "ID" and (_WITH_UNIT.fullmatch(value) or _substance(value) or re.fullmatch(r"\d{1,3} ?[-–] ?\d{1,3}", value) and _COUNTED.search(before)
                                  or re.fullmatch(r"\d{3}-\d{1,3}", value) and re.search(r"\d,$", before) and re.match(r",\d{3}", after)):
        return True
    return e.entity_type in ("LOCATION", "PERSON", "COMPANY", "ID") and (value.strip(" .:*") in _SHORT_FORMS or _NO_NAME.fullmatch(value) is not None)


def _a_sentence(value: str) -> bool:
    words = re.findall(r"[^\W\d_]+", value)
    small = [w for w in words if w.islower() and w not in _IN_A_PLACE]
    if not small or any(_STREET_WORD.fullmatch(w) for w in words) or not all(w in _known() for w in small):
        return False
    from hush_engine.data.countries_database import get_countries_database
    big = [w for w in words if w[:1].isupper() and len(w) > 2]
    return not any(get_cities_db().is_city(" ".join(p)) or get_countries_database().is_country(" ".join(p)) for n in (1, 2) for p in zip(*(big[i:] for i in range(n))))


def _needless(e, text: str) -> bool:
    if _plain_mistake(e, text) or clear_mistake(e.entity_type, e.text, text, e.start, e.pattern_name or ""):
        return True
    about = e.recognition_metadata or {}
    after = text[e.end:e.end + 20]
    if e.entity_type == "PERSON":
        # word_names.py weighed the words around "Hope Service" already
        return e.pattern_name != "word_name" and _no_person(e, text)
    if e.entity_type == "USERNAME" and re.match(r"[\"']\s*:", after) and text[e.start - 1:e.start] in ("'", '"') and _all_known(e.text):       # {"request_date": ...}
        return True
    if e.entity_type == "CREDENTIAL":
        return e.text.strip().isdigit() and re.search(r"(?:expires(?:_?in)?|max[_\-]?age|ttl)\W{1,4}$", text[max(0, e.start - 20):e.start], re.IGNORECASE) is not None
    if e.entity_type == "LOCATION":
        before = text[max(0, e.start - 40):e.start]
        if re.fullmatch(r"Runway \d{1,2}[LRC]?", e.text.strip()) or re.fullmatch(r"\d{1,3}[A-K],?", e.text.strip()) and before.endswith("Seat ") or e.text.strip() == "IPv":
            return True
        if (m := re.fullmatch(r"\d+, ([A-Z][a-z]+(?: [A-Z][a-z]+)*)", e.text.strip())) and after.startswith(":") and _all_known(m[1]) and not _STREET_WORD.fullmatch(m[1].split()[-1]):       # "700, Reorder Point:"
            return True
        if e.pattern_name == "field_city" and not re.search(r"(?:city|town|place|location|address|birth)\W*$", before, re.IGNORECASE):
            return len(_words(e.text)) > 1 and _a_label(e, text)
    if about.get("recognizer_name") == "WordModel" and e.entity_type == "LOCATION":
        return _a_label(e, text)
    if about.get("recognizer_name") not in ("PatternRecognizer", None):
        return False
    if e.entity_type == "LOCATION" and not re.search(r"\d", e.text) and _a_sentence(e.text):
        return True
    if e.entity_type == "COMPANY" and e.text.endswith(" Medical") and after.startswith(" Record"):
        return True
    if e.entity_type in ("LOCATION", "COMPANY"):
        return _a_label(e, text)
    if e.entity_type == "USERNAME":
        return _a_code(e, text)
    if e.entity_type == "MEDICAL":
        value = e.text.strip().lower()
        if re.search(r"blood|\btype\b|\bgroup\b", text[max(0, e.start - 30):e.start], re.IGNORECASE):
            return False
        return (value in ("a positive", "a negative", "ab positive") and value.startswith("a ") and e.text[:1].islower() or value == "respiratory" and re.match(r"\W+rate\b", after, re.IGNORECASE) is not None)
    return False


def _pieces(e, text: str):
    """(start, end) of what remains of a find."""
    start, end = e.start, e.end
    if e.entity_type == "CREDENTIAL":
        m = _KEY.match(text, start, end)
        yield (m.end() if m else start), end
        return
    if e.entity_type == "LOCATION":
        for m in _NEXT_FIELD.finditer(text, start, end):
            if m.start() > start and m.end() < end:
                yield start, m.start()
                start = m.end()
    while True:
        m = _AFTER.search(text[start:end])
        # "12 Oak Road and the", but "12 Rue For, Lyon": a word such as "and" goes on with the sentence
        if m and m.start() > 1 and (not m.group()[-1:].islower() or not _JOINING.fullmatch(m.group().strip(" ,;:/(")) or re.match(r"[ \n]+\w", text[end:end + 4])):
            end = start + m.start()
            continue
        if e.entity_type in ("PERSON", "COMPANY") and (m := _OWNER.search(text[start:end])):       # not "St. Mary's"
            end = start + m.start()
            continue
        m = _BEFORE.match(text, start, end)
        if m and m.end() < end and (any(c.isdigit() or c.isupper() for c in text[m.end():end])) and (
                e.entity_type not in _BEFORE_FOR or _BEFORE_FOR[e.entity_type].match(text, start)):
            start = m.end()
            continue
        break
    yield start, end


def tidy(text: str, entities: list, ours) -> list:
    """`ours(entity)` is False for what a user's own recognizer found. Those stay as they are."""
    out = []
    for e in entities:
        if not ours(e):
            out.append(e)
        elif _needless(e, text):
            continue
        elif e.entity_type not in _TRIMMED:
            out.append(e)
        else:
            pieces = list(_pieces(e, text))
            out += [e] if pieces == [(e.start, e.end)] else [replace(e, start=a, end=b, text=text[a:b]) for a, b in pieces if b > a]
    return out
