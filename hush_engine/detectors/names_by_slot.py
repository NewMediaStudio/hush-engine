"""Names told by their place in short, loose English: chats, call notes, lists without headers, log books.

"fwd this to Okonjo", "1A Ferncastle paid", "Room 12 - Fitzwilliam", "coach delacroix", "Preferred name: Bex".
Rules and models need a sentence or a known name. Here a place that only a person fills is enough, if English does
not know the word and it is no firm, town, month or product. Labels for a preferred name also take ordinary words.
"""

import re
from functools import lru_cache
from pathlib import Path
from typing import FrozenSet, Iterator, List, Sequence, Tuple

import hush_engine.data
from hush_engine.data.cities_database import get_cities_db
from hush_engine.data.companies_database import get_companies_db
from hush_engine.data.countries_database import get_countries_database
from hush_engine.data.names_database import get_names_database
from hush_engine.data.negative_gazetteer import is_negative_match

from .name_evidence import _name_words, _ordinary_words, work_words
from .same_again import _ALSO_WORDS
from .structured import Match

Span = Tuple[int, int]
_I = re.IGNORECASE
_V = r"(?P<v>[A-ZÀ-Þ][a-zà-ÿ]*(?:['’\-]?[A-ZÀ-Þ]?[a-zà-ÿ]+)*|[A-ZÀ-Þ]{2,}(?:['’\-][A-ZÀ-Þ]+)*)(?![\w@])(?!\.\w)"
_LOW = r"(?P<v>[a-zà-ÿ]{4,20})(?![\w@/=\-])(?!\.\w)"
_END = r"(?=[ \t]*(?:[.,;)\n\"”]|$))"

_THINGS = frozenset("""monday tuesday wednesday thursday friday saturday sunday mon tue tues wed thu thur thurs fri sat sun january february march april may june july august september october november december jan feb mar apr jun jul aug sep sept
oct nov dec easter christmas halloween ramadan diwali jira confluence grafana jenkins kubernetes docker terraform ansible slack trello asana github gitlab bitbucket linkedin whatsapp telegram discord instagram tiktok youtube facebook twitter reddit
pinterest snapchat gmail outlook hotmail yahoo google bing chrome firefox safari android iphone ipad macbook windows linux ubuntu debian redis postgres mysql mongodb kafka salesforce zendesk hubspot shopify stripe paypal venmo quickbooks zoom
skype dropbox onedrive sharepoint notion figma photoshop adobe netflix spotify bluetooth wifi usps fedex dhl ups hermes evri bosch makita dewalt philips siemens miele lego english french german spanish italian dutch welsh irish scottish british
american canadian australian indian chinese japanese korean russian arabic hindi portuguese turkish polish greek swedish danish norwegian finnish european african asian christian muslim jewish catholic buddhist hindu na tbd tba tbc asap fyi eta
hr pr qa ceo cfo cto vip faq usa america uk eu uae nyc nato fbi cia nhs irs dmv ada ibuprofen paracetamol tylenol aspirin advil amoxicillin insulin lidocaine covid hello hi hey dear inc ltd llc congratulations sincerely regards mwh kwh corolla camry impala toyota chevrolet azure wordpress""".split())
# After a label for a preferred name: an answer that is no name
_NO_ANSWER = re.compile(r"(?:optional|none|no|yes|not|na|n/a|same|unknown|blank|leave|required|please|see|as|if|is|will|the|this|that|your|my|his|her|their|our|a|an|and|or|pending|tbd|change|edit|save|cancel|next|back|field|legal|first|last|"
                        r"full|name|names|date|dob|address|phone|email|e-mail|mobile|title|gender|pronouns?|sir|madam|ma'am|mother|father|mum|mom|dad|doctor|nurse|family|friend|above|below|sex|age|city|town|state|country|school|grade|class)", _I)
_NO_INITIALS = frozenset("AM PM TV PC CD DVD VR HR IT ID OK UK US EU UN AI AC DC PE GP PT OT ER ICU GPS SMS PDF CSV USB VHS SUV BBQ PJ PBJ IOU PIN".split())

_TITLE = (r"(?:sgt|sergeant|cpl|corporal|coach|officer|ofc|det|detective|constable|nurse|judge|inspector|trooper|deputy|sheriff|capt|captain|lt|lieutenant|dr|doctor|mr|mrs|ms|miss|prof|professor|pastor|rabbi|principal|headmaster)")
_KIN = (r"(?:dad|mum|mom|mother|father|son|daughter|brother|sister|wife|husband|partner|ex|boyfriend|girlfriend|bf|gf|fianc[eé]e?|aunt|auntie|uncle|cousin|nan|gran|grandma|grandpa|grandmother|grandfather|grandson|granddaughter|niece|nephew|stepdad|"
        r"stepmum|stepmom|stepson|stepdaughter|neighbou?r|flatmate|roommate|landlord|landlady|carer|boss|colleague|friend|mate)")
_TALK = r"(?:said|says|told|asked|rang|phoned|texted|wants|wanted|thinks|promised|reckons|agreed|refused|replied|forgot|complained)"
_SPOT = r"(?:room|rm|bay|desk|table|locker|row|seat|unit|bed|plot|flat|apt|cabin|booth|stall|pigeonhole|box|lane|berth|pitch|cell|hook)"

# A place that a person fills most of the time. The word must be one that English does not know
_PLACES = [re.compile(p) for p in (
    rf"\b(?i:fwd|forward(?:ed)?|send|sent|give|gave|given|pass(?:ed)?|hand(?:ed)?|return(?:ed)?|show|lend|lent|deliver(?:ed)?|assign(?:ed)?|transfer(?:red)?|escalated?)(?: (?:this|it|that|them|these|those|her|him|(?:the|a|my) [a-z]+(?: [a-z]+)?))?"
    rf"(?: back| over| on)? to {_V}(?= [a-z(]|[,.;!?\n]|$)",
    rf"\b(?i:on behalf of) {_V}(?= [a-z(]|[,.;!?\n]|$)",
    rf"(?m)(?:^|[;,|] ?)(?i:{_SPOT}) #?\d+[A-Z]?(?: ?[\-–:] ?|[ ]){_V}(?=[ \t]*(?:[\-–,;(\n]|$))",
    rf"(?m)^[ \t\-*]*(?i:(?:on[ \-](?:call|duty|leave|site|shift)|stand-?by|off sick|absent|apologies|present|minutes|minutes by|in the chair|chair|keyholder|key holder|first aider|shift lead(?: tonight)?|cover|host|landlord|tenant|collected by|signed out by))[ ]?[:\-–][ ]?{_V}(?=[ \t]*(?:[,;(\n\dx+]|$))",
    rf"\b(?i:ask(?:ed|ing)?(?: for)?|tell|told|remind(?:ed)?|thank|nobody but|neither|waiting (?:on|for)|speak to|spoke (?:to|with)|ring|phone|text|chase|according to) {_V}(?= (?i:if|whether|about|to|for|that|when|he|she|his|her|has|said|the|again|from|in)\b|[,.;!?\n]|$)",
    rf"(?i:\b{_KIN}) ?\({_V}\)",
    rf"\b(?i:driver|tutor|tenant|widow(?:er)?|clerk|guard|porter|chef|witness|patient|client|buyer|seller|landlord|neighbou?r|pupil|student|suspect|victim|owner|cleaner|plumber|electrician|lawyer|author|boss|partner) {_V}(?= (?:{_TALK}|is|was|has|had|who|will)\b|,(?! [A-Z])|[.;!?\n]|$)",
    # "Halvorsen has my ladder", "is Halvorsen still off?", "lunch with Halvorsen"
    rf"(?:^|[\n,;:(.!?\-–] ?|\b(?:and|but|then|that|when|if|so|or|as|is|was|did|has|does|will|can) ){_V}(?= (?:{_TALK}|(?:is|was|were|are) (?:on|off|late|away|back|coming|here|out|absent|sick|still|not|now|fine|happy|angry|upset|there|at|due)\b"
    r"|(?:has|had|got|took|takes|lost|found|left|brought|wrote|signed|paid|owes|lives|lived|moved|agrees|knows|saw|heard|ran|drove|walked|fell|came|comes|went|goes|gets|never|resigned|retired|apologi[sz]ed|lent|borrowed|booked|picked|dropped|turned up|will (?:be|call|ring|pay|come|bring|send|sign|let|do|take|not))\b))",
    rf"\b(?i:lunch|dinner|coffee|meeting|call|chat|visit|visits|note|message|letter|parcel|post|complaint|apology|statement|swapped|sits|sat|shared?|went|going|stay(?:ed|ing)?|married|engaged) (?:with|to|from|for|by|beside|behind) {_V}(?= (?:on|at|about|today|yesterday|tomorrow|last|this|next|again|and)\b|[,.;!?\n]|$)",
)]
_LOWER_PLACES = [re.compile(p) for p in (
    rf"\b(?:{_TITLE})\.? {_LOW}",
    rf"(?:^|[\n.!?] ?|(?:^|\n)(?:ok|so|and|but|then|lol|yeah) ){_LOW}(?= {_TALK}\b)",
    rf"\b(?:ask|tell|remind|thank|thanks|text|ring) {_LOW}(?= (?:if|whether|about|to|for|that|when|he|she|tmrw|tomorrow|today|later)\b|[,?!\n]|$)",
    rf"\b(?:{_KIN}) ?\((?P<v>[a-zà-ÿ]{{4,20}}(?: [a-zà-ÿ]{{4,20}})?)\)",
)]

# A label for the name somebody goes by. The value may be an ordinary word, if the label ends with a mark
_LABEL = (r"(?:preferred (?:first )?name|nick ?names?(?:\(s\))?|chosen name|stage name|pen name|call ?sign|alias(?:es)?|name (?:to use|to be used|you (?:go by|like to use|prefer|use))|prefers? to be called|(?:like|likes|want|wants|asked|asks) to be called|"
          r"(?:tag|badge) name|name on (?:the )?(?:badge|tag|door|cake|card)|known to friends as|known as)")
_AFTER_LABEL = re.compile(rf"\b(?i:{_LABEL})(?: (?i:on|for) (?i:the )?[a-z]+)?[*\"']{{0,3}}(?P<mark>[ ]?[:|=\-(][ |*\"'“]{{0,4}}|[ ]+(?:(?:is|should be|should read|reads) )?[\"'“]?)(?P<v>[^\W\d_][\w'’.\-]*(?: [A-ZÀ-Þ][\w'’\-]+){{0,2}})(?=(?P<after>[ \t]*(?:[:?(]|.|\n|$)))")
_ADDRESS_AS = re.compile(rf"\b(?i:address|call|refer to|greet|introduce) (?i:him|her|them|me|the [a-z]+) as [\"'“]?{_V}")
_CALL_ME = re.compile(rf"\b(?i:(?:please|just|to|always|all) call (?:him|her|them|me)|calls? (?:himself|herself|themselves|themself)|called (?:himself|herself)|(?:only |also )?answers (?:only )?to|(?:please|pls|just) use) [\"'“]?{_V}{_END}")
_ALONE = re.compile(rf"(?:\b[Pp]referred ?[:=] ?|\b[Jj]ust (?=[^\W\d_]+ is (?:fine|ok|good|enough)\b)){_V}(?=[ \t]*(?:[.,;)\n]|$)| is\b)")
_QUESTION = re.compile(r"(?i:\b(?:name|call you|be called|known as)\b[^?\n:]{0,40})\?[ \t]*\n?[ \t]*(?:(?i:you|visitor|client|customer|a|user): ?)?(?P<v>[^\W\d_][\w'’.\-]*(?: [^\W\d_][\w'’\-]+){0,2})[ \t]*(?=[.,;!\n]|$)")
_PREFERS = re.compile(rf"\b(?:(?i:student|patient|child|client|employee|resident|guest|pupil|member|he|she|they|who)|(?P<person>,|\]|\))) (?:just |really )?prefers? [\"'“]?{_V}{_END}")
_INITIALS = re.compile(r"(?<![\w.])(?P<v>(?!U\.[SKN]\.|E\.U\.|D\.C\.|L\.A\.|N\.Y\.|A\.I\.|P\.S\.|[ap]\.m\.)[A-Z]\.(?:[A-Z]\.){1,2})(?= (?:asked|said|says|told|wants|wanted|prefers|reports|reported|states|stated|denies|denied|agreed|was|is|lives|left|returned)\b)|"
                       r"\b[Ii]nitials(?: are| is|:)? (?P<w>(?:[A-Z]\.?){2,4})(?!\w)")

_ROW = re.compile(rf"(?m)^[ \t|*\-]*[#(]?(?=[\w:./\-]*\d)[\w:./\-]{{1,14}}[.)]?[ \t]*[\-–|:]?[ \t]+{_V}(?=[ \t]*(?:$|[\n\-–,:;|(\t]| [a-z]))")
_NOTE = r"(?: ?\([^()\n]{2,20}\)| \d{1,3}(?:st|nd|rd|th|'|%)?)"
_NEXT = re.compile(rf"^(?:{_NOTE}(?:,| and| or| &|/|;| \+)+| and| or| &)[ ]{_V}(?! (?:[A-Z]|and [a-z]))")
_PREVIOUS = re.compile(rf"(?:^|(?<=[\n,;:\-–] )|(?<=\n))(?<![\w@]){_V}{_NOTE}(?:,| and| or| &|;)+ $")
_REST_LOW = re.compile(r"^ (?P<v>[a-zà-ÿ]{5,20})(?=[),.;\n]|$| (?:is|was|has|had|will|said|says|still|owes|called|rang|left|lives|drove|paid)\b)")


@lru_cache(maxsize=1)
def _words() -> FrozenSet[str]:
    """Every ordinary English word that our lists know. `rare_words.txt` is made by tools/rare_words.py."""
    path = Path(hush_engine.data.__file__).with_name("rare_words.txt")
    return _ordinary_words() | work_words() | _ALSO_WORDS | _THINGS | frozenset(path.read_text(encoding="utf-8").split())


@lru_cache(maxsize=4096)
def _unknown(word: str) -> bool:
    """English does not know the word, and no list of firms, places or products does."""
    low, plain = word.lower(), word.title() if word.isupper() else word
    if low in _words() or len(word) < 2:
        return False
    # "I've", "No-shows", "BioNex": not in the lists, but no names either
    if len(word) < 3 and low in ("it", "we", "he", "me", "us", "my", "so", "no", "if", "in", "on", "at", "to", "of", "or", "as", "by", "be", "do", "go", "up", "is", "am", "an", "id", "ok", "hi", "oh") or re.search(r"['’](?:ve|ll|re|d|m|s|t)$", low):
        return False
    if re.search(r"[a-z][A-Z]", word) and not re.match(r"(?:Mc|Mac|De|Di|La|Le|Van|Von|Fitz|O)[A-Z]", word):
        return False
    if "-" in low and all(p in _words() or p.rstrip("s") in _words() or len(p) < 3 or p in ("pre", "post", "non", "anti", "semi", "multi") for p in low.split("-")):
        return False
    if low.endswith("s") and (low[:-1] in _words() or low.endswith("ies") and low[:-3] + "y" in _words()):
        return False
    if get_names_database().is_name(plain):
        return low not in _name_words() and not get_cities_db().is_city(plain)
    return not (len(word) < 4 and word.isupper() or low in _name_words() or is_negative_match(plain, "PERSON") or get_companies_db().is_company(plain) or get_cities_db().is_city(plain)
                or get_countries_database().is_country(plain) or any(p in _THINGS for p in re.split(r"['’\-]", low)))


@lru_cache(maxsize=4096)
def _misspelt(word: str) -> bool:
    """"somone", "questons": one letter away from a word of five letters or more that English knows."""
    letters, known = "abcdefghijklmnopqrstuvwxyz", _ordinary_words()
    cuts = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    return (any(a + b[1:] in known for a, b in cuts if b) or any(a + b[1] + b[0] + b[2:] in known for a, b in cuts if len(b) > 1)
            or any(a + c + b in known or b and a + c + b[1:] in known for a, b in cuts for c in letters))


def _unknown_small(word: str) -> bool:
    return _unknown(word) and _unknown(word.capitalize()) and not _misspelt(word) and not re.search(r"(?:ing|ed|ly|tion|ment|ness|able|ers?|ies)$", word)


def _called(text: str, people: Sequence[Span]) -> Iterator[Span]:
    """What somebody wants to be called: "Preferred name: Bex", "he only answers to Topher", "prefers AJ"."""
    names, ends = get_names_database(), {b for _, b in people}

    def person(w):
        return names.is_first_name(w.title() if w.isupper() else w) or w.lower() in _name_words()
    for m in _AFTER_LABEL.finditer(text):
        value = m["v"].rstrip(".")
        words, strong = value.split(" "), bool(re.search(r"[:|=\-(]", m["mark"]))
        if _NO_ANSWER.fullmatch(words[0]) or m["after"].strip()[:1] in (":", "?") or words[0].lower() in _THINGS:
            continue
        if not words[0][0].isupper():
            if not _unknown(words[0]) or _misspelt(words[0]) and not strong or not re.match(r"[ \t]*(?:[,;.\n]|$)", text[m.start("v") + len(words[0]):]):
                continue
            value = words[0]
        elif not _unknown(words[0]):
            # "Preferred name Address ...": without a mark the next word can be the next label
            if not strong and not person(words[0]) and not (re.match(r"(?i)known as", m.group()) and re.search(r"(?:, | \()$", text[:m.start()]) and any(b in ends for b in range(m.start() - 3, m.start()))
                                                            and re.match(r"[ \t]*(?:[,;.\n)]|$)", text[m.start("v") + len(words[0]):])):
                continue
            if not strong:
                value = words[0]
        elif not strong:
            value = " ".join([words[0], *(w for w in words[1:2] if _unknown(w))])
        if value.isupper() and (value in _NO_INITIALS or len(value) > 3 and not strong and re.match(r"(?i)call", m.group())):
            continue
        yield m.start("v"), m.start("v") + len(value)
    for m in _ADDRESS_AS.finditer(text):
        if not _NO_ANSWER.fullmatch(m["v"]) and (_unknown(m["v"]) or person(m["v"]) or m.group()[:7].lower() == "address"):
            yield m.span("v")
    for m in [*_CALL_ME.finditer(text), *_ALONE.finditer(text)]:
        if _unknown(m["v"]) or person(m["v"]) and m["v"].lower() not in _THINGS:
            yield m.span("v")
    for m in _QUESTION.finditer(text):
        words = m["v"].split(" ")
        if not any(_NO_ANSWER.fullmatch(w) for w in words) and (all(_unknown(w) or person(w) and w[0].isupper() for w in words) or re.fullmatch(r"[A-Z]{1,3}", m["v"]) and m["v"] not in _NO_INITIALS):
            yield m.span("v")
    for m in _PREFERS.finditer(text):
        direct = m["person"] and m.start("person") in ends
        if (person(m["v"]) and m["v"].lower() not in _THINGS or direct and _unknown(m["v"])
                or re.fullmatch(r"[A-Z]{2,3}", m["v"]) and m["v"] not in _NO_INITIALS and not m["person"]):
            yield m.span("v")
    for m in _INITIALS.finditer(text):
        yield m.span("v") if m["v"] else m.span("w")


def _rows(text: str, hidden: bytearray) -> Iterator[Span]:
    """"1A Obuya late", "1B Zhou paid": lines that begin with a code or a time and then a name, when most of them are names."""
    rows = [m for m in _ROW.finditer(text) if _unknown(m["v"])]
    sure = sum(bool(hidden[m.start("v")]) or get_names_database().is_name(m["v"].title() if m["v"].isupper() else m["v"]) for m in rows)
    if len(rows) > 1 and sure * 2 >= len(rows):
        yield from (m.span("v") for m in rows)


_WORDS_OF_A_NOTE = 60
_FORM_LINE = re.compile(r"(?m)(?:^|[,;]\s?)[\-* ]{0,4}[A-Z][\w/#() ]{1,40}:[ \t]*\S")
_LONE = re.compile(rf"(?<![\w@./#&\-'’]){_V}")


def _lone(text: str) -> Iterator[Span]:
    """In a note of a few words, a capitalized word that nobody knows, with no other such word beside it: "no reply from Uzun"."""
    # Forms and reports have labels and headings, where unknown words are makes, materials and drugs
    if len(text) > _WORDS_OF_A_NOTE * 12 or len(text.split()) > _WORDS_OF_A_NOTE or "**" in text or " | " in text or len(_FORM_LINE.findall(text)) > 1:
        return
    # "Apodo: sí" is too short to tell its language, and every word of it is unknown here
    small = re.findall(r"(?<![\w@./\-])[^\W\d_]{2,}(?![\w@])", re.sub(r"[A-ZÀ-Þ]\w*", " ", text))
    if not small or sum(w in _words() or len(w) < 4 and w.isascii() for w in small) * 3 < len(small) * 2 or not any(w in _words() and len(w) > 2 for w in small):
        return
    for m in _LONE.finditer(text):
        word = m["v"]
        if (len(word) > 2 and not word.isupper() and _unknown(word) and not _misspelt(word.lower()) and not re.match(r" ?[&/]| [A-ZÀ-Þ]|-| (?:for|with)\b| \d", text[m.end():m.end() + 3])
                and not re.search(r"(?:[A-ZÀ-Þ][\w'’.]*|&|\b(?:the|a|an|our|your|new|in|at|near|using|install|open|via)) $", text[max(0, m.start() - 25):m.start()])):
            yield m.span("v")


def names_by_slot(text: str, seen: Sequence[Tuple[int, int, str]]) -> List[Match]:
    """Matches for letters that no find in `seen` (start, end, type) covers."""
    hidden, people = bytearray(len(text)), []
    for a, b, kind in seen:
        hidden[a:b] = b"\1" * (b - a)
        if kind == "PERSON":
            people.append((a, b))
    spans = [m.span("v") for p in _PLACES for m in p.finditer(text) if _unknown(m["v"])]
    spans += [m.span("v") for p in _LOWER_PLACES for m in p.finditer(text) if any(_unknown_small(w) for w in m["v"].split())]
    spans += _called(text, people)
    spans += _rows(text, hidden)
    spans += _lone(text)
    for a, b in people:
        if text[a:b].islower() and " " not in text[a:b] and (m := _REST_LOW.match(text[b:b + 40])) and _unknown_small(m["v"]):
            spans.append((b + m.start("v"), b + m.end("v")))
    todo, done = [*people, *spans], set()
    while todo:         # "Oluwaseun 4th, Brigid 11th", "Thackeray (kitchen) and Bui (front)"
        a, b = todo.pop()
        if (a, b) in done or len(done) > 500:
            continue
        done.add((a, b))
        if (m := _NEXT.match(text[b:b + 60])) and _unknown(m["v"]):
            todo.append((b + m.start("v"), b + m.end("v")))
            spans.append(todo[-1])
        at = max(0, a - 60)
        if (m := _PREVIOUS.search(text[at:a])) and _unknown(m["v"]):
            todo.append((at + m.start("v"), at + m.end("v")))
            spans.append(todo[-1])
    new = [(a, b) for a, b in spans if any(not hidden[i] for i in range(a, b) if text[i].isalnum())]
    out = [Match(a, b, "PERSON", 0.8, "name_by_slot") for a, b in new]
    for value in {text[a:b] for a, b in new if b - a > 3 and _unknown(text[a:b].split(" ")[0]) and not text[a:b].islower()}:
        out += [Match(*m.span(), "PERSON", 0.8, "name_by_slot") for m in re.finditer(rf"(?<![\w@./\-]){re.escape(value)}(?![\w@])", text)]
    return [m for m in out if any(not hidden[i] for i in range(m.start, m.end) if text[i].isalnum())]
