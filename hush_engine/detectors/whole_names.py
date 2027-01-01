"""The rest of a name that was found in part, its nickname, and every later mention of it.

"Thaís dos ____", "____ van den Heuvelink", 'Maude "Zuzi" Tilling', "goes by Zuzi",
"Pemberwick, ____". One readable part is enough to recognise a person.
"""

import re
import unicodedata
from typing import Iterable, Iterator, List, Set, Tuple

from hush_engine.data.cities_database import get_cities_db
from hush_engine.data.names_database import get_names_database

from .addresses import _UP, _everyday
from .lower_case import _english
from .own_words import language_of
from .name_evidence import (
    _AMBIGUOUS,
    _MORE_OFTEN_A_THING,
    _NEVER,
    _is_country,
    _name_words,
    _unusual,
    _words_in_lower_case,
)
from .names_addresses import _MONTH, _NOT_NAMES, _ROLES
from .structured import Match

_WORD = rf"[{_UP}][^\W\d_]*(?:['’\-][^\W\d_]+)*"
# Always part of a name in front of a capital, and words that other languages also use in ordinary sentences
_SURE = r"(?:van de[nrs]?|van ['’]t|von (?:der|dem|den)|von|van|vom|dos|das|bint|bin|ibn|ter|ten|zur|degli|della|dello)"
_MAYBE = r"(?:de la|de las|de los|de|del|da|do|di|du|des|la|le|el|al|ben|abu|zu|af|av|[Dd]e[nr]|y|e)"
_CAPITAL = r"(?:Al|El|Ben|Abu|Bin|Ibn|Di|De|Del|Della|De La|Da|Dos|Du|La|Le|Van|Van De[nr]?|Von|Von Der|Ní|Ni|Nic|Mac|Ó|O|St\.?|VAN|VAN DE[NR]?|VON|VON DER|DE|DE LA|DEL|DOS|DI|DA|AL|EL)"
_PARTICLES = rf"(?:{_SURE}|{_MAYBE}|{_CAPITAL})"
_AFTER = re.compile(rf"[ \u00a0]\n?(?P<particle>{_PARTICLES}[ ])?(?P<word>{_WORD})(?![\w@]|[-.]\w)")
_BEFORE = re.compile(rf"(?<![\w@./\-])(?P<word>{_WORD})(?P<between>[ \u00a0](?:{_PARTICLES}[ ])?)$")
_LEFT_OVER = re.compile(rf"(?<![\w@./\-])(?P<particle>{_SURE}|{_MAYBE}|{_CAPITAL})[ ]$")
_TITLED = re.compile(r"\b(?i:mr|mrs|ms|miss|mx|dr|prof|herr|frau|señora?|mme|sig)\b\.?[ ]$")
# "Thaís dos Santos": between two capitals these words leave only a person
_WITH_PARTICLE = re.compile(rf"(?<![\w@./\-])(?P<first>{_WORD})[ ](?P<particle>{_SURE})[ ](?P<last>{_WORD}(?:[ ]{_WORD})?)(?![\w@]|[-.]\w)")
_LAST_BEFORE = re.compile(rf"(?:^|(?<=[\n\t|;\"]))[ ]*(?P<last>(?:{_PARTICLES}[ ])?{_WORD}(?:[ ]{_WORD})?), ?$")
_ENDS = re.compile(r"(?:[ ][A-Z]\.?)?[ ]*(?:$|[\n\t|;\"<(])")

# "Rosalind Ibarra-Cole": a listed first name, and a last name of which one half is listed
_DOUBLE = re.compile(rf"(?<![\w@./\-])(?P<first>{_WORD})(?:[ ](?:{_WORD}|[A-Z]\.))?[ ](?P<one>[{_UP}][^\W\d_]+)-(?P<two>[{_UP}][^\W\d_]+)(?![\w@]|[-.]\w)")
# "Principal: Tilling, Maude" in a field of its own
_TURNED = re.compile(rf"(?:^|[:|;\t]\**)[ \t]*(?P<name>(?P<last>(?:{_PARTICLES}[ ])?{_WORD}(?:[ ]{_WORD})?),[ ](?P<first>{_WORD})(?:[ ](?:{_WORD}|[A-Z]\.?))?)[ \t*]*(?=$|[\n|;\t])", re.MULTILINE)
# {"displayName": "Rosalind Fay Pemberwick"}, not {"fileName": ...}
_NAME_FIELD = re.compile(rf"(?i:display|full|legal|customer|client|patient|contact|person|owner|holder|employee|member|guest|tenant|author|recipient|sender|applicant|student)[ _\-]?(?i:name)[\"']?[ ]?[:=>][ ]?[\"']?"
                         rf"(?P<name>{_WORD}(?:[ ](?:{_PARTICLES}[ ])?(?:{_WORD}|[A-Z]\.)){{1,4}})(?=[ ]*(?:$|[\"'\n<|;,]))")
# "hi its maude tilling here": one listed first name, and a word nobody uses otherwise
_SMALL_LETTERS = re.compile(r"\b(?i:it['’]?s|i['’]?m|i am|this is|name['’]?s|name is|regards,?|thanks,?|cheers,?)\s+(?P<name>(?P<first>[^\W\d_]{3,})[ ](?P<last>[^\W\d_]{4,}))(?![\w@])")
# "Thùy Dương Trịnh": letters that English does not have, in words that start with a capital
_FOREIGN = re.compile(rf"(?<![\w@./\-&])(?P<name>(?:{_WORD})(?:[ ](?:(?:{_PARTICLES})[ ])?(?:{_WORD}|[{_UP}]\.)){{1,4}})(?![\w@]|[-.]\w)")
_FOREIGN_THINGS = set("""café cafe hôtel hotel société université universität universidad universidade uniwersytet école escola escuela institut instituto instituut crédit credit banque banco bank musée museo
    museu museum théâtre teatro église iglesia igreja kirche château schloss palácio palacio rue avenue avenida calle rua plaza praça place platz straße strasse côte costa île ilha isla río rio lac lago lagoa monte mont
    saint são san santa santo sainte sankt fête festival compañía companhia compagnie fundación fundação fondation ministère ministerio ministério hospital hôpital clínica clinique editorial éditions librería
    restaurante parque parc stadt ville villa puerto porto nova novo nueva nuevo grand grande gran petit new north south east west port lake mount fort great provincia província département region région estado cantón
    république república federación fédération asociación associação association groupe grupo gruppe""".split())
_FIRM_AFTER = re.compile(r",?[ ](?:GmbH|AG|KG|SE|S\.?A\.?|S\.?r\.?l|S\.?L|Ltda?|Lda|AB|AS|A/S|ApS|Oy|Oyj|Inc|LLC|Ltd|PLC|N\.?V|B\.?V|Sp\. z|d\.o\.o|Kft|Zrt|a\.s|s\.r\.o|SARL|SAS|Co|Corp|Group|Holding|University|Hospital|Airport|Street|River|Museum)(?![\w])")
# One name alone, where only a person fits: "managed by Jai", "Ottoline said"
_BY_ONE = re.compile(rf"\b(?i:managed|handled|served|assisted|processed|prepared|reviewed|approved|signed|written|requested|reported|submitted|verified|witnessed|completed|checked|sent|made|taken|seen|treated|"
                     rf"interviewed|supervised|represented|accompanied|trained) by[ ](?P<name>{_WORD})(?![\w@]|[ ][{_UP}]|[-.]\w)")
_SAYS = re.compile(rf"(?<![\w@./\-])(?<![{_UP}]\w[ ])(?P<name>{_WORD})[ ](?:said|says|wrote|writes|asked|replied|answered|told|mentioned|e-?mailed|phoned|texted|agreed|thinks|thought|hopes|feels|felt|laughed|smiled|cried|apologi[sz]ed|"
                   r"explained|insisted|admitted|promised|nodded|whispered|shouted|lives (?:in|at|with)|loves|hates|and (?:his|her|I)|who (?:is|was|has|lives|works))(?!\w)")
_ONE_FOREIGN = re.compile(rf"(?<=[\w,:(][ ])(?<![{_UP}][a-z][ ])(?P<name>{_WORD})(?![\w@]|[ ][{_UP}]|[-.]\w)")
# "sent to Fiorenza Colantuoni yesterday": two words nobody knows, both with a capital, inside a sentence
_TWO_UNKNOWN = re.compile(rf"(?<=[a-z,(&][ (])(?P<name>{_WORD}(?:[ ](?:{_PARTICLES}[ ])?{_WORD}){{1,2}})(?![\w@&]|[ ][{_UP}\d&]|[-.]\w)")
# "Dear Ann Lee & Mallory Ibarra-Banks"
_SECOND = re.compile(rf"[ ](?:&|and)[ ](?P<name>{_WORD}(?:[ ](?:{_PARTICLES}[ ])?{_WORD}){{1,3}})(?![\w@])")
_TITLE_BEFORE = re.compile(r"(?<!\w)(?:Mx|Mr|Mrs|Ms|Miss|Dr|Prof)\.?[ ]$")

_IN_QUOTES = re.compile(rf"(?<![\w@./\-])(?P<first>{_WORD})[ ](?:\"|“|‘|'|\()(?P<nick>{_WORD})(?:\"|”|’|'|\))(?P<last>[ ](?:{_PARTICLES}[ ])?{_WORD})?(?![\w@])")
_CALLED = re.compile(rf"\b(?i:goes by(?: the name)?|(?:just |please )?call me|(?:calls?|called) (?:him|her|them|me)|nicknamed|nickname(?: is|:)?|preferred name(?: is|:)?|prefers(?: to be called| to go by)?|"
                     rf"a\.?k\.?a\.?|also known as|better known as|known to (?:friends|family|everyone) as|for short[,:]?)[ ]+[\"“'‘]?(?P<nick>{_WORD})(?![\w@]|[-.]\w)")
_TWO_FIELDS = re.compile(rf"\b(?i:surname|last name|family name|forename|first name|given names?)[ ]?:?[ ]+(?P<name>{_WORD})(?=[ ]+(?i:surname|last name|family name|forename|first name|given names?|dob|date of birth|d\.o\.b|sex|gender|title|initials?)\b)")


def _fold(word: str) -> str:
    """Names are listed with or without accents: "Siobhán" as "Siobhan"."""
    return "".join(c for c in unicodedata.normalize("NFKD", word) if not unicodedata.combining(c)).replace("ı", "i").replace("Đ", "D").replace("đ", "d").replace("ł", "l").replace("Ł", "L")


def _plain(word: str) -> str:
    return word.title() if word.isupper() and len(word) > 1 else word


def _first(word: str) -> bool:
    names, word = get_names_database(), _plain(word)
    return (names.is_first_name(word) or names.is_first_name(_fold(word))) and word.lower() not in _AMBIGUOUS | _MORE_OFTEN_A_THING


def _last(word: str) -> bool:
    names, word = get_names_database(), _plain(word)
    return names.is_last_name(word) or names.is_last_name(_fold(word))


# Words of forms and contracts that the list of everyday words leaves out
_PAPER_WORDS = {"consignor", "consignee", "identifier", "identifiers", "biometric", "petition", "bankruptcy", "allowance", "mileage", "cancellation", "cancellations", "beneficiary", "signatory", "addendum", "annex",
                "invoice", "remittance", "waiver", "disclosure", "reimbursement", "deductible", "premiums", "diagnostics", "prescription", "logistics", "compliance", "confidentiality",
                "lycée", "valley", "africa", "asia", "europe", "america", "oceania", "antarctica"}


def _a_word(word: str) -> bool:
    low = word.lower()
    return low in _PAPER_WORDS or bool(re.search(r"^i['’]|['’](?:re|ll|ve|t)$", low)) or _everyday(word) or low in _name_words() or low in _NEVER or low in _ROLES or bool(_MONTH.match(low) or _NOT_NAMES.fullmatch(low)) or _is_country(word) or _is_country(_fold(word))


def _accented(word: str) -> bool:
    """Not English by its letters, or "O’Maonaigh"."""
    return any(ord(c) > 0xBF and c.isalpha() for c in word) or bool(re.match(r"[DO]['’][A-Z][a-z]", word))


def _whole(text: str, a: int, b: int, lower: Set[str]) -> Tuple[int, int]:
    """Read on to the right and to the left for as long as it can only be the same name."""
    if "@" in text[a:b] or re.search(r"\d", text[a:b]):
        return a, b
    if owner := re.search(r"['’][sS]$", text[a:b]):
        b -= len(owner.group())
    words = re.findall(_WORD, text[a:b])
    if not words or len(words) > 5:
        return a, b
    person = _first(words[0]) or len(words) > 1 and (any(_last(w) for w in words[1:]) or all(_unusual(w, lower) for w in words))
    if half := re.compile(rf"(?:-[{_UP}][^\W\d_]+){{1,2}}(?![\w@])").match(text, b):       # "Ibarra" of "Ibarra-Banks"
        if len(words) > 1 or _last(words[0]):
            b = half.end()
    for _ in range(3):
        if re.match(r"['’][sS]\b", text[b:b + 2]) or not (m := _AFTER.match(text, b)):
            break
        word, particle, end = m["word"], m["particle"], m.end()
        if owner := re.search(r"['’][sS]$", word):
            word, end = word[:-2], end - 2
        if word.isupper() and len(word) > 1 and not text[a:b].isupper() and not particle and len(word) < 4:       # "Maude Tilling PDF"
            break
        fits = not _a_word(word) and word.lower() not in lower if particle else _unusual(word, lower) or _last(word) and not _a_word(word) and word.lower() not in lower
        if not fits or not person and not (particle and re.match(_SURE, particle)):
            break
        b = end
    name_like = any(_first(w) or _last(w) or _accented(w) for w in words) and not any(_everyday(w) for w in words)
    for _ in range(3):
        m = _BEFORE.search(text, max(0, a - 50), a)
        if not m or _a_word(m["word"]) or re.search(r"['’](?:m|s|re|ll|ve|d|t)$", m["word"]) or m["word"].lower() in lower:
            break
        joined = bool(m["between"].strip())
        # "the policy of Ștefănița ____": a capital inside a sentence or behind a label belongs to the name
        inside = re.search(r"(?:[^\W\d_A-Z]|[,:&(|])\**[ ]$", text[max(0, m.start() - 4):m.start()])
        if not (_first(m["word"]) or (inside or _accented(m["word"])) and len(words) < 5 and name_like and _unusual(m["word"], lower) or joined and _unusual(m["word"], lower) and re.search(_SURE, m["between"])):
            break
        a = m.start()
    if (half := re.compile(rf"(?<![\w@./\-])(?:{_WORD}-){{1,2}}$").search(text, max(0, a - 30), a)) and name_like:       # "Mădălina" of "Ioana-Mădălina"
        a = half.start()
    if m := _LEFT_OVER.search(text, max(0, a - 12), a):
        if re.fullmatch(_SURE, m["particle"]) or _TITLED.search(text, max(0, m.start() - 10), m.start()):
            a = m.start()
    if (m := _LAST_BEFORE.search(text, max(0, a - 60), a)) and _ENDS.match(text, b) and _first(words[0]):
        parts = [w for w in re.findall(_WORD, m["last"]) if not re.fullmatch(_CAPITAL, w)]
        if parts and all(_unusual(w, lower) or _last(w) and not _a_word(w) for w in parts):
            a = m.start("last")
    if title := _TITLE_BEFORE.search(text, max(0, a - 6), a):
        a = title.start()
    return a, b


def _nicknames(text: str, people: List[Tuple[int, int]], lower: Set[str]) -> Iterator[Tuple[int, int, str]]:
    def near(a, b):
        return any(x < b and a < y for x, y in people)

    def nick(word):
        return not _a_word(word) and not (word.isupper() and len(word) < 6) and word.lower() not in lower

    for m in _IN_QUOTES.finditer(text):
        if not m["last"] and "(" in m.group() or not (_first(m["first"]) or near(*m.span("first")) or m["last"] and near(*m.span("last"))):
            continue
        if nick(m["nick"]) or m["last"] and "(" not in m.group():       # Peter "Stone" Vossk: between the names any word is one
            end = m.end() if m["last"] and not _a_word(m["last"].split()[-1]) else m.end("nick")
            yield m.start(), end, m["nick"]
    for m in _CALLED.finditer(text):
        word = re.sub(r"['’][sS]$", "", m["nick"])
        if nick(word):
            yield m.start("nick"), m.start("nick") + len(word), word
    for m in _TWO_FIELDS.finditer(text):
        if nick(m["name"]):
            yield *m.span("name"), m["name"]


def _foreign(m, lower: Set[str]) -> Iterator[Tuple[int, int]]:
    """The run of words in a match that can only be a name, if it has such a letter."""
    text, run = m.string, []
    if _FIRM_AFTER.match(text, m.end()):
        return
    for w in [*re.finditer(_WORD, m["name"]), None]:
        word = w.group() if w else ""
        if w and re.fullmatch(_CAPITAL, word) or w and len(word) == 1:
            continue
        if w and not _a_word(word) and word.lower() not in _FOREIGN_THINGS and word.lower() not in lower and (_first(word) or _last(word) or _unusual(word, lower)):
            run.append(w)
            continue
        if len(run) > 1 and any(_accented(x.group()) for x in run) and not get_cities_db().is_city(" ".join(x.group() for x in run)):
            yield m.start() + run[0].start(), m.start() + run[-1].end()
        run = []


def whole_names(text: str, people: Iterable[Tuple[int, int]]) -> Iterator[Match]:
    """`people` are the names found so far, as start and end."""
    lower, spans, again = _words_in_lower_case(text), sorted(set(people)), set()
    found = set()
    for m in _WITH_PARTICLE.finditer(text):
        words = re.findall(_WORD, m["last"])
        if (_first(m["first"]) or _unusual(m["first"], lower) and _unusual(words[0], lower)) and not _a_word(words[0]) and not _a_word(m["first"]):
            found.add(_whole(text, m.start(), m.start("last") + len(words[0]), lower))
    if re.search(r"[^\x00-\xbf]|[DO]'[A-Z]", text) and _english([w.lower() for w in re.findall(r"[^\W\d_]{2,}", text[:4000])]):
        for m in _FOREIGN.finditer(text):
            found.update(_foreign(m, lower))
        for m in _ONE_FOREIGN.finditer(text):
            word = re.sub(r"['’][sS]$", "", m["name"])
            if _accented(word) and word.lower() not in _FOREIGN_THINGS and (_first(word) or _last(word) or _unusual(word, lower)) and not _a_word(word):
                found.add((m.start("name"), m.start("name") + len(word)))
    for m in _TWO_UNKNOWN.finditer(text):
        words = re.findall(_WORD, re.sub(r"['’][sS]$", "", m["name"]))
        if all(re.fullmatch(_CAPITAL, w) or len(w) > 3 and not w.isupper() and not re.search(r"[a-z][A-Z]", w) and not _a_word(w) and _unusual(w, lower) for w in words) and not _FIRM_AFTER.match(text, m.end()) and (not language_of(text) or any(_first(w) or _last(w) for w in words)):
            found.add((m.start("name"), m.end("name")))
    for pattern in (_BY_ONE, _SAYS):
        for m in pattern.finditer(text):
            word = m["name"]
            if not _a_word(word) and (_first(word) and len(word) > 2 or _unusual(word, lower) and not word.isupper()):
                found.add(m.span("name"))
                again.add(word)
    for m in _NAME_FIELD.finditer(text):
        if not any(_everyday(w) or _NOT_NAMES.fullmatch(w.lower()) for w in re.findall(_WORD, m["name"])):
            found.add(m.span("name"))
    for m in _SMALL_LETTERS.finditer(text):
        last = m["last"]
        if m["name"].islower() and _first(m["first"].title()) and not _a_word(m["first"]) and not _a_word(last) and _unusual(last.title(), set()) and not re.search(r"(?:ing|ed|ly)$", last[-3:]) or (
                m["name"].islower() and _first(m["first"].title()) and not _a_word(m["first"]) and _last(last.title()) and not _a_word(last)):
            found.add(m.span("name"))
    for m in _DOUBLE.finditer(text):
        if _first(m["first"]) and (_last(m["one"]) or _last(m["two"])):
            found.add(m.span())
    for m in _TURNED.finditer(text):
        words = re.findall(_WORD, m["last"])
        if _first(m["first"]) and all((_last(w) or _unusual(w, lower)) and not _a_word(w) for w in words if not re.fullmatch(_CAPITAL, w)):
            found.add(m.span("name"))
    for a, b, word in _nicknames(text, spans, lower):
        found.add((a, b))
        again.add(word)
    for a, b in spans:
        if " " in text[a:b] and (m := _SECOND.match(text, b)):
            words = re.findall(_WORD, re.sub(r"['’][sS]$", "", m["name"]))
            if all(_unusual(w, lower) or (_first(w) or _last(w)) and not _a_word(w) for w in words if not re.fullmatch(_CAPITAL, w)):
                found.add((m.start("name"), m.end("name")))
        whole = _whole(text, a, b, lower)
        if whole[0] < a or whole[1] > b:
            found.add(whole)
    for a, b in found:
        yield Match(a, b, "PERSON", 0.8, "whole_name")
    # Every other mention of a part: "told maricarmen to wait", "ARIZMENDI WANTS A REFUND"
    for a, b in {*spans, *found}:
        words = re.findall(_WORD, re.sub(r"['’][sS]$", "", text[a:b]))
        if 1 < len(words) < 7 and "@" not in text[a:b] and (_first(words[0]) or _last(words[-1]) or any(map(_accented, words))):
            again.update(words)
    parts = {_fold(w).lower() for w in again if len(w) > 3 and not _a_word(w) and w.lower() not in lower - {x.lower() for x in again if _first(x)}}
    if parts:
        for m in re.finditer(r"(?<![\w@./\-])[^\W\d_]{4,}(?![\w@]|[-.]\w)", text):
            if _fold(m.group()).lower() in parts:
                yield Match(m.start(), m.end(), "PERSON", 0.8, "whole_name")
